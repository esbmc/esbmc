#include "python_list_internal.h"

#include <python-frontend/set/python_set.h>
#include <algorithm>
#include <set>

using namespace python_expr;
using namespace python_list_detail;

/// `dict.items()` is modelled by a placeholder holding the dict's *keys*, not
/// (key, value) tuples. Against a set of bare keys the fold below still answers
/// correctly -- an items view never equals one, which github_7553_items_fail
/// pins. Against a set of *tuples* it answered from contents that are not the
/// view's, which proved `d.items() != {(k, v)}`, a property CPython makes false
/// (#7553). Refuse only that shape, as set ordering already does.
void python_list::reject_items_view_vs_tuple_set(
  const exprt &lhs,
  const exprt &rhs,
  const exprt &converted_lhs,
  const exprt &converted_rhs)
{
  const bool lhs_items = lhs.get_bool(PYTHON_ITEMS_VIEW_ATTR);
  const bool rhs_items = rhs.get_bool(PYTHON_ITEMS_VIEW_ATTR);
  if (!lhs_items && !rhs_items)
    return;

  const exprt &other = lhs_items ? converted_rhs : converted_lhs;
  if (!other.is_symbol())
    return;

  const typet elem =
    elem_types().uniform_element_type(other.identifier().as_string());
  if (!elem.is_struct() && elem.id() != "symbol")
    return;

  throw std::runtime_error(
    "comparing dict.items() with a set of tuples is not yet supported: the "
    "view's (key, value) pairs are not modelled");
}

python_list::list_eq_target python_list::select_list_eq(
  const exprt &l1,
  const exprt &l2,
  const symbolt &generic_func,
  const std::vector<exprt> &generic_trailing_args) const
{
  if (!has_tagged_elements(l1) && !has_tagged_elements(l2))
    return {&generic_func, generic_trailing_args};

  const symbolt *eq_tagged_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_eq_tagged");
  assert(eq_tagged_sym);
  const type_handler &th = converter_.get_type_handler();
  return {
    eq_tagged_sym,
    {th.tagged_scalar_type_id(long_long_int_type()),
     th.tagged_scalar_type_id(bool_type()),
     th.tagged_scalar_type_id(double_type())}};
}

static bool is_int_or_float_type(const type2tc &t)
{
  return is_signedbv_type(t) || is_unsignedbv_type(t) || is_floatbv_type(t);
}

std::optional<expr2tc> python_list::fast_elem_equality(
  exprt lhs_val,
  exprt rhs_val,
  const typet &lhs_type,
  const typet &rhs_type) const
{
  auto is_numeric = [](const typet &t) {
    return is_int_or_float_type(scalar_probe_type(t));
  };
  const tuple_handler &tuples = converter_.get_tuple_handler();
  const bool lhs_tuple = tuples.is_tuple_type(lhs_type);
  const bool rhs_tuple = tuples.is_tuple_type(rhs_type);

  // Same-type numeric/bool compares directly; int against float by exact
  // value, others as doubles. A tuple compares directly only against the
  // identical tuple type: two tuples whose string members were padded to
  // different widths are different struct sorts, which an equality would not
  // relate. Against a number or a bool a tuple is never equal; the runtime
  // comparator cannot tell, since it byte-compares elements of distinct
  // type_ids (#8133).
  if (
    lhs_type == rhs_type &&
    (is_numeric(lhs_type) || is_bool_type(type_utils::scalar_kind(lhs_type)) ||
     lhs_tuple))
  {
  }
  else if (
    expr2tc exact =
      python_converter::exact_int_float_relation("Eq", lhs_val, rhs_val, true))
    return exact;
  else if (is_numeric(lhs_type) && is_numeric(rhs_type))
  {
    lhs_val = build_typecast(lhs_val, double_type());
    rhs_val = build_typecast(rhs_val, double_type());
  }
  else if (lhs_tuple != rhs_tuple)
    return gen_false_expr();
  else
    return std::nullopt;

  expr2tc lhs_val2, rhs_val2;
  migrate_expr(lhs_val, lhs_val2);
  migrate_expr(rhs_val, rhs_val2);
  return converter_.member_equal(lhs_val2, rhs_val2);
}

void python_list::require_stored_types(
  expr2tc &sizes_ok,
  std::size_t depth,
  const exprt &lhs_at,
  const typet &lhs_type,
  const exprt &rhs_at,
  const typet &rhs_type) const
{
  const type_handler &th = converter_.get_type_handler();
  if (
    depth == 0 && !type_handler::is_list_type(lhs_type) &&
    !type_handler::is_list_type(rhs_type))
    return;

  auto stored_type_is = [&](const exprt &at, const typet &type) {
    expr2tc stored;
    migrate_expr(build_deref_member(at, "type_id", size_type()), stored);
    return equality2tc(
      stored,
      from_integer(
        std::hash<std::string>{}(th.type_to_string(type)), size_type2()));
  };
  sizes_ok = and2tc(
    sizes_ok,
    and2tc(stored_type_is(lhs_at, lhs_type), stored_type_is(rhs_at, rhs_type)));
}

/// The float element type_id that lets list_eq compare mixed int and float
/// elements numerically (Python's 1 == 1.0), merged from both operands.
size_t python_list::eq_float_type_id(
  const std::string &lhs_id,
  const std::string &rhs_id) const
{
  int type_flag = 0;
  size_t lhs_float = 0, rhs_float = 0;
  const type_handler &th = converter_.get_type_handler();
  elem_types().type_flags(lhs_id, th, type_flag, lhs_float);
  elem_types().type_flags(rhs_id, th, type_flag, rhs_float);
  if (lhs_float || rhs_float)
    return lhs_float ? lhs_float : rhs_float;
  // A list with no recorded elements, such as a call's result, may hold
  // floats (#8924). Keep the numeric path open only when the other operand
  // may hold an int to match one: the path's int/float branch is otherwise
  // dead, yet still costs the solver float reasoning per element.
  const element_type_registry::entries *lhs = elem_types().find(lhs_id);
  const element_type_registry::entries *rhs = elem_types().find(rhs_id);
  if (lhs && rhs)
    return 0;
  const element_type_registry::entries *known = lhs ? lhs : rhs;
  const bool may_hold_int =
    !known || std::any_of(known->begin(), known->end(), [](const auto &e) {
      const type2tc t = scalar_probe_type(e.second);
      return is_signedbv_type(t) || is_unsignedbv_type(t);
    });
  return may_hold_int
           ? std::hash<std::string>{}(th.type_to_string(double_type()))
           : 0;
}

/// `a < b`, `a <= b`, `a > b` and `a >= b` on sets: a subset test, and for the
/// strict forms also that the converse does not hold.
static exprt set_ordering(
  python_converter &converter,
  const nlohmann::json &element,
  const symbolt &lhs,
  const symbolt &rhs,
  const std::string &op)
{
  python_set sets(converter, element);
  const auto subset = [&](const symbolt &small, const symbolt &large) {
    return sets.build_set_relation_call(
      build_symbol(small), build_symbol(large), element, "issubset");
  };
  const bool left_in_right = op == "Lt" || op == "LtE";
  const symbolt &small = left_in_right ? lhs : rhs;
  const symbolt &large = left_in_right ? rhs : lhs;
  const exprt contained = subset(small, large);
  if (op == "LtE" || op == "GtE")
    return contained;
  return and_exprt(contained, not_exprt(subset(large, small)));
}

exprt python_list::compare_sets(
  const symbolt &lhs,
  const symbolt &rhs,
  const std::string &op)
{
  if (op == "Lt" || op == "LtE" || op == "Gt" || op == "GtE")
    return set_ordering(converter_, list_value_, lhs, rhs, op);

  symbolt *set_eq_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_set_eq");
  if (!set_eq_func)
  {
    symbolt new_symbol;
    new_symbol.name = "__ESBMC_list_set_eq";
    new_symbol.id = "c:@F@__ESBMC_list_set_eq";
    new_symbol.mode = "C";
    new_symbol.is_extern = true;

    code_typet func_type;
    func_type.return_type() = bool_type();
    typet list_ptr = converter_.get_type_handler().get_list_type();
    func_type.arguments().push_back(code_typet::argumentt(list_ptr));
    func_type.arguments().push_back(code_typet::argumentt(list_ptr));
    // The int, float and bool type ids.
    func_type.arguments().insert(
      func_type.arguments().end(), 3, code_typet::argumentt(size_type()));
    new_symbol.set_type(migrate_type(func_type));

    converter_.symbol_table().add(new_symbol);
    set_eq_func =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_set_eq");
  }

  locationt loc = converter_.get_location_from_decl(list_value_);
  symbolt &eq_ret = converter_.create_tmp_symbol(
    list_value_,
    "set_eq_tmp",
    bool_type(),
    migrate_expr_back(gen_false_expr())); // V.3
  code_declt eq_ret_decl(build_symbol(eq_ret));
  converter_.add_instruction(eq_ret_decl);

  code_function_callt set_eq_call;
  set_eq_call.function() = build_symbol(*set_eq_func);
  set_eq_call.lhs() = build_symbol(eq_ret);
  set_eq_call.arguments().push_back(
    is_pointer_type(migrate_symbol_type(lhs))
      ? build_symbol(lhs)
      : build_address_of(build_symbol(lhs)));
  set_eq_call.arguments().push_back(
    is_pointer_type(migrate_symbol_type(rhs))
      ? build_symbol(rhs)
      : build_address_of(build_symbol(rhs)));
  const type_handler &th = converter_.get_type_handler();
  set_eq_call.arguments().push_back(
    th.tagged_scalar_type_id(long_long_int_type()));
  set_eq_call.arguments().push_back(th.tagged_scalar_type_id(double_type()));
  set_eq_call.arguments().push_back(th.tagged_scalar_type_id(bool_type()));
  set_eq_call.type() = bool_type();
  set_eq_call.location() = loc;
  converter_.add_instruction(set_eq_call);

  // V.3: build `eq_ret == (op == "Eq")` in IREP2.
  expr2tc er2;
  migrate_expr(build_symbol(eq_ret), er2);
  return migrate_expr_back(
    equality2tc(er2, op == "Eq" ? gen_true_expr() : gen_false_expr()));
}

exprt python_list::compare_with_set(
  const symbolt &lhs,
  const symbolt &rhs,
  const symbolt &other,
  const std::string &op)
{
  const locationt location = converter_.get_location_from_decl(list_value_);
  const auto declare = [&](const char *name, const exprt &value) {
    symbolt &symbol =
      converter_.create_tmp_symbol(list_value_, name, bool_type(), exprt());
    code_declt decl(build_symbol(symbol));
    decl.copy_to_operands(value);
    decl.location() = location;
    converter_.add_instruction(decl);
    return build_symbol(symbol);
  };
  const exprt is_set =
    declare("$is_set$", build_is_set_call(build_symbol(other)));
  const exprt result = declare("$set_compare$", gen_boolean(op == "NotEq"));

  code_blockt both_sets;
  code_blockt *const outer = converter_.current_block;
  converter_.current_block = &both_sets;
  code_assignt assign(result, compare_sets(lhs, rhs, op));
  assign.location() = location;
  converter_.add_instruction(assign);
  converter_.current_block = outer;

  code_ifthenelset guard;
  guard.cond() = is_set;
  guard.then_case() = both_sets;
  guard.location() = location;
  converter_.add_instruction(guard);
  return result;
}

exprt python_list::compare(
  const exprt &l1,
  const exprt &l2,
  const std::string &op)
{
  const symbolt *list_eq_func_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_eq");
  assert(list_eq_func_sym);

  // Convert member expressions into temporary symbols
  auto materialize_if_needed = [&](const exprt &e) -> exprt {
    // Anything that is not already a symbol -- a member, or a call result such
    // as list(zip(...)) -- has no entry in the symbol table, and every use
    // below dereferences the looked-up symbol (#7555).
    if (e.id() != "symbol")
    {
      symbolt &temp_sym = converter_.create_tmp_symbol(
        list_value_, "$list_temp$", e.type(), exprt());

      code_declt temp_decl(build_symbol(temp_sym));
      temp_decl.location() = converter_.get_location_from_decl(list_value_);
      converter_.add_instruction(temp_decl);

      code_assignt temp_assign(build_symbol(temp_sym), e);
      temp_assign.location() = converter_.get_location_from_decl(list_value_);
      converter_.add_instruction(temp_assign);

      return build_symbol(temp_sym);
    }
    return e;
  };

  const exprt converted_l1 = materialize_if_needed(l1);
  const exprt converted_l2 = materialize_if_needed(l2);

  const symbolt *lhs_symbol =
    converter_.find_symbol(converted_l1.identifier().as_string());
  const symbolt *rhs_symbol =
    converter_.find_symbol(converted_l2.identifier().as_string());
  assert(lhs_symbol);
  assert(rhs_symbol);

  auto is_keys_view = [](const exprt &e) {
    return e.get_bool(PYTHON_KEYS_VIEW_ATTR);
  };
  const bool lhs_is_set = lhs_symbol->is_set || is_keys_view(l1);
  const bool rhs_is_set = rhs_symbol->is_set || is_keys_view(l2);
  if (lhs_is_set || rhs_is_set)
  {
    reject_items_view_vs_tuple_set(l1, l2, converted_l1, converted_l2);
    if (lhs_is_set && rhs_is_set)
      return compare_sets(*lhs_symbol, *rhs_symbol, op);
    return compare_with_set(
      *lhs_symbol, *rhs_symbol, lhs_is_set ? *rhs_symbol : *lhs_symbol, op);
  }

  // __ESBMC_list_eq(l1, l2, ...) without a result; elem_size_bytes 0 makes the
  // model read each element's own size.
  auto build_list_eq_call = [&](const BigInt &elem_size_bytes) {
    const typet &list_type = l1.type();
    const std::string list_type_name =
      converter_.get_type_handler().type_to_string(list_type);
    constant_exprt list_type_id(size_type());
    list_type_id.set_value(integer2binary(
      std::hash<std::string>{}(list_type_name), config.ansi_c.address_width));

    int max_depth = get_list_compare_depth();
    constant_exprt max_depth_expr(size_type());
    max_depth_expr.set_value(
      integer2binary(max_depth, config.ansi_c.address_width));

    const size_t float_type_id =
      eq_float_type_id(lhs_symbol->id.as_string(), rhs_symbol->id.as_string());

    const list_eq_target eq_target = select_list_eq(
      converted_l1,
      converted_l2,
      *list_eq_func_sym,
      {list_type_id,
       max_depth_expr,
       from_integer(float_type_id, size_type()),
       from_integer(elem_size_bytes, size_type())});

    code_function_callt call;
    call.function() = build_symbol(*eq_target.func);
    exprt::operandst &eq_args = call.arguments();
    eq_args.push_back(build_symbol(*lhs_symbol));
    eq_args.push_back(build_symbol(*rhs_symbol));
    eq_args.insert(
      eq_args.end(),
      eq_target.trailing_args.begin(),
      eq_target.trailing_args.end());
    call.type() = bool_type();
    call.location() = converter_.get_location_from_decl(list_value_);
    return call;
  };

  // Fast path for list equality/inequality when we have concrete type-map
  // entries for both operands. This avoids __ESBMC_list_eq loops.
  if (op == "Eq" || op == "NotEq")
  {
    // The type map misses appends made through a parameter or an alias, so
    // the fast path holds only while every list it read keeps its size (#8100).
    const symbolt *list_size_sym =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
    assert(list_size_sym);
    auto size_is = [&](const exprt &list, std::size_t n) {
      expr2tc size;
      migrate_expr(
        build_call_expr(
          *list_size_sym,
          size_type(),
          {list.type().is_pointer() ? list : build_address_of(list)}),
        size);
      return equality2tc(size, constant_int2tc(size->type, BigInt(n)));
    };
    // ...and while no store changed an element's type (#8131).
    const symbolt *retyped_sym =
      converter_.symbol_table().find_symbol("c:@__ESBMC_list_retyped");
    assert(retyped_sym);
    const expr2tc not_retyped = not2tc(symbol_expr2tc(*retyped_sym));
    // A tuple never equals a list, whatever their elements.
    auto same_kind = [&](const exprt &lhs, const exprt &rhs) {
      expr2tc lhs_tuple, rhs_tuple;
      migrate_expr(build_is_tuple_call(lhs), lhs_tuple);
      migrate_expr(build_is_tuple_call(rhs), rhs_tuple);
      return equality2tc(lhs_tuple, rhs_tuple);
    };
    auto unless_resized = [&](const expr2tc &fast, const expr2tc &sizes_ok) {
      const code_function_callt call = build_list_eq_call(BigInt(0));
      expr2tc slow;
      migrate_expr(
        build_call(call.function(), bool_type(), call.arguments()), slow);
      const expr2tc eq = if2tc(
        get_bool_type(),
        and2tc(not_retyped, sizes_ok),
        and2tc(
          fast,
          same_kind(build_symbol(*lhs_symbol), build_symbol(*rhs_symbol))),
        slow);
      return migrate_expr_back(op == "NotEq" ? not2tc(eq) : eq);
    };

    auto resolve_map_id = [&](const symbolt *sym) -> std::string {
      const std::string direct_id = sym->id.as_string();
      auto has_map = [&](const std::string &id) {
        return elem_types().find(id) != nullptr;
      };

      if (has_map(direct_id))
        return direct_id;

      const exprt &v = sym->get_value();
      if (v.is_symbol())
      {
        const std::string alias_id = v.identifier().as_string();
        if (has_map(alias_id))
          return alias_id;
      }
      else if (
        v.id() == "typecast" && !v.operands().empty() && v.op0().is_symbol())
      {
        const std::string alias_id = v.op0().identifier().as_string();
        if (has_map(alias_id))
          return alias_id;
      }

      return direct_id;
    };

    const std::string lhs_id = resolve_map_id(lhs_symbol);
    const std::string rhs_id = resolve_map_id(rhs_symbol);
    auto is_numeric = [](const typet &t) {
      return is_int_or_float_type(scalar_probe_type(t));
    };
    auto is_bool = [](const typet &t) {
      return is_bool_type(type_utils::scalar_kind(t));
    };
    // A tuple is stored inline and compares by content, so it can be read out
    // and compared here like a scalar. Without this the comparison falls to
    // __ESBMC_list_eq, whose worklist loop reads its bound through a
    // loop-carried index and so never converges without --unwind (#7691).
    auto is_tuple = [&](const typet &t) {
      return converter_.get_tuple_handler().is_tuple_type(t);
    };

    auto is_concrete_map = [&](const std::string &list_id) -> bool {
      const auto *recorded = elem_types().find(list_id);
      if (!recorded)
        return false;

      for (const auto &entry : *recorded)
      {
        if (entry.first.empty())
          return false;

        const symbolt *elem_sym = converter_.find_symbol(entry.first);
        if (!elem_sym)
          return false;
        if (!(is_numeric(elem_sym->get_type()) ||
              is_bool(elem_sym->get_type()) || is_tuple(elem_sym->get_type())))
          return false;
      }
      return true;
    };

    auto has_mixed_int_float = [&](const std::string &list_id) -> bool {
      const auto *recorded = elem_types().find(list_id);
      if (!recorded)
        return false;

      bool has_int = false;
      bool has_float = false;
      for (const auto &entry : *recorded)
      {
        const symbolt *elem_sym = converter_.find_symbol(entry.first);
        const typet t = elem_sym ? elem_sym->get_type() : entry.second;
        const type2tc t2 = scalar_probe_type(t);
        if (is_floatbv_type(t2))
          has_float = true;
        else if (is_signedbv_type(t2) || is_unsignedbv_type(t2))
          has_int = true;
      }
      return has_int && has_float;
    };

    // Concrete nested lists can be compared directly without forcing the
    // recursive list operational model. This keeps matrix-style comparisons
    // from blowing up into large __ESBMC_list_eq trees.
    // The type map names a nested list by the symbol it was appended from,
    // which can be dead or rebound by now (#8130), so its elements are read
    // through the outer list and their types checked at run time.
    const typet list_model_type = converter_.get_type_handler().get_list_type();
    std::function<bool(
      const symbolt *,
      const symbolt *,
      const exprt &,
      const exprt &,
      std::size_t,
      expr2tc &,
      expr2tc &)>
      build_nested_equality;
    build_nested_equality = [&](
                              const symbolt *lhs_list,
                              const symbolt *rhs_list,
                              const exprt &lhs_expr,
                              const exprt &rhs_expr,
                              std::size_t depth,
                              expr2tc &result,
                              expr2tc &sizes_ok) -> bool {
      if (
        !lhs_list || !rhs_list ||
        depth >= static_cast<std::size_t>(get_list_compare_depth()))
        return false;

      const std::string lhs_list_id = resolve_map_id(lhs_list);
      const std::string rhs_list_id = resolve_map_id(rhs_list);
      // An empty list records nothing. Reading an unrecorded list as empty is
      // sound because sizes_ok checks the size at run time, and it keeps an
      // inner [] off the __ESBMC_list_eq loop, which never converges.
      const std::size_t lhs_size = elem_types().size(lhs_list_id);
      const std::size_t rhs_size = elem_types().size(rhs_list_id);
      sizes_ok = and2tc(
        sizes_ok,
        and2tc(size_is(lhs_expr, lhs_size), size_is(rhs_expr, rhs_size)));
      if (lhs_size != rhs_size)
      {
        result = gen_false_expr();
        return true;
      }
      if (lhs_size > 64)
        return false;

      result = same_kind(lhs_expr, rhs_expr);
      for (std::size_t i = 0; i < lhs_size; ++i)
      {
        const std::string lhs_elem_id = elem_types().element_id(lhs_list_id, i);
        const std::string rhs_elem_id = elem_types().element_id(rhs_list_id, i);
        const symbolt *lhs_elem_sym = converter_.find_symbol(lhs_elem_id);
        const symbolt *rhs_elem_sym = converter_.find_symbol(rhs_elem_id);
        if (!lhs_elem_sym || !rhs_elem_sym)
          return false;

        const typet lhs_elem_type =
          type_handler::int_storage_type(lhs_elem_sym->get_type());
        const typet rhs_elem_type =
          type_handler::int_storage_type(rhs_elem_sym->get_type());
        const bool lhs_is_list = type_handler::is_list_type(lhs_elem_type);
        const bool rhs_is_list = type_handler::is_list_type(rhs_elem_type);
        const exprt index = from_integer(BigInt(i), size_type());
        const exprt lhs_at = build_list_at_call(lhs_expr, index, list_value_);
        const exprt rhs_at = build_list_at_call(rhs_expr, index, list_value_);
        require_stored_types(
          sizes_ok, depth, lhs_at, lhs_elem_type, rhs_at, rhs_elem_type);
        expr2tc elem_equal;

        if (lhs_is_list || rhs_is_list)
        {
          if (!(lhs_is_list && rhs_is_list))
            elem_equal = gen_false_expr();
          else
          {
            const std::string lhs_nested_id = resolve_map_id(lhs_elem_sym);
            const std::string rhs_nested_id = resolve_map_id(rhs_elem_sym);
            const symbolt *lhs_nested = converter_.find_symbol(lhs_nested_id);
            const symbolt *rhs_nested = converter_.find_symbol(rhs_nested_id);
            // stored_element_is reads the inner list's own symbol, which may
            // be a temporary of a loop or branch body that has ended.
            converter_.outlive_scope(lhs_nested_id);
            converter_.outlive_scope(rhs_nested_id);
            if (!build_nested_equality(
                  lhs_nested,
                  rhs_nested,
                  extract_pyobject_value(lhs_at, list_model_type),
                  extract_pyobject_value(rhs_at, list_model_type),
                  depth + 1,
                  elem_equal,
                  sizes_ok))
              return false;
          }
        }
        else
        {
          if (
            !(is_numeric(lhs_elem_type) || is_bool(lhs_elem_type) ||
              is_tuple(lhs_elem_type)) ||
            !(is_numeric(rhs_elem_type) || is_bool(rhs_elem_type) ||
              is_tuple(rhs_elem_type)))
            return false;

          exprt lhs_value = extract_pyobject_value(lhs_at, lhs_elem_type);
          exprt rhs_value = extract_pyobject_value(rhs_at, rhs_elem_type);
          if (lhs_elem_type != rhs_elem_type)
          {
            if (!(is_numeric(lhs_elem_type) && is_numeric(rhs_elem_type)))
              return false;
            lhs_value = build_typecast(lhs_value, double_type());
            rhs_value = build_typecast(rhs_value, double_type());
          }

          expr2tc lhs_value2, rhs_value2;
          migrate_expr(lhs_value, lhs_value2);
          migrate_expr(rhs_value, rhs_value2);
          elem_equal = converter_.member_equal(lhs_value2, rhs_value2);
        }

        result = and2tc(result, elem_equal);
      }
      return true;
    };

    const typet lhs_first_type = elem_types().element_type(lhs_id, 0);
    const typet rhs_first_type = elem_types().element_type(rhs_id, 0);
    if (
      type_handler::is_list_type(lhs_first_type) &&
      type_handler::is_list_type(rhs_first_type))
    {
      expr2tc nested_equal;
      expr2tc sizes_ok = gen_true_expr();
      if (
        build_nested_equality(
          lhs_symbol,
          rhs_symbol,
          build_symbol(*lhs_symbol),
          build_symbol(*rhs_symbol),
          0,
          nested_equal,
          sizes_ok))
        return unless_resized(nested_equal, sizes_ok);
    }

    if (is_concrete_map(lhs_id) && is_concrete_map(rhs_id))
    {
      if (has_mixed_int_float(lhs_id) || has_mixed_int_float(rhs_id))
      {
        // For mixed int/float lists, runtime operations (e.g., sort) can
        // reorder heterogeneous elements and invalidate index->type mapping.
        // Keep the structural runtime comparator for soundness.
      }
      else
      {
        const size_t lhs_n = elem_types().size(lhs_id);
        const size_t rhs_n = elem_types().size(rhs_id);

        if (lhs_n == rhs_n && lhs_n <= 64)
        {
          expr2tc all_equal = gen_true_expr(); // V.3: accumulate in IREP2
          bool comparable = true;

          for (size_t i = 0; i < lhs_n; ++i)
          {
            const std::string lhs_elem_id = elem_types().element_id(lhs_id, i);
            const std::string rhs_elem_id = elem_types().element_id(rhs_id, i);
            const symbolt *lhs_elem_sym = converter_.find_symbol(lhs_elem_id);
            const symbolt *rhs_elem_sym = converter_.find_symbol(rhs_elem_id);
            const typet lhs_elem_type = type_handler::int_storage_type(
              lhs_elem_sym ? lhs_elem_sym->get_type()
                           : elem_types().element_type(lhs_id, i));
            const typet rhs_elem_type = type_handler::int_storage_type(
              rhs_elem_sym ? rhs_elem_sym->get_type()
                           : elem_types().element_type(rhs_id, i));
            if (lhs_elem_type.is_nil() || rhs_elem_type.is_nil())
            {
              comparable = false;
              break;
            }

            const exprt idx = from_integer(BigInt(i), size_type());
            exprt lhs_at =
              build_list_at_call(build_symbol(*lhs_symbol), idx, list_value_);
            exprt rhs_at =
              build_list_at_call(build_symbol(*rhs_symbol), idx, list_value_);
            const std::optional<expr2tc> elem_equal = fast_elem_equality(
              extract_pyobject_value(lhs_at, lhs_elem_type),
              extract_pyobject_value(rhs_at, rhs_elem_type),
              lhs_elem_type,
              rhs_elem_type);
            if (!elem_equal)
            {
              comparable = false;
              break;
            }
            all_equal = and2tc(all_equal, *elem_equal);
          }

          if (comparable)
            return unless_resized(
              all_equal,
              and2tc(
                size_is(build_symbol(*lhs_symbol), lhs_n),
                size_is(build_symbol(*rhs_symbol), rhs_n)));
        }
      }
    }
  }

  // ── Ordering operators: Lt, LtE, Gt, GtE ──────────────────────────────────
  // Implemented via __ESBMC_list_lt (lexicographic less-than):
  //   Lt  : list_lt(l1, l2)
  //   LtE : !list_lt(l2, l1)    (i.e. !(l1 > l2))
  //   Gt  : list_lt(l2, l1)
  //   GtE : !list_lt(l1, l2)    (i.e. !(l1 < l2))
  if (op == "Lt" || op == "LtE" || op == "Gt" || op == "GtE")
  {
    // Look up or register the __ESBMC_list_lt symbol.
    const symbolt *list_lt_func_sym =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_lt");
    if (!list_lt_func_sym)
    {
      symbolt new_symbol;
      new_symbol.name = "__ESBMC_list_lt";
      new_symbol.id = "c:@F@__ESBMC_list_lt";
      new_symbol.mode = "C";
      new_symbol.is_extern = true;

      code_typet func_type;
      func_type.return_type() = bool_type();
      typet list_ptr = converter_.get_type_handler().get_list_type();
      func_type.arguments().push_back(code_typet::argumentt(list_ptr));
      func_type.arguments().push_back(code_typet::argumentt(list_ptr));
      func_type.arguments().push_back(code_typet::argumentt(int_type()));
      func_type.arguments().push_back(code_typet::argumentt(size_type()));
      new_symbol.set_type(migrate_type(func_type));

      converter_.symbol_table().add(new_symbol);
      list_lt_func_sym =
        converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_lt");
    }
    assert(list_lt_func_sym);

    // Determine element type flags from both lists and merge them so that
    // cross-type comparisons like [1,2] < [1.0,2.0] are handled correctly.
    int type_flag_lhs = 0, type_flag_rhs = 0;
    size_t float_type_id_lhs = 0, float_type_id_rhs = 0;
    elem_types().type_flags(
      lhs_symbol->id.as_string(),
      converter_.get_type_handler(),
      type_flag_lhs,
      float_type_id_lhs);
    elem_types().type_flags(
      rhs_symbol->id.as_string(),
      converter_.get_type_handler(),
      type_flag_rhs,
      float_type_id_rhs);

    const bool lhs_has_float = (type_flag_lhs == 1 || type_flag_lhs == 3);
    const bool lhs_has_int = (type_flag_lhs == 0 || type_flag_lhs == 3);
    const bool rhs_has_float = (type_flag_rhs == 1 || type_flag_rhs == 3);
    const bool rhs_has_int = (type_flag_rhs == 0 || type_flag_rhs == 3);
    const bool is_string = (type_flag_lhs == 2 || type_flag_rhs == 2);
    const bool has_float = lhs_has_float || rhs_has_float;
    const bool has_int = lhs_has_int || rhs_has_int;
    const size_t float_type_id =
      float_type_id_lhs ? float_type_id_lhs : float_type_id_rhs;

    int type_flag;
    if (is_string)
      type_flag = 2;
    else if (has_float && has_int)
      type_flag = 3;
    else if (has_float)
      type_flag = 1;
    else
      type_flag = 0;

    // Emit: lt_ret = __ESBMC_list_lt(a, b, type_flag, float_type_id)
    // Derivations (total order):
    //   Lt  : list_lt(l1, l2) == true   → no swap, check true
    //   LtE : !list_lt(l2, l1) == true  → swap,    check false
    //   Gt  : list_lt(l2, l1) == true   → swap,    check true
    //   GtE : !list_lt(l1, l2) == true  → no swap, check false
    const bool swap = (op == "LtE" || op == "Gt");
    const symbolt *a_sym = swap ? rhs_symbol : lhs_symbol;
    const symbolt *b_sym = swap ? lhs_symbol : rhs_symbol;

    symbolt &lt_ret = converter_.create_tmp_symbol(
      list_value_, "lt_tmp", bool_type(), migrate_expr_back(gen_false_expr()));
    code_declt lt_ret_decl(build_symbol(lt_ret));
    converter_.add_instruction(lt_ret_decl);

    code_function_callt lt_call;
    lt_call.function() = build_symbol(*list_lt_func_sym);
    lt_call.lhs() = build_symbol(lt_ret);
    lt_call.arguments().push_back(build_symbol(*a_sym));
    lt_call.arguments().push_back(build_symbol(*b_sym));
    lt_call.arguments().push_back(from_integer(type_flag, int_type()));
    lt_call.arguments().push_back(from_integer(float_type_id, size_type()));
    lt_call.type() = bool_type();
    lt_call.location() = converter_.get_location_from_decl(list_value_);
    converter_.add_instruction(lt_call);

    // Lt / Gt → lt_ret must be true; LtE / GtE → lt_ret must be false
    // V.3: build `lt_ret == (op is Lt/Gt)` in IREP2.
    const bool want_true = (op == "Lt" || op == "Gt");
    return migrate_expr_back(equality2tc(
      symbol_expr2tc(lt_ret), want_true ? gen_true_expr() : gen_false_expr()));
  }

  // ── Equality operators: Eq, NotEq ─────────────────────────────────────────

  // A tuple built by tuple(...) is a list marked as a tuple, whose type id
  // __ESBMC_list_eq tells apart from a tuple struct's: compare the structs as
  // such lists.
  const symbolt *const lhs_tuples = lhs_symbol;
  lhs_symbol = &tuples_as_marked_lists(*lhs_symbol, *rhs_symbol);
  rhs_symbol = &tuples_as_marked_lists(*rhs_symbol, *lhs_tuples);

  symbolt &eq_ret = converter_.create_tmp_symbol(
    list_value_, "eq_tmp", bool_type(), migrate_expr_back(gen_false_expr()));
  code_declt eq_ret_decl(build_symbol(eq_ret));
  converter_.add_instruction(eq_ret_decl);

  // Statically-known element byte size for the primitive comparison, so the
  // model's __ESBMC_values_equal takes its branch-free fast path instead of
  // memcmp's symbolic-size byte loop, which does not converge without --unwind
  // (#7691). The model applies this one length to every element, so every
  // recorded element on both sides has to agree on it: reading only the first
  // element's width compared 8 bytes of an 11-byte string in
  // `[1, "abcdefghij"] == [1, "abcdefghix"]` and proved two different lists
  // equal (#7699). 0 keeps the model on its per-element a->size read.
  const BigInt lhs_elem_size = uniform_elem_size(build_symbol(*lhs_symbol));
  const BigInt rhs_elem_size = uniform_elem_size(build_symbol(*rhs_symbol));
  const BigInt eq_elem_size_bytes =
    (lhs_elem_size != 0 && lhs_elem_size == rhs_elem_size) ? lhs_elem_size
                                                           : BigInt(0);

  code_function_callt list_eq_func_call =
    build_list_eq_call(eq_elem_size_bytes);
  list_eq_func_call.lhs() = build_symbol(eq_ret);
  converter_.add_instruction(list_eq_func_call);

  // V.3: build `eq_ret == (op == "Eq")` in IREP2.
  return migrate_expr_back(equality2tc(
    symbol_expr2tc(eq_ret), op == "Eq" ? gen_true_expr() : gen_false_expr()));
}

const symbolt &
python_list::tuples_as_marked_lists(const symbolt &tuples, const symbolt &other)
{
  const auto *rows = elem_types().find(tuples.id.as_string());
  const auto *others = elem_types().find(other.id.as_string());
  const tuple_handler &th = converter_.get_tuple_handler();
  if (
    !rows || !others || rows->empty() || others->empty() ||
    !std::all_of(
      rows->begin(),
      rows->end(),
      [&](const auto &e) { return th.is_tuple_type(e.second); }) ||
    !std::all_of(others->begin(), others->end(), [](const auto &e) {
      return type_handler::is_list_type(e.second);
    }))
    return tuples;
  std::vector<exprt> lists;
  for (std::size_t i = 0; i < rows->size(); ++i)
  {
    const exprt at = build_list_at_call(
      build_symbol(tuples), from_integer(BigInt(i), size_type()), list_value_);
    const exprt row = build_list_from_tuple(
      converter_, extract_pyobject_value(at, (*rows)[i].second), list_value_);
    build_mark_tuple_call(row);
    lists.push_back(row);
  }
  return *converter_.find_symbol(
    build_list_from_exprs(lists).identifier().as_string());
}

// A tuple struct searched for in a list of tuples stored as marked lists, as
// tuples of different sizes are, built as one of them; nil otherwise.
exprt python_list::tuple_as_marked_list(const exprt &item, const exprt &list)
{
  if (!tuple_handler::is_tuple_type(item.type()) || !list.is_symbol())
    return nil_exprt();
  const auto *rows = elem_types().find(list.identifier().as_string());
  if (
    !rows || rows->empty() ||
    !std::all_of(rows->begin(), rows->end(), [](const auto &e) {
      return type_handler::is_list_type(e.second);
    }))
    return nil_exprt();
  const exprt row = build_list_from_tuple(converter_, item, list_value_);
  build_mark_tuple_call(row);
  return row;
}

// Lists, tuples, dicts and class instances share one element type id, so the
// model can only tell a nested list from them by what the frontend recorded.
bool python_list::holds_list_lookalike(
  const std::string &list_id,
  bool if_unrecorded,
  int depth) const
{
  const auto *recorded = elem_types().find(list_id);
  if (!recorded || depth <= 0)
    return if_unrecorded;
  const type_handler &th = converter_.get_type_handler();
  return std::any_of(recorded->begin(), recorded->end(), [&](const auto &e) {
    if (type_handler::is_list_type(e.second))
      return e.first.empty()
               ? if_unrecorded
               : holds_list_lookalike(e.first, if_unrecorded, depth - 1);
    // None is stored with size 0, which the model already skips.
    return !type_utils::is_none_type(e.second) &&
           th.type_to_string(e.second).empty();
  });
}

bool python_list::compares_as_lists(
  const exprt &item,
  const symbolt &item_copy,
  const exprt &list) const
{
  const int depth = get_list_compare_depth();
  return type_handler::is_list_type(item_copy.get_type()) && list.is_symbol() &&
         !holds_list_lookalike(list.identifier().as_string(), true, depth) &&
         !(item.is_symbol() &&
           holds_list_lookalike(item.identifier().as_string(), false, depth));
}

exprt python_list::call_list_model(
  const std::string &model,
  const typet &type,
  const exprt &item,
  const exprt &list,
  const nlohmann::json &node)
{
  const symbolt *func = converter_.symbol_table().find_symbol(model);
  assert(func);
  symbolt &ret =
    converter_.create_tmp_symbol(node, "list_model_ret", type, gen_zero(type));
  converter_.add_instruction(code_declt(build_symbol(ret)));

  const type_handler &th = converter_.get_type_handler();

  // The inner lists' element types are not recorded, so keep list_eq's
  // int/float path open: [1] in [[1.0]] holds in Python.
  code_function_callt call;
  call.function() = build_symbol(*func);
  call.lhs() = build_symbol(ret);
  call.arguments() = {
    list,
    item,
    th.tagged_scalar_type_id(list.type()),
    from_integer(get_list_compare_depth(), size_type()),
    th.tagged_scalar_type_id(double_type())};
  call.type() = type;
  call.location() = converter_.get_location_from_decl(node);
  converter_.add_instruction(call);
  return build_symbol(ret);
}

exprt python_list::list_needle(
  const exprt &item,
  const symbolt &item_copy,
  const exprt &list)
{
  if (compares_as_lists(item, item_copy, list))
    return build_symbol(item_copy);
  return tuple_as_marked_list(item, list);
}

exprt python_list::find_number(
  const exprt &item,
  const exprt &list,
  const std::string &operation,
  const locationt &loc,
  const exprt &start,
  const exprt &end)
{
  return call_number_model(
    "c:@F@__ESBMC_list_find_number", item, list, operation, loc, {start, end});
}

exprt python_list::call_number_model(
  const std::string &model,
  const exprt &item,
  const exprt &list,
  const std::string &operation,
  const locationt &loc,
  const std::vector<exprt> &bounds)
{
  refuse_skipped_eq(list, item, operation, loc);
  const symbolt *func = converter_.symbol_table().find_symbol(model);
  assert(func);

  // A bool is stored as an int, the width list_push gives it.
  const bool is_float = type_utils::scalar_kind(item.type()) == double_type2();
  const typet value_type = is_float ? double_type() : long_long_int_type();
  symbolt &value =
    converter_.create_tmp_symbol(list_value_, "$number$", value_type, exprt());
  code_declt decl(build_symbol(value));
  decl.location() = loc;
  converter_.add_instruction(decl);
  code_assignt assign(
    build_symbol(value),
    build_typecast(to_value_expr(item, converter_.name_space()), value_type));
  assign.location() = loc;
  converter_.add_instruction(assign);

  symbolt &index = converter_.create_tmp_symbol(
    list_value_, "$number_index$", size_type(), gen_zero(size_type()));
  code_declt index_decl(build_symbol(index));
  index_decl.location() = loc;
  converter_.add_instruction(index_decl);

  const type_handler &th = converter_.get_type_handler();
  code_function_callt call;
  call.function() = build_symbol(*func);
  call.lhs() = build_symbol(index);
  call.arguments() = {
    list,
    build_address_of(build_symbol(value)),
    gen_boolean(is_float),
    th.tagged_scalar_type_id(long_long_int_type()),
    th.tagged_scalar_type_id(double_type()),
    th.tagged_scalar_type_id(bool_type())};
  call.arguments().insert(call.arguments().end(), bounds.begin(), bounds.end());
  call.type() = size_type();
  call.location() = loc;
  converter_.add_instruction(call);
  return build_symbol(index);
}

exprt python_list::is_absent(const exprt &index)
{
  const constant_exprt size_max(
    power(2, bv_width(size_type())) - 1, size_type());
  return build_equal(index, size_max);
}

void python_list::refuse_skipped_eq(
  const exprt &list,
  const exprt &item,
  const std::string &operation,
  const locationt &loc)
{
  const std::string id =
    list.is_symbol() ? list.identifier().as_string() : std::string();
  const symbolt *sym = converter_.find_symbol(id);
  const std::vector<std::string> dunders =
    sym && sym->is_set ? std::vector<std::string>{"__hash__", "__eq__"}
                       : std::vector<std::string>{"__eq__"};
  converter_.refuse_skipped_dunder(item.type(), dunders, operation, loc) ||
    converter_.refuse_skipped_element_dunder(id, dunders, operation, loc);
}

/// Whether \p node reads \p name other than as `name[i]`, `name.method()`,
/// `len(name)`, a comparison operand or a loop iterable: such a read may bind
/// another name to the list, whose changes the element types do not record.
static bool may_alias(
  const nlohmann::json &node,
  const std::string &name,
  bool safe = false)
{
  // (role, field) of the children that read the list without sharing it. A
  // call's role names its callee, and an attribute is safe only as one.
  static const std::set<std::pair<std::string, std::string>> safe_fields = {
    {"Subscript", "value"},
    {"Compare", "left"},
    {"Compare", "comparators"},
    {"For", "iter"},
    {"comprehension", "iter"},
    {"Call:Attribute", "func"},
    {"Call:len", "args"},
    {"Attribute", "value"}};
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const auto &child) {
      return may_alias(child, name, safe);
    });
  if (!node.is_object())
    return false;
  std::string role = node.value("_type", "");
  if (role == "Name")
    return !safe && node.value("id", "") == name &&
           node["ctx"].value("_type", "") == "Load";
  if (role == "Call")
  {
    const nlohmann::json &func = node["func"];
    role += ":" + (func.value("_type", "") == "Name" ? func.value("id", "")
                                                     : func.value("_type", ""));
  }
  else if (role == "Attribute" && !safe)
    role.clear();
  for (const auto &[field, child] : node.items())
    if (
      child.is_structured() &&
      may_alias(child, name, safe_fields.count({role, field}) != 0))
      return true;
  return false;
}

bool python_list::may_equal_other_number_type(
  const exprt &item,
  const exprt &list) const
{
  // Not type_handler::is_numeric_scalar_type: the model holds an int in 64
  // bits, which would truncate a wider one.
  const std::vector<typet> number_types = {
    long_long_int_type(), double_type(), bool_type()};
  if (
    std::find(number_types.begin(), number_types.end(), item.type()) ==
    number_types.end())
    return false;
  if (!list.is_symbol())
    return true;
  const std::string id = list.identifier().as_string();
  // A parameter's element types come from one call site's argument, and do
  // not follow that argument's aliases.
  const symbolt *sym = converter_.find_symbol(id);
  return (sym && sym->is_parameter) ||
         elem_types().uniform_element_type(id) != item.type() ||
         may_alias(converter_.ast(), id.substr(id.rfind('@') + 1));
}

bool python_list::compares_optional_str(const exprt &item, const exprt &list)
  const
{
  const auto str_or_none = [](const typet &t) {
    return type_utils::is_string_type(t) || type_utils::is_none_type(t);
  };
  if (!str_or_none(item.type()) || converter_.may_hold_nul_str())
    return false;
  bool optional = type_utils::is_optional_str_pointer(item.type());
  const auto *recorded = list.is_symbol()
                           ? elem_types().find(list.identifier().as_string())
                           : nullptr;
  if (!recorded)
    return optional;
  for (const auto &entry : *recorded)
  {
    if (!str_or_none(entry.second))
      return false;
    optional = optional || type_utils::is_optional_str_pointer(entry.second);
  }
  return optional;
}

exprt python_list::contains_optional_str(const exprt &item, const exprt &list)
{
  const locationt loc = converter_.get_location_from_decl(list_value_);
  const exprt value = to_value_expr(item, converter_.name_space());
  symbolt &item_sym = converter_.create_tmp_symbol(
    list_value_, "$str_item$", value.type(), value);
  code_declt item_decl(build_symbol(item_sym));
  item_decl.copy_to_operands(value);
  item_decl.location() = loc;
  converter_.add_instruction(item_decl);

  symbolt &ret = converter_.create_tmp_symbol(
    list_value_,
    "contains_tmp",
    bool_type(),
    migrate_expr_back(gen_false_expr()));
  code_declt ret_decl(build_symbol(ret));
  ret_decl.location() = loc;
  converter_.add_instruction(ret_decl);

  const symbolt *func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_contains_opt_str");
  assert(func);
  const type_handler &th = converter_.get_type_handler();
  const typet char_ptr = pointer_typet(char_type());
  code_function_callt call;
  call.function() = build_symbol(*func);
  call.lhs() = build_symbol(ret);
  call.arguments() = {
    list,
    build_typecast(
      converter_.get_string_handler().get_array_base_address(
        build_symbol(item_sym)),
      char_ptr),
    th.tagged_scalar_type_id(pointer_typet(empty_typet())),
    th.tagged_scalar_type_id(char_ptr)};
  call.type() = bool_type();
  call.location() = loc;
  converter_.add_instruction(call);
  return build_symbol(ret);
}

exprt python_list::contains(const exprt &item, const exprt &list)
{
  if (compares_optional_str(item, list))
    return contains_optional_str(item, list);
  if (!may_equal_other_number_type(item, list))
    return contains_same_type(item, list);
  return not_exprt(is_absent(find_number(
    item, list, "'in'", converter_.get_location_from_decl(list_value_))));
}

exprt python_list::contains_same_type(const exprt &item, const exprt &list)
{
  refuse_skipped_eq(
    list, item, "'in'", converter_.get_location_from_decl(list_value_));

  // Get type and size information for the item
  list_elem_info item_info = get_list_element_info(list_value_, item);

  if (
    const exprt needle = list_needle(item, *item_info.elem_symbol, list);
    !needle.is_nil())
    return call_list_model(
      "c:@F@__ESBMC_list_contains_list",
      bool_type(),
      needle,
      list,
      list_value_);

  // Find the list_contains function
  const symbolt *list_contains_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_contains");
  assert(list_contains_func);

  // Create a temporary variable to store the result
  symbolt &contains_ret = converter_.create_tmp_symbol(
    list_value_,
    "contains_tmp",
    bool_type(),
    migrate_expr_back(gen_false_expr())); // V.3
  code_declt contains_ret_decl(build_symbol(contains_ret));
  converter_.add_instruction(contains_ret_decl);

  // Build the function call as a statement
  code_function_callt contains_call;
  contains_call.function() = build_symbol(*list_contains_func);
  contains_call.lhs() = build_symbol(contains_ret);

  // Pass the list directly
  contains_call.arguments().push_back(list);

  // The model (__ESBMC_list_contains) compares *item against *elem->value, i.e.
  // it expects `item` to *point to* the search value. A string/None element is
  // stored as the pointer value itself in elem->value, so a char*/_Bool* item
  // is passed by value to match. But a user-class instance is stored as a
  // `Class*` slot (8 bytes), so the search value IS that pointer: passing the
  // `Class*` by value would make the model dereference it and compare the
  // pointee struct's first word instead, so `obj in [obj]` wrongly returns
  // False (#4805). Pass its address, like the value-type path, so *item
  // recovers the stored `Class*`. A void* item (an instance whose class was
  // erased, e.g. read through an unannotated parameter) carries the hash and
  // width of that slot, so it takes the address too unless the registry below
  // recovers it as a string (#4780).
  const typet &item_type = item_info.elem_symbol->get_type();
  const bool erased_item = python_expr::is_void_pointer(item_type);
  bool item_by_value = item_type.is_pointer() && !erased_item &&
                       !converter_.is_user_class_pointer(item_type);

  exprt item_sym = build_symbol(*item_info.elem_symbol);

  // For void/char pointers from iteration, use stored type info from list
  exprt type_hash = build_symbol(*item_info.elem_type_sym);
  exprt elem_size = item_info.elem_size;

  // void* items (e.g. a loop variable over a string list) need the stored
  // char-array type_id and runtime length recovered from the registry.
  // The lookup is keyed by symbol name, so non-symbol receivers cannot carry
  // void* elements; skipping them is sound.
  if (erased_item && list.is_symbol())
  {
    const std::string &list_name = list.identifier().as_string();
    const auto *recorded = elem_types().find(list_name);

    if (recorded)
    {
      // Look for a string array type (char array) in the list
      for (const auto &stored_entry : *recorded)
      {
        const typet &stored_type = stored_entry.second;

        // Check if stored type is a char array (string)
        if (
          stored_type.is_array() &&
          type_utils::is_char_storage(stored_type.subtype()))
        {
          // Use the stored string array type instead of void pointer type
          const type_handler type_handler_ = converter_.get_type_handler();
          const std::string stored_type_name =
            type_handler_.type_to_string(stored_type);

          constant_exprt stored_hash(size_type());
          stored_hash.set_value(integer2binary(
            std::hash<std::string>{}(stored_type_name),
            config.ansi_c.address_width));
          type_hash = stored_hash;
          item_by_value = true;

          // Use strlen for void* strings from iteration
          const symbolt *strlen_symbol =
            converter_.symbol_table().find_symbol("c:@F@strlen");
          if (strlen_symbol)
          {
            // Call strlen to get actual string length
            symbolt &strlen_result = converter_.create_tmp_symbol(
              list_value_,
              "$strlen_result$",
              size_type(),
              gen_zero(size_type()));
            code_declt strlen_decl(build_symbol(strlen_result));
            strlen_decl.location() = item_info.location;
            converter_.add_instruction(strlen_decl);

            code_function_callt strlen_call;
            strlen_call.function() = build_symbol(*strlen_symbol);
            strlen_call.lhs() = build_symbol(strlen_result);
            strlen_call.arguments().push_back(
              build_symbol(*item_info.elem_symbol));
            strlen_call.type() = size_type();
            strlen_call.location() = item_info.location;
            converter_.add_instruction(strlen_call);

            // Add 1 for null terminator: size = strlen(s) + 1. strlen_result
            // is a synthetic size_type symbol, so build it in IREP2 (V.3).
            elem_size = build_add(
              build_symbol(strlen_result),
              from_integer(1, strlen_result.get_type()),
              strlen_result.get_type());
          }

          break; // Found string array type, use it
        }
      }

      // An Any item holds an int as a pointer value, which the model would
      // compare under the hash of void*. Read it as the int element type.
      const typet uniform_elem = elem_types().uniform_element_type(list_name);
      if (
        !item_by_value &&
        is_bv_type(python_expr::scalar_probe_type(uniform_elem)))
      {
        const typecast_exprt int_value(item_sym, uniform_elem);
        symbolt &int_item = converter_.create_tmp_symbol(
          list_value_, "$any_int_item$", uniform_elem, int_value);
        code_declt int_item_decl(build_symbol(int_item));
        int_item_decl.copy_to_operands(int_value);
        int_item_decl.location() = item_info.location;
        converter_.add_instruction(int_item_decl);
        item_sym = build_symbol(int_item);
        constant_exprt int_hash(size_type());
        int_hash.set_value(integer2binary(
          std::hash<std::string>{}(
            converter_.get_type_handler().type_to_string(uniform_elem)),
          config.ansi_c.address_width));
        type_hash = int_hash;
        elem_size =
          from_integer(type_byte_size(migrate_type(uniform_elem)), size_type());
      }
    }
  }

  contains_call.arguments().push_back(
    item_by_value ? item_sym : build_address_of(item_sym));
  contains_call.arguments().push_back(type_hash);
  contains_call.arguments().push_back(elem_size);

  contains_call.type() = bool_type();
  contains_call.location() = converter_.get_location_from_decl(list_value_);
  converter_.add_instruction(contains_call);

  // V.3: build `contains_ret == true` in IREP2.
  return migrate_expr_back(
    equality2tc(symbol_expr2tc(contains_ret), gen_true_expr()));
}

// list.count(x) / list.index(x): both pass (list, &value, type_id, size) to a
// C model that walks the list comparing elements (same plumbing as remove), and
// return a size_t value. `func_id` selects the model; the only difference is
// index() asserts the element is present (handled inside the model).
exprt python_list::build_count_index_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &elem,
  const std::string &func_id)
{
  list_elem_info elem_info = get_list_element_info(op, elem);
  refuse_skipped_eq(
    build_symbol(list), elem, "list.count()", elem_info.location);
  if (
    const exprt needle =
      list_needle(elem, *elem_info.elem_symbol, build_symbol(list));
    !needle.is_nil())
    return call_list_model(
      "c:@F@__ESBMC_list_count_list",
      size_type(),
      needle,
      build_symbol(list),
      op);

  const symbolt *func = converter_.symbol_table().find_symbol(func_id);
  if (!func)
    throw std::runtime_error(func_id + " function not found in symbol table");

  exprt element_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
    is_pointer_type(sym_type) &&
    type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
    element_arg = build_symbol(*elem_info.elem_symbol);
  else
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));

  // Args: (list, &value-or-ptr, type_id, size) — same shape as the remove call.
  exprt call = build_call_expr(
    *func,
    size_type(),
    {build_symbol(list),
     element_arg,
     build_symbol(*elem_info.elem_type_sym),
     elem_info.elem_size});
  call.location() = elem_info.location;

  return call;
}

exprt python_list::build_count_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &elem)
{
  if (may_equal_other_number_type(elem, build_symbol(list)))
    return call_number_model(
      "c:@F@__ESBMC_list_count_number",
      elem,
      build_symbol(list),
      "list.count()",
      converter_.get_location_from_decl(op));
  return build_count_index_list_call(list, op, elem, "c:@F@__ESBMC_list_count");
}

/// Raises a catchable ValueError when list.index() found nothing.
exprt python_list::raise_if_absent(const exprt &index, const locationt &loc)
{
  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "ValueError", "list.index(x): x not in list");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);

  code_ifthenelset guard;
  guard.cond() = is_absent(index);
  guard.then_case() = throw_code;
  guard.location() = loc;
  guard.location().property("skipped");
  converter_.add_instruction(guard);
  return index;
}

exprt python_list::build_index_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &elem)
{
  if (may_equal_other_number_type(elem, build_symbol(list)))
  {
    const locationt loc = converter_.get_location_from_decl(op);
    return raise_if_absent(
      find_number(elem, build_symbol(list), "list.index()", loc), loc);
  }

  // list.index(x): locate x with the non-asserting try_find_index (returns
  // SIZE_MAX when absent) and raise a ValueError from the frontend on the
  // not-found path, so `try/except ValueError` can catch it; an assertion in
  // the model could not be caught. Mirrors the dict KeyError and list.remove
  // ValueError lowerings.
  list_elem_info elem_info = get_list_element_info(op, elem);
  refuse_skipped_eq(
    build_symbol(list), elem, "list.index()", elem_info.location);
  if (
    const exprt needle =
      list_needle(elem, *elem_info.elem_symbol, build_symbol(list));
    !needle.is_nil())
    return raise_if_absent(
      call_list_model(
        "c:@F@__ESBMC_list_find_list",
        size_type(),
        needle,
        build_symbol(list),
        op),
      elem_info.location);

  const symbolt *find_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_try_find_index");
  if (!find_func)
    throw std::runtime_error(
      "__ESBMC_list_try_find_index function not found in symbol table");

  exprt element_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
    is_pointer_type(sym_type) &&
    type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
    element_arg = build_symbol(*elem_info.elem_symbol);
  else
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));

  symbolt &idx = converter_.create_tmp_symbol(
    op, "index_ret", size_type(), gen_zero(size_type()));
  code_declt idx_decl(build_symbol(idx));
  idx_decl.location() = elem_info.location;
  converter_.add_instruction(idx_decl);

  code_function_callt find_call;
  find_call.function() = build_symbol(*find_func);
  find_call.lhs() = build_symbol(idx);
  find_call.arguments().push_back(build_symbol(list));
  find_call.arguments().push_back(element_arg);
  find_call.arguments().push_back(build_symbol(*elem_info.elem_type_sym));
  find_call.arguments().push_back(elem_info.elem_size);
  find_call.type() = size_type();
  find_call.location() = elem_info.location;
  converter_.add_instruction(find_call);

  return raise_if_absent(build_symbol(idx), elem_info.location);
}

exprt python_list::build_index_range_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &elem,
  const exprt &start,
  const exprt &end)
{
  if (may_equal_other_number_type(elem, build_symbol(list)))
  {
    const locationt loc = converter_.get_location_from_decl(op);
    return raise_if_absent(
      find_number(elem, build_symbol(list), "list.index()", loc, start, end),
      loc);
  }

  list_elem_info elem_info = get_list_element_info(op, elem);
  refuse_skipped_eq(
    build_symbol(list), elem, "list.index()", elem_info.location);

  const symbolt *func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_index_range");
  if (!func)
    throw std::runtime_error(
      "__ESBMC_list_index_range function not found in symbol table");

  exprt element_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
    is_pointer_type(sym_type) &&
    type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
    element_arg = build_symbol(*elem_info.elem_symbol);
  else
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));

  // Args: (list, &value-or-ptr, type_id, size, start, end). The start/end
  // Python ints are cast to the model's int64_t parameters by the call. The
  // model returns SIZE_MAX when the element is absent in l[start:end]; raise a
  // ValueError from the frontend on that path so try/except ValueError can
  // catch it, mirroring the dict KeyError and list.remove ValueError lowerings.
  symbolt &idx =
    converter_.create_tmp_symbol(op, "index_range_ret", size_type(), exprt());
  code_declt idx_decl(build_symbol(idx));
  idx_decl.location() = elem_info.location;
  converter_.add_instruction(idx_decl);

  code_function_callt find_call;
  find_call.function() = build_symbol(*func);
  find_call.lhs() = build_symbol(idx);
  find_call.arguments().push_back(build_symbol(list));
  find_call.arguments().push_back(element_arg);
  find_call.arguments().push_back(build_symbol(*elem_info.elem_type_sym));
  find_call.arguments().push_back(elem_info.elem_size);
  find_call.arguments().push_back(start);
  find_call.arguments().push_back(end);
  find_call.type() = size_type();
  find_call.location() = elem_info.location;
  converter_.add_instruction(find_call);

  return raise_if_absent(build_symbol(idx), elem_info.location);
}
