#include "python_dict_internal.h"
#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/function_call/expr.h>

using namespace python_expr;

namespace
{
// True when `node` is a call to the built-in range(): range(stop),
// range(start, stop), or range(start, stop, step).
bool is_range_call(const nlohmann::json &node)
{
  return node.contains("_type") && node["_type"] == "Call" &&
         node.contains("func") && node["func"].contains("_type") &&
         node["func"]["_type"] == "Name" && node["func"].contains("id") &&
         node["func"]["id"] == "range" && node.contains("args");
}

// Whether the constant keys @p a and @p b, as dict_key_id spells them, are one
// key: 1, 1.0 and True compare equal and hash alike.
bool same_constant_key(const std::string &a, const std::string &b)
{
  if (a.empty() || b.empty())
    return false;
  const nlohmann::json x = nlohmann::json::parse(a);
  const nlohmann::json y = nlohmann::json::parse(b);
  const auto number = [](const nlohmann::json &v) {
    return v.is_boolean() ? double(v.get<bool>()) : v.get<double>();
  };
  const auto numeric = [](const nlohmann::json &v) {
    return v.is_number() || v.is_boolean();
  };
  if (numeric(x) && numeric(y))
    return number(x) == number(y);
  return x == y;
}

// Whether @p key is a constant, a negated one or a tuple of them.
bool is_literal_key(const nlohmann::json &key)
{
  const std::string kind = key.value("_type", "");
  if (kind == "UnaryOp")
    return is_literal_key(key["operand"]);
  if (kind == "Tuple")
    return std::all_of(key["elts"].begin(), key["elts"].end(), is_literal_key);
  return kind == "Constant";
}
} // namespace

exprt python_dict_handler::get_dict_literal(const nlohmann::json &element)
{
  if (!is_dict_literal(element))
    throw std::runtime_error("Expected Dict literal");

  // For nested dictionaries, we need to create a temporary variable
  // because the dict needs to exist as a concrete symbol to be used as a value
  locationt location = converter_.get_location_from_decl(element);

  // Generate unique name based on location
  std::string dict_name = generate_unique_dict_name(element, location);

  struct_typet dict_type = get_dict_struct_type();

  // Create a temporary symbol for this dict literal
  symbolt &dict_sym =
    converter_.create_tmp_symbol(element, dict_name, dict_type, exprt());

  code_declt dict_decl(build_symbol(dict_sym));
  dict_decl.location() = location;
  converter_.add_instruction(dict_decl);

  // Initialize the dictionary with its literal values
  create_dict_from_literal(element, build_symbol(dict_sym));

  // Return the symbol expression pointing to the initialized dictionary
  return build_symbol(dict_sym);
}

/// Stores the pair \p key: \p value of a comprehension into \p dict. A key
/// or value that raises (#9838) stores nothing: the pair is the raise.
void python_dict_handler::store_comprehension_pair(
  const exprt &dict,
  const exprt &key,
  const exprt &value,
  const locationt &location,
  const nlohmann::json &element,
  code_blockt &pair_block)
{
  const exprt *raised = python_frontend::raised_condition(key);
  if (!raised)
    raised = python_frontend::raised_condition(value);
  if (!raised)
  {
    handle_dict_subscript_assign(
      dict, key, value, location, element, pair_block);
    return;
  }
  codet raise("expression");
  raise.copy_to_operands(*raised);
  raise.location() = location;
  pair_block.copy_to_operands(raise);
}

exprt python_dict_handler::get_dict_comprehension(const nlohmann::json &element)
{
  if (!element.contains("generators") || element["generators"].empty())
    throw std::runtime_error("DictComp missing generators clause");

  if (element["generators"].size() != 1)
    throw std::runtime_error("Only single-generator DictComp is supported");

  const auto &generator = element["generators"][0];
  const auto &target = generator["target"];
  const auto &iter = generator["iter"];

  locationt location = converter_.get_location_from_decl(element);
  std::string dict_name = generate_unique_dict_name(element, location);
  struct_typet dict_type = get_dict_struct_type();
  typet list_type = type_handler_.get_list_type();

  symbolt &dict_sym =
    converter_.create_tmp_symbol(element, dict_name, dict_type, exprt());
  code_declt dict_decl(build_symbol(dict_sym));
  dict_decl.location() = location;
  converter_.add_instruction(dict_decl);

  // Start with an empty dict and fill it inside the comprehension loop
  nlohmann::json empty_dict = element;
  empty_dict["_type"] = "Dict";
  empty_dict["keys"] = nlohmann::json::array();
  empty_dict["values"] = nlohmann::json::array();
  create_dict_from_literal(empty_dict, build_symbol(dict_sym));

  // A dict comprehension over range(...) with a non-constant bound, e.g.
  // {k: v for i in range(n)}. Materialising range(n) into a backing list only
  // sets the list size and leaves its elements nondeterministic (see #5222 /
  // python_list::handle_symbolic_range), so reading them back as the
  // comprehension target produced wrong keys. Iterate via a counter whose
  // value IS the range element instead, mirroring the for-loop-over-range
  // counter lowering that list comprehensions already use. Constant ranges keep
  // the existing concrete-materialisation path (which works), and ranges with
  // an explicit step fall through too (the step direction would change the
  // loop condition).
  if (target["_type"] == "Name" && is_range_call(iter))
  {
    const auto &range_args = iter["args"];
    auto is_const_int_arg = [](const nlohmann::json &arg) {
      if (arg.contains("_type") && arg["_type"] == "Constant")
        return true;
      return arg.contains("_type") && arg["_type"] == "UnaryOp" &&
             arg.contains("operand") && arg["operand"].contains("_type") &&
             arg["operand"]["_type"] == "Constant";
    };
    const bool all_const =
      std::all_of(range_args.begin(), range_args.end(), is_const_int_arg);
    if ((range_args.size() == 1 || range_args.size() == 2) && !all_const)
      return build_range_dict_comprehension(element, generator, dict_sym);
  }

  exprt iterable_expr = converter_.get_expr(iter);
  // If the iterable comes from a call such as range(...), store it first so
  // the loop can reuse the same list on each iteration
  if (
    iterable_expr.is_code() &&
    iterable_expr.get("statement") == "function_call" &&
    type_handler::is_list_type(
      to_code_function_call(to_code(iterable_expr)).type()))
  {
    const code_function_callt &call =
      to_code_function_call(to_code(iterable_expr));
    symbolt &tmp_var_symbol = converter_.create_tmp_symbol(
      element, "$dictcomp_iter$", list_type, gen_zero(list_type));

    code_declt tmp_var_decl(build_symbol(tmp_var_symbol));
    tmp_var_decl.location() = location;
    converter_.add_instruction(tmp_var_decl);

    code_function_callt new_call;
    new_call.function() = call.function();
    new_call.arguments() = call.arguments();
    new_call.lhs() = build_symbol(tmp_var_symbol);
    new_call.type() = list_type;
    new_call.location() = location;
    converter_.add_instruction(new_call);

    iterable_expr = build_symbol(tmp_var_symbol);
  }

  // A tuple target (`{k: v for a, b in pairs}`) iterates a list of tuples and
  // unpacks each element into the component names. Hold the element in a temp
  // of the tuple's struct type and let tuple_handler::handle_tuple_unpacking
  // emit the per-component assignments (the same path `a, b = t` uses), so the
  // key/value expressions see the unpacked names.
  const bool is_tuple_target = (target["_type"] == "Tuple");
  typet tuple_elem_type;
  if (is_tuple_target)
  {
    if (!iterable_expr.is_symbol())
      throw std::runtime_error(
        "DictComp tuple target requires a named list of tuples");
    tuple_elem_type = converter_.name_space().follow(
      converter_.get_element_type_registry().element_type(
        iterable_expr.identifier().as_string(), 0));
    if (!converter_.get_tuple_handler().is_tuple_type(tuple_elem_type))
      throw std::runtime_error(
        "DictComp tuple target requires iterating a list of tuples");
  }
  else if (target["_type"] != "Name")
    throw std::runtime_error("Only simple targets are supported in DictComp");

  std::string loop_var_name =
    is_tuple_target ? "$dictcomp_tuple$" : target["id"].get<std::string>();
  symbol_id loop_var_sid = converter_.create_symbol_id();
  loop_var_sid.set_object(loop_var_name);

  // Infer the comprehension target's element type. Defaulting to any_type()
  // boxes the loop variable's value through the raw dynamic backing store,
  // whose alignment ESBMC cannot prove when a later dict lookup reads the key
  // as a 64-bit word in __ESBMC_values_equal (dereference-alignment failure).
  // Mirror the subscript read used by the desugared for-loop: take the element
  // type from the element-type registry and only fall back to any_type() when
  // it cannot be determined, so no currently-working case regresses.
  typet loop_var_type = any_type();
  bool mixed_numeric = false;
  if (is_tuple_target)
  {
    // The temp holds the element tuple; component reads come from unpacking.
    loop_var_type = tuple_elem_type;
  }
  else if (
    iter.contains("_type") && iter["_type"] == "Call" &&
    iter.contains("func") && iter["func"].contains("_type") &&
    iter["func"]["_type"] == "Name" && iter["func"].contains("id") &&
    iter["func"]["id"] == "range")
  {
    // range(...) produces integers, so keep the loop variable in the
    // same type used later by dict lookups
    loop_var_type = long_long_int_type();
  }
  else if (iterable_expr.is_symbol())
  {
    // numeric_element_type() is non-throwing: it returns the common numeric
    // element type (double for an int/float mix), or an empty typet() when the
    // list is unknown, empty, or contains any non-numeric / mixed-width
    // element. Restricting specialisation to all-numeric lists keeps the read
    // sound and leaves every other case on the previous any_type() path (no
    // regression).
    const std::string list_id = iterable_expr.identifier().as_string();
    typet num =
      converter_.get_element_type_registry().numeric_element_type(list_id);
    if (num != typet())
    {
      loop_var_type = num;
      mixed_numeric =
        converter_.get_element_type_registry().has_mixed_numeric(list_id);
    }
  }

  symbolt loop_var_symbol = converter_.create_symbol(
    location.get_file().as_string(),
    loop_var_name,
    loop_var_sid.to_string(),
    location,
    loop_var_type);
  loop_var_symbol.lvalue = true;
  loop_var_symbol.file_local = true;
  loop_var_symbol.is_extern = false;
  symbolt *loop_var =
    converter_.symbol_table().move_symbol_to_context(loop_var_symbol);

  symbolt &index_var = converter_.create_tmp_symbol(
    element, "$dictcomp_i$", size_type(), gen_zero(size_type()));
  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  converter_.add_instruction(index_decl);

  code_assignt index_init(build_symbol(index_var), gen_zero(size_type()));
  index_init.location() = location;
  converter_.add_instruction(index_init);

  exprt length_expr;
  if (type_handler::is_list_type(iterable_expr.type()))
  {
    const symbolt *size_func =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
    if (!size_func)
      throw std::runtime_error("__ESBMC_list_size not found in symbol table");

    symbolt &length_var = converter_.create_tmp_symbol(
      element, "$dictcomp_len$", size_type(), gen_zero(size_type()));
    code_declt length_decl(build_symbol(length_var));
    length_decl.location() = location;
    converter_.add_instruction(length_decl);

    code_function_callt size_call;
    size_call.function() = build_symbol(*size_func);
    size_call.arguments().push_back(
      iterable_expr.type().is_pointer() ? iterable_expr
                                        : build_address_of(iterable_expr));
    size_call.lhs() = build_symbol(length_var);
    size_call.type() = size_type();
    size_call.location() = location;
    converter_.add_instruction(size_call);

    length_expr = build_symbol(length_var);
  }
  else
  {
    throw std::runtime_error(
      "Unsupported iterable type in DictComp: " +
      iterable_expr.type().id_string());
  }

  python_list list_handler(converter_, element);
  code_blockt loop_body;

  // Read the current element from the list and assign it to the
  // comprehension target before evaluating key and value
  exprt current_element = list_handler.build_list_at_call(
    iterable_expr, build_symbol(index_var), element);
  current_element = list_handler.extract_pyobject_value(
    current_element, loop_var_type, mixed_numeric);

  code_assignt loop_var_assign(build_symbol(*loop_var), current_element);
  loop_var_assign.location() = location;
  loop_body.copy_to_operands(loop_var_assign);

  // For a tuple target, unpack the element tuple held in the temp into the
  // component names (a, b) so the key/value expressions can reference them.
  if (is_tuple_target)
  {
    exprt tuple_value = build_symbol(*loop_var);
    converter_.get_tuple_handler().handle_tuple_unpacking(
      element, target, tuple_value, loop_body);
  }

  // Keep current_block redirected to pair_block, which runs in the loop where
  // the filter lets the pair through, across the whole pair build:
  // get_expr, contains(), get_list_element_info() and other helpers used by
  // handle_dict_subscript_assign emit DECL/ASSIGN side effects via
  // add_instruction(), which targets current_block. Restoring too early would
  // hoist the contains check and the key/value temporaries out of the loop,
  // freezing them at their pre-loop values and leaving the dict empty.
  code_blockt *saved_block = converter_.current_block;
  code_blockt pair_block;
  converter_.current_block = &pair_block;
  exprt key_expr = converter_.get_expr(element["key"]);
  exprt value_expr = converter_.get_expr(element["value"]);

  // Reuse the normal dict assignment path for each generated pair
  store_comprehension_pair(
    build_symbol(dict_sym),
    key_expr,
    value_expr,
    location,
    element,
    pair_block);
  converter_.current_block = saved_block;

  if (generator.contains("ifs") && !generator["ifs"].empty())
  {
    // Dict comprehensions may include filters such as
    // {k: v for x in xs if cond1 if cond2}
    // V.3: build the comprehension filter and-fold in IREP2. The outer guard
    // guarantees at least one clause, so no `true` sentinel is needed.
    expr2tc combined2;
    bool first = true;
    for (const auto &if_clause : generator["ifs"])
    {
      expr2tc c2;
      migrate_expr(converter_.get_expr(if_clause), c2);
      combined2 = first ? c2 : and2tc(combined2, c2);
      first = false;
    }
    exprt combined_condition = migrate_expr_back(combined2);

    codet if_stmt;
    if_stmt.set_statement("ifthenelse");
    if_stmt.copy_to_operands(combined_condition, pair_block);
    if_stmt.location() = location;
    loop_body.copy_to_operands(if_stmt);
  }
  else
  {
    loop_body.copy_to_operands(pair_block);
  }

  // V.3: build index + 1 and index < length in IREP2.
  exprt increment =
    build_add(build_symbol(index_var), gen_one(size_type()), size_type());
  code_assignt index_increment(build_symbol(index_var), increment);
  index_increment.location() = location;
  loop_body.copy_to_operands(index_increment);

  exprt loop_condition = build_less_than(build_symbol(index_var), length_expr);

  codet while_stmt;
  while_stmt.set_statement("while");
  while_stmt.copy_to_operands(loop_condition, loop_body);
  while_stmt.location() = location;
  converter_.add_instruction(while_stmt);

  return build_symbol(dict_sym);
}

exprt python_dict_handler::build_range_dict_comprehension(
  const nlohmann::json &element,
  const nlohmann::json &generator,
  symbolt &dict_sym)
{
  locationt location = converter_.get_location_from_decl(element);
  const auto &target = generator["target"];
  const auto &iter = generator["iter"];
  const auto &range_args = iter["args"];
  const typet idx_type = long_long_int_type();

  // The comprehension target is the loop counter: its value IS the range
  // element, so the key/value expressions read it directly.
  std::string loop_var_name = target["id"].get<std::string>();
  symbol_id loop_var_sid = converter_.create_symbol_id();
  loop_var_sid.set_object(loop_var_name);
  symbolt loop_var_symbol = converter_.create_symbol(
    location.get_file().as_string(),
    loop_var_name,
    loop_var_sid.to_string(),
    location,
    idx_type);
  loop_var_symbol.lvalue = true;
  loop_var_symbol.file_local = true;
  loop_var_symbol.is_extern = false;
  symbolt *loop_var =
    converter_.symbol_table().move_symbol_to_context(loop_var_symbol);

  // range(stop) -> start 0; range(start, stop) -> explicit start. Step is 1
  // here (callers route explicit-step ranges to the materialisation path).
  exprt start_expr;
  exprt stop_arg;
  if (range_args.size() == 1)
  {
    start_expr = gen_zero(idx_type);
    stop_arg = converter_.get_expr(range_args[0]);
  }
  else
  {
    start_expr = converter_.get_expr(range_args[0]);
    stop_arg = converter_.get_expr(range_args[1]);
  }
  // A call converts to a call statement; as a value, goto-convert runs it
  // ahead of the assignment below that reads it (#8965).
  stop_arg = to_value_expr(stop_arg, converter_.name_space());
  start_expr = build_typecast(start_expr, idx_type);
  stop_arg = build_typecast(stop_arg, idx_type);

  // Freeze the loop-invariant stop bound in a temporary.
  symbolt &stop_var = converter_.create_tmp_symbol(
    element, "$dictcomp_stop$", idx_type, gen_zero(idx_type));
  code_declt stop_decl(build_symbol(stop_var));
  stop_decl.location() = location;
  converter_.add_instruction(stop_decl);
  code_assignt stop_init(build_symbol(stop_var), stop_arg);
  stop_init.location() = location;
  converter_.add_instruction(stop_init);

  // loop_var = start
  code_declt loop_decl(build_symbol(*loop_var));
  loop_decl.location() = location;
  converter_.add_instruction(loop_decl);
  code_assignt loop_init(build_symbol(*loop_var), start_expr);
  loop_init.location() = location;
  converter_.add_instruction(loop_init);

  // Build the loop body with current_block redirected to it (see the matching
  // comment in get_dict_comprehension): key/value temporaries and the
  // subscript-assign side effects must land inside the loop.
  code_blockt loop_body;
  code_blockt *saved_block = converter_.current_block;
  converter_.current_block = &loop_body;
  exprt key_expr = converter_.get_expr(element["key"]);
  exprt value_expr = converter_.get_expr(element["value"]);

  code_blockt pair_block;
  store_comprehension_pair(
    build_symbol(dict_sym),
    key_expr,
    value_expr,
    location,
    element,
    pair_block);
  converter_.current_block = saved_block;

  if (generator.contains("ifs") && !generator["ifs"].empty())
  {
    // V.3: build the comprehension filter and-fold in IREP2. The outer guard
    // guarantees at least one clause, so no `true` sentinel is needed.
    expr2tc combined2;
    bool first = true;
    for (const auto &if_clause : generator["ifs"])
    {
      expr2tc c2;
      migrate_expr(converter_.get_expr(if_clause), c2);
      combined2 = first ? c2 : and2tc(combined2, c2);
      first = false;
    }
    exprt combined_condition = migrate_expr_back(combined2);

    codet if_stmt;
    if_stmt.set_statement("ifthenelse");
    if_stmt.copy_to_operands(combined_condition, pair_block);
    if_stmt.location() = location;
    loop_body.copy_to_operands(if_stmt);
  }
  else
  {
    loop_body.copy_to_operands(pair_block);
  }

  // loop_var = loop_var + 1
  // V.3: build loop_var + 1 and loop_var < stop in IREP2.
  exprt increment =
    build_add(build_symbol(*loop_var), gen_one(idx_type), idx_type);
  code_assignt loop_inc(build_symbol(*loop_var), increment);
  loop_inc.location() = location;
  loop_body.copy_to_operands(loop_inc);

  // while (loop_var < stop)
  exprt loop_condition =
    build_less_than(build_symbol(*loop_var), build_symbol(stop_var));

  codet while_stmt;
  while_stmt.set_statement("while");
  while_stmt.copy_to_operands(loop_condition, loop_body);
  while_stmt.location() = location;
  converter_.add_instruction(while_stmt);

  return build_symbol(dict_sym);
}

/// Gives a tuple key an identity of its own, as a list literal already does
/// for its elements. Folds that read an element's value (sorted() over tuple
/// keys) resolve it through the recorded element id; without one they decline
/// and fall back to a path that retypes tuple elements as int. Returns the id
/// to record, empty when the key has none.
std::string python_dict_handler::materialize_tuple_key(
  exprt &key_expr,
  const nlohmann::json &element)
{
  if (key_expr.is_symbol())
    return key_expr.identifier().as_string();

  if (!converter_.get_tuple_handler().is_tuple_type(key_expr.type()))
    return {};

  symbolt &key_tmp = converter_.create_tmp_symbol(
    element, "$dict_key$", key_expr.type(), key_expr);
  code_declt key_decl(build_symbol(key_tmp));
  key_decl.copy_to_operands(key_expr);
  key_decl.location() = converter_.get_location_from_decl(element);
  converter_.add_instruction(key_decl);
  key_expr = build_symbol(key_tmp);
  return key_tmp.id.as_string();
}

/// The Optional<T> value type a literal assigned to \p target stores, from the
/// target's annotation or, for an argument, the parameter's (#8016).
typet python_dict_handler::literal_value_type(const exprt &target)
{
  const typet declared = resolve_expected_type_for_dict_subscript(target);
  return type_utils::is_optional_struct(declared) ? declared
                                                  : literal_value_type_hint;
}

exprt python_dict_handler::create_dict_from_literal(
  const nlohmann::json &element,
  const exprt &target_symbol)
{
  // A `**` unpack serialises the unpacked source with a null key.
  const auto &entry_keys = element["keys"];
  if (std::any_of(entry_keys.begin(), entry_keys.end(), [](const auto &key) {
        return key.is_null();
      }))
    return create_dict_with_unpacking(element, target_symbol);

  locationt location = converter_.get_location_from_decl(element);

  struct_typet dict_type = get_dict_struct_type();
  typet list_type = type_handler_.get_list_type();

  // Freeze the target as dict-typed lvalue so previously emitted member
  // accesses remain valid even if the frontend later mutates the symbol type.
  exprt dict_target = build_typecast(target_symbol, dict_type);

  python_list list_handler(converter_, element);
  symbolt &keys_list = list_handler.create_list();
  symbolt &values_list = list_handler.create_list();

  // Push initial key-value pairs
  const auto &keys = element["keys"];
  const auto &values = element["values"];

  // Enable the float storage path only when *every* value is statically float
  // (a homogeneous-float dict). Then the read site also knows the element type
  // is float and lowers .values()/.items() reads/comparisons as floats, so the
  // real-sorted __ESBMC_float_buf payload is read back correctly (#5501).
  // For a heterogeneous dict (e.g. {"a": int, "b": float}) the value type is
  // erased to void*, so reads compare item->value as a raw pointer; routing the
  // float into float_buf would then make v a float_buf pointer that no longer
  // equals the integer bit-pattern, breaking the comparison (github_3719_4).
  // In that case fall back to the integer bit-pattern copy.
  bool all_values_float = !values.empty();
  for (const auto &value_node : values)
  {
    // get_typet throws "Invalid type" for value shapes it cannot statically
    // classify (lambdas/function values, user-function calls, conditional
    // expressions, f-strings, comprehensions). Treat any such case — and any
    // non-float result — as "not all float": the integer/void* path is the
    // safe default, so declining the float optimization here is sound.
    // Catch (...) rather than (const std::exception &): on macOS/clang a
    // std::runtime_error thrown by get_typet escaped a base-class catch across
    // the translation-unit boundary, crashing convert() with "ERROR: Invalid
    // type" (a homogeneous-key dict with a lambda value, e.g. github_3690).
    // The catch-all matches via the unwinder without consulting type_info, so
    // it always intercepts the throw and falls back to the integer path.
    try
    {
      if (!is_floatbv_type(
            scalar_probe_type(type_handler_.get_typet(value_node))))
      {
        all_values_float = false;
        break;
      }
    }
    catch (...)
    {
      all_values_float = false;
      break;
    }
  }

  // An Optional[T] value type stores each value wrapped, as a read expects.
  const typet expected_value = literal_value_type(target_symbol);
  // The hint is for this literal only, not for a dict literal among its values.
  literal_value_type_hint = typet();

  // The lists are shared, so a pair stored below is seen through the dict.
  exprt keys_member = build_member(dict_target, "keys", list_type);
  code_assignt keys_assign(keys_member, build_symbol(keys_list));
  keys_assign.location() = location;
  converter_.add_instruction(keys_assign);

  exprt values_member = build_member(dict_target, "values", list_type);
  code_assignt values_assign(values_member, build_symbol(values_list));
  values_assign.location() = location;
  converter_.add_instruction(values_assign);

  std::vector<std::pair<std::string, exprt>> stored_keys;
  bool runtime_key_seen = false;
  for (size_t i = 0; i < keys.size(); ++i)
  {
    const std::string key_id = dict_key_id(keys[i], converter_.get_ast_json());
    exprt key_expr = converter_.get_expr(keys[i]);
    converter_.raise_if_unhashable(keys[i]);
    converter_.refuse_skipped_hash(
      key_expr.type(), "set or dict hashing", location);

    // A repeated key keeps its first key and position and takes the last
    // value; the first key's type finds it in the keys list.
    const auto first = std::find_if(
      stored_keys.begin(), stored_keys.end(), [&](const auto &stored) {
        return same_constant_key(stored.first, key_id);
      });
    if (first != stored_keys.end())
    {
      const exprt value_expr = converter_.wrap_if_optional(
        converter_.get_expr(values[i]), expected_value);
      code_blockt update;
      handle_dict_subscript_assign(
        dict_target, first->second, value_expr, location, element, update);
      converter_.add_instructions(update);
      continue;
    }
    // A key that is not a constant can equal an earlier key at run time, so
    // its pair is stored only when the key is new.
    runtime_key_seen |= key_id.empty() && !is_literal_key(keys[i]);
    const bool may_repeat = runtime_key_seen && !stored_keys.empty();
    stored_keys.emplace_back(key_id, key_expr);

    exprt value_expr = converter_.get_expr(values[i]);
    value_expr = converter_.wrap_if_optional(value_expr, expected_value);

    // Convert lambda/function symbol to function pointer for dict storage
    if (value_expr.type().is_code() && value_expr.is_symbol())
      value_expr = build_address_of(value_expr);

    code_blockt push_block;
    code_blockt *const outer_block = converter_.current_block;
    converter_.current_block = &push_block;
    push_literal_pair(
      element,
      keys_list,
      values_list,
      key_expr,
      value_expr,
      key_id,
      all_values_float,
      location);
    converter_.current_block = outer_block;
    if (!may_repeat)
    {
      converter_.add_instructions(push_block);
      continue;
    }
    code_blockt update;
    handle_dict_subscript_assign(
      dict_target, key_expr, value_expr, location, element, update);
    code_ifthenelset store;
    store.cond() = contains_key(key_expr, keys_member);
    store.then_case() = update;
    store.else_case() = push_block;
    store.location() = location;
    converter_.add_instruction(store);
  }

  // Record the dict symbol → internal list symbol mapping so that
  // converter_stmt can propagate recorded element types when it sees
  // ESBMC_keys_N = dict_sym.keys (a member expression, not a symbol copy).
  if (target_symbol.is_symbol())
  {
    const std::string &dict_id = target_symbol.identifier().as_string();
    dict_keys_list_id_[dict_id] = keys_list.id.as_string();
    dict_vals_list_id_[dict_id] = values_list.id.as_string();
  }

  return target_symbol;
}

void python_dict_handler::push_literal_pair(
  const nlohmann::json &element,
  const symbolt &keys_list,
  const symbolt &values_list,
  exprt key_expr,
  const exprt &value_expr,
  const std::string &key_id,
  bool all_values_float,
  const locationt &location)
{
  python_list list_handler(converter_, element);
  const std::string key_elem_id = materialize_tuple_key(key_expr, element);

  exprt push_key =
    list_handler.build_push_list_call(keys_list, element, key_expr);
  converter_.add_instruction(push_key);
  // Track the key's element type so that handle_index_access can resolve
  // the concrete struct type for tuple keys instead of relying solely on
  // the "tuple" annotation (which produces empty_typet as a sentinel).
  converter_.get_element_type_registry().record(
    keys_list.id.as_string(), key_elem_id, key_expr.type());

  // Check if this is a nested dict that needs special pointer storage
  if (value_expr.type().is_struct() && holds_dict_lists(value_expr.type()))
  {
    // Nested dict, bare or Optional-wrapped: store pointer to it
    // (reference semantics)
    store_nested_dict_value(element, values_list, value_expr, location);
  }
  else
  {
    // Regular value: store value directly (value semantics). For a
    // homogeneous-float dict, keep the float path enabled (as for keys) so a
    // float value is copied into the real-sorted __ESBMC_float_buf and its
    // float_idx is recorded; reading it back through .values()/.items() then
    // yields the correct value instead of float_buf[0] (#5501). For a
    // heterogeneous dict, disable it so reads use the integer bit-pattern
    // copy instead of the float_buf pointer (github_3719_4).
    exprt push_value = list_handler.build_push_list_call(
      values_list, element, value_expr, all_values_float);
    converter_.add_instruction(push_value);
    // Record the value's type in its own slot so has_mixed_numeric() can
    // detect a heterogeneous int/float dict at the subscript read site
    // (where a single static value type otherwise misreads the other
    // type's bits). It must NOT go in the values-list's elements slot: that
    // would flip the .values()/.items() list read onto the generic
    // mixed-list path, which reads dict value storage incorrectly
    // (github_3719_4).
    converter_.get_element_type_registry().record(
      values_list.id.as_string(),
      key_id,
      value_expr.type(),
      type_slot::dict_value_types);

    // A list value: record its uniform element type so a later d[k] list
    // read can type the inner elements (e.g. a list-of-tuples value, which
    // otherwise dereferences to void and aborts the dereference layer).
    if (type_handler::is_list_type(value_expr.type()) && value_expr.is_symbol())
    {
      element_type_registry &registry = converter_.get_element_type_registry();
      const typet uniform =
        registry.uniform_element_type(value_expr.identifier().as_string());
      if (uniform != typet())
        registry.record(
          values_list.id.as_string(),
          std::string(),
          uniform,
          type_slot::dict_value_list_elems);
    }
  }
}

exprt python_dict_handler::create_dict_with_unpacking(
  const nlohmann::json &element,
  const exprt &target_symbol)
{
  create_empty_dict(element, target_symbol);

  const auto &keys = element["keys"];
  const auto &values = element["values"];
  for (size_t i = 0; i < keys.size(); ++i)
  {
    if (keys[i].is_null())
    {
      exprt source = converter_.get_expr(values[i]);
      if (!is_dict_type(source.type()))
        throw std::runtime_error(
          "dict unpacking ({**d}) is only supported for a dict");
      copy_dict_entries(target_symbol, source, values[i]);
      continue;
    }

    const exprt key_expr = get_key_expr(keys[i]);
    const exprt value_expr = converter_.get_expr(values[i]);
    code_blockt pair_block;
    handle_dict_subscript_assign(
      target_symbol,
      key_expr,
      value_expr,
      converter_.get_location_from_decl(keys[i]),
      keys[i],
      pair_block);
    converter_.add_instruction(pair_block);
  }
  return target_symbol;
}

void python_dict_handler::create_empty_dict(
  const nlohmann::json &element,
  const exprt &target_symbol)
{
  nlohmann::json empty_dict = element;
  empty_dict["_type"] = "Dict";
  empty_dict["keys"] = nlohmann::json::array();
  empty_dict["values"] = nlohmann::json::array();
  create_dict_from_literal(empty_dict, target_symbol);
}
