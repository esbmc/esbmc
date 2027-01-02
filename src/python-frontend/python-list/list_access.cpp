#include <python-frontend/numpy/numpy_reducer_shared.h>
#include "python_list_internal.h"
#include <python-frontend/python-dict/python_dict_handler.h>
#include <algorithm>
#include <cstdlib>
#include <optional>

using namespace python_expr;
using namespace python_list_detail;

// index < 0 ? len + index : index, in a signed type. Unsigned, a negative
// index wraps to the right position only under bit-vector encoding: under
// integer encoding len + (size_t)-1 is len + 2^64 - 1 (#10481).
static expr2tc normalize_negative_index(const exprt &index, const exprt &len)
{
  const type2tc signed_t2 = signed_size_type2();
  const expr2tc index2 = build_typecast2(index, signed_t2);
  const expr2tc len2 = build_typecast2(len, signed_t2);
  return if2tc(
    signed_t2,
    lessthan2tc(index2, gen_zero(signed_t2)),
    add2tc(signed_t2, len2, index2),
    index2);
}

static expr2tc index_out_of_range(const expr2tc &position, const exprt &len)
{
  const expr2tc len2 = build_typecast2(len, signed_size_type2());
  return or2tc(
    lessthan2tc(position, gen_zero(position->type)),
    greaterthanequal2tc(position, len2));
}

// The position \p index reads in a list of length \p len, in a signed type.
static expr2tc
list_position(const exprt &index, const exprt &len, bool may_be_negative)
{
  if (may_be_negative)
    return normalize_negative_index(index, len);
  return build_typecast2(index, signed_size_type2());
}

static expr2tc
normalize_positive_slice_bound(const exprt &bound, const expr2tc &logical_len)
{
  const type2tc signed_t2 = signed_size_type2();
  const expr2tc bound2 = build_typecast2(bound, signed_t2);
  const expr2tc len2 = typecast2tc(signed_t2, logical_len);
  expr2tc zero = gen_zero(signed_t2);
  expr2tc shifted = add2tc(signed_t2, len2, bound2);
  expr2tc normalized =
    if2tc(signed_t2, lessthan2tc(bound2, zero), shifted, bound2);
  expr2tc lower_clamped =
    if2tc(signed_t2, lessthan2tc(normalized, zero), zero, normalized);
  expr2tc upper_clamped =
    if2tc(signed_t2, greaterthan2tc(lower_clamped, len2), len2, lower_clamped);
  return typecast2tc(size_type2(), upper_clamped);
}

// A bound of a negative-step slice: a negative value counts from the end and
// the result is clamped to [-1, len - 1], as in CPython's
// PySlice_AdjustIndices.
static expr2tc
normalize_reverse_slice_bound(const exprt &bound, const expr2tc &logical_len)
{
  const type2tc signed_t2 = signed_size_type2();
  const expr2tc bound2 = build_typecast2(bound, signed_t2);
  const expr2tc len2 = typecast2tc(signed_t2, logical_len);
  expr2tc zero = gen_zero(signed_t2);
  expr2tc minus_one = constant_int2tc(signed_t2, BigInt(-1));
  expr2tc last = sub2tc(signed_t2, len2, gen_one(signed_t2));
  expr2tc shifted = add2tc(signed_t2, len2, bound2);
  expr2tc normalized =
    if2tc(signed_t2, lessthan2tc(bound2, zero), shifted, bound2);
  expr2tc lower_clamped =
    if2tc(signed_t2, lessthan2tc(normalized, minus_one), minus_one, normalized);
  return if2tc(
    signed_t2, greaterthan2tc(lower_clamped, last), last, lower_clamped);
}

// Element count of a negative-step slice from its normalized bounds:
// (start - stop - 1) / |step| + 1 when start > stop, otherwise 0.
static expr2tc reverse_slice_length(
  const expr2tc &start,
  const expr2tc &stop,
  long long abs_step)
{
  const type2tc signed_t2 = signed_size_type2();
  const expr2tc start2 = typecast2tc(signed_t2, start);
  const expr2tc stop2 = typecast2tc(signed_t2, stop);
  expr2tc gap =
    sub2tc(signed_t2, sub2tc(signed_t2, start2, stop2), gen_one(signed_t2));
  expr2tc count = add2tc(
    signed_t2,
    div2tc(signed_t2, gap, constant_int2tc(signed_t2, BigInt(abs_step))),
    gen_one(signed_t2));
  return typecast2tc(
    size_type2(),
    if2tc(
      signed_t2, greaterthan2tc(start2, stop2), count, gen_zero(signed_t2)));
}

static expr2tc
nonnegative_slice_span(const expr2tc &lower, const expr2tc &upper)
{
  const type2tc signed_t2 = signed_size_type2();
  const expr2tc lower2 = typecast2tc(signed_t2, lower);
  const expr2tc upper2 = typecast2tc(signed_t2, upper);
  expr2tc zero = gen_zero(signed_t2);
  expr2tc diff = sub2tc(signed_t2, upper2, lower2);
  expr2tc span = if2tc(signed_t2, lessthan2tc(upper2, lower2), zero, diff);
  return typecast2tc(size_type2(), span);
}

python_list::element_storage python_list::untyped_storage() const
{
  return {
    "c:@F@__ESBMC_list_at",
    "items",
    pointer_typet(converter_.get_type_handler().get_list_element_type())};
}

exprt python_list::build_list_at_call(
  const exprt &list,
  const exprt &index_expr,
  const nlohmann::json &element,
  bool source_index)
{
  return build_list_at_call(
    list, index_expr, element, untyped_storage(), source_index);
}

exprt python_list::build_list_at_call(
  const exprt &list,
  const exprt &index_expr,
  const nlohmann::json &element,
  const element_storage &storage,
  bool source_index)
{
  // A call such as len(s) in the index is still a statement. Nested as an
  // argument it is never lowered and reaches the solver unconverted (#9932).
  const exprt index = to_value_expr(index_expr, converter_.ns);
  const typet &obj_type = storage.pointer_type;

  const symbolt *list_at_func_sym =
    converter_.symbol_table().find_symbol(storage.at_function);
  assert(list_at_func_sym);

  locationt location = converter_.get_location_from_decl(element);

  // An unsigned index (size_type, used throughout for loop counters: list
  // comprehensions, starred unpacking, boolean-mask filtering, ...) can never
  // be negative, so the negative-index normalization below is provably dead
  // for it. Skipping it avoids emitting a redundant __ESBMC_list_size call
  // and an unreachable IndexError guard on every loop iteration that indexes
  // a list this way -- each one otherwise becomes its own extra symbolic-
  // execution step purely to prove what the index's type already guarantees.
  const bool index_may_be_negative =
    !is_unsignedbv_type(migrate_type(index.type()));

  // A contract clause lowers to one ASSUME/ASSERT, which can hold neither the
  // size call nor the IndexError branch below (#7629). An index out of range
  // selects NULL, whose dereference the pointer checks report.
  if (converter_.in_contract_clause() && list.type().is_pointer())
  {
    const exprt size = build_deref_member(list, "size", size_type());
    exprt position = build_typecast(index, size_type());
    exprt in_range = build_less_than(position, size);
    if (index_may_be_negative)
    {
      const expr2tc normalized = normalize_negative_index(index, size);
      position = build_typecast(migrate_expr_back(normalized), size_type());
      in_range =
        not_exprt(migrate_expr_back(index_out_of_range(normalized, size)));
    }
    const exprt items = build_deref_member(list, storage.member, obj_type);
    return build_if(
      in_range, build_add(items, position, obj_type), gen_zero(obj_type));
  }

  // A lowered for-loop reads the list whose current size its condition has
  // just compared the index with, so the read needs no bounds check (#10259).
  if (element.value("esbmc_in_bounds", false))
  {
    const exprt list_ptr =
      list.type().is_pointer() ? list : build_address_of(list);
    return build_add(
      build_deref_member(list_ptr, storage.member, obj_type),
      build_typecast(index, size_type()),
      obj_type);
  }

  // A discarded type probe only reads this call's type, and the real RHS
  // build re-emits the whole check; normalizing here would emit a second
  // __ESBMC_list_size call and IndexError guard per subscript assignment.
  // A source subscript such as xs[len(xs)] has an unsigned index that can
  // still be too large, and needs the catchable IndexError guard (#10716).
  const bool bounds_check = !config.options.get_bool_option("no-bounds-check");
  if (
    (!index_may_be_negative && !(source_index && bounds_check)) ||
    converter_.in_rhs_type_probe_)
  {
    exprt index_as_size = build_typecast(index, size_type());
    exprt list_at_call = build_call_expr(
      *list_at_func_sym,
      obj_type,
      {list.type().is_pointer() ? list : build_address_of(list),
       index_as_size});
    list_at_call.location() = std::move(location);
    return list_at_call;
  }

  // The position below reads the index several times, so a call in it runs
  // once, before the size is read, as CPython evaluates it (#13004).
  const exprt once =
    converter_.hoist_side_effecting_operand(index, element, "$list_idx$");

  // Get list size
  const symbolt *size_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
  assert(size_func && "list_size function not found");

  symbolt &size_var = converter_.create_tmp_symbol(
    element, "$list_size$", size_type(), gen_zero(size_type()));
  code_declt size_decl(build_symbol(size_var));
  size_decl.location() = location;
  converter_.add_instruction(size_decl);

  code_function_callt size_call;
  size_call.function() = build_symbol(*size_func);
  size_call.arguments().push_back(
    list.type().is_pointer() ? list : build_address_of(list));
  size_call.lhs() = build_symbol(size_var);
  size_call.type() = size_type();
  size_call.location() = location;
  converter_.add_instruction(size_call);

  const exprt size = build_symbol(size_var);
  const expr2tc position = list_position(once, size, index_may_be_negative);
  exprt converted_index =
    build_typecast(migrate_expr_back(position), size_type());

  if (bounds_check)
  {
    // Runtime guard for any out-of-bounds normalized index -- both an
    // underflowed negative index (e.g. `[][-1]`) and a too-large non-negative
    // index. Raising a catchable IndexError here (rather than letting the read
    // trip __ESBMC_list_at's hard assert) lets `try/except IndexError` observe
    // the error, matching CPython and the negative-index path. Unsigned
    // indices other than source subscripts (loop counters) early-return above
    // without a bounds call, so the hot path is unaffected.
    expr2tc oob = index_out_of_range(position, size);

    exprt raise = converter_.get_exception_handler().gen_exception_raise(
      "IndexError", "list index out of range");
    codet throw_code("expression");
    throw_code.operands().push_back(raise);

    code_ifthenelset guard;
    guard.cond() = migrate_expr_back(oob);
    guard.then_case() = std::move(throw_code);
    guard.location() = location;
    guard.location().property("skipped");
    converter_.add_instruction(guard);
  }

  // Use the converted expression directly in the call
  exprt list_at_call = build_call_expr(
    *list_at_func_sym,
    obj_type,
    {list.type().is_pointer() ? list : build_address_of(list),
     converted_index});
  list_at_call.location() = std::move(location);

  return list_at_call;
}

// The mixed-numeric read dereferences the element three times (type_id,
// float_idx, value), so bind the __ESBMC_list_at result to a temp first and
// evaluate the access once instead of three times on the hot path. Where no
// statement may be emitted (a contract clause, or the discarded type probe of
// an assignment, whose index is not yet bounds-checked) it reads the element
// three times instead.
exprt python_list::bind_list_element(const exprt &list_at_call)
{
  if (!converter_.safe_to_emit_side_effecting_statement())
    return list_at_call;

  const locationt loc = converter_.get_location_from_decl(list_value_);
  symbolt &elem_obj = converter_.create_tmp_symbol(
    list_value_,
    "$list_elem_obj$",
    pointer_typet(converter_.get_type_handler().get_list_element_type()),
    exprt());
  code_declt obj_decl(build_symbol(elem_obj));
  obj_decl.location() = loc;
  converter_.add_instruction(obj_decl);
  code_assignt obj_assign(build_symbol(elem_obj), list_at_call);
  obj_assign.location() = loc;
  converter_.add_instruction(obj_assign);
  return build_symbol(elem_obj);
}

// The bound of a string slice, read as a literal; @p fallback when absent.
static long long string_slice_bound(
  const nlohmann::json &bound,
  long long fallback,
  bool &literal)
{
  if (bound.is_null())
    return fallback;
  numeric_value value;
  if (!try_extract_numeric_constant(bound, value) || !value.is_int)
  {
    literal = false;
    return fallback;
  }
  return value.int_value;
}

// A slice of a fixed-width string array, as a copy of its elements. The caller
// registers the copy against its source, so a write through either rejects
// instead of diverging from NumPy's shared storage (ADR-NP-003, step 1).
exprt python_list::numpy_string_slice_copy(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  BigInt extent;
  if (to_integer(to_array_type(array.type()).size(), extent))
    throw std::runtime_error(
      "TypeError: slicing a numpy string array of run-time length is not "
      "supported");
  const long long n = extent.to_int64();
  bool literal = true;
  const long long step = string_slice_bound(slice_node["step"], 1, literal);
  if (step == 0)
    throw std::runtime_error("ValueError: slice step cannot be zero");
  long long lo =
    string_slice_bound(slice_node["lower"], step > 0 ? 0 : n - 1, literal);
  long long hi =
    string_slice_bound(slice_node["upper"], step > 0 ? n : -n - 1, literal);
  if (!literal)
    throw std::runtime_error(
      "TypeError: slicing a numpy string array with run-time bounds is not "
      "supported");
  const auto clamp = [&](long long bound) {
    if (bound < 0)
      bound += n;
    const long long low = step > 0 ? 0 : -1;
    const long long high = step > 0 ? n : n - 1;
    return bound < low ? low : (bound > high ? high : bound);
  };
  lo = clamp(lo);
  hi = clamp(hi);
  std::vector<exprt> elements;
  for (long long i = lo; step > 0 ? i < hi : i > hi; i += step)
    elements.push_back(
      index_exprt(array, from_integer(i, size_type()), array.type().subtype()));
  const typet type = converter_.get_type_handler().build_array(
    array.type().subtype(), elements.size());
  exprt copy = gen_zero(type);
  copy.operands() = exprt::operandst(elements.begin(), elements.end());
  symbolt &tmp = converter_.create_tmp_symbol(
    list_value_, "$numpy_string_slice$", type, copy);
  code_declt decl(build_symbol(tmp));
  decl.operands().push_back(copy);
  converter_.add_instruction(decl);
  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = type;
    converter_.update_symbol(*converter_.current_lhs);
  }
  return build_symbol(tmp);
}

exprt python_list::index(const exprt &array, const nlohmann::json &slice_node)
{
  if (slice_node["_type"] == "Slice") // arr[lower:upper]
  {
    if (
      array.type().is_pointer() && array.type().subtype().is_array() &&
      type_utils::is_char_storage(
        type_utils::array_scalar_type(array.type().subtype())))
      throw std::runtime_error(
        "TypeError: a slice of a numpy string array parameter is not "
        "supported");
    if (type_utils::is_numpy_string_array(array.type()))
    {
      converter_.reject_unsafe_numpy_string_slice(list_value_["value"]);
      return numpy_string_slice_copy(array, slice_node);
    }
    // Only a name or a literal bound is converted here: converting a call
    // twice would repeat its side effects.
    for (const char *key : {"lower", "upper", "step"})
    {
      const nlohmann::json &bound = slice_node.value(key, nlohmann::json());
      if (
        bound.is_object() &&
        (bound["_type"] == "Name" || bound["_type"] == "Constant"))
        raise_on_float_index(
          array,
          converter_.get_expr(bound),
          bound,
          "slice indices must be integers or None or have an __index__ "
          "method");
    }
    return handle_range_slice(array, slice_node);
  }
  else
  {
    return handle_index_access(array, slice_node);
  }
  return exprt();
}

exprt python_list::build_bool_mask_index(
  const exprt &array,
  const exprt &mask,
  const nlohmann::json &element)
{
  const namespacet ns(converter_.symbol_table());
  const array_typet &array_type =
    static_cast<const array_typet &>(ns.follow(array.type()));
  const array_typet &mask_type =
    static_cast<const array_typet &>(ns.follow(mask.type()));

  const BigInt array_len =
    binary2integer(array_type.size().value().c_str(), false);
  const BigInt mask_len =
    binary2integer(mask_type.size().value().c_str(), false);

  if (array_len != mask_len)
  {
    std::ostringstream msg;
    msg << "IndexError: boolean index did not match indexed array; mask "
           "length "
        << mask_len << " does not match array length " << array_len;
    const locationt loc = converter_.get_location_from_decl(element);
    if (!loc.is_nil())
      msg << " at " << loc.get_file() << ":" << loc.get_line();
    throw std::runtime_error(msg.str());
  }

  const locationt location = converter_.get_location_from_decl(element);
  const typet elem_type = array_type.subtype();

  // Whole-row selection (mask over the outer axis of an n-D array) cannot
  // reuse the runtime-list path below: pushing an array-typed element into
  // the PyListObject model produces a bit-vector/array sort mismatch at the
  // solver backend (confirmed empirically: "Sorts (_ BitVec N) and (Array
  // ...) are incompatible"), matching the encoding gap already flagged for
  // list comprehensions over n-D arrays. Route it through
  // build_bool_mask_row_select instead, which selects rows into a
  // fixed-size array result the same way build_column_select does.
  if (elem_type.is_array())
    return build_bool_mask_row_select(array, mask, element);

  symbolt &result_list = create_list();
  const std::string result_list_id = result_list.id.as_string();

  symbolt &index_var = converter_.create_tmp_symbol(
    element, "$mask_i$", size_type(), gen_zero(size_type()));
  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  converter_.add_instruction(index_decl);

  code_assignt index_init(build_symbol(index_var), gen_zero(size_type()));
  index_init.location() = location;
  converter_.add_instruction(index_init);

  code_blockt loop_body;

  // build_push_list_call emits its element-staging declarations via
  // converter_.add_instruction(), which targets whatever block is
  // current_block. Redirect it to loop_body so those declarations land
  // inside the loop (and so the staged element is refreshed every
  // iteration) instead of being hoisted once before the loop runs.
  code_blockt *saved_block = converter_.current_block;
  converter_.current_block = &loop_body;

  exprt mask_elem = build_index(mask, build_symbol(index_var), bool_type());
  exprt array_elem = build_index(array, build_symbol(index_var), elem_type);

  exprt push_call = build_push_list_call(result_list, element, array_elem);

  converter_.current_block = saved_block;

  codet if_stmt;
  if_stmt.set_statement("ifthenelse");
  code_blockt then_block;
  then_block.copy_to_operands(push_call);
  if_stmt.copy_to_operands(mask_elem, then_block);
  if_stmt.location() = location;
  loop_body.copy_to_operands(if_stmt);

  exprt increment =
    build_add(build_symbol(index_var), gen_one(size_type()), size_type());
  code_assignt index_increment(build_symbol(index_var), increment);
  index_increment.location() = location;
  loop_body.copy_to_operands(index_increment);

  exprt loop_condition =
    build_less_than(build_symbol(index_var), array_type.size());

  codet while_stmt;
  while_stmt.set_statement("while");
  while_stmt.copy_to_operands(loop_condition, loop_body);
  while_stmt.location() = location;
  converter_.add_instruction(while_stmt);

  elem_types().record(result_list_id, "", elem_type);

  return build_symbol(result_list);
}

exprt python_list::build_bool_mask_row_select(
  const exprt &array,
  const exprt &mask,
  const nlohmann::json &element)
{
  const namespacet ns(converter_.symbol_table());
  const array_typet &outer_type =
    static_cast<const array_typet &>(ns.follow(array.type()));
  const typet row_type = outer_type.subtype();
  const BigInt num_rows =
    binary2integer(outer_type.size().value().c_str(), false);
  const locationt location = converter_.get_location_from_decl(element);

  const array_typet &mask_type =
    static_cast<const array_typet &>(ns.follow(mask.type()));
  const BigInt mask_len =
    binary2integer(mask_type.size().value().c_str(), false);
  if (mask_len != num_rows)
  {
    std::ostringstream msg;
    msg << "IndexError: boolean index did not match indexed array; mask "
           "length "
        << mask_len << " does not match array length " << num_rows;
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }

  auto reject = [&](const std::string &reason) -> exprt {
    std::ostringstream msg;
    msg << "TypeError: boolean-mask row selection (a[mask]) " << reason;
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  };

  if (
    !element.contains("slice") ||
    element["slice"].value("_type", "") != "Name" ||
    !element["slice"].contains("id"))
    return reject(
      "requires a mask variable whose value is a concrete boolean literal");

  const std::string mask_name = element["slice"]["id"].get<std::string>();

  // find_var_decl returns the first textual assignment to mask_name in
  // scope, not the one that actually reaches this use site. A reassigned
  // mask can't be trusted via that first declaration for the literal
  // fast path below, but build_bool_mask_row_select_symbolic reads the
  // mask's live runtime value directly (not its AST declaration), so
  // reassignment is sound there.
  if (
    json_utils::has_multiple_assignments_in_scope(
      mask_name, converter_.current_function_name(), converter_.ast()))
    return build_bool_mask_row_select_symbolic(array, mask, element);

  const nlohmann::json mask_decl = json_utils::find_var_decl(
    mask_name, converter_.current_function_name(), converter_.ast());

  // No local declaration is found for a mask that is itself a function
  // parameter: there is no AST assignment to resolve a literal from, so
  // read its runtime value instead, same as the
  // reassigned-mask case above.
  if (
    mask_decl.is_null() || !mask_decl.contains("value") ||
    mask_decl["value"].value("_type", "") != "Call" ||
    !mask_decl["value"].contains("args") ||
    mask_decl["value"]["args"].empty() ||
    mask_decl["value"]["args"][0].value("_type", "") != "List")
    return build_bool_mask_row_select_symbolic(array, mask, element);

  const nlohmann::json &mask_elts = mask_decl["value"]["args"][0]["elts"];

  // Every element a literal bool takes the compile-time-sized fast path
  // below; any other element (nondet, a computed value, ...) means the
  // mask is symbolic, which build_bool_mask_row_select_symbolic handles by
  // reading the mask's runtime value in a bounded loop instead.
  std::vector<bool> mask_values;
  mask_values.reserve(mask_elts.size());
  for (const auto &elt : mask_elts)
  {
    if (
      elt.value("_type", "") != "Constant" || !elt.contains("value") ||
      !elt["value"].is_boolean())
      return build_bool_mask_row_select_symbolic(array, mask, element);
    mask_values.push_back(elt["value"].get<bool>());
  }

  if (BigInt(mask_values.size()) != num_rows)
    return reject(
      "requires the mask literal's element count to match the mask's "
      "declared array length");

  BigInt selected_count = 0;
  for (bool v : mask_values)
    if (v)
      ++selected_count;

  const array_typet result_type(
    row_type, from_integer(selected_count, size_type()));
  symbolt &result = converter_.create_tmp_symbol(
    element, "$bool_mask_rows$", result_type, exprt());
  code_declt result_decl(build_symbol(result));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  // Whole-array assignment (`dst[k] = src[i]` where both sides are
  // themselves arrays) is not valid C and is unsupported by the backend --
  // confirmed empirically, ESBMC's C frontend itself rejects `b[0]=a[0]` as
  // "array type ... is not assignable" -- so each row is copied column by
  // column instead, mirroring build_column_select's element-wise copy.
  const array_typet &row_array_type = to_array_type(ns.follow(row_type));
  const typet elem_type = ns.follow(row_array_type.subtype());
  if (elem_type.is_array())
    return reject(
      "currently supports only 2-D arrays; 3-D+ rows are not modelled");
  const BigInt num_cols =
    binary2integer(row_array_type.size().value().c_str(), false);

  BigInt dst_row = 0;
  for (BigInt src_row = 0; src_row < num_rows; ++src_row)
  {
    if (!mask_values[src_row.to_uint64()])
      continue;

    exprt src_row_expr =
      build_index(array, from_integer(src_row, size_type()), row_type);
    exprt dst_row_expr = build_index(
      build_symbol(result), from_integer(dst_row, size_type()), row_type);

    for (BigInt col = 0; col < num_cols; ++col)
    {
      exprt src_elem =
        build_index(src_row_expr, from_integer(col, size_type()), elem_type);
      exprt dst_elem =
        build_index(dst_row_expr, from_integer(col, size_type()), elem_type);
      code_assignt assign(dst_elem, src_elem);
      assign.location() = location;
      converter_.add_instruction(assign);
    }
    ++dst_row;
  }

  return build_symbol(result);
}

bool python_list::is_bool_mask_rows_type(const type2tc &type)
{
  return is_struct_type(type) &&
         to_struct_type(type).name.as_string().starts_with(
           "tag-numpy_bool_mask_rows");
}

bool python_list::is_bool_mask_rows_type(const typet &type)
{
  return type.is_struct() &&
         is_bool_mask_rows_type(migrate_struct_name(to_struct_type(type)));
}

exprt python_list::build_bool_mask_row_select_symbolic(
  const exprt &array,
  const exprt &mask,
  const nlohmann::json &element)
{
  const namespacet ns(converter_.symbol_table());
  const array_typet &outer_type =
    static_cast<const array_typet &>(ns.follow(array.type()));
  const typet row_type = outer_type.subtype();
  const BigInt num_rows =
    binary2integer(outer_type.size().value().c_str(), false);
  const locationt location = converter_.get_location_from_decl(element);

  const array_typet &row_array_type = to_array_type(ns.follow(row_type));
  const typet elem_type = ns.follow(row_array_type.subtype());
  if (elem_type.is_array())
  {
    std::ostringstream msg;
    msg << "TypeError: boolean-mask row selection (a[mask]) currently "
           "supports only 2-D arrays; 3-D+ rows are not modelled";
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }
  const BigInt num_cols =
    binary2integer(row_array_type.size().value().c_str(), false);

  // Canonical bounded descriptor result: a `rows` buffer sized
  // at the worst case (every row selected) plus a `count` member holding
  // the number of rows actually selected, so the logical row count is part
  // of the modelled value instead of a detached counter.
  const array_typet rows_buffer_type(
    row_type, from_integer(num_rows, size_type()));
  struct_typet result_type;
  result_type.components().emplace_back("rows", "rows", rows_buffer_type);
  result_type.components().emplace_back("count", "count", size_type());
  result_type.tag(
    "tag-numpy_bool_mask_rows_" + row_type.to_string() + "_" +
    integer2string(num_rows));

  symbolt &result = converter_.create_tmp_symbol(
    element, "$bool_mask_rows$", result_type, exprt());
  code_declt result_decl(build_symbol(result));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  exprt rows_member =
    build_member(build_symbol(result), "rows", rows_buffer_type);
  exprt count_member = build_member(build_symbol(result), "count", size_type());

  code_assignt count_init(count_member, gen_zero(size_type()));
  count_init.location() = location;
  converter_.add_instruction(count_init);

  symbolt &index_var = converter_.create_tmp_symbol(
    element, "$mask_row_i$", size_type(), gen_zero(size_type()));
  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  converter_.add_instruction(index_decl);
  code_assignt index_init(build_symbol(index_var), gen_zero(size_type()));
  index_init.location() = location;
  converter_.add_instruction(index_init);

  code_blockt loop_body;

  // Redirect current_block so every statement built below (the per-column
  // copy and the count increment) lands inside the loop body instead of
  // being hoisted once before the loop runs (mirrors build_bool_mask_index).
  code_blockt *saved_block = converter_.current_block;
  converter_.current_block = &loop_body;

  exprt mask_elem = build_index(mask, build_symbol(index_var), bool_type());
  exprt src_row_expr = build_index(array, build_symbol(index_var), row_type);
  exprt dst_row_expr = build_index(rows_member, count_member, row_type);

  code_blockt then_block;
  for (BigInt col = 0; col < num_cols; ++col)
  {
    exprt src_elem =
      build_index(src_row_expr, from_integer(col, size_type()), elem_type);
    exprt dst_elem =
      build_index(dst_row_expr, from_integer(col, size_type()), elem_type);
    code_assignt assign(dst_elem, src_elem);
    assign.location() = location;
    then_block.copy_to_operands(assign);
  }
  exprt count_increment =
    build_add(count_member, gen_one(size_type()), size_type());
  code_assignt count_inc_stmt(count_member, count_increment);
  count_inc_stmt.location() = location;
  then_block.copy_to_operands(count_inc_stmt);

  codet if_stmt;
  if_stmt.set_statement("ifthenelse");
  if_stmt.copy_to_operands(mask_elem, then_block);
  if_stmt.location() = location;
  loop_body.copy_to_operands(if_stmt);

  exprt index_increment =
    build_add(build_symbol(index_var), gen_one(size_type()), size_type());
  code_assignt index_inc_stmt(build_symbol(index_var), index_increment);
  index_inc_stmt.location() = location;
  loop_body.copy_to_operands(index_inc_stmt);

  converter_.current_block = saved_block;

  exprt loop_condition =
    build_less_than(build_symbol(index_var), outer_type.size());

  codet while_stmt;
  while_stmt.set_statement("while");
  while_stmt.copy_to_operands(loop_condition, loop_body);
  while_stmt.location() = location;
  converter_.add_instruction(while_stmt);

  return build_symbol(result);
}

exprt python_list::index_bool_mask_rows(
  const exprt &array,
  const nlohmann::json &slice_node,
  const nlohmann::json &element)
{
  const locationt location = converter_.get_location_from_decl(element);

  if (slice_node.value("_type", "") == "Slice")
  {
    std::ostringstream msg;
    msg << "TypeError: slicing a boolean-mask row-selection result is not "
           "supported yet";
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }

  const namespacet ns(converter_.symbol_table());
  const struct_typet &result_type = to_struct_type(ns.follow(array.type()));
  const array_typet &rows_array_type =
    to_array_type(ns.follow(result_type.components()[0].type()));
  const typet row_type = rows_array_type.subtype();

  exprt index = converter_.get_expr(slice_node);
  index = converter_.unwrap_optional_if_needed(index);

  exprt rows_member = build_member(array, "rows", rows_array_type);
  exprt count_member = build_member(array, "count", size_type());

  // Normalized against the logical row count rather than the buffer's
  // physical capacity (mirrors build_list_at_call's negative-index handling).
  const expr2tc position = normalize_negative_index(index, count_member);
  exprt converted_index =
    build_typecast(migrate_expr_back(position), size_type());

  if (!config.options.get_bool_option("no-bounds-check"))
  {
    expr2tc oob = index_out_of_range(position, count_member);

    exprt raise = converter_.get_exception_handler().gen_exception_raise(
      "IndexError", "index out of range for boolean-mask row selection");
    codet throw_code("expression");
    throw_code.operands().push_back(raise);

    code_ifthenelset guard;
    guard.cond() = migrate_expr_back(oob);
    guard.then_case() = std::move(throw_code);
    guard.location() = location;
    guard.location().property("skipped");
    converter_.add_instruction(guard);
  }

  return build_index(rows_member, converted_index, row_type);
}

namespace
{
// Recognizes a literal integer index node: a plain Constant, or a negated
// Constant (UnaryOp USub), and extracts its signed value. Used to resolve
// 2-D column/row indices and fancy-index entries entirely at conversion
// time, without needing a runtime representation for the index list.
bool try_get_literal_int(const nlohmann::json &node, BigInt &out)
{
  // Booleans are deliberately excluded: NumPy treats an all-bool literal
  // list (`a[[True, False]]`) as a boolean mask, not positional indices, so
  // accepting them here would silently compute the wrong result instead of
  // rejecting it. Let callers fail with a clear TypeError instead.
  if (
    node.contains("_type") && node["_type"] == "Constant" &&
    node.contains("value") && node["value"].is_number_integer())
  {
    out = BigInt(node["value"].get<long long>());
    return true;
  }
  if (
    node.contains("_type") && node["_type"] == "UnaryOp" &&
    node.contains("op") && node["op"]["_type"] == "USub" &&
    node.contains("operand") && node["operand"]["_type"] == "Constant" &&
    node["operand"].contains("value") &&
    node["operand"]["value"].is_number_integer())
  {
    out = -BigInt(node["operand"]["value"].get<long long>());
    return true;
  }
  return false;
}

// Resolves literal lower/upper bounds (or their step-dependent defaults)
// into raw, negative-index-adjusted start/stop values -- not yet clamped to
// the source length, that is literal_slice_length's job below. nullopt when
// either given bound is present but not a compile-time literal.
std::optional<std::pair<long long, long long>> resolve_literal_slice_bounds(
  const nlohmann::json &slice_node,
  long long source_len,
  long long step)
{
  auto bound = [&](const char *name) -> std::optional<long long> {
    if (!slice_node.contains(name) || slice_node[name].is_null())
      return std::nullopt;

    BigInt value;
    if (!try_get_literal_int(slice_node[name], value))
      return std::nullopt;
    return value.to_int64();
  };

  std::optional<long long> lower = bound("lower");
  std::optional<long long> upper = bound("upper");
  const bool has_lower =
    slice_node.contains("lower") && !slice_node["lower"].is_null();
  const bool has_upper =
    slice_node.contains("upper") && !slice_node["upper"].is_null();
  if ((has_lower && !lower) || (has_upper && !upper))
    return std::nullopt;

  long long start = lower.value_or(step < 0 ? source_len - 1 : 0);
  long long stop = upper.value_or(step < 0 ? -1 : source_len);

  if (has_lower && start < 0)
    start += source_len;
  if (has_upper && stop < 0)
    stop += source_len;

  return std::make_pair(start, stop);
}

// out_start, when non-null, receives the normalized (negative-index-adjusted,
// clamped) literal start offset -- the same value used to compute the
// length below, exposed for callers that need the actual byte/element
// offset into the source (e.g. building a pointer view), not just the
// resulting slice length.
std::optional<long long> literal_slice_length(
  const nlohmann::json &slice_node,
  long long source_len,
  long long step,
  long long *out_start = nullptr)
{
  std::optional<std::pair<long long, long long>> bounds =
    resolve_literal_slice_bounds(slice_node, source_len, step);
  if (!bounds)
    return std::nullopt;
  long long start = bounds->first;
  long long stop = bounds->second;

  if (step < 0)
  {
    start = std::min(std::max(start, -1LL), source_len - 1);
    stop = std::min(std::max(stop, -1LL), source_len - 1);
    if (out_start)
      *out_start = start;
    if (start <= stop)
      return 0;
    return ((start - stop - 1) / -step) + 1;
  }

  start = std::min(std::max(start, 0LL), source_len);
  stop = std::min(std::max(stop, 0LL), source_len);
  if (out_start)
    *out_start = start;
  if (start >= stop)
    return 0;
  return ((stop - start - 1) / step) + 1;
}

struct row_pointer_view_info
{
  typet elem_type;
  long long row_index;
  long long col_count;
};

struct slice_step_info
{
  long long value;
  bool literal_zero;
  bool literal;
};

slice_step_info constant_slice_step(const BigInt &step)
{
  slice_step_info info{step.to_int64(), false, true};
  if (info.value == 0)
  {
    info.literal_zero = true;
    info.value = 1;
  }
  return info;
}

slice_step_info get_slice_step_info(const nlohmann::json &slice_node)
{
  slice_step_info info{1, false, true};
  if (!slice_node.contains("step") || slice_node["step"].is_null())
    return info;

  const auto &step_node = slice_node["step"];
  BigInt literal_value;
  if (!try_get_literal_int(step_node, literal_value))
  {
    info.literal = false;
    return info;
  }
  return constant_slice_step(literal_value);
}

// A step named by a variable bound once to an int constant is that constant,
// so `s = 2; l[::s]` slices as `l[::2]` does.
slice_step_info once_bound_slice_step(
  python_converter &converter,
  const nlohmann::json &slice_node,
  const slice_step_info &info)
{
  if (info.literal || slice_node["step"].value("_type", "") != "Name")
    return info;
  const nlohmann::json &step_node = slice_node["step"];
  const exprt value =
    converter.once_bound_int(step_node, converter.get_expr(step_node));
  BigInt step;
  if (!value.is_constant() || to_integer(value, step))
    return info;
  return constant_slice_step(step);
}

// The char pointer __python_str_slice reads: a str pointer, or a str held in
// an array whose step is only known at run time, or any array when the slice
// counts code points. nullopt otherwise.
std::optional<exprt> str_slice_model_operand(
  const exprt &array,
  const typet &type,
  bool constant_step,
  bool by_codepoint)
{
  if (!type_utils::is_char_storage(type.subtype()))
    return std::nullopt;
  if (type.is_pointer())
    return array;
  if ((constant_step && !by_codepoint) || !type.is_array())
    return std::nullopt;
  return build_address_of(
    build_index(array, gen_zero(size_type()), type.subtype()));
}

bool can_build_scalar_pointer_view(
  const exprt &array,
  exprt *current_lhs,
  bool is_numpy_array)
{
  return array.is_symbol() && current_lhs && current_lhs->is_symbol() &&
         is_numpy_array;
}

std::optional<std::vector<std::size_t>>
get_fixed_array_shape(const typet &type, const contextt &symbol_table)
{
  const namespacet ns(symbol_table);
  std::vector<std::size_t> shape;
  typet current = ns.follow(type);
  if (current.is_pointer())
    current = ns.follow(current.subtype());
  while (current.is_array())
  {
    const array_typet &array_type = to_array_type(current);
    if (array_type.size().is_nil() || !array_type.size().is_constant())
      return std::nullopt;
    shape.push_back(
      static_cast<std::size_t>(
        binary2integer(array_type.size().value().c_str(), false).to_int64()));
    current = ns.follow(array_type.subtype());
  }
  return shape;
}

struct fixed_2d_shape_info
{
  typet elem_type;
  long long row_count;
  long long col_count;
  typet row_type;
};

// Resolves array's compile-time-known 2-D shape (row_count x col_count) and
// scalar element type, or nullopt when array is not a fixed-shape 2-D
// array (including 3-D+, where elem_type itself would still be an array).
// Shared by every producer that addresses a row or column of a 2-D numpy
// array (try_build_row_pointer_view, try_build_column_pointer_view).
std::optional<fixed_2d_shape_info>
get_fixed_2d_shape_info(const exprt &array, const contextt &symbol_table)
{
  const namespacet ns(symbol_table);
  const typet array_type = ns.follow(array.type());
  if (!array_type.is_array())
    return std::nullopt;

  const array_typet &outer_array = to_array_type(array_type);
  if (outer_array.size().is_nil() || !outer_array.size().is_constant())
    return std::nullopt;

  const typet row_type = ns.follow(outer_array.subtype());
  if (!row_type.is_array())
    return std::nullopt;

  const array_typet &row_array = to_array_type(row_type);
  if (row_array.size().is_nil() || !row_array.size().is_constant())
    return std::nullopt;

  const typet elem_type = ns.follow(row_array.subtype());
  if (elem_type.is_array())
    return std::nullopt;

  const long long row_count =
    binary2integer(outer_array.size().value().c_str(), false).to_int64();
  const long long col_count =
    binary2integer(row_array.size().value().c_str(), false).to_int64();
  if (row_count < 0 || col_count < 0)
    return std::nullopt;

  return fixed_2d_shape_info{elem_type, row_count, col_count, row_type};
}

std::optional<row_pointer_view_info> get_row_pointer_view_info(
  const exprt &array,
  const nlohmann::json &slice_node,
  const contextt &symbol_table,
  exprt *current_lhs,
  bool is_numpy_array)
{
  if (!can_build_scalar_pointer_view(array, current_lhs, is_numpy_array))
    return std::nullopt;

  BigInt literal_index;
  if (!try_get_literal_int(slice_node, literal_index))
    return std::nullopt;

  std::optional<fixed_2d_shape_info> shape =
    get_fixed_2d_shape_info(array, symbol_table);
  if (!shape)
    return std::nullopt;

  row_pointer_view_info info{
    shape->elem_type, literal_index.to_int64(), shape->col_count};
  if (info.row_index < 0)
    info.row_index += shape->row_count;
  if (info.row_index < 0 || info.row_index >= shape->row_count)
    return std::nullopt;

  return info;
}

struct column_pointer_view_info
{
  typet elem_type;
  long long col_index;
  long long num_cols;
  long long num_rows;
};

std::optional<column_pointer_view_info> get_column_pointer_view_info(
  const exprt &array,
  const nlohmann::json &col_index_node,
  const contextt &symbol_table,
  exprt *current_lhs,
  bool is_numpy_array)
{
  if (!can_build_scalar_pointer_view(array, current_lhs, is_numpy_array))
    return std::nullopt;

  BigInt literal_index;
  if (!try_get_literal_int(col_index_node, literal_index))
    return std::nullopt;

  std::optional<fixed_2d_shape_info> shape =
    get_fixed_2d_shape_info(array, symbol_table);
  if (!shape)
    return std::nullopt;

  column_pointer_view_info info{
    shape->elem_type,
    literal_index.to_int64(),
    shape->col_count,
    shape->row_count};
  if (info.col_index < 0)
    info.col_index += shape->col_count;
  if (info.col_index < 0 || info.col_index >= shape->col_count)
    return std::nullopt;

  return info;
}

struct diagonal_pointer_view_info
{
  typet elem_type;
  long long offset;
  long long length;
  long long stride;
};

// np.diagonal(a[, offset=k]): the main diagonal (k=0) or a parallel one.
// k >= 0 starts at a[0][k] (flat offset k); k < 0 starts at a[-k][0] (flat
// offset (-k)*num_cols); either way the diagonal steps num_cols+1 flat
// elements per logical index, and its length is clamped to whichever axis
// runs out first (0 when the offset itself is already past every row or
// column, e.g. k >= num_cols). Structural eligibility only (fixed 2-D
// shape) -- deliberately independent of current_lhs, unlike
// get_row_pointer_view_info/get_column_pointer_view_info, because a Call
// RHS (unlike a Subscript) gets a genuine second, current_lhs-correct
// conversion pass with no cached-reuse trap to work around; see
// try_build_diagonal_pointer_view for why current_lhs is checked there
// instead.
std::optional<diagonal_pointer_view_info> get_diagonal_pointer_view_info(
  const exprt &array,
  long long k,
  const contextt &symbol_table)
{
  std::optional<fixed_2d_shape_info> shape =
    get_fixed_2d_shape_info(array, symbol_table);
  if (!shape)
    return std::nullopt;

  long long offset;
  long long length;
  if (k >= 0)
  {
    offset = k;
    length = std::min(shape->row_count, shape->col_count - k);
  }
  else
  {
    offset = (-k) * shape->col_count;
    length = std::min(shape->row_count + k, shape->col_count);
  }
  if (length <= 0)
  {
    // An out-of-range offset (e.g. k <= -row_count or k >= col_count) still
    // computes a flat offset above, but with no elements to index through
    // it, that offset can run arbitrarily far past the buffer (k=-100 on a
    // 3x3 array gives offset=300). Forming that pointer at all -- even
    // though never dereferenced, since length is 0 -- is undefined behaviour
    // past one-past-the-end (C 6.5.6p8), so clamp it to the buffer's own
    // one-past-the-end instead.
    length = 0;
    offset = shape->row_count * shape->col_count;
  }

  return diagonal_pointer_view_info{
    shape->elem_type, offset, length, shape->col_count + 1};
}

// Compile-time-known total element count and scalar element type of a
// fixed-shape array of any rank, or of a contiguous N-D subarray view
// (`view_shape` is its registered shape, empty for anything else).
std::optional<flat_array_shape_info> get_flat_shape_info(
  const exprt &array,
  const std::vector<std::size_t> &view_shape,
  const contextt &symbol_table)
{
  const namespacet ns(symbol_table);
  typet current = ns.follow(array.type());
  long long total = 1;
  if (current.is_pointer())
  {
    if (view_shape.size() < 2)
      return std::nullopt;
    for (std::size_t dim : view_shape)
      total *= static_cast<long long>(dim);
    current = ns.follow(current.subtype());
    while (current.is_array())
      current = ns.follow(to_array_type(current).subtype());
    return flat_array_shape_info{current, total};
  }

  if (!current.is_array())
    return std::nullopt;
  while (current.is_array())
  {
    const array_typet &array_type = to_array_type(current);
    if (array_type.size().is_nil() || !array_type.size().is_constant())
      return std::nullopt;
    const long long count =
      binary2integer(array_type.size().value().c_str(), false).to_int64();
    if (count < 0)
      return std::nullopt;
    total *= count;
    current = ns.follow(array_type.subtype());
  }
  return flat_array_shape_info{current, total};
}
} // namespace

exprt python_list::resolve_fixed_axis_index(
  const nlohmann::json &idx_node,
  const BigInt &axis_len,
  unsigned axis,
  const nlohmann::json &element)
{
  const locationt location = converter_.get_location_from_decl(element);

  BigInt literal_value;
  if (try_get_literal_int(idx_node, literal_value))
  {
    BigInt normalized = literal_value;
    if (normalized < 0)
      normalized += axis_len;

    if (normalized < 0 || normalized >= axis_len)
    {
      std::ostringstream msg;
      msg << "IndexError: index " << literal_value
          << " is out of bounds for axis " << axis << " with size " << axis_len;
      if (!location.is_nil())
        msg << " at " << location.get_file() << ":" << location.get_line();
      throw std::runtime_error(msg.str());
    }

    return from_integer(normalized, size_type());
  }

  // Runtime (non-constant) index: normalize negative values against the
  // compile-time-known axis length and guard with an in-model IndexError,
  // mirroring build_list_at_call's negative-index normalization.
  exprt idx_expr = converter_.get_expr(idx_node);
  const type2tc signed_t2 = signed_size_type2();
  const expr2tc idx2 = build_typecast2(idx_expr, signed_t2);
  const expr2tc len2 = from_integer(axis_len, signed_t2);

  expr2tc is_negative = lessthan2tc(idx2, gen_zero(signed_t2));
  expr2tc positive_index = add2tc(signed_t2, len2, idx2);
  expr2tc normalized = if2tc(signed_t2, is_negative, positive_index, idx2);

  if (!config.options.get_bool_option("no-bounds-check"))
  {
    expr2tc oob = or2tc(
      lessthan2tc(normalized, gen_zero(signed_t2)),
      greaterthanequal2tc(normalized, len2));

    exprt raise = converter_.get_exception_handler().gen_exception_raise(
      "IndexError", "index is out of bounds for axis " + std::to_string(axis));
    codet throw_code("expression");
    throw_code.operands().push_back(raise);

    code_ifthenelset guard;
    guard.cond() = migrate_expr_back(oob);
    guard.then_case() = std::move(throw_code);
    guard.location() = location;
    guard.location().property("skipped");
    converter_.add_instruction(guard);
  }

  return build_typecast(migrate_expr_back(normalized), size_type());
}

exprt python_list::build_column_select(
  const exprt &array,
  const nlohmann::json &col_index_node,
  const nlohmann::json &element)
{
  // ADR-NP-003 etapa 2: a literal, in-range column of a fixed 2-D numpy
  // array assigned directly to a bare name aliases the source's buffer via
  // a strided pointer instead of the element-by-element copy below.
  // Declines for every case this function's own validation below still
  // needs to run (non-2-D, 3-D+, out-of-range column, symbolic column,
  // non-numpy source, ...), so those diagnostics are unaffected.
  if (
    std::optional<exprt> view =
      try_build_column_pointer_view(array, col_index_node))
    return *view;

  const namespacet ns(converter_.symbol_table());
  const typet resolved_array_type = ns.follow(array.type());
  const locationt location = converter_.get_location_from_decl(element);

  if (!resolved_array_type.is_array())
  {
    std::ostringstream msg;
    msg << "TypeError: 2-D column slicing (a[:, j]) requires a fixed-shape "
           "2-D array";
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }

  const array_typet &outer_type = to_array_type(resolved_array_type);
  const typet row_type = ns.follow(outer_type.subtype());
  if (!row_type.is_array())
  {
    std::ostringstream msg;
    msg << "TypeError: multi-dimensional indexing (a[i, j, ...]) is not "
           "supported; numpy arrays are modelled as 1D lists";
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }

  const array_typet &row_array_type = to_array_type(row_type);
  const typet elem_type = ns.follow(row_array_type.subtype());
  if (elem_type.is_array())
  {
    std::ostringstream msg;
    msg << "TypeError: 2-D column slicing (a[:, j]) currently supports only "
           "2-D arrays; 3-D+ arrays are not modelled";
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }
  const BigInt num_rows =
    binary2integer(outer_type.size().value().c_str(), false);
  const BigInt num_cols =
    binary2integer(row_array_type.size().value().c_str(), false);

  exprt col_idx =
    resolve_fixed_axis_index(col_index_node, num_cols, 1, element);

  symbolt &result = converter_.create_tmp_symbol(
    element, "$col_slice$", array_typet(elem_type, outer_type.size()), exprt());
  code_declt result_decl(build_symbol(result));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  for (BigInt row = 0; row < num_rows; ++row)
  {
    exprt row_expr =
      build_index(array, from_integer(row, size_type()), row_type);
    exprt src_elem = build_index(row_expr, col_idx, elem_type);
    exprt dst_elem = build_index(
      build_symbol(result), from_integer(row, size_type()), elem_type);
    code_assignt assign(dst_elem, src_elem);
    assign.location() = location;
    converter_.add_instruction(assign);
  }

  return build_symbol(result);
}

exprt python_list::build_strided_column_select(
  const exprt &array,
  const nlohmann::json &col_slice_node,
  const nlohmann::json &element)
{
  const namespacet ns(converter_.symbol_table());
  const typet resolved_array_type = ns.follow(array.type());
  const locationt location = converter_.get_location_from_decl(element);

  auto reject = [&](const std::string &reason) -> exprt {
    std::ostringstream msg;
    msg << "TypeError: strided column slicing (a[:, ::step]) " << reason;
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  };

  if (!resolved_array_type.is_array())
    return reject("requires a fixed-shape 2-D array");
  const array_typet &outer_type = to_array_type(resolved_array_type);
  const typet row_type = ns.follow(outer_type.subtype());
  if (!row_type.is_array())
    return reject("requires a fixed-shape 2-D array");
  const array_typet &row_array_type = to_array_type(row_type);
  const typet elem_type = ns.follow(row_array_type.subtype());
  if (elem_type.is_array())
    return reject(
      "currently supports only 2-D arrays; 3-D+ arrays are not modelled");

  const BigInt num_rows =
    binary2integer(outer_type.size().value().c_str(), false);
  const BigInt num_cols =
    binary2integer(row_array_type.size().value().c_str(), false);

  BigInt step_val = 1;
  if (col_slice_node.contains("step") && !col_slice_node["step"].is_null())
  {
    if (!try_get_literal_int(col_slice_node["step"], step_val))
      return reject("requires a literal step");
    if (step_val == 0)
      return reject("step cannot be zero");
  }

  const bool has_lower =
    col_slice_node.contains("lower") && !col_slice_node["lower"].is_null();
  const bool has_upper =
    col_slice_node.contains("upper") && !col_slice_node["upper"].is_null();

  if (!has_lower && !has_upper && step_val < 0 && step_val != -1)
    return reject("currently supports only step=-1 for negative steps");

  auto resolve_bound = [&](const std::string &name, bool is_lower) -> BigInt {
    const bool present =
      col_slice_node.contains(name) && !col_slice_node[name].is_null();
    if (!present)
    {
      if (step_val > 0)
        return is_lower ? BigInt(0) : num_cols;
      return is_lower ? num_cols - 1 : BigInt(-1);
    }

    BigInt value;
    if (!try_get_literal_int(col_slice_node[name], value))
      return reject("requires literal bounds"), BigInt(0);

    if (value < 0)
      value += num_cols;

    if (step_val > 0)
    {
      if (value < 0)
        return BigInt(0);
      if (value > num_cols)
        return num_cols;
      return value;
    }

    if (value < 0)
      return BigInt(-1);
    if (value >= num_cols)
      return num_cols - 1;
    return value;
  };

  const BigInt start = resolve_bound("lower", true);
  const BigInt stop = resolve_bound("upper", false);
  std::vector<BigInt> selected_cols;
  if (step_val > 0)
  {
    for (BigInt col = start; col < stop; col += step_val)
      selected_cols.push_back(col);
  }
  else
  {
    for (BigInt col = start; col > stop; col += step_val)
      selected_cols.push_back(col);
  }

  const BigInt result_cols = BigInt(selected_cols.size());

  const array_typet new_row_type(
    elem_type, from_integer(result_cols, size_type()));
  const array_typet result_type(
    new_row_type, from_integer(num_rows, size_type()));
  symbolt &result = converter_.create_tmp_symbol(
    element, "$strided_col_slice$", result_type, exprt());
  code_declt result_decl(build_symbol(result));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  for (BigInt row = 0; row < num_rows; ++row)
  {
    exprt row_expr =
      build_index(array, from_integer(row, size_type()), row_type);
    exprt dst_row = build_index(
      build_symbol(result), from_integer(row, size_type()), new_row_type);

    for (std::size_t col = 0; col < selected_cols.size(); ++col)
    {
      exprt src_elem = build_index(
        row_expr, from_integer(selected_cols[col], size_type()), elem_type);
      exprt dst_elem =
        build_index(dst_row, from_integer(BigInt(col), size_type()), elem_type);
      code_assignt assign(dst_elem, src_elem);
      assign.location() = location;
      converter_.add_instruction(assign);
    }
  }

  return build_symbol(result);
}

exprt python_list::build_mixed_slice_tuple_select(
  const exprt &array,
  const std::vector<nlohmann::json> &idx_nodes,
  const nlohmann::json &element)
{
  const namespacet ns(converter_.symbol_table());
  const locationt location = converter_.get_location_from_decl(element);

  auto reject = [&](const std::string &reason) -> void {
    std::ostringstream msg;
    msg << "TypeError: mixed slice/index tuple indexing " << reason;
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  };

  // Walk one nested array dimension per idx_nodes entry, collecting each
  // axis's extent and the type reached after indexing it. A dimension count
  // shorter than idx_nodes means the tuple has more entries than the array
  // has axes.
  std::vector<BigInt> axis_sizes(idx_nodes.size());
  std::vector<typet> types_after(idx_nodes.size());
  typet current_type = ns.follow(array.type());
  for (std::size_t axis = 0; axis < idx_nodes.size(); ++axis)
  {
    if (!current_type.is_array())
    {
      std::ostringstream msg;
      msg << "IndexError: too many indices for array: array has fewer "
             "dimensions than the "
          << idx_nodes.size() << " indices given";
      if (!location.is_nil())
        msg << " at " << location.get_file() << ":" << location.get_line();
      throw std::runtime_error(msg.str());
    }

    const array_typet &at = to_array_type(current_type);
    axis_sizes[axis] = binary2integer(at.size().value().c_str(), false);
    current_type = ns.follow(at.subtype());
    types_after[axis] = current_type;
  }

  auto resolve_slice_indices = [&](
                                 const nlohmann::json &slice_node,
                                 std::size_t axis) -> std::vector<BigInt> {
    BigInt step_val = 1;
    if (slice_node.contains("step") && !slice_node["step"].is_null())
    {
      if (!try_get_literal_int(slice_node["step"], step_val))
        reject("requires literal slice bounds");
      if (step_val == 0)
        reject("slice step cannot be zero");
    }

    const BigInt axis_len = axis_sizes[axis];
    auto resolve_bound = [&](const std::string &name, bool is_lower) -> BigInt {
      const bool present =
        slice_node.contains(name) && !slice_node[name].is_null();
      if (!present)
      {
        if (step_val > 0)
          return is_lower ? BigInt(0) : axis_len;
        return is_lower ? axis_len - 1 : BigInt(-1);
      }

      BigInt value;
      if (!try_get_literal_int(slice_node[name], value))
        reject("requires literal slice bounds");

      if (value < 0)
        value += axis_len;

      if (step_val > 0)
      {
        if (value < 0)
          return BigInt(0);
        if (value > axis_len)
          return axis_len;
        return value;
      }

      if (value < 0)
        return BigInt(-1);
      if (value >= axis_len)
        return axis_len - 1;
      return value;
    };

    const BigInt start = resolve_bound("lower", true);
    const BigInt stop = resolve_bound("upper", false);
    std::vector<BigInt> indices;
    if (step_val > 0)
    {
      for (BigInt idx = start; idx < stop; idx += step_val)
        indices.push_back(idx);
    }
    else
    {
      for (BigInt idx = start; idx > stop; idx += step_val)
        indices.push_back(idx);
    }
    return indices;
  };

  std::vector<std::vector<BigInt>> slice_indices(idx_nodes.size());
  std::vector<exprt> fixed_idx(idx_nodes.size());
  std::vector<std::size_t> slice_axes;
  for (std::size_t axis = 0; axis < idx_nodes.size(); ++axis)
  {
    if (idx_nodes[axis].value("_type", "") == "Slice")
    {
      slice_axes.push_back(axis);
      slice_indices[axis] = resolve_slice_indices(idx_nodes[axis], axis);
    }
    else
    {
      fixed_idx[axis] = resolve_fixed_axis_index(
        idx_nodes[axis],
        axis_sizes[axis],
        static_cast<unsigned>(axis),
        element);
    }
  }

  if (slice_axes.empty())
    reject("requires at least one slice axis");

  const typet result_elem_type = types_after.back();
  if (result_elem_type.is_array())
    reject("currently supports only fully-indexed trailing axes");

  typet result_type = result_elem_type;
  for (auto it = slice_axes.rbegin(); it != slice_axes.rend(); ++it)
  {
    const BigInt len = BigInt(slice_indices[*it].size());
    result_type = array_typet(result_type, from_integer(len, size_type()));
  }
  symbolt &result = converter_.create_tmp_symbol(
    element, "$tuple_mixed_slice$", result_type, exprt());
  code_declt result_decl(build_symbol(result));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  std::function<void(std::size_t, const exprt &, const exprt &)> copy_axis =
    [&](std::size_t axis, const exprt &src, const exprt &dst) {
      if (axis == idx_nodes.size())
      {
        code_assignt assign(dst, src);
        assign.location() = location;
        converter_.add_instruction(assign);
        return;
      }

      if (idx_nodes[axis].value("_type", "") != "Slice")
      {
        exprt src_next = build_index(src, fixed_idx[axis], types_after[axis]);
        copy_axis(axis + 1, src_next, dst);
        return;
      }

      for (std::size_t pos = 0; pos < slice_indices[axis].size(); ++pos)
      {
        exprt src_next = build_index(
          src,
          from_integer(slice_indices[axis][pos], size_type()),
          types_after[axis]);
        const array_typet &dst_array_type =
          to_array_type(ns.follow(dst.type()));
        const typet dst_elem_type = ns.follow(dst_array_type.subtype());
        exprt dst_next = build_index(
          dst, from_integer(BigInt(pos), size_type()), dst_elem_type);
        copy_axis(axis + 1, src_next, dst_next);
      }
    };

  copy_axis(0, array, build_symbol(result));

  return build_symbol(result);
}

exprt python_list::build_fancy_index(
  const exprt &array,
  const std::vector<nlohmann::json> &indices,
  const nlohmann::json &element)
{
  const namespacet ns(converter_.symbol_table());
  const typet resolved_array_type = ns.follow(array.type());
  const locationt location = converter_.get_location_from_decl(element);

  if (!resolved_array_type.is_array())
  {
    std::ostringstream msg;
    msg << "TypeError: fancy indexing (a[[i, j, ...]]) requires a "
           "fixed-shape array";
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();
    throw std::runtime_error(msg.str());
  }

  const array_typet &array_type = to_array_type(resolved_array_type);
  const typet elem_type = ns.follow(array_type.subtype());

  const BigInt array_len =
    binary2integer(array_type.size().value().c_str(), false);

  // Every requested index must be a concrete literal integer: fancy indexing
  // is restricted here to compile-time-known selections, so each index is
  // resolved and bounds-checked up front, before any IR for the result.
  std::vector<exprt> resolved_indices;
  resolved_indices.reserve(indices.size());
  for (const auto &idx_node : indices)
  {
    BigInt literal_value;
    if (!try_get_literal_int(idx_node, literal_value))
    {
      std::ostringstream msg;
      msg << "TypeError: fancy indexing only supports concrete integer "
             "indices";
      if (!location.is_nil())
        msg << " at " << location.get_file() << ":" << location.get_line();
      throw std::runtime_error(msg.str());
    }
    resolved_indices.push_back(
      resolve_fixed_axis_index(idx_node, array_len, 0, element));
  }

  const array_typet result_type(
    array_type.subtype(),
    from_integer(BigInt(resolved_indices.size()), size_type()));
  symbolt &result = converter_.create_tmp_symbol(
    element, "$fancy_index$", result_type, exprt());
  code_declt result_decl(build_symbol(result));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  // Whole-array assignment (`dst[k] = src[i]` where both sides are arrays)
  // is not valid C and is unsupported by the backend -- confirmed
  // empirically, ESBMC's C frontend itself rejects `b[0]=a[0]` as "array
  // type ... is not assignable" -- so a row selection (2-D fancy indexing)
  // is copied column by column instead of via a single assignment.
  if (elem_type.is_array())
  {
    const array_typet &row_array_type = to_array_type(elem_type);
    const typet row_elem_type = ns.follow(row_array_type.subtype());
    if (row_elem_type.is_array())
    {
      std::ostringstream msg;
      msg << "TypeError: fancy indexing currently supports only up to 2-D "
             "arrays; 3-D+ arrays are not modelled";
      if (!location.is_nil())
        msg << " at " << location.get_file() << ":" << location.get_line();
      throw std::runtime_error(msg.str());
    }
    const BigInt num_cols =
      binary2integer(row_array_type.size().value().c_str(), false);

    for (std::size_t k = 0; k < resolved_indices.size(); ++k)
    {
      exprt src_row = build_index(array, resolved_indices[k], elem_type);
      exprt dst_row = build_index(
        build_symbol(result), from_integer(BigInt(k), size_type()), elem_type);

      for (BigInt col = 0; col < num_cols; ++col)
      {
        exprt src_elem =
          build_index(src_row, from_integer(col, size_type()), row_elem_type);
        exprt dst_elem =
          build_index(dst_row, from_integer(col, size_type()), row_elem_type);
        code_assignt assign(dst_elem, src_elem);
        assign.location() = location;
        converter_.add_instruction(assign);
      }
    }

    return build_symbol(result);
  }

  for (std::size_t k = 0; k < resolved_indices.size(); ++k)
  {
    exprt src_elem =
      build_index(array, resolved_indices[k], array_type.subtype());
    exprt dst_elem = build_index(
      build_symbol(result),
      from_integer(BigInt(k), size_type()),
      array_type.subtype());
    code_assignt assign(dst_elem, src_elem);
    assign.location() = location;
    converter_.add_instruction(assign);
  }

  return build_symbol(result);
}

exprt python_list::remove_function_calls_recursive(
  exprt &e,
  const nlohmann::json &node)
{
  // Bounds might generate intermediate calls, we need to add lhs to all of
  // them.
  const auto add_lhs_var_bound = [&](exprt &foo) -> exprt {
    if (!foo.is_function_call())
      return foo;
    code_function_callt &call = static_cast<code_function_callt &>(foo);
    symbolt &lhs = converter_.create_tmp_symbol(
      node, "__python_function_call_lhs$", size_type(), exprt());
    call.lhs() = build_symbol(lhs);
    converter_.add_instruction(call);
    return build_symbol(lhs);
  };

  auto res = add_lhs_var_bound(e);
  for (auto &ee : res.operands())
  {
    ee = add_lhs_var_bound(ee);
    remove_function_calls_recursive(ee, node);
  }

  return res;
}

const symbolt &python_list::get_str_slice_sym(bool by_codepoint)
{
  const std::string name =
    by_codepoint ? "__python_str_slice_cp" : "__python_str_slice";
  const std::string id = "c:@F@" + name;
  symbolt *sym = converter_.symbol_table().find_symbol(id);
  if (!sym)
  {
    symbolt new_symbol;
    new_symbol.name = name;
    new_symbol.id = id;
    new_symbol.mode = "C";
    new_symbol.is_extern = true;
    // char* __python_str_slice(const char*, long long, long long, long long)
    const type2tc char_ptr = pointer_type2tc(char_type2());
    const type2tc ll_type = get_int64_type();
    new_symbol.set_type(
      function_type2(char_ptr, {char_ptr, ll_type, ll_type, ll_type}));
    converter_.symbol_table().add(new_symbol);
    sym = converter_.symbol_table().find_symbol(id);
  }
  return *sym;
}

// Shared core of every ADR-NP-003 scalar pointer view producer (1-D slice,
// row, column, diagonal, ravel/.flat): builds a pointer_typet(elem_type)
// into array's own flat buffer at element offset `offset`, retypes
// current_lhs to it (its DECL has not been emitted yet at this point --
// see try_build_1d_pointer_view's comment below), and tracks
// {length, stride, readonly} for later consultation (len()/.shape/.ndim,
// indexed reads/writes, detach_numpy_pointer_views_of on source rebind).
// Callers have already validated eligibility; this function only
// assembles the result.
//
// The map is a single, frontend-only table with no per-branch state, so a
// name that is already a view can only be bound again to a view with the same
// layout over the same storage (accepts_numpy_view_binding): the pointer then
// takes either value at run time while one entry describes both. Any other
// rebind declines (std::nullopt) or, on a conditional path, is rejected.
std::optional<exprt> python_list::build_scalar_pointer_view(
  const exprt &array,
  const typet &elem_type,
  long long offset,
  std::size_t length,
  long long stride,
  bool readonly)
{
  const std::string lhs_id = converter_.current_lhs->identifier().as_string();
  const typet view_ptr_type = pointer_typet(elem_type);
  python_converter::numpy_scalar_pointer_view_infot info;
  info.length = length;
  info.stride = stride;
  info.readonly = readonly;
  info.shape = {length};
  if (!converter_.accepts_numpy_view_binding(
        lhs_id, info, view_ptr_type, array))
    return std::nullopt;

  // Pointer arithmetic, not build_index(array, offset, elem_type): an
  // empty view whose offset lands exactly at the source's element count
  // computes a one-past-the-end address, legal to form but not to
  // dereference (C 6.5.6p8). index2tc would route it through the array
  // bounds checker as an out-of-bounds subscript; add2tc over the decayed
  // pointer is checked under pointer, not array-index, rules.
  exprt base_ptr = scalar_storage_pointer(array, view_ptr_type);
  exprt view_ptr =
    build_add(base_ptr, from_integer(offset, size_type()), view_ptr_type);
  converter_.current_lhs->type() = view_ptr_type;
  converter_.update_symbol(*converter_.current_lhs);
  converter_.numpy_result_is_view_ = true;
  converter_.numpy_pointer_view_info_[lhs_id] = info;
  if (symbolt *lhs_symbol = converter_.find_symbol(lhs_id))
    converter_.numpy_pointer_view_info_[lhs_symbol->id.as_string()] = info;
  return view_ptr;
}

// ADR-NP-003 etapa 2: a literal-bound, literal-step 1-D slice assigned
// directly to a bare name (current_lhs set) becomes a strided pointer into
// the base array's own storage instead of an independent copy -- unit
// stride (v = a[1:3]), a larger step (v = a[::2]), or a negative step
// (v = a[::-1]), in which case literal_start (from literal_slice_length)
// is already the first element the slice visits, so stride is simply
// step_val, positive or negative. Reads/writes through either the view or
// the base then observe each other automatically via ordinary pointer
// semantics -- no manual synchronization needed. Declines (returns
// std::nullopt) for: step == 0 (a ValueError, not a view), char/string
// slices (own null-terminator semantics), a source element type that is
// itself an array (row/column views), a non-symbol base, any slice not
// the direct RHS of a plain assignment (current_lhs unset), and a source
// that is not a tracked numpy array -- `handle_range_slice` is shared by
// numpy arrays, plain Python lists, and bytes/str, and this ADR is
// numpy-scoped: a `bytes`/list slice must keep the existing copy
// semantics (github PR review, bytes_slice_len regression) -- the caller
// falls through to the existing copy for all of these.
std::optional<exprt> python_list::try_build_1d_pointer_view(
  const exprt &array,
  const typet &elem_type,
  long long step_val,
  bool needs_null_term,
  long long literal_start,
  long long static_slice_len)
{
  const namespacet ns(converter_.symbol_table());
  if (
    step_val == 0 || needs_null_term || ns.follow(elem_type).is_array() ||
    !array.is_symbol() || !converter_.current_lhs ||
    !converter_.current_lhs->is_symbol() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()) ||
    // literal_start < 0 only happens for an out-of-range negative-step
    // slice that resolves to zero elements (e.g. a[-10:1:-1]):
    // literal_slice_length clamps start to -1 as its "no elements" sentinel
    // for that case. Unlike one-past-the-end (legal to form, C 6.5.6p8),
    // &array[-1] forms a pointer *before* the object, which has no such
    // exemption -- always undefined behaviour, dereferenced or not. Fall
    // through to the existing copy path for this rather than form it.
    literal_start < 0)
    return std::nullopt;

  return build_scalar_pointer_view(
    array,
    elem_type,
    literal_start,
    static_cast<std::size_t>(static_slice_len),
    step_val,
    false);
}

namespace
{
typet innermost_element_type(typet type, const namespacet &ns)
{
  while (type.is_array())
    type = ns.follow(to_array_type(type).subtype());
  return type;
}

bool has_nonliteral_slice_bound(const nlohmann::json &slice_node)
{
  for (const char *key : {"lower", "upper"})
  {
    BigInt value;
    if (
      slice_node.contains(key) && !slice_node[key].is_null() &&
      !try_get_literal_int(slice_node[key], value))
      return true;
  }
  return false;
}

bool has_symbolic_axis(const std::vector<python_list::strided_axis> &axes)
{
  return std::any_of(
    axes.begin(), axes.end(), [](const python_list::strided_axis &axis) {
      return axis.symbolic();
    });
}

long long
constant_element_count(const std::vector<python_list::strided_axis> &axes)
{
  long long count = 1;
  for (const python_list::strided_axis &axis : axes)
    count *= axis.extent;
  return count;
}
} // namespace

python_list::symbolic_slice_params python_list::emit_symbolic_slice_params(
  const nlohmann::json &slice_node,
  const exprt &extent)
{
  const typet ll_type = signedbv_typet(64);
  const type2tc t = get_int64_type();
  const locationt loc = converter_.get_location_from_decl(slice_node);

  auto lit = [&](long long v) -> expr2tc {
    return constant_int2tc(t, BigInt(v));
  };
  auto to_ll = [&](const exprt &e) -> expr2tc { return build_typecast2(e, t); };
  // Every temporary is assigned once, so later reads see this slice's values
  // even if the bound or step variables change afterwards.
  auto emit_temp = [&](const char *name, const expr2tc &value) -> exprt {
    symbolt &sym = converter_.create_tmp_symbol(
      slice_node, name, ll_type, gen_zero(ll_type));
    code_declt decl(build_symbol(sym));
    decl.location() = loc;
    converter_.add_instruction(decl);
    code_assignt init(build_symbol(sym), migrate_expr_back(value));
    init.location() = loc;
    converter_.add_instruction(init);
    return build_symbol(sym);
  };
  auto bound_temp = [&](const char *key, const char *name) {
    std::optional<expr2tc> result;
    if (slice_node.contains(key) && !slice_node[key].is_null())
    {
      exprt e = converter_.get_expr(slice_node[key]);
      e = remove_function_calls_recursive(e, slice_node);
      result = to_ll(emit_temp(name, to_ll(e)));
    }
    return result;
  };

  const bool has_step =
    slice_node.contains("step") && !slice_node["step"].is_null();
  const expr2tc step = to_ll(emit_temp(
    "$numpy_step$",
    has_step ? to_ll(converter_.get_expr(slice_node["step"])) : lit(1)));
  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "ValueError", "slice step cannot be zero");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);
  throw_code.location() = loc;
  code_ifthenelset zero_guard;
  zero_guard.cond() = migrate_expr_back(equality2tc(step, lit(0)));
  zero_guard.then_case() = std::move(throw_code);
  zero_guard.location() = loc;
  zero_guard.location().property("skipped");
  converter_.add_instruction(zero_guard);

  // CPython's PySlice_AdjustIndices: a given bound is wrapped once when
  // negative and clamped to [min, max]; an omitted one takes `fallback`.
  const expr2tc n = to_ll(extent);
  const expr2tc last = sub2tc(t, n, lit(1));
  auto adjust = [&](
                  const std::optional<expr2tc> &bound,
                  const expr2tc &min,
                  const expr2tc &max,
                  const expr2tc &fallback) {
    if (!bound)
      return fallback;
    const expr2tc wrapped =
      if2tc(t, lessthan2tc(*bound, lit(0)), add2tc(t, *bound, n), *bound);
    return if2tc(
      t,
      lessthan2tc(wrapped, min),
      min,
      if2tc(t, greaterthan2tc(wrapped, max), max, wrapped));
  };
  const std::optional<expr2tc> lower = bound_temp("lower", "$numpy_lower$");
  const std::optional<expr2tc> upper = bound_temp("upper", "$numpy_upper$");
  const expr2tc forward = greaterthan2tc(step, lit(0));
  const expr2tc start = to_ll(emit_temp(
    "$numpy_slice_start$",
    if2tc(
      t,
      forward,
      adjust(lower, lit(0), n, lit(0)),
      adjust(lower, lit(-1), last, last))));
  const expr2tc stop = to_ll(emit_temp(
    "$numpy_slice_stop$",
    if2tc(
      t,
      forward,
      adjust(upper, lit(0), n, n),
      adjust(upper, lit(-1), last, lit(-1)))));

  auto count = [&](const expr2tc &span, const expr2tc &magnitude) {
    return add2tc(t, div2tc(t, sub2tc(t, span, lit(1)), magnitude), lit(1));
  };
  const expr2tc forward_count = if2tc(
    t, lessthan2tc(start, stop), count(sub2tc(t, stop, start), step), lit(0));
  const expr2tc backward_count = if2tc(
    t,
    greaterthan2tc(start, stop),
    count(sub2tc(t, start, stop), sub2tc(t, lit(0), step)),
    lit(0));
  const exprt length = emit_temp(
    "$numpy_view_len$", if2tc(t, forward, forward_count, backward_count));
  // An empty view keeps offset 0: start may be -1 (before the object).
  const exprt offset = emit_temp(
    "$numpy_view_offset$",
    if2tc(t, greaterthan2tc(to_ll(length), lit(0)), start, lit(0)));
  return {offset, emit_temp("$numpy_view_stride$", step), length};
}

exprt python_list::build_symbolic_step_slice(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  const std::string rejection =
    "TypeError: numpy view slicing requires a literal stride";
  const namespacet ns(converter_.symbol_table());
  const typet array_type = ns.follow(array.type());
  if (
    !array.is_symbol() || !array_type.is_array() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()) ||
    !to_array_type(array_type).size().is_constant())
    throw std::runtime_error(rejection);

  exprt *lhs = converter_.current_lhs;
  const bool as_view = lhs && lhs->is_symbol();
  // A discarded type probe only needs the result type, not the statements.
  if (!converter_.safe_to_emit_side_effecting_statement())
    return as_view ? build_typecast(
                       build_address_of(array),
                       pointer_typet(innermost_element_type(array_type, ns)))
                   : array;
  if (
    as_view &&
    converter_.numpy_pointer_view_info_.contains(lhs->identifier().as_string()))
    throw std::runtime_error(rejection);

  if (
    std::optional<exprt> view = try_build_strided_basic_view(
      array, {slice_node}, /*allow_plain_array=*/true))
    return *view;
  throw std::runtime_error(rejection);
}

exprt python_list::emit_ll_temp(
  const nlohmann::json &node,
  const char *name,
  const exprt &value)
{
  const typet ll_type = signedbv_typet(64);
  const locationt loc = converter_.get_location_from_decl(node);
  symbolt &sym =
    converter_.create_tmp_symbol(node, name, ll_type, gen_zero(ll_type));
  code_declt decl(build_symbol(sym));
  decl.location() = loc;
  converter_.add_instruction(decl);
  code_assignt init(build_symbol(sym), build_typecast(value, ll_type));
  init.location() = loc;
  converter_.add_instruction(init);
  return build_symbol(sym);
}

// np.eye/np.full can bind list objects; only numeric storage is strided.
static bool is_numeric_storage(const typet &elem_type)
{
  return is_number(elem_type) ||
         is_bool_type(python_expr::scalar_probe_type(elem_type)) ||
         is_complex_type(elem_type);
}

std::optional<python_list::strided_view_desc> python_list::contiguous_view_desc(
  const exprt &array,
  const typet &elem_type,
  const std::vector<std::size_t> &shape) const
{
  if (shape.empty() || !is_numeric_storage(elem_type))
    return std::nullopt;
  strided_view_desc desc;
  desc.elem_type = elem_type;
  const std::vector<long long> extents(shape.begin(), shape.end());
  const std::vector<long long> strides = contiguous_strides(extents);
  for (std::size_t axis = 0; axis < extents.size(); ++axis)
  {
    strided_axis described;
    described.extent = extents[axis];
    described.stride = strides[axis];
    desc.axes.push_back(described);
  }
  desc.base = scalar_storage_pointer(array, pointer_typet(elem_type));
  return desc;
}

std::vector<python_list::strided_axis>
python_list::tracked_view_axes(const std::string &view_id) const
{
  const auto &info = converter_.numpy_pointer_view_info_.at(view_id);
  auto constant_of = [](const exprt &value) {
    return binary2integer(to_constant_expr(value).value().c_str(), true)
      .to_int64();
  };
  auto is_symbolic = [](const std::vector<std::string> &ids, std::size_t axis) {
    return axis < ids.size() && !ids[axis].empty();
  };
  std::vector<strided_axis> axes;
  const std::size_t rank = info.shape.empty() ? 1 : info.shape.size();
  for (std::size_t axis = 0; axis < rank; ++axis)
  {
    strided_axis described;
    const exprt extent = converter_.numpy_view_extent(info, axis);
    const exprt stride = converter_.numpy_view_stride(info, axis);
    if (is_symbolic(info.shape_symbols, axis))
      described.extent_expr = extent;
    else
      described.extent = constant_of(extent);
    if (is_symbolic(info.stride_symbols, axis))
      described.stride_expr = stride;
    else
      described.stride = constant_of(stride);
    axes.push_back(described);
  }
  return axes;
}

std::optional<python_list::strided_view_desc>
python_list::describe_strided_view(const exprt &array)
{
  const namespacet ns(converter_.symbol_table());
  const typet type = ns.follow(array.type());

  if (type.is_array())
  {
    std::optional<std::vector<std::size_t>> shape =
      get_fixed_array_shape(type, converter_.symbol_table());
    if (!shape)
      return std::nullopt;
    return contiguous_view_desc(
      array, innermost_element_type(type, ns), *shape);
  }

  if (!type.is_pointer() || !array.is_symbol())
    return std::nullopt;
  const std::string id = array.identifier().as_string();
  const typet elem_type = innermost_element_type(ns.follow(type.subtype()), ns);
  const auto view = converter_.numpy_pointer_view_info_.find(id);
  if (view == converter_.numpy_pointer_view_info_.end())
  {
    // A numpy array parameter decays to a pointer; its tracked shape is the
    // contiguous layout it points at.
    const auto param = converter_.numpy_param_shapes_.find(id);
    if (param == converter_.numpy_param_shapes_.end())
      return std::nullopt;
    return contiguous_view_desc(array, elem_type, param->second);
  }
  if (!is_numeric_storage(elem_type))
    return std::nullopt;

  strided_view_desc desc;
  desc.elem_type = elem_type;
  desc.axes = tracked_view_axes(id);
  desc.readonly = view->second.readonly;
  desc.base = scalar_storage_pointer(array, pointer_typet(elem_type));
  return desc;
}

exprt python_list::register_strided_view(
  const strided_view_desc &source,
  const exprt &offset,
  const std::vector<strided_axis> &axes,
  bool readonly)
{
  const typet view_ptr_type = pointer_typet(source.elem_type);
  if (converter_.in_rhs_type_probe_)
    return source.base;

  // A constant-empty view keeps offset 0: a slice's start may be past the
  // object, and forming that pointer would be undefined.
  const bool known_empty =
    !has_symbolic_axis(axes) && constant_element_count(axes) == 0;
  exprt view_ptr = build_add(
    source.base,
    known_empty ? from_integer(0, size_type()) : offset,
    view_ptr_type);
  converter_.current_lhs->type() = view_ptr_type;
  converter_.update_symbol(*converter_.current_lhs);
  converter_.numpy_result_is_view_ = true;

  python_converter::numpy_scalar_pointer_view_infot info;
  info.readonly = readonly || source.readonly;
  for (const strided_axis &axis : axes)
  {
    info.shape.push_back(static_cast<std::size_t>(axis.extent));
    info.strides.push_back(axis.stride);
    info.shape_symbols.push_back(
      axis.extent_expr.is_not_nil() ? axis.extent_expr.identifier().as_string()
                                    : std::string());
    info.stride_symbols.push_back(
      axis.stride_expr.is_not_nil() ? axis.stride_expr.identifier().as_string()
                                    : std::string());
  }
  info.length = info.shape.front();
  info.stride = info.strides.front();
  const std::string lhs_id = converter_.current_lhs->identifier().as_string();
  converter_.numpy_pointer_view_info_[lhs_id] = info;
  if (symbolt *lhs_symbol = converter_.find_symbol(lhs_id))
    converter_.numpy_pointer_view_info_[lhs_symbol->id.as_string()] = info;
  return view_ptr;
}

exprt python_list::copy_strided_view(
  const strided_view_desc &source,
  const exprt &offset,
  const std::vector<strided_axis> &axes,
  const std::vector<std::size_t> *out_shape)
{
  const typet ptr_type = pointer_typet(source.elem_type);

  if (!has_symbolic_axis(axes))
  {
    std::vector<exprt> elems;
    std::vector<long long> index(axes.size(), 0);
    elems.reserve(static_cast<std::size_t>(constant_element_count(axes)));
    for (long long n = constant_element_count(axes); n > 0; --n)
    {
      long long delta = 0;
      for (std::size_t axis = 0; axis < axes.size(); ++axis)
        delta += index[axis] * axes[axis].stride;
      exprt position =
        build_add(offset, from_integer(delta, size_type()), size_type());
      elems.push_back(build_dereference(
        build_add(source.base, position, ptr_type), source.elem_type));
      for (std::size_t axis = axes.size(); axis-- > 0;)
      {
        if (++index[axis] < axes[axis].extent)
          break;
        index[axis] = 0;
      }
    }
    std::vector<std::size_t> shape;
    shape.reserve(axes.size());
    for (const strided_axis &axis : axes)
      shape.push_back(static_cast<std::size_t>(axis.extent));
    return converter_.materialize_numpy_elements(
      list_value_, out_shape ? *out_shape : shape, elems, source.elem_type);
  }

  // A run-time extent: copy into a variable-length array with loops. Nested
  // variable-length arrays are not supported downstream, so an N-D result
  // must be bound to a name (where it is a view) instead.
  if (axes.size() > 1)
  {
    if (converter_.in_rhs_type_probe_ || converter_.in_scratch_probe_)
      return source.base;
    throw std::runtime_error(
      "TypeError: an N-D numpy slice with run-time bounds must be assigned to "
      "a name");
  }
  typet result_type = source.elem_type;
  std::vector<python_converter::strided_copy_axis> copy_axes;
  copy_axes.reserve(axes.size());
  for (const strided_axis &axis : axes)
    copy_axes.push_back(
      {python_list::axis_extent(axis), python_list::axis_stride(axis)});
  for (std::size_t axis = axes.size(); axis-- > 0;)
    result_type = array_typet(
      result_type, build_typecast(copy_axes[axis].extent, size_type()));
  symbolt &result = converter_.create_tmp_symbol(
    list_value_, "$array_slice$", result_type, exprt());
  const locationt loc = converter_.get_location_from_decl(list_value_);
  code_declt result_decl(build_symbol(result));
  result_decl.location() = loc;
  converter_.add_instruction(result_decl);
  code_blockt copy_block;
  converter_.emit_strided_copy(
    copy_block, build_symbol(result), source.base, offset, copy_axes, loc);
  converter_.add_instruction(copy_block);
  return build_symbol(result);
}

static bool all_literal_indices(const std::vector<nlohmann::json> &idx_nodes)
{
  return std::all_of(
    idx_nodes.begin(), idx_nodes.end(), [](const nlohmann::json &node) {
      BigInt literal;
      if (node.value("_type", "") != "Slice")
        return try_get_literal_int(node, literal);
      return get_slice_step_info(node).literal &&
             !has_nonliteral_slice_bound(node);
    });
}

bool python_list::strided_basic_view_declines(
  const exprt &array,
  const std::vector<nlohmann::json> &idx_nodes,
  bool allow_plain_array) const
{
  const exprt *lhs = converter_.current_lhs;
  const bool as_view = lhs && lhs->is_symbol();
  // Plain arrays with literal indices keep their existing copy-based
  // handling unless the result is bound to a name; rank <= 2 keeps its
  // dedicated row/column views.
  if (as_view)
    return converter_.numpy_pointer_view_info_.contains(
      lhs->identifier().as_string());
  return !allow_plain_array && array.type().is_array() &&
         all_literal_indices(idx_nodes);
}

// Run-time slice of one axis: start/step/length are evaluated once into
// temporaries.
std::optional<python_list::strided_axis> python_list::runtime_slice_axis(
  const strided_axis &source,
  const nlohmann::json &node,
  exprt &offset)
{
  const typet ll_type = signedbv_typet(64);
  const exprt source_stride = python_list::axis_stride(source);
  const symbolic_slice_params params =
    emit_symbolic_slice_params(node, python_list::axis_extent(source));
  strided_axis axis;
  axis.extent_expr = params.length;
  const slice_step_info step = get_slice_step_info(node);
  if (step.literal && source.stride_expr.is_nil())
    axis.stride = source.stride * step.value;
  else
    axis.stride_expr = emit_ll_temp(
      node,
      "$numpy_axis_stride$",
      build_mul(params.stride, source_stride, ll_type));
  offset = build_add(
    offset,
    build_typecast(
      build_mul(params.offset, source_stride, ll_type), size_type()),
    size_type());
  return axis;
}

std::optional<python_list::strided_axis> python_list::slice_strided_axis(
  const strided_axis &source,
  const nlohmann::json &node,
  exprt &offset)
{
  const slice_step_info step = get_slice_step_info(node);
  if (step.literal_zero)
    return std::nullopt;
  if (!step.literal || has_nonliteral_slice_bound(node) || source.symbolic())
    return runtime_slice_axis(source, node, offset);
  long long start = 0;
  std::optional<long long> length =
    literal_slice_length(node, source.extent, step.value, &start);
  if (!length)
    return std::nullopt;
  if (*length > 0)
    offset = build_add(
      offset, from_integer(start * source.stride, size_type()), size_type());
  strided_axis axis;
  axis.extent = *length;
  axis.stride = source.stride * step.value;
  return axis;
}

// Adds an integer index of one axis to `offset`; false for a literal index
// out of range.
bool python_list::index_strided_axis(
  const strided_axis &source,
  const nlohmann::json &node,
  exprt &offset)
{
  BigInt literal;
  if (!try_get_literal_int(node, literal) || source.symbolic())
  {
    offset = build_add(
      offset,
      normalize_and_scale_index(
        converter_.get_expr(node),
        python_list::axis_extent(source),
        python_list::axis_stride(source),
        node),
      size_type());
    return true;
  }
  long long index = literal.to_int64();
  if (index < 0)
    index += source.extent;
  if (index < 0 || index >= source.extent)
    return false;
  offset = build_add(
    offset, from_integer(index * source.stride, size_type()), size_type());
  return true;
}

std::optional<exprt> python_list::try_build_strided_basic_view(
  const exprt &array,
  const std::vector<nlohmann::json> &idx_nodes,
  bool allow_plain_array)
{
  std::optional<strided_view_desc> src = describe_strided_view(array);
  if (
    !src || idx_nodes.size() > src->axes.size() ||
    strided_basic_view_declines(array, idx_nodes, allow_plain_array))
    return std::nullopt;

  const exprt *lhs = converter_.current_lhs;
  const bool as_view = lhs && lhs->is_symbol();
  std::vector<strided_axis> axes;
  exprt offset = from_integer(0, size_type());
  for (std::size_t axis_number = 0; axis_number < src->axes.size();
       ++axis_number)
  {
    const strided_axis &source = src->axes[axis_number];
    if (axis_number >= idx_nodes.size())
    {
      axes.push_back(source);
      continue;
    }
    const nlohmann::json &node = idx_nodes[axis_number];
    if (node.value("_type", "") == "Slice")
    {
      std::optional<strided_axis> sliced =
        slice_strided_axis(source, node, offset);
      if (!sliced)
        return std::nullopt;
      axes.push_back(*sliced);
    }
    else if (!index_strided_axis(source, node, offset))
      return std::nullopt;
  }
  if (axes.empty())
    return std::nullopt;

  if (as_view)
    return register_strided_view(*src, offset, axes);
  return copy_strided_view(*src, offset, axes);
}

// The root Name of a subscript chain, with every index from the outermost
// axis in; nullptr when the chain does not end at a Name.
static const nlohmann::json *flatten_subscript_chain(
  const nlohmann::json &element,
  std::vector<nlohmann::json> &indices)
{
  std::vector<std::vector<nlohmann::json>> groups;
  const nlohmann::json *node = &element;
  while (node->is_object() && node->value("_type", "") == "Subscript" &&
         node->contains("value") && node->contains("slice"))
  {
    const nlohmann::json &slice = (*node)["slice"];
    std::vector<nlohmann::json> group;
    if (slice.value("_type", "") == "Tuple" && slice.contains("elts"))
      group.assign(slice["elts"].begin(), slice["elts"].end());
    else
      group.push_back(slice);
    groups.push_back(std::move(group));
    node = &(*node)["value"];
  }
  if (!node->is_object() || node->value("_type", "") != "Name")
    return nullptr;
  for (auto group = groups.rbegin(); group != groups.rend(); ++group)
    indices.insert(indices.end(), group->begin(), group->end());
  return node;
}

exprt python_list::strided_index_offset(
  const strided_view_desc &src,
  const std::vector<nlohmann::json> &indices)
{
  if (indices.size() > src.axes.size())
    throw std::runtime_error(
      "IndexError: too many indices for array: array is " +
      std::to_string(src.axes.size()) + "-dimensional, but " +
      std::to_string(indices.size()) + " were indexed");
  exprt offset = from_integer(0, size_type());
  for (std::size_t axis = 0; axis < indices.size(); ++axis)
    offset = build_add(
      offset,
      normalize_and_scale_index(
        converter_.get_expr(indices[axis]),
        python_list::axis_extent(src.axes[axis]),
        python_list::axis_stride(src.axes[axis]),
        indices[axis]),
      size_type());
  return offset;
}

std::optional<exprt>
python_list::try_build_strided_view_index(const nlohmann::json &element)
{
  std::vector<nlohmann::json> indices;
  const nlohmann::json *node = flatten_subscript_chain(element, indices);
  if (!node)
    return std::nullopt;

  const auto view = converter_.numpy_pointer_view_info_.find(
    converter_.resolve_name_symbol_id(node->value("id", "")));
  if (
    view == converter_.numpy_pointer_view_info_.end() ||
    view->second.strides.empty() || view->second.shape.size() < 2)
    return std::nullopt;

  exprt *lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  const exprt array = converter_.get_expr(*node);
  converter_.current_lhs = lhs;
  std::optional<strided_view_desc> src = describe_strided_view(array);
  if (!src)
    return std::nullopt;

  const auto is_slice = [](const nlohmann::json &index) {
    return index.value("_type", "") == "Slice";
  };
  if (std::any_of(indices.begin(), indices.end(), is_slice))
  {
    if (
      std::optional<exprt> sliced =
        try_build_strided_basic_view(array, indices))
      return sliced;
    throw std::runtime_error(
      "TypeError: slicing an N-D numpy view of this form is not supported");
  }

  const exprt offset = strided_index_offset(*src, indices);
  const typet ptr_type = pointer_typet(src->elem_type);
  if (indices.size() == src->axes.size())
    return build_dereference(
      build_add(src->base, offset, ptr_type), src->elem_type);

  const std::vector<strided_axis> rest(
    src->axes.begin() + indices.size(), src->axes.end());
  if (
    lhs && lhs->is_symbol() &&
    !converter_.numpy_pointer_view_info_.contains(
      lhs->identifier().as_string()))
    return register_strided_view(*src, offset, rest);
  return copy_strided_view(*src, offset, rest);
}

std::optional<exprt> python_list::try_build_row_pointer_view(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  std::optional<row_pointer_view_info> info = get_row_pointer_view_info(
    array,
    slice_node,
    converter_.symbol_table(),
    converter_.current_lhs,
    converter_.numpy_array_symbols_.contains(array.identifier().as_string()));
  if (!info)
    return std::nullopt;

  return build_scalar_pointer_view(
    array,
    info->elem_type,
    info->row_index * info->col_count,
    static_cast<std::size_t>(info->col_count),
    1,
    false);
}

std::optional<exprt> python_list::build_contiguous_shaped_view(
  const exprt &array,
  const std::vector<std::size_t> &shape,
  std::size_t offset,
  bool readonly)
{
  std::optional<flat_array_shape_info> source = flat_shape_info_of(array);
  if (!source || shape.empty())
    return std::nullopt;

  if (converter_.in_rhs_type_probe_)
  {
    typet probe_type = source->elem_type;
    for (auto dim = shape.rbegin(); dim != shape.rend() - 1; ++dim)
      probe_type = converter_.type_handler_.build_array(probe_type, *dim);
    return build_typecast(
      scalar_storage_pointer(array, pointer_typet(source->elem_type)),
      pointer_typet(probe_type));
  }

  if (shape.size() == 1)
    return build_scalar_pointer_view(
      array, source->elem_type, offset, shape.front(), 1, readonly);

  const std::string lhs_id = converter_.current_lhs->identifier().as_string();
  const namespacet ns(converter_.symbol_table());
  typet row_type = source->elem_type;
  for (auto dim = shape.rbegin(); dim != shape.rend() - 1; ++dim)
    row_type = converter_.type_handler_.build_array(row_type, *dim);

  const typet view_ptr_type = pointer_typet(row_type);
  python_converter::numpy_scalar_pointer_view_infot info;
  info.length = shape.front();
  info.stride = 1;
  info.readonly = readonly;
  info.shape = shape;
  if (!converter_.accepts_numpy_view_binding(
        lhs_id, info, view_ptr_type, array))
    return std::nullopt;
  exprt scalar_base =
    scalar_storage_pointer(array, pointer_typet(source->elem_type));
  exprt view_ptr = build_typecast(
    build_add(
      scalar_base,
      from_integer(offset, size_type()),
      pointer_typet(source->elem_type)),
    view_ptr_type);
  converter_.current_lhs->type() = view_ptr_type;
  converter_.update_symbol(*converter_.current_lhs);
  converter_.numpy_result_is_view_ = true;

  converter_.numpy_pointer_view_info_[lhs_id] = info;
  converter_.numpy_param_shapes_[lhs_id] = shape;
  if (symbolt *lhs_symbol = converter_.find_symbol(lhs_id))
  {
    const std::string resolved_id = lhs_symbol->id.as_string();
    converter_.numpy_pointer_view_info_[resolved_id] = info;
    converter_.numpy_param_shapes_[resolved_id] = shape;
  }
  return view_ptr;
}

std::optional<exprt> python_list::try_build_nd_subarray_pointer_view(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  if (!can_build_scalar_pointer_view(
        array,
        converter_.current_lhs,
        converter_.numpy_array_symbols_.contains(
          array.identifier().as_string())))
    return std::nullopt;

  BigInt literal_index;
  if (!try_get_literal_int(slice_node, literal_index))
    return std::nullopt;

  // A plain array must be rank 3+ (rank-2 rows have their own scalar view); a
  // contiguous view already carries its full shape.
  std::vector<std::size_t> shape;
  const auto view =
    converter_.numpy_pointer_view_info_.find(array.identifier().as_string());
  if (view != converter_.numpy_pointer_view_info_.end())
    shape = view->second.shape;
  else if (
    std::optional<std::vector<std::size_t>> fixed =
      get_fixed_array_shape(array.type(), converter_.symbol_table()))
    shape = *fixed;
  if (
    shape.size() < (view != converter_.numpy_pointer_view_info_.end() ? 2 : 3))
    return std::nullopt;

  long long index = literal_index.to_int64();
  const long long outer = static_cast<long long>(shape.front());
  if (index < 0)
    index += outer;
  if (index < 0 || index >= outer)
    return std::nullopt;

  const std::vector<std::size_t> view_shape(shape.begin() + 1, shape.end());
  std::size_t row_elems = 1;
  for (std::size_t dim : view_shape)
    row_elems *= dim;
  return build_contiguous_shaped_view(
    array, view_shape, static_cast<std::size_t>(index) * row_elems, false);
}

struct chained_subarray_literal_indices
{
  std::string root_name;
  BigInt first;
  BigInt second;
};

std::optional<chained_subarray_literal_indices>
get_chained_subarray_literal_indices(const nlohmann::json &node)
{
  if (
    !node.is_object() || node.value("_type", "") != "Subscript" ||
    !node.contains("value") || !node["value"].is_object())
    return std::nullopt;

  const nlohmann::json &inner = node["value"];
  if (
    inner.value("_type", "") != "Subscript" || !inner.contains("value") ||
    !inner["value"].is_object() || inner["value"].value("_type", "") != "Name")
    return std::nullopt;

  BigInt first;
  BigInt second;
  if (!try_get_literal_int(inner["slice"], first))
    return std::nullopt;
  if (!try_get_literal_int(node["slice"], second))
    return std::nullopt;

  return chained_subarray_literal_indices{
    inner["value"].value("id", ""), first, second};
}

std::optional<std::pair<long long, long long>>
normalize_chained_subarray_indices(
  const std::vector<std::size_t> &shape,
  const chained_subarray_literal_indices &indices)
{
  if (shape.size() < 3)
    return std::nullopt;

  long long first = indices.first.to_int64();
  long long second = indices.second.to_int64();
  const long long first_dim = static_cast<long long>(shape[0]);
  const long long second_dim = static_cast<long long>(shape[1]);
  if (first < 0)
    first += first_dim;
  if (second < 0)
    second += second_dim;
  if (first < 0 || first >= first_dim || second < 0 || second >= second_dim)
    return std::nullopt;
  return std::make_pair(first, second);
}

std::optional<exprt> python_list::try_build_chained_subarray_pointer_view()
{
  std::optional<chained_subarray_literal_indices> indices =
    get_chained_subarray_literal_indices(list_value_);
  if (!indices)
    return std::nullopt;

  nlohmann::json root_node;
  root_node["_type"] = "Name";
  root_node["id"] = indices->root_name;
  exprt root = converter_.get_expr(root_node);
  if (!can_build_scalar_pointer_view(
        root,
        converter_.current_lhs,
        converter_.numpy_array_symbols_.contains(
          root.identifier().as_string())))
    return std::nullopt;

  const namespacet ns(converter_.symbol_table());
  const typet root_type = ns.follow(root.type());
  std::optional<std::vector<std::size_t>> shape =
    get_fixed_array_shape(root_type, converter_.symbol_table());
  if (!shape)
    return std::nullopt;

  std::optional<std::pair<long long, long long>> normalized =
    normalize_chained_subarray_indices(*shape, *indices);
  if (!normalized)
    return std::nullopt;

  std::size_t inner_block = 1;
  for (std::size_t axis = 2; axis < shape->size(); ++axis)
    inner_block *= (*shape)[axis];
  const long long offset =
    ((normalized->first * static_cast<long long>((*shape)[1])) +
     normalized->second) *
    static_cast<long long>(inner_block);

  typet selected_type = root_type;
  for (std::size_t axis = 0; axis < 2; ++axis)
    selected_type = ns.follow(to_array_type(selected_type).subtype());
  const typet view_type = ns.follow(to_array_type(selected_type).subtype());
  return build_scalar_pointer_view(
    root, view_type, offset, (*shape)[2], /*stride=*/1, false);
}

std::optional<exprt> python_list::try_build_pointer_array_index(
  const exprt &array,
  const exprt &pos_expr,
  const nlohmann::json &slice_node)
{
  if (!array.type().is_pointer())
    return std::nullopt;

  const typet pointee = converter_.ns.follow(array.type().subtype());
  if (!pointee.is_array())
    return std::nullopt;

  exprt guarded_pos =
    guard_numpy_pointer_view_index(array, pos_expr, slice_node);
  guarded_pos = guard_numpy_static_array_index(array, guarded_pos, slice_node);
  return build_index(array, guarded_pos, pointee);
}

exprt python_list::build_numpy_array_index_access(
  const exprt &array,
  const exprt &pos_expr,
  const nlohmann::json &slice_node)
{
  if (
    std::optional<exprt> chained_view =
      try_build_chained_subarray_pointer_view())
    return *chained_view;
  if (
    std::optional<exprt> subarray_view =
      try_build_nd_subarray_pointer_view(array, slice_node))
    return *subarray_view;
  if (
    std::optional<exprt> pointer_index =
      try_build_pointer_array_index(array, pos_expr, slice_node))
    return *pointer_index;

  exprt guarded_pos =
    guard_numpy_pointer_view_index(array, pos_expr, slice_node);
  guarded_pos = guard_numpy_static_array_index(array, guarded_pos, slice_node);
  return try_build_row_pointer_view(array, slice_node)
    .value_or(build_index(array, guarded_pos, array.type().subtype()));
}

// `col = a[:, j]` (single literal column of a fixed 2-D array): a pointer
// into a's own buffer starting at element j, with stride num_cols so
// col[i] lands on a[i][j]. Declines (returns std::nullopt, falls through
// to build_column_select's existing element-by-element copy) for a
// non-literal or out-of-range column index, a non-symbol/non-numpy-tracked
// base, or when current_lhs is unset -- build_column_select's own
// resolve_fixed_axis_index call still raises the correct IndexError for
// the out-of-range case, so this function does not duplicate that check.
std::optional<exprt> python_list::try_build_column_pointer_view(
  const exprt &array,
  const nlohmann::json &col_index_node)
{
  std::optional<column_pointer_view_info> info = get_column_pointer_view_info(
    array,
    col_index_node,
    converter_.symbol_table(),
    converter_.current_lhs,
    converter_.numpy_array_symbols_.contains(array.identifier().as_string()));
  if (!info)
    return std::nullopt;

  return build_scalar_pointer_view(
    array,
    info->elem_type,
    info->col_index,
    static_cast<std::size_t>(info->num_rows),
    info->num_cols,
    false);
}

// np.diagonal(a[, offset=k])/a.diagonal([k]): a read-only strided pointer
// into a's own buffer (see get_diagonal_pointer_view_info for the
// offset/length/stride math). Read-only because NumPy's own diagonal() is
// -- callers needing a mutable diagonal are expected to use
// np.fill_diagonal() instead, which mutates the source array directly.
std::optional<exprt>
python_list::try_build_diagonal_pointer_view(const exprt &array, long long k)
{
  if (
    !array.is_symbol() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()))
    return std::nullopt;

  std::optional<diagonal_pointer_view_info> info =
    get_diagonal_pointer_view_info(array, k, converter_.symbol_table());
  if (!info)
    return std::nullopt;

  if (converter_.in_rhs_type_probe_)
  {
    // create_symbol_for_unannotated_assign's type-inference pre-pass
    // converts a fresh `d = np.diagonal(a)`'s RHS once, before the real
    // `d` symbol (and current_lhs) exist, purely to learn its type -- the
    // exprt itself is discarded right after (only .type() is read), and a
    // real, current_lhs-correct second pass follows unconditionally for a
    // Call RHS (no cached-reuse trap the way a Subscript RHS has). Return
    // a same-typed placeholder rather than the actual view so that pass
    // succeeds instead of throwing "not assigned to a variable" for a
    // case that no longer applies by the second pass. Gated on the probe
    // flag specifically (not just current_lhs being unset), because a
    // genuinely nested use such as `np.diagonal(a)[i]` also has current_lhs
    // unset (Subscript nulls it while converting its base) but is never
    // re-converted with a valid target -- there the placeholder's raw,
    // unoffset pointer would silently stand in as the final value instead
    // of the correct strided one, so that case must fall through and
    // decline below instead.
    return build_typecast(
      build_address_of(array), pointer_typet(info->elem_type));
  }

  if (!converter_.current_lhs || !converter_.current_lhs->is_symbol())
    return std::nullopt;

  return build_scalar_pointer_view(
    array,
    info->elem_type,
    info->offset,
    static_cast<std::size_t>(info->length),
    info->stride,
    /*readonly=*/true);
}

// np.trace(a, offset=k): sum of the same elements np.diagonal(a, k) would
// view, without building a view -- a scalar reduction, not aliasing.
std::optional<exprt>
python_list::build_trace_reduction(const exprt &array, long long k)
{
  if (
    !array.is_symbol() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()))
    return std::nullopt;

  std::optional<fixed_2d_shape_info> shape =
    get_fixed_2d_shape_info(array, converter_.symbol_table());
  if (!shape)
    return std::nullopt;

  std::optional<diagonal_pointer_view_info> info =
    get_diagonal_pointer_view_info(array, k, converter_.symbol_table());
  if (!info)
    return std::nullopt;

  // NumPy promotes a bool or narrower-than-default-int element type to the
  // default int accumulator for trace (confirmed against NumPy 2.5.2:
  // trace() of a bool or int8 matrix returns int64, summing without
  // wrapping/truncating), while a float or already-default-width-or-wider
  // int element type keeps its own type.
  typet accumulator_type = shape->elem_type;
  const type2tc accumulator_t2 = scalar_probe_type(accumulator_type);
  if (
    is_bool_type(accumulator_t2) ||
    ((is_signedbv_type(accumulator_t2) || is_unsignedbv_type(accumulator_t2)) &&
     bv_width(accumulator_type) < bv_width(long_long_int_type())))
    accumulator_type = long_long_int_type();

  if (info->length <= 0)
    return from_integer(0, accumulator_type);

  long long row = k >= 0 ? 0 : -k;
  long long col = k >= 0 ? k : 0;

  exprt sum;
  for (long long i = 0; i < info->length; ++i, ++row, ++col)
  {
    exprt row_expr =
      build_index(array, from_integer(row, size_type()), shape->row_type);
    exprt elem_expr =
      build_index(row_expr, from_integer(col, size_type()), shape->elem_type);
    if (elem_expr.type() != accumulator_type)
      elem_expr = build_typecast(elem_expr, accumulator_type);
    sum = i == 0 ? elem_expr : build_add(sum, elem_expr, accumulator_type);
  }
  return sum;
}

namespace
{
// fill_diagonal accepts a scalar or a 1-D literal of scalars; an array/
// pointer-typed value (e.g. another ndarray passed by name) would otherwise
// be silently reinterpreted as an integer by code_assignt.
void reject_non_scalar_fill_diagonal_value(const typet &value_type)
{
  if (value_type.is_array() || value_type.is_pointer())
    throw std::runtime_error(
      "TypeError: numpy fill_diagonal value must be a scalar or 1-D "
      "literal");
}
} // namespace

// Evaluates value_node once and snapshots it into a fresh temporary, rather
// than letting the caller re-embed the same expression at multiple write
// sites: if it reads the array being mutated (e.g. a[0][0] + a[1][1]),
// re-evaluating it after earlier positions are already overwritten would
// observe partially-mutated state instead of the single, pre-mutation value
// NumPy computes once. Throws if the value isn't scalar-typed.
exprt python_list::snapshot_scalar_value(const nlohmann::json &value_node)
{
  exprt raw_value = converter_.get_expr(value_node);
  reject_non_scalar_fill_diagonal_value(raw_value.type());

  symbolt &tmp = converter_.create_tmp_symbol(
    value_node, "$fill_diagonal_value$", raw_value.type(), exprt());
  locationt location = converter_.get_location_from_decl(value_node);
  code_declt decl(build_symbol(tmp));
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt init(build_symbol(tmp), raw_value);
  init.location() = std::move(location);
  converter_.add_instruction(init);
  return build_symbol(tmp);
}

// np.fill_diagonal(a, value): mutates a's main diagonal in place, using the
// same offset/stride math as np.diagonal(a)/np.trace(a) with k=0. `value` is
// either a single scalar (snapshotted once and reused for every position) or
// a List literal, repeated (shorter than the diagonal) or truncated (longer)
// to fill it -- confirmed against NumPy 2.5.2: fill_diagonal(a, [10, 20]) on
// a 3-long diagonal writes [10, 20, 10], never raising for a length
// mismatch. Every literal element is still evaluated exactly once (Python
// itself evaluates the whole list literal up front to construct it, whether
// or not every element ends up used) and snapshotted before any position is
// written, both to honour that once-each evaluation and, for elements that
// do repeat, to avoid re-reading an element expression that depends on `a`
// against already-mutated state.
bool python_list::try_build_fill_diagonal_mutation(
  const exprt &array,
  const nlohmann::json &value_node)
{
  if (
    !array.is_symbol() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()))
    return false;

  std::optional<fixed_2d_shape_info> shape =
    get_fixed_2d_shape_info(array, converter_.symbol_table());
  if (!shape)
    return false;

  std::optional<diagonal_pointer_view_info> info =
    get_diagonal_pointer_view_info(array, /*k=*/0, converter_.symbol_table());
  if (!info || info->length <= 0)
    return true;

  const bool value_is_list_literal = value_node.value("_type", "") == "List";
  const nlohmann::json *elts =
    value_is_list_literal && value_node.contains("elts") ? &value_node["elts"]
                                                         : nullptr;
  if (value_is_list_literal && (!elts || elts->empty()))
    return true;

  std::vector<exprt> element_values;
  if (value_is_list_literal)
  {
    element_values.reserve(elts->size());
    for (const auto &elt_node : *elts)
      element_values.push_back(snapshot_scalar_value(elt_node));
  }
  else
    element_values.push_back(snapshot_scalar_value(value_node));

  for (long long i = 0; i < info->length; ++i)
  {
    exprt row_expr =
      build_index(array, from_integer(i, size_type()), shape->row_type);
    exprt elem_lhs =
      build_index(row_expr, from_integer(i, size_type()), shape->elem_type);
    const exprt &value_expr =
      element_values[static_cast<std::size_t>(i) % element_values.size()];
    converter_.add_instruction(code_assignt(elem_lhs, value_expr));
  }
  return true;
}

// np.ravel(a)/a.ravel(): a writable, contiguous pointer view into a's own
// buffer ({offset=0, length=total elements, stride=1}) for a fixed-shape
// 1-D or 2-D array. 3-D+ declines (returns std::nullopt) and falls back to
// the pre-existing copy path (see the shared ravel/flatten/nditer handling
// in numpy_call_expr.cpp, tried only after this declines) -- flatten()
// itself is a distinct dispatch and always stays a copy.
std::optional<flat_array_shape_info>
python_list::flat_shape_info_of(const exprt &array) const
{
  std::vector<std::size_t> view_shape;
  if (array.is_symbol())
  {
    const auto view =
      converter_.numpy_pointer_view_info_.find(array.identifier().as_string());
    if (view != converter_.numpy_pointer_view_info_.end())
    {
      const auto &info = view->second;
      if (info.is_symbolic())
        return std::nullopt;
      if (
        !info.strides.empty() &&
        info.strides !=
          contiguous_strides(
            std::vector<long long>(info.shape.begin(), info.shape.end())))
        return std::nullopt;
      // A unit-stride 1-D view is contiguous as well.
      if (info.shape.size() == 1 && info.stride == 1)
      {
        const namespacet ns(converter_.symbol_table());
        return flat_array_shape_info{
          ns.follow(array.type().subtype()),
          static_cast<long long>(info.length)};
      }
      view_shape = info.shape;
    }
  }
  return get_flat_shape_info(array, view_shape, converter_.symbol_table());
}

exprt python_list::scalar_storage_pointer(
  const exprt &array,
  const typet &scalar_ptr_type) const
{
  return build_typecast(
    array.type().is_pointer() ? array : build_address_of(array),
    scalar_ptr_type);
}

std::optional<exprt>
python_list::try_build_ravel_pointer_view(const exprt &array)
{
  if (
    !array.is_symbol() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()))
    return std::nullopt;

  std::optional<flat_array_shape_info> shape = flat_shape_info_of(array);
  if (!shape)
    return std::nullopt;

  if (converter_.in_rhs_type_probe_)
    return scalar_storage_pointer(array, pointer_typet(shape->elem_type));

  if (!converter_.current_lhs || !converter_.current_lhs->is_symbol())
    return std::nullopt;

  return build_scalar_pointer_view(
    array,
    shape->elem_type,
    /*offset=*/0,
    static_cast<std::size_t>(shape->total_length),
    /*stride=*/1,
    /*readonly=*/false);
}

// A slice of a pointer view: a view of the same storage when bound to a new
// name, a copy of its elements otherwise.
std::optional<exprt> python_list::try_build_numpy_view_subview(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  if (
    !array.is_symbol() || !converter_.numpy_pointer_view_info_.contains(
                            array.identifier().as_string()))
    return std::nullopt;
  return try_build_strided_basic_view(
    array, {slice_node}, /*allow_plain_array=*/true);
}

std::optional<exprt> python_list::try_copy_numpy_pointer_view_slice(
  const exprt &array,
  const typet &elem_type,
  const nlohmann::json &slice_node,
  long long step_val,
  bool literal_step)
{
  if (
    std::optional<exprt> subview =
      try_build_numpy_view_subview(array, slice_node))
    return subview;
  if (!literal_step || !array.is_symbol())
    return std::nullopt;

  auto info_it =
    converter_.numpy_pointer_view_info_.find(array.identifier().as_string());
  if (info_it == converter_.numpy_pointer_view_info_.end())
    return std::nullopt;
  // Slicing a non-unit-stride view (column, stepped, diagonal) is outside
  // this PR's scope: src_index below assumes the source's own logical
  // indices map 1:1 onto pointer offsets, true only for stride 1. Declining
  // here (instead of rejecting) would fall through to the generic
  // array/list slicing path below, which does not recognise a pointer-typed
  // operand and mishandles it as a runtime list, so reject explicitly.
  if (info_it->second.stride != 1)
    throw std::runtime_error(
      "TypeError: slicing a strided numpy view is not supported");

  long long literal_start = 0;
  std::optional<long long> static_slice_len = literal_slice_length(
    slice_node,
    static_cast<long long>(info_it->second.length),
    step_val,
    &literal_start);
  if (!static_slice_len)
    return std::nullopt;

  array_typet result_type(
    elem_type, from_integer(*static_slice_len, size_type()));
  symbolt &result = converter_.create_tmp_symbol(
    slice_node, "$array_slice$", result_type, exprt());

  code_declt result_decl(build_symbol(result));
  result_decl.location() = converter_.get_location_from_decl(slice_node);
  converter_.add_instruction(result_decl);

  for (long long idx = 0; idx < *static_slice_len; ++idx)
  {
    const long long src_index = literal_start + (idx * step_val);
    exprt src =
      build_index(array, from_integer(src_index, size_type()), elem_type);
    exprt dst = build_index(
      build_symbol(result), from_integer(idx, size_type()), elem_type);
    converter_.add_instruction(code_assignt(dst, src));
  }

  return build_symbol(result);
}

// The step of a str slice as a run-time value. A step that is not a constant
// is held in a temporary and raises ValueError when it is zero.
exprt python_list::str_slice_step(
  const nlohmann::json &slice_node,
  long long step_val,
  bool literal_step)
{
  const signedbv_typet ll_type(64);
  if (literal_step)
    return from_integer(step_val, ll_type);
  exprt step = converter_.get_expr(slice_node["step"]);
  if (!is_signedbv_type(migrate_type(step.type())))
  {
    refuse_nonconstant_step(slice_node, false);
    return from_integer(step_val, ll_type);
  }
  const exprt held = emit_ll_temp(
    slice_node,
    "$slice_step$",
    remove_function_calls_recursive(step, slice_node));
  code_ifthenelset guard;
  guard.cond() = build_equal(held, gen_zero(ll_type));
  guard.then_case() =
    code_expressiont(converter_.get_exception_handler().gen_exception_raise(
      "ValueError", "slice step cannot be zero"));
  guard.location() = converter_.get_location_from_decl(slice_node);
  converter_.add_instruction(guard);
  return held;
}

// l[a:b:s] of an untyped list with s known only at run time. The model clamps
// the bounds for the sign s has, and copies each element as a constant-step
// slice does.
exprt python_list::symbolic_step_list_slice(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  std::vector<exprt> args{
    array.type().is_pointer() ? array : build_address_of(array)};
  const std::vector<exprt> bounds = typed_slice_bounds(slice_node);
  args.insert(args.end(), bounds.begin(), bounds.end());
  args.push_back(str_slice_step(slice_node, 1, false));
  const shallow_push_call push = select_shallow_push(
    array, from_integer(uniform_elem_size(array), size_type()));
  args.push_back(from_integer(
    std::hash<std::string>{}(converter_.get_type_handler().type_to_string(
      converter_.get_type_handler().get_list_type())),
    size_type()));
  args.push_back(
    gen_boolean(push.func->id == "c:@F@__ESBMC_list_push_shallow_tagged"));
  args.push_back(build_typecast(push.last_arg, size_type()));
  return typed_new_list("c:@F@__ESBMC_list_slice_step", args);
}

// A slice whose step is neither a literal nor a once-bound constant is refused
// where only a constant step is modelled, instead of slicing with step 1.
void python_list::refuse_nonconstant_step(
  const nlohmann::json &slice_node,
  bool constant_step)
{
  if (constant_step)
    return;
  code_assertt check{false_exprt()};
  check.location() = converter_.get_location_from_decl(slice_node);
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: slicing with a step that is not a constant");
  converter_.add_instruction(check);
}

void python_list::emit_slice_zero_step_raise(
  const nlohmann::json &slice_node,
  bool literal_zero_step)
{
  if (!literal_zero_step)
    return;

  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "ValueError", "slice step cannot be zero");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);
  throw_code.location() = converter_.get_location_from_decl(slice_node);
  converter_.add_instruction(throw_code);
}

// Normalizes a logical (possibly negative) numpy-view index against
// `length`, raises IndexError if still out of bounds after normalizing, and
// scales the result by `stride` (a view's indices are logical (0..length),
// but a non-unit-stride view's pointer offsets into the *source's* flat
// buffer). Shared by guard_numpy_pointer_view_index (a registered view
// symbol's own length/stride) and try_build_flat_index_assignment_target
// (a.flat[i]'s length/stride computed on the fly, with no registered view
// symbol involved).
exprt python_list::normalize_and_scale_index(
  const exprt &index,
  long long length,
  long long stride,
  const nlohmann::json &slice_node)
{
  const typet ll_type = signedbv_typet(64);
  return normalize_and_scale_index(
    index,
    from_integer(length, ll_type),
    from_integer(stride, ll_type),
    slice_node);
}

exprt python_list::normalize_and_scale_index(
  const exprt &index,
  const exprt &length,
  const exprt &stride,
  const nlohmann::json &slice_node)
{
  const typet ll_type = signedbv_typet(64);
  const locationt loc = converter_.get_location_from_decl(slice_node);
  symbolt &idx_sym = converter_.create_tmp_symbol(
    slice_node, "$numpy_view_idx$", ll_type, gen_zero(ll_type));
  code_declt idx_decl(build_symbol(idx_sym));
  idx_decl.location() = loc;
  converter_.add_instruction(idx_decl);

  code_assignt idx_init(build_symbol(idx_sym), build_typecast(index, ll_type));
  idx_init.location() = loc;
  converter_.add_instruction(idx_init);

  const exprt &view_len = length;
  exprt idx_lt_zero =
    build_less_than(build_symbol(idx_sym), from_integer(0, ll_type));
  code_assignt normalize(
    build_symbol(idx_sym), build_add(build_symbol(idx_sym), view_len, ll_type));
  normalize.location() = loc;

  code_ifthenelset normalize_guard;
  normalize_guard.cond() = std::move(idx_lt_zero);
  normalize_guard.then_case() = std::move(normalize);
  normalize_guard.location() = loc;
  normalize_guard.location().property("skipped");
  converter_.add_instruction(normalize_guard);

  const type2tc ll_type2 = get_int64_type();
  const expr2tc idx2 = symbol_expr2tc(idx_sym);
  expr2tc len2;
  migrate_expr(view_len, len2);
  expr2tc still_negative = lessthan2tc(idx2, gen_zero(ll_type2));
  expr2tc past_end = greaterthanequal2tc(idx2, len2);

  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "IndexError", "index is out of bounds for numpy view");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);
  throw_code.location() = loc;

  code_ifthenelset oob_guard;
  oob_guard.cond() = migrate_expr_back(or2tc(still_negative, past_end));
  oob_guard.then_case() = std::move(throw_code);
  oob_guard.location() = loc;
  oob_guard.location().property("skipped");
  converter_.add_instruction(oob_guard);

  exprt scaled = stride == from_integer(1, ll_type)
                   ? build_symbol(idx_sym)
                   : build_mul(build_symbol(idx_sym), stride, ll_type);
  return build_typecast(scaled, size_type());
}

exprt python_list::guard_numpy_pointer_view_index(
  const exprt &array,
  const exprt &index,
  const nlohmann::json &slice_node)
{
  if (!array.is_symbol() || !array.type().is_pointer())
    return index;

  const auto info_it =
    converter_.numpy_pointer_view_info_.find(array.identifier().as_string());
  if (info_it == converter_.numpy_pointer_view_info_.end())
    return index;

  const auto &info = info_it->second;
  if (info.is_symbolic())
    return normalize_and_scale_index(
      index,
      converter_.numpy_view_extent(info, 0),
      converter_.numpy_view_stride(info, 0),
      slice_node);
  return normalize_and_scale_index(index, info.length, info.stride, slice_node);
}

exprt python_list::guard_numpy_static_array_index(
  const exprt &array,
  const exprt &index,
  const nlohmann::json &slice_node)
{
  if (
    index.is_constant() || !converter_.safe_to_emit_side_effecting_statement())
    return index;

  if (is_numpy_param_negative_index_target(array))
  {
    const std::vector<std::size_t> &shape =
      converter_.numpy_param_shapes_.at(array.identifier().as_string());
    return normalize_and_scale_index(
      index, static_cast<long long>(shape[0]), /*stride=*/1, slice_node);
  }

  if (!array.type().is_array())
    return index;

  const array_typet &array_type = to_array_type(array.type());
  if (!array_type.size().is_constant())
    return index;

  const long long length =
    binary2integer(array_type.size().value().c_str(), false).to_int64();
  return normalize_and_scale_index(index, length, /*stride=*/1, slice_node);
}

std::optional<exprt> python_list::try_build_flat_index_assignment_target(
  const exprt &array,
  const nlohmann::json &index_node)
{
  if (
    !array.is_symbol() ||
    !converter_.numpy_array_symbols_.contains(array.identifier().as_string()))
    return std::nullopt;

  std::optional<flat_array_shape_info> shape = flat_shape_info_of(array);
  if (!shape)
    return std::nullopt;

  exprt index = converter_.get_expr(index_node);
  exprt normalized_idx = normalize_and_scale_index(
    index, shape->total_length, /*stride=*/1, index_node);

  const typet ptr_type = pointer_typet(shape->elem_type);
  exprt base_ptr = scalar_storage_pointer(array, ptr_type);
  exprt elem_ptr = build_add(base_ptr, normalized_idx, ptr_type);
  return build_dereference(elem_ptr, shape->elem_type);
}

/// A dict view (d.keys()[:] / d.values()[:]) is a member expression, so
/// handle_range_slice's element-by-element copy never runs and its id-keyed
/// fallbacks cannot reach it: the entries live under the dict's internal list
/// id. Without this the slice result is untyped and a tuple element reads back
/// as a bare pointer, which unpacking then rejects.
void python_list::copy_dict_view_elem_types(
  const exprt &array,
  const std::string &sliced_id)
{
  if (elem_types().size(sliced_id) != 0 || array.id() != exprt::member)
    return;

  const exprt &dict_sym = array.op0();
  const std::string component =
    to_member_expr(array).get_component_name().as_string();
  if (!dict_sym.is_symbol() || (component != "keys" && component != "values"))
    return;

  const std::string &src = python_dict_handler::get_internal_list_id(
    dict_sym.identifier().as_string(), component == "keys");
  if (!src.empty())
    elem_types().assign_from(src, sliced_id);

  // Values live in the dict_value_types slot rather than the values-list's
  // elements slot, so the copy above is a no-op for them.
  if (component == "values" && elem_types().size(sliced_id) == 0)
  {
    const typet value_t =
      converter_.get_dict_handler()->recorded_value_type(dict_sym);
    if (!value_t.is_nil() && !value_t.is_empty())
      elem_types().record(sliced_id, std::string(), value_t);
  }
}

/// list(d.keys())[a:b] slices the copy just built, which nothing else can
/// reach, so the dict view's types it carries still hold.
void python_list::copy_list_of_dict_view_elem_types(
  const exprt &array,
  const std::string &sliced_id)
{
  const nlohmann::json &node = list_value_["value"];
  if (
    elem_types().size(sliced_id) != 0 || !array.is_symbol() ||
    node.value("_type", "") != "Call" ||
    node["func"].value("id", "") != "list" || node["args"].size() != 1)
    return;

  const nlohmann::json &arg = node["args"][0];
  if (
    arg.value("_type", "") != "Call" ||
    arg["func"].value("_type", "") != "Attribute")
    return;

  const std::string view = arg["func"].value("attr", "");
  if (view == "keys" || view == "values")
    elem_types().assign_from(array.identifier().as_string(), sliced_id);
}

// A numpy array parameter (decayed to a pointer) is sliced through its
// tracked shape, like a local array.
std::optional<exprt> python_list::try_build_numpy_param_slice_view(
  const exprt &array,
  const typet &resolved_array_type,
  const nlohmann::json &slice_node)
{
  if (
    !array.is_symbol() || !resolved_array_type.is_pointer() ||
    type_utils::is_char_storage(resolved_array_type.subtype()))
    return std::nullopt;
  const std::string id = array.identifier().as_string();
  if (
    !converter_.numpy_param_shapes_.contains(id) ||
    converter_.numpy_pointer_view_info_.contains(id))
    return std::nullopt;
  return try_build_strided_basic_view(
    array, {slice_node}, /*allow_plain_array=*/true);
}

// A run-time step, or run-time bounds on an array bound to a name, is
// lowered with run-time offset/extent/stride temporaries.
bool python_list::is_runtime_numpy_slice(
  const exprt &array,
  const typet &elem_type,
  const nlohmann::json &slice_node) const
{
  if (type_utils::is_char_storage(elem_type))
    return false;
  if (!get_slice_step_info(slice_node).literal)
    return true;
  const bool bound_to_name =
    converter_.current_lhs && converter_.current_lhs->is_symbol() &&
    array.is_symbol() &&
    converter_.numpy_array_symbols_.contains(array.identifier().as_string());
  return bound_to_name && (has_nonliteral_slice_bound(slice_node) ||
                           converter_.ns.follow(elem_type).is_array());
}

// A mixed int/float literal stores every element as a float, so a slice of it
// must read them as floats too.
static typet
source_numeric_type(const element_type_registry &registry, const exprt &array)
{
  return array.is_symbol()
           ? registry.numeric_element_type(array.identifier().as_string())
           : typet();
}

static typet prefer_float(const typet &source_numeric, const typet &element)
{
  return is_floatbv_type(scalar_probe_type(source_numeric)) ? source_numeric
                                                            : element;
}

static void record_float_slice_type(
  element_type_registry &registry,
  const exprt &array,
  const std::string &sliced_id)
{
  if (registry.size(sliced_id) != 0)
    return;
  const typet source_numeric = source_numeric_type(registry, array);
  if (is_floatbv_type(scalar_probe_type(source_numeric)))
    registry.record(sliced_id, std::string(), source_numeric);
}

/// The index of the first element that @p slice takes, when it takes every
/// element from a constant one on.
static std::optional<size_t> constant_slice_start(const nlohmann::json &slice)
{
  const auto bound = [&slice](const char *name) {
    return slice.is_object() ? slice.value(name, nlohmann::json())
                             : nlohmann::json();
  };
  if (!bound("step").is_null())
    return std::nullopt;
  const nlohmann::json lower = bound("lower");
  if (lower.is_null())
    return 0;
  const nlohmann::json value = lower.value("value", nlohmann::json());
  return value.is_number_unsigned() ? std::optional(value.get<size_t>())
                                    : std::nullopt;
}

/// Records for @p sliced_id, a slice of @p array that has no element types yet,
/// those recorded for @p array: the one of each element when the position of
/// the first is known, else the type they share.
static void record_source_elem_types(
  element_type_registry &registry,
  const exprt &array,
  const nlohmann::json &slice,
  const std::string &sliced_id)
{
  if (registry.size(sliced_id) != 0 || !array.is_symbol())
    return;
  const std::string source_id = array.identifier().as_string();
  const element_type_registry::entries *recorded = registry.find(source_id);
  if (!recorded || registry.is_mixed(source_id))
    return;
  const std::optional<size_t> start = constant_slice_start(slice);
  const typet shared = registry.uniform_element_type(source_id);
  if (start)
  {
    // A read past the recorded elements takes the last one.
    const element_type_registry::entries from_start(
      recorded->begin() + std::min(*start, recorded->size() - 1),
      recorded->end());
    for (const auto &[elem_id, elem_type] : from_start)
      registry.record(sliced_id, elem_id, elem_type);
  }
  else if (shared != typet())
    registry.assign(sliced_id, shared);
}

exprt python_list::handle_range_slice(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  const namespacet ns(converter_.symbol_table());
  const typet resolved_array_type = ns.follow(array.type());

  // Handle regular array/string slicing (not list slicing)
  // String parameters come as pointer-to-char, so handle both arrays and char
  // pointers
  bool is_string_slice =
    resolved_array_type.is_array() ||
    (resolved_array_type.is_pointer() &&
     type_utils::is_char_storage(resolved_array_type.subtype()));

  // Determine step value (default 1).
  const slice_step_info literal_step = get_slice_step_info(slice_node);
  // Python raises ValueError on step==0. Raise it from the frontend (a
  // cpp-throw) so try/except ValueError can catch it — a code_assert would be
  // an uncatchable property violation. The raise diverts control, so the rest
  // of the slice IR (kept consistent with step_val==1) is a dead path.
  emit_slice_zero_step_raise(slice_node, literal_step.literal_zero);

  if (
    std::optional<exprt> param_view =
      try_build_numpy_param_slice_view(array, resolved_array_type, slice_node))
    return *param_view;

  if (
    std::optional<exprt> slice_copy = try_copy_numpy_pointer_view_slice(
      array,
      resolved_array_type.subtype(),
      slice_node,
      literal_step.value,
      literal_step.literal))
    return *slice_copy;

  const slice_step_info step_info =
    once_bound_slice_step(converter_, slice_node, literal_step);
  emit_slice_zero_step_raise(
    slice_node, step_info.literal_zero != literal_step.literal_zero);
  const long long step_val = step_info.value;
  bool negative_step = (step_val < 0);

  if (is_string_slice)
  {
    locationt location = converter_.get_location_from_decl(slice_node);

    // For pointer types (function parameters), delegate to __python_str_slice
    // which uses __ESBMC_alloca and survives function returns. It also takes a
    // step only known at run time.
    const bool by_codepoint = converter_.has_non_ascii_str_literal();
    if (
      std::optional<exprt> str = str_slice_model_operand(
        array, resolved_array_type, step_info.literal, by_codepoint))
    {
      const symbolt &slice_func_ref = get_str_slice_sym(by_codepoint);

      // Extract start/end bounds from slice node
      auto get_bound_expr =
        [&](const std::string &name, const exprt &default_val) -> exprt {
        if (!slice_node.contains(name) || slice_node[name].is_null())
          return default_val;

        const auto &bound = slice_node[name];
        if (bound["_type"] == "UnaryOp" && bound["op"]["_type"] == "USub")
        {
          exprt abs_value = converter_.get_expr(bound["operand"]);
          abs_value = remove_function_calls_recursive(abs_value, slice_node);
          // 0 - (int64)abs_value: both operands are signedbv64 (same width).
          return build_sub(
            from_integer(0, signedbv_typet(64)),
            build_typecast(abs_value, signedbv_typet(64)),
            signedbv_typet(64));
        }
        exprt e = converter_.get_expr(bound);
        e = remove_function_calls_recursive(e, slice_node);
        return build_typecast(e, signedbv_typet(64));
      };

      exprt step_expr = str_slice_step(slice_node, step_val, step_info.literal);
      // Defaults: for positive step start=0,end=MAX; for negative step
      // start=MAX,end=MIN We use large sentinel values; __python_str_slice
      // clamps them
      const signedbv_typet ll_type(64);
      const exprt negative = build_less_than(step_expr, gen_zero(ll_type));
      exprt start_expr = get_bound_expr(
        "lower",
        build_if(negative, from_integer(999999, ll_type), gen_zero(ll_type)));
      exprt end_expr = get_bound_expr(
        "upper",
        build_if(
          negative,
          from_integer(-999999, ll_type),
          from_integer(999999, ll_type)));

      // Call __python_str_slice(s, start, end, step) as side-effect expression
      exprt slice_call = build_call_expr(
        slice_func_ref,
        pointer_typet(char_type()),
        {*str, start_expr, end_expr, step_expr});
      slice_call.location() = std::move(location);

      return slice_call;
    }

    // For array types (local string literals), generate inline loop
    const type2tc size_t2 = size_type2();
    auto to_size = [&](const expr2tc &e) -> expr2tc {
      return !is_nil_expr(e) && e->type == size_t2 ? e
                                                   : typecast2tc(size_t2, e);
    };

    // Determine element type and logical length
    typet elem_type;
    expr2tc logical_len;

    {
      const array_typet &src_type = to_array_type(resolved_array_type);
      elem_type = src_type.subtype();
      const expr2tc array_len = to_size(migrate_expr(src_type.size()));
      // For char arrays (strings), exclude null terminator from logical length
      logical_len = type_utils::is_char_storage(elem_type)
                      ? sub2tc(size_t2, array_len, gen_one(size_t2))
                      : array_len;
    }

    if (is_runtime_numpy_slice(array, elem_type, slice_node))
      return build_symbolic_step_slice(array, slice_node);

    // Process slice bounds (handles null, negative indices)
    auto process_bound = [&](
                           const std::string &bound_name,
                           const expr2tc &default_value) -> expr2tc {
      if (!slice_node.contains(bound_name) || slice_node[bound_name].is_null())
        return to_size(default_value);

      const auto &bound = slice_node[bound_name];

      exprt e = converter_.get_expr(bound);
      e = remove_function_calls_recursive(e, slice_node);
      if (!negative_step)
        return normalize_positive_slice_bound(e, logical_len);
      return normalize_reverse_slice_bound(e, logical_len);
    };

    // Process bounds: defaults depend on step direction
    expr2tc lower;
    expr2tc upper;
    if (negative_step)
    {
      // Default lower = len - 1, default upper = -1 (before index 0).
      lower =
        process_bound("lower", sub2tc(size_t2, logical_len, gen_one(size_t2)));
      upper = process_bound("upper", from_integer(-1, signed_size_type2()));
    }
    else
    {
      lower = process_bound("lower", gen_zero(size_t2));
      upper = process_bound("upper", logical_len);
    }

    // Calculate slice length
    const long long abs_step = std::llabs(step_val);
    const expr2tc step_size = from_integer(abs_step, size_t2);
    expr2tc slice_len;
    if (negative_step)
      slice_len = reverse_slice_length(lower, upper, abs_step);
    else
    {
      slice_len = nonnegative_slice_span(lower, upper);
      // For step > 1: length = ceil(max(upper - lower, 0) / step)
      if (step_val != 1)
        slice_len = div2tc(
          size_t2,
          add2tc(size_t2, slice_len, from_integer(step_val - 1, size_t2)),
          step_size);
    }

    // Char-array slices (strings) keep a trailing null terminator so the
    // strlen-based length and C-string consumers stay correct. Non-char element
    // arrays (e.g. bytes, modelled as wide-int arrays) must NOT carry a phantom
    // null element: len() counts elements there, so an extra slot would
    // over-count. Size the result accordingly.
    const bool needs_null_term = type_utils::is_char_storage(elem_type);
    expr2tc result_size = slice_len;
    if (step_info.literal)
    {
      const array_typet &src_type = to_array_type(resolved_array_type);
      if (!src_type.size().is_nil() && src_type.size().is_constant())
      {
        const long long source_len =
          binary2integer(src_type.size().value().c_str(), false).to_int64() -
          (needs_null_term ? 1 : 0);
        long long literal_start = 0;
        if (
          std::optional<long long> static_slice_len = literal_slice_length(
            slice_node, source_len, step_val, &literal_start))
        {
          result_size = from_integer(*static_slice_len, size_t2);

          if (
            std::optional<exprt> view_ptr = try_build_1d_pointer_view(
              array,
              elem_type,
              step_val,
              needs_null_term,
              literal_start,
              *static_slice_len))
            return *view_ptr;
        }
      }
    }
    if (needs_null_term)
      result_size = add2tc(size_t2, slice_len, gen_one(size_t2));
    array_typet result_type(elem_type, migrate_expr_back(result_size));
    // A slice of a bytes is a bytes.
    type_utils::set_cpp_type(
      result_type, type_utils::get_cpp_type(resolved_array_type));

    // Create temporary for sliced array
    symbolt &result = converter_.create_tmp_symbol(
      slice_node, "$array_slice$", result_type, exprt());

    code_declt result_decl(build_symbol(result));
    result_decl.location() = location;
    converter_.add_instruction(result_decl);

    // Create loop: for i = 0; i < slice_len; i++
    symbolt &idx = converter_.create_tmp_symbol(
      slice_node, "$i$", size_type(), gen_zero(size_type()));
    code_assignt idx_init(build_symbol(idx), gen_zero(size_type()));
    converter_.add_instruction(idx_init);

    const expr2tc idx2 = symbol_expr2tc(idx);
    exprt cond = migrate_expr_back(lessthan2tc(idx2, slice_len));

    code_blockt body;

    // result[i] = array[lower + i * step]
    const expr2tc first = to_size(lower);
    const expr2tc distance =
      abs_step == 1 ? idx2 : mul2tc(size_t2, idx2, step_size);
    const exprt src_idx = migrate_expr_back(
      negative_step ? sub2tc(size_t2, first, distance)
                    : add2tc(size_t2, first, distance));

    exprt src = build_index(array, src_idx, elem_type);
    exprt dst = build_index(build_symbol(result), build_symbol(idx), elem_type);

    // Whole-row assignment (`dst[k] = src[i]` where both sides are
    // themselves arrays, i.e. this is the outer axis of a 2-D array being
    // sliced with a step) is not valid C and is unsupported by the backend,
    // same as build_bool_mask_row_select/build_column_select - copy each
    // row column by column instead. The column count is fixed at
    // conversion time even though the row position is only known at
    // runtime, so the inner copy can be unrolled.
    const typet resolved_elem_type = ns.follow(elem_type);
    if (resolved_elem_type.is_array())
    {
      const array_typet &row_type = to_array_type(resolved_elem_type);
      const typet col_elem_type = ns.follow(row_type.subtype());
      if (col_elem_type.is_array())
      {
        std::ostringstream msg;
        msg << "TypeError: strided slicing currently supports only 2-D "
               "arrays; 3-D+ arrays are not modelled";
        if (!location.is_nil())
          msg << " at " << location.get_file() << ":" << location.get_line();
        throw std::runtime_error(msg.str());
      }
      const BigInt num_cols =
        binary2integer(row_type.size().value().c_str(), false);
      for (BigInt col = 0; col < num_cols; ++col)
      {
        exprt src_elem =
          build_index(src, from_integer(col, size_type()), col_elem_type);
        exprt dst_elem =
          build_index(dst, from_integer(col, size_type()), col_elem_type);
        code_assignt col_assign(dst_elem, src_elem);
        body.copy_to_operands(col_assign);
      }
    }
    else
    {
      code_assignt assign(dst, src);
      body.copy_to_operands(assign);
    }

    // i++ (V.3: synthetic size_type increment, built in IREP2)
    exprt incr =
      build_add(build_symbol(idx), gen_one(size_type()), size_type());
    code_assignt update(build_symbol(idx), incr);
    body.copy_to_operands(update);

    codet loop;
    loop.set_statement("while");
    loop.copy_to_operands(cond, body);
    converter_.add_instruction(loop);

    // Add null terminator at result[slice_len] (char-array slices only).
    if (needs_null_term)
    {
      exprt null_pos = build_index(
        build_symbol(result), migrate_expr_back(slice_len), elem_type);
      code_assignt add_null(null_pos, gen_zero(elem_type));
      add_null.location() = std::move(location);
      converter_.add_instruction(add_null);
    }

    return build_symbol(result);
  }

  // Handle list slicing
  if (!step_info.literal)
    return record_slice_elem_types(
      array, symbolic_step_list_slice(array, slice_node));
  symbolt &sliced_list = create_list();
  const locationt location = converter_.get_location_from_decl(list_value_);

  // Compute list size symbol once. Both bound resolution and (for negative
  // step) the size-1 default reuse this temporary instead of re-emitting
  // __ESBMC_list_size calls.
  const symbolt *size_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
  if (!size_func)
    throw std::runtime_error("__ESBMC_list_size not found in symbol table");

  exprt size_call = build_call_expr(
    *size_func,
    size_type(),
    {array.type().is_pointer() ? array : build_address_of(array)});
  size_call.location() = location;

  symbolt &size_sym = converter_.create_tmp_symbol(
    list_value_, "$slice_size$", size_type(), exprt());
  code_declt size_decl(build_symbol(size_sym));
  size_decl.copy_to_operands(size_call);
  converter_.add_instruction(size_decl);

  // Counter type: signed for negative step (must reach -1 sentinel without
  // unsigned underflow); unsigned otherwise to match the existing IR shape
  // for the common step==1 case.
  const typet signed_t = signed_size_type();
  const typet counter_type = negative_step ? signed_t : size_type();
  const type2tc signed_t2 = signed_size_type2();

  // Resolve a slice bound following CPython's slice.indices(len) semantics.
  // Returns an expression of `counter_type`. We always work through signed
  // arithmetic so negative bounds (literal or runtime), the -1 stop sentinel,
  // and the clamp tree stay representable.
  auto resolve_bound = [&](const std::string &name, bool is_upper) -> exprt {
    const expr2tc size = typecast2tc(signed_t2, symbol_expr2tc(size_sym));
    const expr2tc zero = gen_zero(signed_t2);
    const expr2tc last = sub2tc(signed_t2, size, gen_one(signed_t2));
    const expr2tc minus_one = from_integer(-1, signed_t2);

    // Step 1: produce a signed `resolved` value.
    //   - missing bound → step-direction default
    //   - present bound → val (signed); if val < 0 add size at runtime so the
    //     fix also covers non-literal negative bounds like xs[5:b:-1].
    //   - an Optional[int] bound holding None → the same default (#12348)
    expr2tc missing;
    if (negative_step)
      missing = is_upper ? minus_one : last;
    else
      missing = is_upper ? size : zero;
    expr2tc resolved = missing;
    if (slice_node.contains(name) && !slice_node[name].is_null())
    {
      exprt is_none;
      const expr2tc val = build_typecast2(
        slice_bound_value(slice_node[name], is_none), signed_t2);
      // val < 0 ? size + val : val
      resolved = if2tc(
        signed_t2, lessthan2tc(val, zero), add2tc(signed_t2, size, val), val);
      // is_none is false, and folds away, for a bound that is not Optional.
      expr2tc is_none2;
      migrate_expr(is_none, is_none2);
      resolved = if2tc(signed_t2, is_none2, missing, resolved);
    }

    // Step 2: clamp to the CPython-defined window for this step direction.
    //   pos step: [0, size]                  (start and stop)
    //   neg step start: [-1, size-1]
    //   neg step stop:  [-1, size-1] (stop>=size is harmless — the loop
    //                                terminates immediately — but we clamp
    //                                to keep the expression in a known range)
    const expr2tc under = negative_step ? minus_one : zero;
    const expr2tc over = negative_step ? last : size;

    // c1 = max(resolved, under); c2 = min(c1, over)
    expr2tc c1 =
      if2tc(signed_t2, lessthan2tc(resolved, under), under, resolved);
    expr2tc c2 = if2tc(signed_t2, greaterthan2tc(c1, over), over, c1);
    exprt bound = migrate_expr_back(c2);

    return negative_step ? bound : build_typecast(bound, size_type());
  };

  exprt lower_expr = resolve_bound("lower", false);
  exprt upper_expr = resolve_bound("upper", true);

  // Initialize counter at lower.
  symbolt &counter = converter_.create_tmp_symbol(
    list_value_, "counter", counter_type, lower_expr);
  code_assignt counter_init(build_symbol(counter), lower_expr);
  converter_.add_instruction(counter_init);

  // Loop condition: counter < upper (positive step) or counter > upper
  // (negative step). Negative step uses signed comparison thanks to the
  // signed counter/upper type.
  exprt loop_condition(negative_step ? ">" : "<", bool_type());
  loop_condition.copy_to_operands(build_symbol(counter), upper_expr);

  // Loop body
  code_blockt loop_body;

  exprt index_expr = build_symbol(counter);
  if (negative_step)
    index_expr = build_typecast(index_expr, size_type());

  const exprt list_at_call = build_list_at_call(array, index_expr, list_value_);
  const symbolt &at_result = converter_.create_tmp_symbol(
    list_value_,
    "tmp_list_at",
    pointer_typet(converter_.get_type_handler().get_list_element_type()),
    exprt());

  code_declt at_decl(build_symbol(at_result));
  at_decl.copy_to_operands(list_at_call);
  loop_body.copy_to_operands(at_decl);

  // Shallow append: preserve element value pointers so nested lists survive the
  // slice copy uncorrupted (esbmc/esbmc#5102).
  // The source list's element width, when every element shares one. Without it
  // the per-element copy length is the symbolic o->size and each copy unwinds
  // memcpy's byte loop to --unwind, which is what made slicing the most
  // expensive list operation (docs/roadmap/symex-dead-work-cost-plan.md W3).
  const shallow_push_call shallow_push = select_shallow_push(
    array, from_integer(uniform_elem_size(array), size_type()));
  const symbolt *push_func = shallow_push.func;
  if (!push_func)
    throw std::runtime_error("Push function symbol not found");

  // Nested-list elements keep their inner pointer; scalars are byte-copied, so
  // the slice copy does not corrupt nested lists (#5102).
  constant_exprt slice_list_type_id(size_type());
  slice_list_type_id.set_value(integer2binary(
    std::hash<std::string>{}(converter_.get_type_handler().type_to_string(
      converter_.get_type_handler().get_list_type())),
    config.ansi_c.address_width));
  exprt push_call = build_call_expr(
    *push_func,
    bool_type(),
    {build_symbol(sliced_list),
     build_symbol(at_result),
     slice_list_type_id,
     shallow_push.last_arg});
  push_call.location() = location;
  loop_body.copy_to_operands(converter_.convert_expression_to_code(push_call));

  // counter += step_val. step_val is signed; for positive step it's >0 and
  // converts to size_type cleanly via from_integer.
  exprt step_const = from_integer(step_val, counter_type);
  exprt increment = build_add(build_symbol(counter), step_const, counter_type);
  code_assignt counter_update(build_symbol(counter), increment);
  loop_body.copy_to_operands(counter_update);

  codet while_loop;
  while_loop.set_statement("while");
  while_loop.copy_to_operands(loop_condition, loop_body);
  converter_.add_instruction(while_loop);

  // Update type map for sliced elements. Element types are taken positionally
  // from the source list literal. This is valid when step == 1 and each bound
  // is either absent (defaulting to the full range) or a non-negative constant
  // literal. Absent bounds cover the idiomatic full copy src[:] and half-open
  // slices like src[1:] / src[:2], whose nested-list element types would
  // otherwise be lost — corrupting reads such as sl[0][0] (esbmc/esbmc#5102).
  // For step != 1 the index mapping is no longer lower + i, and for negative or
  // non-constant bounds the static range is unknown; both keep the generic
  // fallback below.
  bool bounds_usable = true;
  bool has_lower = false;
  bool has_upper = false;
  size_t lower_bound = 0;
  size_t upper_bound = 0;
  for (int which = 0; which < 2; ++which)
  {
    const char *key = which == 0 ? "lower" : "upper";
    bool &present = which == 0 ? has_lower : has_upper;

    present = slice_node.contains(key) && !slice_node[key].is_null();
    if (!present)
      continue; // absent / None: defaults to the list bound below
    const nlohmann::json &b = slice_node[key];
    if (
      b.is_object() && b.contains("_type") && b["_type"] == "Constant" &&
      b.contains("value") && b["value"].is_number_integer() &&
      b["value"].get<long long>() >= 0)
    {
      size_t &out = which == 0 ? lower_bound : upper_bound;
      out = b["value"].get<size_t>();
    }
    else
      bounds_usable = false; // negative or non-constant: not known statically
  }

  if (step_val == 1 && bounds_usable)
  {
    nlohmann::json list_node;
    if (
      list_value_.contains("value") && list_value_["value"].is_object() &&
      list_value_["value"].contains("id") &&
      list_value_["value"]["id"].is_string())
    {
      list_node = json_utils::get_var_value(
        list_value_["value"]["id"],
        converter_.current_function_name(),
        converter_.ast());
    }

    // Only update type map for actual lists (not strings or other types)
    if (
      !list_node.is_null() && list_node.contains("value") &&
      list_node["value"].contains("elts") &&
      list_node["value"]["elts"].is_array())
    {
      const size_t elts_size = list_node["value"]["elts"].size();
      const size_t begin = has_lower ? std::min(lower_bound, elts_size) : 0;
      const size_t end =
        has_upper ? std::min(upper_bound, elts_size) : elts_size;

      const typet source_numeric = source_numeric_type(elem_types(), array);
      for (size_t i = begin; i < end; ++i)
      {
        // Only the type is wanted: a call in the literal must not run again.
        const exprt element = decay_function_to_pointer(
          converter_.probe_expr(list_node["value"]["elts"][i]));
        elem_types().record(
          sliced_list.id.as_string(),
          element.is_symbol() ? element.identifier().as_string()
                              : std::string(),
          prefer_float(source_numeric, element.type()));
      }
    }
  }

  return record_slice_elem_types(array, build_symbol(sliced_list));
}

/// \p sliced, a slice of \p array, with its element types recorded where
/// they are not known from the source list literal.
exprt python_list::record_slice_elem_types(
  const exprt &array,
  const exprt &sliced)
{
  // This handles cases where one or both bounds are null or negative (e.g.
  // numbers[:-1]), or where the source is a function parameter rather than a
  // locally constructed list, so the registry has no entries for it.
  const std::string &sliced_id = sliced.identifier().as_string();

  copy_dict_view_elem_types(array, sliced_id);

  copy_list_of_dict_view_elem_types(array, sliced_id);

  record_float_slice_type(elem_types(), array, sliced_id);

  if (
    (elem_types().size(sliced_id) == 0) &&
    (list_value_.contains("value") && list_value_["value"].contains("id")))

  {
    const std::string &param_name =
      list_value_["value"]["id"].get<std::string>();

    nlohmann::json param_node = json_utils::find_var_decl(
      param_name, converter_.current_function_name(), converter_.ast());

    // Only use annotation fallback for function parameters (arg nodes),
    // not for local variable declarations whose element type should come
    // from the type map populated during list construction.
    if (!param_node.is_null() && param_node["_type"] == "arg")
    {
      const typet elem_type = get_elem_type_from_annotation(
        param_node, converter_.get_type_handler());

      if (elem_type != typet())
        elem_types().record(sliced_id, std::string(), elem_type);
    }
  }

  record_source_elem_types(
    elem_types(),
    array,
    list_value_.value("slice", nlohmann::json()),
    sliced_id);

  return sliced;
}

/// Slice-assignment bound \p name of \p slice_node as a \p type value, and in
/// \p present the int flag the list model takes for it: 0 for a missing bound
/// or an Optional[int] bound holding None (#12348).
exprt python_list::slice_assign_bound(
  const nlohmann::json &slice_node,
  const char *name,
  const typet &type,
  exprt &present)
{
  present = from_integer(0, int_type());
  if (!slice_node.contains(name) || slice_node[name].is_null())
    return from_integer(0, type);
  exprt is_none;
  exprt e = slice_bound_value(slice_node[name], is_none);
  e = remove_function_calls_recursive(e, slice_node);
  present = is_none.is_false() ? from_integer(1, int_type())
                               : typecast_exprt(not_exprt(is_none), int_type());
  return build_typecast(e, type);
}

void python_list::handle_slice_assignment(
  const exprt &list_expr,
  const nlohmann::json &slice_node,
  const nlohmann::json &value_node)
{
  // The step is restricted to a constant integer literal (or absent) for
  // now; the model receives it as a runtime value and branches on it at
  // solve time, so this could be lifted, but a symbolic step is untested.
  // Mirrors the literal-only step extraction in handle_range_slice, but
  // rejects a non-constant step instead of silently slicing with step 1.
  long long step_val = 1;
  if (slice_node.contains("step") && !slice_node["step"].is_null())
  {
    const auto &step_node = slice_node["step"];
    if (
      step_node["_type"] == "UnaryOp" && step_node["op"]["_type"] == "USub" &&
      step_node["operand"]["_type"] == "Constant" &&
      step_node["operand"]["value"].is_number_integer())
      step_val = -(long long)step_node["operand"]["value"].get<std::int64_t>();
    else if (
      step_node["_type"] == "Constant" &&
      step_node["value"].is_number_integer())
      step_val = step_node["value"].get<std::int64_t>();
    else
      throw std::runtime_error(
        "List slice assignment requires a constant integer step");
  }

  const locationt location = converter_.get_location_from_decl(slice_node);

  // Reverse-in-place idiom: `l[a:b] = reversed(l[a:b])`. The literal form emits
  // three heap passes (slice-read copy, reversed() rebuild, slice-assign
  // resize+copy); collapse them into a single in-place swap over the sub-range.
  // Fire ONLY when it is provably the same list variable and the same slice on
  // both sides, with step 1 — then reversing the read slice and storing it back
  // is exactly an in-place reverse of [a:b]. Any mismatch falls through to the
  // correct (slower) generic path, so a missed match is harmless and a wrong
  // match is impossible.
  //
  // `reversed` is matched by name, consistent with the rest of the frontend
  // (annotation_intrinsics.cpp, loop_mixin.py, expr.cpp all key on the builtin
  // name); a user-shadowed `reversed` is not honoured anywhere, so this adds no
  // new assumption. Bounds are evaluated once here vs twice in the three-step
  // form — immaterial for the pure index expressions this fires on.
  if (
    step_val == 1 && value_node.is_object() &&
    value_node.value("_type", "") == "Call" && value_node.contains("func") &&
    value_node["func"].value("_type", "") == "Name" &&
    value_node["func"].value("id", "") == "reversed" &&
    value_node.contains("args") && value_node["args"].is_array() &&
    value_node["args"].size() == 1)
  {
    const nlohmann::json &arg = value_node["args"][0];
    const bool arg_is_same_slice =
      arg.is_object() && arg.value("_type", "") == "Subscript" &&
      arg.contains("slice") && arg["slice"].is_object() &&
      arg["slice"].value("_type", "") == "Slice" &&
      // Same list variable (Name) on both sides.
      arg.contains("value") && arg["value"].is_object() &&
      arg["value"].value("_type", "") == "Name" &&
      list_value_.contains("value") && list_value_["value"].is_object() &&
      list_value_["value"].value("_type", "") == "Name" &&
      arg["value"].value("id", "") == list_value_["value"].value("id", "") &&
      // Same slice bounds (ignoring source locations).
      json_utils::ast_equal_ignoring_location(arg["slice"], slice_node);

    if (arg_is_same_slice)
    {
      const symbolt *rev_fn = converter_.symbol_table().find_symbol(
        "c:@F@__ESBMC_list_reverse_range");
      if (rev_fn)
      {
        const typet i64r = signedbv_typet(64);
        exprt rlo;
        exprt rup;
        exprt rlower = slice_assign_bound(slice_node, "lower", i64r, rlo);
        exprt rupper = slice_assign_bound(slice_node, "upper", i64r, rup);

        exprt rev_call = build_call_expr(
          *rev_fn,
          empty_typet(),
          {list_expr.type().is_pointer() ? list_expr
                                         : build_address_of(list_expr),
           rlower,
           rlo,
           rupper,
           rup});
        rev_call.location() = location;
        converter_.add_instruction(
          converter_.convert_expression_to_code(rev_call));
        return;
      }
    }
  }

  // Evaluate the right-hand side; materialize a call (e.g. sorted(...)) into
  // a temporary so its result can be passed to the model by address. get_expr
  // returns calls as code_function_callt, which must be emitted as an
  // instruction with the temporary as its lhs — embedding it as a decl
  // operand would leak a side effect into the GOTO program.
  exprt rhs = converter_.get_expr(value_node);
  if (rhs.is_function_call())
  {
    code_function_callt &fcall = static_cast<code_function_callt &>(rhs);
    if (!fcall.function().type().is_code())
      throw std::runtime_error(
        "Unsupported callable on list slice assignment right-hand side");
    const typet ret_type = to_code_type(fcall.function().type()).return_type();
    symbolt &tmp = converter_.create_tmp_symbol(
      value_node, "$slice_assign_rhs$", ret_type, exprt());
    code_declt decl(build_symbol(tmp));
    decl.location() = location;
    converter_.add_instruction(decl);
    fcall.lhs() = build_symbol(tmp);
    converter_.add_instruction(fcall);
    rhs = build_symbol(tmp);
  }
  else if (rhs.id() == "sideeffect")
  {
    symbolt &tmp = converter_.create_tmp_symbol(
      value_node, "$slice_assign_rhs$", rhs.type(), exprt());
    code_declt decl(build_symbol(tmp));
    decl.copy_to_operands(rhs);
    decl.location() = location;
    converter_.add_instruction(decl);
    rhs = build_symbol(tmp);
  }

  const namespacet ns(converter_.symbol_table());
  const typet list_type = converter_.get_type_handler().get_list_type();
  const typet rhs_type = ns.follow(rhs.type());
  const bool rhs_is_list =
    type_handler::is_list_type(rhs_type) ||
    (rhs_type.is_pointer() &&
     type_handler::is_list_type(ns.follow(rhs_type.subtype())));
  if (!rhs_is_list)
    throw std::runtime_error(
      "List slice assignment requires a list right-hand side");

  const typet i64 = signedbv_typet(64);
  exprt has_lower;
  exprt has_upper;
  exprt lower = slice_assign_bound(slice_node, "lower", i64, has_lower);
  exprt upper = slice_assign_bound(slice_node, "upper", i64, has_upper);

  const symbolt *fn =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_slice_assign");
  if (!fn)
    throw std::runtime_error(
      "__ESBMC_list_slice_assign not found in symbol table");

  // Same nested-list type id as the slice-read path: lets the model keep
  // nested-list records shared instead of byte-copying them (#5102).
  constant_exprt list_type_id(size_type());
  list_type_id.set_value(integer2binary(
    std::hash<std::string>{}(
      converter_.get_type_handler().type_to_string(list_type)),
    config.ansi_c.address_width));

  // Statically-known element byte size, passed to the model so its per-element
  // copy uses a compile-time-constant size and takes __ESBMC_copy_value's
  // branch-free fast path, instead of reading the symbolic-index field
  // src->items[k].size (which forces memcpy's per-byte loop to unwind per
  // element — the dominant cost on large slice assignments). Emitted ONLY for
  // an unambiguous fixed-width scalar element type; 0 otherwise, which makes
  // the model fall back to the per-element o->size read (exact prior behaviour,
  // so a missing/ambiguous type can never produce a wrong copy length).
  // Derive the element byte size from the RHS source list's elements so the
  // model copies with a compile-time-constant size (fast path) instead of the
  // symbolic-index field read src->items[k].size. We read the *converted* RHS
  // element type, which is the actual data being stored, so the size is always
  // correct. Only a plain fixed-width scalar (bitvector) is emitted; anything
  // else (pointers, structs, strings, nested lists, non-literal/heterogeneous
  // RHS) keeps elem_size 0, making the model fall back to the per-element
  // o->size read — exact prior behaviour, so a wrong length is impossible.
  auto scalar_width = [](const typet &t) -> size_t {
    const type2tc probe = scalar_probe_type(t);
    if (is_bv_type(probe) || is_floatbv_type(probe) || is_fixedbv_type(probe))
      return probe->get_width() / 8;
    return 0;
  };
  size_t elem_size_bytes = 0;
  if (
    value_node.contains("_type") && value_node["_type"] == "List" &&
    value_node.contains("elts") && value_node["elts"].is_array() &&
    !value_node["elts"].empty())
  {
    // RHS is a list literal: size from its (uniform) element types.
    bool uniform = true;
    size_t w = 0;
    for (const auto &elt : value_node["elts"])
    {
      size_t ew = 0;
      try
      {
        ew = scalar_width(converter_.get_expr(elt).type());
      }
      catch (...)
      {
        uniform = false;
        break;
      }
      if (ew == 0 || (w != 0 && ew != w))
      {
        uniform = false;
        break;
      }
      w = ew;
    }
    if (uniform)
      elem_size_bytes = w;
  }
  else if (
    value_node.contains("_type") && value_node["_type"] == "Name" &&
    value_node.contains("id"))
  {
    // RHS is a list variable (includes self-assignment l[...] = l): size from
    // its declared element type.
    const typet et =
      elem_types().element_type(value_node["id"].get<std::string>());
    if (!et.is_nil())
      elem_size_bytes = scalar_width(et);
  }
  constant_exprt elem_size(size_type());
  elem_size.set_value(
    integer2binary(BigInt(elem_size_bytes), config.ansi_c.address_width));

  exprt call = build_call_expr(
    *fn,
    bool_type(),
    {list_expr.type().is_pointer() ? list_expr : build_address_of(list_expr),
     lower,
     has_lower,
     upper,
     has_upper,
     from_integer(step_val, i64),
     rhs.type().is_pointer() ? rhs : build_address_of(rhs),
     list_type_id,
     elem_size});
  call.location() = location;
  converter_.add_instruction(converter_.convert_expression_to_code(call));
  forget_static_length(list_expr);
}

// A slice assignment may change the list's length, which the recorded entries
// behind the constant-index bounds check do not follow (#10447).
void python_list::forget_static_length(const exprt &list)
{
  if (list.is_symbol())
    converter_.mark_list_call_escaped(list.identifier().as_string());
}

void python_list::handle_subscript_assign_none(
  const exprt &list_expr,
  const nlohmann::json &slice_node,
  exprt value)
{
  // A call whose result is None still runs, before the target is read (#12987).
  python_converter::convert_function_call_to_side_effect(value);
  converter_.hoist_side_effecting_operand(value, slice_node, "$none_call$");

  const symbolt *set_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_set_at");
  if (!set_func)
    return;

  const locationt location = converter_.get_location_from_decl(slice_node);

  exprt idx_expr = index_value(converter_.get_expr(slice_node), slice_node);
  if (type_utils::scalar_kind(idx_expr.type()) != size_type2())
  {
    const symbolt *size_func =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
    if (size_func && !is_unsignedbv_type(migrate_type(idx_expr.type())))
    {
      symbolt &size_var = converter_.create_tmp_symbol(
        slice_node, "$list_size$", size_type(), gen_zero(size_type()));
      code_declt size_decl(build_symbol(size_var));
      size_decl.location() = location;
      converter_.add_instruction(size_decl);

      code_function_callt size_call;
      size_call.function() = build_symbol(*size_func);
      size_call.arguments().push_back(
        list_expr.type().is_pointer() ? list_expr
                                      : build_address_of(list_expr));
      size_call.lhs() = build_symbol(size_var);
      size_call.type() = size_type();
      size_call.location() = location;
      converter_.add_instruction(size_call);

      idx_expr = build_typecast(
        migrate_expr_back(
          normalize_negative_index(idx_expr, build_symbol(size_var))),
        size_type());
    }
    else
    {
      idx_expr = build_typecast(idx_expr, size_type());
    }
  }

  exprt none_val = gen_zero(none_type());
  list_elem_info elem_info = get_list_element_info(slice_node, none_val);

  exprt call = build_call_expr(
    *set_func,
    bool_type(),
    {list_expr.type().is_pointer() ? list_expr : build_address_of(list_expr),
     idx_expr,
     gen_zero(pointer_typet(empty_typet())),
     build_symbol(*elem_info.elem_type_sym),
     elem_info.elem_size,
     from_integer(BigInt(0), size_type()),
     from_integer(BigInt(0), int_type())});
  call.location() = location;
  converter_.add_instruction(converter_.convert_expression_to_code(call));

  if (list_expr.is_symbol())
  {
    const std::string list_id = list_expr.identifier().as_string();
    if (
      slice_node.value("_type", "") == "Constant" &&
      slice_node.contains("value") && slice_node["value"].is_number_integer())
    {
      size_t const_idx = slice_node["value"].get<size_t>();
      elem_types().set_element_type(list_id, const_idx, none_type());
    }
    else if (
      slice_node.value("_type", "") == "UnaryOp" && slice_node.contains("op") &&
      slice_node["op"].value("_type", "") == "USub" &&
      slice_node.contains("operand") &&
      slice_node["operand"].value("_type", "") == "Constant" &&
      slice_node["operand"]["value"].is_number_integer())
    {
      size_t neg_idx = slice_node["operand"]["value"].get<size_t>();
      const auto *rec = elem_types().find(list_id);
      if (rec && neg_idx <= rec->size())
      {
        size_t const_idx = rec->size() - neg_idx;
        elem_types().set_element_type(list_id, const_idx, none_type());
      }
    }
  }
}

/// A bare `list` annotation names no element type, so the read would carry
/// none and neither arithmetic nor equality on it would behave. Recover what
/// the call sites told us about this parameter, seeded when the function was
/// converted (#7187). Returns `annotated` unchanged when this is not a
/// bare-`list` parameter, or nothing was inferred for it. Call sites that
/// pass a list beside other types give each position its own type (#8472).
typet python_list::bare_list_param_elem_type(
  const nlohmann::json &param_node,
  const std::string &param_id,
  const typet &annotated,
  size_t index)
{
  if (
    mixes_list_and_other(param_id) ||
    converter_.positional_list_params_.contains(param_id))
    return elem_types().element_type(param_id, index);

  if (
    !param_node.contains("annotation") || !param_node["annotation"].is_object())
    return annotated;

  const nlohmann::json &annotation = param_node["annotation"];
  const std::string ann_id = annotation.value("id", "");
  if (
    annotation.value("_type", "") != "Name" ||
    (ann_id != "list" && ann_id != "List"))
    return annotated;

  const typet inferred = elem_types().element_type(param_id, 0);
  return inferred.is_empty() ? annotated : inferred;
}

bool python_list::mixes_list_and_other(const std::string &id) const
{
  const auto *recorded = elem_types().find(id);
  return recorded &&
         std::any_of(
           recorded->begin(),
           recorded->end(),
           [](const auto &e) {
             return type_handler::is_list_type(e.second);
           }) &&
         elem_types().uniform_element_type(id) == typet();
}

/// A list whose elements mix a list with another type is read at one
/// element's type only when the index is a constant and every list element
/// carries its own id, which the call-site seeding gives a position it
/// resolved. Any other read would pick one type for elements of several, so
/// it is refused rather than misread (#8472).
void python_list::reject_unresolved_element_read(
  const exprt &array,
  const nlohmann::json &slice_node) const
{
  if (!array.is_symbol())
  {
    reject_mixed_member_element_read(array, slice_node);
    return;
  }
  const std::string &id = array.identifier().as_string();
  if (!mixes_list_and_other(id))
    return;

  const auto &recorded = *elem_types().find(id);
  const bool every_list_resolved =
    std::none_of(recorded.begin(), recorded.end(), [](const auto &e) {
      return type_handler::is_list_type(e.second) && e.first.empty();
    });
  const bool constant_index = slice_node.value("_type", "") == "Constant" &&
                              slice_node["value"].is_number_unsigned();
  if (constant_index && every_list_resolved)
    return;

  const locationt l = converter_.get_location_from_decl(list_value_);
  throw std::runtime_error(
    "Reading an element of a list whose elements have different types is "
    "supported only at a constant index into a list every call passes in one "
    "shape (" +
    l.get_file().as_string() + ":" + l.get_line().as_string() + ")");
}

/// A list attribute such as self.tab has no symbol of its own, so its element
/// types are recorded under the empty id. An index other than a non-negative
/// constant reads element 0's type, which misreads every element of another
/// type (#8666).
void python_list::reject_mixed_member_element_read(
  const exprt &array,
  const nlohmann::json &slice_node) const
{
  if (array.id() != exprt::member)
    return;
  const std::string &id = array.identifier().as_string();
  if (
    !elem_types().find(id) || elem_types().uniform_element_type(id) != typet())
    return;
  if (slice_node.value("_type", "") == "Constant")
    return;

  const locationt l = converter_.get_location_from_decl(list_value_);
  throw std::runtime_error(
    "Reading a list attribute whose elements have different types is "
    "supported only at a non-negative constant index (" +
    l.get_file().as_string() + ":" + l.get_line().as_string() + ")");
}

std::optional<exprt> python_list::resolve_nested_list_element(
  const exprt &array,
  const exprt &pos_expr,
  size_t index,
  typet &elem_type)
{
  if (!type_handler::is_list_type(array.type()))
    return std::nullopt;

  // A list attribute annotated list[list[T]] takes T from its annotation:
  // every instance-attribute list shares the empty identifier, so the record
  // under it may be another attribute's.
  const typet annotated_inner = nested_attribute_elem_type(array);
  std::string elem_id;
  if (annotated_inner != typet())
    elem_type = converter_.get_type_handler().get_list_type();
  else
  {
    const auto *recorded = recorded_elem_types(array);
    if (!recorded)
      return std::nullopt;
    // Homogeneous lists (e.g. list comprehensions) record a single
    // element-type entry; ESBMC models lists as homogeneous, so reuse
    // that entry for any in-structure index.  Without this, a constant
    // outer index >= 1 into a comprehension-built nested list skips the
    // nested-element handling below, the inner element type (float) is
    // lost, and the value reaches the SMT FP encoder as a non-FP sort
    // (get_exponent_width abort / Z3 "rm and fp sorts", #5129).  Literal
    // lists record one entry per element, so for an in-bounds index
    // eff_index == index and behaviour is unchanged.  The runtime value
    // is still read at pos_expr below, so only the static type is taken
    // from the homogeneous entry.
    const size_t eff_index =
      index < recorded->size() ? index : recorded->size() - 1;
    elem_id = recorded->at(eff_index).first;
    elem_type = recorded->at(eff_index).second;
    // For parameter-annotation-only entries (elem_id empty) fall through to
    // the dynamic __ESBMC_list_at path.
    if (!type_handler::is_list_type(elem_type) || elem_id.empty())
      return std::nullopt;
  }

  // Nested-list element.  The recorded elem_id names the inner-list
  // symbol, but assign_from copies that id verbatim across a
  // function-return boundary (Q = build()), where it is a *callee*
  // frame local — returning build_symbol(elem_id) would reference a
  // symbol that is never assigned in the caller's symex frame, so its
  // value is nondet (float_buf OOB / wrong value, #5103/#5102).
  //
  // Instead, read the inner list pointer at runtime from `array`
  // (valid in every scope: list_at returns the stored pointer, so
  // aliasing/mutation semantics are preserved), bind it to a fresh
  // caller-scope symbol, and give that symbol the inner element types
  // so deeper subscripts (Q[i][j]) still resolve int/float.
  exprt list_at_call = build_list_at_call(array, pos_expr, list_value_, true);
  list_at_call = check_mixed_element(array, list_at_call, elem_type);
  exprt inner_ptr = extract_pyobject_value(list_at_call, elem_type);

  // As a store target the subscript must stay an lvalue into the
  // slot: binding it to the temporary below sends `xs[0] = xs[1]`
  // into a dead local and leaves xs untouched, so len(xs[0]) keeps
  // answering the overwritten element's length (#7360). Reads
  // nested inside a target still take the temp path. A type probe
  // skips the IndexError guard, so a temp read there would run
  // unguarded ahead of the real build (#9909).
  if (converter_.is_store_target(list_value_) || converter_.in_rhs_type_probe_)
    return inner_ptr;

  return hold_inner_list(
    inner_ptr,
    array.is_symbol() ? array.identifier().as_string() : "",
    elem_id,
    annotated_inner);
}

exprt python_list::hold_inner_list(
  const exprt &inner,
  const std::string &outer_id,
  const std::string &elem_id,
  const typet &annotated)
{
  const locationt loc = converter_.get_location_from_decl(list_value_);

  symbolt &inner_sym = converter_.create_tmp_symbol(
    list_value_, "$nested_list$", inner.type(), exprt());
  code_declt inner_decl(build_symbol(inner_sym));
  inner_decl.location() = loc;
  converter_.add_instruction(inner_decl);

  code_assignt inner_assign(build_symbol(inner_sym), inner);
  inner_assign.location() = loc;
  converter_.add_instruction(inner_assign);

  if (annotated != typet())
    elem_types().assign(inner_sym.id.as_string(), annotated);
  else
    elem_types().assign_from(elem_id, inner_sym.id.as_string());
  // The inner list may be the one recorded for another index.
  if (elem_types().is_mixed(outer_id))
    elem_types().mark_mixed(inner_sym.id.as_string());
  return build_symbol(inner_sym);
}

nlohmann::json python_list::attribute_annotation(const exprt &array) const
{
  if (array.id() != "member")
    return nlohmann::json();
  const member_exprt &member = to_member_expr(array);
  const typet &object_type = converter_.ns.follow(member.struct_op().type());
  if (!object_type.is_struct())
    return nlohmann::json();

  const auto mro = converter_.class_mro(converter_.class_name_of(object_type));
  if (!mro)
    return nlohmann::json();
  const std::string attr = member.get_component_name().as_string();
  for (const std::string &cls : *mro)
  {
    nlohmann::json annotation =
      json_utils::find_attr_annotation(*converter_.sole_binding(cls), attr);
    if (!annotation.empty())
      return annotation;
  }
  return nlohmann::json();
}

typet python_list::attribute_elem_type(const exprt &array) const
{
  return annotation_elem_type(attribute_annotation(array));
}

typet python_list::annotation_elem_type(const nlohmann::json &annotation) const
{
  nlohmann::json decl;
  decl["annotation"] = annotation;
  // A bare `list`, as the annotation pass writes, names no element type,
  // and a nested list's inner element types live only in the type map.
  const typet elem_type =
    decl["annotation"].is_object() &&
        decl["annotation"].value("_type", "") == "Subscript"
      ? get_elem_type_from_annotation(decl, converter_.get_type_handler())
      : typet();
  return type_handler::is_list_type(elem_type) ? typet() : elem_type;
}

typet python_list::nested_attribute_elem_type(const exprt &array) const
{
  return inner_annotation_elem_type(attribute_annotation(array));
}

typet python_list::declared_inner_elem_type(const symbolt &list) const
{
  // The list of an attribute is a temporary that holds the member.
  const typet attribute = nested_attribute_elem_type(list.get_value());
  if (attribute != typet())
    return attribute;
  const nlohmann::json decl = json_utils::find_var_decl(
    list.name.as_string(),
    converter_.current_function_name(),
    converter_.ast());
  return decl.is_object() && decl.contains("annotation")
           ? inner_annotation_elem_type(decl["annotation"])
           : typet();
}

typet python_list::inner_annotation_elem_type(
  const nlohmann::json &annotation) const
{
  const std::string base =
    annotation.is_object() && annotation.value("_type", "") == "Subscript"
      ? annotation["value"].value("id", "")
      : "";
  if (base != "list" && base != "List")
    return typet();
  nlohmann::json inner;
  inner["annotation"] = annotation["slice"];
  if (inner["annotation"].value("_type", "") != "Subscript")
    return typet();
  const typet elem_type =
    get_elem_type_from_annotation(inner, converter_.get_type_handler());
  return type_handler::is_list_type(elem_type) ? typet() : elem_type;
}

const element_type_registry::entries *
python_list::recorded_elem_types(const exprt &array) const
{
  // Every instance-attribute list has the empty identifier, so the record
  // under it may be another attribute's; an annotated one reads its
  // annotation instead.
  return attribute_elem_type(array) == typet()
           ? elem_types().find(array.identifier().as_string())
           : nullptr;
}

bool python_list::is_checkable_elem_type(const typet &type, bool annotated)
  const
{
  if (tuple_handler::is_tuple_type(type))
  {
    // An annotation does not give the size of a str that a tuple holds.
    const auto &members = to_struct_type(type).components();
    return !annotated ||
           std::all_of(members.begin(), members.end(), [](const auto &member) {
             return type_utils::is_number_type(member.type());
           });
  }
  if (python_dict_handler::is_dict_type(type))
    return annotated;
  return !type_handler::is_list_type(type) &&
         !converter_.get_type_handler().type_to_string(type).empty();
}

/// The id under which the types of the elements that a method adds to the
/// attribute @p id are recorded. They belong to some instance, so their
/// positions mean nothing.
static std::string added_elements_id(const std::string &id)
{
  return id + "$added";
}

std::string python_list::attribute_id(const exprt &array) const
{
  // A temporary that holds the attribute does not keep its list id.
  const member_exprt &member = to_member_expr(array);
  return converter_.attribute_list_id(
    converter_.class_name_of(converter_.ns.follow(member.struct_op().type())),
    member.get_component_name().as_string());
}

typet python_list::attribute_elem_type_guess(const exprt &array) const
{
  if (
    array.id() != exprt::member ||
    !(converter_.can_emit_runtime_guard() || converter_.in_type_probe()))
    return typet();
  typet type = attribute_elem_type(array);
  const bool annotated = type != typet();
  if (!annotated)
  {
    const std::string id = attribute_id(array);
    type = elem_types().uniform_element_type(added_elements_id(id));
    const auto *stored_types = elem_types().find(id);
    if (stored_types && !stored_types->empty())
    {
      const typet stored = elem_types().uniform_element_type(id);
      if (type != typet() && type != stored)
        return typet();
      type = stored;
    }
  }
  return is_checkable_elem_type(type, annotated) ? type : typet();
}

void python_list::note_added_element(const symbolt &list, const typet &type)
{
  const exprt &attribute = list.get_value();
  if (attribute.id() != exprt::member)
    return;
  // Strings of different lengths are all str.
  elem_types().record(
    added_elements_id(attribute_id(attribute)),
    "",
    type_utils::is_string_type(type) ? gen_pointer_type(char_type()) : type);
}

exprt python_list::guessed_element(const exprt &popped, const typet &type)
{
  // A list[float] may hold ints.
  const bool is_float = is_floatbv_type(python_expr::scalar_probe_type(type));
  const exprt item =
    is_float ? check_number_element(popped) : check_noted_element(popped, type);
  return extract_pyobject_value(item, type, is_float);
}

typet python_list::attribute_elem_type_or_any(const exprt &array) const
{
  const typet elem_type = attribute_elem_type(array);
  return elem_type == typet() ? any_type() : elem_type;
}

typet python_list::unrecorded_base_elem_type()
{
  if (!list_value_.contains("value") || !list_value_["value"].is_object())
    return typet();
  const nlohmann::json &base = list_value_["value"];

  // A parameter or variable declares its element type in its annotation.
  if (base.contains("id") && base["id"].is_string())
    return get_elem_type_from_annotation(
      json_utils::get_var_value(
        base["id"], converter_.current_ast_scope(), converter_.ast()),
      converter_.get_type_handler());

  // An inline call, as in g()[0], declares it in g's return annotation.
  return infer_elem_type_from_call_return(base, converter_);
}

/// Whether @p value records each element's type: a literal, or a literal
/// repeated by a constant count.
static bool records_each_element(const nlohmann::json &value)
{
  if (!value.is_object())
    return false;
  if (value.contains("elts"))
    return true;
  const auto is_int = [](const nlohmann::json &n) {
    return n.value("_type", "") == "Constant" && n["value"].is_number_integer();
  };
  return value.value("_type", "") == "BinOp" &&
         value["op"].value("_type", "") == "Mult" &&
         (is_int(value["left"]) || is_int(value["right"]));
}

/// The list's recorded element type when it is a tagged scalar and the index is
/// not constant, else \p fallback unchanged. Kept out of handle_index_access so
/// the dispatch adds no decision point to it.
typet python_list::tagged_elem_type_or(
  const exprt &array,
  bool constant_index,
  const nlohmann::json &list_node,
  const typet &fallback) const
{
  // A constant index into a literal-backed list already read its own
  // element's type; into anything else it fell back to one type.
  const bool literal_backed =
    list_node.is_object() &&
    records_each_element(list_node.value("value", nlohmann::json()));
  if (
    !array.is_symbol() ||
    (constant_index &&
     (literal_backed || converter_.positional_list_params_.contains(
                          array.identifier().as_string()))))
    return fallback;
  // A list mixing strings and numbers has no single static element type
  // either: read its element as a tagged scalar too (#4797).
  const std::string id = array.identifier().as_string();
  const type_handler &th = converter_.get_type_handler();
  if (elem_types().mixes_str_and_number(id))
    return th.get_tagged_object_type();
  const typet uniform = elem_types().uniform_element_type(id);
  return th.is_tagged_scalar_type(uniform) ? uniform : fallback;
}

/// A tuple type re-derived from the literal sizes a str member by its text,
/// not as the push laid it out, so the read would copy a different struct.
/// A bool member is left out: the solver cannot select it from such a read.
typet python_list::recorded_tuple_type_or(
  const exprt &array,
  const typet &fallback) const
{
  if (!fallback.is_struct() || !array.is_symbol())
    return fallback;
  const typet recorded =
    elem_types().uniform_element_type(array.identifier().as_string());
  if (!recorded.is_struct())
    return fallback;
  const auto &members = to_struct_type(recorded).components();
  const bool has_bool = std::any_of(
    members.begin(), members.end(), [](const struct_typet::componentt &c) {
      return is_bool_type(python_expr::scalar_probe_type(c.type()));
    });
  return has_bool ? fallback : recorded;
}

/// The element type noted for the lists built into tuple member @p array,
/// which also becomes @p elem_type, when that is unknown; nil otherwise. A
/// list built into another tuple of the same shape may reach the member, so
/// the noted type is only a guess that each read checks. A later rebinding of
/// the name the list was built from does not change it (#13140), but once
/// that list holds mixed types, as after an append, the member is read as Any.
typet python_list::noted_member_elem_type(const exprt &array, typet &elem_type)
{
  if (
    elem_type != typet() || converter_.is_store_target(list_value_) ||
    !(converter_.can_emit_runtime_guard() || converter_.in_type_probe()) ||
    converter_.stores_through_nested_subscript())
    return typet();
  const exprt source = converter_.tuple_member_list_source(array);
  if (
    source.is_not_nil() && elem_types().uniform_element_type(
                             source.identifier().as_string()) == typet())
    return typet();
  typet noted = converter_.tuple_member_list_elem_type(array);
  // An annotation is trusted, while the type that appends recorded is not.
  if (noted == typet() && attribute_elem_type(array) == typet())
    noted = attribute_elem_type_guess(array);
  if (noted != typet())
    elem_type = noted;
  return noted;
}

/// @p list_at_call, held in a temporary checked to hold @p noted, the type
/// noted_member_elem_type guessed for its list; unchanged without one.
exprt python_list::check_noted_element(
  const exprt &list_at_call,
  const typet &noted)
{
  if (noted == typet() || !converter_.can_emit_runtime_guard())
    return list_at_call;
  const exprt item =
    list_at_call.is_symbol() ? list_at_call : bind_list_element(list_at_call);
  check_element_type(
    item,
    noted,
    converter_.get_location_from_decl(list_value_),
    *converter_.current_block);
  return item;
}

bool python_list::is_mixed_read(
  const std::string &list_id,
  const typet &elem_type) const
{
  return elem_types().is_mixed(list_id) && !elem_type.is_empty() &&
         !python_expr::is_void_pointer(elem_type) &&
         !converter_.get_type_handler().is_tagged_scalar_type(elem_type);
}

bool python_list::isinstance_reads_stored_type(const typet &elem_type) const
{
  // A float or an aggregate gets an answer fixed by its inferred type.
  const type2tc type = python_expr::scalar_probe_type(elem_type);
  return converter_.scalar_isinstance_operand_ == &list_value_ &&
         list_value_["_type"] == "Subscript" &&
         (is_bv_type(type) || is_bool_type(type) ||
          type_utils::is_string_type(elem_type));
}

exprt python_list::check_mixed_element(
  const exprt &list,
  const exprt &list_at_call,
  const typet &elem_type,
  bool numeric)
{
  // A store replaces the element (build_element_replacement), and finds it by
  // the __ESBMC_list_at call that a temporary would hide.
  if (
    converter_.is_store_target(list_value_) || !list.is_symbol() ||
    !is_mixed_read(list.identifier().as_string(), elem_type) ||
    isinstance_reads_stored_type(elem_type) ||
    !converter_.can_emit_runtime_guard())
    return list_at_call;
  return numeric ? check_number_element(list_at_call)
                 : check_noted_element(list_at_call, elem_type);
}

exprt python_list::check_number_element(const exprt &list_at_call)
{
  if (!converter_.can_emit_runtime_guard())
    return list_at_call;
  const exprt item =
    list_at_call.is_symbol() ? list_at_call : bind_list_element(list_at_call);
  check_stored_type(
    converter_.get_type_handler().tagged_scalar_is_number(
      build_deref_member(item, "type_id", size_type())),
    converter_.get_location_from_decl(list_value_),
    *converter_.current_block);
  return item;
}

bool python_list::is_numpy_param_negative_index_target(const exprt &array) const
{
  return array.type().is_pointer() && array.is_symbol() &&
         converter_.numpy_param_shapes_.contains(
           array.identifier().as_string());
}

// True when a negative index over `array` must be normalized against the
// array_typet's own compile-time size -- i.e. array isn't a numpy parameter
// (handled separately via numpy_param_shapes_) and isn't backed by a literal
// list either (handled by is_literal_list_backed below). Split out of
// normalize_index_access_position to keep that function's own decision
// count down.
static bool array_size_negative_index_target(
  const exprt &array,
  const nlohmann::json &list_node)
{
  return !array.type().is_pointer() &&
         (list_node.is_null() || !list_node.contains("value") ||
          list_node["value"].value("_type", "") != "List");
}

// A variable index into a literal of user calls reads every element at the
// recorded type, so the recorded types must agree.
static void reject_unresolved_call_elements(
  const nlohmann::json &list_node,
  const element_type_registry &recorded,
  const std::string &list_name)
{
  const nlohmann::json &literal = list_node.value("value", nlohmann::json());
  const bool holds_call =
    literal.contains("elts") &&
    std::any_of(
      literal["elts"].begin(),
      literal["elts"].end(),
      [](const nlohmann::json &e) { return e.value("_type", "") == "Call"; });
  if (holds_call && recorded.uniform_element_type(list_name) == typet())
    throw std::runtime_error("Invalid type");
}

// The element type a variable's own annotation declares, when \p elem_type is
// still unknown after following `alias = list_var` to the declaration. Kept
// out of handle_index_access so the lookup adds no decision point to it.
static typet declared_elem_type_or(
  const typet &elem_type,
  const nlohmann::json &list_node,
  const type_handler &th)
{
  if (
    elem_type != typet() || list_node.is_null() ||
    list_node.value("_type", "") != "AnnAssign")
    return elem_type;
  return get_elem_type_from_annotation(list_node, th);
}

// True when `list_node` is a variable declaration whose initializer is a
// literal List AST node, giving a compile-time element count to normalize a
// negative index against. Split out of normalize_index_access_position to
// keep that function's own decision count down.
// The length a negative constant index counts back from. The recorded element
// types follow appends and pops, the literal does not.
static size_t known_length(
  const element_type_registry::entries *recorded,
  const nlohmann::json &list_node)
{
  return recorded ? recorded->size() : list_node["value"]["elts"].size();
}

static bool is_literal_list_backed(const nlohmann::json &list_node)
{
  return list_node.contains("value") &&
         list_node["value"].value("_type", "") == "List" &&
         list_node["value"].contains("elts") &&
         list_node["value"]["elts"].is_array();
}

void python_list::normalize_index_access_position(
  const exprt &array,
  const nlohmann::json &slice_node,
  const nlohmann::json &list_node,
  exprt &pos_expr,
  size_t &index) const
{
  if (slice_node.contains("op") && slice_node["op"]["_type"] == "USub")
  {
    // Both compile-time branches below assume the negated operand is a
    // constant literal (a[-1]). For a non-constant operand (a[-i]) the value
    // is only known at runtime, so leave pos_expr (= -i) and index untouched:
    // build_list_at_call normalizes the negative index at runtime via
    // __ESBMC_list_size, and the element-type lookup falls back to element 0,
    // which is correct for the homogeneous lists ESBMC models (#4926).
    const bool operand_is_constant =
      slice_node.contains("operand") &&
      slice_node["operand"]["_type"] == "Constant" &&
      slice_node["operand"].contains("value");

    if (!operand_is_constant)
    {
      // Nothing to do: runtime normalization handles a[-i].
    }
    // A 2-D+ numpy array parameter's row-pointer decay
    // (register_function_argument) means array.type() is a pointer whose
    // subtype only carries the row shape -- the outer (row) dimension
    // needed to normalize a negative index here isn't in the type at all.
    // Look it up from the pre-decay shape recorded in numpy_param_shapes_
    // instead, the same source .shape/.ndim/.size and numpy.transpose()
    // already consult for this parameter.
    else if (is_numpy_param_negative_index_target(array))
    {
      BigInt v = binary2integer(pos_expr.op0().value().c_str(), true);
      v *= -1;

      const std::vector<std::size_t> &shape =
        converter_.numpy_param_shapes_.at(array.identifier().as_string());
      v += BigInt(shape[0]);
      pos_expr = from_integer(v, pos_expr.type());
    }
    // For char* (string parameters), skip compile-time normalization: the size
    // is not known statically, so normalization happens at runtime in the
    // char* indexing block below.
    else if (
      array_size_negative_index_target(array, list_node) &&
      !(type_utils::is_char_storage(array.type().subtype()) &&
        converter_.has_non_ascii_str_literal()))
    {
      BigInt v = binary2integer(pos_expr.op0().value().c_str(), true);
      v *= -1;

      const array_typet &t = static_cast<const array_typet &>(array.type());
      BigInt s = binary2integer(t.size().value().c_str(), true);

      // For char arrays (strings), exclude null terminator from logical length
      if (type_utils::is_char_storage(t.subtype()))
        s -= 1;

      v += s;
      pos_expr = from_integer(v, pos_expr.type());
    }
    else if (is_literal_list_backed(list_node))
    {
      // Compute index for compile-time type lookup only.
      // Do NOT overwrite pos_expr: the list may have been mutated
      // (append/insert/extend), so we must resolve the negative index
      // at runtime via build_list_at_call using __ESBMC_list_size.
      index = slice_node["operand"]["value"].get<size_t>();
      index = known_length(recorded_elem_types(array), list_node) - index;
    }
    // A pointer-typed array without a literal list backing it (e.g. a numpy
    // row/column view, which has no AST list assignment to read a
    // compile-time element list from) leaves index at its default: the
    // same "falls back to element 0" fallback documented above for a
    // non-constant operand. No further branch is needed here.
  }
  else if (slice_node["_type"] == "Constant")
  {
    index = slice_node["value"].get<size_t>();
  }
}

/// The value of an Optional \p index, raising TypeError when it holds None:
/// a list or str index must be an int.
exprt python_list::index_value(
  const exprt &index,
  const nlohmann::json &slice_node)
{
  if (!type_utils::is_optional_struct(index.type()))
    return index;
  const exprt optional = converter_.materialize_optional(index, slice_node);
  converter_.emit_guarded_raise(
    member_exprt(optional, "is_none", bool_type()),
    "TypeError",
    "indices must be integers, not NoneType",
    converter_.get_location_from_decl(slice_node));
  return converter_.unwrap_optional_if_needed(optional);
}

/// CPython raises TypeError for a float index or slice bound of a list or a
/// str (#12349). numpy raises IndexError instead, so its arrays are left out.
void python_list::raise_on_float_index(
  const exprt &array,
  const exprt &index,
  const nlohmann::json &node,
  const std::string &message)
{
  if (
    !is_floatbv_type(python_expr::scalar_probe_type(index.type())) ||
    !converter_.can_emit_operand_statement())
    return;
  const namespacet ns(converter_.symbol_table());
  const typet &type = ns.follow(array.type());
  const bool is_list = type_handler::is_list_type(type);
  const bool is_str = (type.is_array() || type.is_pointer()) &&
                      type_utils::is_char_storage(type.subtype());
  if (is_list || is_str)
    converter_.emit_guarded_raise(
      true_exprt(),
      "TypeError",
      message,
      converter_.get_location_from_decl(node));
}

// A constant `xs * n` records every element. Past the recorded ones, `xs * n`
// reads index 0, which misreads a mixed int/float repetition (open defect).
// `xs + ys` records each operand's element, so it keeps the index (#10491).
static size_t recorded_type_index(
  const nlohmann::json &list_node,
  size_t index,
  size_t recorded)
{
  if (index < recorded)
    return index;
  const bool repetition = !list_node.is_null() && list_node.contains("value") &&
                          list_node["value"].is_object() &&
                          list_node["value"].contains("_type") &&
                          list_node["value"]["_type"] == "BinOp" &&
                          list_node["value"].contains("op") &&
                          list_node["value"]["op"]["_type"] == "Mult";
  return repetition ? 0 : index;
}

exprt python_list::handle_index_access(
  const exprt &array,
  const nlohmann::json &slice_node)
{
  const namespacet ns(converter_.symbol_table());
  const typet resolved_array_type = ns.follow(array.type());

  // Find list node for type information
  nlohmann::json list_node;
  if (
    list_value_.contains("value") && list_value_["value"].is_object() &&
    list_value_["value"].contains("id"))
  {
    list_node = json_utils::find_var_decl(
      list_value_["value"]["id"],
      converter_.current_ast_scope(),
      converter_.ast());
  }

  exprt pos_expr = index_value(converter_.get_expr(slice_node), slice_node);
  raise_on_float_index(
    array,
    pos_expr,
    slice_node,
    "indices must be integers or slices, not float");
  size_t index = 0;

  // Validate index type
  if (pos_expr.type().is_array())
  {
    locationt l = converter_.get_location_from_decl(list_value_);
    throw std::runtime_error(
      "TypeError at " + l.get_file().as_string() + " " +
      l.get_line().as_string() +
      ": list indices must be integers or slices, not str");
  }

  normalize_index_access_position(
    array, slice_node, list_node, pos_expr, index);

  // Handle different array types
  const bool is_char_array =
    resolved_array_type.is_array() &&
    type_utils::is_char_storage(resolved_array_type.subtype());
  const bool is_char_ptr =
    resolved_array_type.is_pointer() &&
    type_utils::is_char_storage(resolved_array_type.subtype());

  if (
    (array.type().is_symbol() || array.type().subtype().is_symbol()) &&
    !is_char_array && !is_char_ptr)
  {
    // Handle list types (symbol-based)
    typet elem_type;

    reject_unresolved_element_read(array, slice_node);

    if (
      std::optional<exprt> nested =
        resolve_nested_list_element(array, pos_expr, index, elem_type))
      return *nested;

    // Determine element type
    const std::string &list_name = array.identifier().as_string();
    const auto *recorded = recorded_elem_types(array);

    if (
      recorded && index < recorded->size() &&
      type_utils::is_none_type((*recorded)[index].second))
    {
      elem_type = none_type();
    }
    else if (list_node.contains("_type") && list_node["_type"] == "arg")
    {
      elem_type =
        get_elem_type_from_annotation(list_node, converter_.get_type_handler());

      elem_type = bare_list_param_elem_type(
        list_node, array.identifier().as_string(), elem_type, index);
    }
    else if (
      slice_node["_type"] == "Constant" || slice_node["_type"] == "BinOp" ||
      (slice_node["_type"] == "UnaryOp" &&
       slice_node["operand"]["_type"] == "Constant"))
    {
      if (!recorded)
        elem_type = unrecorded_base_elem_type();
      else
      {
        size_t type_index =
          recorded_type_index(list_node, index, recorded->size());

        if (type_index < recorded->size())
          elem_type = (*recorded)[type_index].second;
        else
        {
          // Do not emit a frontend conversion error for a constant OOB index.
          // The runtime list access model can raise IndexError, which is
          // observable by Python try/except code. Use the known element type
          // for homogeneous dynamic lists.
          elem_type = elem_types().last_element_type(list_name);

          if (elem_type == typet())
          {
            const locationt l = converter_.get_location_from_decl(list_value_);
            throw std::runtime_error(
              "List out of bounds at " + l.get_file().as_string() +
              " line: " + l.get_line().as_string());
          }
        }
      }
    }
    else if (slice_node["_type"] == "Name")
    {
      // First try to get element type from list_node if it's an AnnAssign
      if (
        !list_node.is_null() && list_node["_type"] == "AnnAssign" &&
        list_node.contains("annotation") && elem_type == typet())
      {
        elem_type = get_elem_type_from_annotation(
          list_node, converter_.get_type_handler());
      }

      // If still no elem_type, try to get it from the array variable's type
      // annotation
      if (array.is_symbol() && elem_type == typet())
      {
        // Extract variable name from the symbol identifier
        std::string list_var_name = json_utils::extract_var_name_from_symbol_id(
          array.identifier().as_string());

        // Find the variable's declaration to check for type annotation
        nlohmann::json list_var_decl = json_utils::find_var_decl(
          list_var_name, converter_.current_function_name(), converter_.ast());

        // If the variable has a type annotation such as list[str], extract
        // element type
        if (!list_var_decl.is_null() && list_var_decl.contains("annotation"))
        {
          elem_type = get_elem_type_from_annotation(
            list_var_decl, converter_.get_type_handler());
        }
      }

      // Handle variable-based indexing
      if (
        elem_type == typet() && !list_node.is_null() &&
        list_node.contains("value") && list_node["value"].is_object() &&
        list_node["value"].contains("_type") &&
        list_node["value"]["_type"] == "Call")
      {
        elem_type =
          infer_elem_type_from_call_return(list_node["value"], converter_);
        if (elem_type != typet() && array.is_symbol())
        {
          const std::string &list_name = array.identifier().as_string();
          if (elem_types().size(list_name) == 0)
            elem_types().record(list_name, "", elem_type);
        }
      }

      if (!list_node.is_null() && list_node["_type"] == "arg")
      {
        elem_type = get_elem_type_from_annotation(
          list_node, converter_.get_type_handler());
      }
      else
      {
        // Handle case where we need to find the variable declaration
        while (!list_node.is_null() && (!list_node.contains("value") ||
                                        !list_node["value"].contains("elts") ||
                                        !list_node["value"]["elts"].is_array()))
        {
          if (list_node.contains("value") && list_node["value"].contains("id"))
            list_node = json_utils::find_var_decl(
              list_node["value"]["id"],
              converter_.current_function_name(),
              converter_.ast());
          else
          {
            break;
          }
        }

        elem_type = declared_elem_type_or(
          elem_type, list_node, converter_.get_type_handler());

        if (!list_node.is_null() && list_node["_type"] == "arg")
        {
          elem_type = get_elem_type_from_annotation(
            list_node, converter_.get_type_handler());
        }
        else if (!list_node.is_null() && list_node.contains("value"))
        {
          // Check if the value is a Subscript (such as d['a'])
          if (
            list_node["value"].contains("_type") &&
            list_node["value"]["_type"] == "Subscript")
          {
            // For ESBMC_iter_0 = d['a'], get element type from dict's actual
            // value
            if (
              list_node["value"].contains("value") &&
              list_node["value"]["value"].is_object() &&
              list_node["value"]["value"].contains("_type") &&
              list_node["value"]["value"]["_type"] == "Name")
            {
              std::string dict_var_name =
                list_node["value"]["value"]["id"].get<std::string>();

              // Find the dict's declaration
              nlohmann::json dict_node = json_utils::find_var_decl(
                dict_var_name,
                converter_.current_function_name(),
                converter_.ast());

              if (!dict_node.is_null() && dict_node.contains("value"))
              {
                const auto &dict_value = dict_node["value"];

                // Get the key being accessed (e.g., 'a' in d['a'])
                if (list_node["value"].contains("slice"))
                {
                  const auto &key_node = list_node["value"]["slice"];

                  // Handle a constant key of any JSON scalar type
                  // (string, int, bool); comparing the JSON values directly
                  // avoids get<std::string>() throwing on an int key (d[1]).
                  if (
                    key_node["_type"] == "Constant" &&
                    key_node.contains("value"))
                  {
                    const auto &key_val = key_node["value"];

                    // For dict literals, get the corresponding value
                    if (
                      dict_value["_type"] == "Dict" &&
                      dict_value.contains("keys") &&
                      dict_value.contains("values"))
                    {
                      const auto &keys = dict_value["keys"];
                      const auto &values = dict_value["values"];

                      // Find the matching key
                      for (size_t i = 0; i < keys.size(); i++)
                      {
                        if (
                          keys[i]["_type"] == "Constant" &&
                          keys[i].contains("value") &&
                          keys[i]["value"] == key_val)
                        {
                          // Found the value: now get its element type
                          // (promotion-aware, see infer_literal_element_type).
                          elem_type = infer_literal_element_type(values[i]);
                          break;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          else if (
            list_node["value"].contains("elts") &&
            list_node["value"]["elts"].is_array() &&
            !list_node["value"]["elts"].empty())
          {
            // Infer element type from the literal, accounting for the
            // int->float promotion applied to mixed numeric literals at
            // construction.
            elem_type = recorded_tuple_type_or(
              array, infer_literal_element_type(list_node["value"]));
          }
        }
      }
    }

    // For variable indices, prefer compile-time list element type information
    // when available.  Also fire when elem_type is empty_typet(): that is the
    // sentinel returned by get_typet("tuple"), meaning "don't use the
    // annotation as-is; resolve the concrete struct type via the registry."
    if ((elem_type == typet() || elem_type.is_empty()) && array.is_symbol())
    {
      const std::string &list_name = array.identifier().as_string();
      if (elem_types().find(list_name))
      {
        reject_unresolved_call_elements(list_node, elem_types(), list_name);
        elem_type = elem_types().last_element_type(list_name);
      }
    }

    // Nested subscript chains like W[i][j] where the base is a Name with a
    // nested list annotation (e.g. list[list[T]] or tuple[list[T], int]).
    // list_node is null in this case because list_value_["value"] is itself a
    // Subscript rather than a Name, so the standard paths above can't see W's
    // annotation.  Walk the Subscript chain down to the base Name and peel
    // that many layers off the annotation, then hand the result to the
    // existing extractor.
    if (elem_type == typet())
    {
      std::vector<const nlohmann::json *> subscripts;
      const nlohmann::json *cur = &list_value_;
      while (cur->is_object() && cur->contains("value") &&
             (*cur)["value"].is_object() && (*cur)["value"].contains("_type") &&
             (*cur)["value"]["_type"] == "Subscript")
      {
        cur = &(*cur)["value"];
        subscripts.push_back(cur);
      }
      if (
        !subscripts.empty() && cur->is_object() && cur->contains("value") &&
        (*cur)["value"].is_object() && (*cur)["value"].contains("id") &&
        (*cur)["value"]["id"].is_string())
      {
        nlohmann::json base_decl = json_utils::find_var_decl(
          (*cur)["value"]["id"].get<std::string>(),
          converter_.current_function_name(),
          converter_.ast());
        if (!base_decl.is_null() && base_decl.contains("annotation"))
        {
          nlohmann::json drilled =
            unwrap_optional_annotation(base_decl["annotation"]);
          // Innermost first: a tuple layer takes the member its constant
          // index names (#13155).
          for (auto it = subscripts.rbegin();
               it != subscripts.rend() && !drilled.is_null();
               ++it)
            drilled = subscript_annotation(drilled, **it);
          if (!drilled.is_null())
          {
            nlohmann::json synth;
            synth["annotation"] = drilled;
            elem_type = get_elem_type_from_annotation(
              synth, converter_.get_type_handler());
          }
        }
      }
    }

    // A list held in a tuple takes the type noted for its member (#13140).
    const typet noted = noted_member_elem_type(array, elem_type);

    // Python allows indexing lists with unknown element type in dynamic code.
    // If we resolved the index but not the element type, treat elements as Any
    // instead of raising a frontend conversion error.
    if (pos_expr != exprt() && elem_type == typet())
      elem_type = attribute_elem_type_or_any(array);

    if (pos_expr == exprt() || elem_type == typet())
    {
      const bool has_const_index =
        (slice_node["_type"] == "Constant" && slice_node.contains("value")) ||
        (slice_node["_type"] == "UnaryOp" && slice_node.contains("op") &&
         slice_node["op"]["_type"] == "USub" &&
         slice_node.contains("operand") &&
         slice_node["operand"]["_type"] == "Constant");
      if (has_const_index)
      {
        // If we can prove out-of-bounds from a concrete list literal, raise
        // IndexError in-model so Python try/except(IndexError) can catch it.
        if (
          array.is_symbol() && !list_node.is_null() &&
          list_node.contains("value") && list_node["value"].is_object() &&
          list_node["value"].contains("elts") &&
          list_node["value"]["elts"].is_array())
        {
          bool negative_index = false;
          size_t index_abs = 0;

          if (slice_node["_type"] == "Constant" && slice_node.contains("value"))
          {
            index_abs = slice_node["value"].get<size_t>();
          }
          else
          {
            negative_index = true;
            index_abs = slice_node["operand"]["value"].get<size_t>();
          }

          const size_t list_size = list_node["value"]["elts"].size();
          const bool out_of_bounds =
            negative_index ? (index_abs > list_size) : (index_abs >= list_size);

          if (out_of_bounds)
          {
            exprt raise =
              converter_.get_exception_handler().gen_exception_raise(
                "IndexError", "list index out of range");
            codet throw_code("expression");
            throw_code.operands().push_back(raise);
            converter_.add_instruction(throw_code);
            // Unreachable after raise, but return a placeholder expression.
            return gen_zero(size_type());
          }
        }

        // If array is a constant placeholder (e.g., from a chained OOB access),
        // we're in dead code after a prior IndexError. Emit IndexError and
        // return a placeholder rather than crashing the frontend.
        if (!array.is_symbol() && array.is_constant())
        {
          exprt raise = converter_.get_exception_handler().gen_exception_raise(
            "IndexError", "list index out of range");
          codet throw_code("expression");
          throw_code.operands().push_back(raise);
          converter_.add_instruction(throw_code);
          return gen_zero(size_type());
        }

        const locationt l = converter_.get_location_from_decl(list_value_);
        throw std::runtime_error(
          "List out of bounds at " + l.get_file().as_string() +
          " line: " + l.get_line().as_string());
      }

      // Keep historical frontend diagnostic for literal lists with
      // compile-time constant OOB indexing (including nested accesses).
      if (
        array.is_symbol() && !list_node.is_null() &&
        list_node.contains("value") && list_node["value"].is_object() &&
        list_node["value"].contains("elts") &&
        list_node["value"]["elts"].is_array())
      {
        bool has_const_index = false;
        bool negative_index = false;
        size_t index_abs = 0;

        if (slice_node["_type"] == "Constant" && slice_node.contains("value"))
        {
          has_const_index = true;
          index_abs = slice_node["value"].get<size_t>();
        }
        else if (
          slice_node["_type"] == "UnaryOp" && slice_node.contains("op") &&
          slice_node["op"]["_type"] == "USub" &&
          slice_node.contains("operand") &&
          slice_node["operand"]["_type"] == "Constant")
        {
          has_const_index = true;
          negative_index = true;
          index_abs = slice_node["operand"]["value"].get<size_t>();
        }

        if (has_const_index)
        {
          const size_t list_size = list_node["value"]["elts"].size();
          const bool out_of_bounds =
            negative_index ? (index_abs > list_size) : (index_abs >= list_size);
          if (out_of_bounds)
          {
            const locationt l = converter_.get_location_from_decl(list_value_);
            throw std::runtime_error(
              "List out of bounds at " + l.get_file().as_string() +
              " line: " + l.get_line().as_string());
          }
        }
      }

      throw std::runtime_error(
        "Invalid list access: could not resolve position or element type");
    }

    // Preserve historical frontend OOB diagnostics only when we can prove we
    // are indexing a stable list literal (not a reassigned/mutated/derived
    // list). Using the type map alone is too broad and causes false positives.
    // Emit an IndexError raise instead of a C++ exception so Python
    // try/except(IndexError) can observe the error.
    if (array.is_symbol())
    {
      const std::string &list_name = array.identifier().as_string();
      if (const auto *recorded = elem_types().find(list_name))
      {
        bool has_const_index = false;
        bool negative_index = false;
        size_t index_abs = 0;

        if (slice_node["_type"] == "Constant" && slice_node.contains("value"))
        {
          has_const_index = true;
          index_abs = slice_node["value"].get<size_t>();
        }
        else if (
          slice_node["_type"] == "UnaryOp" && slice_node.contains("op") &&
          slice_node["op"]["_type"] == "USub" &&
          slice_node.contains("operand") &&
          slice_node["operand"]["_type"] == "Constant")
        {
          has_const_index = true;
          negative_index = true;
          index_abs = slice_node["operand"]["value"].get<size_t>();
        }

        const bool is_slice_derived_var =
          !list_node.is_null() && list_node.contains("value") &&
          list_node["value"].contains("_type") &&
          list_node["value"]["_type"] == "Subscript";

        bool is_stable_list_literal = false;
        if (
          !list_node.is_null() && list_node.contains("value") &&
          list_node["value"].contains("_type") &&
          list_node["value"]["_type"] == "List" &&
          list_node["value"].contains("elts") &&
          list_node["value"]["elts"].is_array())
        {
          // If sizes diverge, the symbol was likely reassigned/mutated.
          is_stable_list_literal =
            recorded->size() == list_node["value"]["elts"].size();
        }

        // A list that escaped into a function/method call may have been grown
        // by the callee, which this static length does not reflect; skip the
        // convert-time bounds check so the runtime __ESBMC_list_at path handles
        // it (GitHub #5991).
        if (
          has_const_index && !is_slice_derived_var && is_stable_list_literal &&
          !converter_.is_list_call_escaped(list_name))
        {
          const size_t known_size = recorded->size();
          const bool oob = negative_index ? (index_abs > known_size)
                                          : (index_abs >= known_size);
          if (oob)
          {
            exprt raise =
              converter_.get_exception_handler().gen_exception_raise(
                "IndexError", "list index out of range");
            codet throw_code("expression");
            throw_code.operands().push_back(raise);
            converter_.add_instruction(throw_code);
            // Short-circuit: the raise makes the rest unreachable.
            return gen_zero(elem_type);
          }
        }
      }
    }

    // A non-constant subscript into a heterogeneous int/float list cannot
    // resolve a single static element type from the index, so the code above
    // defaults to element 0's type. That misreads any element of the other
    // numeric kind (e.g. a float stored at index 2 read as an int, #5160).
    // Python promotes int to float in numeric expressions, so treat the read
    // as float and dispatch on the stored type_id at runtime (see
    // extract_pyobject_value), which yields the correct value for both kinds.
    const bool constant_index =
      slice_node["_type"] == "Constant" ||
      (slice_node["_type"] == "UnaryOp" && slice_node.contains("op") &&
       slice_node["op"]["_type"] == "USub" && slice_node.contains("operand") &&
       slice_node["operand"]["_type"] == "Constant");
    const bool mixed_numeric =
      !constant_index && array.is_symbol() &&
      elem_types().has_mixed_numeric(array.identifier().as_string());
    if (mixed_numeric)
      elem_type = double_type();

    // The constant-index block above is what reads the recorded element type;
    // a variable index skips it, so a list of tagged scalars fell through to
    // the generic `*(long *)item->value` unwrap and read 8 bytes out of a
    // payload that is 2 for "a". Narrowed to the tagged case: every other
    // element kind keeps whatever the code above resolved.
    elem_type =
      tagged_elem_type_or(array, constant_index, list_node, elem_type);

    // A float-typed element read must dispatch on the stored type_id even for a
    // constant index into a statically "pure-float" list: a list[float]
    // parameter can receive a list whose elements are actually int (Python does
    // not enforce annotations), and reading __ESBMC_float_buf unconditionally
    // would reinterpret those int payloads as float garbage (math.dist with
    // integer coordinates returned ~0). The type_id dispatch promotes int
    // payloads correctly, so widen the dispatch to every float read.
    const bool dispatch_numeric =
      dispatches_numeric_read(array, elem_type, mixed_numeric);

    // A heap-migrated user-class instance is stored in a list as a `Class*`
    // pointer: the push path records a pointer-sized element (type_size 8), not
    // the full struct. If the element type resolved to a by-value user-class
    // struct, read it back as the pointer it actually is so
    // extract_pyobject_value dereferences a single `Class*` instead of copying
    // sizeof(struct) bytes off an 8-byte pointer slot, which overruns it
    // (#4805).
    if (converter_.is_heap_migrated_class_type(elem_type))
      elem_type = gen_pointer_type(elem_type);

    // Build list access and cast result
    exprt list_at_call = build_list_at_call(array, pos_expr, list_value_, true);

    if (dispatch_numeric)
      list_at_call = bind_list_element(list_at_call);
    list_at_call = check_noted_element(list_at_call, noted);
    list_at_call =
      check_mixed_element(array, list_at_call, elem_type, dispatch_numeric);

    // Extract and dereference PyObject value. string_safe: a subscript read is
    // value-context (assigned to the target), so an any_type string element may
    // be returned by pointer without overrunning its short char[] storage.
    return extract_pyobject_value(
      list_at_call, elem_type, dispatch_numeric, /*string_safe=*/true);
  }

  // Handle static string indexing with IndexError on out-of-bounds
  if (is_char_array)
  {
    const typet ll_type = signedbv_typet(64);
    const locationt loc = converter_.get_location_from_decl(list_value_);
    const bool by_codepoint = converter_.has_non_ascii_str_literal();
    const exprt text =
      converter_.get_string_handler().get_array_base_address(array);

    // Logical string length excludes the null terminator
    const exprt str_len =
      by_codepoint
        ? build_typecast(
            build_call_expr(
              irep_idt("c:@F@__python_str_codepoint_len"), size_type(), {text}),
            ll_type)
        : build_sub(
            build_typecast(to_array_type(resolved_array_type).size(), ll_type),
            from_integer(1, ll_type),
            ll_type);

    symbolt &idx_sym = converter_.create_tmp_symbol(
      list_value_, "$str_idx$", ll_type, gen_zero(ll_type));
    const exprt idx = build_symbol(idx_sym);
    code_declt idx_decl(idx);
    idx_decl.location() = loc;
    converter_.add_instruction(idx_decl);
    code_assignt idx_init(idx, build_typecast(pos_expr, ll_type));
    idx_init.location() = loc;
    converter_.add_instruction(idx_init);

    // A negative index counts from the end: idx += len(s)
    const exprt is_negative = build_less_than(idx, from_integer(0, ll_type));
    code_assignt normalize(idx, build_add(idx, str_len, ll_type));
    normalize.location() = loc;
    code_ifthenelset norm_guard;
    norm_guard.cond() = is_negative;
    norm_guard.then_case() = std::move(normalize);
    norm_guard.location() = loc;
    norm_guard.location().property("skipped");
    converter_.add_instruction(norm_guard);

    exprt raise = converter_.get_exception_handler().gen_exception_raise(
      "IndexError", "string index out of range");
    codet throw_code("expression");
    throw_code.operands().push_back(raise);

    code_ifthenelset guard;
    guard.cond() = build_or(is_negative, build_greater_equal(idx, str_len));
    guard.then_case() = std::move(throw_code);
    if (!list_value_.value("esbmc_in_bounds", false))
      converter_.add_instruction(guard);

    if (by_codepoint)
      return build_call_expr(
        irep_idt("c:@F@__python_str_codepoint_at"),
        gen_pointer_type(char_type()),
        {text, idx});

    // Tag with #cpp_type==char so downstream consumers (notably
    // python_converter::get_python_type_category) can distinguish a 1-char
    // string element from an arbitrary 8-bit int (e.g. dtype=np.int8) without
    // resorting to a fragile width-only heuristic.
    typet char_t = char_type();
    type_utils::set_cpp_type(char_t, "char");
    return build_index(array, build_typecast(idx, size_type()), char_t);
  }

  // For char* (string function parameter), implement Python single-index
  // semantics: normalize negative indices, raise IndexError on out-of-bounds,
  // then return a fresh single-char null-terminated string via
  // __python_str_slice so the result is never a dangling pointer.
  if (is_char_ptr)
  {
    typet ll_type = signedbv_typet(64);
    locationt loc = converter_.get_location_from_decl(list_value_);

    // --- 1. strlen(array) → len_sym ---
    const bool by_codepoint = converter_.has_non_ascii_str_literal();
    const symbolt *strlen_sym = converter_.symbol_table().find_symbol(
      by_codepoint ? "c:@F@__python_str_codepoint_len" : "c:@F@strlen");
    if (!strlen_sym)
      throw std::runtime_error("strlen not found in symbol table");

    symbolt &len_sym = converter_.create_tmp_symbol(
      list_value_, "$str_len$", size_type(), gen_zero(size_type()));
    code_declt len_decl(build_symbol(len_sym));
    len_decl.location() = loc;
    converter_.add_instruction(len_decl);

    code_function_callt strlen_call;
    strlen_call.function() = build_symbol(*strlen_sym);
    strlen_call.lhs() = build_symbol(len_sym);
    strlen_call.arguments().push_back(array);
    strlen_call.type() = size_type();
    strlen_call.location() = loc;
    converter_.add_instruction(strlen_call);

    // --- 2. idx_sym = (long long)pos_expr ---
    symbolt &idx_sym = converter_.create_tmp_symbol(
      list_value_, "$str_idx$", ll_type, gen_zero(ll_type));
    code_declt idx_decl(build_symbol(idx_sym));
    idx_decl.location() = loc;
    converter_.add_instruction(idx_decl);

    code_assignt idx_init(
      build_symbol(idx_sym), build_typecast(pos_expr, ll_type));
    idx_init.location() = loc;
    converter_.add_instruction(idx_init);

    // --- 3. Normalize negative index: if (idx < 0) idx += (ll)len ---
    // ($str_idx$ and the 0 literal are both ll_type — same width)
    exprt idx_lt_zero =
      build_less_than(build_symbol(idx_sym), from_integer(0, ll_type));

    exprt idx_plus_len = build_add(
      build_symbol(idx_sym),
      build_typecast(build_symbol(len_sym), ll_type),
      ll_type);

    code_assignt normalize(build_symbol(idx_sym), idx_plus_len);
    normalize.location() = loc;

    code_ifthenelset norm_guard;
    norm_guard.cond() = std::move(idx_lt_zero);
    norm_guard.then_case() = std::move(normalize);
    norm_guard.location() = loc;
    norm_guard.location().property("skipped");
    norm_guard.location().property("skipped");
    converter_.add_instruction(norm_guard);

    // --- 4. OOB check: if (idx < 0 || idx >= (ll)len) raise IndexError ---
    // V.3: built in IREP2, back-migrated for the legacy code_ifthenelset.
    const type2tc oob_llt = get_int64_type();
    const expr2tc oob_idx = symbol_expr2tc(idx_sym);
    const expr2tc oob_len = build_typecast2(build_symbol(len_sym), oob_llt);
    expr2tc still_neg = lessthan2tc(oob_idx, gen_zero(oob_llt));
    expr2tc idx_ge_len = greaterthanequal2tc(oob_idx, oob_len);

    exprt raise = converter_.get_exception_handler().gen_exception_raise(
      "IndexError", "string index out of range");
    codet throw_code("expression");
    throw_code.operands().push_back(raise);

    code_ifthenelset oob_guard;
    oob_guard.cond() = migrate_expr_back(or2tc(still_neg, idx_ge_len));
    oob_guard.then_case() = std::move(throw_code);
    oob_guard.location() = loc;
    oob_guard.location().property("skipped");
    // A lowered for-loop over a str reads below its code-point length, which
    // never exceeds its byte length (#10259).
    if (!list_value_.value("esbmc_in_bounds", false))
      converter_.add_instruction(oob_guard);

    // --- 5. __python_str_slice(array, idx, idx+1, 1) ---
    // idx is now a normalized, in-bounds positive index; the slice helper
    // produces a fresh alloca'd single-char null-terminated string.
    if (by_codepoint)
      return build_call_expr(
        irep_idt("c:@F@__python_str_codepoint_at"),
        gen_pointer_type(char_type()),
        {array, build_symbol(idx_sym)});
    exprt end_expr =
      build_add(build_symbol(idx_sym), from_integer(1, ll_type), ll_type);

    exprt slice_call = build_call_expr(
      get_str_slice_sym(),
      gen_pointer_type(char_type()),
      {array, build_symbol(idx_sym), end_expr, from_integer(1, ll_type)});
    slice_call.location() = std::move(loc);
    return slice_call;
  }

  pos_expr = guard_bytes_param_index(array, resolved_array_type, pos_expr);

  return build_numpy_array_index_access(array, pos_expr, slice_node);
}

// A bytes parameter decays to a pointer to its elements, so its length is the
// element count of the object it addresses, as len() reads it.
bool python_list::is_bytes_param_pointer(
  const exprt &array,
  const typet &resolved_array_type) const
{
  return array.is_symbol() && resolved_array_type.is_pointer() &&
         is_bv_type(scalar_probe_type(resolved_array_type.subtype())) &&
         list_value_.contains("value") &&
         list_value_["value"].value("_type", "") == "Name" &&
         converter_.get_type_handler().get_var_type(
           list_value_["value"]["id"].get<std::string>()) == "bytes" &&
         converter_.can_emit_runtime_guard() &&
         converter_.symbol_table().find_symbol(
           "c:@F@__ESBMC_get_object_size") != nullptr;
}

/// `d[i]` on a bytes parameter: CPython's negative index and IndexError,
/// which the pointer read alone does not raise. Any other access returns
/// `pos_expr` unchanged.
exprt python_list::guard_bytes_param_index(
  const exprt &array,
  const typet &resolved_array_type,
  const exprt &pos_expr)
{
  if (!is_bytes_param_pointer(array, resolved_array_type))
    return pos_expr;

  const typet ll_type = signedbv_typet(64);
  const locationt loc = converter_.get_location_from_decl(list_value_);
  const symbolt &size_fn =
    *converter_.symbol_table().find_symbol("c:@F@__ESBMC_get_object_size");

  symbolt &len_sym = converter_.create_tmp_symbol(
    list_value_, "$bytes_len$", ll_type, gen_zero(ll_type));
  const exprt len = build_symbol(len_sym);
  code_declt len_decl(len);
  len_decl.location() = loc;
  converter_.add_instruction(len_decl);
  code_function_callt size_call;
  size_call.function() = build_symbol(size_fn);
  size_call.lhs() = len;
  size_call.arguments().push_back(array);
  size_call.location() = loc;
  converter_.add_instruction(size_call);

  symbolt &idx_sym = converter_.create_tmp_symbol(
    list_value_, "$bytes_idx$", ll_type, gen_zero(ll_type));
  const exprt idx = build_symbol(idx_sym);
  code_declt idx_decl(idx);
  idx_decl.location() = loc;
  converter_.add_instruction(idx_decl);
  code_assignt idx_init(idx, build_typecast(pos_expr, ll_type));
  idx_init.location() = loc;
  converter_.add_instruction(idx_init);

  code_ifthenelset norm_guard;
  norm_guard.cond() = build_less_than(idx, from_integer(0, ll_type));
  norm_guard.then_case() = code_assignt(idx, build_add(idx, len, ll_type));
  norm_guard.location() = loc;
  norm_guard.location().property("skipped");
  converter_.add_instruction(norm_guard);

  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "IndexError", "index out of range");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);
  code_ifthenelset oob_guard;
  oob_guard.cond() = build_or(
    build_less_than(idx, from_integer(0, ll_type)),
    build_greater_equal(idx, len));
  oob_guard.then_case() = std::move(throw_code);
  oob_guard.location() = loc;
  oob_guard.location().property("skipped");
  converter_.add_instruction(oob_guard);

  return idx;
}

bool python_list::dispatches_numeric_read(
  const exprt &array,
  const typet &elem_type,
  bool mixed_numeric)
{
  if (mixed_numeric || is_floatbv_type(scalar_probe_type(elem_type)))
    return true;
  // The other way round, a list[int] parameter can receive a mixed int/float
  // literal, whose ints construction promoted to double (#10970). Only a
  // read: a store target must stay an lvalue, and a contract clause cannot
  // take the assertion the read adds.
  if (
    converter_.is_store_target(list_value_) || converter_.in_contract_clause())
    return false;
  const symbolt *list_sym =
    array.is_symbol()
      ? converter_.symbol_table().find_symbol(array.identifier())
      : nullptr;
  return type_utils::scalar_kind(elem_type) == long_long_int_type2() &&
         list_sym && list_sym->is_parameter &&
         type_utils::scalar_kind(unrecorded_base_elem_type()) ==
           long_long_int_type2();
}

std::string python_list::item_type_id_symbol(const exprt &var)
{
  return var.identifier().as_string() + "$item_type_id";
}

void python_list::record_item_type(
  const exprt &lhs,
  const exprt &rhs,
  codet &block)
{
  // The read is `item->type_id == str_id ? item->value : *(void **)...`.
  if (
    !lhs.is_symbol() || !python_expr::is_void_pointer(lhs.type()) ||
    rhs.id() != "if" || rhs.op0().id() != "=")
    return;
  const exprt &type_id = rhs.op0().op0();
  if (type_id.id() != "member" || type_id.component_name() != "type_id")
    return;
  // Any other binding of x would leave the stored type_id stale.
  const symbolt *var = converter_.find_symbol(lhs.identifier().as_string());
  const nlohmann::json function = json_utils::try_find_function(
    converter_.ast()["body"], converter_.current_function_name());
  if (
    !var || function.is_null() ||
    json_utils::count_name_bindings(function, var->name.as_string()) != 1)
    return;
  const std::string id = item_type_id_symbol(lhs);
  if (!converter_.find_symbol(id))
  {
    symbolt shadow = converter_.create_symbol(
      var->location.get_file().as_string(),
      var->name.as_string() + "$item_type_id",
      id,
      var->location,
      size_type());
    shadow.lvalue = true;
    shadow.file_local = true;
    converter_.symbol_table().add(shadow);
  }
  // Declared at each read, so a recursive call has its own copy.
  const exprt shadow = build_symbol(*converter_.find_symbol(id));
  code_declt decl(shadow);
  code_assignt assign(shadow, type_id);
  decl.location() = converter_.get_location_from_decl(list_value_);
  assign.location() = decl.location();
  block.copy_to_operands(decl, assign);
}

/// __ESBMC_float_buf[item->float_idx], where list.c keeps a float element.
static expr2tc read_float_buf(
  const contextt &context,
  const exprt &pyobject_expr,
  const type2tc &type)
{
  const symbolt *fbuf_sym = context.find_symbol("c:list.c@__ESBMC_float_buf");
  assert(fbuf_sym && "could not find __ESBMC_float_buf symbol");
  return index2tc(
    type,
    symbol_expr2tc(*fbuf_sym),
    build_deref_member2(pyobject_expr, "float_idx", size_type2()));
}

exprt python_list::int_or_whole_float_element(
  const exprt &pyobject_expr,
  const typet &int_type)
{
  const type2tc int_t2 = migrate_type(int_type);
  const expr2tc float_val =
    read_float_buf(converter_.symbol_table(), pyobject_expr, double_type2());
  const size_t float_type_id = std::hash<std::string>{}(
    converter_.get_type_handler().type_to_string(double_type()));
  const expr2tc is_float = equality2tc(
    build_deref_member2(pyobject_expr, "type_id", size_type2()),
    from_integer(float_type_id, size_type2()));
  const expr2tc as_int = typecast2tc(int_t2, float_val);

  code_assertt whole{migrate_expr_back(or2tc(
    not2tc(is_float),
    equality2tc(typecast2tc(double_type2(), as_int), float_val)))};
  whole.location() = converter_.get_location_from_decl(list_value_);
  whole.location().user_provided(true);
  whole.location().comment(
    "Unsupported: a float element read through a list[int] annotation");
  converter_.add_instruction(whole);

  const expr2tc value = build_deref_member2(
    pyobject_expr, "value", pointer_type2tc(get_empty_type()));
  const expr2tc int_val =
    dereference2tc(int_t2, typecast2tc(pointer_type2tc(int_t2), value));
  exprt result = migrate_expr_back(if2tc(int_t2, is_float, as_int, int_val));
  result.type() = int_type;
  return result;
}

exprt python_list::extract_pyobject_value(
  const exprt &pyobject_expr,
  const typet &elem_type,
  bool mixed_numeric,
  bool string_safe)
{
  // For float types, read __ESBMC_float_buf[item->float_idx].
  // This avoids the void*→integer truncation in --ir mode: float_idx is a
  // size_t (no sort mismatch in BV mode), and float_buf is a typed global
  // double array (real-sorted in --ir mode), so the array read gives the
  // correct real value.
  if (is_floatbv_type(scalar_probe_type(elem_type)))
  {
    const type2tc et2 = migrate_type(elem_type);
    const expr2tc float_val =
      read_float_buf(converter_.symbol_table(), pyobject_expr, et2);

    if (!mixed_numeric)
    {
      exprt result = migrate_expr_back(float_val);
      result.type() = elem_type;
      return result;
    }

    // Dynamic index into a heterogeneous int/float list: the element may be an
    // int whose value lives behind item->value (not in float_buf), so reading
    // float_buf unconditionally would misread it (#5160). Dispatch on the
    // stored type_id: float elements come from float_buf, int elements are
    // promoted to double from their 8-byte payload. The float type_id is the
    // same hash the push path stamps onto float elements (float_type_id).
    const size_t float_type_id = std::hash<std::string>{}(
      converter_.get_type_handler().type_to_string(elem_type));

    // (double)*(long long *)item->value
    const expr2tc value = build_deref_member2(
      pyobject_expr, "value", pointer_type2tc(get_empty_type()));
    const expr2tc int_val = dereference2tc(
      long_long_int_type2(),
      typecast2tc(pointer_type2tc(long_long_int_type2()), value));

    // item->type_id == float_type_id ? float_buf[float_idx] : (double)int
    // V.3: built in IREP2 (both branches are elem_type, so the if2t types
    // agree), back-migrated at the return.
    const expr2tc tid2 =
      build_deref_member2(pyobject_expr, "type_id", size_type2());
    const expr2tc iaf2 = typecast2tc(et2, int_val);
    const expr2tc is_float =
      equality2tc(tid2, from_integer(float_type_id, size_type2()));
    return migrate_expr_back(if2tc(et2, is_float, float_val, iaf2));
  }

  if (
    mixed_numeric &&
    type_utils::scalar_kind(elem_type) == long_long_int_type2())
    return int_or_whole_float_element(pyobject_expr, elem_type);

  // A tagged-scalar element (a variable that was itself dynamically typed
  // before being stored) already IS a PyObject header with its own
  // value/type_id/size -- unlike every other element kind, item->value does
  // not point at a nested payload to dereference. Read the item directly
  // instead of treating .value as a pointer to unwrap.
  if (converter_.get_type_handler().is_tagged_scalar_type(elem_type))
    return build_dereference(pyobject_expr, elem_type);

  // Extract value from PyObject: (*pyobject_expr).value
  const expr2tc obj_value2 = build_deref_member2(
    pyobject_expr, "value", pointer_type2tc(get_empty_type()));
  const exprt obj_value = migrate_expr_back(obj_value2);

  // No element type (a bare `tuple` annotation): reading a void object has
  // no meaning, and fails in symex when the object has no bytes (an empty
  // tuple). Keep the reference as an Any.
  if (elem_type.is_empty())
    return obj_value;

  // Element whose static type was erased to any_type() (void*): this happens
  // when a dict/list crosses into an *unannotated* parameter, where keys()/
  // values() reads have no compile-time element type (#5444). The generic
  // "cast void* to T* and dereference" path below overruns a string element: a
  // str is stored as a short char[] at item->value (e.g. a 2-byte key), so an
  // 8-byte void* dereference reads past the array (array-bounds violation). The
  // element's *runtime* type is recorded in item->type_id (stamped at push
  // time), so when it marks a string, keep the stored pointer (== char*, the
  // same value the annotated str path returns) with no dereference. Every other
  // type keeps the proven dereference read, so numeric elements are unaffected.
  // The dispatch key is the caller-stamped type, not a usage heuristic, so this
  // stays sound. Gated on string_safe because the result is an if-expression
  // (rvalue): callers that take its address (membership/find on heaps, queues,
  // sets) need the plain dereference lvalue, so only value-context reads
  // (subscript) opt in.
  if (string_safe && python_expr::is_void_pointer(elem_type))
  {
    const size_t str_type_id = std::hash<std::string>{}(
      converter_.get_type_handler().type_to_string(pointer_typet(char_type())));
    // item->type_id == str_type_id ? obj_value : *(T*)obj_value
    // V.3: built in IREP2 (both branches are elem_type/void*, so the if2t
    // types agree), back-migrated at the return. Mirrors the float-dispatch
    // if2t above.
    const type2tc et2 = migrate_type(elem_type);
    const expr2tc tid2 =
      build_deref_member2(pyobject_expr, "type_id", size_type2());
    // Default: cast void* to void** and dereference (the read that already
    // works for numeric / pointer-by-value elements).
    const expr2tc def2 =
      dereference2tc(et2, typecast2tc(pointer_type2tc(et2), obj_value2));
    const expr2tc is_str =
      equality2tc(tid2, from_integer(str_type_id, size_type2()));
    return migrate_expr_back(if2tc(et2, is_str, obj_value2, def2));
  }

  // For array types, return pointer to element type instead of pointer to array
  // The dereference system doesn't support array types as target types
  if (elem_type.is_array())
  {
    const array_typet &arr_type = to_array_type(elem_type);
    // Cast to pointer to element type (e.g., char* instead of char[2]*)
    return build_typecast(obj_value, pointer_typet(arr_type.subtype()));
  }

  // For char* strings and None (_Bool*), the void* already contains the pointer
  // value. For all other types, the void* contains a pointer to the value.
  if (
    elem_type.is_pointer() &&
    (type_utils::is_char_storage(elem_type.subtype()) ||
     type_utils::is_none_type(elem_type)))
  {
    // String and None case: cast void* directly to the pointer type (no
    // dereference needed)
    return build_typecast(obj_value, elem_type);
  }
  else
  {
    // All other types: cast void* to pointer-to-type, then dereference
    exprt tc = build_typecast(obj_value, pointer_typet(elem_type));
    return build_dereference(tc, elem_type);
  }
}
