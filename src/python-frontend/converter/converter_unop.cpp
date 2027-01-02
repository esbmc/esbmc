#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/dynamic_type/dynamic_type_handler.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <util/lang/c_typecast.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>

// The type of a numeric unary node: the operand's exact type (keeping its
// metadata) where the operator preserves it, else @p fallback. The fallback is
// current_element_type, the enclosing context's -- bool inside an assert.
static typet unary_numeric_type(
  const std::string &op,
  const typet &operand_type,
  const typet &fallback)
{
  const type2tc probe = python_expr::scalar_probe_type(operand_type);
  const bool integral = is_bv_type(probe);
  const bool floating = is_floatbv_type(probe);
  if ((op == "USub" || op == "UAdd") && (integral || floating))
    return operand_type;
  if (op == "Invert" && integral)
    return operand_type;
  return fallback;
}

// The emptiness test behind Python truthiness (`not x`, and `bool(x)`
// negated) for a dict, str, list or tuple literal, or nil for any other value.
exprt python_converter::build_emptiness_check(
  const exprt &value,
  const nlohmann::json &element)
{
  // A tuple literal's length is its type's. A tuple variable keeps its first
  // binding's type when rebound (x = (1,); x = ()), so its length is unknown.
  if (tuple_handler_->is_tuple_type(value.type()))
  {
    // A literal comes back from IREP2 as a struct expression.
    if (!value.is_constant() && value.id() != irep_idt("struct"))
      throw std::runtime_error(
        "truthiness of a tuple that is not a literal is not yet supported");
    return value.operands().empty() ? exprt(true_exprt())
                                    : exprt(false_exprt());
  }

  const exprt dict_truth =
    dict_truthiness(value, get_location_from_decl(element));
  if (dict_truth.is_not_nil())
    return not_exprt(dict_truth);

  // A string is empty when strlen(a) == 0.
  // In Python, a non-empty string is truthy; only "" is falsy.
  const locationt str_location = get_location_from_decl(element);
  const exprt str_truth = apply_string_truthiness(value, str_location);
  if (
    !is_bool_type(python_expr::scalar_probe_type(value.type())) &&
    is_bool_type(python_expr::scalar_probe_type(str_truth.type())))
  {
    exprt is_empty = not_exprt(str_truth);
    is_empty.location() = str_location;
    return is_empty;
  }

  if (is_list_value(value.type()))
    return not_exprt(list_truthiness(value, get_location_from_decl(element)));

  return nil_exprt();
}

exprt python_converter::handle_tagged_unary_operator(
  const std::string &op,
  const exprt &operand,
  const nlohmann::json &element)
{
  if (op == "USub")
    return dynamic_type_handler_.build_neg_tagged(
      operand, get_location_from_decl(element));
  if (op == "Not")
    return not_exprt(tagged_truthiness(operand, element["operand"]));
  throw std::runtime_error(
    "operator '" + op +
    "' on a dynamically-typed variable is not yet supported");
}

static void reject_complex_truth_value(const typet &type)
{
  if (is_complex_type(type))
    throw std::runtime_error(
      "TypeError: the truth value of a complex number is not supported");
}

std::set<const nlohmann::json *>
python_converter::boolops_tested_under(const nlohmann::json &unary)
{
  return unary["op"]["_type"] == "Not" ? boolops_tested_by(unary["operand"])
                                       : tested_boolops_;
}

exprt python_converter::get_unary_operator_expr(const nlohmann::json &element)
{
  typet type = current_element_type;
  if (
    element["operand"].contains("value") &&
    element["operand"]["_type"] == "Constant")
  {
    type = type_handler_.get_typet(element["operand"]["value"]);
  }
  else if (element["operand"]["_type"] == "Name")
  {
    const std::string var_type =
      type_handler_.get_var_type(element["operand"]["id"].get<std::string>());
    type = type_handler_.get_typet(var_type);
  }

  // Get the operand expression
  const restore_on_exit<decltype(tested_boolops_)> tested_scope(
    tested_boolops_, boolops_tested_under(element));
  exprt unary_sub = get_expr(element["operand"]);
  convert_function_call_to_side_effect(unary_sub);

  // A tagged operand needs runtime dispatch.
  if (type_handler_.is_tagged_scalar_type(unary_sub.type()))
    return handle_tagged_unary_operator(
      element["op"]["_type"].get<std::string>(), unary_sub, element);

  // A plain str has no unary minus; reaching the generic arithmetic builder
  // below asserts internally instead of raising.
  if (
    element["op"]["_type"] == "USub" &&
    type_utils::is_string_type(unary_sub.type()))
    return get_exception_handler().gen_exception_raise(
      "TypeError",
      "bad operand type for unary -: '" +
        type_handler_.get_python_type_name(unary_sub.type()) + "'");

  // An unresolved method call yields a placeholder null (see
  // PYTHON_UNRESOLVED_CALL_ATTR). Reading that null as False would let
  // `not obj.unresolved()` be proved from an inference gap, so this is the one
  // context where the result has to be unknown rather than constant.
  if (
    element["op"]["_type"] == "Not" &&
    unary_sub.get_bool(PYTHON_UNRESOLVED_CALL_ATTR))
  {
    side_effect_expr_nondett unknown_truth(bool_type());
    unknown_truth.location() = get_location_from_decl(element);
    unknown_truth.location().user_provided(true);
    return unknown_truth;
  }

  std::string op = element["op"]["_type"].get<std::string>();
  type = unary_numeric_type(op, unary_sub.type(), type);
  if (op == "Not")
  {
    reject_complex_truth_value(ns.follow(unary_sub.type()));
    // An optional's value is zero when it is None, and `not None` is True.
    unary_sub = unwrap_optional_if_needed(unary_sub, element);
    exprt is_empty = build_emptiness_check(unary_sub, element);
    if (is_empty.is_not_nil())
      return is_empty;
  }

  {
    exprt dunder_result = dispatch_unary_dunder_operator(
      op, unary_sub, get_location_from_decl(element));
    if (!dunder_result.is_nil())
      return dunder_result;
  }

  // Built-in complex arithmetic: unary + and - operate component-wise.
  if (is_complex_type(unary_sub.type()) && (op == "USub" || op == "UAdd"))
    return complex_handler_.handle_unary_op(op, unary_sub);

  // Python's `not` always yields a bool, regardless of its operand's type.
  // Type the node accordingly (matching every other `not` site in the
  // frontend) so it is well-formed IR: migrate_expr asserts that `not`/`and`/
  // `or` nodes are bool-typed, and consumers that migrate eagerly (e.g.
  // build_typecast) would otherwise abort before the C adjuster normalises it.
  // `not obj` is a truth test like `if obj:`, so it goes through the class's
  // __bool__ where there is one; without it the operand was cast straight to
  // bool and the dunder never ran.
  unary_sub =
    apply_bool_dunder_for_not(op, unary_sub, get_location_from_decl(element));

  /* Python's bool is a subclass of int, so every unary operator but `not`
   * yields an int: -True is -1 and ~True is -2. Without the promotion the node
   * is built over a bool-sorted operand and the SMT backend crashes (#7551).
   * Matches the binary bitwise path in converter_binop.cpp. */
  if (op != "Not" && is_bool_type(migrate_type(unary_sub.type())))
  {
    const typet int_t = type_handler::python_int_typet();
    unary_sub = typecast_exprt(unary_sub, int_t);
    type = int_t;
  }

  const typet result_type = (op == "Not") ? bool_type() : type;
  const std::string op_id = python_frontend::map_operator(op, result_type);

  // V.3: build the generic unary node directly in IREP2, back-migrating once.
  // The Python AST has exactly four unary operators and map_operator covers
  // each: Not→"not", USub→"unary-", Invert→"bitnot", UAdd→"unary+". The
  // factories below reproduce migrate_expr's lowering of those ids verbatim
  // (not2t fixes a bool result; neg2t/bitnot2t take the node type; unary plus
  // is the identity, dropping the wrapper exactly as migrate_expr does at
  // util/migrate.cpp:1676), so this is behaviour-preserving under the
  // mandatory --irep2-bodies round-trip.
  expr2tc operand2;
  migrate_expr(unary_sub, operand2);

  expr2tc unary2;
  if (op_id == "not")
    unary2 = not2tc(operand2);
  else if (op_id == "unary-")
    unary2 = neg2tc(migrate_type(result_type), operand2);
  else if (op_id == "bitnot")
    unary2 = bitnot2tc(migrate_type(result_type), operand2);
  else if (op_id == "unary+")
    unary2 = operand2; // unary plus is the identity
  else
  {
    // Unknown operator: preserve the legacy (malformed-node + warning) path.
    exprt unary_expr(op_id, result_type);
    unary_expr.operands().push_back(unary_sub);
    return unary_expr;
  }

  return migrate_expr_back(unary2);
}
