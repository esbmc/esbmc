// Builtin handlers for function_call_expr.
//
// This translation unit hosts the implementations of Python builtin
// handlers (e.g., abs, round, complex, divmod, isinstance, hasattr,
// input, min/max, print, any/all, math.comb) and the helpers used
// exclusively by them. The class declaration and the remaining
// implementations live in function_call/expr.{h,cpp}.

#include <python-frontend/dynamic_type/literal_divergence.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/math/complex_handler.h>
#include <python-frontend/math/complex_handler_utils.h>
#include <python-frontend/math/python_round.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/model_path.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/string/string_handler_utils.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python_annotation/annotation_intrinsics.h>
#include <python-frontend/python_expr_builder.h>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/lang/c_typecast.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/lang/python_types.h>
#include <util/irep/std_expr.h>
#include <util/expr/string_constant.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>
#include <goto-programs/remove_exceptions.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

using namespace json_utils;
using namespace python_expr;

namespace
{
// Check if an AST node is a known-empty literal (falsy in Python).
// Needed because ESBMC's IR represents empty containers as non-NULL
// pointers/structs, making them appear truthy at the IR level.
bool is_empty_literal(const nlohmann::json &node)
{
  const std::string &type = node["_type"];
  if (type == "List" || type == "Tuple" || type == "Set")
    return node.contains("elts") && node["elts"].empty();
  if (type == "Dict")
    return node.contains("keys") && node["keys"].empty();
  if (type == "Constant" && node.contains("value") && node["value"].is_string())
    return node["value"].get<std::string>().empty();
  return false;
}
} // namespace

exprt function_call_expr::combine_truthiness(exprt acc, exprt next, ReduceOp op)
{
  return op == ReduceOp::Any ? build_or(acc, next) : build_and(acc, next);
}

exprt function_call_expr::handle_input() const
{
  // input() returns a non-deterministic string
  // Model as a bounded C-string without embedded nulls.
  int max_str_length = string_handler::nondet_str_buffer_size();
  typet string_type = type_handler_.get_typet("str", max_str_length);

  symbolt &input_sym =
    converter_.create_tmp_symbol(call_, "$input_str$", string_type, exprt());
  code_declt decl(build_symbol(input_sym));
  decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(decl);

  exprt nondet_value("sideeffect", string_type);
  nondet_value.statement("nondet");
  code_assignt nondet_assign(build_symbol(input_sym), nondet_value);
  nondet_assign.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(nondet_assign);

  symbolt &len_sym =
    converter_.create_tmp_symbol(call_, "$input_len$", size_type(), exprt());
  code_declt len_decl(build_symbol(len_sym));
  len_decl.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(len_decl);

  exprt len_nondet("sideeffect", size_type());
  len_nondet.statement("nondet");
  code_assignt len_assign(build_symbol(len_sym), len_nondet);
  len_assign.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(len_assign);

  converter_.get_string_handler().assume_length_in_buffer(
    build_symbol(len_sym),
    max_str_length,
    converter_.get_location_from_decl(call_));

  converter_.get_string_handler().assume_nul_at(
    build_symbol(input_sym),
    build_symbol(len_sym),
    max_str_length,
    converter_.get_location_from_decl(call_));
  converter_.get_string_handler().assume_no_nul_before(
    build_symbol(input_sym),
    build_symbol(len_sym),
    max_str_length,
    converter_.get_location_from_decl(call_));

  // Record the companion $input_len$ symbol so len() on this string (or any
  // variable aliasing it) can return the symbolic length directly instead of
  // falling back to strlen() loop-unrolling.
  converter_.input_str_to_len_sym_[input_sym.id.as_string()] =
    len_sym.id.as_string();

  return build_symbol(input_sym);
}

exprt function_call_expr::build_nondet_call() const
{
  const std::string &func_name = function_id_.get_function();

  // Function name pattern: nondet_(type). e.g: nondet_bool(), nondet_int()
  size_t underscore_pos = func_name.rfind('_');
  std::string type = func_name.substr(underscore_pos + 1);

  if (type == "str")
    return converter_.get_string_handler().build_nondet_string(
      converter_.get_location_from_decl(call_));

  if (type == "complex")
  {
    // nondet_complex() → make_complex(nondet_real, nondet_imag)
    const typet &dt = cached_double_type();
    exprt nondet_real("sideeffect", dt);
    nondet_real.statement("nondet");
    exprt nondet_imag("sideeffect", dt);
    nondet_imag.statement("nondet");
    return make_complex(nondet_real, nondet_imag);
  }

  if (type == "bytes")
  {
    // nondet_bytes(n): a fixed-length bytes value, each byte an independent
    // symbolic value in [0, 255]. No relation is claimed between two bytes
    // or between two calls -- a placeholder shape for "give me real bytes
    // here", not a hash/crypto model. See hash() in models/consensus.py.
    if (
      call_["args"].empty() ||
      call_["args"][0].value("_type", "") != "Constant" ||
      !call_["args"][0].contains("value") ||
      !call_["args"][0]["value"].is_number_integer())
      throw std::runtime_error(
        "nondet_bytes(n) requires a constant integer length");

    const long long length = call_["args"][0]["value"].get<long long>();
    if (length < 0)
      throw std::runtime_error("ValueError: negative count");

    const typet bytes_type = type_handler_.get_typet("bytes", length);
    const typet &element_type = bytes_type.subtype();

    symbolt &nondet_bytes_symbol = converter_.create_tmp_symbol(
      call_, "$nondet_bytes$", bytes_type, exprt());

    code_declt decl(build_symbol(nondet_bytes_symbol));
    decl.location() = converter_.get_location_from_decl(call_);
    converter_.add_instruction(decl);

    exprt nondet_value("sideeffect", bytes_type);
    nondet_value.statement("nondet");
    code_assignt nondet_assign(build_symbol(nondet_bytes_symbol), nondet_value);
    nondet_assign.location() = converter_.get_location_from_decl(call_);
    converter_.add_instruction(nondet_assign);

    for (long long i = 0; i < length; ++i)
    {
      exprt elem = build_index(
        build_symbol(nondet_bytes_symbol), from_integer(i, size_type()));

      exprt ge0(">=", bool_type());
      ge0.copy_to_operands(elem, from_integer(0, element_type));
      converter_.add_instruction(code_assumet(ge0));

      exprt le255("<=", bool_type());
      le255.copy_to_operands(elem, from_integer(255, element_type));
      converter_.add_instruction(code_assumet(le255));
    }

    return build_symbol(nondet_bytes_symbol);
  }

  exprt rhs = exprt("sideeffect", type_handler_.get_typet(type));
  rhs.statement("nondet");
  return exclude_smallest_int(type, rhs);
}

/// nondet_int() models Python's unbounded int as a 64-bit value, which already
/// leaves out 2**63 and above. Leave out -2**63 as well, so the range is
/// symmetric and abs() of a nondet int is representable (#8892). Under
/// --int-encoding ints are unbounded and nothing is left out.
exprt function_call_expr::exclude_smallest_int(
  const std::string &type,
  const exprt &nondet) const
{
  if (
    type != "int" || config.options.get_bool_option("int-encoding") ||
    !converter_.can_emit_runtime_guard())
    return nondet;
  const locationt location = converter_.get_location_from_decl(call_);
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$nondet_int$", nondet.type(), exprt());
  code_declt decl(build_symbol(tmp));
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt assign(build_symbol(tmp), nondet);
  assign.location() = location;
  converter_.add_instruction(assign);
  converter_.add_instruction(code_assumet(
    python_expr::build_notequal(
      build_symbol(tmp), to_signedbv_type(nondet.type()).smallest_expr())));
  return build_symbol(tmp);
}

// The types named by an isinstance/issubclass classinfo: a type, a (nested)
// tuple of classinfos, or a union X | Y. A union operand cannot be a tuple, so
// one is kept whole and rejected as a type.
static void
collect_classinfo(const nlohmann::json &node, std::vector<nlohmann::json> &out)
{
  if (node["_type"] == "Tuple")
    for (const auto &e : node["elts"])
      collect_classinfo(e, out);
  else if (node["_type"] == "BinOp" && node["op"]["_type"] == "BitOr")
    for (const auto *side : {&node["left"], &node["right"]})
      if ((*side)["_type"] == "Tuple")
        out.push_back(*side);
      else
        collect_classinfo(*side, out);
  else
    out.push_back(node);
}

// Whether a class object is an instance of isinstance's second argument: only
// `type` and `object` admit one.
static bool admits_class_object(const std::vector<nlohmann::json> &types)
{
  return std::any_of(types.begin(), types.end(), [](const nlohmann::json &n) {
    return n["_type"] == "Name" && (n["id"] == "type" || n["id"] == "object");
  });
}

exprt function_call_expr::isinstance_str_as_type(const exprt &obj_expr) const
{
  if (obj_expr.is_constant())
    return gen_boolean(python_converter::is_class_object(obj_expr));

  exprt unknown("sideeffect", bool_type());
  unknown.statement("nondet");
  return unknown;
}

bool function_call_expr::is_class_object_operand(
  const nlohmann::json &arg,
  const exprt &obj) const
{
  if (python_converter::is_class_object(obj))
    return true;
  if (arg["_type"] != "Name" || !obj.is_symbol())
    return false;
  const std::string *name = converter_.class_object_name(obj.identifier());
  return name && type_utils::is_type_identifier(*name);
}

/// A name bound an int on one path and a float on another has one static C
/// type, so isinstance() and type() would answer from that type on every path
/// (#8417).
void function_call_expr::refuse_on_path_dependent_number(
  const nlohmann::json &obj_arg,
  const std::string &builtin) const
{
  if (obj_arg.value("_type", "") != "Name")
    return;
  if (
    dynamic_type_detail::is_path_dependent_number(
      converter_.scope_numeric_bindings(
        obj_arg["id"].get<std::string>(), obj_arg.value("lineno", 0), true)))
    throw std::runtime_error(
      builtin + "() on '" + obj_arg["id"].get<std::string>() +
      "', which holds an int or a float depending on the path, is not "
      "supported");
}

void function_call_expr::refuse_isinstance_on_path_dependent_number(
  const nlohmann::json &obj_arg,
  const std::vector<nlohmann::json> &types) const
{
  const bool asks_number =
    std::any_of(types.begin(), types.end(), [](const nlohmann::json &t) {
      const std::string id = t.value("id", "");
      return id == "int" || id == "float" || id == "bool";
    });
  if (asks_number)
    refuse_on_path_dependent_number(obj_arg, "isinstance");
}

/// scikit-learn predicts NumPy integers, which are not int, but the model
/// returns them as int.
void function_call_expr::refuse_int_check_with_sklearn(
  const std::string &builtin,
  bool checks_int) const
{
  if (
    checks_int && converter_.imports_sklearn() &&
    !model_path::in_models(converter_.python_file()))
    throw std::runtime_error(
      builtin +
      "() of an int in a program that uses scikit-learn is not supported: "
      "its predictions are NumPy integers, which are not int");
}

/// Plants an assertion that the SV-COMP wrapper reads as Unknown, or stops the
/// conversion where no statement can be planted.
void function_call_expr::plant_unsupported(const std::string &message) const
{
  if (!converter_.can_emit_runtime_guard())
    throw std::runtime_error(message);
  code_assertt check{false_exprt()};
  check.location() = converter_.get_location_from_decl(call_);
  check.location().user_provided(true);
  check.location().comment(message);
  converter_.current_block->copy_to_operands(check);
}

static const char *const abs_overflow_message =
  "Unsupported: abs() of the smallest int, whose result is too large to "
  "represent";

/// Asserts @p representable as the abs() refusal and assumes it, so a path
/// that fails the refusal ends there instead of going on with a wrapped value.
void function_call_expr::refuse_abs_unless(const exprt &representable) const
{
  if (converter_.in_type_probe())
    return;
  if (!converter_.can_emit_runtime_guard())
    throw std::runtime_error(abs_overflow_message);
  code_assertt check(representable);
  check.location() = converter_.get_location_from_decl(call_);
  check.location().user_provided(true);
  check.location().comment(abs_overflow_message);
  converter_.add_instruction(check);
  converter_.add_instruction(code_assumet(representable));
}

/// abs() of an int literal. abs(-9223372036854775808) arrives as the literal
/// 9223372036854775808, or as -9223372036854775808 once the parser folds the
/// minus (#12218); no int of the encoding holds its abs(), so it is refused,
/// and the refusal ends the path, so the 0 returned is never read.
nlohmann::json
function_call_expr::abs_of_int_literal(const nlohmann::json &value) const
{
  const bool smallest = value.is_number_unsigned()
                          ? value.get<unsigned long long>() >
                              static_cast<unsigned long long>(LLONG_MAX)
                          : value.get<long long>() == LLONG_MIN;
  if (smallest)
  {
    // Not the constant false, which CFG cleanup reads as the end of the
    // function and so drops the assume.
    refuse_abs_unless(not_exprt(true_exprt()));
    return 0;
  }
  return std::llabs(value.get<long long>());
}

/// Python's abs() of the smallest int of the fixed-width encoding is one more
/// than its largest int, so the result cannot be represented. Refuse that
/// value instead of letting abs() wrap it back to itself (#8892). Under
/// --int-encoding ints are unbounded and abs() is exact, so nothing is
/// refused. Returns the operand to take abs() of, read once.
exprt function_call_expr::refuse_unrepresentable_abs(exprt operand) const
{
  if (
    !is_signedbv_type(python_expr::scalar_probe_type(operand.type())) ||
    config.options.get_bool_option("int-encoding"))
    return operand;
  // A type probe is discarded; the real conversion plants or refuses.
  if (converter_.in_type_probe())
    return operand;
  const signedbv_typet type = to_signedbv_type(operand.type());
  if (!converter_.can_emit_runtime_guard())
    throw std::runtime_error(abs_overflow_message);
  if (!operand.is_symbol())
  {
    const locationt location = converter_.get_location_from_decl(call_);
    symbolt &tmp =
      converter_.create_tmp_symbol(call_, "$abs$", operand.type(), exprt());
    code_declt decl(build_symbol(tmp));
    decl.location() = location;
    converter_.add_instruction(decl);
    code_assignt assign(build_symbol(tmp), operand);
    assign.location() = location;
    converter_.add_instruction(assign);
    operand = build_symbol(tmp);
  }
  refuse_abs_unless(python_expr::build_notequal(operand, type.smallest_expr()));
  return operand;
}

/// The value a name is bound to, or an empty object.
nlohmann::json function_call_expr::bound_value(const nlohmann::json &name) const
{
  const nlohmann::json decl = json_utils::find_var_decl(
    name["id"].get<std::string>(),
    converter_.current_function_name(),
    converter_.ast());
  return decl.is_object() && decl.contains("value") && decl["value"].is_object()
           ? decl["value"]
           : nlohmann::json::object();
}

/// Whether @p node is `base ** exponent` with an int base and an exponent that
/// is not an integer literal.
bool function_call_expr::is_symbolic_int_power(const nlohmann::json &node) const
{
  if (
    node.value("_type", "") != "BinOp" ||
    node["op"].value("_type", "") != "Pow")
    return false;
  const nlohmann::json &left = node["left"];
  const nlohmann::json &right = node["right"];
  const std::string left_kind = left.value("_type", "");
  if (left_kind != "Constant" && left_kind != "Name")
    return false;
  const typet left_type = converter_.get_expr(left).type();
  const nlohmann::json exponent =
    right.value("_type", "") == "Name" ? bound_value(right) : right;
  const nlohmann::json &literal =
    exponent.value("_type", "") == "UnaryOp" ? exponent["operand"] : exponent;
  return is_bv_type(python_expr::scalar_probe_type(left_type)) &&
         !(literal.value("_type", "") == "Constant" &&
           literal["value"].is_number_integer());
}

/// `int ** n` is an int for a non-negative n and a float otherwise, but a
/// symbolic exponent is lowered to a double, so a type read from the result
/// would be wrong on some path (#8944).
void function_call_expr::refuse_type_of_symbolic_int_power(
  const nlohmann::json &arg,
  const exprt &value) const
{
  if (!is_floatbv_type(python_expr::scalar_probe_type(value.type())))
    return;
  const nlohmann::json node =
    arg.value("_type", "") == "Name" ? bound_value(arg) : arg;
  if (!is_symbolic_int_power(node))
    return;
  const std::string message =
    "Unsupported: the type of an int raised to a power that is not a "
    "constant, which is an int or a float depending on its sign";
  plant_unsupported(message);
}

/// A function whose return type is guessed from its return statements types
/// an arithmetic result as a double, so isinstance(result, int) would read that
/// guess (typpete_functions).
void function_call_expr::refuse_isinstance_on_guessed_return(
  const nlohmann::json &obj_arg,
  const std::vector<nlohmann::json> &types) const
{
  const bool asks_number =
    std::any_of(types.begin(), types.end(), [](const nlohmann::json &t) {
      const std::string id = t.value("id", "");
      return id == "int" || id == "float" || id == "bool";
    });
  if (!asks_number || converter_.guessed_return_functions_.empty())
    return;
  // Only a run that reports TypeError can be misled by the guess.
  const std::vector<irep_idt> checked =
    python_checked_exceptions(config.options);
  const auto covers_type_error = [](const irep_idt &name) {
    return name == "TypeError" || name == "Exception" ||
           name == "BaseException";
  };
  if (
    !checked.empty() &&
    std::none_of(checked.begin(), checked.end(), covers_type_error))
    return;
  const nlohmann::json call =
    obj_arg.value("_type", "") == "Name" ? bound_value(obj_arg) : obj_arg;
  if (
    call.value("_type", "") != "Call" ||
    call["func"].value("_type", "") != "Name" ||
    !converter_.guessed_return_functions_.contains(
      call["func"]["id"].get<std::string>()))
    return;
  const std::string message =
    "Unsupported: the type of a value returned by a function whose return "
    "type could not be inferred";
  plant_unsupported(message);
}

/// The Python types whose values a list object of the model holds, tuple(x)
/// aside.
static bool is_list_kind(const std::string &type_name)
{
  return type_name == "list" || type_name == "set";
}

/// Whether @p list, which may be None, is of the kind @p type_name, list or
/// set. The model keeps both in a list object, and tuple(x) as well (#8777).
exprt function_call_expr::list_kind_check(
  const exprt &list,
  const std::string &type_name) const
{
  python_list model(converter_, call_);
  const exprt is_set = model.build_is_set_call(list);
  if (type_name == "set")
    return is_set;
  expr2tc list2, set2;
  migrate_expr(list, list2);
  migrate_expr(is_set, set2);
  return migrate_expr_back(and2tc(
    notequal2tc(list2, gen_zero(list2->type)),
    and2tc(not2tc(model.build_is_tuple_call2(list)), not2tc(set2))));
}

/// @p is_type, whether @p obj points to a list object, and for a `void *`
/// @p obj also whether that object is of the kind @p type_name.
exprt function_call_expr::refine_list_kind(
  const exprt &is_type,
  const exprt &obj,
  const std::string &type_name) const
{
  if (!is_list_kind(type_name) || !python_expr::is_void_pointer(obj.type()))
    return is_type;
  const exprt list = typecast_exprt(obj, type_handler_.get_list_type());
  return and_exprt(is_type, list_kind_check(list, type_name));
}

/// isinstance(x, list) or isinstance(x, set) for a `void *` x read out of a
/// list: the element's type_id, which record_item_type stored, is the list
/// type's, and x is of that kind. Empty when no type_id was stored.
std::optional<exprt> function_call_expr::isinstance_list_item(
  const exprt &obj,
  const std::string &type_name) const
{
  const symbolt *item_type_id =
    obj.is_symbol() && python_expr::is_void_pointer(obj.type())
      ? converter_.find_symbol(python_list::item_type_id_symbol(obj))
      : nullptr;
  if (!item_type_id)
    return std::nullopt;
  const typet &list_type = type_handler_.get_list_type();
  const expr2tc list_id2 = from_integer(
    std::hash<std::string>{}(type_handler_.type_to_string(list_type)),
    size_type2());
  // A value pushed with no type of its own, such as a `void *` one, carries
  // the id of every pointer that is not a str or a list.
  const expr2tc untyped2 =
    from_integer(std::hash<std::string>{}(""), size_type2());
  const expr2tc type_id2 = symbol_expr2tc(*item_type_id);
  if (converter_.can_emit_runtime_guard())
  {
    const exprt typed = migrate_expr_back(notequal2tc(type_id2, untyped2));
    code_assertt refusal(typed);
    refusal.location() = converter_.get_location_from_decl(call_);
    refusal.location().user_provided(true);
    refusal.location().comment("isinstance() on a value whose type was lost");
    converter_.current_block->copy_to_operands(refusal, code_assumet(typed));
  }
  const exprt list = typecast_exprt(obj, list_type);
  expr2tc kind2;
  migrate_expr(list_kind_check(list, type_name), kind2);
  return migrate_expr_back(and2tc(equality2tc(type_id2, list_id2), kind2));
}

/// isinstance(obj, list), isinstance(obj, set) or isinstance(obj, tuple) when
/// the answer comes from the list model: a set and a list that tuple(x) built
/// are marked (#8777), and None is none of them. Empty for any other check, and
/// for a parameter whose type was lost (`void *`), which may point to a list.
std::optional<exprt> function_call_expr::list_isinstance(
  const exprt &obj,
  const std::string &type_name) const
{
  const bool list_typed = type_handler::is_list_type(obj.type());
  // symex traces a parameter to the object its caller passed; a value read
  // out of a list's storage it cannot trace.
  const symbolt *symbol =
    obj.is_symbol() ? converter_.find_symbol(obj.identifier().as_string())
                    : nullptr;
  const bool untyped_parameter = symbol && symbol->is_parameter &&
                                 obj.type().is_pointer() &&
                                 obj.type().subtype().id() == "empty";
  if (!list_typed)
  {
    // A number is never a tuple, whose type has no value to compare with.
    if (type_name == "tuple")
      return type_handler_.is_numeric_scalar_type(obj.type())
               ? std::optional<exprt>(false_exprt())
               : std::nullopt;
    if (!is_list_kind(type_name))
      return std::nullopt;
    if (std::optional<exprt> item = isinstance_list_item(obj, type_name))
      return item;
    return untyped_parameter || type_name == "set"
             ? std::nullopt
             : std::optional<exprt>(false_exprt());
  }
  if (type_name == "tuple")
    return migrate_expr_back(
      python_list(converter_, call_).build_is_tuple_call2(obj));
  return is_list_kind(type_name)
           ? std::optional<exprt>(list_kind_check(obj, type_name))
           : std::nullopt;
}

/// isinstance(obj, str) answered from obj's static type. get_typet("str")
/// returns char[0], which the generic encoding lowers to an empty array
/// constant, and simplify_python_builtins would then have to recover the
/// answer from value-set state. A char array is always a str. A char pointer
/// is one unless it is NULL, which is how None reaches a `str` parameter
/// (#10442). Empty unless both obj and @p expected_type are str-typed.
std::optional<exprt> function_call_expr::str_isinstance(
  const exprt &obj,
  const typet &expected_type,
  const std::string &type_name) const
{
  if (
    !expected_type.is_array() ||
    !type_utils::is_char_storage(to_array_type(expected_type).subtype()))
    return std::nullopt;
  const typet &obj_type = obj.type();
  if (
    !(obj_type.is_array() || obj_type.is_pointer()) ||
    !type_utils::is_char_storage(obj_type.subtype()))
    return std::nullopt;
  if (type_name == "type")
    return isinstance_str_as_type(obj);
  if (obj_type.is_array())
    return true_exprt();
  expr2tc obj2;
  migrate_expr(obj, obj2);
  return migrate_expr_back(notequal2tc(obj2, gen_zero(obj2->type)));
}

exprt function_call_expr::isinstance_operand(
  const nlohmann::json &node,
  const std::function<exprt(const std::string &)> &build,
  const std::function<std::string(const nlohmann::json &)> &type_name) const
{
  const symbolt *symbol = nullptr;
  if (node["_type"] == "Name")
  {
    symbol_id sid = converter_.create_symbol_id();
    sid.set_object(node["id"].get<std::string>());
    symbol = converter_.find_symbol(sid.to_string());
    sid.set_function("");
    symbol = symbol ? symbol : converter_.find_symbol(sid.to_string());
  }
  if (!symbol || !type_handler::is_class_value_type(symbol->get_type()))
    return build(type_name(node));

  // A runtime class value (#8390): it is one of the classes given an id, so
  // test each against the object under the guard that it is that class.
  const exprt cls = converter_.get_expr(node);
  const std::map<std::string, int> ids = converter_.class_ids_;
  exprt result = false_exprt();
  for (const auto &[name, id] : ids)
  {
    exprt same("=", bool_type());
    same.copy_to_operands(
      member_exprt(cls, "id", int_type()), from_integer(id, int_type()));
    result = or_exprt(result, and_exprt(same, build(name)));
  }
  return result;
}

exprt function_call_expr::isinstance_without_type_name(
  const nlohmann::json &obj_arg,
  const exprt &obj_expr,
  const std::vector<nlohmann::json> &types) const
{
  const nlohmann::json &classinfo = call_["args"][1];
  if (classinfo["_type"] == "Constant" && !classinfo["value"].is_null())
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError",
      "isinstance() arg 2 must be a type, a tuple of types, or a union");
  if (is_class_object_operand(obj_arg, obj_expr))
    return gen_boolean(admits_class_object(types));

  const auto is_any = [&](const nlohmann::json &t) {
    return t["_type"] == "Name" && t["id"] == "Any" &&
           json_utils::is_imported_from(converter_.ast(), "typing", "Any");
  };
  if (std::any_of(types.begin(), types.end(), is_any))
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "typing.Any cannot be used with isinstance()");
  // Every value is an instance of object.
  const auto is_object = [&](const nlohmann::json &t) {
    return t["_type"] == "Name" && t["id"] == "object" &&
           !json_utils::is_class("object", converter_.ast());
  };
  if (std::any_of(types.begin(), types.end(), is_object))
    return true_exprt();
  return nil_exprt();
}

/// @p result evaluated after @p binding, or @p result alone if it is nil.
static exprt evaluate_after(const exprt &binding, const exprt &result)
{
  if (binding.is_nil())
    return result;
  code_blockt block;
  block.copy_to_operands(code_expressiont(binding), code_expressiont(result));
  side_effect_exprt sequence("statement_expression", result.type());
  sequence.copy_to_operands(block);
  return sequence;
}

exprt function_call_expr::bind_isinstance_call(exprt &obj_expr) const
{
  if (!obj_expr.is_function_call() || converter_.in_rhs_type_probe_)
    return nil_exprt();
  exprt result;
  const exprt binding = converter_.bind_operand_read_twice(
    to_value_expr(obj_expr, converter_.ns), call_, result);
  if (binding.is_nil())
    throw std::runtime_error(
      "isinstance() on a call result is not supported here");
  obj_expr = std::move(result);
  return binding;
}

/// The list item a read `*(T *)item->value` of a scalar element comes from, or
/// nil. The cast is the frontend's guess at the element's type; the item's
/// type_id records the type it was stored with. A dict value read types the
/// item with the followed struct rather than its tag, hence the follow. A dict
/// value of no known type is read as `(char *)item->value` (#10432).
static exprt list_item_of_scalar_read(
  const exprt &read,
  const typet &item_type,
  const namespacet &ns)
{
  const exprt &cast = read.id() == "dereference" ? read.op0() : read;
  if (cast.id() != "typecast")
    return nil_exprt();
  const exprt &value = cast.op0();
  if (
    value.id() != "member" || value.get("component_name") != "value" ||
    ns.follow(value.op0().type()) != ns.follow(item_type))
    return nil_exprt();
  return value.op0();
}

/// The tagged object whose type_id answers isinstance(@p obj, @p type_name):
/// @p obj itself when it is a tagged scalar, the list item a scalar element
/// read comes from when @p type_name is a scalar type, else nil.
static exprt tagged_isinstance_operand(
  const exprt &obj,
  const std::string &type_name,
  const type_handler &types,
  const namespacet &ns)
{
  if (types.is_tagged_scalar_type(obj.type()))
    return obj;
  static const std::set<std::string> scalars = {"bool", "int", "float", "str"};
  if (!scalars.contains(type_name))
    return nil_exprt();
  return list_item_of_scalar_read(obj, types.get_tagged_object_type(), ns);
}

// The type name an isinstance() classinfo node names.
static std::string isinstance_type_name(const nlohmann::json &node)
{
  const std::string node_type = node["_type"];

  if (node_type == "Name")
  {
    // isinstance(v, int)
    return node["id"];
  }
  else if (node_type == "Constant")
  {
    // isinstance(v, None)
    return "NoneType";
  }
  else if (node_type == "Attribute")
  {
    // isinstance(v, MyClass.InnerClass)
    return node["attr"];
  }
  else if (node_type == "Call")
  {
    // isinstance(v, type(None)) or isinstance(v, type(x))
    const auto &func = node["func"];

    if (func["_type"] != "Name" || func["id"] != "type")
      throw std::runtime_error(
        "Only type() calls are supported in isinstance()");

    const auto &call_args = node["args"];
    if (call_args.size() != 1)
      throw std::runtime_error("type() expects exactly 1 argument");

    const auto &type_call_arg = call_args[0];

    // Handle type(None)
    if (type_call_arg["_type"] == "Constant")
    {
      if (
        type_call_arg["value"].is_null() ||
        (type_call_arg.contains("value") && type_call_arg["value"] == nullptr))
      {
        return "NoneType";
      }
      throw std::runtime_error(
        "isinstance() with type(constant) only supports type(None)");
    }
    else if (type_call_arg["_type"] == "Name")
    {
      throw std::runtime_error(
        "isinstance() with type(variable) not yet supported - use direct "
        "type names");
    }
    else
      throw std::runtime_error(
        "Unsupported argument to type() in isinstance()");
  }
  else
    throw std::runtime_error("Unsupported type format in isinstance()");
}

static bool tests_type_of(const exprt &e, const exprt &operand)
{
  return (e.id() == "isinstance" && e.op0().is_symbol() &&
          e.op0().identifier() == operand.identifier()) ||
         std::any_of(
           e.operands().begin(), e.operands().end(), [&](const exprt &o) {
             return tests_type_of(o, operand);
           });
}

// Symex refuses an isinstance() whose `void *` operand it cannot trace to an
// object (#8315). Planting that refusal here makes it visible in the GOTO
// program; the assume ends the path as symex does (#10251). Only an answer
// that reads the operand's type needs it. A bound call result is not assigned
// yet where the statement is planted, so symex keeps the refusal there.
void function_call_expr::plant_untyped_isinstance_refusal(
  const exprt &operand,
  const exprt &answer,
  const exprt &binding) const
{
  if (
    binding.is_not_nil() || !operand.is_symbol() ||
    !python_expr::is_void_pointer(operand.type()) ||
    !tests_type_of(answer, operand) || !converter_.can_emit_runtime_guard())
    return;
  expr2tc value;
  expr2tc untyped;
  migrate_expr(operand, value);
  untyped = gen_zero(pointer_type2tc(get_empty_type()));
  const exprt traced = migrate_expr_back(isinstance2tc(value, untyped));
  code_assertt refusal(traced);
  refusal.location() = converter_.get_location_from_decl(call_);
  refusal.location().user_provided(true);
  refusal.location().comment("isinstance() on a value whose type was lost");
  converter_.current_block->copy_to_operands(refusal, code_assumet(traced));
}

exprt function_call_expr::isinstance_operand(
  const nlohmann::json &arg,
  const std::vector<nlohmann::json> &types) const
{
  const nlohmann::json *const saved = converter_.scalar_isinstance_operand_;
  converter_.scalar_isinstance_operand_ =
    std::all_of(
      types.begin(),
      types.end(),
      [](const nlohmann::json &type) {
        const std::string name = type.value("id", "");
        return name == "int" || name == "float" || name == "bool" ||
               name == "str";
      })
      ? &arg
      : nullptr;
  const exprt operand = converter_.get_expr(arg);
  converter_.scalar_isinstance_operand_ = saved;
  return operand;
}

exprt function_call_expr::handle_isinstance() const
{
  const auto &args = call_["args"];

  // Ensure isinstance() is called with exactly two arguments
  if (args.size() != 2)
    throw std::runtime_error("isinstance() expects 2 arguments");

  std::vector<nlohmann::json> types;
  collect_classinfo(args[1], types);
  exprt obj_expr = isinstance_operand(args[0], types);
  const exprt binding = bind_isinstance_call(obj_expr);
  const auto &obj_arg = args[0];
  refuse_isinstance_on_path_dependent_number(obj_arg, types);
  refuse_int_check_with_sklearn(
    "isinstance",
    std::any_of(types.begin(), types.end(), [](const nlohmann::json &t) {
      return t.value("id", "") == "int";
    }));
  refuse_isinstance_on_guessed_return(obj_arg, types);
  refuse_type_of_symbolic_int_power(obj_arg, obj_expr);

  const exprt decided = isinstance_without_type_name(obj_arg, obj_expr, types);
  if (decided.is_not_nil())
    return evaluate_after(binding, decided);

  // is_none and value both read an Optional operand: evaluate it once.
  exprt optional_binding = nil_exprt();
  if (type_utils::is_optional_struct(obj_expr.type()))
  {
    exprt reread;
    const exprt bound =
      converter_.bind_operand_read_twice(obj_expr, call_, reread);
    if (bound.is_nil())
      throw std::runtime_error(
        "isinstance() on this Optional operand is not supported here");
    if (bound != reread)
    {
      optional_binding = bound;
      obj_expr = reread;
    }
  }

  // Build isinstance check for a given type name
  std::function<exprt(const exprt &, const std::string &)> build_on;
  auto build_isinstance = [&](const std::string &type_name) -> exprt {
    return build_on(obj_expr, type_name);
  };
  build_on = [&](const exprt &obj_expr, const std::string &type_name) -> exprt {
    // An Optional[T] struct holds a T only when its is_none flag is clear.
    if (type_utils::is_optional_struct(obj_expr.type()))
    {
      const exprt is_none = member_exprt(obj_expr, "is_none", bool_type());
      if (type_name == "NoneType")
        return is_none;
      const typet &value_type =
        to_struct_type(obj_expr.type()).get_component("value").type();
      return and_exprt(
        not_exprt(is_none),
        build_on(member_exprt(obj_expr, "value", value_type), type_name));
    }

    // A tagged-scalar operand's real type lives in the runtime `.type_id`
    // field rather than in a single static C type, so it needs its own
    // check instead of the static-type comparisons below.
    const exprt tagged = tagged_isinstance_operand(
      obj_expr, type_name, type_handler_, converter_.ns);
    if (tagged.is_not_nil())
      return converter_.dynamic_type_handler_.build_isinstance_check(
        tagged, type_name, json_utils::is_class(type_name, converter_.ast()));

    // Special case: Check if object is None (null pointer)
    if (type_name == "NoneType")
    {
      // If x is not a pointer type, it can never be None
      if (!obj_expr.type().is_pointer())
        return gen_zero(typet("bool")); // false

      // For pointer types, check if it's null. Built in IREP2 (V.1k keystone,
      // D), mirroring the list-pointer case below: obj_expr and the null
      // literal share obj_expr's pointer type, so this is a clean equality
      // round-trip (migrate lowers a legacy "=" to equality2tc).
      expr2tc obj2;
      migrate_expr(obj_expr, obj2);
      return migrate_expr_back(equality2tc(obj2, gen_zero(obj2->type)));
    }

    // Regular type checking
    typet expected_type = type_handler_.get_typet(type_name, 0);
    if (expected_type.is_nil())
      throw std::runtime_error("Could not resolve type: " + type_name);

    // Lists use a dedicated pointer-backed operational model. The generic
    // isinstance expression cannot be used here because its operand widths
    // are incompatible. When the static type is a list pointer, emit a
    // runtime null check so that Optional[list] parameters (None at runtime)
    // correctly return False.
    if (std::optional<exprt> listed = list_isinstance(obj_expr, type_name))
      return *listed;

    if (
      std::optional<exprt> str =
        str_isinstance(obj_expr, expected_type, type_name))
      return *str;

    exprt t;

    if (expected_type.is_pointer())
    {
      const pointer_typet &ptr_type = to_pointer_type(expected_type);
      const typet &pointee_type = ptr_type.subtype();

      if (pointee_type.is_symbol())
      {
        const symbolt *symbol = converter_.ns.lookup(pointee_type);
        if (!symbol)
          throw std::runtime_error(
            "Could not find symbol for type: " + type_name);
        t = build_symbol(*symbol);
      }
      else
        t = gen_zero(pointee_type);
    }
    else if (expected_type.is_symbol())
    {
      const symbolt *symbol = converter_.ns.lookup(expected_type);
      if (!symbol)
        throw std::runtime_error(
          "Could not find symbol for type: " + type_name);
      t = build_symbol(*symbol);
    }
    else
      t = gen_zero(expected_type);

    // V.3: build the isinstance node in IREP2 (isinstance2t is a 2-operand
    // custom kind with forward/back migrate arms since #3289).
    expr2tc obj2;
    expr2tc t2;
    migrate_expr(obj_expr, obj2);
    migrate_expr(t, t2);
    const exprt is_type = migrate_expr_back(isinstance2tc(obj2, t2));
    return refine_list_kind(is_type, obj_expr, type_name);
  };

  if (types.empty())
    throw std::runtime_error("isinstance() tuple cannot be empty");

  exprt result =
    isinstance_operand(types[0], build_isinstance, isinstance_type_name);
  for (size_t i = 1; i < types.size(); ++i)
  {
    exprt or_expr("or", typet("bool"));
    or_expr.move_to_operands(result);
    or_expr.copy_to_operands(
      isinstance_operand(types[i], build_isinstance, isinstance_type_name));
    result = or_expr;
  }
  plant_untyped_isinstance_refusal(obj_expr, result, binding);
  return evaluate_after(binding, evaluate_after(optional_binding, result));
}

std::optional<exprt> function_call_expr::module_hasattr(
  const nlohmann::json &obj_arg,
  const std::string &attr_name) const
{
  if (obj_arg["_type"] != "Name")
    return std::nullopt;

  const std::string module_name = obj_arg["id"].get<std::string>();

  // Python scoping gives a local binding of the same name precedence over the
  // module, so only treat the name as a module when nothing else claims it.
  symbol_id local = converter_.create_symbol_id();
  local.set_object(module_name);
  if (converter_.find_symbol(local.to_string()))
    return std::nullopt;
  local.set_function("");
  if (
    converter_.find_symbol(local.to_string()) ||
    converter_.find_symbol(local.global_to_string()))
    return std::nullopt;

  const std::string module_path =
    converter_.get_imported_module_path(module_name);
  if (module_path.empty())
    return std::nullopt;

  // The module contributes a symbol per member: @F@name for a function,
  // @C@name for a class, @name for a module-level variable.
  symbol_id member(module_path, "", "");
  member.set_object(attr_name);
  const bool present =
    converter_.find_symbol(member.to_string()) ||
    converter_.find_symbol(symbol_id(module_path, "", attr_name).to_string()) ||
    converter_.find_symbol(symbol_id(module_path, attr_name, "").to_string());

  return gen_boolean(present);
}

/// The builtin types that \p arg, typed \p type and named \p obj_type by the
/// type handler, may have. A set and a deque share the list model, so a list
/// variable may hold a deque unless its one binding tells.
std::vector<std::string> function_call_expr::builtin_receivers(
  const nlohmann::json &arg,
  const std::string &obj_type,
  const typet &type) const
{
  if (tuple_handler::is_tuple_type(type))
    return {"tuple"};
  if (type_utils::is_bytes_array(type) || obj_type == "bytes")
    return {"bytes"};
  // A char of a str is a signedbv too, which obj_type tells apart.
  static const std::map<std::string, std::string> scalars = {
    {"bool", "bool"}, {"floatbv", "float"}, {"signedbv", "int"}};
  if (
    const auto scalar = scalars.find(type.id().as_string());
    scalar != scalars.end() && (obj_type.empty() || obj_type == scalar->second))
    return {scalar->second};
  if (arg["_type"] == "List")
    return {"list"};
  if (obj_type == "list")
    return json_utils::is_name(arg) ? list_or_deque(arg)
                                    : std::vector<std::string>{"list", "deque"};
  if (obj_type == "set" || obj_type == "deque")
    return {obj_type};
  if (obj_type == "str" && type_utils::is_string_type(type))
    return {"str"};
  return {};
}

/// The type of the list variable \p name: its one binding's, else either.
std::vector<std::string>
function_call_expr::list_or_deque(const nlohmann::json &name) const
{
  const std::string id = name["id"].get<std::string>();
  const nlohmann::json scope = json_utils::find_var_function(
    id, converter_.current_function_name(), converter_.ast());
  if (
    json_utils::count_name_bindings(
      scope.empty() ? converter_.ast() : scope, id) == 1)
  {
    const nlohmann::json value = bound_value(name);
    const std::string kind = value.value("_type", "");
    if (kind == "List" || kind == "ListComp")
      return {"list"};
    if (
      kind == "Call" && value["func"].value("_type", "") == "Name" &&
      value["func"].value("id", "") == "deque")
      return {"deque"};
  }
  return {"list", "deque"};
}

/// Whether every type in \p types has \p attr, by the names the parsing
/// interpreter gave; nullopt when there is none to ask.
std::optional<bool> function_call_expr::builtin_attribute(
  const std::vector<std::string> &types,
  const std::string &attr) const
{
  // The parser writes the table beside the AST, not inside it, so that no walk
  // of the AST takes its names for the program's own.
  static std::map<std::string, nlohmann::json> tables;
  const std::string path =
    converter_.ast().value("ast_output_dir", "") + "/builtin_attributes.json";
  auto [it, inserted] = tables.try_emplace(path, nlohmann::json::object());
  if (inserted)
  {
    std::ifstream in(path);
    if (in)
      it->second = nlohmann::json::parse(in, nullptr, false);
  }
  const nlohmann::json &table = it->second;
  std::optional<bool> found;
  for (const std::string &type : types)
  {
    if (!table.contains(type))
      return std::nullopt;
    const nlohmann::json &names = table[type];
    const bool has = std::find(names.begin(), names.end(), attr) != names.end();
    if (found && *found != has)
      throw std::runtime_error(
        "unsupported: hasattr() of '" + attr + "' on a list that may be a " +
        type);
    found = has;
  }
  return found;
}

exprt function_call_expr::handle_hasattr() const
{
  const auto &args = call_["args"];
  if (args.size() != 2)
    throw std::runtime_error("hasattr() takes exactly 2 arguments");

  const auto &attr_arg = args[1];

  if (
    attr_arg["_type"] != "Constant" || !attr_arg.contains("value") ||
    !attr_arg["value"].is_string())
    throw std::runtime_error(
      "hasattr() expects attribute name as string literal");

  std::string attr_name = attr_arg["value"].get<std::string>();

  // A module has no symbol of its own, so get_expr() below would abort on it
  // (GitHub #6739). Answer from the module's own symbols instead, which
  // reports what ESBMC actually models for that module.
  if (std::optional<exprt> known = module_hasattr(args[0], attr_name))
    return *known;

  const exprt obj_expr =
    to_value_expr(converter_.get_expr(args[0]), converter_.ns);
  // Symex sees a builtin value as the model's struct, chars or a number, none
  // of which carries the attributes, so answer for the type here. A name
  // rebound to another type has no answer here, as its type is not tracked per
  // path.
  const std::string obj_type =
    json_utils::is_name(args[0])
      ? type_handler_.get_stable_var_type(args[0]["id"].get<std::string>())
      : type_handler_.get_operand_type(args[0]);
  if (
    std::optional<bool> known = builtin_attribute(
      builtin_receivers(args[0], obj_type, obj_expr.type()), attr_name))
    return gen_boolean(*known);
  typet attr_type = array_typet(
    unsigned_char_type(), from_integer(attr_name.size() + 1, size_type()));
  string_constantt attr_expr(attr_name, attr_type, string_constantt::k_default);

  exprt hasattr("hasattr", typet("bool"));
  hasattr.copy_to_operands(obj_expr);
  hasattr.move_to_operands(attr_expr);
  return hasattr;
}

// getattr()'s receiver must be evaluated once: the call is lowered to an
// attribute read, which re-reads it.
static bool is_plain_receiver(const nlohmann::json &node)
{
  if (node["_type"] == "Name")
    return true;
  return node["_type"] == "Attribute" && is_plain_receiver(node["value"]);
}

/// A plain identifier with no `__`: dunder attributes come from `object`, and
/// a private `__x` is stored unmangled, so neither matches the class struct.
static bool is_plain_identifier(const std::string &name)
{
  auto word = [](char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
  };
  return !name.empty() && !std::isdigit(static_cast<unsigned char>(name[0])) &&
         std::all_of(name.begin(), name.end(), word) && !name.contains("__");
}

/// Whether @p node, a single AST node, could bind @p name: an attribute or
/// name store, any named binder (def, class, import alias, except or match
/// capture), or a generic hook (setattr, __dict__) that binds any attribute.
static bool binds_name(const nlohmann::json &node, const std::string &name)
{
  static const std::set<std::string> hooks{
    "setattr", "__setattr__", "__dict__", "__getattr__", "__getattribute__"};
  const std::string type = node.value("_type", "");
  const bool stores =
    node.contains("ctx") && node["ctx"].value("_type", "") != "Load";
  if (type == "Attribute")
    return hooks.contains(node["attr"].get<std::string>()) ||
           (stores && node["attr"] == name);
  if (type == "Name")
    return hooks.contains(node["id"].get<std::string>()) ||
           (stores && node["id"] == name);
  for (const char *key : {"name", "asname", "rest"})
    if (
      node.contains(key) && node[key].is_string() &&
      (node[key] == name || hooks.contains(node[key].get<std::string>())))
      return true;
  return false;
}

static bool may_bind(const nlohmann::json &node, const std::string &name)
{
  if (node.is_object() && binds_name(node, name))
    return true;
  if (!node.is_object() && !node.is_array())
    return false;
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return may_bind(child, name);
  });
}

static bool may_delete(const nlohmann::json &node, const std::string &attr)
{
  if (
    node.is_object() && node.value("_type", "") == "Attribute" &&
    (node["attr"] == "__delattr__" ||
     (node["attr"] == attr && node["ctx"].value("_type", "") == "Del")))
    return true;
  if (node.is_object() && node.value("id", "") == "delattr")
    return true;
  if (!node.is_object() && !node.is_array())
    return false;
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return may_delete(child, attr);
  });
}

bool function_call_expr::is_getattr_call() const
{
  if (
    function_id_.get_function() != "getattr" ||
    call_["func"]["_type"] != "Name" ||
    (call_.contains("keywords") && !call_["keywords"].empty()))
    return false;

  const auto &args = call_["args"];
  if (args.size() != 2 && args.size() != 3)
    return false;
  const auto &name = args[1];
  // CPython evaluates the default even when the attribute exists, so it may
  // only be dropped when evaluating it cannot fail.
  return name["_type"] == "Constant" && name["value"].is_string() &&
         is_plain_identifier(name["value"].get<std::string>()) &&
         is_plain_receiver(args[0]) &&
         (args.size() == 2 || args[2]["_type"] == "Constant" ||
          args[2]["_type"] == "Name") &&
         !may_bind(converter_.ast(), "getattr");
}

static const nlohmann::json *
find_user_class(const std::string &name, const nlohmann::json &ast)
{
  for (const auto &node : ast["body"])
    if (node.value("_type", "") == "ClassDef" && node["name"] == name)
      return &node;
  return nullptr;
}

/// The program's ClassDef for @p type when it and every base are defined in
/// the program; null otherwise. A builtin type or base has attributes the
/// program never binds.
static const nlohmann::json *
user_class_of(const typet &type, const nlohmann::json &ast)
{
  if (type.id() != "symbol")
    return nullptr;
  const std::string tag = type.identifier().as_string();
  if (!tag.starts_with("tag-"))
    return nullptr;
  const nlohmann::json *cls = find_user_class(tag.substr(4), ast);
  if (!cls)
    return nullptr;
  for (const auto &base : (*cls)["bases"])
    if (
      base["_type"] != "Name" ||
      (base["id"] != "object" &&
       !user_class_of(
         symbol_typet("tag-" + base["id"].get<std::string>()), ast)))
      return nullptr;
  return cls;
}

static bool is_self_attribute(
  const nlohmann::json &target,
  const std::string &self,
  const std::string &attr)
{
  return target.value("_type", "") == "Attribute" && target["attr"] == attr &&
         target["value"].value("_type", "") == "Name" &&
         target["value"]["id"] == self;
}

static bool is_super_init_call(const nlohmann::json &stmt)
{
  if (stmt.value("_type", "") != "Expr")
    return false;
  const auto &call = stmt["value"];
  return call.value("_type", "") == "Call" &&
         call["func"].value("_type", "") == "Attribute" &&
         call["func"]["attr"] == "__init__" &&
         call["func"]["value"].value("_type", "") == "Call" &&
         call["func"]["value"]["func"].value("id", "") == "super";
}

static bool assigns_self_attribute(
  const nlohmann::json &stmt,
  const std::string &self,
  const std::string &attr)
{
  const std::string type = stmt.value("_type", "");
  if (type == "AnnAssign")
    return stmt.contains("value") && !stmt["value"].is_null() &&
           is_self_attribute(stmt["target"], self, attr);
  return type == "Assign" &&
         std::any_of(
           stmt["targets"].begin(), stmt["targets"].end(), [&](const auto &t) {
             return is_self_attribute(t, self, attr);
           });
}

static bool init_binds(
  const nlohmann::json &cls,
  const std::string &attr,
  const nlohmann::json &ast);

static bool base_init_binds(
  const nlohmann::json &cls,
  const std::string &attr,
  const nlohmann::json &ast)
{
  const auto &bases = cls["bases"];
  if (bases.size() != 1 || bases[0]["id"] == "object")
    return false;
  const nlohmann::json *base = find_user_class(bases[0]["id"], ast);
  return base && init_binds(*base, attr, ast);
}

/// Whether every constructed instance of @p cls has @p attr: its __init__
/// (or the one it inherits or delegates to through super().__init__())
/// assigns self.attr in straight-line code before any return.
static bool init_binds(
  const nlohmann::json &cls,
  const std::string &attr,
  const nlohmann::json &ast)
{
  for (const auto &def : cls["body"])
  {
    if (def.value("_type", "") != "FunctionDef" || def["name"] != "__init__")
      continue;
    const auto &params = def["args"]["args"];
    if (params.empty())
      return false;
    const std::string self = params[0]["arg"];
    for (const auto &stmt : def["body"])
    {
      if (stmt.value("_type", "") == "Return")
        return false;
      if (
        (is_super_init_call(stmt) && base_init_binds(cls, attr, ast)) ||
        assigns_self_attribute(stmt, self, attr))
        return true;
    }
    return false;
  }
  return base_init_binds(cls, attr, ast);
}

/// An imported module can subclass a class or bind attributes that the scan
/// of this module does not see; typing and __future__ bind neither.
static bool imports_other_modules(const nlohmann::json &ast)
{
  return std::any_of(ast["body"].begin(), ast["body"].end(), [](const auto &n) {
    const std::string type = n.value("_type", "");
    if (type == "ImportFrom")
      return n["module"] != "typing" && n["module"] != "__future__";
    return type == "Import";
  });
}

/// Whether @p attr is decided for every instance whose static type is @p type:
/// sets @p present to whether it exists. Undecided when a path, a subclass,
/// a `del` or another module can change it.
static bool attribute_decided(
  const typet &type,
  const std::string &attr,
  const nlohmann::json &ast,
  bool &present)
{
  const nlohmann::json *cls = user_class_of(type, ast);
  if (!cls || imports_other_modules(ast))
    return false;
  if (!may_bind(ast, attr))
  {
    present = false;
    return true;
  }
  present = true;
  return !has_subclass((*cls)["name"], ast) && !may_delete(ast, attr) &&
         init_binds(*cls, attr, ast);
}

/// Whether @p node holds @p call where it runs as @p node runs, not in a
/// nested function, class or generator that may run later.
static bool runs_call(const nlohmann::json &node, const nlohmann::json &call)
{
  static const std::set<std::string> deferred{
    "FunctionDef", "AsyncFunctionDef", "Lambda", "ClassDef", "GeneratorExp"};
  if (node.is_object())
  {
    const std::string type = node.value("_type", "");
    if (deferred.contains(type))
      return false;
    if (
      type == "Call" && node.value("lineno", -1) == call.value("lineno", -2) &&
      node.value("col_offset", -1) == call.value("col_offset", -2))
      return true;
  }
  if (!node.is_object() && !node.is_array())
    return false;
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return runs_call(child, call);
  });
}

/// Whether @p body binds @p name and then sets @p name.@p attr, each in a
/// statement of its own, before the statement that runs @p call. With @p name
/// bound nowhere else, the call reads the object that was given @p attr.
static bool set_before_call(
  const nlohmann::json &body,
  const std::string &name,
  const std::string &attr,
  const nlohmann::json &call)
{
  bool bound = false;
  bool set = false;
  for (const auto &stmt : body)
  {
    if (runs_call(stmt, call))
      return set;
    const nlohmann::json *target = binding_target(stmt);
    if (target && target->value("id", "") == name)
      bound = true;
    else if (bound && assigns_self_attribute(stmt, name, attr))
      set = true;
  }
  return false;
}

/// Whether user code can intercept setting, reading or removing @p attr: a
/// property or method of that name, a descriptor, or an attribute hook.
static bool may_intercept(const nlohmann::json &node, const std::string &attr)
{
  static const std::set<std::string> hooks{
    "__dict__",
    "__getattribute__",
    "__setattr__",
    "__delattr__",
    "__get__",
    "__set__",
    "delattr",
    "vars"};
  if (node.is_object())
  {
    const std::string type = node.value("_type", "");
    const std::string name = type == "Name"        ? node.value("id", "")
                             : type == "Attribute" ? node.value("attr", "")
                                                   : node.value("name", "");
    if (hooks.contains(name) || (type == "FunctionDef" && name == attr))
      return true;
  }
  if (!node.is_object() && !node.is_array())
    return false;
  return std::any_of(node.begin(), node.end(), [&](const auto &child) {
    return may_intercept(child, attr);
  });
}

/// Whether the plain name @p receiver, an instance of a program class, was
/// given @p attr in the scope running @p call before the call (#8508).
static bool receiver_given_attribute(
  const nlohmann::json &receiver,
  const typet &type,
  const std::string &attr,
  const nlohmann::json &call,
  const python_converter &converter)
{
  const nlohmann::json &ast = converter.ast();
  if (
    receiver["_type"] != "Name" || !user_class_of(type, ast) ||
    imports_other_modules(ast) || may_delete(ast, attr) ||
    may_intercept(ast, attr))
    return false;
  const std::string name = receiver["id"].get<std::string>();
  if (count_bindings(ast, name) != 1)
    return false;
  const std::string &function = converter.get_current_func_name();
  if (function.empty())
    return set_before_call(ast["body"], name, attr, call);
  const nlohmann::json scope =
    find_function_by_path(ast, split_function_path(function));
  return scope.contains("body") &&
         set_before_call(scope["body"], name, attr, call);
}

exprt function_call_expr::handle_getattr()
{
  const auto &args = call_["args"];
  const std::string attr = args[1]["value"].get<std::string>();

  typet type = converter_.get_expr(args[0]).type();
  if (type.is_pointer())
    type = type.subtype();
  bool present = false;
  if (!attribute_decided(type, attr, converter_.ast(), present))
  {
    if (!receiver_given_attribute(args[0], type, attr, call_, converter_))
      return handle_general_function_call();
    present = true;
  }

  if (!present && args.size() == 3)
    return converter_.get_expr(args[2]);

  // An absent attribute is read too, which raises AttributeError.
  nlohmann::json access = call_;
  access.erase("func");
  access.erase("args");
  access.erase("keywords");
  access["_type"] = "Attribute";
  access["value"] = args[0];
  access["attr"] = attr;
  access["ctx"] = {{"_type", "Load"}};
  return converter_.get_expr(access);
}

// Whether @p body binds @p name, as one of its own statements, to a call of
// @p cls.
static bool body_constructs(
  const nlohmann::json &body,
  const std::string &name,
  const std::string &cls)
{
  return std::any_of(body.begin(), body.end(), [&](const nlohmann::json &s) {
    const nlohmann::json *target = binding_target(s);
    return target && target->value("id", "") == name &&
           s["value"].is_object() && s["value"]["_type"] == "Call" &&
           s["value"]["func"].value("id", "") == cls;
  });
}

// Whether @p name is the receiver of @p function, an undecorated method
// defined directly in the body of @p cls that never rebinds it.
static bool is_method_self(
  const nlohmann::json &ast,
  const std::vector<std::string> &function,
  const std::string &name,
  const std::string &cls)
{
  if (function.size() != 1)
    return false;
  const nlohmann::json class_def = find_class(ast["body"], cls);
  if (class_def.is_null())
    return false;
  for (const auto &method : class_def["body"])
    if (
      method.value("_type", "") == "FunctionDef" &&
      method["name"] == function[0])
    {
      const nlohmann::json &params = method["args"]["args"];
      return method["decorator_list"].empty() && !params.empty() &&
             params[0]["arg"] == name &&
             count_bindings(method["body"], name) == 0;
    }
  return false;
}

// Whether @p node reads class @p cls other than to construct or annotate
// with it: `Cls.m(other)` passes any object as the receiver of `m`.
static bool
reads_class_as_value(const nlohmann::json &node, const std::string &cls)
{
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const auto &child) {
      return reads_class_as_value(child, cls);
    });
  if (!node.is_object())
    return false;
  const std::string type = node.value("_type", "");
  if (type == "Name")
    return node["id"] == cls;
  const bool constructs = type == "Call" &&
                          node["func"].value("_type", "") == "Name" &&
                          node["func"]["id"] == cls;
  for (const auto &[key, child] : node.items())
    if (
      key != "annotation" && key != "returns" &&
      !(constructs && key == "func") && reads_class_as_value(child, cls))
      return true;
  return false;
}

static bool yields_class_object(const nlohmann::json &node)
{
  const std::string type = node.value("_type", "");
  return (type == "Attribute" && node["attr"] == "__class__") ||
         (type == "Call" && node["func"].value("_type", "") == "Name" &&
          node["func"]["id"] == "type");
}

// Whether a class object read through `__class__` or type() is used other
// than for its `__name__` or as an is/== operand, or `__class__` is stored:
// either can run a method of one class on an instance of another.
static bool class_object_escapes(const nlohmann::json &node, bool used = false)
{
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const auto &child) {
      return class_object_escapes(child, used);
    });
  if (!node.is_object())
    return false;
  if (!used && yields_class_object(node))
    return true;
  const std::string type = node.value("_type", "");
  for (const auto &[key, child] : node.items())
  {
    const bool consumed =
      (type == "Attribute" && key == "value" && node["attr"] == "__name__" &&
       node["ctx"].value("_type", "") == "Load") ||
      (type == "Compare" && (key == "left" || key == "comparators"));
    if (child.is_structured() && class_object_escapes(child, consumed))
      return true;
  }
  return false;
}

// Whether @p name is the receiver of a method of @p cls that only ever runs
// on an instance of exactly @p cls.
static bool is_exact_self(
  const nlohmann::json &ast,
  const std::vector<std::string> &function,
  const std::string &name,
  const std::string &cls)
{
  return is_method_self(ast, function, name, cls) &&
         count_bindings(ast, cls) == 1 && !has_subclass(cls, ast) &&
         !imports_other_modules(ast) &&
         !reads_class_as_value(ast["body"], cls) && !class_object_escapes(ast);
}

// The class of the instance named by @p arg, or "" when its runtime class
// can differ from the class @p expr is statically typed as. A variable bound
// once, by its scope's own statement calling a class bound only by its
// definition, holds an instance of exactly that class wherever it is bound.
std::string function_call_expr::exact_instance_class(
  const nlohmann::json &arg,
  const exprt &expr) const
{
  if (
    arg["_type"] != "Name" || !expr.type().is_pointer() ||
    !expr.type().subtype().is_symbol())
    return "";
  const std::string name = arg["id"].get<std::string>();
  const std::string cls =
    type_handler_.get_python_type_name(expr.type().subtype());
  const nlohmann::json &ast = converter_.get_ast_json();
  const std::string &function = converter_.get_current_func_name();
  const nlohmann::json scope =
    function.empty()
      ? nlohmann::json()
      : find_function_by_path(ast, split_function_path(function));
  const bool constructed =
    body_constructs(ast["body"], name, cls) ||
    (scope.contains("body") && body_constructs(scope["body"], name, cls));
  if (
    constructed && count_bindings(ast, name) == 1 &&
    count_bindings(ast, cls) == 1)
    return cls;
  return converter_.current_classname() == cls &&
             is_exact_self(ast, split_function_path(function), name, cls)
           ? cls
           : "";
}

/// The class of a tagged scalar, chosen at run time from its type_id.
exprt function_call_expr::tagged_scalar_class(const exprt &tagged) const
{
  exprt cls = converter_.class_value("str");
  for (const char *name : {"float", "int", "bool"})
    cls = if_exprt(
      converter_.dynamic_type_handler_.build_isinstance_check(
        tagged, name, false),
      converter_.class_value(name),
      cls);
  return cls;
}

bool function_call_expr::is_str_of_type_call() const
{
  const auto &args = call_["args"];
  return call_["func"]["_type"] == "Name" &&
         function_id_.get_function() == "str" && args.size() == 1 &&
         args[0]["_type"] == "Call" && args[0]["func"]["_type"] == "Name" &&
         args[0]["func"]["id"] == "type";
}

exprt function_call_expr::handle_str_of_type_call() const
{
  const auto saved_compared = converter_.type_compared_operands_;
  if (call_.value("esbmc_raise_message", false))
    converter_.type_compared_operands_ = {&call_["args"][0], nullptr};
  exprt cls = converter_.get_expr(call_["args"][0]);
  converter_.type_compared_operands_ = saved_compared;
  // str() of a variable's class is not modelled, nor is it of a caught
  // exception's, which is chosen at run time.
  if (converter_.get_exception_handler().is_caught_class(cls))
    return converter_.get_string_handler().build_nondet_string_fallback(
      converter_.get_location_from_decl(call_));
  if (type_handler::is_class_value_type(cls.type()))
    throw std::runtime_error(
      "Unsupported: str() of a class that is only known at run time");
  if (
    python_converter::is_class_object(cls) &&
    type_utils::is_type_identifier(cls.get_string("value")))
    return converter_.get_string_builder().build_string_literal(
      "<class '" + cls.get_string("value") + "'>");
  if (python_converter::is_class_object(cls))
    return str_of_object(cls, call_["args"][0]);
  return converter_.get_string_handler().convert_to_string(cls);
}

exprt function_call_expr::handle_type_call() const
{
  const auto &args = call_["args"];
  if (args.size() != 1)
    throw std::runtime_error("type() requires exactly 1 argument");

  exprt arg_expr = converter_.get_expr(args[0]);
  refuse_type_of_symbolic_int_power(args[0], arg_expr);
  refuse_on_path_dependent_number(args[0], "type");
  refuse_int_check_with_sklearn(
    "type", is_signedbv_type(python_expr::scalar_probe_type(arg_expr.type())));
  const exprt caught =
    converter_.get_exception_handler().caught_class(arg_expr);
  if (caught.is_not_nil())
    return caught;
  if (python_converter::is_class_object(arg_expr))
    return converter_.make_class_object("type");
  const std::string instance_class = exact_instance_class(args[0], arg_expr);
  if (!instance_class.empty())
    return converter_.make_class_object(instance_class);

  if (type_handler_.is_tagged_scalar_type(arg_expr.type()))
    return tagged_scalar_class(arg_expr);

  // None's C type would otherwise name it "pointer" (#8764).
  std::string type_name =
    type_utils::is_none_type(arg_expr.type())
      ? "NoneType"
      : type_handler_.get_python_type_name(arg_expr.type());
  if (type_name.empty())
    type_name = arg_expr.type().id_string();

  // Any other pointer may be None, an instance of a subclass, or of any class
  // at all when erased to void *, so only a comparison can over-approximate it.
  if (
    arg_expr.type().is_pointer() && type_name != "str" &&
    type_name != "NoneType")
  {
    const auto &compared = converter_.type_compared_operands_;
    if (&call_ != compared[0] && &call_ != compared[1])
      throw std::runtime_error(
        "type() of a value whose class is not known statically is only "
        "supported as an operand of is, is not, == or !=");
    type_name = python_converter::unknown_class_name;
  }

  return converter_.make_class_object(type_name);
}

exprt function_call_expr::handle_divmod() const
{
  const auto &args = call_["args"];

  if (args.size() != 2)
    throw std::runtime_error("divmod() takes exactly 2 arguments");

  // A call in the divisor may rebind what the dividend reads, so the dividend
  // is kept before the divisor runs (#13240).
  exprt::operandst operands;
  operands.push_back(converter_.convert_argument(call_, args[0], operands, 0));
  exprt divisor = converter_.convert_argument(call_, args[1], operands, 1);
  converter_.convert_function_call_to_side_effect(operands.front());
  converter_.convert_function_call_to_side_effect(divisor);

  return converter_.get_math_handler().handle_divmod(
    operands.front(), divisor, call_);
}

static const std::string abc_prefix = "collections.abc.";

/// The class a classinfo node names: a collections.abc class as
/// "collections.abc.<name>", any other Name as its id, and otherwise empty.
static std::string
class_key(const nlohmann::json &node, const nlohmann::json &ast)
{
  const std::string name = json_utils::dotted_name(node);
  const std::string abc = json_utils::collections_abc_class(ast, name);
  if (!abc.empty())
    return abc_prefix + abc;
  return node["_type"] == "Name" ? name : "";
}

/// The collections.abc classes each builtin class and each such ABC is a
/// subclass of, as CPython 3.14 reports them. Hashable here says whether the
/// class itself is hashable, not whether Hashable is among its bases.
static const std::vector<std::string> *abc_supers(const std::string &key)
{
  static const std::unordered_map<std::string, std::vector<std::string>>
    supers = {
      {"int", {"Hashable"}},
      {"float", {"Hashable"}},
      {"complex", {"Hashable"}},
      {"bool", {"Hashable"}},
      {"str",
       {"Hashable",
        "Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence"}},
      {"bytes",
       {"Hashable",
        "Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence"}},
      {"bytearray",
       {"Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence",
        "MutableSequence"}},
      {"list",
       {"Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence",
        "MutableSequence"}},
      {"tuple",
       {"Hashable",
        "Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence"}},
      {"dict",
       {"Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Mapping",
        "MutableMapping"}},
      {"set",
       {"Iterable", "Container", "Sized", "Collection", "Set", "MutableSet"}},
      {"frozenset",
       {"Hashable", "Iterable", "Container", "Sized", "Collection", "Set"}},
      {"range",
       {"Hashable",
        "Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence"}},
      {"object", {"Hashable"}},
      {"type", {"Hashable", "Callable"}},
      {"collections.abc.Hashable", {}},
      {"collections.abc.Iterable", {"Hashable"}},
      {"collections.abc.Iterator", {"Hashable", "Iterable"}},
      {"collections.abc.Reversible", {"Hashable", "Iterable"}},
      {"collections.abc.Generator", {"Hashable", "Iterable", "Iterator"}},
      {"collections.abc.Container", {"Hashable"}},
      {"collections.abc.Sized", {"Hashable"}},
      {"collections.abc.Collection",
       {"Hashable", "Iterable", "Container", "Sized"}},
      {"collections.abc.Callable", {"Hashable"}},
      {"collections.abc.Sequence",
       {"Hashable",
        "Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection"}},
      {"collections.abc.MutableSequence",
       {"Hashable",
        "Iterable",
        "Reversible",
        "Container",
        "Sized",
        "Collection",
        "Sequence"}},
      {"collections.abc.Set", {"Iterable", "Container", "Sized", "Collection"}},
      {"collections.abc.MutableSet",
       {"Iterable", "Container", "Sized", "Collection", "Set"}},
      {"collections.abc.Mapping",
       {"Iterable", "Container", "Sized", "Collection"}},
      {"collections.abc.MutableMapping",
       {"Iterable", "Container", "Sized", "Collection", "Mapping"}},
  };
  auto it = supers.find(key);
  return it == supers.end() ? nullptr : &it->second;
}

/// The methods by whose presence a structural collections.abc class
/// (one with a __subclasshook__) admits a class that does not inherit it.
static const std::vector<std::string> *abc_hook_methods(const std::string &key)
{
  static const std::unordered_map<std::string, std::vector<std::string>>
    methods = {
      {"collections.abc.Iterable", {"__iter__"}},
      {"collections.abc.Iterator", {"__iter__", "__next__"}},
      {"collections.abc.Reversible", {"__reversed__", "__iter__"}},
      {"collections.abc.Generator",
       {"__iter__", "__next__", "send", "throw", "close"}},
      {"collections.abc.Container", {"__contains__"}},
      {"collections.abc.Sized", {"__len__"}},
      {"collections.abc.Collection", {"__len__", "__iter__", "__contains__"}},
      {"collections.abc.Callable", {"__call__"}},
  };
  auto it = methods.find(key);
  return it == methods.end() ? nullptr : &it->second;
}

static bool defines_method(const nlohmann::json &cls, const std::string &name)
{
  const auto &body = cls["body"];
  return std::any_of(body.begin(), body.end(), [&name](const auto &stmt) {
    return stmt["_type"] == "FunctionDef" && stmt["name"] == name;
  });
}

/// `cls` and the classes it inherits, explicitly or implicitly, nearest
/// first. For single inheritance this is the method resolution order.
static std::vector<std::string> class_ancestors(
  const std::string &cls,
  const nlohmann::json &ast,
  const namespacet &ns)
{
  std::vector<std::string> ancestors;
  std::vector<std::string> work{cls};
  while (!work.empty())
  {
    std::string c = work.back();
    work.pop_back();
    if (std::find(ancestors.begin(), ancestors.end(), c) != ancestors.end())
      continue;
    ancestors.push_back(c);

    if (c == "bool")
      work.emplace_back("int");

    const auto cls_node = json_utils::find_class(ast["body"], c);
    if (!cls_node.empty() && cls_node.contains("bases"))
    {
      const auto &bases = cls_node["bases"];
      for (auto b = bases.rbegin(); b != bases.rend(); ++b)
      {
        const std::string key = class_key(*b, ast);
        if (!key.empty())
          work.push_back(key);
      }
    }
    // A builtin exception is a class of a model, not of the program
    else if (const symbolt *tag = ns.lookup("tag-" + c))
      forall_irep (it, tag->get_type().find("bases").get_sub())
        work.push_back(it->id_string().substr(4));
  }
  return ancestors;
}

/// Whether instances of a class are hashable: the nearest class to define
/// __hash__ or __eq__ decides, as defining __eq__ alone sets __hash__ to None.
static bool is_hashable(
  const std::vector<std::string> &ancestors,
  const nlohmann::json &ast)
{
  for (const std::string &c : ancestors)
  {
    const auto cls_node = json_utils::find_class(ast["body"], c);
    if (!cls_node.empty())
    {
      if (defines_method(cls_node, "__hash__"))
        return true;
      if (defines_method(cls_node, "__eq__"))
        return false;
    }
    else if (const auto *supers = abc_supers(c))
      return std::find(supers->begin(), supers->end(), "Hashable") !=
             supers->end();
  }
  return true;
}

/// Whether a class with @p ancestors is a subclass of @p target: by
/// inheritance, by a builtin's registration with a collections.abc class, or
/// by defining the methods a structural collections.abc class looks for.
static bool is_subclass(
  const std::vector<std::string> &ancestors,
  const std::string &target,
  const nlohmann::json &ast)
{
  auto inherits = [&ancestors](const std::string &c) {
    return std::find(ancestors.begin(), ancestors.end(), c) != ancestors.end();
  };
  if (target == "object" || inherits(target))
    return true;
  if (!target.starts_with(abc_prefix))
    return false;
  if (target == abc_prefix + "Hashable")
    return is_hashable(ancestors, ast);

  const std::string abc = target.substr(abc_prefix.size());
  for (const std::string &c : ancestors)
    if (
      const auto *supers = abc_supers(c);
      supers &&
      (std::find(supers->begin(), supers->end(), abc) != supers->end()))
      return true;

  const auto *methods = abc_hook_methods(target);
  return methods &&
         std::all_of(methods->begin(), methods->end(), [&](const auto &m) {
           return std::any_of(
             ancestors.begin(), ancestors.end(), [&](const auto &c) {
               const auto cls_node = json_utils::find_class(ast["body"], c);
               return !cls_node.empty() && defines_method(cls_node, m);
             });
         });
}

exprt function_call_expr::handle_issubclass() const
{
  const auto &args = call_["args"];
  if (args.size() != 2)
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "issubclass() takes exactly 2 arguments");

  // arg 1 must be a class: a Name referring to a class or builtin type, or a
  // collections.abc class.
  const auto &ast = converter_.ast();
  const std::string cls = class_key(args[0], ast);
  if (cls.empty())
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "issubclass() arg 1 must be a class");

  // arg 2 is a class, a tuple of classes or a union of classes.
  std::vector<nlohmann::json> info;
  collect_classinfo(args[1], info);
  std::vector<std::string> targets;
  for (const auto &n : info)
  {
    if (n["_type"] == "Tuple")
      return converter_.get_exception_handler().gen_exception_raise(
        "TypeError", "unsupported operand type(s) for |");
    const std::string key = class_key(n, ast);
    if (!key.empty())
      targets.push_back(key);
  }

  if (targets.empty())
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "issubclass() arg 2 must be a class or tuple of classes");

  const std::vector<std::string> ancestors =
    class_ancestors(cls, ast, converter_.ns);
  for (const std::string &t : targets)
    if (is_subclass(ancestors, t, ast))
      return true_exprt();
  return false_exprt();
}

bool function_call_expr::is_callable_name(const std::string &name) const
{
  const auto &ast = converter_.ast();

  // Builtin type constructors / builtin functions, user classes, and
  // user functions are all callable.
  if (
    type_utils::is_builtin_type(name) || json_utils::is_class(name, ast) ||
    json_utils::search_function_in_ast(ast, name))
    return true;

  // A builtin function such as len or print, unless the program may rebind
  // its name (a star import can too).
  if (
    python_annotation_intrinsics::builtin_functions().contains(name) &&
    json_utils::count_name_bindings(ast, name) == 0 &&
    json_utils::count_name_bindings(ast, "*") == 0)
    return true;

  // Otherwise it is an ordinary variable: callable iff its class defines
  // __call__.
  const std::string var_type = type_handler_.get_var_type(name);
  return !var_type.empty() && json_utils::is_class(var_type, ast) &&
         method_exists_in_class_hierarchy(var_type, "__call__");
}

exprt function_call_expr::handle_callable() const
{
  const auto &args = call_["args"];
  if (args.size() != 1)
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "callable() takes exactly one argument");

  const auto &arg = args[0];
  const std::string node_type = arg["_type"];

  // Lambdas are callable.
  if (node_type == "Lambda")
    return true_exprt();

  // Literal containers and constants are never callable.
  if (
    node_type == "Constant" || node_type == "List" || node_type == "Tuple" ||
    node_type == "Dict" || node_type == "Set")
    return false_exprt();

  if (node_type == "Name")
    return gen_boolean(is_callable_name(arg["id"].get<std::string>()));

  // Conservative default for forms we do not statically resolve.
  return false_exprt();
}

exprt function_call_expr::handle_typing_introspection() const
{
  const auto &args = call_["args"];
  const std::string name = typing_introspection_name();
  if (args.size() != 1)
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", name + "() takes exactly one argument");

  // Only a builtin or user class, never a generic alias, resolves statically.
  const std::string cls = args[0]["_type"] == "Name" ? args[0]["id"] : "";
  if (
    !type_utils::is_builtin_type(cls) &&
    !json_utils::is_class(cls, converter_.ast()))
    return converter_.get_exception_handler().gen_exception_raise(
      "NotImplementedError", name + "() is only supported for a plain class");

  if (name == "get_origin")
    return gen_zero(none_type());
  return converter_.get_expr(
    {{"_type", "Tuple"}, {"elts", nlohmann::json::array()}});
}

exprt function_call_expr::handle_pow() const
{
  const auto &args = call_["args"];

  if (args.size() != 2 && args.size() != 3)
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "pow() takes 2 or 3 arguments");

  if (args.size() == 2)
  {
    // pow(base, exp) is base ** exp, including the order its operands are read.
    nlohmann::json power = {
      {"_type", "BinOp"},
      {"left", args[0]},
      {"op", {{"_type", "Pow"}}},
      {"right", args[1]}};
    converter_.copy_location_fields_from_decl(call_, power);
    return converter_.get_expr(power);
  }

  exprt base = converter_.get_expr(args[0]);
  exprt exp = converter_.get_expr(args[1]);

  // 3-argument form: pow(base, exp, mod) == (base ** exp) % mod. CPython
  // requires all three operands to be integers.
  exprt mod = converter_.get_expr(args[2]);
  if (
    is_floatbv_type(python_expr::scalar_probe_type(base.type())) ||
    is_floatbv_type(python_expr::scalar_probe_type(exp.type())) ||
    is_floatbv_type(python_expr::scalar_probe_type(mod.type())))
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError",
      "pow() 3rd argument not allowed unless all arguments are integers");

  // Modular exponentiation must be exact: the floating-point modulo used by
  // the % operator loses precision once base**exp exceeds 2^53, which would be
  // unsound for the large operands typical of modular arithmetic. We therefore
  // evaluate the constant-operand case exactly with BigInt and reject the
  // symbolic case rather than emit an unsound encoding.
  // Resolve an operand to an integer constant, folding a leading unary minus
  // (a negated literal such as -2 is a unary-minus expression, not a constant).
  std::function<std::optional<BigInt>(const exprt &)> as_int =
    [&](const exprt &e) -> std::optional<BigInt> {
    if (e.is_constant())
    {
      const type2tc probe = python_expr::scalar_probe_type(e.type());
      if (is_signedbv_type(probe) || is_unsignedbv_type(probe))
        return binary2integer(
          to_constant_expr(e).get_value().as_string(), is_signedbv_type(probe));
    }
    if ((e.id() == "unary-" || e.id() == "-") && e.operands().size() == 1)
      if (auto v = as_int(e.operands()[0]))
        return -*v;
    return std::nullopt;
  };
  std::optional<BigInt> bb = as_int(base);
  std::optional<BigInt> eb = as_int(exp);
  std::optional<BigInt> mb = as_int(mod);
  if (!bb || !eb || !mb)
    return converter_.get_exception_handler().gen_exception_raise(
      "NotImplementedError",
      "pow() with three arguments is only supported for constant integer "
      "operands");
  BigInt b = *bb;
  BigInt e = *eb;
  BigInt m = *mb;

  if (m == 0)
    return converter_.get_exception_handler().gen_exception_raise(
      "ValueError", "pow() 3rd argument cannot be 0");
  if (e < 0)
    // CPython computes a modular inverse here, which ESBMC does not model.
    return converter_.get_exception_handler().gen_exception_raise(
      "NotImplementedError",
      "pow() with a negative exponent and a modulus is not supported");

  // Right-to-left binary modular exponentiation over BigInt (exact).
  BigInt result = BigInt(1) % m;
  BigInt acc = b % m;
  BigInt rem = e;
  while (rem > 0)
  {
    if (rem % 2 != 0)
      result = (result * acc) % m;
    rem /= 2;
    acc = (acc * acc) % m;
  }
  // Python's result follows the sign of the modulus (floored modulo); adjust
  // the truncated BigInt remainder when the signs differ.
  if (result != 0 && (result < 0) != (m < 0))
    result += m;

  return from_integer(result, base.type());
}

exprt function_call_expr::handle_abs(nlohmann::json &arg) const
{
  // Build the IR for abs() over a fully resolved operand expression.
  // - dispatch __abs__ when the operand defines one,
  // - delegate to the complex handler when the operand is complex,
  // - otherwise emit a symbolic abs() expression preserving the type.
  auto build_abs = [this](exprt operand) -> exprt {
    // A statement-form call left under abs() crashes the solver.
    operand = to_value_expr(operand, converter_.ns);
    // bool is an int subclass in Python; abs() of a bool yields an int
    // (abs(True) == 1, abs(False) == 0). Cast before building the abs node so
    // its `>= 0` comparison does not mix a bool and a signed-bitvector sort
    // (which trips a solver sort assertion).
    if (is_bool_type(python_expr::scalar_probe_type(operand.type())))
      operand = build_typecast(operand, type_handler_.get_typet("int", 0));
    exprt dunder_result = converter_.dispatch_unary_dunder_operator(
      "abs", operand, converter_.get_location_from_decl(call_));
    if (!dunder_result.is_nil())
      return dunder_result;
    if (is_complex_type(operand.type()))
      return converter_.get_complex_handler().handle_abs(operand);
    exprt abs_expr("abs", operand.type());
    abs_expr.copy_to_operands(refuse_unrepresentable_abs(operand));
    return abs_expr;
  };

  // Handle the case where the input is a unary minus applied to a literal
  // (e.g., abs(-5) becomes abs(5)).
  if (arg.contains("_type") && arg["_type"] == "UnaryOp")
  {
    const auto &op = arg["op"];
    const auto &operand = arg["operand"];
    if (op["_type"] == "USub" && operand.contains("value"))
      arg = operand; // Strip the unary minus and use the positive literal
  }

  // Reject strings early
  if (is_string_arg(arg))
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "bad operand type for abs(): 'str'");

  // If the argument is a numeric literal, evaluate abs() at compile time
  if (arg.contains("value") && arg["value"].is_number())
  {
    if (arg["value"].is_number_integer())
    {
      arg["value"] = abs_of_int_literal(arg["value"]);
      arg["type"] = "int";
    }
    else if (arg["value"].is_number_float())
    {
      double value = arg["value"].get<double>();
      arg["value"] = std::abs(value); // Apply abs to float constant
      arg["type"] = "float";
    }

    // Convert the constant into an expression with the appropriate type
    typet t = type_handler_.get_typet(arg["type"], 0);
    exprt expr = converter_.get_expr(arg);
    expr.type() = std::move(t);
    return expr;
  }

  // Try to infer type for composite expressions such as BinOp
  if (!arg.contains("type"))
    return build_abs(converter_.get_expr(arg));

  // Handle variable references
  if (arg["_type"] == "Name" && arg.contains("id"))
  {
    std::string var_name = arg["id"].get<std::string>();
    const symbolt *sym = lookup_python_symbol(var_name);
    if (!sym)
      return converter_.get_exception_handler().gen_exception_raise(
        "NameError", "variable '" + var_name + "' is not defined");
    return build_abs(converter_.get_expr(arg));
  }

  // Final fallback if no type is available
  std::string arg_type = arg.value("type", "");
  if (arg_type.empty())
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "operand to abs() is missing a type");

  // Only numeric types are valid operands for abs()
  if (arg_type != "int" && arg_type != "float" && arg_type != "complex")
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "bad operand type for abs(): '" + arg_type + "'");

  exprt fallback_expr = converter_.get_expr(arg);
  if (fallback_expr.is_nil() || fallback_expr.statement() == "cpp-throw")
    return fallback_expr;
  // Skip __abs__ dispatch in this fallback: arg_type is restricted to the
  // built-in numeric types (int/float/complex) which never define a Python
  // __abs__ method in user code, and probing it can perturb downstream SMT
  // encoding on complex operands.
  if (is_complex_type(fallback_expr.type()))
    return converter_.get_complex_handler().handle_abs(fallback_expr);
  exprt abs_expr("abs", fallback_expr.type());
  abs_expr.copy_to_operands(fallback_expr);
  return abs_expr;
}

// A negative ndigits literal such as -2 is a UnaryOp(USub, Constant(2)), not
// a plain Constant, so unwrap the minus to recover the integer.
static std::optional<int> literal_ndigits(const nlohmann::json &ndigits_arg)
{
  const bool negated = ndigits_arg.value("_type", "") == "UnaryOp" &&
                       ndigits_arg.contains("op") &&
                       ndigits_arg["op"].value("_type", "") == "USub" &&
                       ndigits_arg.contains("operand");
  const nlohmann::json &literal =
    negated ? ndigits_arg["operand"] : ndigits_arg;
  if (!literal.contains("value") || !literal["value"].is_number_integer())
    return std::nullopt;
  // Any ndigits past the 323/-308 bounds rounds alike; clamp before narrowing.
  const double n = std::clamp(literal["value"].get<double>(), -1000.0, 1000.0);
  return static_cast<int>(negated ? -n : n);
}

// Rewrites the numeric literal arg as the int literal round(arg). Answers
// false, leaving the signed value in arg, when the result is outside long long
// (or a NaN): a Python int does not wrap, so the symbolic path takes it.
static bool fold_round_to_int(nlohmann::json &arg, const bool is_negated)
{
  if (arg["value"].is_number_integer())
  {
    const long long val = arg["value"].get<long long>();
    arg["value"] = is_negated ? -val : val;
  }
  else
  {
    double val = arg["value"].get<double>();
    if (is_negated)
      val = -val;
    const double rounded = round_ties_to_even(val);
    if (!(rounded >= -9223372036854775808.0 && rounded < 9223372036854775808.0))
    {
      arg["value"] = val;
      return false;
    }
    arg["value"] = static_cast<long long>(rounded);
  }
  arg["type"] = "int";
  return true;
}

// round(int, n) with n >= 0 is the int itself, not a float of it.
static bool
round_keeps_int(const nlohmann::json &arg, const std::optional<int> &ndigits)
{
  return ndigits && *ndigits >= 0 && arg["value"].is_number_integer();
}

exprt function_call_expr::handle_round(nlohmann::json &arg) const
{
  const auto &args = call_["args"];
  bool has_ndigits = args.size() >= 2;

  // Reject strings early
  if (is_string_arg(arg))
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "type str doesn't define __round__ method");

  // Handle unary minus (e.g., round(-3.6))
  // Unlike abs(), round() must preserve the sign.
  bool is_negated = false;
  if (arg.contains("_type") && arg["_type"] == "UnaryOp")
  {
    const auto &op = arg["op"];
    const auto &operand = arg["operand"];
    if (op["_type"] == "USub" && operand.contains("value"))
    {
      arg = operand;
      is_negated = true;
    }
  }

  const std::optional<int> ndigits =
    has_ndigits ? literal_ndigits(args[1]) : std::nullopt;

  // Compile-time evaluation for numeric literals
  if (arg.contains("value") && arg["value"].is_number())
  {
    if (!has_ndigits || round_keeps_int(arg, ndigits))
    {
      // round(x) -> nearest integer (returns int)
      if (fold_round_to_int(arg, is_negated))
      {
        exprt expr = converter_.get_expr(arg);
        expr.type() = type_handler_.get_typet("int", 0);
        return expr;
      }
    }
    else if (ndigits && arg["value"].is_number_integer())
    {
      const long long val = arg["value"].get<long long>();
      const std::optional<long long> rounded =
        round_int_to_ndigits(is_negated ? -val : val, *ndigits);
      if (rounded)
      {
        arg["value"] = *rounded;
        arg["type"] = "int";
        exprt expr = converter_.get_expr(arg);
        expr.type() = type_handler_.get_typet("int", 0);
        return expr;
      }
    }
    else if (ndigits)
    {
      double val = arg["value"].get<double>();
      if (is_negated)
        val = -val;
      const std::optional<double> rounded =
        round_to_ndigits_ties_even(val, *ndigits);
      if (!rounded)
        return converter_.get_exception_handler().gen_exception_raise(
          "OverflowError", "rounded value too large to represent");
      arg["value"] = *rounded;
      arg["type"] = "float";
      typet t = type_handler_.get_typet("float", 0);
      exprt expr = converter_.get_expr(arg);
      expr.type() = std::move(t);
      return expr;
    }
  }

  // Symbolic: try to build an expression for round(x)
  if (!has_ndigits)
  {
    exprt operand_expr =
      converter_.guard_nonfinite_float_to_int(converter_.get_expr(arg), call_);
    typet float_type = type_handler_.get_typet("float", 0);
    typet int_type = type_handler_.get_typet("int", 0);

    // Use nearbyint (round-to-nearest-even) on the float operand,
    // then typecast to int — matching Python's round() semantics.
    exprt nearbyint_expr("nearbyint", float_type);
    nearbyint_expr.copy_to_operands(operand_expr);
    return build_typecast(nearbyint_expr, int_type);
  }

  exprt operand_expr = converter_.get_expr(arg);
  // round(int, n) with n >= 0 returns the int unchanged.
  if (
    operand_expr.type() == type_handler_.get_typet("int", 0) && ndigits &&
    *ndigits >= 0)
    return operand_expr;

  const std::string message =
    "Unsupported: round() with ndigits of a value that is not a constant int";
  if (!converter_.can_emit_runtime_guard())
    throw std::runtime_error(message);
  code_assertt check{false_exprt()};
  check.location() = converter_.get_location_from_decl(call_);
  check.location().user_provided(true);
  check.location().comment(message);
  converter_.current_block->copy_to_operands(check);
  return side_effect_expr_nondett(operand_expr.type());
}

exprt function_call_expr::handle_complex() const
{
  // Ensure complex type symbol exists for downstream attribute resolution.
  (void)type_handler_.get_typet(std::string("complex"));

  const nlohmann::json &arguments =
    call_.contains("args") ? call_["args"] : nlohmann::json::array();
  const nlohmann::json &keywords =
    call_.contains("keywords") ? call_["keywords"] : nlohmann::json::array();

  auto raise_type_error = [this](const std::string &msg) -> exprt {
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", msg);
  };
  auto raise_value_error = [this](const std::string &msg) -> exprt {
    return converter_.get_exception_handler().gen_exception_raise(
      "ValueError", msg);
  };
  auto zero = [] -> exprt { return from_double(0.0, double_type()); };
  auto normalize_numeric_expr_for_complex = [this](exprt value) -> exprt {
    return converter_.get_complex_handler().normalize_numeric_expr(value);
  };
  auto is_cpp_throw = [](const exprt &e) -> bool {
    return e.statement() == "cpp-throw";
  };
  auto extract_constant_string =
    [&](const nlohmann::json &arg, std::string &out) -> bool {
    if (!arg.contains("value"))
      return false;
    if (!arg["value"].is_string())
      return false;
    out = arg["value"].get<std::string>();
    return true;
  };
  auto is_bytes_literal = [](const nlohmann::json &arg) -> bool {
    if (arg.contains("encoded_bytes"))
      return true;
    if (
      arg.contains("annotation") && arg["annotation"].contains("id") &&
      arg["annotation"]["id"] == "bytes")
      return true;
    if (
      arg.contains("esbmc_type_annotation") &&
      arg["esbmc_type_annotation"] == "bytes")
      return true;
    if (arg.contains("kind") && arg["kind"] == "bytes")
      return true;
    return false;
  };
  auto is_bytearray_call = [](const nlohmann::json &arg) -> bool {
    return (
      arg.contains("_type") && arg["_type"] == "Call" && arg.contains("func") &&
      arg["func"].contains("_type") && arg["func"]["_type"] == "Name" &&
      arg["func"].contains("id") && arg["func"]["id"] == "bytearray");
  };
  auto byteslike_name = [&](const nlohmann::json &arg) -> std::string {
    if (is_bytes_literal(arg))
      return "bytes";
    if (is_bytearray_call(arg))
      return "bytearray";
    return "";
  };
  auto is_bytes_annotated_name = [&](const nlohmann::json &arg) -> bool {
    if (!(arg.contains("_type") && arg["_type"] == "Name" &&
          arg.contains("id")))
      return false;

    const std::string var_name = arg["id"].get<std::string>();
    nlohmann::json var_decl = json_utils::find_var_decl(
      var_name, converter_.current_function_name(), converter_.ast());
    if (
      var_decl.empty() || !var_decl.contains("annotation") ||
      var_decl["annotation"].is_null())
      return false;

    const auto &annotation = var_decl["annotation"];
    return annotation.contains("id") && annotation["id"] == "bytes";
  };
  auto try_dispatch_numeric_dunder =
    [&](const std::string &op, exprt &operand) -> exprt {
    return converter_.dispatch_unary_dunder_operator(
      op, operand, converter_.get_location_from_decl(call_));
  };
  auto try_convert_via_numeric_dunders =
    [&](exprt &value, bool require_complex_result) -> std::optional<exprt> {
    exprt complex_result = try_dispatch_numeric_dunder("complex", value);
    if (!complex_result.is_nil())
    {
      if (is_cpp_throw(complex_result))
        return complex_result;
      if (!is_complex_type(complex_result.type()))
      {
        if (require_complex_result)
          return raise_type_error("__complex__ returned non-complex");
        complex_result = promote_to_complex(complex_result);
      }
      return complex_result;
    }

    exprt float_result = try_dispatch_numeric_dunder("float", value);
    if (!float_result.is_nil())
    {
      if (is_cpp_throw(float_result))
        return float_result;
      const type2tc float_t =
        python_expr::scalar_probe_type(float_result.type());
      const bool is_python_float =
        float_t == double_type2() ||
        (is_floatbv_type(float_t) && float_t->get_width() == 64);
      if (!is_python_float)
        return raise_type_error("__float__ returned non-float");
      return make_complex(float_result, zero());
    }

    exprt index_result = try_dispatch_numeric_dunder("index", value);
    if (!index_result.is_nil())
    {
      if (is_cpp_throw(index_result))
        return index_result;
      const typet &index_t = index_result.type();
      const type2tc index_probe = python_expr::scalar_probe_type(index_t);
      const bool is_python_int = is_signedbv_type(index_probe) ||
                                 is_unsignedbv_type(index_probe) ||
                                 is_bool_type(index_probe);
      if (!is_python_int)
        return raise_type_error("__index__ returned non-int");
      if (index_probe != double_type2())
        index_result = build_typecast(index_result, double_type());
      return make_complex(index_result, zero());
    }

    return std::nullopt;
  };
  auto is_unsigned_byte_array = [](const typet &type) -> bool {
    if (!type.is_array())
      return false;
    const typet &subtype = type.subtype();
    return is_unsignedbv_type(python_expr::scalar_probe_type(subtype)) &&
           to_unsignedbv_type(subtype).get_width() == 8;
  };
  auto is_signed_byte = [](const typet &type) -> bool {
    const type2tc probe = python_expr::scalar_probe_type(type);
    return is_signedbv_type(probe) && probe->get_width() == 8;
  };

  if (arguments.size() > 2)
    return raise_type_error("complex() takes at most 2 arguments");

  const nlohmann::json *real_json = nullptr;
  const nlohmann::json *imag_json = nullptr;

  if (!arguments.empty())
    real_json = &arguments[0];
  if (arguments.size() >= 2)
    imag_json = &arguments[1];

  if (keywords.is_array() && !keywords.empty())
  {
    try
    {
      auto kw_vals =
        string_call_utils::collect_keyword_values("complex", keywords);
      string_call_utils::ensure_allowed_keywords(
        "complex", kw_vals, {"real", "imag"});

      if (
        const auto *real_kw =
          string_call_utils::find_keyword_value(kw_vals, "real"))
      {
        if (real_json != nullptr)
          return raise_type_error(
            "complex() got multiple values for argument 'real'");
        real_json = real_kw;
      }
      if (
        const auto *imag_kw =
          string_call_utils::find_keyword_value(kw_vals, "imag"))
      {
        if (imag_json != nullptr)
          return raise_type_error(
            "complex() got multiple values for argument 'imag'");
        imag_json = imag_kw;
      }
    }
    catch (const std::runtime_error &e)
    {
      return raise_type_error(e.what());
    }
  }

  nlohmann::json default_real_json;
  if (real_json == nullptr)
  {
    default_real_json = {{"_type", "Constant"}, {"value", 0}};
    real_json = &default_real_json;
  }

  if (imag_json == nullptr)
  {
    // bytes/bytearray are rejected by CPython in complex(x) one-arg form.
    const std::string real_byteslike = byteslike_name(*real_json);
    if (!real_byteslike.empty())
      return raise_type_error(
        "complex() first argument must be a string or a number, not '" +
        real_byteslike + "'");
    if (is_bytes_annotated_name(*real_json))
      return raise_type_error(
        "complex() first argument must be a string or a number, not 'bytes'");

    // One-argument form accepts string literals.
    std::string text;
    if (extract_constant_string(*real_json, text))
    {
      double real = 0.0;
      double imag = 0.0;
      if (!complex_utils::parse_complex_string(text, real, imag))
        return raise_value_error("complex() arg is a malformed string");
      return make_complex(
        from_double(real, double_type()), from_double(imag, double_type()));
    }

    // Best-effort support for non-literal string symbols.
    if ((*real_json).contains("_type") && (*real_json)["_type"] == "Name")
    {
      const symbolt *sym = lookup_python_symbol((*real_json)["id"]);
      if (sym)
      {
        const typet &symbol_type = sym->get_value().type().is_not_nil()
                                     ? sym->get_value().type()
                                     : sym->get_type();
        if (is_unsigned_byte_array(symbol_type))
          return raise_type_error(
            "complex() first argument must be a string or a number, not "
            "'bytes'");

        // Non-text arrays (e.g., bytes variables represented as integer arrays)
        // are not valid real arguments for complex(x).
        if (symbol_type.is_array())
        {
          const typet &elem_type = symbol_type.subtype();
          const bool is_textual_char_array =
            type_utils::is_char_storage(elem_type) || is_signed_byte(elem_type);
          if (!is_textual_char_array)
            return raise_type_error(
              "complex() first argument must be a string or a number, not "
              "'bytes'");
        }

        const bool maybe_text_symbol =
          symbol_type.is_array() || is_signed_byte(symbol_type);
        if (maybe_text_symbol)
        {
          auto value_opt = extract_string_from_symbol(sym);
          if (value_opt)
          {
            double real = 0.0;
            double imag = 0.0;
            if (!complex_utils::parse_complex_string(*value_opt, real, imag))
              return raise_value_error("complex() arg is a malformed string");
            return make_complex(
              from_double(real, double_type()),
              from_double(imag, double_type()));
          }

          // Handle runtime conditionals that select between two string
          // literals: if cond then "a" else "b" -> if cond then complex(a) else
          // complex(b).
          const exprt &sym_val = sym->get_value();
          if (sym_val.id() == "if" && sym_val.operands().size() == 3)
          {
            const exprt &cond = sym_val.operands()[0];

            symbolt true_sym;
            true_sym.set_value(migrate_expr(sym_val.operands()[1]));
            auto true_text = extract_string_from_symbol(&true_sym);

            symbolt false_sym;
            false_sym.set_value(migrate_expr(sym_val.operands()[2]));
            auto false_text = extract_string_from_symbol(&false_sym);

            auto parse_complex_text =
              [&](const std::optional<std::string> &text)
              -> std::optional<std::pair<double, double>> {
              if (!text)
                return std::nullopt;
              double real = 0.0;
              double imag = 0.0;
              if (!complex_utils::parse_complex_string(*text, real, imag))
                return std::nullopt;
              return std::make_pair(real, imag);
            };

            auto true_complex = parse_complex_text(true_text);
            auto false_complex = parse_complex_text(false_text);

            if (cond.is_true())
            {
              if (!true_complex)
                return raise_value_error("complex() arg is a malformed string");
              return make_complex(
                from_double(true_complex->first, double_type()),
                from_double(true_complex->second, double_type()));
            }

            if (cond.is_false())
            {
              if (!false_complex)
                return raise_value_error("complex() arg is a malformed string");
              return make_complex(
                from_double(false_complex->first, double_type()),
                from_double(false_complex->second, double_type()));
            }

            if (true_complex && false_complex)
            {
              // V.3: build the per-part conditional selects in IREP2 (both
              // branches are double constants, so the if2t types agree).
              const type2tc dbl2 = double_type2();
              expr2tc cond2;
              migrate_expr(cond, cond2);
              const expr2tc tr2 = from_double(true_complex->first, dbl2);
              const expr2tc fr2 = from_double(false_complex->first, dbl2);
              const expr2tc ti2 = from_double(true_complex->second, dbl2);
              const expr2tc fi2 = from_double(false_complex->second, dbl2);
              exprt real_part = migrate_expr_back(if2tc(dbl2, cond2, tr2, fr2));
              exprt imag_part = migrate_expr_back(if2tc(dbl2, cond2, ti2, fi2));
              return make_complex(real_part, imag_part);
            }

            if (!true_complex && !false_complex)
            {
              return raise_value_error("complex() arg is a malformed string");
            }
          }
        }
      }
    }

    exprt value = converter_.get_expr(*real_json);
    if (value.is_nil() || is_cpp_throw(value))
      return value;

    if (is_unsigned_byte_array(value.type()))
      return raise_type_error(
        "complex() first argument must be a string or a number, not 'bytes'");
    // Detect textual string operands (array of char / pointer to char / a
    // bare char) whose compile-time value could not be extracted above. The
    // existing constant-folding paths handle literals and constant-folded
    // conditionals; anything else (function parameters, return values from
    // calls, etc.) reaches here with a string-typed value but no constant
    // contents. Typecasting such a value to double generates an ill-typed
    // SMT expression that aborts the encoder, so reject it explicitly.
    auto is_char_subtype = [](const typet &t) {
      const type2tc probe = python_expr::scalar_probe_type(t);
      return type_utils::is_char_integer(t) ||
             (is_signedbv_type(probe) &&
              to_signedbv_type(t).get_width() == 8) ||
             (is_unsignedbv_type(probe) &&
              to_unsignedbv_type(t).get_width() == 8);
    };
    const typet &vt = value.type();
    const bool is_textual_array =
      vt.is_array() && is_char_subtype(vt.subtype());
    const bool is_textual_pointer =
      vt.is_pointer() && is_char_subtype(vt.subtype());
    const bool is_bare_char =
      is_char_subtype(vt) && !vt.is_array() && !vt.is_pointer();

    if (vt.is_array() && !is_textual_array)
      return raise_type_error(
        "complex() first argument must be a string or a number, not 'bytes'");

    if (is_textual_array || is_textual_pointer || is_bare_char)
      throw std::runtime_error(
        "complex() does not support non-literal string arguments");

    if (is_complex_type(value.type()))
      return value;

    if (
      std::optional<exprt> dunder_value =
        try_convert_via_numeric_dunders(value, true);
      dunder_value.has_value())
      return *dunder_value;

    value = normalize_numeric_expr_for_complex(value);
    if (is_cpp_throw_expr(value))
      return value;

    if (type_utils::scalar_kind(value.type()) != double_type2())
    {
      value = build_typecast(value, double_type());
    }

    return make_complex(value, zero());
  }

  // Two-argument form does not accept string / bytes / bytearray values.
  if (is_string_arg(*real_json))
    return raise_type_error(
      "complex() can't take second arg if first is a string");
  const std::string real_byteslike = byteslike_name(*real_json);
  if (!real_byteslike.empty() || is_bytes_annotated_name(*real_json))
    return raise_type_error(
      "complex() first argument must be a string or a number, not '" +
      (real_byteslike.empty() ? "bytes" : real_byteslike) + "'");
  if (
    is_string_arg(*imag_json) || !byteslike_name(*imag_json).empty() ||
    is_bytes_annotated_name(*imag_json))
    return raise_type_error("complex() second arg can't be a string");

  exprt real_arg = converter_.get_expr(*real_json);
  if (real_arg.is_nil() || is_cpp_throw(real_arg))
    return real_arg;

  exprt imag_arg = converter_.get_expr(*imag_json);
  if (imag_arg.is_nil() || is_cpp_throw(imag_arg))
    return imag_arg;

  if (
    is_unsigned_byte_array(real_arg.type()) ||
    is_unsigned_byte_array(imag_arg.type()))
    return raise_type_error("complex() second arg can't be a string");

  if (!is_complex_type(real_arg.type()))
  {
    if (
      std::optional<exprt> dunder_real =
        try_convert_via_numeric_dunders(real_arg, true);
      dunder_real.has_value())
    {
      if (is_cpp_throw(*dunder_real))
        return *dunder_real;
      real_arg = *dunder_real;
    }
  }
  real_arg = normalize_numeric_expr_for_complex(real_arg);
  if (is_cpp_throw_expr(real_arg))
    return real_arg;

  if (!is_complex_type(imag_arg.type()))
  {
    if (
      std::optional<exprt> dunder_imag =
        try_convert_via_numeric_dunders(imag_arg, true);
      dunder_imag.has_value())
    {
      if (is_cpp_throw(*dunder_imag))
        return *dunder_imag;
      imag_arg = *dunder_imag;
    }
  }
  imag_arg = normalize_numeric_expr_for_complex(imag_arg);
  if (is_cpp_throw_expr(imag_arg))
    return imag_arg;

  const bool real_is_complex = is_complex_type(real_arg.type());
  const bool imag_is_complex = is_complex_type(imag_arg.type());

  // Fast path for complex(real, imag) where both are plain real numerics.
  // Building x + y*1j through complex arithmetic can lose the sign bit of
  // signed zero in the imaginary part; preserve it by constructing the
  // complex value directly.
  if (!real_is_complex && !imag_is_complex)
  {
    if (type_utils::scalar_kind(real_arg.type()) != double_type2())
      real_arg = build_typecast(real_arg, double_type());
    if (type_utils::scalar_kind(imag_arg.type()) != double_type2())
      imag_arg = build_typecast(imag_arg, double_type());
    return make_complex(real_arg, imag_arg);
  }

  // Python semantics: complex(x, y) == x + y * 1j, including complex args.
  real_arg = promote_to_complex(real_arg);
  imag_arg = promote_to_complex(imag_arg);

  exprt a = complex_part(real_arg, "real");
  exprt b = complex_part(real_arg, "imag");
  exprt c = complex_part(imag_arg, "real");
  exprt d = complex_part(imag_arg, "imag");

  exprt real_part("ieee_sub", double_type());
  real_part.copy_to_operands(a, d);

  exprt imag_part("ieee_add", double_type());
  imag_part.copy_to_operands(b, c);

  return make_complex(real_part, imag_part);
}

namespace
{
bool is_int_like(const typet &t)
{
  const type2tc t2 = python_expr::scalar_probe_type(t);
  return is_bv_type(t2) || is_bool_type(t2);
}

// An int or float constant, compared exactly as CPython compares them.
struct numeric_constantt
{
  bool is_float = false;
  BigInt i;
  ieee_floatt f;
};

std::optional<numeric_constantt> numeric_constant_of(const exprt &e)
{
  expr2tc e2;
  migrate_expr(e, e2);
  if (expr2tc s = e2->simplify(); !is_nil_expr(s))
    e2 = s;
  numeric_constantt c;
  if (is_constant_int2t(e2))
    c.i = to_constant_int2t(e2).value;
  else if (is_constant_bool2t(e2))
    c.i = to_constant_bool2t(e2).value ? 1 : 0;
  else if (is_constant_floatbv2t(e2))
  {
    c.is_float = true;
    c.f = to_constant_floatbv2t(e2).value;
  }
  else
    return std::nullopt;
  return c;
}

// Sign of i - f for a float f that is not NaN.
int compare_int_float(const BigInt &i, const ieee_floatt &f)
{
  if (f.is_infinity())
    return f.get_sign() ? 1 : -1;
  const BigInt whole = f.to_integer();
  if (i != whole)
    return i < whole ? -1 : 1;
  // whole is f rounded toward zero, so any remainder has the sign of f.
  ieee_floatt w(f.spec);
  w.from_integer(whole);
  if (w == f)
    return 0;
  return f.get_sign() ? 1 : -1;
}

bool numeric_less(const numeric_constantt &a, const numeric_constantt &b)
{
  if (!a.is_float && !b.is_float)
    return a.i < b.i;
  if (a.is_float && b.is_float)
    return a.f < b.f;
  if ((a.is_float && a.f.is_NaN()) || (b.is_float && b.f.is_NaN()))
    return false;
  return a.is_float ? compare_int_float(b.i, a.f) > 0
                    : compare_int_float(a.i, b.f) < 0;
}

/// Whether every operand is a number, at least one an int and one a float.
bool mixes_int_and_float(const std::vector<exprt> &exprs)
{
  const auto is_float = [](const exprt &e) {
    return is_floatbv_type(python_expr::scalar_probe_type(e.type()));
  };
  const size_t floats = std::count_if(exprs.begin(), exprs.end(), is_float);
  const size_t ints =
    std::count_if(exprs.begin(), exprs.end(), [](const exprt &e) {
      return is_int_like(e.type());
    });
  return floats > 0 && ints > 0 && floats + ints == exprs.size();
}

// min()/max() return the selected argument itself, so over int and float
// arguments the result type depends on the values. Select it here when every
// argument is a constant; otherwise select_min_max promotes to float.
std::optional<exprt> select_mixed_int_float(
  const std::vector<exprt> &exprs,
  const std::string &func_name)
{
  if (!mixes_int_and_float(exprs))
    return std::nullopt;

  std::vector<numeric_constantt> values;
  for (const exprt &e : exprs)
  {
    std::optional<numeric_constantt> c = numeric_constant_of(e);
    if (!c)
      return std::nullopt;
    values.push_back(*c);
  }

  // CPython keeps the first of equal extremes: an argument replaces the
  // current one only if it compares strictly greater (max) or less (min).
  const bool is_max = func_name == "max";
  size_t best = 0;
  for (size_t k = 1; k < values.size(); ++k)
    if (
      is_max ? numeric_less(values[best], values[k])
             : numeric_less(values[k], values[best]))
      best = k;
  return exprs[best];
}

/// Whether casting @p e to @p type keeps its value. It may not only from an int
/// to a float, which holds every integer up to 2^(fraction + 1) in magnitude.
expr2tc survives_float_cast(const expr2tc &e, const type2tc &type)
{
  if (!is_bv_type(e) || !is_floatbv_type(type))
    return gen_true_expr();
  const unsigned significand = to_floatbv_type(type).fraction + 1;
  if (e->type->get_width() <= significand)
    return gen_true_expr();
  const BigInt limit = BigInt::power2(significand);
  const expr2tc below = lessthanequal2tc(e, from_integer(limit, e->type));
  if (is_unsignedbv_type(e))
    return below;
  return and2tc(lessthanequal2tc(from_integer(-limit, e->type), e), below);
}

typet common_min_max_type(
  const std::vector<exprt> &exprs,
  const std::string &func_name,
  const namespacet &ns)
{
  typet result_type = exprs[0].type();
  for (size_t i = 1; i < exprs.size(); ++i)
  {
    const typet &t = exprs[i].type();
    if (base_type_eq(result_type, t, ns))
      continue;
    const type2tc result_probe = python_expr::scalar_probe_type(result_type);
    const type2tc probe = python_expr::scalar_probe_type(t);
    if (is_floatbv_type(result_probe) && is_signedbv_type(probe))
      continue; // keep float
    else if (is_signedbv_type(result_probe) && is_floatbv_type(probe))
      result_type = t; // promote int -> float
    else if (is_bv_type(result_probe) && is_bv_type(probe))
      result_type =
        signedbv_typet(std::max(result_probe->get_width(), probe->get_width()));
    else
      throw std::runtime_error(
        func_name + "() arguments must be of comparable types: got " +
        result_type.pretty() + " and " + t.pretty());
  }
  return result_type;
}
} // namespace

exprt function_call_expr::bind_min_max_operand(const exprt &operand) const
{
  const locationt location = converter_.get_location_from_decl(call_);
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$min_max$", operand.type(), exprt());
  code_declt decl(build_symbol(tmp));
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt assign(build_symbol(tmp), operand);
  assign.location() = location;
  converter_.add_instruction(assign);
  return build_symbol(tmp);
}

/// The selection chain reads an operand in a comparison and again as the
/// result, so when one operand has a side effect, each non-constant operand is
/// evaluated once, left to right, into a temporary.
void function_call_expr::bind_min_max_operands(std::vector<exprt> &exprs) const
{
  if (
    !converter_.can_emit_operand_statement() ||
    std::none_of(exprs.begin(), exprs.end(), [](const exprt &e) {
      return has_side_effect(e);
    }))
    return;
  for (exprt &e : exprs)
    if (!e.is_constant())
      e = bind_min_max_operand(e);
}

exprt function_call_expr::handle_min_max(
  const std::string &func_name,
  irep_idt comparison_op) const
{
  const auto &args = call_["args"];

  if (args.empty())
    throw std::runtime_error(
      func_name + " expected at least 1 argument, got 0");

  if (args.size() == 1)
  {
    // Single iterable argument case: min(iterable) or max(iterable)
    exprt arg = converter_.get_expr(args[0]);
    const typet &arg_type = converter_.ns.follow(arg.type());

    if (arg_type.is_struct())
    {
      const struct_typet &struct_type = to_struct_type(arg_type);

      if (tuple_handler::is_tuple_type(arg_type))
      {
        // Handle tuple directly by building comparison chain
        const auto &components = struct_type.components();

        if (components.empty())
          throw std::runtime_error(func_name + "() arg is an empty sequence");
        refuse_skipped_ordering(struct_type);
        // Each element is read twice below, so the tuple is bound once.
        std::vector<exprt> tuple{arg};
        bind_min_max_operands(tuple);
        arg = tuple.front();

        std::vector<exprt> members;
        for (const auto &component : components)
          members.push_back(
            build_member(arg, component.get_name(), component.type()));
        if (mixes_int_and_float(members))
          return select_min_max(members, double_type(), comparison_op);

        // Start with first element: result = t.element_0
        exprt result =
          build_member(arg, components[0].get_name(), components[0].type());

        // Compare with remaining elements
        for (size_t i = 1; i < components.size(); ++i)
        {
          exprt elem =
            build_member(arg, components[i].get_name(), components[i].type());

          // result = (elem < result) ? elem : result  (> for max), built in
          // IREP2. Reconcile mixed-type components to their common arithmetic
          // type first so the wider candidate survives: the previous legacy
          // builder set the select's type to the *current* component's type
          // (ut), truncating a running double accumulator back to int
          // (min((3, 2.5)) wrongly became 2, not 2.5).
          // c_implicit_typecast_arithmetic is a no-op when the types already
          // match, so the same-type case stays byte-identical.
          exprt elem_r = elem;
          exprt result_r = result;
          if (elem_r.type() != result_r.type())
            c_implicit_typecast_arithmetic(elem_r, result_r, converter_.ns);
          if (elem_r.type() == result_r.type())
          {
            const type2tc rt2 = migrate_type(elem_r.type());
            expr2tc elem2;
            expr2tc result2;
            migrate_expr(elem_r, elem2);
            migrate_expr(result_r, result2);
            expr2tc cond = comparison_op == exprt::i_lt
                             ? lessthan2tc(elem2, result2)
                             : greaterthan2tc(elem2, result2);
            result = migrate_expr_back(if2tc(rt2, cond, elem2, result2));
          }
          else
          {
            // Differing non-arithmetic components (an invalid Python min/max,
            // a TypeError in CPython). Keep the legacy select rather than
            // tripping if2t's type-id assertion.
            exprt condition(comparison_op, type_handler_.get_typet("bool", 0));
            condition.copy_to_operands(elem, result);
            if_exprt update(condition, elem, result);
            update.type() = components[i].type();
            result = update;
          }
        }

        return result;
      }
    }
  }

  // N >= 2 direct arguments: min(a, b, c, ...) — build a comparison chain.
  // convert_argument keeps an earlier operand's value when a later one, such
  // as a walrus, rebinds what it reads (#13231).
  std::vector<exprt> exprs;
  exprs.reserve(args.size());
  for (const auto &arg : args)
    exprs.push_back(to_value_expr(
      converter_.convert_argument(call_, arg, exprs, exprs.size()),
      converter_.ns));

  // With a key= keyword the comparison is on key(x), not the operands
  // themselves, so non-numeric operands (e.g. max(s1, s2, key=len)) are
  // legitimate. Only key=len over str operands is applied here; any other key
  // is dropped, matching the pre-existing single-iterable fallback, but we
  // must not reject these calls outright: doing so aborts conversion of any
  // branch containing such a call even when that branch is unreachable.
  const nlohmann::json keywords =
    call_.value("keywords", nlohmann::json::array());
  const bool has_key_kwarg =
    std::ranges::any_of(keywords, [](const nlohmann::json &kw) {
      return kw.value("arg", "") == "key";
    });
  // Strs and tuples are selected by their own order.
  if (
    std::optional<exprt> selected = has_key_kwarg
                                      ? select_by_len_key(exprs, comparison_op)
                                      : select_by_order(exprs, comparison_op))
    return *selected;

  // The comparison chain below lowers to arithmetic </> over the operands,
  // which is only meaningful for numeric (and bool) values. Over lists it
  // builds a pointer comparison that the SMT backend rejects in
  // compute_pointer_offset (a crash) or that silently yields a wrong result.
  // Reject those cleanly and point at the single-iterable form.
  if (!has_key_kwarg)
    for (const exprt &e : exprs)
    {
      const type2tc probe =
        python_expr::scalar_probe_type(converter_.ns.follow(e.type()));
      if (!(is_bv_type(probe) || is_floatbv_type(probe) ||
            is_fixedbv_type(probe) || is_bool_type(probe)))
        throw std::runtime_error(
          func_name +
          "() with multiple non-numeric arguments is not supported; pass a "
          "single iterable instead, e.g. " +
          func_name + "([...])");
    }

  bind_min_max_operands(exprs);

  if (std::optional<exprt> selected = select_mixed_int_float(exprs, func_name))
    return *selected;

  const typet result_type =
    common_min_max_type(exprs, func_name, converter_.ns);

  refuse_int_lambda_min_max(exprs, result_type, comparison_op);

  return select_min_max(exprs, result_type, comparison_op);
}

exprt function_call_expr::select_min_max(
  const std::vector<exprt> &exprs,
  const typet &result_type,
  irep_idt comparison_op) const
{
  const bool is_min = comparison_op == exprt::i_lt;
  const type2tc type = migrate_type(result_type);
  // `best` is a float, so once it holds a rounded int a later comparison may be
  // wrong. No float lies strictly between an int and its nearest float, so the
  // operand selected then is again an int that `exact` refuses.
  expr2tc best;
  expr2tc exact;
  for (const exprt &e : exprs)
  {
    expr2tc operand;
    expr2tc value;
    migrate_expr(e, operand);
    migrate_expr(
      base_type_eq(e.type(), result_type, converter_.ns)
        ? e
        : build_typecast(e, result_type),
      value);
    const expr2tc survives = survives_float_cast(operand, type);
    if (is_nil_expr(best))
    {
      best = value;
      exact = survives;
      continue;
    }
    expr2tc better = python_converter::exact_int_float_relation(
      is_min ? "Lt" : "Gt", e, migrate_expr_back(best));
    if (is_nil_expr(better))
      better = is_min ? lessthan2tc(value, best) : greaterthan2tc(value, best);
    best = if2tc(type, better, value, best);
    exact = if2tc(get_bool_type(), better, survives, exact);
  }

  simplify(exact);
  if (is_true(exact) || converter_.in_type_probe())
    return migrate_expr_back(best);

  const std::string refusal =
    std::string("Unsupported: ") + (is_min ? "min" : "max") +
    "() of ints and floats selecting an int that a float may not hold";
  // An operand still unbound here would be evaluated again by the check.
  const exprt held = migrate_expr_back(exact);
  if (has_side_effect(held))
    throw std::runtime_error(refusal);
  const auto check = [&](const expr2tc &, const locationt &location) {
    code_assertt assertion{held};
    assertion.location() = location;
    assertion.location().user_provided(true);
    assertion.location().comment(refusal);
    converter_.add_instruction(assertion);
    converter_.add_instruction(code_assumet(held));
  };
  if (!converter_.can_emit_operand_statement())
    return converter_.guard_operand(
      migrate_expr_back(best), call_, "min_max", check);
  check(best, converter_.get_location_from_decl(call_));
  return migrate_expr_back(best);
}

std::vector<exprt>
function_call_expr::str_pointers(const std::vector<exprt> &exprs) const
{
  std::vector<exprt> strs;
  strs.reserve(exprs.size());
  for (const exprt &e : exprs)
  {
    strs.push_back(
      e.type().is_array()
        ? build_address_of(build_index(e, from_integer(0, size_type())))
        : e);
    const typet &type = strs.back().type();
    if (
      !type.is_pointer() || !type_utils::is_char_storage(type.subtype()) ||
      !base_type_eq(type, strs[0].type(), converter_.ns))
      return {};
  }
  return strs;
}

std::optional<exprt> function_call_expr::select_by_order(
  const std::vector<exprt> &exprs,
  irep_idt comparison_op) const
{
  if (!converter_.can_emit_operand_statement())
    return std::nullopt;
  const bool tuples = std::ranges::all_of(exprs, [&](const exprt &e) {
    return tuple_handler::is_tuple_type(converter_.ns.follow(e.type())) &&
           base_type_eq(e.type(), exprs[0].type(), converter_.ns);
  });
  std::vector<exprt> values = tuples ? exprs : str_pointers(exprs);
  if (values.empty())
    return std::nullopt;
  for (exprt &v : values)
    v = bind_min_max_operand(v);

  const std::string op = comparison_op == exprt::i_lt ? "Lt" : "Gt";
  exprt best = values[0];
  for (size_t i = 1; i < values.size(); ++i)
  {
    exprt lhs = values[i];
    exprt rhs = best;
    exprt better = tuples
                     ? converter_.handle_tuple_operations(op, lhs, rhs, call_)
                     : converter_.handle_string_comparison(op, lhs, rhs, call_);
    if (better.is_nil())
    {
      if (tuples)
        return std::nullopt;
      // The comparison left `strcmp(...)` and 0 in the operands.
      better = exprt(comparison_op, bool_type());
      better.copy_to_operands(lhs, rhs);
    }
    best = bind_min_max_operand(if_exprt(better, values[i], best));
  }
  return best;
}

/// The preprocessor packs min/max(a, b, key=len) into a list, but not when an
/// operand is a call, whose result type it cannot infer; such operands reach
/// here as str pointers. Each operand and its length are evaluated once into a
/// temporary, in CPython's order, and the first operand with the least or
/// greatest length wins. nullopt when the key is not the builtin len or an
/// operand is not a str pointer.
std::optional<exprt> function_call_expr::select_by_len_key(
  const std::vector<exprt> &exprs,
  irep_idt comparison_op) const
{
  const auto &keywords = call_["keywords"];
  const auto key = std::find_if(
    keywords.begin(), keywords.end(), [](const nlohmann::json &kw) {
      return kw.value("arg", "") == "key";
    });
  const nlohmann::json &key_fn = (*key)["value"];
  const bool is_builtin_len =
    key_fn.value("_type", "") == "Name" && key_fn.value("id", "") == "len" &&
    try_find_function(converter_.ast()["body"], "len").empty();
  const std::vector<exprt> strs = str_pointers(exprs);
  if (!is_builtin_len || !converter_.current_block || strs.empty())
    return std::nullopt;

  std::vector<exprt> values;
  std::vector<exprt> lengths;
  values.reserve(strs.size());
  lengths.reserve(strs.size());
  for (const exprt &e : strs)
    values.push_back(bind_min_max_operand(e));
  for (const exprt &v : values)
    lengths.push_back(bind_min_max_operand(
      converter_.get_string_handler().codepoint_length(v)));

  exprt best = values[0];
  exprt best_length = lengths[0];
  for (size_t i = 1; i < values.size(); ++i)
  {
    exprt better(comparison_op, bool_type());
    better.copy_to_operands(lengths[i], best_length);
    best = if_exprt(better, values[i], best);
    best_length = if_exprt(better, lengths[i], best_length);
  }
  return best;
}

void function_call_expr::refuse_int_lambda_min_max(
  std::vector<exprt> &exprs,
  const typet &result_type,
  irep_idt comparison_op) const
{
  if (
    !converter_.current_block || !converter_.is_lambda_result(call_) ||
    !is_floatbv_type(python_expr::scalar_probe_type(result_type)) ||
    std::none_of(exprs.begin(), exprs.end(), [](const exprt &e) {
      return is_int_like(e.type());
    }))
    return;
  // The selection is read twice, by the result and by the assertion, so each
  // operand is evaluated once into a temporary.
  for (exprt &e : exprs)
    if (!e.is_constant())
      e = bind_min_max_operand(e);

  // select_min_max's selection chain, tracking whether it selects a float.
  const type2tc rt2 = migrate_type(result_type);
  expr2tc best2 = build_typecast2(exprs[0], rt2);
  expr2tc returns_float2 = constant_bool2tc(
    is_floatbv_type(python_expr::scalar_probe_type(exprs[0].type())));
  for (size_t i = 1; i < exprs.size(); ++i)
  {
    const expr2tc e2 = build_typecast2(exprs[i], rt2);
    const expr2tc cond = comparison_op == exprt::i_lt
                           ? lessthan2tc(e2, best2)
                           : greaterthan2tc(e2, best2);
    best2 = if2tc(rt2, cond, e2, best2);
    returns_float2 = if2tc(
      get_bool_type(),
      cond,
      constant_bool2tc(
        is_floatbv_type(python_expr::scalar_probe_type(exprs[i].type()))),
      returns_float2);
  }
  converter_.refuse_int_lambda_result(
    migrate_expr_back(returns_float2),
    *converter_.current_block,
    converter_.get_location_from_decl(call_));
}

// Whether a print() `file=` target is a standard stream (None is stdout),
// whose output no program state can observe.
static bool is_std_stream(const nlohmann::json &target)
{
  if (target.value("_type", "") == "Constant")
    return target.contains("value") && target["value"].is_null();
  return target.value("_type", "") == "Attribute" &&
         target["value"].value("_type", "") == "Name" &&
         target["value"].value("id", "") == "sys" &&
         (target["attr"] == "stdout" || target["attr"] == "stderr");
}

exprt function_call_expr::handle_print() const
{
  // Output written to any other file (e.g. an io.StringIO) can be read back,
  // so dropping it could prove a program that fails.
  if (call_.contains("keywords"))
    for (const auto &kw : call_["keywords"])
      if (kw["arg"] == "file" && !is_std_stream(kw["value"]))
        throw std::runtime_error(
          "print() to a file other than sys.stdout or sys.stderr is not "
          "supported");

  // Materialize each argument as code so arithmetic checks and function-call
  // side effects are preserved even though print itself has no runtime output.
  const auto &args = call_["args"];
  for (const auto &arg_node : args)
  {
    exprt arg_expr = converter_.get_expr(arg_node);

    // print() writes str() of an instance, which runs its class's __str__
    // (#13733).
    exprt instance = arg_expr;
    converter_.convert_function_call_to_side_effect(instance);
    if (
      const exprt str_call = converter_.str_dunder_call(
        instance, converter_.get_location_from_decl(arg_node));
      str_call.is_not_nil())
      arg_expr = str_call;
    else
      converter_.run_element_reprs(arg_expr, arg_node);

    // get_expr() on a Call node returns a code_function_callt (statement-form
    // expression), not the call's return value. Emit it directly so the
    // callee's side effects reach the GOTO program; the print return value
    // would otherwise be discarded along with the call itself.
    if (arg_expr.is_code() && arg_expr.get("statement") == "function_call")
    {
      converter_.current_block->copy_to_operands(to_code(arg_expr));
      continue;
    }

    if (arg_expr.is_nil())
      throw std::runtime_error(
        "Failed to convert print() argument to expression");

    // Trivial values have no side effects or checks to materialize.
    if (arg_expr.is_constant() || arg_expr.id() == "symbol")
      continue;

    codet arg_code = converter_.convert_expression_to_code(arg_expr);
    converter_.current_block->copy_to_operands(arg_code);
  }

  // print() has no meaningful return value.
  return nil_exprt();
}

exprt function_call_expr::compute_element_truthiness(const exprt &element) const
{
  // V.3: build the scalar truthiness predicate in IREP2.
  if (type_utils::is_none_type(element.type()))
    return migrate_expr_back(gen_false_expr());

  const type2tc probe = python_expr::scalar_probe_type(element.type());
  if (is_bool_type(probe))
    return element;

  if (
    is_bv_type(probe) || is_floatbv_type(probe) || element.type().is_pointer())
  {
    // element != 0
    expr2tc el2;
    migrate_expr(element, el2);
    return migrate_expr_back(not2tc(equality2tc(el2, gen_zero(el2->type))));
  }

  if (is_complex_type(element.type()))
    return complex_to_bool_expr(element);

  // For other types, assume truthy (conservative)
  return migrate_expr_back(gen_true_expr());
}

exprt function_call_expr::handle_any_all(ReduceOp op, const char *name)
{
  const std::string prefix = std::string(name) + "()";

  const auto keywords =
    call_.contains("keywords") ? call_["keywords"] : nlohmann::json::array();
  if (!keywords.empty())
    throw std::runtime_error(prefix + " takes no keyword arguments");

  const auto &args = call_["args"];

  if (args.empty())
    throw std::runtime_error(prefix + " expected at least 1 argument, got 0");

  if (args.size() > 1)
    throw std::runtime_error(
      prefix + " takes at most 1 argument, got " + std::to_string(args.size()));

  const auto &arg = args[0];
  const std::string &arg_type = arg["_type"];

  if (arg_type == "List" || arg_type == "Tuple" || arg_type == "Set")
    return reduce_iterable_literal_truthiness(arg, op);

  // Non-literal argument: forward to the Python operational model only
  // when the value is actually a list/set (pointer to PyListObj). Tuple
  // values are evaluated by combining the truthiness of each struct
  // member; anything else gets a clear error rather than being silently
  // passed to __ESBMC_list_size, which would dereference a non-list
  // pointer (issue #4295).
  exprt arg_expr = converter_.get_expr(arg);
  if (converter_.get_tuple_handler().is_tuple_type(arg_expr.type()))
    return reduce_tuple_expr_truthiness(arg_expr, op);

  // Sets share the PyListObject* representation, so the list-backed model
  // handles set variables transparently.
  if (type_handler::is_list_type(arg_expr.type()))
    return handle_general_function_call();

  throw std::runtime_error(
    prefix +
    " currently only supports list/tuple/set literals or list, set, or "
    "tuple variables");
}

exprt function_call_expr::handle_any()
{
  if (std::optional<exprt> reduced = try_reduce_numpy_descriptor_method())
    return *reduced;

  if (call_["func"]["_type"] == "Attribute")
    return handle_general_function_call();

  return handle_any_all(ReduceOp::Any, "any");
}

exprt function_call_expr::handle_all()
{
  if (std::optional<exprt> reduced = try_reduce_numpy_descriptor_method())
    return *reduced;

  if (call_["func"]["_type"] == "Attribute")
    return handle_general_function_call();

  return handle_any_all(ReduceOp::All, "all");
}

exprt function_call_expr::reduce_iterable_literal_truthiness(
  const nlohmann::json &iterable_arg,
  ReduceOp op) const
{
  const auto &elts = iterable_arg["elts"];

  if (elts.empty())
    // V.3: empty reduction -> all()=True, any()=False (built in IREP2).
    return migrate_expr_back(
      op == ReduceOp::All ? gen_true_expr() : gen_false_expr());

  std::optional<exprt> result;
  for (const auto &elt : elts)
  {
    exprt is_truthy = is_empty_literal(elt)
                        ? migrate_expr_back(gen_false_expr()) // V.3
                        : compute_element_truthiness(converter_.get_expr(elt));
    result = result ? combine_truthiness(std::move(*result), is_truthy, op)
                    : is_truthy;
  }
  return *result;
}

exprt function_call_expr::reduce_tuple_expr_truthiness(
  const exprt &tuple_expr,
  ReduceOp op) const
{
  const struct_typet &tuple_type = to_struct_type(tuple_expr.type());
  const auto &components = tuple_type.components();

  if (components.empty())
    // V.3: empty reduction -> all()=True, any()=False (built in IREP2).
    return migrate_expr_back(
      op == ReduceOp::All ? gen_true_expr() : gen_false_expr());

  std::optional<exprt> result;
  for (const auto &component : components)
  {
    exprt member =
      build_member(tuple_expr, component.get_name(), component.type());
    exprt is_truthy = compute_element_truthiness(member);
    result = result ? combine_truthiness(std::move(*result), is_truthy, op)
                    : is_truthy;
  }
  return *result;
}

exprt function_call_expr::handle_math_comb() const
{
  const auto &args = call_["args"];

  if (args.size() != 2)
    throw std::runtime_error("comb() takes exactly 2 arguments");

  // Get the argument expressions
  exprt n_expr = converter_.get_expr(args[0]);
  exprt k_expr = converter_.get_expr(args[1]);

  // Type checking: both arguments must be integers
  const type2tc n_type = migrate_type(n_expr.type());
  const type2tc k_type = migrate_type(k_expr.type());
  if (!is_signedbv_type(n_type) && !is_unsignedbv_type(n_type))
  {
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError",
      "'" + type_handler_.type_to_string(n_expr.type()) +
        "' object cannot be interpreted as an integer");
  }

  if (!is_signedbv_type(k_type) && !is_unsignedbv_type(k_type))
  {
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError",
      "'" + type_handler_.type_to_string(k_expr.type()) +
        "' object cannot be interpreted as an integer");
  }

  // Find the actual comb implementation function
  const symbolt *comb_func = converter_.find_symbol(function_id_.to_string());

  if (!comb_func)
    throw std::runtime_error("comb() implementation not found");

  // Build the function call
  locationt location = converter_.get_location_from_decl(call_);
  code_function_callt call;
  call.location() = std::move(location);
  call.function() = build_symbol(*comb_func);
  call.type() = int_type();
  call.arguments().push_back(n_expr);
  call.arguments().push_back(k_expr);

  return call;
}
