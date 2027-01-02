#include <python-frontend/model_path.h>
#include <python-frontend/converter/converter_internal.h>
#include <optional>
#include <limits>
#include <python-frontend/math/convert_float_literal.h>
#include <python-frontend/function_call/builder.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_annotation/python_annotation.h>
#include <python-frontend/consteval/python_consteval.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python-dict/python_dict_handler.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/math/python_int_overflow.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/math/python_math.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/dynamic_type/dynamic_type_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/base/encoding.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/expr/string_constant.h>

using namespace json_utils;

using python_frontend::contains_cpp_throw;

static exprt build_shape_tuple_expr(
  python_converter &converter,
  const std::vector<exprt> &dims)
{
  std::vector<typet> element_types(dims.size(), int_type());
  struct_typet tuple_type =
    converter.get_tuple_handler().create_tuple_struct_type(element_types);
  return python_expr::build_struct(tuple_type, dims);
}

static exprt build_shape_size_expr(const std::vector<exprt> &dims)
{
  exprt total = from_integer(1, int_type());
  for (const exprt &dim : dims)
    total = python_expr::build_mul(total, dim, int_type());
  return total;
}

static std::vector<exprt> build_dim_exprs(const std::vector<int> &dims)
{
  std::vector<exprt> dim_exprs;
  dim_exprs.reserve(dims.size());
  for (int dim : dims)
    dim_exprs.push_back(from_integer(dim, int_type()));
  return dim_exprs;
}

static exprt build_runtime_list_len_expr(
  contextt &symbol_table,
  const exprt &list_expr,
  const std::string &diagnostic)
{
  const symbolt *size_func = symbol_table.find_symbol("c:@F@__ESBMC_list_size");
  if (!size_func)
    throw std::runtime_error(diagnostic);

  expr2tc base2;
  migrate_expr(list_expr, base2);
  if (!is_pointer_type(base2->type))
    base2 = address_of2tc(base2->type, base2);
  expr2tc size_call = side_effect_function_call2tc(
    size_type2(), symbol_expr2tc(*size_func), {base2});
  return migrate_expr_back(typecast2tc(int_type2(), size_call));
}

/// Whether @p type is the list model behind at most two pointers.
static bool is_python_list_model_type(const typet &type)
{
  return type_handler::is_list_model(type) ||
         (type.is_pointer() && type_handler::is_list_model(type.subtype()));
}

static nlohmann::json normalize_bool_index_node(const nlohmann::json &node)
{
  if (
    node.contains("_type") && node["_type"] == "Constant" &&
    node.contains("value") && node["value"].is_boolean())
  {
    nlohmann::json converted = node;
    converted["value"] = node["value"].get<bool>() ? 1 : 0;
    return converted;
  }
  return node;
}

static void throw_numpy_multidim_index_error(
  python_converter &converter,
  const nlohmann::json &element)
{
  std::ostringstream msg;
  msg << "TypeError: multi-dimensional indexing (a[i, j, ...]) is not "
         "supported; numpy arrays are modelled as 1D lists";
  const locationt loc = converter.get_location_from_decl(element);
  if (!loc.is_nil())
    msg << " at " << loc.get_file() << ":" << loc.get_line();
  throw std::runtime_error(msg.str());
}

// A str value is stored in a member as `char*`, as python_class_builder types
// string members; the annotation type (char or a sized char array) would not
// match the literal assigned to it (#8383).
static typet stored_member_type(const typet &value_type)
{
  if (
    type_utils::is_string_type(value_type) ||
    type_utils::is_char_type(value_type))
    return gen_pointer_type(char_type());
  return value_type;
}

static const type2tc &pointee_or_self(const type2tc &type, bool is_pointer)
{
  return is_pointer ? to_pointer_type(type).subtype : type;
}

static void throw_numpy_too_many_indices_error(
  python_converter &converter,
  const nlohmann::json &element,
  std::size_t num_indices)
{
  std::ostringstream msg;
  msg << "IndexError: too many indices for array: array has fewer "
         "dimensions than the "
      << num_indices << " indices given";
  const locationt loc = converter.get_location_from_decl(element);
  if (!loc.is_nil())
    msg << " at " << loc.get_file() << ":" << loc.get_line();
  throw std::runtime_error(msg.str());
}

class get_expr_depth_guard
{
public:
  explicit get_expr_depth_guard(python_converter &converter)
    : converter(converter)
  {
    constexpr std::size_t kMaxGetExprDepth = 512;
    if (++converter.get_expr_depth_ > kMaxGetExprDepth)
    {
      --converter.get_expr_depth_;
      throw std::runtime_error(
        "TypeError: Python expression nesting exceeded recursion limit of " +
        std::to_string(kMaxGetExprDepth));
    }
  }

  ~get_expr_depth_guard()
  {
    --converter.get_expr_depth_;
  }

private:
  python_converter &converter;
};

static ExpressionType get_expression_type(const nlohmann::json &element)
{
  // Return UNKNOWN if the expected "_type" field is missing
  if (!element.contains("_type"))
    return ExpressionType::UNKNOWN;

  // Map of Python AST "_type" strings to internal expression categories
  static const std::unordered_map<std::string, ExpressionType> type_map = {
    {"UnaryOp", ExpressionType::UNARY_OPERATION},
    {"BinOp", ExpressionType::BINARY_OPERATION},
    {"Compare",
     ExpressionType::BINARY_OPERATION}, // Comparison treated as binary op
    {"BoolOp", ExpressionType::LOGICAL_OPERATION},
    {"Constant", ExpressionType::LITERAL},
    {"Name", ExpressionType::VARIABLE_REF},
    {"Attribute",
     ExpressionType::VARIABLE_REF}, // Both treated as variable references
    {"Call", ExpressionType::FUNC_CALL},
    {"IfExp", ExpressionType::IF_EXPR},
    {"Subscript", ExpressionType::SUBSCRIPT},
    {"List", ExpressionType::LIST},
    {"Set", ExpressionType::LIST},
    {"GeneratorExp", ExpressionType::LIST},
    {"Lambda", ExpressionType::FUNC_CALL},
    {"JoinedStr", ExpressionType::FSTRING},
    {"Tuple", ExpressionType::TUPLE},
    {"Slice", ExpressionType::SLICE},
    {"Dict", ExpressionType::LITERAL},
    {"DictComp", ExpressionType::LITERAL}};

  const auto &type = element["_type"];
  auto it = type_map.find(type);
  if (it != type_map.end())
    return it->second;

  // If the type is not recognized, return UNKNOWN
  return ExpressionType::UNKNOWN;
}

exprt python_converter::make_char_array_expr(
  const std::vector<unsigned char> &string_literal,
  const typet &t)
{
  exprt expr = gen_zero(t);
  const typet &char_type = t.subtype();

  for (size_t i = 0; i < string_literal.size(); ++i)
  {
    uint8_t ch = string_literal[i];
    exprt char_value = constant_exprt(
      integer2binary(BigInt(ch), bv_width(char_type)),
      integer2string(BigInt(ch)),
      char_type);
    expr.operands().at(i) = char_value;
  }

  return expr;
}

exprt python_converter::make_class_object(const std::string &name)
{
  std::vector<unsigned char> chars(name.begin(), name.end());
  chars.push_back('\0');
  exprt expr = make_char_array_expr(
    chars, type_handler_.build_array(char_type(), chars.size()));
  expr.set("value", name);
  return expr;
}

ExpressionType
python_converter::expression_type(const nlohmann::json &element) const
{
  if (
    element.is_object() && element.value("_type", "") == "Attribute" &&
    element.value("attr", "") == "__mro__" &&
    element["value"].value("_type", "") == "Name")
  {
    const std::string &name = element["value"]["id"];
    if (is_class(name, *ast_json) && class_mro(name))
      return ExpressionType::CLASS_MRO;
  }
  return get_expression_type(element);
}

exprt python_converter::class_mro_tuple(const nlohmann::json &element)
{
  const auto mro = class_mro(element["value"]["id"]);

  // Build the tuple as the literal `(Cls, ..., object)` would be, so it
  // compares equal to one written in the source.
  nlohmann::json tuple = element;
  tuple["_type"] = "Tuple";
  tuple["elts"] = nlohmann::json::array();
  nlohmann::json name = element["value"];
  for (const std::string &cls : *mro)
  {
    name["id"] = cls;
    tuple["elts"].push_back(name);
  }
  name["id"] = "object";
  tuple["elts"].push_back(name);
  return get_expr(tuple);
}

/// Convert Python AST literal to expression.
/// Handles integers, booleans, floats, chars, strings, and byte literals.
/// Example: {"_type": "Constant", "value": 42} -> integer constant expr
/// The double @p node carries for @p key. A non-finite literal has no JSON
/// number form, so the parser nulls it and records the spelling under
/// "<key>_nonfinite" (#7545).
static double nonfinite_aware_double(
  const nlohmann::json &node,
  const std::string &key,
  double fallback)
{
  const auto tag = node.find(key + "_nonfinite");
  if (tag == node.end())
    return node.value(key, fallback);
  return nonfinite_float_from_spelling(tag->get<std::string>())->to_double();
}

/// The complex constant @p annotated_node denotes, or empty when it is not one.
/// @p element is the outer node, which is a UnaryOp when the literal is signed.
static std::optional<exprt> get_complex_literal(
  const nlohmann::json &element,
  const nlohmann::json &annotated_node)
{
  if (
    !annotated_node.contains("esbmc_type_annotation") ||
    annotated_node["esbmc_type_annotation"] != "complex")
    return std::nullopt;

  double real = nonfinite_aware_double(annotated_node, "real_value", 0.0);
  double imag = nonfinite_aware_double(annotated_node, "imag_value", 0.0);

  // UnaryOp(USub, Constant(complex)) must preserve the sign.
  if (
    element.contains("_type") && element["_type"] == "UnaryOp" &&
    element.contains("op") && element["op"].contains("_type") &&
    element["op"]["_type"] == "USub")
  {
    real = -real;
    imag = -imag;
  }

  return make_complex(
    from_double(real, double_type()), from_double(imag, double_type()));
}

exprt python_converter::get_literal(const nlohmann::json &element)
{
  const auto &annotated_node =
    (element["_type"] == "UnaryOp") ? element["operand"] : element;

  // Complex constants are checked before generic string handling because they
  // may carry a string-like "value" in the serialized AST.
  if (const auto complex_literal = get_complex_literal(element, annotated_node))
    return *complex_literal;

  // Determine the source of the literal's value.
  const auto &value = (element["_type"] == "UnaryOp")
                        ? element["operand"]["value"]
                        : element["value"];

  // Bignum literal tagged by parser.py (issue #4642). Checked before the null
  // branch below because parser.py replaces tagged literals' `value` with null
  // so direct readers (consteval, funcall pre-scan, f-strings) bail via their
  // `is_number_integer()` guard instead of silently folding bignum to 0. Until
  // arbitrary-precision int lands in the irep2 type system, reject the literal
  // explicitly rather than letting nlohmann::json silently truncate values
  // above uint64 to double or letting from_integer wrap values in [2^63, 2^64)
  // into negative int64. UnaryOp(USub, Constant(_bigint=...)) is dispatched
  // through convert_unop → get_expr(operand) → get_literal(operand), so the
  // trap fires from the recursive Constant entry and needs no special case.
  if (element.contains("_bigint"))
  {
    const std::string &digits = element["_bigint"].get<std::string>();
    // A tagged literal never fits 64 bits, so this only fires under --ir,
    // whose wide int type the SMT layer encodes as an unbounded Int.
    const BigInt value = string2integer(digits);
    if (
      python_math::fits_in_width(value, type_handler::python_int_width(), true))
      return from_integer(value, type_handler::python_int_typet());
    throw python_int_overflow_excp(
      "Python int overflow: literal " + digits +
      " does not fit in 64-bit int. ESBMC approximates Python int as a "
      "fixed-width bitvector; arbitrary-precision int support is tracked in "
      "issue #4642.");
  }

  // A non-finite float literal reaches here with a nulled value and a tag
  // naming the spelling (#7545).
  if (element.contains("value_nonfinite"))
    return nonfinite_float_from_spelling(
             element["value_nonfinite"].get<std::string>())
      ->to_expr();

  // Handle None literals (null values)
  if (value.is_null())
  {
    // Create a null pointer expression to represent NoneType
    constant_exprt null_expr(none_type());
    null_expr.set_value("NULL");
    return null_expr;
  }

  // Handle integer literals (int)
  if (value.is_number_integer())
    return from_integer(value.get<long long>(), long_long_int_type());

  // Handle boolean literals (True/False)
  // V.3: build the bool constant in IREP2, back-migrated for the legacy seam.
  if (value.is_boolean())
    return migrate_expr_back(
      value.get<bool>() ? gen_true_expr() : gen_false_expr());

  // Handle floating-point literals (float)
  if (value.is_number_float())
  {
    exprt expr;
    convert_float_literal(
      value.dump(), expr); // `value.dump()` converts it to string
    return expr;
  }

  if (!value.is_string())
    return exprt(); // Not a string, no handling

  const std::string &str_val = value.get<std::string>();

  // Handle string or byte literals
  typet t = current_element_type;
  std::vector<uint8_t> string_literal;

  if (is_bytes_literal(element))
  {
    std::vector<uint8_t> bytes;
    if (element.contains("encoded_bytes"))
      bytes = base64_decode(element["encoded_bytes"].get<std::string>());
    else
      bytes.assign(str_val.begin(), str_val.end());

    return string_builder_->build_raw_byte_array(bytes);
  }
  else
  {
    // Strings are null-terminated
    return string_builder_->build_string_literal(str_val);
  }

  return make_char_array_expr(string_literal, t);
}

// Detect bytes literals
bool python_converter::is_bytes_literal(const nlohmann::json &element)
{
  // Check if element has encoded_bytes field (explicit bytes)
  if (element.contains("encoded_bytes"))
    return true;

  // Check if element has bytes type annotation
  if (
    element.contains("annotation") && element["annotation"].contains("id") &&
    element["annotation"]["id"] == "bytes")
    return true;

  // Check if element has a parent context indicating bytes
  if (element.contains("kind") && element["kind"] == "bytes")
    return true;

  // Check if this is part of a bytes assignment/initialization
  if (current_element_type.id() == "bytes")
    return true;

  // Check if this is an array of uint8 (bytes representation)
  if (current_element_type.id() == "array")
  {
    const type2tc probe =
      python_expr::scalar_probe_type(current_element_type.subtype());
    if (is_unsignedbv_type(probe) && probe->get_width() == 8)
      return true;
  }

  return false;
}

exprt python_converter::get_lambda_expr(
  const nlohmann::json &element,
  const std::vector<std::optional<typet>> &argument_types)
{
  // The body is converted while the enclosing block is current, so nothing it
  // emits may be planted there; its ZeroDivisionError guards stay in the body.
  bool saved = converting_lambda_body_;
  converting_lambda_body_ = true;
  exprt result = lambda_handler_->get_lambda_expr(element, argument_types);
  converting_lambda_body_ = saved;
  return result;
}

exprt python_converter::get_lambda_body_expr(
  const nlohmann::json &body,
  code_blockt &block)
{
  code_blockt *saved_block = current_block;
  const bool saved_lambda = converting_lambda_body_;
  const bool saved_lazy = in_lazy_operand_;
  const bool saved_own_block = in_operand_effects_block_;
  const unsigned saved_conditional = conditional_expr_depth_;
  const nlohmann::json *saved_result = lambda_result_;
  current_block = &block;
  lambda_result_ = &body;
  converting_lambda_body_ = false;
  in_lazy_operand_ = false;
  in_operand_effects_block_ = false;
  conditional_expr_depth_ = 0;
  exprt result = get_expr(body);
  // goto_convert does not lower a call that is a return's operand.
  if (result.is_function_call() && !result.type().is_empty())
  {
    code_function_callt call = to_code_function_call(to_code(result));
    symbolt &tmp =
      create_tmp_symbol(body, "$lambda_call$", call.type(), exprt());
    code_declt decl(symbol_expr(tmp));
    decl.location() = get_location_from_decl(body);
    block.copy_to_operands(decl);
    call.lhs() = symbol_expr(tmp);
    block.copy_to_operands(call);
    result = symbol_expr(tmp);
  }
  current_block = saved_block;
  lambda_result_ = saved_result;
  converting_lambda_body_ = saved_lambda;
  in_lazy_operand_ = saved_lazy;
  in_operand_effects_block_ = saved_own_block;
  conditional_expr_depth_ = saved_conditional;
  return result;
}

void python_converter::refuse_int_lambda_result(
  const exprt &returns_float,
  code_blockt &block,
  const locationt &location) const
{
  code_assertt check{returns_float};
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: a lambda returning an int where it may also return a "
    "float");
  block.copy_to_operands(check);
}

exprt python_converter::get_named_expr(const nlohmann::json &element)
{
  // PEP 572 walrus `(target := value)`: assign value to target, then evaluate
  // to the assigned value. Lower to a plain assignment emitted into the current
  // block and read the target back, so the existing assignment machinery
  // (symbol creation, type inference, flow tracking) is reused unchanged.
  const nlohmann::json &target = element["target"];

  // No block to emit into (e.g. a type-inference pre-pass): evaluate the value
  // without binding rather than dropping a half-formed declaration.
  if (!current_block)
    return get_expr(element["value"]);

  nlohmann::json assign = nlohmann::json::object();
  assign["_type"] = "Assign";
  assign["targets"] = nlohmann::json::array({target});
  assign["value"] = element["value"];
  copy_location_fields_from_decl(element, assign);

  // get_var_assign mutates converter state (current_lhs, is_converting_rhs,
  // is_converting_lhs, current_element_type); save/restore so the enclosing
  // expression conversion is unaffected. flow_class_map_ is intentionally
  // persistent (flow tracking) and left as get_var_assign updates it.
  exprt *saved_lhs = current_lhs;
  bool saved_rhs = is_converting_rhs;
  bool saved_lhs_flag = is_converting_lhs;
  const nlohmann::json *saved_store_target = lhs_store_target_;
  typet saved_elem_type = current_element_type;
  get_var_assign(assign, *current_block);
  current_lhs = saved_lhs;
  is_converting_rhs = saved_rhs;
  is_converting_lhs = saved_lhs_flag;
  lhs_store_target_ = saved_store_target;
  current_element_type = std::move(saved_elem_type);

  // The assignment declares nothing; declare_walrus_locals declares a target
  // local to a function, so each call has its own (#12986).
  exprt bound = get_expr(target);
  if (bound.is_symbol())
    walrus_locals_.insert(bound.identifier().as_string());
  return bound;
}
/// Whether an attribute access reads off the value \p node produces: an
/// expression, or a name read through that is bound to an Optional struct, as
/// `v = d.get(k)` binds. Each converts to an object that
/// resolve_member_on_base can look a member up on.
bool python_converter::is_attribute_base_expression(const nlohmann::json &node)
{
  const std::string type = node.value("_type", "");
  if (
    type == "Subscript" || type == "Call" || type == "BinOp" ||
    type == "UnaryOp")
    return true;
  if (type != "Name" || is_converting_lhs)
    return false;
  symbol_id sid = create_symbol_id();
  sid.set_object(node["id"].get<std::string>());
  const symbolt *symbol = find_symbol(sid.to_string());
  return symbol && type_utils::is_optional_struct(symbol->get_type());
}

/// The symbol `__ESBMC_return_value` names inside an `__ESBMC_ensures` clause,
/// or null when the name is something else or the enclosing function returns
/// nothing. The contracts pass rewrites it to the real return value, so the
/// frontend only has to give it the enclosing function's return type for the
/// clause to type-check.
symbolt *python_converter::contract_return_value_symbol(
  const std::string &var_name,
  const nlohmann::json &element)
{
  if (var_name != "__ESBMC_return_value" || current_func_name_.empty())
    return nullptr;

  symbol_id ret_sid = create_symbol_id();
  symbolt *func_symbol = find_symbol(ret_sid.to_string());
  // A None-returning function has no value to name, and an empty-typed symbol
  // crashes the encoder rather than failing here.
  const typet ret_type =
    func_symbol && is_code_type(migrate_symbol_type(*func_symbol))
      ? to_code_type(func_symbol->get_type()).return_type()
      : typet();
  if (type_utils::returns_no_value(ret_type))
    return nullptr;

  ret_sid.set_object(var_name);
  symbolt ret_symbol = create_symbol(
    current_python_file,
    var_name,
    ret_sid.to_string(),
    get_location_from_decl(element),
    ret_type);
  ret_symbol.lvalue = true;
  ret_symbol.file_local = true;
  return add_symbol_and_get_ptr(ret_symbol);
}

/// A bare name a function does not bind: its class scope when the function
/// is a class body statement, otherwise the module. A class body is not an
/// enclosing scope for its methods, so a method never sees a class attribute
/// by its bare name (#8196).
symbolt *python_converter::find_enclosing_scope_symbol(symbol_id sid) const
{
  if (
    sid.get_class().empty() || sid.get_function().empty() ||
    converting_defaults_)
  {
    sid.set_function("");
    if (symbolt *symbol = find_symbol(sid.to_string()))
      return symbol;
  }
  return find_symbol(sid.global_to_string());
}

/// The name \p stmt binds, if it is a def or an assignment to one name;
/// otherwise empty.
static std::string module_binding_name(const nlohmann::json &stmt)
{
  const std::string kind = stmt.value("_type", "");
  if (kind == "FunctionDef")
    return stmt["name"].get<std::string>();
  if (kind == "AnnAssign")
    return stmt["target"].value("id", "");
  if (kind == "Assign" && stmt["targets"].size() == 1)
    return stmt["targets"][0].value("id", "");
  return "";
}

/// The statements binding \p name in \p body or in a block nested in it at
/// module scope (an if, loop or try), in source order.
static void collect_module_bindings(
  const nlohmann::json &body,
  const std::string &name,
  std::vector<const nlohmann::json *> &found)
{
  for (const auto &stmt : body)
  {
    if (module_binding_name(stmt) == name)
    {
      found.push_back(&stmt);
      continue;
    }
    const std::string kind = stmt.value("_type", "");
    if (
      kind == "FunctionDef" || kind == "AsyncFunctionDef" || kind == "ClassDef")
      continue;
    for (const char *field : {"body", "orelse", "finalbody", "handlers"})
      if (stmt.contains(field) && stmt[field].is_array())
        collect_module_bindings(stmt[field], name, found);
  }
}

/// Whether \p value is a constant that leaves a global of annotated type
/// \p type that type when added to it.
static bool
constant_keeps_type(const nlohmann::json &value, const std::string &type)
{
  if (value["_type"] != "Constant")
    return false;
  const nlohmann::json &constant = value["value"];
  return (type == "int" && constant.is_number_integer()) ||
         (type == "float" && constant.is_number()) ||
         (type == "str" && constant.is_string());
}

/// Whether an operand, a name or a call, has a given annotated type.
using operand_type_test =
  std::function<bool(const nlohmann::json &, const std::string &)>;

/// Whether \p aug adds to a global of annotated type \p type a constant, or
/// a name or call \p has_type gives that type, that leaves it that type.
static bool keeps_type(
  const nlohmann::json &aug,
  const std::string &type,
  const operand_type_test &has_type)
{
  const nlohmann::json &value = aug["value"];
  if (aug["op"].value("_type", "") == "Div")
    return false;
  return value["_type"] == "Name" || value["_type"] == "Call"
           ? has_type(value, type)
           : constant_keeps_type(value, type);
}

/// The augmented assignments to \p name under \p node that keep it \p type.
static std::size_t count_type_keeping_aug_assigns(
  const nlohmann::json &node,
  const std::string &name,
  const std::string &type,
  const operand_type_test &has_type)
{
  std::size_t n = node.is_object() && node.value("_type", "") == "AugAssign" &&
                  node["target"].value("id", "") == name &&
                  keeps_type(node, type, has_type);
  for (const auto &child : node)
    if (child.is_structured())
      n += count_type_keeping_aug_assigns(child, name, type, has_type);
  return n;
}

/// The first module-scope statement binding \p name when the module's
/// bindings of the name are that one, or module-scope annotated assignments
/// all giving it one annotation; else nullptr. Any other binding (a local, a
/// def bound twice) leaves the name's type at a read depending on which
/// binding ran. An augmented assignment that keeps the binding's type does not
/// count: it reads the name first, so it raises unless a binding has run.
/// \p count receives the number of bindings.
static const nlohmann::json *sole_module_binding(
  const nlohmann::json &module,
  const std::string &name,
  const operand_type_test &has_type,
  std::size_t *count = nullptr)
{
  std::vector<const nlohmann::json *> bindings;
  collect_module_bindings(module["body"], name, bindings);
  if (bindings.empty())
    return nullptr;
  const nlohmann::json &first = *bindings.front();
  const std::string type =
    first.contains("annotation") ? first["annotation"].value("id", "") : "";
  if (
    json_utils::count_name_bindings(module, name) -
      count_type_keeping_aug_assigns(module, name, type, has_type) !=
    bindings.size())
    return nullptr;
  if (
    bindings.size() > 1 &&
    !std::all_of(bindings.begin(), bindings.end(), [&](const auto *binding) {
      return binding->value("_type", "") == "AnnAssign" &&
             json_utils::ast_equal_ignoring_location(
               (*binding)["annotation"], first["annotation"]);
    }))
    return nullptr;
  if (count)
    *count = bindings.size();
  return &first;
}

/// Whether \p operand is a module global already bound with annotated type
/// \p type, or a call to a module function already defined to return it, or
/// through a module global holding such functions.
bool python_converter::operand_has_type(
  const nlohmann::json &operand,
  const std::string &type) const
{
  const bool is_call = operand["_type"] == "Call";
  const std::string id = (is_call ? operand["func"] : operand).value("id", "");
  symbol_id sid(current_python_file, "", is_call ? id : "");
  const symbolt *symbol =
    is_call ? symbol_table_.find_symbol(sid.to_string()) : nullptr;
  if (!symbol)
  {
    sid.set_function("");
    sid.set_object(id);
    symbol = symbol_table_.find_symbol(sid.to_string());
  }
  if (!symbol)
    return false;
  const typet &expected = type_handler_.get_typet(type);
  if (!is_call)
    return symbol->get_type() == expected;
  typet callee = symbol->get_type();
  if (callee.is_pointer())
    callee = callee.subtype();
  return callee.is_code() && to_code_type(callee).return_type() == expected;
}

/// The module global \p sid names for a read in an enclosing scope. Code
/// converted before the module binds the global, as a function body is, finds
/// no symbol yet (#8369). Python resolves the name when the read runs, so
/// register the global from its binding and let a flag tell the read whether
/// that binding has run yet.
symbolt *python_converter::find_global_symbol(const symbol_id &sid)
{
  if (symbolt *symbol = find_enclosing_scope_symbol(sid))
    return symbol;
  std::size_t bindings = 0;
  const nlohmann::json *binding = sole_module_binding(
    *ast_json,
    sid.get_object(),
    [this](const nlohmann::json &operand, const std::string &type) {
      return operand_has_type(operand, type);
    },
    &bindings);
  if (!binding)
    return nullptr;
  if (binding->value("_type", "") == "Assign")
    return forward_function_global(sid.get_object(), *binding);
  if (binding->value("_type", "") != "AnnAssign")
    return nullptr;
  nlohmann::json annotated = *binding;
  annotated.erase("_inferred_annotation");
  preregister_global_variables(nlohmann::json::array({annotated}));
  symbol_id global(current_python_file, "", "");
  global.set_object(sid.get_object());
  symbolt *symbol = symbol_table_.find_symbol(global.to_string());
  if (symbol)
    track_unbound_global(
      global.to_string(), *binding, symbol->get_type(), bindings);
  return symbol;
}

/// The first statement binding \p name alone in \p body, an annotated or a
/// plain assignment, outside nested scopes.
static const nlohmann::json *
first_binding(const nlohmann::json &body, const std::string &name)
{
  const auto binds = [&name](const nlohmann::json &target) {
    return target.value("_type", "") == "Name" &&
           target.value("id", "") == name;
  };
  for (const auto &stmt : body)
  {
    const std::string kind = stmt.value("_type", "");
    if (
      (kind == "AnnAssign" && binds(stmt["target"])) ||
      (kind == "Assign" && stmt["targets"].size() == 1 &&
       binds(stmt["targets"][0])))
      return &stmt;
    if (
      kind == "FunctionDef" || kind == "AsyncFunctionDef" || kind == "ClassDef")
      continue;
    for (const char *field : {"body", "orelse", "finalbody", "handlers"})
      if (stmt.contains(field) && stmt[field].is_array())
        if (const nlohmann::json *found = first_binding(stmt[field], name))
          return found;
  }
  return nullptr;
}

/// The annotation \p binding gives its name: its own, or for a plain
/// assignment of a constant or of a name already typed, that value's scalar
/// type; else null.
nlohmann::json
python_converter::binding_annotation(const nlohmann::json &binding)
{
  if (binding.contains("annotation"))
    return binding["annotation"];
  const nlohmann::json &value = binding["value"];
  const std::string kind = value.value("_type", "");
  if (kind == "Name")
  {
    symbol_id sid = create_symbol_id();
    sid.set_object(value["id"].get<std::string>());
    if (!find_symbol(sid.to_string()))
      return nullptr;
  }
  else if (kind != "Constant" || value["value"].is_null())
    return nullptr;
  const std::string type =
    type_handler_.get_python_type_name(get_expr(value).type());
  if (type != "int" && type != "float" && type != "bool" && type != "str")
    return nullptr;
  return {{"_type", "Name"}, {"id", type}, {"ctx", {{"_type", "Load"}}}};
}

/// The local \p sid names, declared from its first binding when a read is
/// converted before that binding, as `a += i` in a `try` whose handler binds
/// `a` (#8958). Only a local the preprocessor guards with a bound flag
/// qualifies: the guard raises before the read runs unbound.
symbolt *python_converter::forward_guarded_local(
  const symbol_id &sid,
  const nlohmann::json &element)
{
  if (!enclosing_function_node_ || !current_block)
    return nullptr;
  symbol_id flag = sid;
  flag.set_object("__ESBMC_bound_" + sid.get_object());
  if (!find_symbol(flag.to_string()))
    return nullptr;
  const nlohmann::json *binding =
    first_binding((*enclosing_function_node_)["body"], sid.get_object());
  if (!binding)
    return nullptr;
  nlohmann::json annotation = binding_annotation(*binding);
  if (annotation.is_null())
    return nullptr;
  nlohmann::json decl = {
    {"_type", "AnnAssign"},
    {"target",
     {{"_type", "Name"},
      {"id", sid.get_object()},
      {"ctx", {{"_type", "Store"}}}}},
    {"annotation", annotation},
    {"value", nullptr},
    {"simple", 1}};
  copy_location_fields_from_decl(element, decl);
  copy_location_fields_from_decl(element, decl["target"]);

  exprt *saved_lhs = current_lhs;
  const bool saved_rhs = is_converting_rhs;
  const bool saved_lhs_flag = is_converting_lhs;
  const nlohmann::json *saved_store_target = lhs_store_target_;
  const typet saved_elem_type = current_element_type;
  get_var_assign(decl, *current_block);
  current_lhs = saved_lhs;
  is_converting_rhs = saved_rhs;
  is_converting_lhs = saved_lhs_flag;
  lhs_store_target_ = saved_store_target;
  current_element_type = saved_elem_type;
  return find_symbol(sid.to_string());
}

/// The global \p name of the module binding \p binding, `name = f` with `f`
/// a module function bound once and already converted, registered as a
/// pointer to `f` for a read converted before the binding (#10635); else
/// nullptr.
symbolt *python_converter::forward_function_global(
  const std::string &name,
  const nlohmann::json &binding)
{
  const nlohmann::json &value = binding["value"];
  if (value.value("_type", "") != "Name")
    return nullptr;
  const std::string fn = value["id"].get<std::string>();
  const symbolt *def = symbol_table_.find_symbol(
    symbol_id(current_python_file, "", fn).to_string());
  if (
    !def || !is_code_type(migrate_symbol_type(*def)) ||
    json_utils::count_name_bindings(*ast_json, fn) != 1)
    return nullptr;
  symbol_id sid(current_python_file, "", "");
  sid.set_object(name);
  const std::string module_name =
    current_python_file.substr(0, current_python_file.find_last_of('.'));
  symbolt symbol = create_symbol(
    module_name,
    name,
    sid.to_string(),
    get_location_from_decl(binding),
    gen_pointer_type(def->get_type()));
  symbol.lvalue = true;
  symbol.file_local = false;
  symbol.is_extern = false;
  symbolt *added = symbol_table_.move_symbol_to_context(symbol);
  track_unbound_global(sid.to_string(), binding, added->get_type());
  return added;
}

/// The module function \p name as a value, or nil. A function the module
/// defines after this read is tracked like a global (find_global_symbol).
exprt python_converter::module_function_expr(
  const std::string &name,
  const nlohmann::json &element)
{
  symbol_id sid(current_python_file, "", name);
  const symbolt *symbol = symbol_table_.find_symbol(sid.to_string());
  if (symbol && is_code_type(migrate_symbol_type(*symbol)))
    return symbol_expr(*symbol);
  const nlohmann::json *binding = sole_module_binding(
    *ast_json, name, [](const nlohmann::json &, const std::string &) {
      return false;
    });
  if (!binding || binding->value("_type", "") != "FunctionDef")
    return nil_exprt();
  track_unbound_global(sid.to_string(), element, typet());
  guard_unbound_global(sid.to_string(), name, element);
  return symbol_exprt(sid.to_string(), code_typet());
}

/// The return type of the module function \p name, read before its `def` as
/// \p fn, from the annotation its `def` carries: one of int, float, bool or
/// str, or nil. mark_global_bound refuses a `def` converted to another one.
typet python_converter::forward_function_return_type(
  const std::string &name,
  const exprt &fn)
{
  const auto flag = unbound_global_flags_.find(fn.identifier().as_string());
  const nlohmann::json *def = sole_module_binding(
    *ast_json, name, [](const nlohmann::json &, const std::string &) {
      return false;
    });
  if (flag == unbound_global_flags_.end() || !def)
    return typet();
  const nlohmann::json &returns = resolve_return_annotation_node(*def);
  const std::string id = returns.is_object() && returns["_type"] == "Name"
                           ? returns.value("id", "")
                           : "";
  if (id != "int" && id != "float" && id != "bool" && id != "str")
    return typet();
  flag->second.type = id == "str" ? gen_pointer_type(char_type())
                                  : named_return_type(id, returns, *def);
  return flag->second.type;
}

void python_converter::track_unbound_global(
  const std::string &id,
  const nlohmann::json &binding,
  const typet &type,
  std::size_t bindings)
{
  if (unbound_global_flags_.contains(id))
    return;
  const std::string flag_id = id + "$bound";
  symbolt flag = create_symbol(
    current_python_file,
    flag_id,
    flag_id,
    get_location_from_decl(binding),
    bool_type());
  flag.lvalue = true;
  flag.static_lifetime = true;
  flag.set_value(gen_false_expr());
  symbol_table_.add(flag);
  unbound_global_flags_.emplace(id, unbound_globalt{flag_id, type, bindings});
}

/// Raises NameError at a read of \p id while its binding has not run.
void python_converter::guard_unbound_global(
  const std::string &id,
  const std::string &name,
  const nlohmann::json &element)
{
  const auto flag = unbound_global_flags_.find(id);
  if (flag == unbound_global_flags_.end())
    return;
  emit_guarded_raise(
    not_exprt(symbol_expr(*symbol_table_.find_symbol(flag->second.flag))),
    "NameError",
    "name '" + name + "' is not defined",
    get_location_from_decl(element));
}

/// Sets the flag of the global \p stmt binds, once it has run. Reads after its
/// last binding need no guard, so the global then stops being tracked. Reads
/// converted earlier took the global's type from its annotation, so refuse a
/// binding that gave it another.
void python_converter::mark_global_bound(
  const nlohmann::json &stmt,
  code_blockt &block)
{
  const std::string name = module_binding_name(stmt);
  const bool is_def = stmt.value("_type", "") == "FunctionDef";
  symbol_id sid(current_python_file, "", is_def ? name : "");
  if (!is_def)
    sid.set_object(name);
  const auto flag = unbound_global_flags_.find(sid.to_string());
  if (name.empty() || flag == unbound_global_flags_.end())
    return;
  const typet &bound = symbol_table_.find_symbol(sid.to_string())->get_type();
  if (
    is_def ? !flag->second.type.id().empty() &&
               to_code_type(bound).return_type() != flag->second.type
           : bound != flag->second.type)
    throw std::runtime_error(
      fmt::format(
        "Variable '{}' is read before its binding at line {} as a different "
        "type than that binding gives it",
        name,
        get_location_from_decl(stmt).get_line().as_string()));
  block.copy_to_operands(code_assignt(
    symbol_expr(*symbol_table_.find_symbol(flag->second.flag)), true_exprt()));
  if (--flag->second.bindings == 0)
    unbound_global_flags_.erase(flag);
}

exprt python_converter::get_default_expr(const nlohmann::json &node)
{
  converting_defaults_ = true;
  exprt default_expr = get_expr(node);
  converting_defaults_ = false;
  return default_expr;
}

/// The "variable is not defined" diagnostic for a Name that resolved to no
/// symbol, naming the enclosing function when the reference is inside one.
static std::string undefined_variable_message(
  const std::string &var_name,
  const std::string &func_name,
  const locationt &location)
{
  std::ostringstream error_msg;
  error_msg << "Variable '" << var_name << "' is not defined";
  if (!func_name.empty())
    error_msg << " in function '" << func_name << "'";
  if (!location.get_line().empty())
    error_msg << " at line " << location.get_line();
  error_msg << ".";
  return error_msg.str();
}

const python_converter::numpy_scalar_pointer_view_infot *
python_converter::find_numpy_pointer_view_info(const std::string &name) const
{
  for (const std::string &id : {name, resolve_name_symbol_id(name)})
  {
    const auto view = numpy_pointer_view_info_.find(id);
    if (view != numpy_pointer_view_info_.end())
      return &view->second;
  }
  return nullptr;
}

exprt python_converter::numpy_view_extent(
  const numpy_scalar_pointer_view_infot &info,
  std::size_t axis) const
{
  if (axis < info.shape_symbols.size() && !info.shape_symbols[axis].empty())
    return symbol_expr(*symbol_table_.find_symbol(info.shape_symbols[axis]));
  const std::size_t extent =
    info.shape.empty() ? info.length : info.shape[axis];
  return from_integer(extent, signedbv_typet(64));
}

exprt python_converter::numpy_view_stride(
  const numpy_scalar_pointer_view_infot &info,
  std::size_t axis) const
{
  const typet ll_type = signedbv_typet(64);
  if (axis < info.stride_symbols.size() && !info.stride_symbols[axis].empty())
    return symbol_expr(*symbol_table_.find_symbol(info.stride_symbols[axis]));
  if (!info.strides.empty())
    return from_integer(info.strides[axis], ll_type);
  if (info.shape.size() <= 1)
    return from_integer(info.stride, ll_type);
  long long stride = 1;
  for (std::size_t later = axis + 1; later < info.shape.size(); ++later)
    stride *= static_cast<long long>(info.shape[later]);
  return from_integer(stride, ll_type);
}

std::optional<exprt>
python_converter::symbolic_numpy_view_length(const std::string &name) const
{
  const numpy_scalar_pointer_view_infot *info =
    find_numpy_pointer_view_info(name);
  if (!info || !info->is_symbolic())
    return std::nullopt;
  return numpy_view_extent(*info, 0);
}

void python_converter::reject_symbolic_numpy_view(
  const numpy_scalar_pointer_view_infot &info)
{
  if (info.is_symbolic())
    throw std::runtime_error(
      "TypeError: this operation does not support a numpy view whose extent "
      "or stride is only known at run time");
}

// v.shape / v.ndim / v.size where v is a pointer-backed numpy view: its own
// logical shape is tracked separately, since unwrapping the pointer reaches
// only the scalar element type, not a shape.
std::optional<exprt> python_converter::try_get_numpy_pointer_view_shape_attr(
  const symbolt &symbol,
  const std::string &attr_name)
{
  const nlohmann::json name = {
    {"_type", "Name"}, {"id", symbol.name.as_string()}};
  if (
    std::optional<exprt> storage = try_get_numpy_storage_attr(name, attr_name))
    return storage;

  auto it = numpy_pointer_view_info_.find(symbol.id.as_string());
  if (it == numpy_pointer_view_info_.end() && !symbol.name.empty())
    it = numpy_pointer_view_info_.find(symbol.name.as_string());
  if (it == numpy_pointer_view_info_.end())
    return std::nullopt;

  const numpy_scalar_pointer_view_infot &info = it->second;
  const std::size_t rank = info.shape.empty() ? 1 : info.shape.size();
  std::vector<exprt> dims;
  dims.reserve(rank);
  exprt size = from_integer(1, signedbv_typet(64));
  for (std::size_t axis = 0; axis < rank; ++axis)
  {
    const exprt extent = numpy_view_extent(info, axis);
    dims.push_back(typecast_exprt(extent, int_type()));
    size = python_expr::build_mul(size, extent, signedbv_typet(64));
  }

  if (attr_name == "shape")
    return build_shape_tuple_expr(*this, dims);
  if (attr_name == "ndim")
    return from_integer(rank, int_type());
  if (attr_name == "size")
    return typecast_exprt(size, int_type());
  return std::nullopt;
}

std::optional<exprt> python_converter::try_get_numpy_param_shape_attr(
  const symbolt &symbol,
  const std::string &attr_name)
{
  const std::string symbol_id = symbol.id.as_string();
  if (numpy_ambiguous_shape_symbols_.contains(symbol_id))
    throw std::runtime_error(
      "TypeError: numpy array shape is ambiguous across control-flow branches");

  const std::optional<std::vector<std::size_t>> param_shape =
    numpy_param_shape(symbol_id);
  if (!param_shape)
    return std::nullopt;

  const std::vector<std::size_t> &shape = *param_shape;

  if (attr_name == "shape")
  {
    std::vector<exprt> dim_exprs;
    dim_exprs.reserve(shape.size());
    for (std::size_t dim : shape)
      dim_exprs.push_back(from_integer(dim, int_type()));
    return build_shape_tuple_expr(*this, dim_exprs);
  }
  if (attr_name == "ndim")
    return from_integer(shape.size(), int_type());
  if (attr_name == "size")
  {
    std::size_t total = 1;
    for (std::size_t dim : shape)
      total *= dim;
    return from_integer(total, int_type());
  }
  return std::nullopt;
}

static bool is_numpy_shape_subscript_node(const nlohmann::json &element)
{
  if (
    !element.is_object() || element.value("_type", "") != "Subscript" ||
    !element.contains("value") || !element["value"].is_object())
    return false;

  const nlohmann::json &value = element["value"];
  if (
    value.value("_type", "") != "Attribute" ||
    value.value("attr", "") != "shape" || !value.contains("value") ||
    !value["value"].is_object() || value["value"].value("_type", "") != "Name")
    return false;

  const nlohmann::json &slice = element["slice"];
  return slice.is_object() && slice.value("_type", "") == "Constant" &&
         slice.contains("value") && slice["value"].is_number_integer();
}

static std::optional<exprt> numpy_shape_dim_expr(
  const std::vector<std::size_t> &shape,
  const nlohmann::json &slice)
{
  long long index = slice["value"].get<long long>();
  if (index < 0)
    index += static_cast<long long>(shape.size());
  if (index < 0 || static_cast<std::size_t>(index) >= shape.size())
    return std::nullopt;
  return from_integer(shape[static_cast<std::size_t>(index)], int_type());
}

static std::optional<std::vector<std::size_t>> numpy_subscript_shape(
  const std::vector<std::size_t> &source_shape,
  const nlohmann::json &slice_node)
{
  std::vector<nlohmann::json> indices;
  if (slice_node.is_object() && slice_node.value("_type", "") == "Tuple")
  {
    if (!slice_node.contains("elts") || !slice_node["elts"].is_array())
      return std::nullopt;
    for (const auto &elt : slice_node["elts"])
      indices.push_back(elt);
  }
  else
    indices.push_back(slice_node);

  if (indices.size() > source_shape.size())
    return std::nullopt;

  std::vector<std::size_t> result;
  for (std::size_t axis = 0; axis < indices.size(); ++axis)
  {
    const nlohmann::json &index = indices[axis];
    if (index.is_object() && index.value("_type", "") == "Slice")
    {
      std::optional<std::size_t> len =
        python_frontend::literal_slice_length(source_shape[axis], index);
      if (!len)
        return std::nullopt;
      result.push_back(*len);
      continue;
    }

    std::optional<long long> literal_index =
      python_frontend::literal_int_value(index);
    if (!literal_index)
      return std::nullopt;
    long long normalized = *literal_index;
    if (normalized < 0)
      normalized += static_cast<long long>(source_shape[axis]);
    if (
      normalized < 0 ||
      normalized >= static_cast<long long>(source_shape[axis]))
      return std::nullopt;
  }

  result.insert(
    result.end(), source_shape.begin() + indices.size(), source_shape.end());
  return result;
}

std::optional<std::vector<std::size_t>>
python_converter::tracked_numpy_shape_from_name(const std::string &name) const
{
  for (const std::string &id : {name, resolve_name_symbol_id(name)})
  {
    if (
      auto view = numpy_pointer_view_info_.find(id);
      view != numpy_pointer_view_info_.end())
    {
      reject_symbolic_numpy_view(view->second);
      return view->second.shape.empty()
               ? std::vector<std::size_t>{view->second.length}
               : view->second.shape;
    }
    if (std::optional<std::vector<std::size_t>> param = numpy_param_shape(id))
      return param;
  }
  return std::nullopt;
}

std::optional<std::vector<std::size_t>>
python_converter::numpy_param_shape(const std::string &symbol_id) const
{
  if (
    auto it = numpy_param_shapes_.find(symbol_id);
    it != numpy_param_shapes_.end())
    return it->second;
  auto array = numpy_param_array_types_.find(symbol_id);
  if (array == numpy_param_array_types_.end())
    return std::nullopt;
  const std::vector<int> dims =
    type_handler_.get_array_type_shape(array->second);
  return std::vector<std::size_t>(dims.begin(), dims.end());
}

exprt python_converter::numpy_param_as_array(const exprt &operand) const
{
  if (!operand.is_symbol() || !operand.type().is_pointer())
    return operand;
  auto array = numpy_param_array_types_.find(operand.identifier().as_string());
  if (array == numpy_param_array_types_.end())
    return operand;
  const pointer_typet pointer(array->second);
  return dereference_exprt(typecast_exprt(operand, pointer), pointer);
}

// An arithmetic operand naming a view reads its elements: the view's pointer
// would otherwise add as an address.
void python_converter::numpy_view_operands_as_arrays(
  const nlohmann::json &element,
  const nlohmann::json &left,
  const nlohmann::json &right,
  exprt &lhs,
  exprt &rhs)
{
  const std::string kind = element.value("_type", "");
  if (kind != "BinOp" && kind != "AugAssign")
    return;
  lhs = numpy_view_operand_as_array(left, lhs);
  rhs = numpy_view_operand_as_array(right, rhs);
}

exprt python_converter::numpy_view_operand_as_array(
  const nlohmann::json &node,
  const exprt &operand)
{
  if (
    node.value("_type", "") != "Name" || !operand.is_symbol() ||
    !operand.type().is_pointer() ||
    !numpy_pointer_view_info_.contains(operand.identifier().as_string()))
    return operand;
  const auto materialized = build_numpy_descriptor_materialized_elements(
    node, "TypeError: arithmetic over this numpy view is not supported");
  if (!materialized || materialized->second.empty())
    return operand;
  const bool was_fresh_copy = numpy_result_is_fresh_copy_;
  const exprt array = materialize_numpy_elements(
    node,
    materialized->first,
    materialized->second,
    materialized->second.front().type());
  numpy_result_is_fresh_copy_ = was_fresh_copy;
  return array;
}

std::optional<std::vector<std::size_t>>
python_converter::numpy_shape_from_indexed_decl(const std::string &name) const
{
  if (!ast_json)
    return std::nullopt;

  const nlohmann::json decl =
    json_utils::find_var_decl(name, current_func_name_, *ast_json);
  if (
    !decl.contains("value") || !decl["value"].is_object() ||
    decl["value"].value("_type", "") != "Subscript" ||
    !decl["value"].contains("value") || !decl["value"]["value"].is_object() ||
    decl["value"]["value"].value("_type", "") != "Name")
    return std::nullopt;

  const std::string source_name = decl["value"]["value"].value("id", "");
  std::optional<std::vector<std::size_t>> source_shape =
    tracked_numpy_shape_from_name(source_name);
  if (!source_shape)
    return std::nullopt;
  return numpy_subscript_shape(*source_shape, decl["value"]["slice"]);
}

// The attributes numpy_shape_attr_expr answers; any other one, such as a
// complex element's .imag, is not a shape.
static bool is_numpy_shape_attribute(const std::string &attr_name)
{
  return attr_name == "shape" || attr_name == "ndim" || attr_name == "size";
}

exprt python_converter::numpy_shape_attr_expr(
  const std::vector<std::size_t> &shape,
  const std::string &attr_name)
{
  std::vector<exprt> dims;
  dims.reserve(shape.size());
  std::size_t total = 1;
  for (std::size_t dim : shape)
  {
    dims.push_back(from_integer(dim, int_type()));
    total *= dim;
  }
  if (attr_name == "shape")
    return build_shape_tuple_expr(*this, dims);
  if (attr_name == "ndim")
    return from_integer(shape.size(), int_type());
  return from_integer(total, int_type());
}

// Tries the tracked-shape sources for a `.shape`/`.ndim`/`.size` attribute
// access: a pointer-view symbol, a numpy array parameter, then the shape of
// the indexed array a name was declared from. One combined check so
// get_expr's own Attribute dispatch needs a single `if` for all of them,
// instead of growing its own decision count by one per source.
std::optional<exprt> python_converter::try_get_numpy_shape_attr(
  const symbolt &symbol,
  const std::string &attr_name)
{
  if (
    std::optional<exprt> view_attr =
      try_get_numpy_pointer_view_shape_attr(symbol, attr_name))
    return view_attr;
  if (
    std::optional<exprt> param_attr =
      try_get_numpy_param_shape_attr(symbol, attr_name))
    return param_attr;

  const std::string name = symbol.name.as_string();
  if (name.empty() || !is_numpy_shape_attribute(attr_name))
    return std::nullopt;
  if (
    std::optional<std::vector<std::size_t>> shape =
      numpy_shape_from_indexed_decl(name))
    return numpy_shape_attr_expr(*shape, attr_name);
  return std::nullopt;
}

std::optional<exprt> python_converter::try_get_numpy_shape_subscript(
  const nlohmann::json &element) const
{
  if (!is_numpy_shape_subscript_node(element))
    return std::nullopt;

  const nlohmann::json &value = element["value"];
  const std::string name = value["value"].value("id", "");
  if (
    const auto *view = find_numpy_pointer_view_info(name);
    view && view->is_symbolic())
  {
    const long long rank = view->shape.empty() ? 1 : view->shape.size();
    std::optional<long long> axis =
      python_frontend::literal_int_value(element["slice"]);
    if (axis && *axis < 0)
      *axis += rank;
    if (!axis || *axis < 0 || *axis >= rank)
      throw std::runtime_error(
        "IndexError: tuple index out of range for this numpy view");
    return typecast_exprt(
      numpy_view_extent(*view, static_cast<std::size_t>(*axis)), int_type());
  }
  std::optional<std::vector<std::size_t>> shape =
    tracked_numpy_shape_from_name(name);
  if (!shape)
    shape = numpy_shape_from_indexed_decl(name);
  if (!shape)
    return std::nullopt;
  return numpy_shape_dim_expr(*shape, element["slice"]);
}

std::optional<exprt> python_converter::try_get_numpy_tracked_value_shape_attr(
  const exprt &base_expr,
  const nlohmann::json &base_node,
  const std::string &attr_name)
{
  if (!base_expr.is_symbol() || !is_numpy_shape_attribute(attr_name))
    return std::nullopt;

  const std::string base_id = base_expr.identifier().as_string();
  if (
    std::optional<std::vector<std::size_t>> shape =
      tracked_numpy_shape_from_name(base_id))
    return numpy_shape_attr_expr(*shape, attr_name);

  if (!base_node.is_object() || base_node.value("_type", "") != "Name")
    return std::nullopt;
  if (
    std::optional<std::vector<std::size_t>> shape =
      numpy_shape_from_indexed_decl(base_node.value("id", "")))
    return numpy_shape_attr_expr(*shape, attr_name);
  return std::nullopt;
}

std::optional<exprt> python_converter::try_get_numpy_value_shape_attr(
  const exprt &base_expr,
  const nlohmann::json &base_node,
  const std::string &attr_name)
{
  if (attr_name != "shape" && attr_name != "ndim" && attr_name != "size")
    return try_get_numpy_storage_attr(base_node, attr_name);

  if (
    std::optional<exprt> tracked_attr =
      try_get_numpy_tracked_value_shape_attr(base_expr, base_node, attr_name))
    return tracked_attr;

  if (
    std::optional<std::vector<std::size_t>> shape =
      get_numpy_constructor_shape(base_node))
  {
    std::vector<exprt> dim_exprs;
    dim_exprs.reserve(shape->size());
    for (std::size_t dim : *shape)
      dim_exprs.push_back(from_integer(dim, int_type()));

    if (attr_name == "shape")
      return build_shape_tuple_expr(*this, dim_exprs);
    if (attr_name == "ndim")
      return from_integer(shape->size(), int_type());
    return build_shape_size_expr(dim_exprs);
  }

  typet base_type = base_expr.type();
  if (base_type.is_pointer())
    base_type = base_type.subtype();
  if (base_type.id() == "symbol")
    base_type = ns.follow(base_type);

  if (base_type.is_array())
  {
    std::vector<exprt> dim_exprs =
      build_dim_exprs(type_handler_.get_array_type_shape(base_type));
    if (attr_name == "shape")
      return build_shape_tuple_expr(*this, dim_exprs);
    if (attr_name == "ndim")
      return from_integer(dim_exprs.size(), int_type());
    return build_shape_size_expr(dim_exprs);
  }

  return try_get_numpy_bool_mask_rows_shape_attr(
    base_expr, base_type, attr_name);
}

void python_converter::reject_numpy_shape_attr_on_nonobject_call_result(
  const exprt &base_expr,
  const nlohmann::json &base_node,
  const std::string &attr_name)
{
  if (attr_name != "shape" && attr_name != "ndim" && attr_name != "size")
    return;
  if (!base_node.is_object() || base_node.value("_type", "") != "Call")
    return;
  if (get_numpy_constructor_shape(base_node))
    return;

  typet base_type = base_expr.type();
  if (base_type.is_pointer())
    base_type = base_type.subtype();
  if (base_type.id() == "symbol")
    base_type = ns.follow(base_type);

  if (base_type.is_array() || is_python_list_model_type(base_expr.type()))
    throw std::runtime_error(
      fmt::format("Cannot resolve attribute '{}' on Call result", attr_name));
}

bool python_converter::should_reject_numpy_shape_attr_on_symbol(
  const symbolt &symbol,
  const std::string &attr_name)
{
  if (attr_name != "shape" && attr_name != "ndim" && attr_name != "size")
    return false;
  if (numpy_array_symbols_.contains(symbol.id.as_string()))
    return false;
  if (python_list::is_bool_mask_rows_type(symbol.get_type()))
    return false;

  typet sym_type = symbol.get_type();
  if (sym_type.is_pointer())
    sym_type = sym_type.subtype();
  if (sym_type.id() == "symbol")
    sym_type = ns.follow(sym_type);
  if (sym_type.is_array())
    return true;

  return is_python_list_model_type(symbol.get_type());
}

std::optional<exprt> python_converter::try_get_numpy_bool_mask_rows_shape_attr(
  const exprt &base_expr,
  const typet &base_type,
  const std::string &attr_name)
{
  if (!python_list::is_bool_mask_rows_type(base_type))
    return std::nullopt;

  if (attr_name == "ndim")
    return from_integer(2, int_type());

  const struct_typet &result_type = to_struct_type(base_type);
  const array_typet &rows_type =
    to_array_type(ns.follow(result_type.components()[0].type()));
  const BigInt num_cols = binary2integer(
    to_array_type(ns.follow(rows_type.subtype())).size().value().c_str(),
    false);

  const expr2tc count2 = python_expr::build_member2(
    base_expr, "count", result_type.components()[1].type());
  exprt count_as_int = migrate_expr_back(typecast2tc(int_type2(), count2));

  if (attr_name == "shape")
    return build_shape_tuple_expr(
      *this, {count_as_int, from_integer(num_cols, int_type())});
  return python_expr::build_mul(
    count_as_int, from_integer(num_cols, int_type()), int_type());
}

// `x.T[0]`: `.T` of a numpy array is lowered as `np.transpose(x)`, as it is
// on the right of an assignment.
nlohmann::json
python_converter::numpy_transpose_base(const nlohmann::json &node) const
{
  if (
    node.value("_type", "") != "Attribute" || node.value("attr", "") != "T" ||
    node["value"].value("_type", "") != "Name" ||
    !numpy_array_symbols_.contains(
      resolve_name_symbol_id(node["value"].value("id", ""))))
    return node;
  return rewrite_assign_rhs_node({{"value", node}})["value"];
}

std::optional<exprt> python_converter::resolve_subscript_base(
  const nlohmann::json &element,
  exprt &array)
{
  // current_lhs being set does not mean this Subscript IS the assignment's
  // whole RHS -- for `x = a[1:3][0]` the outer Subscript's base is the
  // inner `a[1:3]`, converted here with current_lhs still == &x. Left
  // unguarded, the numpy 1-D pointer-view path (list_access.cpp's
  // try_build_1d_pointer_view) would retype x to a pointer for an
  // intermediate value that is never itself the bound name. Null
  // current_lhs for this nested conversion, matching the same
  // save/null/restore idiom used around other non-RHS sub-conversions
  // (converter_binop.cpp, list_construction.cpp).
  exprt *saved_lhs_for_base = current_lhs;
  current_lhs = nullptr;
  array = get_expr(numpy_transpose_base(element["value"]));
  current_lhs = saved_lhs_for_base;

  // If evaluating the base raised (e.g. bin()/hex()/oct() on a non-constant
  // integer returns a cpp-throw side effect), propagate the exception rather
  // than attempting to index it. Slicing a thrown exception is meaningless
  // and would build an address_of over a non-array operand, crashing the
  // converter.
  if (array.is_nil() || contains_cpp_throw(array))
    return array;

  // An inline list-returning call used directly as a subscript base --
  // e.g. sorted(words)[0] -- comes back as a code_function_callt statement.
  // Indexing it builds __ESBMC_list_size over the call statement, whose
  // operand type is empty, aborting symex ("got empty, expected pointer").
  // Materialise the call into a temporary first, mirroring the assigned
  // path (s = sorted(words); s[0]). See #4807.
  if (current_block)
  {
    const exprt call = array;
    array =
      materialize_list_function_call(array, element["value"], *current_block);
    if (
      array.is_symbol() && call.is_function_call() &&
      element_type_registry_.size(array.identifier().as_string()) == 0)
      copy_elem_types_from_reordering_builtin(
        element["value"], call, array.identifier().as_string());
  }
  // The size, the bound check and the element each read the base, so one such
  // as rows.pop() is stored to run once.
  if (array.type().is_pointer() && can_emit_operand_statement())
    array =
      hoist_side_effecting_operand(array, element["value"], "$subscript_base$");

  // A typed list (#10451) is read and written through its own storage, as
  // is a typed dict.
  if (python_list::is_typed_dict_read(element))
    return python_list(*this, element).typed_dict_get();
  if (python_list::is_typed_subscript(element))
    return python_list(*this, element).typed_subscript(array, element["slice"]);

  return std::nullopt;
}

std::optional<exprt> python_converter::try_fold_constant_string_slice(
  const nlohmann::json &element,
  const exprt &array)
{
  const nlohmann::json &slice = element["slice"];
  const typet array_type = ns.follow(array.type());

  // A fully-constant string slice (e.g. "abcdef"[5:0:-1]) folds at
  // conversion time. The runtime string-slice path mishandles a negative
  // step — wrong content and an unconstrained length — whereas consteval's
  // slice computation matches CPython. Gate on the converted str type (a
  // bytes literal decodes to the same Constant JSON as str, and its runtime
  // slice is a separate concern), so only a genuine constant str slice folds
  // and anything non-constant falls through to the existing runtime path.
  if (
    ast_json && slice.is_object() && slice.value("_type", "") == "Slice" &&
    type_utils::is_string_type(array_type))
  {
    python_consteval slice_evaluator(*ast_json);
    if (auto folded = slice_evaluator.try_eval_global_expr(element))
      if (folded->kind == PyConstValue::STRING)
      {
        const std::string &s = folded->string_val;
        // A bytes method result arrives typed as a str; its slice is bytes.
        if (folded->from_bytes)
          return string_builder_->build_raw_byte_array(
            std::vector<uint8_t>(s.begin(), s.end()));
        return string_builder_->build_string_literal(s);
      }
  }
  return std::nullopt;
}

void python_converter::unwrap_subscript_base_types(
  exprt &array,
  typet &array_type,
  typet &array_type_for_dict,
  bool &array_is_dict_pointer,
  const nlohmann::json &element)
{
  // Unwrap pointer-to-dict so d[key] reaches the dict handler when
  // d is held by pointer (e.g. dict-of-class-value via the symbol table).
  array_type_for_dict = array_type;
  array_is_dict_pointer = false;
  if (array_type_for_dict.is_pointer())
  {
    typet pointed = ns.follow(array_type_for_dict.subtype());
    if (dict_handler_->is_dict_type(pointed))
    {
      array_type_for_dict = std::move(pointed);
      array_is_dict_pointer = true;
    }
  }
  // Handle tuple subscripting - tuples are structs, not arrays.
  // Unwrap pointer-to-tuple so key[i] reaches the tuple handler when the
  // tuple arrives by pointer (e.g. a tuple-of-slices coerced to a pointer
  // parameter for __getitem__, see GitHub #4539).
  if (array_type.is_pointer())
  {
    typet pointed = ns.follow(array_type.subtype());
    if (pointed.is_struct() && tuple_handler_->is_tuple_type(pointed))
    {
      // V.1k keystone (D): deref of the tuple pointer built in IREP2.
      // build_dereference restores #cpp_type and falls back to legacy for
      // dyn-array pointees, so it reproduces the legacy node exactly.
      array = python_expr::build_dereference(array, pointed);
      array_type = std::move(pointed);
    }
  }
  // Unwrap Optional[tuple] (e.g. `v = d.get(k); v[0]`): subscripting None
  // raises TypeError, so guard the read of the value field.
  if (type_utils::is_optional_struct(array_type))
  {
    exprt unwrapped = optional_tuple_payload(
      array, element, "'NoneType' object is not subscriptable");
    if (tuple_handler_->is_tuple_type(unwrapped.type()))
    {
      array = unwrapped;
      array_type = unwrapped.type();
    }
  }
}

std::optional<exprt> python_converter::try_dispatch_tuple_subscript(
  const exprt &array,
  const typet &array_type,
  const nlohmann::json &slice,
  const nlohmann::json &element)
{
  if (!tuple_handler_->is_tuple_type(array_type))
    return std::nullopt;
  return tuple_handler_->handle_tuple_subscript(array, slice, element);
}

/// @p type, or the tagged object if that is not known.
static typet known_or_tagged(const typet &type, const type_handler &handler)
{
  return type.is_empty() ? handler.get_tagged_object_type() : type;
}

std::optional<exprt> python_converter::try_dispatch_dict_subscript(
  exprt &array,
  const typet &array_type_for_dict,
  bool array_is_dict_pointer,
  const nlohmann::json &element)
{
  // Handle dictionary subscript with type inference from annotations
  if (!dict_handler_->is_dict_type(array_type_for_dict))
    return std::nullopt;

  // Dereference once so the handler operates on the dict struct.
  if (array_is_dict_pointer)
  {
    dereference_exprt deref(array, array_type_for_dict);
    deref.type() = array_type_for_dict;
    array = std::move(deref);
  }

  // Try to resolve the expected return type from the dict's type annotation
  typet expected_type =
    dict_handler_->resolve_expected_type_for_dict_subscript(array);
  if (expected_type.is_nil() || expected_type.is_empty())
    expected_type = dict_handler_->nested_literal_value_type(element);

  // A dict read out of a list, as in rows[0]["k"] or by a `for`, has nothing
  // to type its value by, and the handler's default reads it as a str. Take the
  // type the list's dicts were built with; a later store may change it, so
  // check it.
  const nlohmann::json &base = element["value"];
  bool check_type = false;
  if (expected_type.is_empty())
  {
    expected_type = list_dict_value_type(base);
    check_type = !expected_type.is_empty();
  }

  // A dict returned by a user function's call, as in f()[k], has no name to
  // type its value by either; the handler's str default would misread any
  // other value.
  if (std::optional<typet> returned = call_dict_value_type(base))
  {
    if (returned->is_empty())
      throw std::runtime_error(
        "subscripting a dict returned by a call is not supported unless its "
        "value type is known; bind the result to a name first");
    expected_type = *returned;
    check_type = !type_handler_.type_to_string(expected_type).empty();
  }
  else if (is_boolop_bound(base))
  {
    // Operands of different types are told apart by the stored type.
    expected_type = known_or_tagged(expected_type, type_handler_);
    check_type = !type_handler_.type_to_string(expected_type).empty();
  }
  else if (
    is_call_bound_dict(base) ||
    dict_handler_->type_unnamed_dict_read(array, element, expected_type))
    check_type = !type_handler_.type_to_string(expected_type).empty();

  expected_type = dict_read_function_type(element).value_or(expected_type);

  // Pass the expected type to the dict handler
  // If empty, the handler will use its default heuristics
  return dict_handler_->handle_dict_subscript(
    array, element["slice"], expected_type, check_type);
}

/// The value type of the dicts in the list that @p dict was read from, by a
/// subscript of a name, or by a name if every value assigned to it was read
/// from such a list. Empty when it is not known. @p followed holds the names
/// looked at so far.
typet python_converter::list_dict_value_type(
  const nlohmann::json &dict,
  std::set<std::string> followed)
{
  const std::string kind = dict.is_object() ? dict.value("_type", "") : "";
  if (kind == "Name")
  {
    const std::string variable = dict["id"].get<std::string>();
    const nlohmann::json function = json_utils::find_function_by_path(
      *ast_json, json_utils::split_function_path(current_func_name_));
    const bool local = function.is_object() &&
                       json_utils::count_name_bindings(function, variable);
    std::vector<const nlohmann::json *> values;
    if (followed.insert(variable).second)
      json_utils::collect_plain_assigned_values(
        local ? function["body"] : (*ast_json)["body"], variable, values, true);
    typet agreed = empty_typet();
    for (const nlohmann::json *value : values)
    {
      const typet type = list_dict_value_type(*value, followed);
      if (type.is_empty() || (!agreed.is_empty() && type != agreed))
        return empty_typet();
      agreed = type;
    }
    return agreed;
  }
  if (kind != "Subscript" || dict["value"].value("_type", "") != "Name")
    return empty_typet();

  const std::string name = dict["value"]["id"].get<std::string>();
  symbol_id list_id = create_symbol_id();
  list_id.set_object(name);
  const symbolt *list = find_symbol(list_id.to_string());
  const typet recorded =
    list ? dict_handler_->uniform_list_dict_value_type(list->id.as_string())
         : static_cast<typet>(empty_typet());
  return recorded.is_empty() ? param_list_dict_value_type(name) : recorded;
}

/// The int, float or bool value type of the dicts in @p list, a parameter of
/// the current module-level function: the V of its `list[dict[K, V]]`
/// annotation, which the preprocessor also infers from the call sites. Empty
/// otherwise, which leaves a str read in place.
typet python_converter::param_list_dict_value_type(const std::string &list)
{
  const nlohmann::json function =
    current_class_name_.empty()
      ? json_utils::try_find_function((*ast_json)["body"], current_func_name_)
      : nlohmann::json();
  const nlohmann::json *annotation = nullptr;
  if (!function.empty() && json_utils::count_name_bindings(function, list) == 1)
    for (const auto &param : function["args"]["args"])
      if (param.value("arg", "") == list && param["annotation"].is_object())
        annotation = &param["annotation"];
  const typet annotated =
    annotation && annotation->value("_type", "") == "Subscript"
      ? dict_handler_->get_dict_value_type_from_annotation(
          (*annotation)["slice"])
      : typet(empty_typet());
  const type2tc annotated2 = migrate_type(annotated);
  return is_signedbv_type(annotated2) || is_floatbv_type(annotated2) ||
             is_bool_type(annotated2)
           ? annotated
           : empty_typet();
}

/// Whether @p name is bound to the value of an and/or, as in `e = d or {}`.
bool python_converter::is_boolop_bound(const nlohmann::json &name)
{
  if (name.value("_type", "") != "Name")
    return false;
  // Null for a parameter of a method.
  const nlohmann::json decl = json_utils::find_var_decl(
    name["id"].get<std::string>(), current_func_name_, *ast_json);
  return decl.contains("value") && decl["value"].is_object() &&
         decl["value"].value("_type", "") == "BoolOp";
}

/// Whether @p name is bound to the dict a user function's call returns, as in
/// `r = f()`. A read of `r[k]` is typed by the callee's dict, whose value a
/// later store, in the callee or here, may have given another type.
bool python_converter::is_call_bound_dict(const nlohmann::json &name)
{
  if (name.value("_type", "") != "Name")
    return false;
  const nlohmann::json decl = json_utils::find_var_decl(
    name["id"].get<std::string>(), current_func_name_, *ast_json);
  return decl.contains("value") && decl["value"].is_object() &&
         call_dict_value_type(decl["value"]);
}

/// The value type of the dict that @p call returns: the callee's `dict[K, V]`
/// annotation, else the one scalar or str value type recorded for the dict
/// its return statement names. Empty when neither is known, and nullopt when
/// @p call calls neither a module-level function nor a method that
/// called_def finds. A method is typed by its annotation alone.
std::optional<typet>
python_converter::call_dict_value_type(const nlohmann::json &call)
{
  if (call.value("_type", "") != "Call")
    return std::nullopt;
  const nlohmann::json func_def = called_def(call);
  if (func_def.empty())
    return std::nullopt;
  if (func_def.contains("returns") && !func_def["returns"].is_null())
  {
    const typet annotated =
      dict_handler_->get_dict_value_type_from_annotation(func_def["returns"]);
    if (!annotated.is_nil() && !annotated.is_empty())
      return annotated;
  }
  if (call["func"].value("_type", "") != "Name")
    return std::nullopt;

  // A callee defined after this call has not been converted yet.
  const std::string name = call["func"]["id"].get<std::string>();
  const std::string func_id = symbol_id(python_file(), "", name).to_string();
  if (!symbol_table_.find_symbol(func_id))
    return empty_typet();
  const exprt ret = get_return_from_func(func_id.c_str());
  if (ret.is_nil() || ret.operands().empty() || !ret.op0().is_symbol())
    return empty_typet();
  const std::string &vals_id = python_dict_handler::get_internal_list_id(
    ret.op0().identifier().as_string(), false);
  if (vals_id.empty())
    return empty_typet();
  const typet uniform = element_type_registry_.uniform_element_type(
    vals_id, type_slot::dict_value_types);
  if (uniform == typet() || type_handler_.type_to_string(uniform).empty())
    return empty_typet();
  return uniform;
}

/// The def that @p call calls: a module-level function named by it, the
/// method of a receiver that fixes its class, a constructor call `C()` or the
/// class `C` itself (#12357), or the function `f` of an imported module `m`
/// that `m.f()` or `f()` after `from m import f` calls. Empty otherwise.
nlohmann::json python_converter::called_def(const nlohmann::json &call) const
{
  const nlohmann::json &func = call["func"];
  if (func.value("_type", "") == "Name")
  {
    const nlohmann::json local = json_utils::try_find_function(
      (*ast_json)["body"], func["id"].get<std::string>());
    if (!local.empty())
      return local;
  }
  else if (func.value("_type", "") == "Attribute")
  {
    const nlohmann::json &receiver = func["value"];
    const nlohmann::json &cls =
      receiver.value("_type", "") == "Call" ? receiver["func"] : receiver;
    const nlohmann::json *def =
      cls.value("_type", "") == "Name"
        ? sole_method_def(cls["id"].get<std::string>(), func.value("attr", ""))
        : nullptr;
    if (def)
      return *def;
  }
  const std::string callee =
    json_utils::resolve_import(*ast_json, json_utils::dotted_name(func));
  const size_t dot = callee.rfind('.');
  const auto module = dot == std::string::npos
                        ? module_ast_pool_.end()
                        : module_ast_pool_.find(callee.substr(0, dot));
  return module == module_ast_pool_.end()
           ? nlohmann::json()
           : json_utils::try_find_function(
               module->second["body"], callee.substr(dot + 1));
}

std::optional<exprt> python_converter::try_dispatch_multidim_tuple_axes(
  const exprt &array,
  const nlohmann::json &element,
  const std::vector<nlohmann::json> &idx_nodes)
{
  if (
    std::optional<exprt> view =
      python_list(*this, element)
        .try_build_strided_basic_view(array, idx_nodes))
    return view;

  // 2-D slicing: a[:, j] (column select) and a[i, :] (row select,
  // equivalent to chained a[i][:]). Any other slice/index tuple
  // combination (partial bounds, both dims sliced, 3+ dims, ...)
  // stays unsupported.
  if (
    idx_nodes.size() == 2 &&
    is_full_slice_node(idx_nodes[0]) != is_full_slice_node(idx_nodes[1]))
  {
    python_list list(*this, element);
    if (is_full_slice_node(idx_nodes[0]))
    {
      // a[:, j] (single-column select) vs a[:, i:j:step] (strided
      // column slice, e.g. a[:, ::2]) - the column axis being a
      // `Slice` node rather than a plain index tells them apart.
      return idx_nodes[1].value("_type", "") == "Slice"
               ? list.build_strided_column_select(array, idx_nodes[1], element)
               : list.build_column_select(array, idx_nodes[1], element);
    }

    exprt current = list.index(array, idx_nodes[0]);
    if (!contains_cpp_throw(current))
      current = list.index(current, idx_nodes[1]);
    return current;
  }

  // N-D mixed slice/index tuple: one or more bounded slice axes and
  // fixed-index axes, e.g. `a[:, 0, 0]`, `a[0:2, 0, 0]`, or
  // `a[:, :, 0]`.
  std::size_t slice_axis_count = 0;
  for (std::size_t i = 0; i < idx_nodes.size(); ++i)
  {
    if (idx_nodes[i].value("_type", "") != "Slice")
      continue;
    ++slice_axis_count;
  }

  if (slice_axis_count != 0)
  {
    python_list list(*this, element);
    return list.build_mixed_slice_tuple_select(array, idx_nodes, element);
  }

  throw_numpy_multidim_index_error(*this, element);
  return std::nullopt; // unreachable: the call above always throws
}

std::optional<exprt> python_converter::try_dispatch_chained_axis_index(
  const exprt &array,
  const nlohmann::json &element,
  const std::vector<nlohmann::json> &idx_nodes)
{
  python_list list(*this, element);
  exprt current = array;
  for (std::size_t axis = 0; axis < idx_nodes.size(); ++axis)
  {
    if (axis > 0)
    {
      const typet current_type = ns.follow(current.type());
      if (!current_type.is_array() && !current_type.is_pointer())
        throw_numpy_too_many_indices_error(*this, element, idx_nodes.size());
    }

    exprt *outer_lhs = current_lhs;
    if (axis + 1 < idx_nodes.size())
      current_lhs = nullptr;
    current = list.index(current, idx_nodes[axis]);
    current_lhs = outer_lhs;
    if (contains_cpp_throw(current))
      break;
  }

  return current;
}

bool python_converter::subscript_targets_list_model(
  const typet &array_type) const
{
  // A parameter used in an `a[mask]` pattern decays to pointer-to-whole-
  // array (see register_function_argument), so recognizing it here needs
  // the same pointer unwrap already used for the dict/tuple cases above.
  const bool array_is_runtime_list =
    type_handler::is_list_type(array_type) ||
    (array_type.is_pointer() &&
     type_handler::is_list_type(ns.follow(array_type.subtype())));
  const bool array_is_builtin_array =
    array_type.is_array() ||
    (array_type.is_pointer() && ns.follow(array_type.subtype()).is_array());
  return array_is_runtime_list || array_is_builtin_array;
}

std::optional<exprt> python_converter::try_dispatch_multidim_tuple_index(
  const exprt &array,
  const typet &,
  const nlohmann::json &slice,
  const nlohmann::json &element,
  bool tuple_index_targets_list_model)
{
  // Multi-dimensional indexing ``a[i, j, k, ...]`` for list/array-backed
  // models: lower to chained single-axis indexing `a[i][j][k]...`, one
  // axis at a time. Mixed slice/index tuples (e.g. `a[1:2, 0]`) are not
  // supported by the chained-list model and are rejected explicitly.
  if (
    !tuple_index_targets_list_model || !slice.contains("_type") ||
    slice["_type"] != "Tuple")
    return std::nullopt;

  if (
    !slice.contains("elts") || !slice["elts"].is_array() ||
    slice["elts"].empty())
    throw_numpy_multidim_index_error(*this, element);

  std::vector<nlohmann::json> idx_nodes;
  idx_nodes.reserve(slice["elts"].size());
  bool has_slice_dim = false;
  for (const auto &raw_idx : slice["elts"])
  {
    const nlohmann::json idx = normalize_bool_index_node(raw_idx);
    if (idx.contains("_type") && idx["_type"] == "Slice")
      has_slice_dim = true;
    idx_nodes.push_back(idx);
  }

  if (has_slice_dim)
    return try_dispatch_multidim_tuple_axes(array, element, idx_nodes);

  return try_dispatch_chained_axis_index(array, element, idx_nodes);
}

std::optional<exprt> python_converter::try_dispatch_fancy_list_index(
  const exprt &array,
  const nlohmann::json &slice,
  const nlohmann::json &element,
  bool tuple_index_targets_list_model)
{
  // Fancy/integer-array indexing ``a[[0, 2]]``: a literal index list
  // selects elements by position, resolved and bounds-checked at
  // conversion time (see python_list::build_fancy_index).
  if (
    !tuple_index_targets_list_model || !slice.contains("_type") ||
    slice["_type"] != "List" || !slice.contains("elts") ||
    !slice["elts"].is_array())
    return std::nullopt;

  std::vector<nlohmann::json> idx_elts(
    slice["elts"].begin(), slice["elts"].end());
  python_list list(*this, element);
  return list.build_fancy_index(array, idx_elts, element);
}

std::optional<exprt>
python_converter::try_dispatch_fancy_index_via_list_variable(
  const exprt &array,
  const nlohmann::json &slice,
  const nlohmann::json &element)
{
  // Fancy indexing through a variable holding a concrete literal
  // list of integers, e.g. `idx = [0, 2]; a[idx]`. `idx` is a plain
  // Python list (not a numpy int array), so it reaches here as the
  // list model's struct type rather than an array_typet. Resolve it
  // the same way build_bool_mask_row_select resolves a mask
  // variable: read its sole AST declaration and reuse
  // build_fancy_index, which already handles a literal list at the
  // subscript site (`a[[0, 2]]`).
  const std::string idx_name = slice["id"].get<std::string>();
  const locationt loc = get_location_from_decl(element);

  auto reject = [&](const std::string &reason) {
    std::ostringstream msg;
    msg << "TypeError: fancy indexing through a variable (a[idx]) " << reason;
    if (!loc.is_nil())
      msg << " at " << loc.get_file() << ":" << loc.get_line();
    throw std::runtime_error(msg.str());
  };

  // find_var_decl returns the first textual assignment in scope,
  // not necessarily the one reaching this use site; reject any
  // reassignment rather than risk resolving a stale index list.
  if (
    json_utils::has_multiple_assignments_in_scope(
      idx_name, current_func_name_, *ast_json))
    reject(
      "requires an index variable that is assigned exactly once "
      "(no reassignment) so its literal value can be resolved "
      "unambiguously");

  const nlohmann::json idx_decl =
    json_utils::find_var_decl(idx_name, current_func_name_, *ast_json);

  if (
    idx_decl.is_null() || !idx_decl.contains("value") ||
    idx_decl["value"].value("_type", "") != "List" ||
    !idx_decl["value"].contains("elts"))
    reject(
      "requires an index variable whose value is a concrete "
      "literal list of integers, e.g. idx = [0, 2]");

  std::vector<nlohmann::json> idx_elts(
    idx_decl["value"]["elts"].begin(), idx_decl["value"]["elts"].end());
  python_list list(*this, element);
  return list.build_fancy_index(array, idx_elts, element);
}

std::optional<exprt> python_converter::try_dispatch_bool_mask_variable_index(
  const exprt &array,
  const typet &array_type,
  const nlohmann::json &slice,
  const nlohmann::json &element,
  bool tuple_index_targets_list_model)
{
  // Boolean-mask indexing ``a[mask]``: when the index is a bare variable
  // reference whose static type is a bool array, filter `array` at
  // runtime to the elements where `mask` is True (NumPy fancy indexing).
  // Restricted to a simple Name index so the type can be checked without
  // re-evaluating a side-effecting expression later in this function.
  if (
    !tuple_index_targets_list_model || !slice.contains("_type") ||
    slice["_type"] != "Name")
    return std::nullopt;

  exprt mask_candidate = get_expr(slice);
  if (contains_cpp_throw(mask_candidate))
    return std::nullopt;

  typet mask_type = ns.follow(mask_candidate.type());
  // A mask parameter decays to pointer-to-whole-array
  // unwrap it the same way `array` is unwrapped below.
  if (mask_type.is_pointer())
  {
    typet pointed = ns.follow(mask_type.subtype());
    if (pointed.is_array())
    {
      mask_candidate = python_expr::build_dereference(mask_candidate, pointed);
      mask_type = std::move(pointed);
    }
  }
  if (mask_type.is_array())
  {
    if (
      is_bool_type(
        python_expr::scalar_probe_type(ns.follow(mask_type.subtype()))))
    {
      exprt mask_array = array;
      if (array_type.is_pointer())
      {
        typet pointed = ns.follow(array_type.subtype());
        if (pointed.is_array())
          mask_array = python_expr::build_dereference(array, pointed);
      }
      python_list list(*this, element);
      return list.build_bool_mask_index(mask_array, mask_candidate, element);
    }

    // Fancy/integer-array indexing through a variable (as opposed to
    // a literal index list, a[[0, 2]]) is not modelled yet; give an
    // explicit error instead of falling through to the generic
    // scalar-index path below, whose "not str" message is written
    // for a different mistake (string indices) and would be
    // confusing here.
    std::ostringstream msg;
    msg << "TypeError: fancy indexing with a non-boolean array is "
           "not supported; only boolean-mask indexing (a[mask]) and "
           "literal integer-list indexing (a[[i, j, ...]]) are "
           "supported for array indices";
    const locationt loc = get_location_from_decl(element);
    if (!loc.is_nil())
      msg << " at " << loc.get_file() << ":" << loc.get_line();
    throw std::runtime_error(msg.str());
  }

  // Fancy indexing through a variable holding a concrete literal
  // list of integers, e.g. `idx = [0, 2]; a[idx]`.
  if (type_handler::is_list_type(mask_type))
    return try_dispatch_fancy_index_via_list_variable(array, slice, element);

  return std::nullopt;
}

std::optional<exprt> python_converter::try_dispatch_dunder_getitem(
  const nlohmann::json &element,
  const nlohmann::json &slice,
  const exprt &receiver)
{
  // Handle object subscripting through __getitem__:
  //   obj[key] -> obj.__getitem__(key)
  if (!has_dunder_method(element["value"], "__getitem__"))
    return dispatch_item_dunder_by_type(
      receiver,
      element["value"],
      "__getitem__",
      nlohmann::json::array({slice}));

  const std::string class_name = instance_class_name(element["value"]);
  if (
    std::optional<nlohmann::json> bounds =
      model_slice_bounds(class_name, "__getitem_slice__", slice))
    return get_function_call(build_dunder_call(
      element["value"], "__getitem_slice__", *bounds, element));

  nlohmann::json args = nlohmann::json::array();
  args.push_back(slice);
  nlohmann::json call_node = build_dunder_call(
    element["value"],
    keyed_dunder_name(class_name, "__getitem__", slice),
    args,
    element);
  return get_function_call(call_node);
}

// Whether `node` is a name declared `Any`, as a for loop's tuple target
// variable is when the iterable's element type is unknown.
static bool is_declared_any(
  const nlohmann::json &node,
  const std::string &function,
  const nlohmann::json &ast)
{
  if (node.value("_type", "") != "Name")
    return false;
  const nlohmann::json decl =
    json_utils::find_var_decl(node.value("id", ""), function, ast);
  return decl.value("_type", "") == "AnnAssign" &&
         decl["annotation"].value("id", "") == "Any";
}

void python_converter::reject_scalar_subscript(
  const typet &array_type,
  const nlohmann::json &element) const
{
  // A void* value declared Any has no element type, so indexing it reads void
  // (#8358). A numpy value of unknown type is a void* too, but is not
  // declared Any, and its own lowering reads it.
  if (
    python_expr::is_void_pointer(array_type) &&
    is_declared_any(element["value"], current_func_name_, *ast_json))
    throw std::runtime_error(
      "subscripting a value whose type is not known is not supported");

  // Reject subscripting scalar numeric / boolean values up front. CPython
  // raises "TypeError: 'int'/'float'/'bool' object is not subscriptable";
  // the list handler below silently produces an unresolved-type value that
  // later trips the binop "Unsupported comparison with unresolved operand
  // type" error far from the actual mistake (e.g. when the user expects
  // a tuple from a Counter.most_common() result and chains a second
  // subscript onto an int).
  if (array_type.is_struct())
  {
    // A tuple with a bool member read from a list at a variable index keeps
    // the literal-derived layout, which no tuple lowering accepts (#12446).
    const struct_typet &st = to_struct_type(array_type);
    if (
      struct_name_of(st).empty() && st.get_component("element_0").is_not_nil())
      throw std::runtime_error(
        "unsupported: a tuple with a bool member read from a list at a "
        "variable index cannot be subscripted");
    return;
  }
  if (array_type.is_array() || array_type.is_pointer())
    return;
  const type2tc array_type2 = migrate_type(array_type);
  if (
    !is_bv_type(array_type2) && !is_floatbv_type(array_type2) &&
    !is_bool_type(array_type2))
    return;

  std::string type_name;
  if (is_bool_type(array_type2))
    type_name = "bool";
  else if (is_floatbv_type(array_type2))
    type_name = "float";
  else
    type_name = "int";

  std::ostringstream msg;
  msg << "TypeError: '" << type_name << "' object is not subscriptable";
  const locationt loc = get_location_from_decl(element);
  if (!loc.is_nil())
    msg << " at " << loc.get_file() << ":" << loc.get_line();
  throw std::runtime_error(msg.str());
}

// `(a * 2)[1]` over a parameter: symex cannot index the element-wise value
// in place, so it is bound to a temporary first.
exprt python_converter::materialize_numpy_arithmetic(
  const nlohmann::json &node,
  const exprt &value)
{
  if (
    node.value("_type", "") != "BinOp" || value.is_symbol() ||
    !value.type().is_array() || !current_block)
    return value;
  symbolt &tmp =
    create_tmp_symbol(node, "$elementwise$", value.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = get_location_from_decl(node);
  current_block->copy_to_operands(decl);
  code_assignt assign(symbol_expr(tmp), value);
  assign.location() = decl.location();
  current_block->copy_to_operands(assign);
  return symbol_expr(tmp);
}

/// `tagged[i]`: the character of the str the tag holds, with CPython's
/// negative index and IndexError. Where the tag holds anything else CPython
/// raises TypeError, reported as an unsupported property, which the SV-COMP
/// wrapper reads as unknown. A slice, or a place where no guard can run
/// ahead of the statement, stays refused.
std::optional<exprt> python_converter::try_index_tagged_str(
  exprt array,
  const nlohmann::json &element)
{
  if (!type_handler_.is_tagged_scalar_type(array.type()))
    return std::nullopt;
  if (
    !can_emit_runtime_guard() || element["slice"].value("_type", "") == "Slice")
    throw std::runtime_error(
      "slicing a dynamically-typed variable, or indexing it where it may not "
      "run, is not yet supported");

  const locationt location = get_location_from_decl(element);
  array =
    tuple_handler_->prepare_rhs_for_unpacking(element, array, *current_block);
  code_assertt check(
    dynamic_type_handler_.build_isinstance_check(array, "str", false));
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: indexing a dynamically-typed value that is not a str");
  current_block->copy_to_operands(check);

  const typet int_type = type_handler::python_int_typet();
  const exprt zero = from_integer(0, int_type);
  const exprt slice = get_expr(element["slice"]);
  if (type_utils::is_string_type(slice.type()))
    throw std::runtime_error(
      "indexing a dynamically-typed value with a str is not supported");
  const exprt index = python_expr::build_typecast(slice, int_type);
  const exprt length = python_expr::build_sub(
    python_expr::build_typecast(
      python_expr::build_member(array, "size", size_type()), int_type),
    from_integer(1, int_type),
    int_type);
  const exprt position = python_expr::build_if(
    python_expr::build_less_than(index, zero),
    python_expr::build_add(index, length, int_type),
    index);
  emit_guarded_raise(
    python_expr::build_or(
      python_expr::build_less_than(position, zero),
      python_expr::build_greater_equal(position, length)),
    "IndexError",
    "string index out of range",
    location);

  const typet chars = pointer_typet(char_type());
  typet element_type = char_type();
  type_utils::set_cpp_type(element_type, "char");
  return python_expr::build_dereference(
    python_expr::build_add(
      python_expr::build_typecast(
        python_expr::build_member(array, "value", pointer_typet(empty_typet())),
        chars),
      position,
      chars),
    element_type);
}

exprt python_converter::handle_subscript_expr(const nlohmann::json &element)
{
  // a.flat[i] (read): see try_build_flat_index_read's own comment for why
  // this needs to be special-cased ahead of the generic Subscript path.
  if (std::optional<exprt> flat_value = try_build_flat_index_read(element))
    return *flat_value;

  // An N-D strided view has no C array type, so its whole index chain is
  // lowered at once.
  {
    python_list list(*this, element);
    if (
      std::optional<exprt> strided = list.try_build_strided_view_index(element))
      return *strided;
  }

  if (std::optional<exprt> shape_dim = try_get_numpy_shape_subscript(element))
    return *shape_dim;

  exprt array;
  if (std::optional<exprt> early = resolve_subscript_base(element, array))
    return *early;
  array = materialize_numpy_arithmetic(element["value"], array);
  if (std::optional<exprt> tagged = try_index_tagged_str(array, element))
    return *tagged;

  // Indexing char(*)[0] would select a whole array per step.
  if (type_utils::is_optional_str_pointer(array.type()))
    array = typecast_exprt(array, gen_pointer_type(char_type()));

  if (
    std::optional<exprt> folded =
      try_fold_constant_string_slice(element, array))
    return *folded;

  const nlohmann::json &slice = element["slice"];
  typet array_type = ns.follow(array.type());
  typet array_type_for_dict;
  bool array_is_dict_pointer = false;
  unwrap_subscript_base_types(
    array, array_type, array_type_for_dict, array_is_dict_pointer, element);

  if (
    std::optional<exprt> tuple_result =
      try_dispatch_tuple_subscript(array, array_type, slice, element))
    return *tuple_result;

  // Boolean-mask row-selection result (build_bool_mask_row_select_symbolic):
  // a struct, not an array_typet, so it needs its own dispatch ahead of
  // the array/list handling below.
  if (python_list::is_bool_mask_rows_type(array_type))
  {
    python_list list(*this, element);
    return list.index_bool_mask_rows(array, slice, element);
  }

  if (
    std::optional<exprt> dict_result = try_dispatch_dict_subscript(
      array, array_type_for_dict, array_is_dict_pointer, element))
    return *dict_result;

  const bool tuple_index_targets_list_model =
    subscript_targets_list_model(array_type);

  if (
    std::optional<exprt> multidim_result = try_dispatch_multidim_tuple_index(
      array, array_type, slice, element, tuple_index_targets_list_model))
    return *multidim_result;

  if (
    std::optional<exprt> fancy_result = try_dispatch_fancy_list_index(
      array, slice, element, tuple_index_targets_list_model))
    return *fancy_result;

  if (
    std::optional<exprt> mask_result = try_dispatch_bool_mask_variable_index(
      array, array_type, slice, element, tuple_index_targets_list_model))
    return *mask_result;

  if (
    std::optional<exprt> dunder_result =
      try_dispatch_dunder_getitem(element, slice, array))
    return *dunder_result;

  reject_scalar_subscript(array_type, element);

  // Handle regular array/list subscripting
  python_list list(*this, element);
  return list.index(array, normalize_bool_index_node(slice));
}

/// A field holding a bound method is only called: read as a value it would
/// lose the receiver a call passes again (#8370).
void python_converter::reject_bound_method_read(const nlohmann::json &element)
{
  const std::string &attr = element["attr"].get_ref<const std::string &>();
  const attribute_functions *held = function_attribute(attr);
  if (!is_converting_lhs && held && held->bound)
    throw std::runtime_error(
      "reading attribute '" + attr +
      "', which holds a bound method, as a value is not supported");
}

/// `obj.m` for a method `m` is a bound method, which has no value here.
void python_converter::reject_method_value(
  const std::string &class_name,
  const std::string &m) const
{
  const auto mro = class_mro(class_name);
  if (mro && std::any_of(mro->begin(), mro->end(), [&](const auto &cls) {
        return class_binds_name(cls, m);
      }))
    throw std::runtime_error(
      "using method '" + class_name + "." + m +
      "' as a value is not supported");
}

std::string
python_converter::builtin_method_read(const nlohmann::json &element) const
{
  if (
    element.value("_type", "") != "Attribute" ||
    element["value"].value("_type", "") != "Name")
    return "";
  const std::string type = type_handler_.get_stable_var_type(
    element["value"]["id"].get<std::string>());
  const std::string attr = element["attr"].get<std::string>();
  return type_utils::has_public_method(type, attr) ? type + "." + attr : "";
}

/// Whether the expression statement @p value has no effect: a yield, which the
/// preprocessor inlines into assignments, or a method read it drops, as in
/// `a.append`.
bool python_converter::has_no_effect(const nlohmann::json &value) const
{
  return value["_type"] == "Yield" || !builtin_method_read(value).empty();
}

/// A bound method of a builtin type has no value here.
void python_converter::reject_builtin_method_value(
  const nlohmann::json &element) const
{
  const std::string method = builtin_method_read(element);
  if (!method.empty())
    throw std::runtime_error(
      "using method '" + method + "' as a value is not supported");
}

// Whether `node` contains a `self.<attr>` access.
static bool
mentions_self_attribute(const nlohmann::json &node, const std::string &attr)
{
  if (
    node.is_object() && node.value("_type", "") == "Attribute" &&
    node.value("attr", "") == attr && node["value"].value("id", "") == "self")
    return true;
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      if (mentions_self_attribute(child, attr))
        return true;
  return false;
}

// Whether a class body assigns `attr` as a class attribute.
static bool
assigns_class_attribute(const nlohmann::json &body, const std::string &attr)
{
  for (const auto &stmt : body)
  {
    const nlohmann::json targets = stmt.value("_type", "") == "Assign"
                                     ? stmt["targets"]
                                   : stmt.value("_type", "") == "AnnAssign"
                                     ? nlohmann::json::array({stmt["target"]})
                                     : nlohmann::json::array();
    for (const auto &t : targets)
      if (t.value("id", "") == attr)
        return true;
  }
  return false;
}

// Whether `class_name` or a class it derives from binds `attr` itself. A
// builtin exception binds only `args` and dunder attributes. Any other class
// not defined in this module, such as an imported one, is assumed to.
static bool class_binds_attribute(
  const nlohmann::json &ast,
  const std::string &class_name,
  const std::string &attr)
{
  if (class_name == "object")
    return false;
  if (type_utils::is_python_exceptions(class_name))
    return attr == "args" || attr.starts_with("__");
  for (const auto &stmt : ast["body"])
  {
    if (
      stmt.value("_type", "") != "ClassDef" ||
      stmt.value("name", "") != class_name)
      continue;
    if (
      assigns_class_attribute(stmt["body"], attr) ||
      mentions_self_attribute(stmt["body"], attr))
      return true;
    for (const auto &base : stmt["bases"])
      if (class_binds_attribute(ast, base.value("id", ""), attr))
        return true;
    return false;
  }
  return true;
}

// Collects in @p nested the attributes stored on `self` in @p node below the
// top level of a method body, and in @p top those stored at it.
static void collect_self_stores(
  const nlohmann::json &node,
  bool at_top,
  std::set<std::string> &top,
  std::set<std::string> &nested)
{
  if (!node.is_structured())
    return;
  if (
    node.is_object() && node.value("_type", "") == "Attribute" &&
    node["value"].value("id", "") == "self" &&
    node.value("ctx", nlohmann::json()).value("_type", "") != "Load")
    (at_top ? top : nested).insert(node.value("attr", ""));
  // The statements of a block below the method body are nested.
  const bool block = node.is_object() && node.contains("body");
  for (const auto &child : node)
    collect_self_stores(child, at_top && !block, top, nested);
}

// Whether @p node reads `self.<attr>`: loads it, or is an augmented assignment
// to it, which reads it before the store.
static bool
reads_self_attribute(const nlohmann::json &node, const std::string &attr)
{
  if (!node.is_structured())
    return false;
  const auto is_self_attr = [&attr](const nlohmann::json &e) {
    return e.is_object() && e.value("_type", "") == "Attribute" &&
           e.value("attr", "") == attr && e["value"].value("id", "") == "self";
  };
  if (
    node.is_object() &&
    ((node.value("_type", "") == "AugAssign" && is_self_attr(node["target"])) ||
     (is_self_attr(node) &&
      node.value("ctx", nlohmann::json()).value("_type", "") == "Load")))
    return true;
  for (const auto &child : node)
    if (reads_self_attribute(child, attr))
      return true;
  return false;
}

// The int, float and bool class attributes the body of @p class_node binds
// before its `__init__`, each with its annotation, that the `__init__` reads
// through `self` before a statement at the top of its body stores them. Such a
// read finds the class attribute, as the instance has none of its own yet
// (#13049).
static std::vector<std::pair<std::string, std::string>>
class_attrs_read_in_init(const nlohmann::json &class_node)
{
  std::vector<std::pair<std::string, std::string>> attrs;
  const nlohmann::json &body = class_node["body"];
  const auto init =
    std::find_if(body.begin(), body.end(), [](const nlohmann::json &stmt) {
      return stmt.value("_type", "") == "FunctionDef" &&
             stmt.value("name", "") == "__init__";
    });
  if (init == body.end())
    return attrs;
  for (auto stmt = body.begin(); stmt != init; ++stmt)
  {
    if (stmt->value("_type", "") != "AnnAssign")
      continue;
    const std::string attr = (*stmt)["target"].value("id", "");
    const std::string type = (*stmt)["annotation"].value("id", "");
    if (type != "int" && type != "float" && type != "bool")
      continue;
    for (const auto &init_stmt : (*init)["body"])
    {
      if (reads_self_attribute(init_stmt, attr))
      {
        attrs.emplace_back(attr, type);
        break;
      }
      std::set<std::string> top;
      std::set<std::string> nested;
      collect_self_stores(init_stmt, true, top, nested);
      if (top.contains(attr))
        break;
    }
  }
  return attrs;
}

// Adds to @p clazz, the class @p class_name, the presence flag `<attr>$set`.
static void add_presence_flag(
  struct_typet &clazz,
  const std::string &class_name,
  const std::string &attr)
{
  const std::string flag = attr + "$set";
  if (!clazz.has_component(flag))
    clazz.components().push_back(
      python_frontend::build_component(class_name, flag, bool_type()));
}

// Gives each class attribute that `__init__` of @p class_node reads before it
// stores it a presence flag, so that the read finds the class attribute, and
// the field the flag guards where only an augmented assignment stores it
// (#13049).
void python_converter::flag_class_attrs_read_in_init(
  const nlohmann::json &class_node,
  struct_typet &clazz)
{
  const std::string class_name = class_node.value("name", "");
  for (const auto &[attr, type] : class_attrs_read_in_init(class_node))
  {
    if (!clazz.has_component(attr))
      clazz.components().push_back(
        python_frontend::build_component(
          class_name, attr, type_handler_.get_typet(type)));
    add_presence_flag(clazz, class_name, attr);
  }
}

// Adds to @p clazz a presence flag `<attr>$set` for each attribute that
// `__init__` of @p class_node stores on `self` only inside a block and that
// nothing else binds: no other method and no base. An instance whose
// constructor took no such path lacks the attribute, and a read of it raises
// AttributeError (#10587), or reads the class attribute it would have
// shadowed (#10588). A class attribute `__init__` reads through `self` before
// storing it gets one too (#13049).
void python_converter::add_presence_flags(
  const nlohmann::json &class_node,
  struct_typet &clazz)
{
  std::set<std::string> top;
  std::set<std::string> nested;
  std::set<std::string> elsewhere;
  for (const auto &method : class_node["body"])
  {
    if (method.value("_type", "") != "FunctionDef")
      continue;
    if (method.value("name", "") == "__init__")
      for (const auto &stmt : method["body"])
        collect_self_stores(stmt, true, top, nested);
    else
      collect_self_stores(method["body"], true, elsewhere, elsewhere);
  }
  const std::string class_name = class_node.value("name", "");
  auto add_flag = [&](const std::string &attr) {
    add_presence_flag(clazz, class_name, attr);
  };
  flag_class_attrs_read_in_init(class_node, clazz);
  // A subclass that skips this class's __init__ lacks these (#11152).
  for (const std::string &attr :
       class_node.value("esbmc_presence_flagged", std::vector<std::string>{}))
    add_flag(attr);
  for (const std::string &attr : outside_stored_class_attrs(class_node))
    add_flag(attr);
  for (const std::string &attr : nested)
  {
    if (top.contains(attr) || elsewhere.contains(attr))
      continue;
    // A class attribute is read where the instance has not shadowed it,
    // which needs the class found by name.
    if (
      assigns_class_attribute(class_node["body"], attr) &&
      json_utils::find_class((*ast_json)["body"], class_name).empty())
      continue;
    bool base_binds = false;
    for (const auto &base : class_node["bases"])
      base_binds |=
        class_binds_attribute(*ast_json, base.value("id", ""), attr);
    if (!base_binds)
      add_flag(attr);
  }
}

// The presence flag of the attribute @p member reads, or nil when it has none.
exprt python_converter::presence_flag_of(const exprt &member) const
{
  if (!member.is_member())
    return nil_exprt();
  const exprt &object = to_member_expr(member).struct_op();
  const typet followed = ns.follow(object.type());
  const std::string flag =
    to_member_expr(member).get_component_name().as_string() + "$set";
  if (!followed.is_struct() || !to_struct_type(followed).has_component(flag))
    return nil_exprt();
  return member_exprt(object, flag, bool_type());
}

// A read of an attribute with a presence flag raises AttributeError where
// the flag is clear (#10587).
exprt python_converter::guard_presence_flagged_read(
  const nlohmann::json &element,
  const exprt &expr)
{
  if (is_converting_lhs || element.value("_type", "") != "Attribute")
    return expr;
  const exprt flag = presence_flag_of(expr);
  if (flag.is_nil() || in_rhs_type_probe_)
    return expr;
  const exprt shadowed = read_unless_shadowed(expr, flag);
  if (shadowed.is_not_nil())
    return shadowed;
  const typet object_type = ns.follow(to_member_expr(expr).struct_op().type());
  const std::string class_name = class_name_of(object_type);
  emit_guarded_raise(
    not_exprt(flag),
    "AttributeError",
    "'" + class_name + "' object has no attribute '" +
      element.value("attr", "") + "'",
    get_location_from_decl(element));
  return expr;
}

// `flag ? member : C.attr` for the class attribute C.attr an instance that
// has not shadowed it reads (#10588), or nil when the class has none.
exprt python_converter::read_unless_shadowed(
  const exprt &member,
  const exprt &flag)
{
  const typet object_type =
    ns.follow(to_member_expr(member).struct_op().type());
  const symbolt *shadowed = find_class_attribute_symbol(
    class_name_of(object_type),
    to_member_expr(member).get_component_name().as_string());
  return shadowed ? exprt(if_exprt(
                      flag,
                      member,
                      typecast_exprt(symbol_expr(*shadowed), member.type())))
                  : exprt(nil_exprt());
}

// Sets the presence flag of an attribute store. The field first takes the
// value a read gives, as the stored value may read it (#8267).
void python_converter::set_presence_flag(
  const exprt &lhs,
  const nlohmann::json &ast_node,
  codet &target_block)
{
  const exprt flag = presence_flag_of(lhs);
  if (flag.is_nil())
    return;
  const locationt location = get_location_from_decl(ast_node);
  const exprt current = read_unless_shadowed(lhs, flag);
  if (current.is_not_nil())
  {
    code_assignt materialise(lhs, current);
    materialise.location() = location;
    target_block.copy_to_operands(materialise);
  }
  code_assignt assign(flag, true_exprt());
  assign.location() = location;
  target_block.copy_to_operands(assign);
}

// A constructor first clears the presence flags of its class: no attribute
// they guard is set before its store runs.
void python_converter::clear_presence_flags(const code_typet &type, exprt &body)
  const
{
  if (type.return_type().id() != "constructor" || type.arguments().empty())
    return;
  const symbolt *cls = symbol_table_.find_symbol("tag-" + current_class_name_);
  if (!cls || !is_struct_type(migrate_symbol_type(*cls)))
    return;
  const exprt::operandst clears = presence_flag_clears(
    to_struct_type(cls->get_type()),
    symbol_exprt(
      type.arguments().front().get_identifier(),
      type.arguments().front().type()));
  body.operands().insert(body.operands().begin(), clears.begin(), clears.end());
}

// Assignments that clear each presence flag of @p clazz in `*self`.
exprt::operandst python_converter::presence_flag_clears(
  const struct_typet &clazz,
  const exprt &self)
{
  exprt::operandst clears;
  for (const auto &component : clazz.components())
  {
    const std::string name = component.get_name().as_string();
    if (name.size() > 4 && name.ends_with("$set"))
      clears.push_back(code_assignt(
        member_exprt(
          python_expr::build_dereference(self, clazz), name, bool_type()),
        false_exprt()));
  }
  return clears;
}

// A store `obj.attr = v` from outside the class, of an attribute the class
// never binds, made on only some paths: a later read on another path raises
// AttributeError in CPython, which the instance's struct cannot tell apart
// from a read of the stored value. Refuse it (#8632).
void python_converter::reject_attribute_added_on_some_paths(
  const std::string &receiver,
  const std::string &class_name,
  const std::string &attr) const
{
  if (
    receiver == "self" || block_nesting_ == function_body_depth_ + 1 ||
    class_name.empty() || class_binds_attribute(*ast_json, class_name, attr))
    return;
  throw std::runtime_error(
    "unsupported: attribute '" + attr + "' is added to a '" + class_name +
    "' instance on only some paths; reading it on another path would raise "
    "AttributeError, which is not modelled");
}

// Forms converted before the expression-type switch: the walrus operator
// `(target := value)`, which binds as a side effect and is not in the
// expression-type map; an expression the converter already built and
// referenced from synthesized source; and reads through an np.nditer (an
// attribute or operand of the iterator, a name bound to what it yields).
std::optional<exprt>
python_converter::try_numpy_attribute_expr(const nlohmann::json &element)
{
  const nlohmann::json &value = element["value"];
  const std::string kind = value.value("_type", "");
  if (kind == "Attribute")
    return try_get_numpy_storage_attr(
      value, element["attr"].get<std::string>());
  if (kind != "BinOp" || !is_numpy_valued_node(value))
    return std::nullopt;
  // The operation runs once, and its array answers like any other.
  nlohmann::json attribute = element;
  attribute["value"] = bind_to_fresh_name(value, "ESBMC_numpy_operand_");
  return get_expr(attribute);
}

std::optional<exprt>
python_converter::get_intercepted_expr(const nlohmann::json &element)
{
  if (!element.is_object())
    return std::nullopt;
  const std::string type = element.value("_type", "");
  if (type == "NamedExpr")
    return get_named_expr(element);
  if (type == "EsbmcExpr")
    return prebuilt_exprs_.at(element["slot"].get<std::size_t>());
  if (type == "Attribute")
    if (auto attribute = try_numpy_attribute_expr(element))
      return attribute;
  if (numpy_nditers_.empty())
    return std::nullopt;
  numpy_nditer nditer(*this);
  if (type == "Attribute")
    return nditer.attribute(element);
  if (type == "Subscript")
    return nditer.subscript(element);
  if (type != "Name")
    return std::nullopt;
  if (
    numpy_nditers_.contains(
      numpy_nditer::key(current_func_name_, element["id"].get<std::string>())))
    throw std::runtime_error(
      "TypeError: a numpy.nditer() object used as a value is not supported");
  return nditer.read_item(element);
}

// `x.__class__` reads as type(x); `<class object>.__name__` folds to the
// class's name. Nil for any other attribute.
exprt python_converter::get_class_dunder_attribute(
  const nlohmann::json &element)
{
  if (is_converting_lhs)
    return nil_exprt();
  if (element["attr"] == "__class__")
    return get_class_attribute(element);
  if (element["attr"] != "__name__")
    return nil_exprt();
  const exprt name = get_class_name(element["value"]);
  return name.is_nil() ? get_function_name(element["value"]) : name;
}

exprt python_converter::get_class_attribute(const nlohmann::json &element)
{
  nlohmann::json call = element;
  call.erase("attr");
  call.erase("value");
  call.erase("ctx");
  call["_type"] = "Call";
  call["func"] = {
    {"_type", "Name"}, {"id", "type"}, {"ctx", {{"_type", "Load"}}}};
  call["args"] = nlohmann::json::array({element["value"]});
  call["keywords"] = nlohmann::json::array();
  const auto saved_compared = type_compared_operands_;
  for (const nlohmann::json *&operand : type_compared_operands_)
    if (operand == &element)
      operand = &call;
  exprt result = get_expr(call);
  type_compared_operands_ = saved_compared;
  return result;
}

// Nil unless @p value is `x.__class__` or type(x).
exprt python_converter::get_class_name(const nlohmann::json &value)
{
  const bool names_class =
    (value["_type"] == "Attribute" && value["attr"] == "__class__") ||
    (value["_type"] == "Call" && value["func"]["_type"] == "Name" &&
     value["func"]["id"] == "type");
  if (!names_class)
    return nil_exprt();
  const exprt caught = caught_class_name(value);
  if (caught.is_not_nil())
    return caught;
  const exprt cls = get_expr(value);
  const std::string name = cls.get_string("value");
  const nlohmann::json &body = (*ast_json)["body"];
  const bool spelled_as_written =
    (!is_hoisted_class(name) &&
     !json_utils::find_class(body, name).is_null()) ||
    type_utils::is_type_identifier(name) ||
    type_utils::is_python_exceptions(name) || name == "NoneType";
  if (!is_class_object(cls) || !spelled_as_written)
    throw std::runtime_error(
      "__name__ of a class not known statically is not supported");
  return string_builder_->build_string_literal(name);
}

// A class nested in Outer is hoisted as Outer__Inner, which is not its
// __name__.
bool python_converter::is_hoisted_class(const std::string &name) const
{
  const size_t outer_end = name.rfind("__");
  return outer_end != std::string::npos && outer_end > 0 &&
         !json_utils::find_class((*ast_json)["body"], name.substr(0, outer_end))
            .is_null();
}

// The __name__ of type(e) or e.__class__ in @p value, with e the variable of
// an enclosing except clause, which may hold a subclass of the clause's class
// (#13730). Nil for any other operand.
exprt python_converter::caught_class_name(const nlohmann::json &value)
{
  const bool is_call = value["_type"] == "Call";
  if (is_call && value["args"].size() != 1)
    return nil_exprt();
  const nlohmann::json &operand = is_call ? value["args"][0] : value["value"];
  if (operand.value("_type", "") != "Name")
    return nil_exprt();
  return exception_handler_->caught_class_text(
    get_expr(operand), [&](const std::string &name) {
      if (is_hoisted_class(name))
        throw std::runtime_error(
          "__name__ of a class not known statically is not supported");
      return name;
    });
}

// A function value whose `__name__` get_function_name could not fold.
static void
reject_function_name_read(const typet &type, const std::string &attr_name)
{
  if (type.is_code() && attr_name == "__name__")
    throw std::runtime_error(
      "__name__ of a function not known statically is not supported");
}

void python_converter::reject_model_private_name(
  const std::string &name,
  const std::string &file) const
{
  if (
    name.starts_with('_') && !name.starts_with("__") &&
    model_path::in_sklearn_model(file) &&
    !model_path::in_models(current_python_file))
    throw std::runtime_error(
      "'" + name + "' of an operational model is not visible to the program");
}

void python_converter::reject_model_private_attribute(
  const typet &object_type,
  const std::string &attr_name) const
{
  const typet &followed = ns.follow(object_type);
  if (!followed.is_struct())
    return;
  const symbolt *class_symbol =
    symbol_table_.find_symbol("tag-" + class_name_of(followed));
  if (class_symbol)
    reject_model_private_name(
      attr_name, class_symbol->location.get_file().as_string());
}

// `f.__name__` when the one binding of `f` is a module-level def or lambda
// ahead of the read. Nil otherwise.
exprt python_converter::get_function_name(const nlohmann::json &value)
{
  if (value.value("_type", "") != "Name")
    return nil_exprt();
  const std::string name = value["id"].get<std::string>();
  const nlohmann::json &body = (*ast_json)["body"];
  if (dynamic_type_detail::count_bindings(body, name) != 1)
    return nil_exprt();
  for (const auto &stmt : body)
  {
    const nlohmann::json *assigned =
      dynamic_type_detail::assigned_value_at(stmt, name);
    const bool is_def = stmt.value("_type", "") == "FunctionDef" &&
                        stmt.value("name", "") == name;
    const bool is_lambda = assigned && assigned->value("_type", "") == "Lambda";
    if (
      (is_def || is_lambda) &&
      stmt.value("lineno", 0) < value.value("lineno", 0))
    {
      // The preprocessor renames a def `f` to `f__esbmc_<why>`.
      const std::string written = name.substr(0, name.find("__esbmc_"));
      return string_builder_->build_string_literal(
        is_def ? written : "<lambda>");
    }
  }
  return nil_exprt();
}

/// Whether the class \p name is a builtin exception or derives from one.
static bool
is_exception_class(const std::string &name, const nlohmann::json &ast)
{
  if (type_utils::is_python_exceptions(name))
    return true;
  const nlohmann::json cls = json_utils::find_class(ast["body"], name);
  if (!cls.is_object())
    return false;
  for (const auto &base : cls.value("bases", nlohmann::json::array()))
    if (
      base.value("_type", "") == "Name" &&
      is_exception_class(base["id"].get<std::string>(), ast))
      return true;
  return false;
}

/// The arguments of `E(...)` when \p node names a variable bound once in its
/// scope, by `name = E(...)` for a builtin exception E called without
/// keywords. Null otherwise.
nlohmann::json
python_converter::builtin_exception_args(const nlohmann::json &node) const
{
  if (node.value("_type", "") != "Name")
    return nullptr;
  const std::string var = node["id"].get<std::string>();
  const nlohmann::json function = json_utils::find_function_by_path(
    *ast_json, json_utils::split_function_path(current_func_name_));
  const nlohmann::json &scope =
    function.is_object() && json_utils::count_name_bindings(function, var)
      ? function
      : *ast_json;
  const nlohmann::json decl =
    json_utils::find_var_decl(var, current_func_name_, *ast_json);
  const nlohmann::json *value = json_utils::plain_assigned_value(decl, var);
  if (
    json_utils::count_name_bindings(scope, var) != 1 || !value ||
    value->value("_type", "") != "Call" ||
    !type_utils::is_python_exceptions((*value)["func"].value("id", "")) ||
    !(*value)["keywords"].empty())
    return nullptr;
  return (*value)["args"];
}

/// Whether \p arg is a literal such as `"x"`, `1` or `-1`: reading it again
/// later gives the value it had when the exception was built.
static bool is_literal_argument(const nlohmann::json &arg)
{
  const std::string type = arg.value("_type", "");
  if (type == "UnaryOp")
    return arg["operand"].value("_type", "") == "Constant";
  return type == "Constant";
}

/// Reading \p element, `obj.attr` for an attribute the class \p class_name
/// does not define: AttributeError, except for `args` on an exception. The
/// model keeps only an exception's message, so `args` is read only for one
/// built from literals, or from one f-string, whose text is the message
/// (#12543); any other `args` read is refused.
exprt python_converter::read_undefined_attribute(
  const nlohmann::json &element,
  const std::string &class_name,
  const std::string &attr_name)
{
  if (attr_name != "args" || !is_exception_class(class_name, *ast_json))
    return get_exception_handler().gen_exception_raise(
      "AttributeError",
      "'" + class_name + "' object has no attribute '" + attr_name + "'");
  nlohmann::json elts = type_utils::is_python_exceptions(class_name)
                          ? builtin_exception_args(element["value"])
                          : nullptr;
  if (
    elts.is_array() && elts.size() == 1 &&
    elts[0].value("_type", "") == "JoinedStr")
  {
    // The f-string's text is fixed when the exception is built.
    elts[0] = element;
    elts[0]["attr"] = "message";
  }
  else if (
    !elts.is_array() ||
    !std::all_of(elts.begin(), elts.end(), is_literal_argument))
    throw std::runtime_error(
      "Reading an exception's args is supported only on a name bound once to "
      "a builtin exception built from literals or one f-string");
  nlohmann::json args = {
    {"_type", "Tuple"}, {"elts", elts}, {"ctx", {{"_type", "Load"}}}};
  copy_location_fields_from_decl(element, args);
  return get_expr(args);
}

// `module.member` for an imported module, unless a local binding shadows the
// module name (e.g. a parameter named `node` when `from node import Node` is
// in scope): Python's scoping rules give the local precedence. Nil otherwise.
exprt python_converter::get_module_member(
  const std::string &var_name,
  const nlohmann::json &element)
{
  if (!is_imported_module(var_name))
    return nil_exprt();

  symbol_id sid = create_symbol_id();
  sid.set_object(var_name);
  if (find_symbol(sid.to_string()))
    return nil_exprt();
  // Function/method bodies can access module-level names via fallback.
  sid.set_function("");
  if (find_symbol(sid.to_string()))
    return nil_exprt();
  // Also probe the root-global form used by some frontend-generated IDs.
  if (find_symbol(sid.global_to_string()))
    return nil_exprt();

  std::string attr_name = element["attr"].get<std::string>();
  std::string module_path = imported_modules[var_name];

  // Construct symbol ID for module member: py:module_path@member_name
  symbol_id module_sid(module_path, "", "");
  module_sid.set_object(attr_name);

  symbolt *symbol = find_symbol(module_sid.to_string());
  if (!symbol)
  {
    // `dt = np.int8` binds a dtype; only its spelling is ever read, by
    // extract_numpy_dtype_name through the binding.
    if (
      is_imported_numpy_module_alias(*ast_json, var_name) &&
      numpy_dtype_from_name(attr_name))
    {
      nlohmann::json spelling = {{"_type", "Constant"}, {"value", attr_name}};
      return get_expr(spelling);
    }
    throw std::runtime_error(
      fmt::format(
        "Module member '{}' not found in module '{}'", attr_name, var_name));
  }
  return symbol_expr(*symbol);
}

exprt python_converter::get_expr(const nlohmann::json &element)
{
  get_expr_depth_guard depth_guard(*this);

  reject_subscript_of_unmodelled_method(element);

  // Walrus operator `(target := value)` — assign as a side effect, evaluate to
  // the bound value. Handled before the type switch since NamedExpr is not in
  // the expression-type map.
  if (std::optional<exprt> intercepted = get_intercepted_expr(element))
    return *intercepted;

  // A walrus in a ternary branch (`a if c else b`) is evaluated conditionally,
  // but get_named_expr binds unconditionally. Refuse with a clean diagnostic
  // here (before type inference) rather than return an unsound verdict. The
  // ternary test is always evaluated, so a walrus there stays supported.
  if (
    element.is_object() && element.value("_type", "") == "IfExp" &&
    ((element.contains("body") && contains_named_expr(element["body"])) ||
     (element.contains("orelse") && contains_named_expr(element["orelse"]))))
    throw std::runtime_error(
      "Walrus operator ':=' in a conditional expression is not supported");

  exprt expr;

  ExpressionType type = expression_type(element);

  switch (type)
  {
  case ExpressionType::UNARY_OPERATION:
  {
    expr = get_unary_operator_expr(element);
    break;
  }
  case ExpressionType::BINARY_OPERATION:
  {
    expr = get_binary_operator_expr(element);
    break;
  }
  case ExpressionType::LOGICAL_OPERATION:
  {
    expr = get_logical_operator_expr(element);
    break;
  }
  case ExpressionType::LITERAL:
  {
    if (dict_handler_->is_dict_literal(element))
    {
      expr = dict_handler_->get_dict_literal(element);
      break;
    }

    if (element["_type"] == "DictComp")
    {
      expr = dict_handler_->get_dict_comprehension(element);
      break;
    }

    expr = get_literal(element);
    break;
  }
  case ExpressionType::LIST:
  {
    // For now, treat set literals such as lists
    // Store elements in order they appear (order doesn't matter for sets)
    if (element["_type"] == "Set")
    {
      python_set set_handler(*this, element);
      expr = set_handler.get();
      break;
    }

    // Handle generator expressions
    if (element["_type"] == "GeneratorExp")
    {
      python_list list(*this, element);
      expr = list.handle_comprehension(element);
      break;
    }

    // Check if we should use static arrays (for numpy and similar operations)
    if (build_static_lists)
    {
      typet size = type_handler_.get_typet(element["elts"]);
      expr = get_static_array(element, size);
      break;
    }

    // List handling (dynamic lists)
    python_list list(*this, element);
    expr = list.get();
    break;
  }
  case ExpressionType::CLASS_MRO:
    expr = class_mro_tuple(element);
    break;
  case ExpressionType::VARIABLE_REF:
  {
    std::string var_name;
    bool is_class_attr = false;
    if (element["_type"] == "Name")
    {
      var_name = element["id"].get<std::string>();
      // Handle type identifiers (int, str, float, bool, etc.)
      if (type_utils::is_type_identifier(var_name))
      {
        expr = make_class_object(var_name);
        break;
      }
    }
    else if (element["_type"] == "Attribute")
    {
      reject_bound_method_read(element);
      if (exprt cls = get_class_dunder_attribute(element); cls.is_not_nil())
      {
        expr = std::move(cls);
        break;
      }
      // Resolve `<base>.<attr>` after unwrapping Optional[T] /
      // pointer-to-struct / complex types. Returns nil if the attribute cannot
      // be resolved.
      auto resolve_member_on_base = [this](
                                      exprt base_expr,
                                      const nlohmann::json &base_node,
                                      const std::string &attr_name) -> exprt {
        // `make().x` reads off a call statement, which a member expression
        // cannot hold; as a side effect the call is hoisted (#8925).
        base_expr = to_value_expr(base_expr, ns);
        typet base_type = base_expr.type();
        if (base_type.is_pointer())
          base_type = base_type.subtype();
        if (base_type.id() == "symbol")
          base_type = ns.follow(base_type);

        // Unwrap Optional[T] before attribute access.
        if (type_utils::is_optional_struct(base_type))
        {
          const struct_typet &opt_st = to_struct_type(base_type);
          if (opt_st.has_component("value") && !opt_st.has_component(attr_name))
          {
            guard_attribute_on_none(base_expr, attr_name, base_node);
            const typet &inner_raw = opt_st.get_component("value").type();
            // V.3: build the (optional) dereference of the base directly in
            // IREP2 instead of staging a legacy "dereference" node and
            // re-migrating it; byte-identical (migrate of the legacy node is
            // exactly dereference2tc(migrate_type(subtype), migrate(base))).
            expr2tc ob2;
            migrate_expr(base_expr, ob2);
            if (base_expr.type().is_pointer())
              ob2 =
                dereference2tc(migrate_type(base_expr.type().subtype()), ob2);
            base_expr = migrate_expr_back(
              member2tc(migrate_type(inner_raw), ob2, "value"));
            base_type = inner_raw;
            if (base_type.is_pointer())
              base_type = base_type.subtype();
            if (base_type.id() == "symbol")
              base_type = ns.follow(base_type);
          }
        }

        // Unwrap pointer-to-struct so the struct component lookup succeeds.
        if (base_type.is_pointer())
        {
          typet pointed_to = base_type.subtype();
          if (pointed_to.id() == "symbol")
            pointed_to = ns.follow(pointed_to);
          if (pointed_to.is_struct())
            base_type = std::move(pointed_to);
        }

        // Delegate complex attribute access (.real, .imag) to the handler.
        if (is_complex_type(base_type))
        {
          exprt result =
            complex_handler_.handle_attribute_access(base_expr, attr_name);
          if (!result.is_nil())
            return result;
        }

        if (
          std::optional<exprt> numpy_shape_attr =
            try_get_numpy_value_shape_attr(base_expr, base_node, attr_name))
          return *numpy_shape_attr;

        if (base_type.is_struct())
        {
          const struct_typet &struct_type = to_struct_type(base_type);
          if (struct_type.has_component(attr_name))
          {
            const typet &attr_type =
              struct_type.get_component(attr_name).type();
            typet clean_type = clean_attribute_type(attr_type);
            // V.1k step-2 hypothesis: build member2t with the (possibly
            // symbol-typed) source permitted by the step-1 relaxation, then
            // back-migrate to the legacy body so the EXISTING adjust + goto
            // -convert resolves it as today. No converter-side ns.follow.
            // V.3: the (optional) base dereference is built directly in IREP2
            // rather than staged as a legacy "dereference" node and re-migrated
            // (byte-identical to migrate of that node).
            expr2tc src2;
            migrate_expr(base_expr, src2);
            if (base_expr.type().is_pointer())
              src2 =
                dereference2tc(migrate_type(base_expr.type().subtype()), src2);
            return attribute_member(src2, clean_type, attr_name);
          }
          // No instance member: read the class attribute, never write it.
          // The receiver is dropped, so only a symbol qualifies (e.g. the
          // temporary a constructor call is hoisted into); dropping a call
          // left in the expression would lose its effects.
          if (!is_converting_lhs && base_expr.is_symbol())
            if (
              symbolt *class_attr = find_class_attribute_symbol(
                struct_name_of(base_type).as_string(), attr_name))
              return symbol_expr(*class_attr);
        }

        return read_property(base_expr, attr_name, base_node);
      };

      // Handle nested attribute chain (e.g., self.b.a)
      if (element["value"]["_type"] == "Attribute")
      {
        exprt base_expr = get_expr(element["value"]);
        const std::string &attr_name = element["attr"].get<std::string>();

        typet base_type = base_expr.type();
        if (base_type.is_pointer())
          base_type = base_type.subtype();
        if (base_type.id() == "symbol")
        {
          build_forward_class(base_type);
          base_type = ns.follow(base_type);
        }

        // Handle enum member attribute access before the general struct path.
        // e.g., TrafficLight.RED.value  -> the integer value of the member
        // e.g., TrafficLight.RED.name   -> a constant char-array string literal
        //
        // We handle this first so that .name always returns a constant array
        // (enabling reliable constant-folding in string comparisons) even after
        // enum members have been re-typed as their enclosing struct.
        if (
          element["value"].is_object() && element["value"].contains("value") &&
          element["value"]["value"].is_object() &&
          element["value"]["value"].contains("_type") &&
          element["value"]["value"]["_type"] == "Name" &&
          element["value"].contains("attr"))
        {
          const std::string class_name =
            element["value"]["value"]["id"].get<std::string>();
          const std::string member_name =
            element["value"]["attr"].get<std::string>();

          if (python_frontend::is_enum_class(class_name, *ast_json))
          {
            if (attr_name == "value")
            {
              // If base_expr is already the enum struct, extract the value
              // component; otherwise base_expr is the raw int value itself.
              if (base_type.is_struct())
              {
                const struct_typet &st = to_struct_type(base_type);
                if (st.has_component("value"))
                {
                  const typet &vt =
                    clean_attribute_type(st.get_component("value").type());
                  expr2tc bv2;
                  migrate_expr(base_expr, bv2);
                  expr = migrate_expr_back(
                    member2tc(migrate_type(vt), bv2, "value"));
                  break;
                }
              }
              expr = std::move(base_expr);
              break;
            }
            if (attr_name == "name")
            {
              // Return a constant char-array so that string comparisons can be
              // resolved at compile time via compare_constants_internal.
              expr = string_builder_->build_string_literal(
                python_frontend::enum_canonical_member(
                  class_name, member_name, *ast_json));
              break;
            }
          }
        }

        guard_attribute_on_none(base_expr, attr_name, element);
        exprt resolved =
          resolve_member_on_base(base_expr, element["value"], attr_name);

        // Flow-sensitive class tracking (#4771/#4772): the usage-site scanner
        // left this attribute as any_type() (void*) because it was assigned
        // values of different classes; resolve_member_on_base can't find the
        // field on a void* base. If the base lvalue was last assigned a known
        // class at an unconditional top-level point, cast the base to that
        // class's struct and retry, so last-write-wins layout is used here.
        if (resolved.is_nil())
        {
          const std::string bp = flow_lvalue_path(element["value"]);
          auto it =
            bp.empty() ? flow_class_map_.end() : flow_class_map_.find(bp);
          if (it != flow_class_map_.end())
          {
            // (tag-Cls*)base_expr, built in IREP2 (V.3).
            const typet cast_t =
              gen_pointer_type(symbol_typet("tag-" + it->second));
            expr2tc base2;
            migrate_expr(base_expr, base2);
            exprt cast =
              migrate_expr_back(typecast2tc(migrate_type(cast_t), base2));
            cast.type() = cast_t; // restore #cpp_type that migrate_type drops
            resolved =
              resolve_member_on_base(cast, element["value"], attr_name);
          }
        }

        if (!resolved.is_nil())
        {
          expr = std::move(resolved);
          break;
        }

        throw std::runtime_error(
          fmt::format("Cannot resolve nested attribute: {}", attr_name));
      }
      else if (is_attribute_base_expression(element["value"]))
      {
        // Attribute access on the value an expression produces rather than on
        // a name: `d[key].attr`, `C().attr`, `(a + b).attr`, `(-a).attr`. A
        // named instance (`c = a + b; c.attr`) already works; this covers the
        // unnamed case for every receiver we can convert to an object.
        exprt base_expr = get_expr(element["value"]);
        const std::string &attr_name = element["attr"].get<std::string>();

        reject_numpy_shape_attr_on_nonobject_call_result(
          base_expr, element["value"], attr_name);

        exprt resolved =
          resolve_member_on_base(base_expr, element["value"], attr_name);
        if (!resolved.is_nil())
        {
          expr = std::move(resolved);
          break;
        }

        throw std::runtime_error(
          fmt::format(
            "Cannot resolve attribute '{}' on {} result",
            attr_name,
            element["value"]["_type"].get<std::string>()));
      }
      else if (element["value"]["_type"] == "Name")
      {
        var_name = element["value"]["id"].get<std::string>();
      }
      else
      {
        throw std::runtime_error(
          fmt::format(
            "Unsupported Attribute value type: {}",
            element["value"]["_type"].get<std::string>()));
      }

      if (
        exprt member = get_module_member(var_name, element);
        member.is_not_nil())
      {
        expr = std::move(member);
        break;
      }

      if (is_class(var_name, *ast_json))
      {
        // Found a class attribute
        var_name = "C@" + var_name;
        is_class_attr = true;
      }
    }

    assert(!var_name.empty());

    symbol_id sid = create_symbol_id();
    sid.set_object(var_name);

    if (element.contains("attr") && is_class_attr)
    {
      sid.set_attribute(element["attr"].get<std::string>());
      sid.set_function("");
    }

    std::string sid_str = sid.to_string();

    symbolt *symbol = nullptr;
    if (!(symbol = find_symbol(sid_str)))
    {
      // Fallback for global variables accessed inside functions or class
      // methods
      if (!is_class_attr && element["_type"] == "Name")
        symbol = find_global_symbol(sid);
      if (!symbol && !is_class_attr && element["_type"] == "Name")
        symbol = forward_guarded_local(sid, element);
      if (!symbol)
      {
        // Check if this Name refers to a function
        if (!is_class_attr && element["_type"] == "Name")
        {
          if (
            symbolt *nested_func_symbol = find_nested_function_symbol(var_name))
          {
            expr = symbol_expr(*nested_func_symbol);
            break;
          }

          if (
            exprt func = module_function_expr(var_name, element);
            func.is_not_nil())
          {
            expr = std::move(func);
            break;
          }

          // A bare class name used as a value, e.g. `register(SomeClass)` or
          // `create_publisher(topic, Twist)` -- passing the class object itself
          // as an argument. Python classes are first-class objects, but ESBMC
          // has no first-class type value, so model one the way a builtin type
          // identifier is modelled: the class name as a string constant. A
          // nondet placeholder made two reads of the same class unequal
          // (#7549). Constructing through such a forwarded value is not
          // modelled, and two same-named classes in different modules compare
          // equal. This is reached only after symbol lookup fails, so a name
          // rebound to a value still resolves to that value.
          // A builtin exception is a class too, but it is declared by the
          // exceptions model rather than by this AST, so is_class does not
          // see it (esbmc/esbmc#7549).
          if (
            is_class(var_name, *ast_json) ||
            type_utils::is_python_exceptions(var_name))
          {
            expr = make_class_object(var_name);
            expr.location() = get_location_from_decl(element);
            break;
          }
        }
        if (symbolt *rv = contract_return_value_symbol(var_name, element))
        {
          expr = symbol_expr(*rv);
          break;
        }

        throw std::runtime_error(undefined_variable_message(
          var_name, current_func_name_, get_location_from_decl(element)));
      }
    }
    guard_unbound_global(symbol->id.as_string(), var_name, element);

    // Straight-line dynamic retyping (#4770, #4774): if this variable was
    // reassigned across the numeric<->string boundary, get_var_assign minted a
    // fresh symbol of the new type and recorded it here. Redirect the load to
    // that symbol so it observes the variable's current type and value.
    symbol = follow_retype_alias(symbol);
    if (!is_class_attr)
      symbol = resolve_numpy_array_storage_alias(symbol);

    // Also resolve reads through a permanent tagged-object alias, if a branch
    // join flagged this variable or class attribute.
    dynamic_type_handler_.resolve_read(symbol);

    expr = symbol_expr(*symbol);
    reject_inexact_number_join(element, expr);
    record_int_read(element, expr);

    // If the looked-up symbol is an enum class attribute with int type,
    // wrap it in the proper enum struct expression so callers that expect
    // the enum class type (e.g. function parameters) receive a struct value.
    if (
      is_class_attr && is_signedbv_type(migrate_symbol_type(*symbol)) &&
      element.contains("attr"))
    {
      std::string cn = var_name;
      if (cn.starts_with("C@"))
        cn = cn.substr(2);
      if (python_frontend::is_enum_class(cn, *ast_json))
      {
        const std::string mname = element["attr"].get<std::string>();
        expr = make_enum_member_struct_expr(*symbol, cn, mname);
      }
    }

    // Get instance attribute
    if (!is_class_attr && element["_type"] == "Attribute")
    {
      const std::string &attr_name = element["attr"].get<std::string>();

      if (
        std::optional<exprt> shape_attr =
          try_get_numpy_shape_attr(*symbol, attr_name))
      {
        expr = *shape_attr;
        break;
      }

      if (attr_name == "shape")
      {
        typet sym_type = symbol->get_type();
        if (sym_type.is_pointer())
          sym_type = sym_type.subtype();
        if (sym_type.id() == "symbol")
          sym_type = ns.follow(sym_type);

        if (
          sym_type.is_array() &&
          numpy_array_symbols_.contains(symbol->id.as_string()))
        {
          std::vector<exprt> dim_exprs =
            build_dim_exprs(type_handler_.get_array_type_shape(sym_type));
          expr = build_shape_tuple_expr(*this, dim_exprs);
          break;
        }

        if (
          numpy_array_symbols_.contains(symbol->id.as_string()) &&
          is_python_list_model_type(symbol->get_type()))
        {
          exprt list_len = build_runtime_list_len_expr(
            symbol_table_,
            expr,
            "__ESBMC_list_size not found for list shape access");
          expr = build_shape_tuple_expr(*this, {list_len});
          break;
        }
      }

      // `.ndim`: mirrors the `.shape` block above.
      if (attr_name == "ndim")
      {
        typet sym_type = symbol->get_type();
        if (sym_type.is_pointer())
          sym_type = sym_type.subtype();
        if (sym_type.id() == "symbol")
          sym_type = ns.follow(sym_type);

        if (
          sym_type.is_array() &&
          numpy_array_symbols_.contains(symbol->id.as_string()))
        {
          expr = from_integer(
            type_handler_.get_array_type_shape(sym_type).size(), int_type());
          break;
        }

        if (
          numpy_array_symbols_.contains(symbol->id.as_string()) &&
          is_python_list_model_type(symbol->get_type()))
        {
          expr = from_integer(1, int_type());
          break;
        }
      }

      if (attr_name == "size")
      {
        typet sym_type = symbol->get_type();
        if (sym_type.is_pointer())
          sym_type = sym_type.subtype();
        if (sym_type.id() == "symbol")
          sym_type = ns.follow(sym_type);

        if (
          sym_type.is_array() &&
          numpy_array_symbols_.contains(symbol->id.as_string()))
        {
          std::vector<exprt> dim_exprs =
            build_dim_exprs(type_handler_.get_array_type_shape(sym_type));
          expr = build_shape_size_expr(dim_exprs);
          break;
        }

        if (
          numpy_array_symbols_.contains(symbol->id.as_string()) &&
          is_python_list_model_type(symbol->get_type()))
        {
          expr = build_runtime_list_len_expr(
            symbol_table_,
            expr,
            "__ESBMC_list_size not found for list size access");
          break;
        }
      }

      if (should_reject_numpy_shape_attr_on_symbol(*symbol, attr_name))
        throw std::runtime_error(
          fmt::format("Cannot resolve attribute: {}", attr_name));

      // `.shape`/`.ndim` on a boolean-mask row-selection result: mirrors the
      // general attribute-access path above.
      if (
        (attr_name == "shape" || attr_name == "ndim" || attr_name == "size") &&
        python_list::is_bool_mask_rows_type(symbol->get_type()))
      {
        if (attr_name == "ndim")
        {
          expr = from_integer(2, int_type());
          break;
        }

        const struct_typet &result_type = to_struct_type(symbol->get_type());
        const array_typet &rows_type =
          to_array_type(ns.follow(result_type.components()[0].type()));
        const BigInt num_cols = binary2integer(
          to_array_type(ns.follow(rows_type.subtype())).size().value().c_str(),
          false);

        const expr2tc count2 = python_expr::build_member2(
          expr, "count", result_type.components()[1].type());
        exprt count_as_int =
          migrate_expr_back(typecast2tc(int_type2(), count2));

        exprt col_count = from_integer(num_cols, int_type());
        if (attr_name == "size")
          expr = build_shape_size_expr({count_as_int, col_count});
        else
          expr = build_shape_tuple_expr(*this, {count_as_int, col_count});
        break;
      }

      // Delegate complex attribute access (.real, .imag) to the handler.
      if (is_complex_type(symbol->get_type()))
      {
        exprt result =
          complex_handler_.handle_attribute_access(expr, attr_name);
        if (!result.is_nil())
        {
          expr = std::move(result);
          break;
        }
      }

      // Numeric-tower properties on int/float (attribute access returning a
      // known constant). A real number is its own real part with a zero
      // imaginary part; CPython additionally exposes int as the ratio n/1 via
      // numerator/denominator. float has no numerator/denominator (it is not a
      // Rational), so those fall through to the AttributeError below.
      {
        const typet &num_t = symbol->get_type();
        const type2tc num_t2 = migrate_symbol_type(*symbol);
        const bool is_int =
          is_signedbv_type(num_t2) || is_unsignedbv_type(num_t2);
        const bool is_float = is_floatbv_type(num_t2);
        if (is_int || is_float)
        {
          if (attr_name == "real" || (is_int && attr_name == "numerator"))
            break; // value is unchanged — expr already holds it
          if (attr_name == "imag")
          {
            expr = is_float ? from_double(0.0, num_t) : from_integer(0, num_t);
            break;
          }
          if (is_int && attr_name == "denominator")
          {
            expr = from_integer(1, num_t);
            break;
          }
        }
      }

      // Get object type name from symbol. e.g.: tag-MyClass
      std::string obj_type_name;
      const type2tc symbol_type2 = migrate_symbol_type(*symbol);
      const bool symbol_is_ptr = is_pointer_type(symbol_type2);
      const typet &symbol_type =
        symbol_is_ptr ? symbol->get_type().subtype() : symbol->get_type();
      const type2tc &value_type2 = pointee_or_self(symbol_type2, symbol_is_ptr);
      reject_function_name_read(symbol_type, attr_name);
      reject_model_private_attribute(symbol_type, attr_name);

      // Handle union types
      if (
        is_array_type(value_type2) &&
        type_utils::is_char_storage(to_array_type(value_type2).subtype))
      {
        reject_builtin_method_value(element);
        // For union types, we need to infer which concrete type to use.
        // Strategy: Look for isinstance checks in the current scope to
        // determine the expected type, or search for classes that have this
        // attribute.

        symbolt *target_class_symbol = nullptr;

        // Search all class types in the symbol table to find one that has this
        // attribute
        symbol_table_.foreach_operand_in_order([&](const symbolt &s) {
          if (target_class_symbol)
            return; // Already found

          if (
            s.id.as_string().starts_with("tag-") &&
            is_struct_type(migrate_symbol_type(s)))
          {
            const struct_typet &struct_type = to_struct_type(s.get_type());
            if (struct_type.has_component(attr_name))
              target_class_symbol = const_cast<symbolt *>(&s);
          }
        });

        if (!target_class_symbol)
        {
          throw std::runtime_error(
            "Cannot access attribute '" + attr_name +
            "' on union type: no class with this attribute found");
        }

        // V.3: build the char* -> target_class* cast, the dereference, and
        // the member access entirely in IREP2, back-migrated once at the
        // legacy seam. Keeping the typecast and dereference as expr2tc avoids
        // the back-migrate/re-migrate round-trip the staged legacy form paid.
        typet target_ptr_type =
          gen_pointer_type(target_class_symbol->get_type());
        expr2tc expr2;
        migrate_expr(expr, expr2);
        expr2tc casted2 = typecast2tc(migrate_type(target_ptr_type), expr2);

        // Dereference to get the object
        expr2tc deref2 = dereference2tc(
          migrate_type(target_class_symbol->get_type()), casted2);

        // Access the member on the object
        const struct_typet &target_struct =
          to_struct_type(target_class_symbol->get_type());
        const typet &attr_type = target_struct.get_component(attr_name).type();
        typet clean_type = clean_attribute_type(attr_type);

        expr = attribute_member(deref2, clean_type, attr_name);
        break;
      }

      if (is_struct_type(value_type2))
        obj_type_name = "tag-" + to_struct_type(value_type2).name.as_string();
      else if (is_symbol_type(value_type2))
        obj_type_name = to_symbol_type(value_type2).symbol_name.as_string();

      // Get class definition from symbols table.
      symbolt *class_symbol = obj_type_name.empty()
                                ? nullptr
                                : symbol_table_.find_symbol(obj_type_name);
      if (!class_symbol)
      {
        std::string fallback_class_id;
        symbol_table_.foreach_operand_in_order([&](const symbolt &s) {
          if (!fallback_class_id.empty())
            return;
          if (
            s.id.as_string().starts_with("tag-") &&
            is_struct_type(migrate_symbol_type(s)))
          {
            const struct_typet &st = to_struct_type(s.get_type());
            if (st.has_component(attr_name))
              fallback_class_id = s.id.as_string();
          }
        });
        if (!fallback_class_id.empty())
          class_symbol = symbol_table_.find_symbol(fallback_class_id);
      }
      if (!class_symbol)
      {
        reject_builtin_method_value(element);
        // Surface a Python-level AttributeError naming the attribute and the
        // location of the access. The previous "Class '' not found" message
        // leaked an internal lookup vocabulary and was emitted whenever an
        // attribute was read on a value whose symbol type is not a class
        // struct -- e.g. ``a.shape`` on a numpy array (which the frontend
        // models as a plain list), or any other non-class object.
        const std::string base_name =
          element.contains("value") && element["value"].contains("id")
            ? element["value"]["id"].get<std::string>()
            : std::string();
        // Raise a catchable Python AttributeError (issue #5904) rather than
        // aborting the frontend, so it can escape main() (uncaught) or be
        // suppressed by a matching `except AttributeError`.
        std::ostringstream msg;
        msg << "'" << (base_name.empty() ? "object" : base_name)
            << "' object has no attribute '" << attr_name << "'";
        expr = get_exception_handler().gen_exception_raise(
          "AttributeError", msg.str());
        break;
      }

      // Read-modify-set: we may push_back a new component into the class
      // type, so own it locally and set it back at the end.
      typet class_symbol_type = class_symbol->get_type();
      struct_typet &class_type = static_cast<struct_typet &>(class_symbol_type);
      const std::string class_tag = struct_name_of(class_type).as_string();
      auto build_member_expr_from_class = [&](const typet &attr_type) -> exprt {
        guard_attribute_on_none(
          symbol_expr(*symbol), attr_name, element, var_name == "self");
        typet clean_type = clean_attribute_type(attr_type);
        exprt base = symbol_expr(*symbol);
        typet base_type = base.type();
        if (base_type.id() == "symbol")
          base_type = ns.follow(base_type);

        bool points_to_struct = false;
        if (base_type.is_pointer())
        {
          typet pointee = base_type.subtype();
          if (pointee.id() == "symbol")
            pointee = ns.follow(pointee);
          points_to_struct = pointee.is_struct() || pointee.is_union();
        }

        if (!(base_type.is_struct() || base_type.is_union() ||
              points_to_struct))
        {
          // (class_type*)base, built in IREP2 (V.3).
          const typet bt = gen_pointer_type(class_type);
          expr2tc base2;
          migrate_expr(base, base2);
          base = migrate_expr_back(typecast2tc(migrate_type(bt), base2));
          base.type() = bt; // restore #cpp_type that migrate_type drops
        }

        // V.3: dereference (when base is a pointer) and member access built in
        // IREP2; exact round-trip of the legacy dereference + member_exprt.
        expr2tc b2;
        migrate_expr(base, b2);
        if (base.type().is_pointer())
          b2 = dereference2tc(migrate_type(base.type().subtype()), b2);
        return attribute_member(b2, clean_type, attr_name);
      };

      if (is_converting_lhs)
      {
        reject_attribute_added_on_some_paths(
          var_name, extract_class_name_from_tag(obj_type_name), attr_name);
        // Add member in the class if not exists
        if (!class_type.has_component(attr_name))
        {
          struct_typet::componentt comp = python_frontend::build_component(
            class_tag, attr_name, stored_member_type(current_element_type));
          class_type.components().push_back(comp);
          // Persist the mutation back to the symbol (read-modify-set).
          class_symbol->set_type(migrate_type(class_symbol_type));
        }

        // Register instance attribute for both regular and normalized keys
        register_instance_attribute(
          symbol->id.as_string(), attr_name, var_name, class_tag);
      }

      // Check if this specific instance has explicitly set this attribute
      bool instance_has_attr = is_instance_attribute(
        symbol->id.as_string(), attr_name, var_name, class_tag);

      // For LHS (writing): always use instance member and register it
      if (is_converting_lhs && class_type.has_component(attr_name))
      {
        const typet &attr_type = class_type.get_component(attr_name).type();
        expr = build_member_expr_from_class(attr_type);

        // Register as instance attribute
        register_instance_attribute(
          symbol->id.as_string(), attr_name, var_name, class_tag);
      }
      // For RHS (reading): use instance member if explicitly set OR if symbol
      // is a parameter This allows parameter objects like 'f: Foo' to access
      // instance attributes
      else if (
        !is_converting_lhs && class_type.has_component(attr_name) &&
        (instance_has_attr || symbol->is_parameter ||
         is_complex_type(class_type)))
      {
        reject_maybe_unset_instance_attr(
          instance_has_attr, *symbol, var_name, attr_name, obj_type_name);
        const typet &attr_type = class_type.get_component(attr_name).type();
        expr = build_member_expr_from_class(attr_type);
      }
      // Otherwise use class attribute
      else
      {
        symbolt *class_attr_symbol = find_class_attribute_symbol(
          extract_class_name_from_tag(obj_type_name), attr_name);

        if (!class_attr_symbol)
        {
          // No class-level symbol: attribute was set per-instance (e.g. in
          // __init__).  This happens when the object comes from a list element
          // or other expression that bypasses instance_has_attr registration.
          // Fall back to the struct member if the component exists.
          if (
            instance_may_have_attr(
              class_type, *symbol, var_name, obj_type_name, attr_name))
          {
            const typet &attr_type = class_type.get_component(attr_name).type();
            expr = build_member_expr_from_class(attr_type);
          }
          else if (
            json_utils::is_property_method(
              (*ast_json)["body"],
              extract_class_name_from_tag(obj_type_name),
              attr_name))
          {
            // Reading a @property: invoke its getter. Rewrite `obj.attr` to a
            // call `obj.attr()` and convert that, reusing the method-call
            // machinery (the @property decorator is otherwise ignored, so the
            // getter is a plain self-method returning the value).
            nlohmann::json call_node;
            call_node["_type"] = "Call";
            call_node["func"] = element;
            call_node["args"] = nlohmann::json::array();
            call_node["keywords"] = nlohmann::json::array();
            call_node["_property_getter"] = true;
            copy_location_fields_from_decl(element, call_node);
            expr = get_expr(call_node);
          }
          else
          {
            // Instance of a known class but the attribute genuinely does not
            // exist: raise a catchable AttributeError (issue #5904) instead of
            // aborting conversion.
            reject_builtin_method_value(element);
            reject_method_value(
              extract_class_name_from_tag(obj_type_name), attr_name);
            expr = read_undefined_attribute(
              element, extract_class_name_from_tag(obj_type_name), attr_name);
          }
        }
        else
          expr = symbol_expr(*class_attr_symbol);
      }
    }

    // Tracks global reads within a function
    if (
      element["_type"] == "Name" && !sid.to_string().contains("@C") &&
      sid.to_string().contains("@F") && is_right &&
      !symbol_table_.find_symbol(sid.to_string().c_str()))
    {
      local_loads.push_back(sid.to_string());
    }
    break;
  }
  case ExpressionType::FUNC_CALL:
  {
    // Check if this is a lambda expression
    if (element["_type"] == "Lambda")
      expr = get_lambda_expr(element);
    else
      expr = get_call_expr(element);
    guard_tagged_callee(expr, element);
    break;
  }
  // Ternary operator
  case ExpressionType::IF_EXPR:
  {
    expr = get_conditional_stm(element);
    break;
  }
  case ExpressionType::SUBSCRIPT:
  {
    expr = handle_subscript_expr(element);
    break;
  }
  case ExpressionType::FSTRING:
    expr = string_handler_.get_fstring_expr(element);
    break;
  case ExpressionType::TUPLE:
    return get_tuple_expr(element);
  case ExpressionType::SLICE:
    return build_slice_object(element);
  default:
  {
    std::ostringstream oss;
    oss << "Unsupported expression ";
    if (element.contains("_type"))
      oss << element["_type"].get<std::string>();

    if (element.contains("lineno"))
      oss << " at line " << element["lineno"].template get<int>();

    throw std::runtime_error(oss.str());
  }
  }

  return guard_none_flagged_read(
    element, guard_presence_flagged_read(element, expr));
}

/// A tagged attribute holds None only through its None flag (#10350). A read
/// other than an operand of an operator, which reads the flag itself, would
/// take the payload: where the flag is set, claim it as unsupported.
exprt python_converter::guard_none_flagged_read(
  const nlohmann::json &element,
  const exprt &expr)
{
  if (
    is_converting_lhs || !type_handler_.is_tagged_scalar_type(expr.type()) ||
    std::find(
      none_aware_operands_.begin(), none_aware_operands_.end(), &element) !=
      none_aware_operands_.end())
    return expr;
  const exprt flag = none_flag_of_attribute(expr);
  // A type probe of an assignment's value is converted again for real.
  if (flag.is_nil() || in_rhs_type_probe_)
    return expr;
  const std::string message = "Unsupported: reading attribute '" +
                              element.value("attr", "") +
                              "', which may hold None, as a value";
  if (!can_emit_runtime_guard())
    throw std::runtime_error(message);
  code_assertt check{not_exprt(flag)};
  check.location() = get_location_from_decl(element);
  check.location().user_provided(true);
  check.location().comment(message);
  add_instruction(check);
  add_instruction(code_assumet(not_exprt(flag)));
  return expr;
}

exprt python_converter::get_tuple_expr(const nlohmann::json &element)
{
  return tuple_handler_->get_tuple_expr(element);
}

// Shared lowering for Slice AST nodes and slice() builtin calls. Materialises
// a constant PySliceObject (defined in c2goto/library/python/python_types.h)
// whose has_* flags distinguish missing/None components from explicit zeros.
// Components are filled by name so that compiler-inserted alignment padding
// (which appears as an anonymous trailing member) gets a default zero value.
static exprt make_slice_struct_expr(
  python_converter &conv,
  const nlohmann::json *lower,
  const nlohmann::json *upper,
  const nlohmann::json *step,
  const nlohmann::json &source_node)
{
  const namespacet ns(conv.symbol_table());
  // Use the followed struct_typet (rather than the symbol_typet) so that
  // downstream call-site coercion sees `arg.type().is_struct()` and converts
  // the rvalue to an address when the callee parameter is pointer-typed.
  const struct_typet &struct_type =
    to_struct_type(ns.follow(conv.get_type_handler().get_slice_type()));

  // Unspecified bounds (`:`) are modelled as nondeterministic values rather
  // than literal zeros so that user code reading `sl.start` / `sl.stop` /
  // `sl.step` cannot mistake a bare slice for an explicit `0:0`. The
  // companion `has_start` / `has_stop` / `has_step` flags remain the
  // authoritative "was a bound supplied?" signal; `sl.start is None` is
  // lowered to a check of those flags in converter_compare.cpp
  // (try_lower_slice_member_is_none). See github #4543.
  auto lower_int =
    [&](const nlohmann::json *node, const typet &field_type) -> exprt {
    if (!node || node->is_null())
      return side_effect_expr_nondett(field_type);
    exprt value = conv.get_expr(*node);
    if (value.type() != field_type)
    {
      // (field_type)value, built in IREP2 (V.3).
      expr2tc v2;
      migrate_expr(value, v2);
      value = migrate_expr_back(typecast2tc(migrate_type(field_type), v2));
      value.type() = field_type; // restore #cpp_type that migrate_type drops
    }
    return value;
  };

  auto present_flag = [](const nlohmann::json *node) {
    return node && !node->is_null();
  };

  std::vector<exprt> members;
  members.reserve(struct_type.components().size());
  for (const auto &component : struct_type.components())
  {
    const std::string name = component.get_name().as_string();
    exprt member;
    if (name == "start")
      member = lower_int(lower, component.type());
    else if (name == "stop")
      member = lower_int(upper, component.type());
    else if (name == "step")
      member = lower_int(step, component.type());
    else if (name == "has_start")
      member = from_integer(present_flag(lower) ? 1 : 0, component.type());
    else if (name == "has_stop")
      member = from_integer(present_flag(upper) ? 1 : 0, component.type());
    else if (name == "has_step")
      member = from_integer(present_flag(step) ? 1 : 0, component.type());
    else
      member = gen_zero(component.type());
    members.push_back(member);
  }

  // Re-attach the followed struct type: migrate_type_back does not reproduce
  // the component #cpp_type attributes / padding layout of the C model struct.
  exprt slice_expr = python_expr::build_struct(struct_type, members);
  slice_expr.type() = struct_type;

  if (source_node.contains("lineno"))
    slice_expr.location() = conv.get_location_from_decl(source_node);

  return slice_expr;
}

exprt python_converter::build_slice_object(const nlohmann::json &slice_node)
{
  assert(slice_node.contains("_type") && slice_node["_type"] == "Slice");
  const nlohmann::json *lower =
    slice_node.contains("lower") ? &slice_node["lower"] : nullptr;
  const nlohmann::json *upper =
    slice_node.contains("upper") ? &slice_node["upper"] : nullptr;
  const nlohmann::json *step =
    slice_node.contains("step") ? &slice_node["step"] : nullptr;
  return make_slice_struct_expr(*this, lower, upper, step, slice_node);
}

exprt python_converter::build_slice_from_args(
  const nlohmann::json &args,
  const nlohmann::json &source_node)
{
  // slice(stop) / slice(start, stop) / slice(start, stop, step). Mirror
  // CPython: with one argument, the single value is stop; start is None.
  const nlohmann::json *lower = nullptr;
  const nlohmann::json *upper = nullptr;
  const nlohmann::json *step = nullptr;
  if (args.size() == 1)
  {
    upper = &args[0];
  }
  else if (args.size() == 2)
  {
    lower = &args[0];
    upper = &args[1];
  }
  else if (args.size() == 3)
  {
    lower = &args[0];
    upper = &args[1];
    step = &args[2];
  }
  else
  {
    throw std::runtime_error(
      "TypeError: slice expected 1 to 3 arguments, got " +
      std::to_string(args.size()));
  }
  return make_slice_struct_expr(*this, lower, upper, step, source_node);
}

nlohmann::json python_converter::current_scope_body() const
{
  const nlohmann::json function = json_utils::find_function_by_path(
    *ast_json, json_utils::split_function_path(current_function_name()));
  return function.is_object() && function.contains("body")
           ? function["body"]
           : (*ast_json)["body"];
}

std::vector<dynamic_type_detail::numeric_bindingt>
python_converter::scope_numeric_bindings(
  const std::string &name,
  int before,
  bool include_later) const
{
  std::vector<dynamic_type_detail::numeric_bindingt> bindings;
  dynamic_type_detail::collect_numeric_bindings(
    current_scope_body(),
    name,
    false,
    before,
    include_later,
    bindings,
    [this](const nlohmann::json &node) -> std::string {
      if (node.value("_type", "") != "AugAssign")
        return call_number_kind(node);
      const auto kind = augassign_kinds_.find(source_position(node));
      return kind == augassign_kinds_.end() ? "" : kind->second;
    },
    (*ast_json)["body"]);
  return bindings;
}

std::string python_converter::source_position(const nlohmann::json &node) const
{
  return current_python_file + ":" + std::to_string(node.value("lineno", 0)) +
         ":" + std::to_string(node.value("col_offset", 0));
}

/// "int" or "float" for a call of a function, by name or through a module,
/// whose converted definition returns that kind of number; else "". The
/// annotator leaves such a call untyped when the function is imported (#9936).
std::string python_converter::call_number_kind(const nlohmann::json &call) const
{
  const nlohmann::json &func = call["func"];
  const std::string kind = func.value("_type", "");
  const bool module_function =
    kind == "Attribute" && func["value"].value("_type", "") == "Name" &&
    !get_imported_module_path(func["value"].value("id", "")).empty();
  if (
    !module_function &&
    (kind != "Name" || is_class(func.value("id", ""), *ast_json)))
    return "";

  const std::string key = source_position(call);
  if (
    const auto known = call_number_kinds_.find(key);
    known != call_number_kinds_.end())
    return known->second;

  symbol_id callee;
  try
  {
    callee = function_call_builder(const_cast<python_converter &>(*this), call)
               .build_function_id();
  }
  catch (const std::exception &)
  {
    return "";
  }
  const symbolt *callee_symbol = find_symbol(callee.to_string());
  if (!callee_symbol)
    callee_symbol = find_imported_symbol(callee.to_string());
  if (!callee_symbol || !is_code_type(migrate_symbol_type(*callee_symbol)))
    return "";
  const type2tc callee_type = migrate_symbol_type(*callee_symbol);
  const type2tc &returned = to_code_type(callee_type).ret_type;
  std::string number;
  if (is_floatbv_type(returned))
    number = "float";
  else if (is_bv_type(returned) || is_bool_type(returned))
    number = "int";
  // A function converted later may not be known yet, so only answers stick.
  if (!number.empty())
    call_number_kinds_[key] = number;
  return number;
}

/// Whether `value` survives the C type `type` unchanged: a float is exact
/// only for an integral literal, and an int in a double only for a literal
/// of at most 2**53.
static bool stored_exactly(const nlohmann::json &value, const type2tc &type)
{
  if (value.value("_type", "") != "Constant")
    return false;
  const nlohmann::json &literal = value["value"];
  if (is_floatbv_type(type))
    return literal.is_boolean() ||
           (literal.is_number_integer() &&
            std::abs(literal.get<long long>()) <= (1LL << 53));
  return literal.is_number_float() &&
         literal.get<double>() == static_cast<long long>(literal.get<double>());
}

/// Whether `value` names the target of a `for ... in range(...)` that the
/// preprocessor lowered to `i: int = start_N`, where `start_N` is bound only
/// to an exactly stored int literal and to `ESBMC_range_next_(start_N, k)`
/// with an int literal `k`. After n iterations it holds start + n * k, which
/// a double stores exactly for any n symbolic execution can unwind.
static bool is_literal_range_counter(
  const nlohmann::json &value,
  const nlohmann::json &body)
{
  const auto int_literal = [](const nlohmann::json &node) {
    return node.value("_type", "") == "Constant" &&
           node["value"].is_number_integer() &&
           stored_exactly(node, double_type2());
  };
  if (value.value("_type", "") != "Name")
    return false;
  const std::string counter = value["id"].get<std::string>();
  std::vector<const nlohmann::json *> counter_values;
  json_utils::collect_plain_assigned_values(
    body, counter, counter_values, false);
  if (
    json_utils::count_name_bindings(body, counter) != 1 ||
    counter_values.size() != 1 ||
    counter_values[0]->value("_type", "") != "Name")
    return false;
  const std::string start = (*counter_values[0])["id"].get<std::string>();
  std::vector<const nlohmann::json *> start_values;
  json_utils::collect_plain_assigned_values(body, start, start_values, false);
  if (
    json_utils::count_name_bindings(body, start) != 2 ||
    start_values.size() != 2)
    return false;
  bool initial = false;
  bool advance = false;
  for (const nlohmann::json *bound : start_values)
  {
    const nlohmann::json &args = bound->value("args", nlohmann::json());
    if (int_literal(*bound))
      initial = true;
    else if (
      bound->value("_type", "") == "Call" &&
      (*bound)["func"].value("id", "") == "ESBMC_range_next_" &&
      args.size() == 2 && args[0].value("_type", "") == "Name" &&
      args[0].value("id", "") == start && int_literal(args[1]))
      advance = true;
  }
  return initial && advance;
}

/// Whether every int bound to `name` in this scope is known and stored exactly
/// by a double.
bool python_converter::has_only_exact_int_bindings(
  const std::string &name) const
{
  const auto bindings = scope_numeric_bindings(name, 0, true);
  const type2tc type = double_type2();
  const auto is_int = [](const auto &binding) { return binding.kind == "int"; };
  return std::any_of(bindings.begin(), bindings.end(), is_int) &&
         std::all_of(
           bindings.begin(), bindings.end(), [&](const auto &binding) {
             return !is_int(binding) || stored_exactly(binding.value, type);
           });
}

/// A name bound an int on one path and a float on another ends up one C
/// double, but a read converted before the float binding still sees an int.
/// On the path whose value the variable cannot hold, a read sees a rounded
/// value (#8418).
void python_converter::reject_inexact_number_join(
  const nlohmann::json &element,
  const exprt &expr) const
{
  const type2tc type = migrate_type(expr.type());
  const bool is_double = is_floatbv_type(type);
  if (
    element.value("_type", "") != "Name" ||
    !(is_double || is_signedbv_type(type)) || is_loading_models ||
    is_model_file(element))
    return;
  const std::string name = element["id"].get<std::string>();
  const int line = element.value("lineno", 0);
  if (!dynamic_type_detail::is_path_dependent_number(
        scope_numeric_bindings(name, line, true)))
    return;
  const nlohmann::json body = current_scope_body();
  for (const auto &binding : scope_numeric_bindings(name, line, false))
  {
    const bool is_int = binding.kind == "int";
    if (
      (is_int && !stored_exactly(binding.value, double_type2()) &&
       !is_literal_range_counter(binding.value, body)) ||
      (!is_int && !is_double && !stored_exactly(binding.value, type)))
      throw std::runtime_error(
        "reading '" + name +
        "' is not supported: it holds an int or a float depending on the "
        "path, and the " +
        binding.kind + " is not stored exactly");
  }
}
