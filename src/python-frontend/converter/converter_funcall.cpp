#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/function_call/builder.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_annotation/annotation_intrinsics.h>
#include <python-frontend/python_annotation/function_values.h>
#include <python-frontend/consteval/python_consteval.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/numpy/numpy_random.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_typecast.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/expr/string_constant.h>

#include <algorithm>
#include <climits>
#include <filesystem>
#include <optional>
#include <sstream>

using namespace json_utils;

namespace
{
std::optional<long long> get_literal_int_index(const nlohmann::json &node)
{
  if (
    node.value("_type", "") == "Constant" && node.contains("value") &&
    node["value"].is_number_integer())
    return node["value"].get<long long>();

  if (
    node.value("_type", "") == "UnaryOp" && node.contains("op") &&
    node["op"].value("_type", "") == "USub" && node.contains("operand") &&
    node["operand"].value("_type", "") == "Constant" &&
    node["operand"].contains("value") &&
    node["operand"]["value"].is_number_integer())
    return -node["operand"]["value"].get<long long>();

  return std::nullopt;
}

std::optional<std::pair<long long, long long>>
get_fixed_2d_array_shape(const symbolt &source, const namespacet &ns)
{
  typet source_type = ns.follow(source.get_type());
  if (!source_type.is_array())
    return std::nullopt;

  const array_typet &array_type = to_array_type(source_type);
  if (array_type.size().is_nil() || !array_type.size().is_constant())
    return std::nullopt;

  source_type = ns.follow(array_type.subtype());
  if (!source_type.is_array())
    return std::nullopt;

  const array_typet &row_type = to_array_type(source_type);
  if (row_type.size().is_nil() || !row_type.size().is_constant())
    return std::nullopt;

  return std::make_pair(
    binary2integer(array_type.size().value().c_str(), false).to_int64(),
    binary2integer(row_type.size().value().c_str(), false).to_int64());
}

bool is_inline_numpy_generator_call(
  const nlohmann::json &element,
  const nlohmann::json &ast)
{
  if (
    !element.is_object() || element.value("_type", "") != "Call" ||
    !element.contains("func") || !element["func"].is_object() ||
    element["func"].value("_type", "") != "Attribute" ||
    !element["func"].contains("value"))
    return false;
  return numpy_random::is_generator_constructor(element["func"]["value"], ast);
}

} // namespace

// Resolve symbol values to constants
exprt python_converter::get_resolved_value(const exprt &expr)
{
  // Handle direct function call expressions
  if (expr.id() == "sideeffect")
  {
    const side_effect_exprt &side_effect = to_side_effect_expr(expr);
    if (
      side_effect.get_statement() == "function_call" &&
      side_effect.operands().size() >= 2)
      // Structure: operand 0 = function symbol, operand 1 = arguments
      return resolve_function_call(
        side_effect.operands()[0], side_effect.operands()[1]);
  }

  // Handle symbols that contain function calls or constants
  if (!expr.is_symbol())
    return nil_exprt();

  const symbol_exprt &sym = to_symbol_expr(expr);
  const symbolt *symbol = symbol_table_.find_symbol(sym.get_identifier());

  if (!symbol || symbol->get_value().is_nil())
    return nil_exprt();

  // Return constant values directly
  if (symbol->get_value().is_constant())
    return symbol->get_value();

  // Handle function calls stored as code
  if (symbol->get_value().is_code())
  {
    const codet &code = to_code(symbol->get_value());

    if (code.get_statement() == "function_call" && code.operands().size() >= 3)
    {
      // Structure: operand 1 = function symbol, operand 2 = arguments
      exprt result =
        resolve_function_call(code.operands()[1], code.operands()[2]);
      if (!result.is_nil())
        return result;
    }
  }

  return nil_exprt();
}

// Resolve function calls (both identity functions and constant-returning
// functions)
exprt python_converter::resolve_function_call(
  const exprt &func_expr,
  const exprt &args_expr)
{
  if (!func_expr.is_symbol())
    return nil_exprt();

  const symbol_exprt &func_sym = to_symbol_expr(func_expr);
  const symbolt *func_symbol =
    symbol_table_.find_symbol(func_sym.get_identifier());

  if (!func_symbol || func_symbol->get_value().is_nil())
    return nil_exprt();

  // First check if this function returns a constant value
  exprt constant_result =
    get_function_constant_return(func_symbol->get_value());
  if (!constant_result.is_nil())
    return constant_result;

  // Then check if this function is an identity function (returns its parameter)
  if (!is_identity_function(
        func_symbol->get_value(), func_sym.get_identifier().as_string()))
    return nil_exprt();

  // Extract the first argument for identity functions
  if (args_expr.id() != "arguments" || args_expr.operands().empty())
    return nil_exprt();

  exprt arg = args_expr.operands()[0];

  // Handle address_of wrapper
  if (arg.is_address_of() && !arg.operands().empty())
    arg = arg.operands()[0];

  // If the argument is itself a function call, recursively resolve it
  if (arg.id() == "sideeffect")
  {
    exprt nested_resolved = get_resolved_value(arg);
    if (!nested_resolved.is_nil())
      arg = std::move(nested_resolved);
  }

  // If the argument is a symbol, try to resolve it to its constant value
  if (arg.is_symbol())
  {
    const symbol_exprt &sym = to_symbol_expr(arg);
    const symbolt *symbol = symbol_table_.find_symbol(sym.get_identifier());
    if (symbol && symbol->get_value().is_constant())
      arg = symbol->get_value();
  }

  // Return string constants, array constants, and single character constants
  if (
    arg.id() == "string-constant" || (arg.is_constant() && arg.is_array()) ||
    (arg.is_constant() && arg.type().is_array()) ||
    (arg.is_constant() &&
     is_bv_type(python_expr::scalar_probe_type(arg.type()))))
  {
    return arg;
  }

  return nil_exprt();
}

// Check if a function returns a constant value
exprt python_converter::get_function_constant_return(const exprt &func_value)
{
  if (!func_value.is_code())
    return nil_exprt();

  const codet &func_code = to_code(func_value);

  // Check if it's a simple return statement with a constant
  if (func_code.get_statement() == "return")
  {
    const code_returnt &ret = to_code_return(func_code);
    if (ret.has_return_value())
    {
      const exprt &return_val = ret.return_value();
      if (
        return_val.id() == "string-constant" ||
        (return_val.is_constant() && return_val.is_array()) ||
        (return_val.is_constant() && return_val.type().is_array()) ||
        (return_val.is_constant() &&
         is_bv_type(python_expr::scalar_probe_type(return_val.type()))))
      {
        return return_val;
      }
    }
  }

  // Check nested code structures
  for (const auto &operand : func_value.operands())
  {
    if (operand.is_code())
    {
      const codet &sub_code = to_code(operand);
      if (sub_code.get_statement() == "return")
      {
        const code_returnt &ret = to_code_return(sub_code);
        if (ret.has_return_value())
        {
          const exprt &return_val = ret.return_value();
          if (
            return_val.id() == "string-constant" ||
            (return_val.is_constant() && return_val.is_array()) ||
            (return_val.is_constant() && return_val.type().is_array()) ||
            (return_val.is_constant() &&
             is_bv_type(python_expr::scalar_probe_type(return_val.type()))))
          {
            return return_val;
          }
        }
      }
    }
  }

  return nil_exprt();
}

// Check if a function is an identity function (returns its parameter)
bool python_converter::is_identity_function(
  const exprt &func_value,
  const std::string &func_identifier)
{
  if (!func_value.is_code())
    return false;

  const codet &func_code = to_code(func_value);

  // Check if it's a simple return statement
  if (func_code.get_statement() == "return")
  {
    const code_returnt &ret = to_code_return(func_code);
    if (ret.has_return_value() && ret.return_value().is_symbol())
    {
      const symbol_exprt &return_sym = to_symbol_expr(ret.return_value());
      std::string return_identifier = return_sym.get_identifier().as_string();
      std::string parameter_prefix = func_identifier + "@";

      // Check if the returned symbol is a parameter of this function
      // Parameter pattern: func_identifier + "@" + parameter_name
      if (
        return_identifier.size() >= parameter_prefix.size() &&
        return_identifier.starts_with(parameter_prefix))
        return true;
    }
  }

  // Check nested code structures
  for (const auto &operand : func_value.operands())
  {
    if (operand.is_code())
    {
      const codet &sub_code = to_code(operand);
      if (sub_code.get_statement() == "return")
      {
        const code_returnt &ret = to_code_return(sub_code);
        if (ret.has_return_value() && ret.return_value().is_symbol())
        {
          const symbol_exprt &return_sym = to_symbol_expr(ret.return_value());
          std::string return_identifier =
            return_sym.get_identifier().as_string();
          std::string parameter_prefix = func_identifier + "@";

          // Check if the returned symbol is a parameter of this function
          if (
            return_identifier.size() >= parameter_prefix.size() &&
            return_identifier.starts_with(parameter_prefix))
            return true;
        }
      }
    }
  }

  return false;
}

// The type of a len() argument that CPython gives no length, or "". reversed()
// is modelled as a reversed list, which has a length, but Python returns an
// iterator, which has none; a __reversed__ may return anything. A generator or
// a held reversed() is marked by lenless_iterators.py.
std::string python_converter::lenless_type(const nlohmann::json &len_call)
{
  const nlohmann::json &arg = len_call["args"][0];
  if (
    json_utils::is_named_call(arg) && arg["func"]["id"] == "reversed" &&
    arg["args"].size() == 1 && count_bindings(*ast_json, "len") == 0 &&
    count_bindings(*ast_json, "reversed") == 0 &&
    !is_class_instance(arg["args"][0]))
    return "list_reverseiterator";
  return len_call.value("esbmc_lenless", std::string());
}

exprt python_converter::get_len_on_class_instance(const nlohmann::json &element)
{
  if (
    !element.contains("func") || !element["func"].is_object() ||
    element["func"].value("_type", "") != "Name" ||
    element["func"].value("id", "") != "len" || !element.contains("args") ||
    !element["args"].is_array() || element["args"].size() != 1)
    return nil_exprt();

  const nlohmann::json &arg = element["args"][0];
  const locationt location = get_location_from_decl(element);
  const std::string lenless = lenless_type(element);
  if (!lenless.empty())
  {
    // Of a direct reversed(xs), only xs is evaluated.
    exprt sequence =
      get_expr(element.contains("esbmc_lenless") ? arg : arg["args"][0]);
    convert_function_call_to_side_effect(sequence);
    code_expressiont evaluate(sequence);
    evaluate.location() = location;
    current_block->copy_to_operands(evaluate);
    return get_exception_handler().gen_exception_raise(
      "TypeError", "object of type '" + lenless + "' has no len()");
  }
  if (has_dunder_method(arg, "__len__"))
    return checked_len_result(
      get_expr(
        build_dunder_call(arg, "__len__", nlohmann::json::array(), element)),
      location);

  // Without a __len__ the builtin path measures the struct with strlen and
  // reports 0, silently emptying any `for x in obj` bounded by len() (#7085).
  const std::string cls = instance_class_name(arg);
  if (!cls.empty() && is_class_instance(arg))
    return get_exception_handler().gen_exception_raise(
      "TypeError", "object of type '" + cls + "' has no len()");

  if (exprt bound = get_len_on_bound_instance(arg, element); bound.is_not_nil())
    return bound;

  if (
    exprt computed = get_len_on_computed_instance(arg, location);
    computed.is_not_nil())
    return computed;

  return get_len_on_list_element(arg, location);
}

static bool names_class(const nlohmann::json &node, const std::string &cls)
{
  if (
    node.is_object() &&
    (node.value("id", "") == cls || node.value("attr", "") == cls))
    return true;
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), [&](const nlohmann::json &c) {
           return names_class(c, cls);
         });
}

static bool derives_from(const nlohmann::json &ast, const std::string &cls)
{
  if (ast.is_object() && ast.value("_type", "") == "ClassDef")
    for (const auto &base : ast["bases"])
      if (names_class(base, cls))
        return true;
  return ast.is_structured() &&
         std::any_of(ast.begin(), ast.end(), [&](const nlohmann::json &child) {
           return derives_from(child, cls);
         });
}

// len(a * n), len(f()), len(mod.C()): the AST names no class, but the
// converted type does (#10505). That type is the static class, so it is the
// runtime class only when no class in the program derives from it.
exprt python_converter::get_len_on_computed_instance(
  const nlohmann::json &arg,
  const locationt &location)
{
  const std::string kind = arg.value("_type", "");
  if (kind != "BinOp" && kind != "Call")
    return nil_exprt();
  const typet probed = probe_expr(arg).type();
  const typet &cls_type = probed.is_pointer() ? probed.subtype() : probed;
  if (!is_user_class_pointer(probed) && !is_user_class_struct_type(probed))
    return nil_exprt();

  const std::string cls = class_name_of(cls_type);
  bool derived = derives_from(*entry_ast_, cls) || derives_from(*ast_json, cls);
  if (extra_asts_)
    for (const nlohmann::json &ast : *extra_asts_)
      derived = derived || derives_from(ast, cls);
  for (const auto &module : module_ast_pool_)
    derived = derived || derives_from(module.second, cls);
  if (derived)
    throw std::runtime_error(
      "len() of an expression whose class '" + cls +
      "' has subclasses is not supported");

  exprt value = get_expr(arg);
  symbolt tmp = create_return_temp_variable(probed, location, "len_arg");
  symbol_table_.add(tmp);
  exprt object = symbol_expr(tmp);
  code_declt decl(object);
  decl.location() = location;
  current_block->copy_to_operands(decl);
  convert_function_call_to_side_effect(value);
  code_assignt store(object, value);
  store.location() = location;
  current_block->copy_to_operands(store);

  if (object.type().is_pointer())
  {
    code_ifthenelset none_guard;
    none_guard.cond() = equality_exprt(object, gen_zero(object.type()));
    codet raise("expression");
    raise.copy_to_operands(
      get_exception_handler().gen_exception_raise(
        "TypeError", "object of type 'NoneType' has no len()"));
    none_guard.then_case() = std::move(raise);
    none_guard.location() = location;
    current_block->copy_to_operands(none_guard);
  }

  const exprt dunder = dispatch_unary_dunder_operator("len", object, location);
  if (dunder.is_nil())
    return get_exception_handler().gen_exception_raise(
      "TypeError", "object of type '" + cls + "' has no len()");
  return checked_len_result(dunder, location);
}

// len(self): an unannotated name whose symbol is bound to a class instance.
// The bound class is the static one, so the object may be an instance of any
// subclass, and every one of them must resolve __len__ alike (#9835).
exprt python_converter::get_len_on_bound_instance(
  const nlohmann::json &arg,
  const nlohmann::json &element)
{
  const std::string cls = bound_class_name(arg);
  if (cls.empty())
    return nil_exprt();

  // Without a resolved owner, as for a model class whose MRO the program does
  // not hold, len_of_instance decides, refusing it when a subclass exists.
  const std::optional<std::string> owner = family_method_owner(cls, "__len__");
  if (!owner)
    return nil_exprt();
  if (owner->empty())
    return get_exception_handler().gen_exception_raise(
      "TypeError", "object of type '" + cls + "' has no len()");

  return checked_len_result(
    get_expr(
      build_dunder_call(arg, "__len__", nlohmann::json::array(), element)),
    get_location_from_decl(element));
}

// len(xs[i]): the AST names no class, but the element's converted type does
// (#7966). That type is the list's static element type, and the list model
// tags every object element alike, so the runtime class is known only when
// the program defines a single class; with several, len() is refused rather
// than dispatched to a possibly wrong __len__. The converted element appears
// twice below, so an argument whose conversion could call anything is refused
// as well.
exprt python_converter::get_len_on_list_element(
  const nlohmann::json &arg,
  const locationt &location)
{
  if (arg.value("_type", "") != "Subscript")
    return nil_exprt();
  const exprt probed = probe_expr(arg);
  if (
    (!is_user_class_pointer(probed.type()) &&
     !is_user_class_struct_type(probed.type())) ||
    list_element_type_id(probed).is_nil())
    return nil_exprt();

  if (!is_pure_read(arg) || count_user_classes() != 1)
    throw std::runtime_error(
      "len() of a list element is not modelled when the program defines "
      "several classes or the index is not a plain read");

  exprt object = get_expr(arg);
  code_assertt same_class(equality_exprt(
    list_element_type_id(object),
    type_handler_.tagged_scalar_type_id(object.type())));
  same_class.location() = location;
  same_class.location().user_provided(true);
  same_class.location().comment(
    "len() of a list element that is not a class instance is not modelled");
  current_block->copy_to_operands(same_class);

  const exprt dunder = dispatch_unary_dunder_operator("len", object, location);
  if (dunder.is_nil())
    return get_exception_handler().gen_exception_raise(
      "TypeError",
      "object of type '" + class_name_of(object.type()) + "' has no len()");
  return checked_len_result(dunder, location);
}

// Classes the program can instantiate: every ClassDef in a user module, at
// any scope and whether converted yet or not, and every class an operational
// model has registered.
std::size_t python_converter::count_user_classes()
{
  std::size_t count = json_utils::count_class_defs(*entry_ast_);
  if (extra_asts_)
    for (const nlohmann::json &ast : *extra_asts_)
      count += json_utils::count_class_defs(ast);
  for (const auto &module : module_ast_pool_)
    count += json_utils::count_class_defs(module.second);

  std::size_t registered = 0;
  symbol_table_.foreach_operand([&](const symbolt &sym) {
    if (
      sym.id.as_string().starts_with("tag-") &&
      is_user_class_struct_type(sym.get_type()))
      ++registered;
  });
  return std::max(count, registered);
}

// The element's `type_id`, read off the PyObject its converted value unwraps
// (`*(C **)obj->value`), or nil when the expression is not such a read.
exprt python_converter::list_element_type_id(const exprt &value)
{
  if (value.id() == "member" && value.get("component_name") == "value")
    return member_exprt(value.op0(), "type_id", size_type());
  for (const exprt &op : value.operands())
  {
    exprt found = list_element_type_id(op);
    if (found.is_not_nil())
      return found;
  }
  return nil_exprt();
}

// CPython's len() rejects a negative __len__ result with ValueError.
exprt python_converter::checked_len_result(
  const exprt &len_call,
  const locationt &location)
{
  // Stored once: the guard and the caller both read it.
  symbolt tmp =
    create_return_temp_variable(len_call.type(), location, "__len__");
  symbol_table_.add(tmp);
  const exprt result = symbol_expr(tmp);
  code_declt decl(result);
  decl.location() = location;
  current_block->copy_to_operands(decl);
  exprt call = len_call;
  convert_function_call_to_side_effect(call);
  code_assignt store(result, call);
  store.location() = location;
  current_block->copy_to_operands(store);
  code_ifthenelset guard;
  guard.cond() = binary_relation_exprt(result, "<", gen_zero(result.type()));
  codet raise("expression");
  raise.copy_to_operands(
    get_exception_handler().gen_exception_raise(
      "ValueError", "__len__() should return >= 0"));
  guard.then_case() = std::move(raise);
  guard.location() = location;
  current_block->copy_to_operands(guard);
  return result;
}

// A name, constant, negated constant, or attribute/subscript chain over them:
// converting one emits reads and no calls of its own.
bool python_converter::is_pure_read(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  if (kind == "Name" || kind == "Constant")
    return true;
  if (kind == "UnaryOp")
    return node["op"].value("_type", "") == "USub" &&
           node["operand"].value("_type", "") == "Constant";
  if (kind == "Attribute")
    return is_pure_read(node["value"]);
  if (kind == "Subscript")
    return is_pure_read(node["value"]) && is_pure_read(node["slice"]);
  return false;
}

// len(v) where v is a pointer-backed numpy view (ADR-NP-003 etapa 2, 1-D
// slice views): __ESBMC_get_object_size on the pointer would report the
// base array's remaining size from that offset, not v's own (possibly
// shorter) logical length -- e.g. an empty view still points at a valid
// position with nonzero remaining capacity. Returns the tracked literal
// length directly instead of routing through the generic len() dispatch.
std::optional<exprt>
python_converter::try_get_numpy_pointer_view_len(const nlohmann::json &element)
{
  if (
    !element.contains("func") || !element["func"].is_object() ||
    element["func"].value("_type", "") != "Name" ||
    element["func"].value("id", "") != "len" || !element.contains("args") ||
    !element["args"].is_array() || element["args"].size() != 1)
    return std::nullopt;

  const nlohmann::json &arg = element["args"][0];
  if (
    std::optional<exprt> subscript_len =
      try_get_numpy_subscript_pointer_view_len(arg, element))
    return subscript_len;

  return try_get_numpy_named_pointer_view_len(arg);
}

std::optional<exprt> python_converter::try_get_numpy_subscript_pointer_view_len(
  const nlohmann::json &arg,
  const nlohmann::json &element)
{
  if (
    arg.value("_type", "") != "Subscript" || !arg.contains("value") ||
    arg["value"].value("_type", "") != "Name")
    return std::nullopt;

  std::optional<long long> literal_index = get_literal_int_index(arg["slice"]);
  if (!literal_index)
    return std::nullopt;

  const std::string source_id =
    resolve_name_symbol_id(arg["value"]["id"].get<std::string>());
  if (source_id.empty() || !numpy_array_symbols_.contains(source_id))
    return std::nullopt;

  const symbolt *source = symbol_table_.find_symbol(source_id);
  // The characters of a numpy string array are not one of its axes.
  if (!source || type_utils::has_string_elements(migrate_symbol_type(*source)))
    return std::nullopt;

  const namespacet ns(symbol_table_);
  std::optional<std::pair<long long, long long>> shape =
    get_fixed_2d_array_shape(*source, ns);
  if (!shape)
    return std::nullopt;

  long long row_index = *literal_index;
  const long long row_count = shape->first;
  const long long col_count = shape->second;
  if (row_count == 0)
    return from_integer(0, long_long_int_type());

  if (row_index < 0)
    row_index += row_count;
  if (row_index < 0 || row_index >= row_count)
  {
    std::ostringstream msg;
    msg << "index " << *literal_index
        << " is out of bounds for axis 0 with size " << row_count;
    const locationt location = get_location_from_decl(element);
    if (!location.is_nil())
      msg << " at " << location.get_file() << ":" << location.get_line();

    exprt raise =
      get_exception_handler().gen_exception_raise("IndexError", msg.str());
    codet throw_code("expression");
    throw_code.operands().push_back(raise);
    throw_code.location() = location;
    add_instruction(throw_code);
    return from_integer(0, long_long_int_type());
  }

  return from_integer(col_count, long_long_int_type());
}

std::optional<exprt> python_converter::try_get_numpy_named_pointer_view_len(
  const nlohmann::json &arg) const
{
  if (arg.value("_type", "") != "Name")
    return std::nullopt;

  const std::string arg_name = arg["id"].get<std::string>();
  if (std::optional<exprt> length = symbolic_numpy_view_length(arg_name))
    return typecast_exprt(*length, long_long_int_type());

  if (
    std::optional<std::vector<std::size_t>> shape =
      tracked_numpy_shape_from_name(arg_name))
    return from_integer(shape->front(), long_long_int_type());

  if (
    std::optional<std::vector<std::size_t>> shape =
      numpy_shape_from_indexed_decl(arg_name))
    return from_integer(shape->front(), long_long_int_type());

  return std::nullopt;
}

exprt python_converter::get_call_expr(const nlohmann::json &element)
{
  if (!numpy_nditers_.empty())
    if (std::optional<exprt> call = numpy_nditer(*this).call(element))
      return *call;
  reject_numpy_view_callee(element);
  reject_inline_runtime_numpy_slice(element);
  reject_unmodelled_class_call(element);
  if (std::optional<nlohmann::json> folded = fold_numpy_view_call(element))
    return get_expr(*folded);
  if (std::optional<exprt> call = call_returned_function(element))
    return *call;
  if (element["func"].value("_type", "") == "NamedExpr")
    return call_walrus_callee(element);
  if (is_inline_numpy_generator_call(element, *ast_json))
    throw std::runtime_error(
      "TypeError: numpy.random.default_rng() chained generator calls are "
      "not supported");
  if (element["func"].value("_type", "") == "Call")
    throw std::runtime_error(
      "calling the result of a call is only supported through a module "
      "function that returns a function");
  if (std::optional<exprt> raise = call_property_value(element))
    return *raise;
  if (std::optional<exprt> raise = call_rebound_builtin(element))
    return *raise;
  if (
    numpy_random::is_random_call(element, *ast_json) ||
    is_numpy_random_generator_call(element))
    return numpy_random(*this, element).get();
  return get_function_call(element);
}

/// `(g := f)(x)`: CPython binds g, then evaluates the arguments and calls the
/// function g holds (#13375). An argument that also has a walrus could rebind
/// g before the call reads it, so that is refused.
exprt python_converter::call_walrus_callee(const nlohmann::json &call)
{
  if (
    contains_named_expr(call.value("args", nlohmann::json::array())) ||
    contains_named_expr(call.value("keywords", nlohmann::json::array())))
    throw std::runtime_error(
      "calling the result of a walrus whose arguments also use a walrus is "
      "not supported");
  const nlohmann::json &walrus = call["func"];
  nlohmann::json through = call;
  // With no block to bind into (a type probe), call the value itself.
  through["func"] = current_block ? walrus["target"] : walrus["value"];
  get_expr(walrus);
  return get_call_expr(through);
}

/// The parser marks a call of a class from a module with no model, whose
/// instance the converter has no type for.
void python_converter::reject_unmodelled_class_call(
  const nlohmann::json &call) const
{
  if (call.value("unmodelled_class", false))
    throw std::runtime_error(
      "unsupported: creating an instance of " +
      json_utils::dotted_name(call["func"]) +
      ", a class of a module that is not modelled");
}

// `obj.prop()` on a @property: CPython runs the getter, then calls the value
// it returns (#8250). A value that may itself be callable is refused.
std::optional<exprt>
python_converter::call_property_value(const nlohmann::json &element)
{
  const nlohmann::json &func = element["func"];
  if (
    func.value("_type", "") != "Attribute" ||
    element.value("_property_getter", false) ||
    !json_utils::any_class_has_property(
      (*ast_json)["body"], func.value("attr", "")))
    return std::nullopt;
  const symbol_id callee =
    function_call_builder(*this, element).build_function_id();
  if (!json_utils::is_property_method(
        (*ast_json)["body"], callee.get_class(), callee.get_function()))
    return std::nullopt;

  if (
    func["value"].value("_type", "") == "Name" &&
    is_class(func["value"].value("id", ""), *ast_json))
    return get_exception_handler().gen_exception_raise(
      "TypeError", "'property' object is not callable");

  const std::string unsupported =
    "calling the value of @property '" + callee.get_function() + "'";
  if (!element["args"].empty() || !element["keywords"].empty())
    throw std::runtime_error(unsupported + " with arguments is not supported");

  nlohmann::json getter_call = element;
  getter_call["_property_getter"] = true;
  const exprt value = get_expr(getter_call);
  const typet &type = value.type();
  if (may_be_callable(type))
    throw std::runtime_error(unsupported + " is not supported");

  if (value.is_code())
    current_block->copy_to_operands(value);
  else if (value.id() == "sideeffect")
    current_block->copy_to_operands(code_expressiont(value));
  return get_exception_handler().gen_exception_raise(
    "TypeError",
    "'" + type_handler_.type_to_string(type) + "' object is not callable");
}

/// Whether the call on \p line follows the one statement of \p scope's own
/// body that binds \p name, which is also its only binding anywhere under
/// \p scope. Null when the binding is not of that shape.
static std::optional<bool>
binding_precedes(const nlohmann::json &scope, const std::string &name, int line)
{
  if (json_utils::count_name_bindings(scope, name) != 1)
    return std::nullopt;
  const nlohmann::json param = json_utils::find_var_in_function(name, scope);
  if (param.is_object() && param.value("_type", "") == "arg")
    return true;
  const auto is_name = [&](const nlohmann::json &target) {
    return target.value("_type", "") == "Name" &&
           target.value("id", "") == name;
  };
  for (const auto &stmt : scope["body"])
  {
    const std::string kind = stmt.value("_type", "");
    const bool binds =
      kind == "Assign"
        ? std::any_of(stmt["targets"].begin(), stmt["targets"].end(), is_name)
        : kind == "AnnAssign" && !stmt["value"].is_null() &&
            is_name(stmt["target"]);
    if (binds)
      return line > stmt["end_lineno"].get<int>();
  }
  return std::nullopt;
}

/// Whether the top-level binding of \p name in \p module is a constant, or a
/// call of a module function bound once whose every return value is a
/// constant, so that \p name holds a value that cannot be called (#10430).
static bool
binds_constant_result(const nlohmann::json &module, const std::string &name)
{
  for (const auto &stmt : module["body"])
  {
    const nlohmann::json *target = binding_target(stmt);
    if (
      target == nullptr || target->value("id", "") != name ||
      stmt["value"].is_null())
      continue;
    const nlohmann::json &value = stmt["value"];
    if (value.value("_type", "") == "Constant")
      return true;
    if (
      value.value("_type", "") != "Call" ||
      value["func"].value("_type", "") != "Name")
      return false;
    const std::string callee = value["func"]["id"];
    const nlohmann::json function =
      json_utils::try_find_function(module["body"], callee);
    if (
      !function.contains("body") ||
      json_utils::count_name_bindings(module, callee) != 1)
      return false;
    std::vector<nlohmann::json> values;
    json_utils::collect_return_values(function["body"], values);
    return std::all_of(values.begin(), values.end(), [](const auto &v) {
      return v.value("_type", "") == "Constant";
    });
  }
  return false;
}

/// Whether the call on \p line follows the one top-level `from m import` that
/// binds \p name to the variable \p file defines as its only binding.
std::optional<bool> python_converter::import_binds_before(
  const std::string &name,
  const std::string &file,
  int line) const
{
  const nlohmann::json *import = nullptr;
  bool listed = false;
  for (const auto &stmt : (*ast_json)["body"])
  {
    if (stmt.value("_type", "") != "ImportFrom" || stmt["module"].is_null())
      continue;
    for (const auto &alias : stmt["names"])
    {
      const bool named = alias["name"] == name && alias["asname"].is_null();
      if (!named && alias["name"] != "*")
        continue;
      if (import != nullptr)
        return std::nullopt;
      import = &stmt;
      listed = named;
    }
  }
  if (
    import == nullptr ||
    json_utils::count_name_bindings(*ast_json, name) != listed)
    return std::nullopt;
  const auto module = module_ast_pool_.find((*import)["module"]);
  if (
    module == module_ast_pool_.end() ||
    module->second.value("filename", "") != file ||
    !binding_precedes(module->second, name, INT_MAX))
    return std::nullopt;
  return line > (*import)["end_lineno"].get<int>();
}

/// Whether \p name is a builtin the program may rebind, or is bound to a value
/// that cannot be called.
static bool
may_name_non_callable(const nlohmann::json &module, const std::string &name)
{
  return python_annotation_intrinsics::builtin_functions().contains(name) ||
         binds_constant_result(module, name);
}

/// A builtin called after the program rebound its name to a value that cannot
/// be called raises the TypeError of calling that value (#10162), and so does
/// a name bound to such a value, as a decorator returning one binds it. The
/// name is looked up in the scope first, so the builtin runs only while it is
/// unbound; a binding whose position against the call is not known is
/// refused rather than guessed.
std::optional<exprt>
python_converter::call_rebound_builtin(const nlohmann::json &element)
{
  const nlohmann::json &func = element["func"];
  if (
    func.value("_type", "") != "Name" ||
    !is_program_file(current_python_file) ||
    !may_name_non_callable(*ast_json, func["id"].get<std::string>()))
    return std::nullopt;

  const std::string name = func["id"];
  symbol_id sid = create_symbol_id();
  sid.set_object(name);
  const symbolt *var = find_symbol(sid.to_string());
  if (!var || var->is_type || may_be_callable(var->get_type()))
    return std::nullopt;

  const int line = element["lineno"].get<int>();
  std::optional<bool> bound;
  if (var->id == sid.to_string() && current_func_name_.empty())
    bound = binding_precedes(*ast_json, name, line);
  else if (var->id == sid.to_string())
  {
    const nlohmann::json function = current_user_function_node();
    if (!function.empty())
      bound = binding_precedes(function, name, line);
  }
  else if (current_func_name_.empty() && current_class_name_.empty())
    bound = import_binds_before(
      name, symbol_id::from_string(var->id.as_string()).get_filename(), line);

  if (!bound)
    throw std::runtime_error(
      "unsupported: call of '" + name +
      "', which the program rebinds to a value that is not callable");
  if (!*bound)
    return std::nullopt;
  return get_exception_handler().gen_exception_raise(
    "TypeError",
    "'" + type_handler_.type_to_string(var->get_type()) +
      "' object is not callable");
}

bool python_converter::may_be_callable(const typet &type)
{
  return type.is_nil() || type.id().empty() || type.is_code() ||
         (type.is_pointer() && type.subtype().is_code()) ||
         is_user_class_pointer(type) || is_user_class_struct_type(type);
}

// An argument that must not reach python_consteval as a plain constant.
static bool blocks_constant_call_fold(const nlohmann::json &arg_node)
{
  // Bignum literal (issue #4642): the constant carries `_bigint` and a
  // null `value`. Refuse to fold so the call falls back through to the
  // normal builder, whose recursion into get_literal raises the
  // overflow diagnostic. Without this guard the null `value` is taken
  // as Python None below and the bignum is silently consumed.
  const bool arg_is_bigint =
    arg_node["_type"] == "Constant" && arg_node.contains("_bigint");
  const bool usub_operand_is_bigint =
    arg_node["_type"] == "UnaryOp" && arg_node["op"]["_type"] == "USub" &&
    arg_node["operand"]["_type"] == "Constant" &&
    arg_node["operand"].contains("_bigint");
  // The callee would see a bytes literal as a str (see
  // contains_bytes_literal in python_consteval.cpp).
  const bool arg_is_bytes = arg_node.contains("encoded_bytes");
  return arg_is_bigint || usub_operand_is_bigint || arg_is_bytes;
}

exprt call_as_value(const exprt &call)
{
  if (
    !call.is_code() || call.statement() != "function_call" ||
    !to_code_function_call(to_code(call)).function().type().is_code())
    return call;
  const code_function_callt &code = to_code_function_call(to_code(call));
  side_effect_expr_function_callt value;
  value.location() = code.location();
  value.function() = code.function();
  value.arguments() = code.arguments();
  value.type() = to_code_type(code.function().type()).return_type();
  return value;
}

/// Whether \p type is the array of a str or bytes. A numpy array is passed as a
/// reference.
static bool is_immutable_array(const typet &type)
{
  return type.is_array() && (type_utils::is_char_storage(type.subtype()) ||
                             type_utils::is_bytes_array(type));
}

/// The elements a str or bytes argument \p arg points to, or \p arg itself.
static const exprt &argument_value(const exprt &arg)
{
  if (!arg.is_address_of())
    return arg;
  const exprt &object = arg.op0();
  const exprt &storage = object.is_index() ? object.op0() : object;
  return is_immutable_array(storage.type()) ? storage : arg;
}

/// The elements the tuple \p held read from \p variable, or nil. A walrus has
/// since rebound the variable to a tuple that begins with the same types.
static exprt kept_tuple_elements(
  const symbolt &variable,
  const typet &held,
  const namespacet &ns)
{
  const typet &now = ns.follow(variable.get_type());
  const typet &was = ns.follow(held);
  if (!tuple_handler::is_tuple_type(now) || !tuple_handler::is_tuple_type(was))
    return nil_exprt();
  const struct_typet::componentst &now_members =
    to_struct_type(now).components();
  const struct_typet::componentst &was_members =
    to_struct_type(was).components();
  if (was_members.size() > now_members.size())
    return nil_exprt();
  exprt kept = gen_zero(was);
  for (size_t i = 0; i < was_members.size(); ++i)
  {
    const struct_typet::componentt &member = was_members[i];
    if (
      member.get_name() != now_members[i].get_name() ||
      member.type() != now_members[i].type())
      return nil_exprt();
    if (!member.get_is_padding())
      kept.operands().at(i) = member_exprt(
        python_expr::build_symbol(variable), member.get_name(), member.type());
  }
  return kept;
}

/// \p value, or the pointer its variable now is. A walrus that binds a value of
/// another type or length retypes the variable after \p value was converted, so
/// what \p value reads is no longer what was stored.
exprt python_converter::current_storage(const exprt &value, bool hoist)
{
  const symbolt *variable =
    value.is_symbol() ? ns.lookup(value.identifier()) : nullptr;
  if (!variable)
  {
    for (const exprt &operand : value.operands())
      current_storage(operand, false);
    return value;
  }
  const typet &type = variable->get_type();
  if (
    ns.follow(type) == ns.follow(value.type()) ||
    (is_floatbv_type(python_expr::scalar_probe_type(type)) &&
     is_bv_type(python_expr::scalar_probe_type(value.type()))))
    return value;
  if (hoist && value.type().is_array() && type.is_pointer())
    return python_expr::build_symbol(*variable);
  // Retyped in place, a tuple rebound to a longer one still holds the elements
  // it had until the walrus runs (#13230).
  const exprt kept =
    hoist ? kept_tuple_elements(*variable, value.type(), ns) : nil_exprt();
  if (kept.is_not_nil())
    return kept;
  throw std::runtime_error(
    "Unsupported: a value read before a later walrus binds one of another "
    "type or length");
}

/// \p value as a temporary holding it reads it: through the address of its
/// first element if it is a str or bytes variable stored as an array. A later
/// assignment that resizes the variable retypes it to a pointer, and every read
/// of it takes that final type, this one too; an array cannot hold a pointer,
/// but the elements it points to read the same either way (#13229).
exprt python_converter::read_stored_str(const exprt &value)
{
  if (!value.is_symbol() || !is_immutable_array(value.type()))
    return value;
  const pointer_typet pointer(value.type());
  return dereference_exprt(
    typecast_exprt(string_handler_.get_array_base_address(value), pointer),
    pointer);
}

/// Binds the value of \p arg to a temporary: in \p planted if \p hoist, else
/// where \p arg stands, or in \p before_next for an array argument.
/// \p before_next is null when code planted ahead of it may change the array.
void python_converter::keep_argument(
  const nlohmann::json &call,
  exprt &arg,
  bool hoist,
  code_blockt &planted,
  code_blockt *before_next)
{
  const exprt value = current_storage(argument_value(arg), hoist);
  const bool is_array = value.type().is_array();
  if (
    is_array && (!safe_to_emit_side_effecting_statement() ||
                 !is_immutable_array(value.type())))
    return;
  // Bound where it stands, an array would decay to a pointer, which a number
  // parameter takes unchecked.
  const bool bind_before_next = arg.type().is_array() && !hoist;
  if (bind_before_next && !before_next)
    throw std::runtime_error(
      "Unsupported: a str or bytes argument read before a later argument's "
      "call here");

  const locationt location = get_location_from_decl(call);
  const exprt tmp = python_expr::build_symbol(
    create_tmp_symbol(call, "$arg$", value.type(), exprt()));
  code_declt decl(tmp);
  decl.location() = location;
  code_assignt assign(tmp, read_stored_str(value));
  assign.location() = location;

  code_blockt binding;
  code_blockt &in_place = bind_before_next ? *before_next : binding;
  // The callee reads the array's elements, so they outlive the binding.
  (hoist || is_array ? planted : binding).copy_to_operands(decl);
  (hoist ? planted : in_place).copy_to_operands(assign);
  arg = with_binding(
    binding,
    is_array && arg.is_address_of() ? array_argument_address(tmp) : tmp);
}

/// How often \p body binds \p name in its own scope in a statement that ends at
/// \p line or later, a loop counting twice since it may bind it again.
static size_t
bindings_from(const nlohmann::json &body, const std::string &name, int line)
{
  size_t bindings = 0;
  for (const auto &stmt : body)
  {
    // A def or a class is a scope of its own. A lowered loop has no position.
    const nlohmann::json end = stmt.value("end_lineno", nlohmann::json());
    if (stmt.contains("name") || (end.is_number() && end < line))
      continue;
    const std::string kind = stmt["_type"];
    const size_t bound = json_utils::count_name_bindings(stmt, name);
    bindings += kind == "For" || kind == "While" ? 2 * bound : bound;
  }
  return bindings;
}

/// Whether a function under \p node reads the \p name of the scope around it.
static bool
read_in_function(const nlohmann::json &node, const std::string &name)
{
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  if (
    (kind == "FunctionDef" || kind == "AsyncFunctionDef" || kind == "Lambda") &&
    !json_utils::count_name_bindings(node["args"], name) &&
    !(node["body"].is_array() && bindings_from(node["body"], name, 0)) &&
    json_utils::count_name_nodes(node, name))
    return true;
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), [&](const nlohmann::json &c) {
           return read_in_function(c, name);
         });
}

/// The statements of the scope of the variable \p symbol.
const nlohmann::json &
python_converter::scope_statements(const symbolt &symbol) const
{
  return symbol.file_local && enclosing_function_node_
           ? (*enclosing_function_node_)["body"]
           : (*ast_json)["body"];
}

/// Whether the literal last converted for \p symbol may not be what a read
/// finds: a function rebinds it through global or nonlocal, or reads it while
/// its own scope binds it more than once.
bool python_converter::rebound_across_scopes(const symbolt &symbol)
{
  const auto [it, added] =
    rebound_across_scopes_.emplace(symbol.id.as_string(), false);
  if (added)
  {
    const nlohmann::json &body = scope_statements(symbol);
    const std::string name = symbol.name.as_string();
    it->second =
      json_utils::rebinds_outer(body, name) ||
      (bindings_from(body, name, 0) > 1 && read_in_function(body, name));
  }
  return it->second;
}

/// Whether \p value is a literal of \p type, a choice between two, or a name
/// that \p scope, if given, only binds to such values.
bool python_converter::is_literal_of(
  const nlohmann::json &value,
  const typet &type,
  const nlohmann::json *scope)
{
  const std::string kind = value["_type"];
  if (kind == "IfExp")
    return is_literal_of(value["body"], type, scope) &&
           is_literal_of(value["orelse"], type, scope);
  if (kind != "Name" || !scope)
    return kind == "Constant" && get_expr(value).type() == type;

  const std::string name = value["id"];
  // In `s = t; t = s`, the other bindings of the two decide.
  if (!literal_names_.insert(name).second)
    return true;
  const bool literals = bindings_from(*scope, name, 0) &&
                        binds_only_literals(*scope, name, type, scope);
  literal_names_.erase(name);
  return literals;
}

/// Whether each binding of \p name in the scope of \p node, or in a function
/// that declares it global or nonlocal, assigns what is_literal_of() accepts
/// for \p scope. Another value may retype the variable, and a copy of \p type
/// would then read the wrong length.
bool python_converter::binds_only_literals(
  const nlohmann::json &node,
  const std::string &name,
  const typet &type,
  const nlohmann::json *scope)
{
  const auto in_children = [&](const nlohmann::json &parent) {
    return std::all_of(parent.begin(), parent.end(), [&](const auto &child) {
      return !child.is_structured() ||
             binds_only_literals(child, name, type, scope);
    });
  };
  if (!node.is_object())
    return in_children(node);
  if (node.contains("name") && node.contains("body"))
    // A name the function reads may be a variable of its own.
    return !json_utils::count_outer_declarations(node["body"], name) ||
           binds_only_literals(node["body"], name, type);
  const std::string kind = node.value("_type", "");
  if (kind == "Global" || kind == "Nonlocal")
    return true;
  if (const auto *value = json_utils::plain_assigned_value(node, name))
    return is_literal_of(*value, type, scope);
  if (kind == "Name" || kind == "alias" || kind == "ExceptHandler")
    return json_utils::count_name_bindings(node, name) == 0;
  return in_children(node);
}

/// Whether the str variable \p symbol is bound more than once in its scope,
/// and not only to literals of \p type.
bool python_converter::takes_other_strs(
  const symbolt &symbol,
  const typet &type)
{
  const nlohmann::json &scope = scope_statements(symbol);
  const std::string name = symbol.name.as_string();
  return !type_utils::is_bytes_array(type) &&
         bindings_from(scope, name, 0) > 1 &&
         !binds_only_literals(scope, name, type, &scope);
}

/// Whether the variable \p arg may be bound, to a value of the same type, once
/// \p call has read it.
bool python_converter::may_be_rebound(
  const nlohmann::json &call,
  const exprt &arg)
{
  const symbolt *variable = ns.lookup(arg.identifier());
  if (!variable)
    return false;
  const std::string name = variable->name.as_string();
  const nlohmann::json at = call.value("lineno", nlohmann::json());
  const int line = at.is_number() ? at.get<int>() : 0;
  const bool local = variable->file_local;
  if (local && !enclosing_function_node_)
    return false;
  const nlohmann::json &body =
    local ? (*enclosing_function_node_)["body"] : (*ast_json)["body"];
  // A function may run between any two of the module's bindings.
  const bool any_order = !local && enclosing_function_node_;
  return (json_utils::count_outer_declarations(body, name) ||
          bindings_from(body, name, any_order ? 0 : line) > any_order) &&
         binds_only_literals(body, name, arg.type(), &body);
}

/// \p arg, or a copy of it if it is a str or bytes variable that may be bound
/// again: a parameter points at its argument's elements, which the binding
/// overwrites (#13012). The callee may store or return the parameter, so the
/// copy is on the heap. A copy is another object to `is`.
exprt python_converter::detach_argument(
  const nlohmann::json &call,
  const exprt &arg)
{
  if (
    !arg.is_symbol() || !is_immutable_array(arg.type()) ||
    !to_array_type(arg.type()).size().is_constant() ||
    !may_be_rebound(call, arg) || program_observes_identity())
    return arg;
  const typet pointer = gen_pointer_type(arg.type());
  code_blockt binding;
  const exprt copy =
    box_value_on_heap(arg, get_location_from_decl(call), binding, pointer);
  return dereference_exprt(with_binding(binding, copy), pointer);
}

/// Converts \p node, the argument of \p call for \p slot of \p args. Python
/// reads an argument before a later one runs, but goto conversion moves the
/// calls in a call's arguments ahead of the reads (#12759), so this binds each
/// earlier argument whose value \p node may change.
exprt python_converter::convert_argument(
  const nlohmann::json &call,
  const nlohmann::json &node,
  exprt::operandst &args,
  size_t slot)
{
  code_blockt *const block = current_block;
  if (!block)
    return get_expr(node);

  const size_t planted_from = block->operands().size();
  exprt next = get_expr(node);
  // No variable is asked about, so this holds only if next makes a call.
  const bool effect = may_write(next, nil_exprt(), true);
  // Whether what node planted, a walrus's assignment (#12910) say, may write
  // what arg reads; calls tells whether a call counts.
  const auto overwritten = [&](const exprt &arg, bool calls) {
    return std::any_of(
      block->operands().begin() + planted_from,
      block->operands().end(),
      [&](const exprt &code) {
        return may_write(code, argument_value(arg), calls);
      });
  };
  // Slot order is not evaluation order where node planted statements, or where
  // a keyword fills a slot ahead of an argument evaluated before it.
  const bool ordered =
    std::none_of(
      args.begin(),
      args.end(),
      [&](const exprt &arg) { return overwritten(arg, true); }) &&
    std::none_of(args.begin() + slot, args.end(), [&](const exprt &arg) {
      return has_side_effect(arg) ||
             (effect && reads_shared_storage(argument_value(arg)));
    });
  if (ordered && !effect)
    return detach_argument(call, next);

  const bool hoist = !ordered && can_emit_operand_statement();
  code_blockt kept;
  code_blockt before_next;
  for (exprt &arg : args)
    if (
      reads_shared_storage(argument_value(arg)) || overwritten(arg, false) ||
      (hoist && has_side_effect(arg)))
      keep_argument(call, arg, hoist, kept, ordered ? &before_next : nullptr);
  block->operands().insert(
    block->operands().begin() + planted_from,
    kept.operands().begin(),
    kept.operands().end());
  return before_next.operands().empty()
           ? detach_argument(call, next)
           : with_binding(before_next, call_as_value(next));
}

/// The type of the function a call of the name `name` runs: the function a
/// variable holds, else a nested or module function of that name.
typet python_converter::named_callee_type(const std::string &name)
{
  // A variable of that name, such as a parameter, shadows the function.
  const std::string var_id = resolve_name_symbol_id(name);
  if (!var_id.empty())
  {
    const typet &type = symbol_table_.find_symbol(var_id)->get_type();
    return type.is_pointer() ? type.subtype() : typet();
  }
  const symbolt *fn = find_nested_function_symbol(name);
  if (!fn)
    fn = find_symbol(symbol_id(current_python_file, "", name).to_string());
  return fn ? fn->get_type() : typet();
}

/// The function a call of `callee` returns, when its type is known before
/// converting it: `get()` or `get()()` where `get` names a function.
std::optional<code_typet>
python_converter::returned_function(const nlohmann::json &callee)
{
  if (callee.value("_type", "") != "Call")
    return std::nullopt;
  const nlohmann::json &func = callee["func"];
  typet returned;
  if (func.value("_type", "") == "Name")
  {
    const typet fn = named_callee_type(func["id"].get<std::string>());
    if (!fn.is_code())
      return std::nullopt;
    returned = to_code_type(fn).return_type();
  }
  else if (std::optional<code_typet> outer = returned_function(func))
    returned = outer->return_type();
  if (returned.is_pointer() && returned.subtype().is_code())
    return to_code_type(returned.subtype());
  return candidates_signature(callee);
}

/// The signature every function `callee` may evaluate to shares, when they
/// are all of this module: `get()(h)` with `get` returning a function that
/// returns its argument (#8961).
std::optional<code_typet>
python_converter::candidates_signature(const nlohmann::json &callee)
{
  const auto candidates = function_values(*ast_json, {}).of(callee);
  if (!candidates || candidates->empty())
    return std::nullopt;
  std::optional<code_typet> shared;
  for (const function_values::candidate &c : *candidates)
  {
    if (c.module != ast_json)
      return std::nullopt;
    const typet fn = named_callee_type((*c.def)["name"].get<std::string>());
    if (!fn.is_code() || (shared && !same_signature(*shared, to_code_type(fn))))
      return std::nullopt;
    shared = to_code_type(fn);
  }
  return shared;
}

/// Keyword, starred and default arguments of a call of an expression's result
/// are not bound.
static void
refuse_unbound_arguments(const nlohmann::json &element, bool is_lambda)
{
  const auto is_starred = [](const nlohmann::json &arg) {
    return arg.value("_type", "") == "Starred";
  };
  if (
    (element.contains("keywords") && !element["keywords"].empty()) ||
    std::any_of(element["args"].begin(), element["args"].end(), is_starred) ||
    (is_lambda && !element["func"]["args"]["defaults"].empty()))
    throw std::runtime_error(
      "calling the result of an expression with keyword, starred or default "
      "arguments is not supported");
}

/// Whether an argument of type `arg` binds `param` as it is, a string
/// decaying to a pointer to its first character.
static bool passes_as(const typet &arg, const code_typet::argumentt &param)
{
  return arg == param.type() || (arg.is_array() && param.type().is_pointer() &&
                                 arg.subtype() == param.type().subtype());
}

static void refuse_unbound_parameters(
  const side_effect_expr_function_callt &call,
  const code_typet &callee_type,
  bool is_lambda)
{
  if (callee_type.arguments().size() != call.arguments().size())
    throw std::runtime_error(
      "calling the result of an expression with a different number of "
      "arguments is not supported");
  for (std::size_t i = 0; is_lambda && i < call.arguments().size(); ++i)
    if (!passes_as(call.arguments()[i].type(), callee_type.arguments()[i]))
      throw std::runtime_error(
        "calling a lambda directly with an argument of this type is not "
        "supported");
}

void python_converter::convert_lambda_call(
  const nlohmann::json &element,
  side_effect_expr_function_callt &call)
{
  // A lambda's conversion emits no code, so its arguments may be converted
  // first and give a scalar parameter its type. A list parameter is not
  // modelled (#7328), so other arguments must match the parameter as it is.
  std::vector<std::optional<typet>> types;
  for (const auto &arg : element["args"])
  {
    call.arguments().push_back(call_as_value(convert_argument(
      element, arg, call.arguments(), call.arguments().size())));
    const typet &type = call.arguments().back().type();
    const type2tc probe = python_expr::scalar_probe_type(type);
    types.push_back(
      is_signedbv_type(probe) || is_floatbv_type(probe) || is_bool_type(probe)
        ? std::optional<typet>(type)
        : std::nullopt);
  }
  call.function() = get_lambda_expr(element["func"], types);
}

/// Whether every name @p node reads is one of @p params.
static bool
reads_only(const nlohmann::json &node, const std::set<std::string> &params)
{
  if (node.is_object() && node.value("_type", "") == "Name")
    return params.contains(node.value("id", ""));
  for (const auto &child : node)
    if (child.is_structured() && !reads_only(child, params))
      return false;
  return true;
}

/// How many of the parameters in @p args are named @p name.
static size_t
own_parameters_named(const nlohmann::json &args, const std::string &name)
{
  size_t n = 0;
  for (const char *field : {"posonlyargs", "args", "kwonlyargs"})
    if (args.contains(field))
      for (const auto &arg : args[field])
        n += arg.value("arg", "") == name;
  for (const char *field : {"vararg", "kwarg"})
    if (args.contains(field) && args[field].is_object())
      n += args[field].value("arg", "") == name;
  return n;
}

void python_converter::pass_str_literals(
  const nlohmann::json &args,
  const code_typet *callee,
  exprt::operandst &arguments)
{
  if (!callee)
    return;
  const std::size_t first = arguments.size() - args.size();
  for (std::size_t i = 0; i < args.size(); ++i)
  {
    const nlohmann::json &arg = args[i];
    exprt &value = arguments[first + i];
    // A str literal bound to a str parameter is passed as a string constant,
    // as a direct call passes it, so the callee knows it is not null (#12815).
    if (
      first + i < callee->arguments().size() &&
      callee->arguments()[first + i].type().is_pointer() &&
      value.type().is_array() && arg.value("_type", "") == "Constant" &&
      arg["value"].is_string() && !is_bytes_literal(arg))
      value = string_constantt(
        arg["value"].get<std::string>(),
        value.type(),
        string_constantt::k_default);
  }
}

/// The variable a call `name(...)` reads its callee from, `name` being
/// \p func. A function body is converted before the module binds a global it
/// calls through (#10635).
symbolt *python_converter::find_callee_variable(const nlohmann::json &func)
{
  symbol_id sid = create_symbol_id();
  sid.set_object(func["id"].get<std::string>());
  if (symbolt *symbol = find_symbol(sid.to_string()))
    return symbol;
  if (current_func_name_.empty())
    return nullptr;
  symbolt *symbol = find_global_symbol(sid);
  if (symbol)
    guard_unbound_global(symbol->id.as_string(), sid.get_object(), func);
  return symbol;
}

/// The lambda @p name is bound to in @p body: `name = lambda ...`, or
/// `name = make()` where `make` returns a lambda reading only its parameters.
static nlohmann::json lambda_bound_to(
  const std::string &name,
  const nlohmann::json &body,
  const nlohmann::json &ast)
{
  for (const auto &stmt : body)
  {
    const nlohmann::json *target = binding_target(stmt);
    if (target == nullptr || target->value("id", "") != name)
      continue;
    const nlohmann::json &value = stmt["value"];
    // A bare annotation `name: T` binds nothing.
    if (value.is_null())
      continue;
    if (value.value("_type", "") == "Lambda")
      return value;
    if (
      value.value("_type", "") != "Call" ||
      value["func"].value("_type", "") != "Name")
      return nlohmann::json();
    const nlohmann::json make =
      json_utils::try_find_function(ast["body"], value["func"].value("id", ""));
    if (!make.contains("body"))
      return nlohmann::json();
    for (const auto &ret : make["body"])
    {
      const nlohmann::json &lambda =
        ret.value("_type", "") == "Return" ? ret["value"] : nlohmann::json();
      if (!lambda.is_object() || lambda.value("_type", "") != "Lambda")
        continue;
      std::set<std::string> params;
      for (const auto &arg : lambda["args"]["args"])
        params.insert(arg.value("arg", ""));
      if (reads_only(lambda["body"], params))
        return lambda;
    }
    return nlohmann::json();
  }
  return nlohmann::json();
}

const symbolt *python_converter::lambda_copy_for_call(
  const nlohmann::json &call,
  const symbolt &var)
{
  const typet &type = var.get_type();
  const std::string name = call["func"].value("id", "");
  if (
    !type.is_pointer() || !type.subtype().is_code() ||
    current_func_name_.starts_with("lam"))
    return nullptr;

  nlohmann::json scope = json_utils::find_function_by_path(
    *ast_json, json_utils::split_function_path(current_func_name_));
  if (!scope.contains("body"))
    scope = *ast_json;
  nlohmann::json lambda = lambda_bound_to(name, scope["body"], *ast_json);
  if (lambda.empty())
    lambda = lambda_bound_to(name, (*ast_json)["body"], *ast_json);
  // A parameter of the lambda named like it (`x = lambda x: ...`) binds only
  // inside the lambda (#10558).
  if (
    lambda.empty() || count_bindings(*ast_json, name) !=
                        1 + own_parameters_named(lambda["args"], name))
    return nullptr;

  const std::vector<std::optional<typet>> types =
    lambda_handler_->narrowed_parameter_types(
      call, scope, to_code_type(type.subtype()));
  if (types.empty())
    return nullptr;

  std::string key = var.id.as_string();
  for (const auto &t : types)
    key += t->is_signedbv() ? 'i' : '-';
  auto [it, inserted] = lambda_copies_.try_emplace(key);
  if (inserted)
  {
    const typet saved_element_type = current_element_type;
    it->second = get_lambda_expr(lambda, types).identifier();
    current_element_type = saved_element_type;
  }
  return symbol_table_.find_symbol(it->second);
}

bool python_converter::call_lambda_copy(
  const nlohmann::json &element,
  const symbolt &var,
  side_effect_expr_function_callt &call,
  const code_typet *&callee_type)
{
  const symbolt *copy = lambda_copy_for_call(element, var);
  if (!copy)
    return false;
  call.function() = symbol_expr(*copy);
  callee_type = &to_code_type(copy->get_type());
  call.type() = callee_type->return_type();
  return true;
}

/// Fills in \p call, whose type is known and whose arguments are those bound to
/// \p callee, as the call \p element of the function \p callee holds. Python
/// reads the callee before the arguments run (#12995).
void python_converter::convert_held_call(
  const nlohmann::json &element,
  exprt callee,
  side_effect_expr_function_callt &call)
{
  const bool is_function_pointer =
    callee.type().is_pointer() && callee.type().subtype().is_code();
  if (is_function_pointer)
  {
    // A dict holds its functions by a pointer with no return type.
    code_typet signature = to_code_type(callee.type().subtype());
    signature.return_type() = call.type();
    if (callee.type().subtype() != signature)
      callee = typecast_exprt(callee, pointer_typet(signature));
  }

  exprt::operandst operands{callee};
  operands.insert(
    operands.end(), call.arguments().begin(), call.arguments().end());
  for (const auto &arg : element["args"])
    operands.push_back(to_value_expr(
      call_as_value(convert_argument(element, arg, operands, operands.size())),
      ns));

  // A function-typed callee: a statement made of this call, as a list
  // append inside a comprehension makes it, is not dereferenced for it
  // (#13017). A call that may return different types keeps the pointer,
  // which guard_tagged_callee checks ahead of the call.
  call.function() = callee;
  if (is_function_pointer)
    call.function() = element.contains("esbmc_tagged_call")
                        ? operands.front()
                        : dereference_exprt(operands.front(), callee.type());
  call.arguments().assign(operands.begin() + 1, operands.end());
}

std::optional<exprt>
python_converter::call_returned_function(const nlohmann::json &element)
{
  const nlohmann::json &inner = element["func"];
  const bool is_lambda = inner.value("_type", "") == "Lambda";
  std::optional<code_typet> callee_type = returned_function(inner);
  if (!is_lambda && !callee_type)
    return std::nullopt;
  refuse_unbound_arguments(element, is_lambda);

  side_effect_expr_function_callt call;
  call.location() = get_location_from_decl(element);
  if (is_lambda)
  {
    convert_lambda_call(element, call);
    callee_type = to_code_type(call.function().type());
  }
  else
  {
    exprt callee = call_as_value(get_expr(inner));
    // The preprocessor found the functions this call may reach, which return
    // a tagged value; the type of a function of another module returning
    // them does not say so (#10342). guard_tagged_callee reads the callee
    // ahead of the call, so a call returning it runs once, into a temporary.
    if (element.contains("esbmc_tagged_call"))
    {
      callee_type->return_type() = type_handler_.get_tagged_object_type();
      if (can_emit_operand_statement())
        callee =
          hoist_side_effecting_operand(callee, element, "$tagged_callee$");
    }
    const typet callee_pointer = pointer_typet(*callee_type);
    if (callee.type() != callee_pointer)
      callee = typecast_exprt(callee, callee_pointer);
    call.type() = callee_type->return_type();
    convert_held_call(element, callee, call);
  }
  refuse_unbound_parameters(call, *callee_type, is_lambda);
  call.type() = callee_type->return_type();
  return call;
}

// The argument of list(...). A 1-D numpy array held in a static array
// becomes the list of its elements, as a.tolist() builds it: the array
// itself would reach list operations that expect a list object.
exprt python_converter::list_argument_expr(const nlohmann::json &arg)
{
  const std::string id = arg.value("_type", "") == "Name"
                           ? resolve_name_symbol_id(arg.value("id", ""))
                           : std::string();
  const symbolt *symbol = id.empty() ? nullptr : symbol_table_.find_symbol(id);
  if (symbol == nullptr || !numpy_array_symbols_.contains(id))
    return get_expr(arg);
  const typet type = ns.follow(symbol->get_type());
  std::optional<exprt> elements;
  if (type.is_array() && !ns.follow(type.subtype()).is_array())
    elements = build_numpy_descriptor_materialized_list(arg, true);
  return elements ? *elements : get_expr(arg);
}

// The `return` statements of a function body, not of the defs nested in it.
static void collect_own_returns(
  const nlohmann::json &node,
  std::vector<nlohmann::json> &out)
{
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  if (type == "Return")
    out.push_back(node);
  if (
    type == "FunctionDef" || type == "AsyncFunctionDef" || type == "ClassDef" ||
    type == "Lambda")
    return;
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      collect_own_returns(child, out);
}

// Whether `body` assigns a dict literal to the name `name`.
static bool
binds_dict_literal(const nlohmann::json &body, const nlohmann::json &name)
{
  if (name.value("_type", "") != "Name")
    return false;
  for (const auto &stmt : body)
  {
    const std::string type = stmt.value("_type", "");
    if (
      (type != "Assign" && type != "AnnAssign") || !stmt["value"].is_object() ||
      stmt["value"].value("_type", "") != "Dict")
      continue;
    const nlohmann::json targets = type == "Assign"
                                     ? stmt["targets"]
                                     : nlohmann::json::array({stmt["target"]});
    for (const auto &t : targets)
      if (is_name(t, name["id"]))
        return true;
  }
  return false;
}

// The values of the dicts a top-level function returns, if every return in
// its own body is a dict literal or a name bound to one (#8946). False
// otherwise.
static bool returned_dict_values(
  const nlohmann::json &module,
  const nlohmann::json &call,
  std::vector<nlohmann::json> &out)
{
  if (call["func"].value("_type", "") != "Name")
    return false;
  const std::string name = call["func"]["id"];
  for (const auto &def : module["body"])
  {
    if (def.value("_type", "") != "FunctionDef" || def["name"] != name)
      continue;
    std::vector<nlohmann::json> returns;
    collect_own_returns(def["body"], returns);
    for (const auto &ret : returns)
      if (
        ret["value"].value("_type", "") != "Dict" &&
        !binds_dict_literal(def["body"], ret["value"]))
        return false;
    for (const auto &ret : returns)
      if (ret["value"]["_type"] == "Name")
        json_utils::collect_dict_values(module, ret["value"]["id"], out);
      else
        json_utils::push_dict_values(ret["value"], out);
    return !returns.empty();
  }
  return false;
}

// The root name and depth of a subscript chain, e.g. `d` and 2 for `d[a][b]`.
static const nlohmann::json &
subscript_root(const nlohmann::json &node, int &depth)
{
  if (node.value("_type", "") != "Subscript")
    return node;
  ++depth;
  return subscript_root(node["value"], depth);
}

// The values stored through a subscript chain as deep as `container[k]`,
// e.g. `f` in `d[a][b] = f` for `d[a]` (#8946).
static void collect_nested_stores(
  const nlohmann::json &node,
  const nlohmann::json &container,
  std::vector<nlohmann::json> &out)
{
  int depth = 1;
  const nlohmann::json &root = subscript_root(container, depth);
  if (root.value("_type", "") != "Name")
    return;
  if (node.is_object() && node.value("_type", "") == "Assign")
    for (const auto &t : node["targets"])
    {
      int d = 0;
      if (is_name(subscript_root(t, d), root["id"]) && d == depth)
        json_utils::push_dict_values(node["value"], out);
    }
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      collect_nested_stores(child, container, out);
}

// The values the dict `container` may hold: a literal's, every value stored
// into a named dict, or for `d[k]` the values of each dict literal d holds
// (#8768). False when they cannot be listed.
bool python_converter::dict_values(
  const nlohmann::json &container,
  std::vector<nlohmann::json> &out)
{
  const std::string type = container.value("_type", "");
  if (type == "Dict")
    json_utils::push_dict_values(container, out);
  else if (type == "Name")
  {
    std::vector<nlohmann::json> stored;
    json_utils::collect_dict_values(*ast_json, container["id"], stored);
    for (const auto &v : stored)
    {
      // A nondet collection's elements are never functions (#8947).
      if (
        v.value("_type", "") == "Call" &&
        type_utils::is_nondet_collection_builder(v["func"].value("id", "")))
        continue;
      if (
        v.value("_type", "") != "Call" ||
        !returned_dict_values(*ast_json, v, out))
        out.push_back(v);
    }
    // A parameter holds what its callers pass (#9211). Only a dict literal
    // is taken: a named dict may be changed through an alias.
    function_values values(*ast_json, {});
    if (const auto args = values.parameter_arguments(container))
      for (const nlohmann::json *arg : *args)
      {
        if (arg->value("_type", "") != "Dict")
          return false;
        json_utils::push_dict_values(*arg, out);
      }
  }
  else if (type == "Subscript")
  {
    std::vector<nlohmann::json> outer;
    if (!dict_values(container["value"], outer))
      return false;
    for (const auto &v : outer)
    {
      if (v.value("_type", "") != "Dict")
        return false;
      json_utils::push_dict_values(v, out);
    }
    collect_nested_stores(*ast_json, container, out);
  }
  return true;
}

// Kinds of expression that never evaluate to a function.
static bool is_data_syntax(const nlohmann::json &value)
{
  static const std::set<std::string> kinds = {
    "Constant",
    "JoinedStr",
    "List",
    "Tuple",
    "Set",
    "Dict",
    "ListComp",
    "SetComp",
    "DictComp",
    "BinOp",
    "UnaryOp",
    "Compare"};
  return kinds.contains(value.value("_type", ""));
}

// The code type of the function a stored value names, or nil.
typet python_converter::stored_function_code_type(const nlohmann::json &value)
{
  if (value.value("_type", "") != "Name")
    return typet();
  const std::string name = value["id"].get<std::string>();
  symbol_id id = create_symbol_id();
  id.set_object(name);
  const symbolt *named = find_symbol(id.to_string());
  if (!named)
    named = find_nested_function_symbol(name);
  if (!named)
    named =
      symbol_table_.find_symbol(symbol_id(python_file(), "", name).to_string());
  if (!named)
    return typet();
  const typet &t = named->get_type();
  return t.is_pointer() ? t.subtype() : t;
}

// Whether `t` is a function type whose return type is known.
static bool is_typed_function(const typet &t)
{
  if (!t.is_code())
    return false;
  const typet &ret = to_code_type(t).return_type();
  return !ret.is_nil() && !ret.is_empty();
}

std::optional<typet>
python_converter::dict_read_function_type(const nlohmann::json &element)
{
  std::vector<nlohmann::json> values;
  if (is_converting_lhs || !dict_values(element["value"], values))
    return std::nullopt;
  function_values functions(*ast_json, {});
  std::optional<typet> shared;
  bool function = false;
  bool precise = true;
  for (const auto &v : values)
  {
    const typet t = stored_function_code_type(v);
    if (is_typed_function(t))
    {
      function = true;
      precise &=
        !shared || same_signature(to_code_type(*shared), to_code_type(t));
      shared = t;
      continue;
    }
    precise = false;
    function = function || t.is_code() || v.value("_type", "") == "Lambda" ||
               (!is_data_syntax(v) && functions.of(v));
  }
  if (!function)
    return std::nullopt;
  if (!precise)
    throw std::runtime_error(
      "unsupported: reading a value from a dict whose values are not all "
      "functions of one known signature");
  return pointer_typet(*shared);
}

[[noreturn]] static void refuse_mixed_return_types()
{
  throw std::runtime_error(
    "unsupported: a dict holds functions with different return types, "
    "so the type of a call through it is not known");
}

typet python_converter::stored_function_return_type(const nlohmann::json &value)
{
  if (value.value("_type", "") == "Lambda" && value.contains("body"))
    return lambda_handler_->infer_lambda_return_type(value["body"]);
  if (value.value("_type", "") == "Call")
    return returned_function_return_type(value);
  if (value.value("_type", "") != "Name")
    return typet();
  const exprt fn = get_expr(value);
  const typet &t = fn.type().is_pointer() ? fn.type().subtype() : fn.type();
  if (!t.is_code())
    return typet();
  const typet &ret = to_code_type(t).return_type();
  return ret.is_nil() && fn.is_symbol()
           ? forward_function_return_type(value["id"], fn)
           : ret;
}

/// The return type shared by every function `call` may return, e.g. `pick()`
/// returning `f` (#8891); nil when they are not all of this module or differ.
typet python_converter::returned_function_return_type(
  const nlohmann::json &call)
{
  function_values values(*ast_json, {});
  const auto candidates = values.of(call);
  if (!candidates)
    return typet();
  std::optional<typet> shared;
  for (const function_values::candidate &c : *candidates)
  {
    if (c.module != ast_json)
      return typet();
    nlohmann::json name = {
      {"_type", "Name"},
      {"id", (*c.def)["name"]},
      {"ctx", {{"_type", "Load"}}}};
    copy_location_fields_from_decl(call, name);
    const typet ret = stored_function_return_type(name);
    if (ret.is_nil() || ret.id().empty())
      return typet();
    if (shared && *shared != ret)
      refuse_mixed_return_types();
    shared = ret;
  }
  return shared ? *shared : typet();
}

std::optional<typet>
python_converter::dict_function_return_type(const nlohmann::json &container)
{
  std::vector<nlohmann::json> values;
  if (!dict_values(container, values))
    return std::nullopt;

  std::optional<typet> shared;
  for (const auto &v : values)
  {
    // A literal is never the function called, so it decides nothing.
    if (v.value("_type", "") == "Constant")
      continue;
    const typet ret = stored_function_return_type(v);
    if (ret.is_nil() || ret.id().empty())
      return std::nullopt;
    if (shared && *shared != ret)
      refuse_mixed_return_types();
    shared = ret;
  }
  return shared;
}

/// A call through a subscript passes only positional arguments, so a keyword
/// argument would be dropped.
static void refuse_subscript_keywords(const nlohmann::json &call)
{
  if (!call.value("keywords", nlohmann::json::array()).empty())
    throw std::runtime_error(
      "keyword arguments in a call through a function value are not yet "
      "supported");
}

typet python_converter::subscript_call_return_type(
  const exprt &func_ptr,
  const nlohmann::json &call)
{
  // The preprocessor found the functions this call may reach, which return
  // a tagged value.
  if (call.contains("esbmc_tagged_call"))
    return type_handler_.get_tagged_object_type();
  const nlohmann::json &func_node = call["func"];
  // A function read from a list keeps its code type, so its own return type
  // is known; the enclosing function's return type is only a guess.
  const typet &ptr_type = func_ptr.type();
  if (ptr_type.is_pointer() && ptr_type.subtype().is_code())
  {
    const typet &ret = to_code_type(ptr_type.subtype()).return_type();
    if (!ret.is_nil() && !ret.is_empty())
      return ret;
  }

  // A dict holds its functions by a pointer with no return type, so take the
  // one every function stored into that dict returns.
  if (
    std::optional<typet> stored = dict_function_return_type(func_node["value"]))
    return *stored;

  // Otherwise prefer the current function's declared return type, then try
  // to infer from any lambda body in the dict literal.
  typet ret_type = current_func_return_type_;
  if (ret_type.is_empty() && func_node["value"]["_type"] == "Dict")
  {
    for (const auto &val : func_node["value"]["values"])
    {
      if (val["_type"] == "Lambda" && val.contains("body"))
      {
        ret_type = lambda_handler_->infer_lambda_return_type(val["body"]);
        break;
      }
    }
  }
  if (ret_type.is_empty())
    ret_type = double_type();
  return ret_type;
}

// Appends to `args` the defaults of the parameters of `type` it leaves out.
// Stops at a parameter with no default, or with a string/array default: one is
// stored raw (a char array) and needs the string_constantt/address-of
// conversion finalize_call applies to direct calls; pushing it here would pass
// an unconverted array->pointer argument (right content but wrong len()).
// Returns whether every parameter is then covered.
static bool
append_default_arguments(const code_typet &type, exprt::operandst &args)
{
  const auto &params = type.arguments();
  for (std::size_t i = args.size(); i < params.size(); ++i)
  {
    if (!params[i].has_default_value())
      return false;
    exprt default_val = params[i].default_value();
    if (default_val.type().is_array())
      return false;
    if (default_val.type().is_code() && default_val.is_symbol())
      default_val = address_of_exprt(default_val);
    args.push_back(default_val);
  }
  return args.size() == params.size();
}

/// For user-defined functions, unknown kwargs are a TypeError. Free builtins
/// and models (e.g. sorted(key=...), max(key=...)) skip them, but a model
/// class method that dropped one would verify a call whose effect it never
/// modelled, such as Counter.update(a=1) (#10500).
static void reject_unknown_keyword(
  const nlohmann::json &ast,
  const symbolt &func,
  const std::string &arg_name)
{
  const std::string name = func.name.as_string();
  if (search_function_in_ast(ast, name))
    throw std::runtime_error(
      "Unknown keyword argument: " + arg_name + " in function " + name);
  if (func.id.as_string().contains("@C@"))
    throw std::runtime_error(
      "Unsupported: keyword argument '" + arg_name +
      "' to the modelled method " + name);
}

/// \p arg for a parameter of the dict type \p dict_type, which holds None as a
/// dict with no lists: None, or what an Optional[dict] holds.
exprt python_converter::dict_argument(
  const nlohmann::json &element,
  const typet &dict_type,
  const exprt &arg)
{
  if (type_utils::is_none_type(arg.type()))
    return gen_zero(dict_type);
  if (!is_optional_dict(arg.type()))
    return arg;
  if (!arg.type().is_pointer())
  {
    const exprt optional = materialize_optional(arg, element);
    return if_exprt(
      member_exprt(optional, "is_none", bool_type()),
      gen_zero(dict_type),
      unwrap_optional_if_needed(optional, element));
  }
  const typet pointee = nullable_dict_pointee(arg.type());
  const exprt dict = hoist_side_effecting_operand(arg, element, "$dict_arg$");
  return if_exprt(
    equality_exprt(dict, gen_zero(dict.type())),
    gen_zero(dict_type),
    python_expr::build_dereference(dict, pointee));
}

void python_converter::coerce_dict_arguments(
  const nlohmann::json &element,
  const code_typet &type,
  exprt::operandst &args)
{
  const code_typet::argumentst &params = type.arguments();
  for (std::size_t i = 0; i < args.size() && i < params.size(); ++i)
  {
    const typet held_type = ns.follow(params[i].type());
    if (dict_handler_->is_dict_type(held_type))
      args[i] = dict_argument(element, held_type, args[i]);
  }
}

/// Passes a struct argument to a pointer parameter by address. An rvalue
/// struct is first materialised in a temporary.
void python_converter::coerce_struct_argument(
  const nlohmann::json &element,
  const typet &param_type,
  const typet &arg_actual_type,
  exprt &arg)
{
  const typet held_type = ns.follow(param_type);
  if (dict_handler_->is_dict_type(held_type))
    arg = dict_argument(element, held_type, arg);

  // Handle union types: if param is pointer and arg is struct (or
  // symbol to struct), take address. This is the post-processing pass
  // for general pointer-to-struct coercion. NOTE:
  // function_call_expr.cpp also has an earlier coercion pass that
  // specifically handles char[0]* union parameters (str | T pattern).
  // These two mechanisms are complementary: the pass here handles the
  // general case; the earlier pass handles the specific char[0]* union
  // representation and also materialises non-symbol struct temporaries.
  if (
    param_type.is_pointer() && arg_actual_type.is_struct() &&
    !arg.is_address_of() && !arg_actual_type.is_pointer())
  {
    // Rvalue structs (e.g. the constant `__ESBMC_PySliceObj` produced
    // by `a[i:j]`, or a call returning a by-value class instance)
    // cannot be the operand of `address_of` at the SMT level.
    // Materialise them in a temp symbol first so the address we hand to
    // the callee points at a real lvalue.
    if (!arg.is_symbol())
    {
      assert(
        current_block &&
        "rvalue struct argument requires a statement-level block to "
        "materialise into");
      locationt loc = get_location_from_decl(element);
      symbolt &tmp = create_tmp_symbol(
        element, "$struct_arg$", arg_actual_type, gen_zero(arg_actual_type));
      code_declt tmp_decl(symbol_expr(tmp));
      tmp_decl.location() = loc;
      current_block->copy_to_operands(tmp_decl);
      code_assignt tmp_assign(symbol_expr(tmp), arg);
      tmp_assign.location() = std::move(loc);
      current_block->copy_to_operands(tmp_assign);
      arg = symbol_expr(tmp);
    }
    arg = gen_address_of(arg);
  }
}

// Which key of a dict holds which class is recorded only where the dict is
// stored, so a def given one that holds instances of two classes would read
// each value as one class.
void python_converter::refuse_mixed_instance_dict_argument(
  const nlohmann::json &call)
{
  const auto check = [&](const nlohmann::json &arg) {
    if (
      json_utils::is_name(arg) &&
      dict_handler_
          ->stored_instance_classes(
            resolve_name_symbol_id(arg["id"].get<std::string>()), "")
          .size() > 1 &&
      !called_def(call).empty())
      dict_handler_->refuse(
        "Unsupported: a dict that holds instances of more than one class "
        "passed to a function",
        get_location_from_decl(arg));
  };
  for (const nlohmann::json &arg : call["args"])
    check(arg);
  for (const nlohmann::json &kw :
       call.value("keywords", nlohmann::json::array()))
    check(kw["value"]);
}

/// The value the call builder already bound to argument \p i, else \p kw
/// converted now: converting it again would run what it plants twice.
static exprt keyword_argument_value(
  python_converter &converter,
  const exprt::operandst &args,
  size_t i,
  const nlohmann::json &kw)
{
  const bool bound =
    i < args.size() && !args[i].id().empty() && !args[i].is_nil();
  // A method call converts as a statement, which has no value to pass.
  return call_as_value(bound ? args[i] : converter.get_expr(kw["value"]));
}

std::optional<exprt> python_converter::raise_extra_arguments(
  const nlohmann::json &call,
  const std::string &type,
  size_t most)
{
  const nlohmann::json &args = call["args"];
  if (
    args.size() <= most ||
    std::ranges::any_of(args, [](const nlohmann::json &arg) {
      return arg["_type"] == "Starred";
    }))
    return std::nullopt;
  if (can_emit_operand_statement())
    for (const auto &arg : args)
      hoist_side_effecting_operand(
        to_value_expr(get_expr(arg), ns), call, "$argument$");
  // As CPython words it.
  const std::string method = call["func"]["attr"];
  const std::string given = std::to_string(args.size());
  return get_exception_handler().gen_exception_raise(
    "TypeError",
    most == 0
      ? type + "." + method + "() takes no arguments (" + given + " given)"
      : method + " expected at most " + std::to_string(most) +
          " arguments, got " + given);
}

exprt python_converter::build_dict_view(
  exprt dict,
  const nlohmann::json &element)
{
  const std::string method_name = element["func"]["attr"];
  if (std::optional<exprt> error = raise_extra_arguments(element, "dict", 0))
    return *error;
  // A view of a call's result reads a member of that result, not of the
  // call statement.
  dict =
    store_call_result(dict, get_location_from_decl(element), "dict_view_of");
  const type2tc list_type = type_handler_.get_list_type2();
  // V.3: IREP2 member access (exact round-trip of member_exprt);
  // `dict` is dict-typed (is_dict_type ⇒ struct), so the member2t
  // source precondition holds.
  expr2tc dict2;
  migrate_expr(dict, dict2);
  if (method_name == "items")
  {
    // For-loop uses of items() are rewritten by the preprocessor into
    // separate keys()/values() accesses and never reach here.
    // For standalone/discarded calls (e.g. bare `d.items()` statement),
    // return the keys member as a placeholder — same size as the dict,
    // so size/emptiness comparisons (e.g. list(d.items()) == []) work.
    // Full (key, value) tuple semantics are not modelled.
    exprt items_view = migrate_expr_back(member2tc(list_type, dict2, "keys"));
    items_view.set(PYTHON_ITEMS_VIEW_ATTR, true);
    return items_view;
  }
  exprt view = migrate_expr_back(member2tc(list_type, dict2, method_name));
  if (method_name == "keys")
    view.set(PYTHON_KEYS_VIEW_ATTR, true);
  return view;
}

exprt python_converter::get_function_call(const nlohmann::json &element)
{
  if (!element.contains("func") || element["_type"] != "Call")
    throw std::runtime_error("Invalid function call");

  track_numpy_view_call_escape(element);
  refuse_mixed_instance_dict_argument(element);

  // A callable instance: `c(args)` where c is an object whose class defines
  // __call__. Calling the instance directly treats it as a function and aborts
  // in to_code_type (the receiver's type is a class struct, not code). Rewrite
  // it to `c.__call__(args)`, which dispatches as an ordinary instance method.
  if (
    element["func"]["_type"] == "Name" && element["func"].contains("id") &&
    !is_class(element["func"]["id"].get<std::string>(), *ast_json) &&
    has_dunder_method(element["func"], "__call__"))
  {
    // Copy the whole Call node and replace only `func`, preserving `args` and
    // `keywords` — a callable may be invoked with keyword arguments. (This is
    // why build_dunder_call is not reused here: it drops keyword arguments.)
    nlohmann::json call_node = element;
    nlohmann::json attr;
    attr["_type"] = "Attribute";
    attr["value"] = element["func"];
    attr["attr"] = "__call__";
    copy_location(element["func"], attr);
    call_node["func"] = attr;
    return get_function_call(call_node);
  }

  // a.<method>(...) on a tracked numpy array (sum/mean/min/max/std/var/
  // flatten/transpose/reshape/ravel/copy) only resolves through the numpy
  // operational model when it has the np.<method>(a, ...) shape a
  // module-form call would have produced. The assignment-statement RHS
  // already rewrites this shape before it reaches here; this call covers
  // every other expression context (assert, nested expressions, call
  // arguments, ...), which otherwise fall through to an unrelated builtin
  // or class-method lookup for the same method name.
  reject_unmodelled_array_method(element);
  if (
    std::optional<nlohmann::json> rewritten =
      rewrite_numpy_method_call_node(element))
    return rewritten->value("_type", "") == "Call"
             ? get_function_call(*rewritten)
             : get_expr(*rewritten);

  // Handle direct range(...) calls by converting to list. A bare range() is
  // consumed by len() or as a for-iterable, so its backing list only needs
  // the right size; materialising the elements would add unwinding that a
  // task with a fixed --unwind cannot afford (regression range36-nondet).
  if (element["func"]["_type"] == "Name" && element["func"]["id"] == "range")
  {
    const auto &range_args = element["args"];
    return python_list::build_list_from_range(
      *this, range_args, element, /*materialise_elements=*/false);
  }

  // Handle direct slice(...) calls by materialising a PySliceObject value.
  if (element["func"]["_type"] == "Name" && element["func"]["id"] == "slice")
    return build_slice_from_args(element["args"], element);

  // Handle set(iterable) and frozenset(iterable) calls. frozenset is
  // modelled as a regular set: the verifier doesn't reason about
  // immutability, so the only divergence (rejecting mutation methods)
  // is academic for the safety properties we check.
  if (
    element["func"]["_type"] == "Name" &&
    (element["func"]["id"] == "set" || element["func"]["id"] == "frozenset") &&
    element.contains("args") && element["args"].size() == 1)
  {
    exprt iterable_expr = get_expr(element["args"][0]);
    python_set set_handler(*this, element);
    return set_handler.get_from_iterable(iterable_expr, element);
  }

  // frozenset() with no args — empty frozenset.
  if (
    element["func"]["_type"] == "Name" &&
    element["func"]["id"] == "frozenset" &&
    (!element.contains("args") || element["args"].empty()))
  {
    python_set set_handler(*this, element);
    return set_handler.get_empty_set();
  }

  // list() with no args — empty list. Lower to a List literal so it routes
  // through the well-tested `[]` path (python_list::get()).
  if (
    element["func"]["_type"] == "Name" && element["func"]["id"] == "list" &&
    (!element.contains("args") || element["args"].empty()))
  {
    nlohmann::json list_node;
    list_node["_type"] = "List";
    list_node["elts"] = nlohmann::json::array();
    copy_location(element, list_node);
    return get_expr(list_node);
  }

  // Handle list(...) calls
  if (
    element["func"]["_type"] == "Name" && element["func"]["id"] == "list" &&
    element.contains("args") && element["args"].size() == 1)
  {
    const auto &list_arg = element["args"][0];

    // list((a, b, ...)) — a tuple literal: lower to a List literal so it routes
    // through the well-tested `[]` path with full element-type tracking. (A
    // tuple held in a variable is handled below, after get_expr.)
    if (list_arg["_type"] == "Tuple")
    {
      nlohmann::json list_node = list_arg;
      list_node["_type"] = "List";
      return get_expr(list_node);
    }

    // Handle list(range(...))
    if (
      list_arg["_type"] == "Call" && list_arg["func"]["_type"] == "Name" &&
      list_arg["func"]["id"] == "range")
    {
      return python_list::list_of_range(*this, element);
    }

    // Handle list(iterable) where iterable evaluates to a list — e.g.
    // list(d.items()), list(d.keys()), list(d.values()), list(some_list).
    // d.items() returns the keys member as a placeholder list (correct size).
    // The result is a new list, so mutating it must not reach the argument;
    // the copy of a keys view is a plain list, compared by order (#8689).
    exprt arg_expr = list_argument_expr(list_arg);
    if (type_handler::is_list_type(arg_expr.type()))
      return python_list(*this, element)
        .build_shallow_copy_call(arg_expr, element);

    // list(tuple) — materialise the tuple's components into a real list.
    // Without this the tuple struct flows into the generic builder, which
    // mistypes it as a list (wrong elements / out-of-bounds dereference).
    if (get_tuple_handler().is_tuple_type(arg_expr.type()))
      return python_list::build_list_from_tuple(*this, arg_expr, element);

    // list("abc") — a constant string yields a list of single-character
    // strings (CPython: list("ab") == ['a', 'b']). Lower to a list literal so
    // it routes through the proven `[]` path. Gate on a genuine string
    // (char-element) operand: a bytes literal serialises to an identical
    // Constant JSON, but list(b"ab") is [97, 98] in CPython — its operand type
    // is an int array (not char), so it correctly falls through to the error.
    const typet &arg_t = arg_expr.type();
    const bool is_string_operand = (arg_t.is_array() || arg_t.is_pointer()) &&
                                   type_utils::is_char_storage(arg_t.subtype());
    std::string str_val;
    if (
      is_string_operand &&
      string_handler::extract_constant_string(list_arg, *this, str_val))
      return get_expr(build_char_sequence_node("List", str_val, element));

    // list(b"ab") — a bytes literal serialises to the same Constant JSON as a
    // str, so it also extracts as a constant string, but CPython yields the
    // int list [97, 98], not a char list. Its operand type is a (non-char) int
    // array, so it is excluded above; reject it here with a clean diagnostic
    // rather than letting the byte array reach the generic builder, which
    // mistypes it as a list pointer (out-of-bounds dereference / migrate
    // failure). This pins the str-only boundary of the fold above.
    if (
      arg_t.is_array() && !type_utils::is_char_storage(arg_t.subtype()) &&
      string_handler::extract_constant_string(list_arg, *this, str_val))
      throw std::runtime_error(
        "list() over a bytes object is not supported; bytes elements are "
        "integers, not characters");
    refuse_list_of_instance(arg_t);
    // Fall through to the generic function-call builder below for non-list
    // iterables (e.g. list(42) or a non-constant string).
  }

  // Handle dict(iterable) constructor:
  // lower to a Dict literal so it routes through the existing dict path.
  // Without this, the iterable is processed as a list
  // and later ".items()" / ".keys()" accesses crash BMC.
  if (
    element["func"]["_type"] == "Name" && element["func"]["id"] == "dict" &&
    element.contains("args") && element["args"].is_array() &&
    element["args"].size() <= 1)
  {
    exprt result = dict_handler_->handle_dict_constructor(element);
    if (!result.is_nil())
      return result;
  }

  // Handle dict.keys(), dict.values(), and dict.items() methods
  if (element["func"]["_type"] == "Attribute")
  {
    const std::string &method_name = element["func"]["attr"].get<std::string>();

    if (method_name == "conjugate")
    {
      exprt result = complex_handler_.handle_attribute(element);
      if (!result.is_nil())
        return result;
    }

    if (
      method_name == "keys" || method_name == "values" ||
      method_name == "items")
    {
      exprt obj_expr = get_expr(element["func"]["value"]);

      // Check if this is a dict type
      if (dict_handler_->is_dict_type(obj_expr.type()))
        return build_dict_view(std::move(obj_expr), element);
    }
  }

  // Compile-time evaluation for parse_nested_parens on constant strings.
  if (
    element["func"]["_type"] == "Name" && element["func"].contains("id") &&
    element["func"]["id"] == "parse_nested_parens" &&
    element.contains("args") && element["args"].is_array() &&
    element["args"].size() == 1 &&
    (!element.contains("keywords") ||
     (element["keywords"].is_array() && element["keywords"].empty())))
  {
    bool can_fold = true;
    if (!ast_json || !ast_json->contains("body"))
      can_fold = false;

    nlohmann::json func_node;
    if (can_fold)
    {
      func_node = try_find_function((*ast_json)["body"], "parse_nested_parens");
      if (func_node.empty())
        can_fold = false;
    }

    auto returns_list = [](const nlohmann::json &ret) -> bool {
      if (ret.is_null())
        return false;
      if (
        ret.contains("_type") && ret["_type"] == "Subscript" &&
        ret.contains("value") && ret["value"].contains("id"))
      {
        const std::string &container = ret["value"]["id"];
        return container == "List" || container == "list";
      }
      if (ret.contains("id"))
      {
        const std::string &name = ret["id"];
        return name == "List" || name == "list";
      }
      return false;
    };

    if (
      !func_node.empty() &&
      (!func_node.contains("returns") || !returns_list(func_node["returns"])))
      can_fold = false;

    const auto &arg0 = element["args"][0];
    if (
      can_fold && arg0.contains("_type") && arg0["_type"] == "Constant" &&
      arg0.contains("value") && arg0["value"].is_string())
    {
      const std::string input = arg0["value"].get<std::string>();
      std::vector<long long> out;
      std::string token;
      auto flush_token = [&](const std::string &tok) {
        if (tok.empty())
          return;
        long long depth = 0;
        long long max_depth = 0;
        for (char c : tok)
        {
          if (c == '(')
          {
            ++depth;
            if (depth > max_depth)
              max_depth = depth;
          }
          else
          {
            --depth;
          }
        }
        out.push_back(max_depth);
      };
      for (char c : input)
      {
        if (c == ' ')
        {
          flush_token(token);
          token.clear();
        }
        else
        {
          token.push_back(c);
        }
      }
      flush_token(token);

      nlohmann::json list_node;
      list_node["_type"] = "List";
      list_node["elts"] = nlohmann::json::array();
      for (long long v : out)
      {
        nlohmann::json elt;
        elt["_type"] = "Constant";
        elt["value"] = v;
        copy_location_fields_from_decl(element, elt);
        list_node["elts"].push_back(elt);
      }
      copy_location_fields_from_decl(element, list_node);
      // A result the typed-list gate typed is built typed (#10451).
      list_node["esbmc_typed_list"] = python_list::is_typed(element);
      python_list list(*this, list_node);
      return list.get();
    }
  }

  // Check for forward-referenced constructor calls
  if (type_handler_.is_constructor_call(element))
  {
    code_blockt temp_block;
    process_forward_reference(element["func"], temp_block);
  }

  // Handle indirect calls through subscript (e.g., {'+': lambda: 1.0}[x]())
  if (element["func"]["_type"] == "Subscript")
  {
    const nlohmann::json &func_node = element["func"];
    exprt container = get_expr(func_node["value"]);

    exprt func_ptr;
    if (dict_handler_->is_dict_type(container.type()))
      func_ptr = dict_handler_->handle_dict_subscript(
        container, func_node["slice"], gen_pointer_type(code_typet()));
    else
      func_ptr = get_expr(element["func"]);

    side_effect_expr_function_callt call;
    call.location() = get_location_from_decl(element);
    call.type() = subscript_call_return_type(func_ptr, element);
    refuse_subscript_keywords(element);
    convert_held_call(element, func_ptr, call);
    // No parameter types to check against here, so refuse cleanly.
    for (const exprt &arg : call.arguments())
      if (type_handler_.is_tagged_scalar_type(arg.type()))
        dynamic_type_handler_.refuse_tagged_argument();

    return call;
  }

  // Handle indirect calls through function pointer variables
  if (element["func"]["_type"] == "Name")
  {
    // Try to find as a variable first
    symbolt *var_symbol = find_callee_variable(element["func"]);

    if (var_symbol && is_pointer_type(migrate_symbol_type(*var_symbol)))
    {
      const nlohmann::json positional = keywords_as_positional(element);
      // This is an indirect call through function pointer
      side_effect_expr_function_callt call;
      call.location() = get_location_from_decl(element);

      // The function pointer itself, not dereferenced.
      // Any pointer whose pointee is not code needs the cast to a generic
      // function pointer: the adjuster dereferences the callee and calls
      // to_code_type on the result, which asserts on anything else. Any-typed
      // (void*) parameters get here, and so does a callable returned by an
      // unannotated function, which the frontend types None, i.e. bool*
      // (#6640).
      // V.3: build the function-pointer reference (and the generic-pointer
      // cast the adjuster relies on) in IREP2; both are over a clean symbol.
      exprt func_ptr_expr = python_expr::build_symbol(*var_symbol);
      if (!is_code_type(
            to_pointer_type(migrate_symbol_type(*var_symbol)).subtype))
        func_ptr_expr = python_expr::build_typecast(
          func_ptr_expr, gen_pointer_type(code_typet()));
      else
      {
        // A function-or-None value holds None as a null pointer; calling it
        // raises TypeError in CPython (#10568).
        const exprt not_callable =
          python_expr::decay_function_to_pointer(not_callable_function(
            var_symbol->get_type().subtype(), none_type(), call.location()));
        // The cast keeps the test well typed when a later binding retypes
        // the name, e.g. to an int on another path (#11679).
        func_ptr_expr = if_exprt(
          equality_exprt(
            typecast_exprt(func_ptr_expr, func_ptr_expr.type()),
            gen_zero(func_ptr_expr.type())),
          not_callable,
          func_ptr_expr);
      }
      call.function() = func_ptr_expr;

      // Resolve return type from the concrete target function stored in
      // the symbol's value (address_of(func)), because gen_pointer_type
      // does not preserve the full code_typet (return type + arguments).
      bool resolved = false;
      const code_typet *resolved_func_type = nullptr;
      if (
        var_symbol->get_value().is_address_of() &&
        !var_symbol->get_value().operands().empty() &&
        var_symbol->get_value().operands()[0].is_symbol())
      {
        const symbolt *target_func = symbol_table_.find_symbol(
          var_symbol->get_value().operands()[0].identifier());
        if (target_func && is_code_type(migrate_symbol_type(*target_func)))
        {
          resolved_func_type = &to_code_type(target_func->get_type());
          call.type() = resolved_func_type->return_type();
          resolved = true;
        }
      }

      resolved |=
        call_lambda_copy(positional, *var_symbol, call, resolved_func_type);

      // Try to get return type from the pointer's subtype
      if (
        !resolved &&
        is_code_type(to_pointer_type(migrate_symbol_type(*var_symbol)).subtype))
      {
        resolved_func_type = &to_code_type(var_symbol->get_type().subtype());
        call.type() = resolved_func_type->return_type();
        resolved = true;
      }

      // Fallback for Any-typed (void*) function parameters: use any_type so
      // the indirect call expression has a well-formed type.
      if (!resolved)
        call.type() = any_type();

      // Process arguments
      if (positional.contains("args"))
      {
        for (const auto &arg_element : positional["args"])
        {
          exprt arg_expr = to_value_expr(
            convert_argument(
              positional,
              arg_element,
              call.arguments(),
              call.arguments().size()),
            ns);
          // The pointer target only carries a return type, no parameter
          // types, so refuse cleanly instead of passing a mistyped arg.
          if (type_handler_.is_tagged_scalar_type(arg_expr.type()))
            dynamic_type_handler_.refuse_tagged_argument();
          // A function name used as an argument decays to a function pointer.
          if (arg_expr.type().is_code() && arg_expr.is_symbol())
            arg_expr = address_of_exprt(arg_expr);
          call.arguments().push_back(arg_expr);
        }
        pass_str_literals(
          positional["args"], resolved_func_type, call.arguments());
      }

      // Fill omitted trailing parameters that carry a default value (e.g. a
      // `lambda x, y=2: ...` called with fewer arguments), so symex does not
      // model them as nondet.
      if (resolved_func_type)
        append_default_arguments(*resolved_func_type, call.arguments());

      if (!resolved)
        return dispatch_mismatched_callees(
          python_expr::build_symbol(*var_symbol), positional, call);
      return call;
    }
  }

  // Handle empty set() creation
  if (
    element["func"]["_type"] == "Name" && element["func"]["id"] == "set" &&
    (!element.contains("args") || element["args"].empty()))
  {
    // Create an empty set (modeled as list)
    python_set set_handler(*this, element);
    return set_handler.get_empty_set();
  }

  // TypeVar(...) is only used to build typing aliases and has no runtime
  // effect in the frontend, so model it as an opaque placeholder value.
  if (element["func"]["_type"] == "Name" && element["func"]["id"] == "TypeVar")
  {
    return gen_zero(any_type());
  }

  const std::string function = config.options.get_option("function");
  // To verify a specific function, it is necessary to load the definitions of
  // functions it calls.
  if (!function.empty() && !is_loading_models)
  {
    std::string func_name("");
    if (element["func"]["_type"] == "Name")
      func_name = element["func"]["id"];
    else if (element["func"]["_type"] == "Attribute")
      func_name = element["func"]["attr"];

    if (
      !type_utils::is_builtin_type(func_name) &&
      !type_utils::is_consensus_type(func_name) &&
      !type_utils::is_consensus_func(func_name) &&
      !type_utils::is_python_model_func(func_name) &&
      !is_class(func_name, *ast_json))
    {
      // A call into an unrecognised module (e.g. itertools.islice) has no
      // definition in the AST, so try_find_function returns an empty node. Skip
      // loading here and let the call fall through to the "Undefined function
      // - replacing with assert(false)" fallback instead of feeding an empty
      // node to get_function_definition, which would dereference missing
      // fields and abort (issue #5898).
      const auto &func_node = try_find_function((*ast_json)["body"], func_name);
      if (!func_node.empty())
        get_function_definition(func_node);
    }
  }

  // Compile-time evaluation: if the function is user-defined and all
  // arguments are constants, try to evaluate the call entirely at
  // conversion time, eliminating loops from the GOTO program.
  if (
    element["func"]["_type"] == "Name" && ast_json &&
    element.contains("args") &&
    (!element.contains("keywords") || element["keywords"].empty()))
  {
    const std::string &callee = element["func"]["id"].get<std::string>();

    // Check if the callee is shadowed by a local FunctionDef inside
    // the current enclosing function.  Consteval only knows about
    // top-level definitions, so folding a shadowed name would resolve
    // to the wrong function.
    bool locally_shadowed = false;
    if (!current_func_name_.empty())
    {
      // Walk the function nesting path (split on "@F@").
      const nlohmann::json &ast_body = (*ast_json)["body"];
      nlohmann::json cur_body = ast_body;
      std::string remaining = current_func_name_;
      while (!remaining.empty() && !locally_shadowed)
      {
        std::string part;
        auto sep = remaining.find("@F@");
        if (sep != std::string::npos)
        {
          part = remaining.substr(0, sep);
          remaining = remaining.substr(sep + 3);
        }
        else
        {
          part = remaining;
          remaining.clear();
        }
        auto fn = try_find_function(cur_body, part);
        if (fn.empty() || !fn.contains("body") || !fn["body"].is_array())
          break;
        for (const auto &stmt : fn["body"])
        {
          if (
            stmt.contains("_type") && stmt["_type"] == "FunctionDef" &&
            stmt.contains("name") && stmt["name"] == callee)
          {
            locally_shadowed = true;
            break;
          }
        }
        cur_body = fn["body"];
      }
    }

    // Skip builtins / models — only try user-defined functions
    if (
      !locally_shadowed && !type_utils::is_builtin_type(callee) &&
      !type_utils::is_python_model_func(callee) && is_foldable_function(callee))
    {
      // Collect constant arguments
      bool all_const = true;
      std::vector<PyConstValue> const_args;
      for (const auto &arg_node : element["args"])
      {
        if (blocks_constant_call_fold(arg_node))
        {
          all_const = false;
          break;
        }
        if (arg_node["_type"] == "Constant" && arg_node["value"].is_string())
        {
          const_args.push_back(
            PyConstValue::make_string(arg_node["value"].get<std::string>()));
        }
        else if (
          arg_node["_type"] == "Constant" &&
          arg_node["value"].is_number_integer())
        {
          const_args.push_back(
            PyConstValue::make_int(arg_node["value"].get<long long>()));
        }
        else if (
          arg_node["_type"] == "Constant" &&
          arg_node["value"].is_number_float())
        {
          const_args.push_back(
            PyConstValue::make_float(arg_node["value"].get<double>()));
        }
        else if (
          arg_node["_type"] == "Constant" && arg_node["value"].is_boolean())
        {
          const_args.push_back(
            PyConstValue::make_bool(arg_node["value"].get<bool>()));
        }
        else if (arg_node["_type"] == "Constant" && arg_node["value"].is_null())
        {
          const_args.push_back(PyConstValue::make_none());
        }
        else if (
          arg_node["_type"] == "UnaryOp" && arg_node["op"]["_type"] == "USub" &&
          arg_node["operand"]["_type"] == "Constant" &&
          arg_node["operand"]["value"].is_number_integer())
        {
          const_args.push_back(
            PyConstValue::make_int(
              -arg_node["operand"]["value"].get<long long>()));
        }
        else if (
          arg_node["_type"] == "UnaryOp" && arg_node["op"]["_type"] == "USub" &&
          arg_node["operand"]["_type"] == "Constant" &&
          arg_node["operand"]["value"].is_number_float())
        {
          const_args.push_back(
            PyConstValue::make_float(
              -arg_node["operand"]["value"].get<double>()));
        }
        else
        {
          all_const = false;
          break;
        }
      }

      if (all_const)
      {
        python_consteval evaluator(*ast_json);
        auto result = evaluator.try_eval_call(callee, const_args);
        if (result.has_value())
        {
          if (result->kind == PyConstValue::STRING)
            return string_builder_->build_string_literal(result->string_val);
          if (result->kind == PyConstValue::INT)
            return from_integer(result->int_val, long_long_int_type());
          if (result->kind == PyConstValue::BOOL)
            // V.3: build the folded bool constant in IREP2.
            return migrate_expr_back(
              result->bool_val ? gen_true_expr() : gen_false_expr());
          // NONE and FLOAT fall through to normal call
        }
      }
    }
  }

  if (
    exprt len_expr = get_len_on_class_instance(element); len_expr.is_not_nil())
    return len_expr;

  if (std::optional<exprt> view_len = try_get_numpy_pointer_view_len(element))
    return *view_len;

  function_call_builder call_builder(*this, element);
  exprt call_expr = call_builder.build();

  // Convert boolean-returning function calls to side-effect expressions when
  // used in expression contexts (e.g., logical operations). This prevents GOTO
  // generation failures where code statements appear in boolean expression
  // operands.
  if (
    call_expr.is_code() && call_expr.statement() == "function_call" &&
    is_converting_rhs)
  {
    const code_function_callt &code_call =
      to_code_function_call(to_code(call_expr));
    const typet &return_type = code_call.type();

    if (is_bool_type(python_expr::scalar_probe_type(return_type)))
    {
      side_effect_expr_function_callt side_effect_call;
      side_effect_call.function() = code_call.function();
      side_effect_call.arguments() = code_call.arguments();
      side_effect_call.type() = return_type;
      side_effect_call.location() = code_call.location();

      call_expr = side_effect_call;
    }
  }

  auto handle_keywords = [&](exprt &call_expr) {
    if (!element.contains("keywords") || element["keywords"].empty())
      return;

    const exprt &func =
      call_expr.operands().size() > 1 ? call_expr.operands()[1] : exprt();

    if (!func.is_symbol())
      return;

    const symbolt *func_symbol = symbol_table_.find_symbol(func.identifier());
    if (!func_symbol || !is_code_type(migrate_symbol_type(*func_symbol)))
      return;

    const code_typet &func_type = to_code_type(func_symbol->get_type());
    const code_typet::argumentst &params = func_type.arguments();

    code_function_callt &call = static_cast<code_function_callt &>(call_expr);
    auto &args = call.arguments();

    size_t positional_count =
      element.contains("args") && element["args"].is_array()
        ? element["args"].size()
        : 0;

    std::map<std::string, size_t> param_positions;
    for (size_t i = 0; i < params.size(); ++i)
    {
      std::string param_name = params[i].get_base_name().as_string();
      assert(!param_name.empty());
      param_positions[param_name] = i;
    }

    if (args.size() < params.size())
      args.resize(params.size(), exprt());

    for (const auto &kw : element["keywords"])
    {
      std::string arg_name = kw["arg"].get<std::string>();

      auto it = param_positions.find(arg_name);
      if (it == param_positions.end())
      {
        reject_unknown_keyword(*ast_json, *func_symbol, arg_name);
        continue;
      }

      exprt arg_expr = function_call_expr::fold_from_bytes_byteorder(
        keyword_argument_value(*this, args, it->second, kw),
        kw["value"],
        *func_symbol,
        params,
        it->second,
        *ast_json);

      // Convert array to pointer to match parameter type
      const typet &param_type = params[it->second].type();
      if (arg_expr.type().is_array() && param_type.is_pointer())
        arg_expr = string_handler_.get_array_base_address(arg_expr);
      else if (type_utils::is_optional_struct(param_type))
        arg_expr = wrap_in_optional(arg_expr, param_type);

      args[it->second] = arg_expr;
    }

    std::vector<size_t> missing_required;
    std::vector<bool> provided(params.size(), false);

    size_t bound_params = 0;
    if (!params.empty())
    {
      const std::string &first_param_name =
        params[0].get_base_name().as_string();
      if (first_param_name == "self" || first_param_name == "cls")
        bound_params = 1;
    }

    for (size_t i = 0; i < bound_params && i < provided.size(); ++i)
      provided[i] = true;

    for (size_t i = 0; i < positional_count; ++i)
    {
      size_t param_idx = bound_params + i;
      if (param_idx < provided.size())
        provided[param_idx] = true;
    }

    for (const auto &entry : param_positions)
    {
      size_t index = entry.second;
      if (
        index < provided.size() &&
        !(args[index].is_nil() || args[index].id().empty()))
        provided[index] = true;
    }

    // check if any argument is missing
    for (size_t i = 0; i < params.size(); ++i)
    {
      if (provided[i])
        continue;

      bool has_default = params[i].has_default_value();
      bool optional_param = type_utils::is_optional_struct(params[i].type());

      if (!has_default && !optional_param)
      {
        missing_required.push_back(i); // add the index of the missing argument
      }
    }

    if (!missing_required.empty())
    {
      std::vector<std::string> missing_names;
      missing_names.reserve(missing_required.size());
      for (size_t idx : missing_required)
        missing_names.push_back(params[idx].get_base_name().as_string());

      std::ostringstream msg;
      if (missing_names.size() == 1)
      {
        msg << "TypeError: " << func_symbol->name.as_string()
            << "() missing 1 required positional argument: '"
            << missing_names.front() << "'";
      }
      else
      {
        msg << "TypeError: " << func_symbol->name.as_string() << "() missing "
            << missing_names.size() << " required positional arguments: ";
        for (size_t i = 0; i < missing_names.size(); ++i)
        {
          msg << "'" << missing_names[i] << "'";
          if (i + 2 < missing_names.size())
            msg << ", ";
          else if (i + 2 == missing_names.size())
            msg << " and ";
        }
      }

      throw std::runtime_error(msg.str());
    }

    // Fill empty arguments with proper Optional values or None for optional
    // parameters
    for (size_t i = 0; i < args.size(); ++i)
    {
      if (args[i].is_nil() || args[i].id().empty())
      {
        const typet &param_type = params[i].type();

        // Check if this is an Optional type (struct with "is_none" field)
        if (type_utils::is_optional_struct(param_type))
        {
          // Create Optional value with is_none=true
          constant_exprt none_expr(none_type());
          none_expr.set_value("NULL");
          args[i] = wrap_in_optional(none_expr, param_type);
        }
        else
        {
          // Non-struct type - use NULL for None
          constant_exprt none_expr(none_type());
          none_expr.set_value("NULL");
          args[i] = none_expr;
        }
      }
    }
  };

  handle_keywords(call_expr);

  // Convert struct arguments to pointers for union-typed parameters
  // This handles both positional and keyword arguments
  if (call_expr.id() == "code" && call_expr.get("statement") == "function_call")
  {
    code_function_callt &call = static_cast<code_function_callt &>(call_expr);
    // Get function symbol to access parameter types
    const exprt &func = call.function();
    if (func.is_symbol())
    {
      const symbolt *func_symbol = symbol_table_.find_symbol(func.identifier());
      if (func_symbol && is_code_type(migrate_symbol_type(*func_symbol)))
      {
        const code_typet &func_type = to_code_type(func_symbol->get_type());
        const code_typet::argumentst &params = func_type.arguments();
        auto &args = call.arguments();
        for (size_t i = 0; i < args.size() && i < params.size(); ++i)
        {
          const typet &param_type = params[i].type();
          exprt &arg = args[i];

          // Get the actual type of the argument (resolve symbols)
          typet arg_actual_type = arg.type();
          if (arg.is_symbol())
          {
            const symbolt *arg_symbol =
              symbol_table_.find_symbol(arg.identifier());
            if (arg_symbol)
              arg_actual_type = arg_symbol->get_type();
          }
          // Follow a `symbol_typet` (`tag-Class`) to the struct it names. This
          // must run for ANY argument, not just symbol expressions: a by-value
          // class instance produced by a call (e.g. `use(make())` where
          // `make() -> C`) arrives as a side_effect whose *type* is the
          // unfollowed `tag-C` symbol — without following it, is_struct() below
          // is false and the struct-to-`Class*`-parameter coercion is skipped,
          // so a struct is passed to a pointer parameter (#4558/#4564).
          if (arg_actual_type.id() == "symbol")
            arg_actual_type = ns.follow(arg_actual_type);
          // A raising argument raises before the call is made.
          if (arg.statement() == "cpp-throw")
            return arg;
          coerce_struct_argument(element, param_type, arg_actual_type, arg);

          // Propagate instance attributes set on this parameter back to the
          // caller's argument. This models Python's pass-by-object-reference:
          // if o.x = 5 is set inside f(a) via parameter o, then a.x should
          // reflect the instance attribute rather than the class attribute.
          // Note: this relies on the callee body being processed before the
          // call site (true for top-level sequential Python), so that
          // instance_attr_map[param] is already populated here.
          const exprt *arg_sym = &args[i];
          if (arg_sym->is_address_of())
            arg_sym = &arg_sym->op0();
          if (arg_sym->is_symbol())
          {
            // `#identifier`, not the plain key: only it crosses the seam.
            copy_instance_attributes(
              type_utils::argument_identifier(params[i]).as_string(),
              arg_sym->identifier().as_string());
          }
        }
      }
    }
  }

  return call_expr;
}
exprt python_converter::store_call_result(
  exprt call_expr,
  const locationt &location,
  const std::string &temp_prefix,
  codet *block)
{
  if (!call_expr.is_function_call())
    return call_expr;
  if (block == nullptr)
    block = current_block;

  symbolt temp_symbol =
    create_return_temp_variable(call_expr.type(), location, temp_prefix);
  symbol_table_.add(temp_symbol);
  exprt temp_var_expr = symbol_expr(temp_symbol);

  code_declt temp_decl(temp_var_expr);
  temp_decl.location() = location;
  if (!call_expr.type().is_empty())
    call_expr.op0() = temp_var_expr;
  if (block)
  {
    block->copy_to_operands(temp_decl);
    block->copy_to_operands(call_expr);
  }

  return temp_var_expr;
}
exprt python_converter::get_return_from_func(const char *func_symbol_id)
{
  symbolt *func_symbol = symbol_table_.find_symbol(func_symbol_id);
  assert(func_symbol);

  const auto &operands = func_symbol->get_value().operands();

  for (std::vector<exprt>::const_reverse_iterator it = operands.rbegin();
       it != operands.rend();
       ++it)
  {
    const codet &c = to_code(*it);
    if (c.statement() == "return")
    {
      return c;
    }
  }
  return nil_exprt();
}
std::string python_converter::returned_list_id(const exprt &call)
{
  const bool is_side_effect =
    call.id() == "sideeffect" && call.statement() == "function_call";
  if (
    !type_handler::is_list_type(call.type()) ||
    (!call.is_function_call() && !is_side_effect))
    return {};
  const exprt &function = is_side_effect
                            ? to_side_effect_expr_function_call(call).function()
                            : to_code_function_call(to_code(call)).function();
  if (!function.is_symbol())
    return {};
  const exprt ret = get_return_from_func(function.identifier().c_str());
  if (ret.is_nil() || ret.operands().size() != 1 || !ret.op0().is_symbol())
    return {};
  return ret.op0().identifier().as_string();
}

exprt python_converter::materialize_list_function_call(
  const exprt &expr,
  const nlohmann::json &element,
  codet &target_block)
{
  if (expr.id() != "code" || expr.get("statement") != "function_call")
    return expr;

  const code_function_callt &call = to_code_function_call(to_code(expr));

  // Only handle list-returning functions, array-value-returning functions
  // (e.g. bytes) and dict-returning functions: each needs a bound temporary
  // before it can be indexed or sliced, since a code_function_callt embedded
  // directly as an index/slice operand is a statement, not a value (#4807's
  // list case; bytes hits the same gap when a `-> bytes` call is indexed
  // inline, e.g. `f()[0:8]`, and a dict when read as `f()[k]`). An instance
  // needs one too: its __getitem__ takes the temporary as self.
  if (
    !type_handler::is_list_type(call.type()) && !call.type().is_array() &&
    !dict_handler_->is_dict_type(ns.follow(call.type())) &&
    !tuple_handler_->is_tuple_type(ns.follow(call.type())) &&
    !is_user_class_pointer(call.type()))
    return expr;

  locationt location = get_location_from_decl(element);

  symbolt &tmp_var_symbol = create_tmp_symbol(
    element, "$iter_temp$", call.type(), gen_zero(call.type()));

  // Declare the temporary
  code_declt tmp_var_decl(symbol_expr(tmp_var_symbol));
  tmp_var_decl.location() = location;
  target_block.copy_to_operands(tmp_var_decl);

  // Create function call with temp as LHS
  code_function_callt new_call;
  new_call.function() = call.function();
  new_call.arguments() = call.arguments();
  new_call.lhs() = symbol_expr(tmp_var_symbol);
  new_call.type() = call.type();
  new_call.location() = std::move(location);

  target_block.copy_to_operands(new_call);

  if (const std::string ret = returned_list_id(call); !ret.empty())
    element_type_registry_.assign_from(ret, tmp_var_symbol.id.as_string());

  // Return reference to the temp variable
  return symbol_expr(tmp_var_symbol);
}

exprt python_converter::hold_list_call(
  const exprt &list,
  const nlohmann::json &element)
{
  if (!current_block || !type_handler::is_list_type(list.type()))
    return list;
  return hoist_side_effecting_operand(
    materialize_list_function_call(list, element, *current_block),
    element,
    "$list$");
}

// Whether some load of `name` under `node` is not the callee of a call, so
// the function it names is used as a value.
static bool used_as_value(const nlohmann::json &node, const std::string &name)
{
  if (node.is_object() && node.value("_type", "") == "Call")
  {
    const nlohmann::json &func = node["func"];
    const bool direct =
      func.value("_type", "") == "Name" && func.value("id", "") == name;
    for (auto it = node.begin(); it != node.end(); ++it)
      if ((!direct || it.key() != "func") && used_as_value(it.value(), name))
        return true;
    return false;
  }
  if (
    node.is_object() && node.value("_type", "") == "Name" &&
    node.value("id", "") == name)
    return true;
  if (node.is_structured())
    for (const auto &child : node)
      if (used_as_value(child, name))
        return true;
  return false;
}

/// The modules of @p pool and @p entry other than @p module that name it, so
/// may bind or call what it holds.
static std::vector<const nlohmann::json *> modules_naming(
  const nlohmann::json &module,
  const nlohmann::json *entry,
  const std::map<std::string, nlohmann::json> &pool)
{
  const std::string name =
    std::filesystem::path(module.value("filename", "")).stem().string();
  std::vector<const nlohmann::json *> others;
  if (entry != &module)
    others.push_back(entry);
  for (const auto &[_, other] : pool)
    if (
      &other != &module &&
      (mentions(other, name) || mentions(other, "__main__")))
      others.push_back(&other);
  return others;
}

/// The positional parameters every candidate takes, and how many of them
/// are positional-only. None when they differ, or when one takes a
/// keyword-only or variadic parameter.
static std::optional<std::pair<std::vector<std::string>, std::size_t>>
shared_positional_parameters(
  const std::vector<function_values::candidate> &candidates)
{
  std::optional<std::pair<std::vector<std::string>, std::size_t>> shared;
  for (const function_values::candidate &c : candidates)
  {
    const nlohmann::json &args = (*c.def)["args"];
    if (
      !args["kwonlyargs"].empty() || args["vararg"].is_object() ||
      args["kwarg"].is_object())
      return std::nullopt;
    std::pair<std::vector<std::string>, std::size_t> own{
      {}, args["posonlyargs"].size()};
    for (const char *field : {"posonlyargs", "args"})
      for (const auto &arg : args[field])
        own.first.push_back(arg.value("arg", ""));
    if (shared && *shared != own)
      return std::nullopt;
    shared = std::move(own);
  }
  return shared;
}

nlohmann::json
python_converter::keywords_as_positional(const nlohmann::json &call)
{
  nlohmann::json positional = call;
  const nlohmann::json keywords =
    call.value("keywords", nlohmann::json::array());
  if (keywords.empty())
    return positional;
  auto refuse = [] {
    throw std::runtime_error(
      "keyword arguments in a call through a function value are not yet "
      "supported");
  };
  const auto candidates =
    function_values(
      *ast_json, modules_naming(*ast_json, entry_ast_, module_ast_pool_))
      .of(call["func"]);
  const nlohmann::json &args = call["args"];
  if (!candidates || std::any_of(args.begin(), args.end(), [](const auto &a) {
        return a.value("_type", "") == "Starred";
      }))
    refuse();
  const auto parameters = shared_positional_parameters(*candidates);
  if (!parameters)
    refuse();
  const auto &[names, posonly] = *parameters;
  // Each keyword names, in order, the parameter after the arguments before
  // it, so passing it there binds the same parameter of every function.
  for (const auto &keyword : keywords)
  {
    const std::size_t index = positional["args"].size();
    if (
      !keyword["arg"].is_string() || index < posonly || index >= names.size() ||
      keyword["arg"] != names[index])
      refuse();
    positional["args"].push_back(keyword["value"]);
  }
  positional["keywords"] = nlohmann::json::array();
  return positional;
}

static const char tagged_callee_id[] = "py:$tagged_callee$";

/// The value keep_argument binds where \p value stands, or \p value itself.
static const exprt &bound_value(const exprt &value)
{
  if (value.statement() != "statement_expression")
    return value;
  const exprt::operandst &code = value.op0().operands();
  const bool is_binding = code.size() == 3 && code[0].statement() == "decl" &&
                          code[1].statement() == "assign" &&
                          code[1].op0() == code[2].op0();
  return is_binding ? code[1].op1() : value;
}

void python_converter::guard_tagged_callee(
  const exprt &call,
  const nlohmann::json &element)
{
  if (!element.contains("esbmc_tagged_call"))
    return;
  if (
    !type_handler_.is_tagged_scalar_type(call.type()) ||
    call.id() != "sideeffect" || call.statement() != "function_call")
    throw std::runtime_error(
      "a call through a function value that may return different types is "
      "not yet supported here");
  const exprt &callee =
    bound_value(to_side_effect_expr_function_call(call).function());
  if (callee.type().is_code() || in_type_probe())
    return;
  // The check reads the callee ahead of the call, so it must have no effect
  // and be reached exactly where the call is.
  if (has_side_effect(callee) || !can_emit_operand_statement())
    throw std::runtime_error(
      "a call through a function value that may return different types is "
      "not yet supported here");
  // The defs it may hold are not all converted yet, so the check is a call
  // whose body define_tagged_callee writes once they are.
  const typet pointer = pointer_typet(empty_typet());
  symbolt *helper = symbol_table_.find_symbol(tagged_callee_id);
  if (!helper)
  {
    const std::string param_id = std::string(tagged_callee_id) + "@callee";
    code_typet type;
    type.return_type() = bool_typet();
    code_typet::argumentt param(pointer);
    param.cmt_base_name("callee");
    param.cmt_identifier(param_id);
    param.identifier(param_id);
    type.arguments().push_back(param);
    symbolt param_symbol =
      create_symbol("", "callee", param_id, locationt(), pointer);
    param_symbol.lvalue = true;
    param_symbol.is_parameter = true;
    param_symbol.file_local = true;
    symbol_table_.add(param_symbol);
    symbolt symbol =
      create_symbol("", "$tagged_callee$", tagged_callee_id, locationt(), type);
    helper = symbol_table_.move_symbol_to_context(symbol);
  }
  side_effect_expr_function_callt holds;
  holds.function() = symbol_expr(*helper);
  holds.arguments().push_back(python_expr::build_typecast(callee, pointer));
  holds.type() = bool_typet();
  code_assertt check(holds);
  check.location() = get_location_from_decl(element);
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: call through a function value that may hold something "
    "other than the functions found for it");
  current_block->copy_to_operands(check);
}

/// Adds to @p holds that @p callee is a marked def of @p body, in @p module,
/// or a marked method of a class it defines, which an attribute holds.
void python_converter::add_marked_callees(
  exprt &holds,
  const exprt &callee,
  const nlohmann::json &module,
  const nlohmann::json &body,
  const std::string &clazz) const
{
  for (const auto &def : body)
  {
    if (clazz.empty() && def.value("_type", "") == "ClassDef")
      add_marked_callees(holds, callee, module, def["body"], def["name"]);
    if (!def.contains("esbmc_tagged_return"))
      continue;
    if (
      const symbolt *function = symbol_table_.find_symbol(
        symbol_id(module["filename"], clazz, def["name"]).to_string()))
      holds.copy_to_operands(equality_exprt(
        callee,
        python_expr::build_typecast(
          python_expr::build_address_of(symbol_expr(*function)),
          pointer_typet(empty_typet()))));
  }
}

void python_converter::define_tagged_callee()
{
  symbolt *helper = symbol_table_.find_symbol(tagged_callee_id);
  if (!helper)
    return;
  const exprt callee = symbol_expr(
    *symbol_table_.find_symbol(std::string(tagged_callee_id) + "@callee"));
  exprt holds("or", bool_typet());
  add_marked_callees(holds, callee, *entry_ast_, (*entry_ast_)["body"], "");
  for (const auto &[name, module] : module_ast_pool_)
    add_marked_callees(holds, callee, module, module["body"], "");
  gen_or(holds);
  code_blockt body;
  code_returnt result;
  result.return_value() = std::move(holds);
  body.copy_to_operands(result);
  helper->set_value(body);
}

typet python_converter::untyped_call_type(
  const nlohmann::json &call,
  const typet &untyped) const
{
  if (call.contains("esbmc_tagged_call"))
    return type_handler_.get_tagged_object_type();
  if (
    type_handler_.is_tagged_scalar_type(current_func_return_type_) &&
    dynamic_type_handler_.parameter_call_returns_tagged(call))
    return current_func_return_type_;
  // The call may reach a def that returns a tagged value, which an untyped
  // result would read as something else.
  if (entry_ast_->value("esbmc_tagged_returns", false))
    throw std::runtime_error(
      "a call through a function value that may return a dynamically-typed "
      "value is not yet supported here");
  return untyped;
}

exprt python_converter::dispatch_mismatched_callees(
  const exprt &callee,
  const nlohmann::json &call,
  const side_effect_expr_function_callt &call_expr)
{
  side_effect_expr_function_callt typed = call_expr;
  typed.type() = untyped_call_type(call, call_expr.type());
  exprt result = typed;
  if (!current_block)
    return result;
  const std::size_t passed = call["args"].size() + call["keywords"].size();
  const nlohmann::json &body = (*ast_json)["body"];
  for (const auto &def : body)
  {
    if (def.value("_type", "") != "FunctionDef")
      continue;
    const nlohmann::json &args = def["args"];
    const std::string name = def.value("name", "");
    const std::size_t params = args["posonlyargs"].size() + args["args"].size();
    if (
      params == passed || args["vararg"].is_object() ||
      !used_as_value(body, name))
      continue;
    const symbolt *function =
      symbol_table_.find_symbol(symbol_id(python_file(), "", name).to_string());
    if (!function)
      continue;
    const equality_exprt holds(
      callee,
      python_expr::build_typecast(
        python_expr::build_address_of(python_expr::build_symbol(*function)),
        callee.type()));

    side_effect_expr_function_callt filled = typed;
    if (
      call["keywords"].empty() && passed < params &&
      is_code_type(migrate_symbol_type(*function)) &&
      append_default_arguments(
        to_code_type(function->get_type()), filled.arguments()))
    {
      result = if_exprt(holds, filled, result);
      continue;
    }

    code_assertt check{not_exprt(holds)};
    check.location() = get_location_from_decl(call);
    check.location().user_provided(true);
    check.location().comment(
      "Unsupported: call through a function value that may take a "
      "different number of arguments");
    current_block->copy_to_operands(check);
  }
  return result;
}
