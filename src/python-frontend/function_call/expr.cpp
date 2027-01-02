#include <python-frontend/model_path.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/math/bounded_math.h>
#include <python-frontend/math/cmath_lowering_policy.h>
#include <python-frontend/math/complex_handler.h>
#include <python-frontend/math/complex_handler_utils.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/lambda/python_lambda.h>
#include <python-frontend/math/math_guard_utils.h>
#include <python-frontend/math/python_int_overflow.h>
#include <python-frontend/math/python_math.h>
#include <python-frontend/numpy/numpy_reducer_shared.h>
#include <python-frontend/numpy/numpy_call_expr.h>
#include <python-frontend/numpy/numpy_dtype.h>
#include <util/base/host_rounding_mode.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/set/python_set.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python_expr_builder.h>
#include <util/arith/arith_tools.h>
#include <util/arith/bitvector.h>
#include <util/expr/base_type.h>
#include <util/lang/c_typecast.h>
#include <util/expr/expr_util.h>
#include <util/arith/ieee_float.h>
#include <util/message/message.h>
#include <util/lang/python_types.h>
#include <util/irep/std_expr.h>
#include <util/lang/c_sizeof.h>
#include <util/expr/string_constant.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <boost/algorithm/string/predicate.hpp>
#include <deque>
#include <numeric>
#include <optional>
#include <python-frontend/consteval/python_consteval.h>
#include <regex>
#include <stdexcept>
#include <unordered_set>

using namespace json_utils;
using namespace python_expr;

namespace
{
// Constants for symbol parsing
constexpr const char *CLASS_MARKER = "@C@";
constexpr const char *FUNCTION_MARKER = "@F@";

/// Extract the mandatory "_type" field from a Python AST JSON node.
/// Throws if the node is not an object or lacks a valid "_type" string.
std::string node_type_of(const nlohmann::json &node)
{
  if (
    !node.is_object() || !node.contains("_type") || !node["_type"].is_string())
  {
    throw std::runtime_error("Missing or invalid _type field in AST node");
  }
  return node["_type"].get<std::string>();
}

/// \p class_node's own declaration of \p method, or a null pointer when the
/// class body does not declare it.
const nlohmann::json *
find_method_def(const nlohmann::json &class_node, const std::string &method)
{
  if (method.empty() || class_node.empty() || !class_node.contains("body"))
    return nullptr;

  for (const auto &member : class_node["body"])
    if (node_type_of(member) == "FunctionDef" && member["name"] == method)
      return &member;
  return nullptr;
}

/// An explicit `Base.__init__(self, ...)` call invokes the named base class's
/// constructor with self passed explicitly; it is not an object construction.
/// Letting it fall through to the ClassMethod classification allocates no fresh
/// self object -- the builder resolves it to the class's renamed constructor
/// (@C@Base@F@Base) and the explicit self is the receiver. Classified as a
/// Constructor it would instead write to a throwaway $ctor_self$ temp.
bool is_explicit_class_init(
  const nlohmann::json &func_node,
  const nlohmann::json &ast)
{
  if (
    !func_node.contains("_type") || func_node["_type"] != "Attribute" ||
    !func_node.contains("attr") || func_node["attr"] != "__init__" ||
    !func_node.contains("value") || !func_node["value"].is_object())
    return false;

  const nlohmann::json &value = func_node["value"];
  return value.contains("_type") && value["_type"] == "Name" &&
         value.contains("id") &&
         json_utils::is_class(value["id"].get<std::string>(), ast);
}

} // namespace

bool is_cpp_throw_expr(const exprt &e)
{
  return e.statement() == "cpp-throw";
}

function_call_expr::function_call_expr(
  const symbol_id &function_id,
  const nlohmann::json &call,
  python_converter &converter)
  : function_id_(function_id),
    call_(call),
    converter_(converter),
    type_handler_(converter.get_type_handler()),
    function_type_(FunctionType::FreeFunction)
{
  converter_.refuse_unconverted_model_function(function_id_.to_string());
  get_function_type();
}

const symbolt *
function_call_expr::cached_find_symbol(const std::string &id) const
{
  auto it = sym_cache_.find(id);
  if (it != sym_cache_.end())
    return it->second;
  const symbolt *sym = converter_.find_symbol(id);
  if (sym)
    sym_cache_.emplace(id, sym);
  return sym;
}

bool function_call_expr::is_string_arg(const nlohmann::json &arg) const
{
  // Check type annotation
  if (arg.contains("type") && arg["type"] == "str")
    return true;

  // Check if value is a string
  if (arg.contains("value") && arg["value"].is_string())
    return true;

  // Check if it's a string constant
  if (
    arg["_type"] == "Constant" && arg.contains("value") &&
    arg["value"].is_string())
    return true;

  return false;
}

static std::string get_classname_from_symbol_id(const std::string &symbol_id)
{
  // This function might return "Base" for a symbol_id as:
  // py:main.py@C@Base@F@foo@self

  std::string class_name;
  size_t class_pos = symbol_id.find(CLASS_MARKER);
  size_t func_pos = symbol_id.find(FUNCTION_MARKER);

  if (
    class_pos != std::string::npos && func_pos != std::string::npos &&
    func_pos > class_pos)
  {
    size_t start = class_pos + strlen(CLASS_MARKER);
    size_t length = func_pos - start;

    if (length > 0)
      class_name = symbol_id.substr(start, length);
  }
  return class_name;
}

/// The first ClassDef named @p name at any depth under @p node, or null.
static nlohmann::json
find_class_def(const nlohmann::json &node, const std::string &name)
{
  if (
    node.is_object() && node.value("_type", "") == "ClassDef" &&
    node.value("name", "") == name)
    return node;
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
    {
      nlohmann::json found = find_class_def(child, name);
      if (!found.is_null())
        return found;
    }
  return nlohmann::json();
}

// Does @p class_name, or any class it transitively derives from, define
// __init__? Answers whether constructing it has observable effects; a class
// with no __init__ anywhere has nothing to run, and has no constructor symbol
// to call either. Python forbids cyclic inheritance, so this terminates.
static bool
class_defines_init(const nlohmann::json &ast, const std::string &class_name)
{
  auto class_node = json_utils::find_class(ast["body"], class_name);
  // A class defined in a function, which the module body does not list.
  if (class_node.empty())
    class_node = find_class_def(ast, class_name);
  if (class_node.empty())
    return false;

  for (const auto &member : class_node["body"])
    if (
      member.value("_type", "") == "FunctionDef" &&
      member.value("name", "") == "__init__")
      return true;

  for (const auto &base : class_node["bases"])
  {
    const std::string base_name =
      base.contains("id") ? base.value("id", "") : base.value("attr", "");
    if (!base_name.empty() && class_defines_init(ast, base_name))
      return true;
  }
  return false;
}

exprt function_call_expr::build_temporary_receiver(
  const nlohmann::json &ctor_call) const
{
  const std::string &class_name = ctor_call["func"]["id"].get<std::string>();
  if (converter_.unmodelled_base_classes_.contains(class_name))
    refuse_unmodelled_base_instance(class_name);
  const bool is_abstract = !unimplemented_abstract_method(ctor_call).empty();
  if (is_abstract)
    converter_.add_instruction(
      code_expressiont(abstract_instantiation_error(ctor_call)));

  // An imported class is defined in its own module (#13926).
  const nlohmann::json *home = nullptr;
  if (find_class_def(converter_.ast(), class_name).is_null())
    home = converter_.find_imported_class_module(class_name).first;
  if (
    is_abstract ||
    !class_defines_init(home ? *home : converter_.ast(), class_name))
  {
    // No __init__ anywhere in the MRO: there is no constructor symbol to call,
    // so an uninitialised instance is all the receiver can be.
    symbolt &tmp = converter_.create_tmp_symbol(
      ctor_call, "$inst$", type_handler_.get_typet(class_name), exprt());
    converter_.symbol_table().add(tmp);
    code_declt tmp_decl(build_symbol(tmp));
    tmp_decl.location() = converter_.get_location_from_decl(call_);
    converter_.current_block->copy_to_operands(tmp_decl);
    return build_symbol(tmp);
  }

  // Convert the constructor with no LHS so it takes the $ctor_self$ path,
  // which emits the call as a FUNCTION_CALL instruction and hands back the
  // initialised object. Pointing current_lhs at a temp instead left that temp
  // declared and nondet: the constructor was converted but its call never
  // reached the block, so a method reading state __init__ wrote saw an
  // unconstrained value.
  return get_expr_without_lhs(ctor_call);
}

/// Converts @p node as a value of its own. A constructor call converted while
/// current_lhs points at the enclosing assignment's target builds the object
/// into that target and yields nil, so `n = xs.count(C(1))` passed a void
/// element and crashed symex (#10958).
exprt function_call_expr::get_expr_without_lhs(const nlohmann::json &node) const
{
  exprt *saved_lhs = converter_.current_lhs;
  converter_.current_lhs = nullptr;
  exprt value = converter_.get_expr(node);
  converter_.current_lhs = saved_lhs;
  return value;
}

/// Whether the declaration of \p method that \p class_node resolves to is a
/// @staticmethod. The declaration may come from a base class, and a class that
/// redeclares the method overrides whatever its bases say (#7546).
bool function_call_expr::resolves_to_staticmethod(
  const nlohmann::json &class_node,
  const std::string &method) const
{
  std::deque<nlohmann::json> pending{class_node};
  std::unordered_set<std::string> seen;

  while (!pending.empty())
  {
    const nlohmann::json cls = std::move(pending.front());
    pending.pop_front();

    if (const nlohmann::json *def = find_method_def(cls, method))
      return json_utils::is_staticmethod_def(*def);

    if (!cls.contains("bases") || !cls["bases"].is_array())
      continue;

    for (const auto &base : cls["bases"])
    {
      if (!base.is_object() || !base.contains("id") || !base["id"].is_string())
        continue;
      // A malformed AST can name a base twice or cycle; `seen` bounds the walk.
      if (!seen.insert(base["id"].get<std::string>()).second)
        continue;
      nlohmann::json base_node = find_class_node(base["id"]);
      if (!base_node.empty())
        pending.push_back(std::move(base_node));
    }
  }
  return false;
}

nlohmann::json
function_call_expr::find_class_node(const std::string &name) const
{
  nlohmann::json node = json_utils::find_class(converter_.ast()["body"], name);
  if (!node.empty())
    return node;

  const auto [module_ast, module_path] =
    converter_.find_imported_class_module(name);
  return module_ast ? json_utils::find_class((*module_ast)["body"], name)
                    : nlohmann::json();
}

void function_call_expr::get_function_type()
{
  const auto &func_node = call_["func"];

  if (
    !is_explicit_class_init(func_node, converter_.ast()) &&
    type_handler_.is_constructor_call(call_))
  {
    function_type_ = FunctionType::Constructor;
    return;
  }

  if (
    !func_node.contains("_type") || !func_node["_type"].is_string() ||
    func_node["_type"] != "Attribute")
  {
    return;
  }

  if (!func_node.contains("value") || !func_node["value"].is_object())
    return;

  std::string caller = get_object_name();
  const auto &func_value = func_node["value"];

  // Check for nested instance attribute (e.g., self.b.a.method())
  // Exclude module.Class.method() pattern
  // Walk the full attribute chain to find the root Name node, regardless of
  // depth.
  bool is_nested_instance_attr = false;
  if (node_type_of(func_value) == "Attribute")
  {
    const nlohmann::json *cur = &func_value;
    while (node_type_of(*cur) == "Attribute")
    {
      if (!cur->contains("value") || !(*cur)["value"].is_object())
        break;
      cur = &(*cur)["value"];
    }
    if (
      node_type_of(*cur) == "Name" && cur->contains("id") &&
      (*cur)["id"].is_string())
    {
      std::string root_name = (*cur)["id"].get<std::string>();
      if (!converter_.is_imported_module(root_name))
        is_nested_instance_attr = true;
    }
  }

  // Detect A().f(...): method call on a temporary instance.
  // This covers both direct construction (A().f()) and chained method calls
  // (B().g().f()) — any Call node in the value position means the receiver
  // is a temporary, so we must treat it as an InstanceMethod regardless of
  // whether the inferred receiver class name matches a class in the AST.
  bool obj_is_temp_instance = false;
  if (
    node_type_of(func_value) == "Call" && func_value.contains("func") &&
    func_value["func"].is_object())
  {
    const std::string callee_type = node_type_of(func_value["func"]);
    obj_is_temp_instance = callee_type == "Name" || callee_type == "Attribute";
  }

  // Handling a function call as a class method call when:
  // (1) The caller corresponds to a class name, for example: MyClass.foo().
  // (2) Calling methods of built-in types, such as int.from_bytes()
  //     All the calls to built-in methods are handled by class methods in
  //     operational models.
  // (3) Calling a instance method from a built-in type object, for example:
  // x.bit_length() when x is an int If the caller is a class or a built-in
  // type, the following condition detects a class method call.
  if (
    !is_nested_instance_attr && !obj_is_temp_instance &&
    (is_class(caller, converter_.ast()) ||
     type_utils::is_builtin_type(caller) ||
     type_utils::is_builtin_type(type_handler_.get_var_type(caller))))
  {
    function_type_ = FunctionType::ClassMethod;
  }
  else if (!converter_.is_module_receiver(caller, func_value, call_))
  {
    // A @staticmethod takes no receiver, so an instance call binds its
    // arguments exactly as a class-name call does. Classifying it as an
    // instance method passes the receiver as the first parameter and shifts
    // every real argument one slot (#7546).
    //
    // A malformed AST can spell attr as a non-string, and this runs from the
    // constructor, so an unguarded read throws where the caller expects a
    // classification (unit/python-frontend/function_call_expr_error_test.cpp).
    // An empty name declares no method, which is the InstanceMethod default.
    const std::string method =
      func_node.contains("attr") && func_node["attr"].is_string()
        ? func_node["attr"].template get<std::string>()
        : std::string();
    // Ask the class the call resolved to, not the receiver's annotation,
    // which `C()`, `self` and attribute chains lack (#8409).
    const nlohmann::json class_node = find_class_node(function_id_.get_class());
    function_type_ = resolves_to_staticmethod(class_node, method)
                       ? FunctionType::ClassMethod
                       : FunctionType::InstanceMethod;
  }
}

exprt function_call_expr::build_value_receiver(const symbolt &method) const
{
  exprt receiver = converter_.get_expr(call_["func"]["value"]);
  // Nothing, or a constant, stands in for an item that has already raised
  // IndexError (`ps[3].m()`); a null self keeps the dead call well typed.
  if (receiver.is_nil() || receiver.is_constant())
    return gen_zero(to_code_type(method.get_type()).arguments()[0].type());
  return converter_.guard_method_receiver(
    receiver, call_["func"]["attr"].get<std::string>(), call_);
}

bool function_call_expr::is_nondet_call() const
{
  static std::regex pattern(
    R"(nondet_(int|char|bool|float|str|complex|bytes)|__VERIFIER_nondet_(int|char|bool|float|str|complex|bytes))");

  return std::regex_match(function_id_.get_function(), pattern);
}

bool function_call_expr::is_introspection_call() const
{
  const std::string &func_name = function_id_.get_function();
  return func_name == "isinstance" || func_name == "hasattr";
}

bool function_call_expr::is_generic_hash_call() const
{
  if (
    function_id_.get_function() != "hash" ||
    !function_id_.get_class().empty() || !call_.contains("args") ||
    call_["args"].empty())
    return false;

  // get_operand_type is a syntactic, side-effect-free AST check, safe to
  // call from a dispatch predicate.
  return type_handler_.get_operand_type(call_["args"][0]) != "bytes";
}

exprt function_call_expr::handle_generic_hash()
{
  // hash() must agree on equal arguments (#8704). An int hashes to itself
  // reduced modulo 2^61 - 1 with -1 mapped to -2, as CPython does; a str goes
  // through a deterministic model; an instance whose class defines __hash__
  // calls it, its result -1 also mapped to -2. Anything else stays nondet.
  const typet int_type = type_handler::python_int_typet();
  const locationt location = converter_.get_location_from_decl(call_);
  const auto declare_tmp = [&](const typet &type) -> symbolt & {
    symbolt &tmp = converter_.create_tmp_symbol(call_, "$hash$", type, exprt());
    code_declt decl(build_symbol(tmp));
    decl.location() = location;
    converter_.add_instruction(decl);
    return tmp;
  };

  const nlohmann::json &arg_node = call_["args"][0];
  if (converter_.has_dunder_method(arg_node, "__hash__"))
  {
    exprt call = converter_.get_expr(converter_.build_dunder_call(
      arg_node, "__hash__", nlohmann::json::array(), call_));
    converter_.convert_function_call_to_side_effect(call);
    const symbolt &result = declare_tmp(call.type());
    code_assignt store(build_symbol(result), call);
    store.location() = location;
    converter_.add_instruction(store);
    const exprt h = typecast_exprt(build_symbol(result), int_type);
    return if_exprt(
      equality_exprt(h, from_integer(-1, int_type)),
      from_integer(-2, int_type),
      h);
  }

  exprt arg = converter_.get_expr(arg_node);
  const type2tc arg_kind = scalar_probe_type(arg.type());
  if (is_bool_type(arg_kind) || is_bv_type(arg_kind))
  {
    exprt n = typecast_exprt(arg, int_type);
    exprt reduced("mod", int_type);
    reduced.copy_to_operands(n, from_integer(BigInt::power2(61) - 1, int_type));
    return if_exprt(
      equality_exprt(reduced, from_integer(-1, int_type)),
      from_integer(-2, int_type),
      reduced);
  }

  symbolt &tmp = declare_tmp(int_type);

  const symbolt *str_hash =
    converter_.symbol_table().find_symbol("c:@F@__python_str_hash");
  if (type_utils::is_string_type(arg.type()) && str_hash)
  {
    code_function_callt call;
    call.lhs() = build_symbol(tmp);
    call.function() = build_symbol(*str_hash);
    call.arguments().push_back(
      converter_.get_string_handler().get_array_base_address(arg));
    call.location() = location;
    converter_.add_instruction(call);
    return build_symbol(tmp);
  }

  converter_.raise_if_unhashable(arg_node);
  converter_.refuse_skipped_hash(arg.type(), "hash()", location);
  exprt nondet_value("sideeffect", int_type);
  nondet_value.statement("nondet");
  code_assignt nondet_assign(build_symbol(tmp), nondet_value);
  nondet_assign.location() = location;
  converter_.add_instruction(nondet_assign);
  return build_symbol(tmp);
}

static std::string node_name(const nlohmann::json &node)
{
  return node.contains("id") ? node.value("id", "") : node.value("attr", "");
}

static bool is_abstract_method(const nlohmann::json &member)
{
  for (const auto &decorator : member.value("decorator_list", nlohmann::json()))
    if (node_name(decorator) == "abstractmethod")
      return true;
  return false;
}

static bool has_abcmeta_metaclass(const nlohmann::json &class_node)
{
  for (const auto &kw : class_node.value("keywords", nlohmann::json()))
    if (
      kw.value("arg", "") == "metaclass" && node_name(kw["value"]) == "ABCMeta")
      return true;
  return false;
}

/// Record, for each method @p class_name resolves, whether that definition is
/// abstract. A derived definition wins, so bases are visited after the class
/// and only fill in names it leaves open. @p is_abc is set when the class
/// derives from abc.ABC, without which @abstractmethod has no effect.
void function_call_expr::collect_method_abstractness(
  const python_converter &converter,
  const std::string &class_name,
  std::map<std::string, bool> &methods,
  std::set<std::string> &visited,
  bool &is_abc)
{
  if (class_name == "ABC")
  {
    is_abc = true;
    return;
  }
  if (!visited.insert(class_name).second)
    return;

  nlohmann::json class_node =
    json_utils::find_class(converter.ast()["body"], class_name);
  if (class_node.is_null())
  {
    const nlohmann::json *module_ast =
      converter.find_imported_class_module(class_name).first;
    if (!module_ast)
      return;
    class_node = json_utils::find_class((*module_ast)["body"], class_name);
  }

  for (const auto &member : class_node["body"])
    if (member.value("_type", "") == "FunctionDef")
      methods.emplace(member["name"], is_abstract_method(member));

  is_abc = is_abc || has_abcmeta_metaclass(class_node);
  for (const auto &base : class_node["bases"])
    collect_method_abstractness(
      converter, node_name(base), methods, visited, is_abc);
}

std::string function_call_expr::unimplemented_abstract_method(
  const nlohmann::json &ctor_call) const
{
  std::map<std::string, bool> methods;
  std::set<std::string> visited;
  bool is_abc = false;
  collect_method_abstractness(
    converter_, node_name(ctor_call["func"]), methods, visited, is_abc);
  if (!is_abc)
    return "";

  for (const auto &[name, is_abstract] : methods)
    if (is_abstract)
      return name;
  return "";
}

bool function_call_expr::is_abstract_instantiation() const
{
  return function_type_ == FunctionType::Constructor &&
         !unimplemented_abstract_method(call_).empty();
}

bool function_call_expr::is_unmodelled_base_instantiation() const
{
  return function_type_ == FunctionType::Constructor &&
         converter_.unmodelled_base_classes_.contains(function_id_.get_class());
}

bool function_call_expr::is_module_object_call() const
{
  const auto &func = call_["func"];
  return func.value("_type", "") == "Name" &&
         converter_.names_module_object(
           func["id"].get<std::string>(), call_.value("lineno", 0));
}

void function_call_expr::refuse_unmodelled_base_instance(
  const std::string &class_name) const
{
  throw std::runtime_error(
    "unsupported: creating an instance of class " + class_name +
    ", which derives from " +
    converter_.unmodelled_base_classes_.at(class_name) +
    " of a module that is not modelled");
}

exprt function_call_expr::abstract_instantiation_error(
  const nlohmann::json &ctor_call) const
{
  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "TypeError",
    "Can't instantiate abstract class " + node_name(ctor_call["func"]) +
      " without an implementation for abstract method '" +
      unimplemented_abstract_method(ctor_call) + "'");
  raise.location() = converter_.get_location_from_decl(ctor_call);
  return raise;
}

exprt function_call_expr::call_argument_error(const symbolt &func_symbol) const
{
  exprt error =
    check_argument_types(&func_symbol, call_["args"], call_["keywords"]);
  return error.is_nil() ? unbound_method_error(func_symbol) : error;
}

exprt function_call_expr::unbound_method_error(const symbolt &func_symbol) const
{
  const nlohmann::json &func = call_["func"];
  if (
    function_type_ != FunctionType::ClassMethod ||
    func["_type"] != "Attribute" || func["value"]["_type"] != "Name" ||
    !call_["args"].empty() ||
    (call_.contains("keywords") && !call_["keywords"].empty()))
    return nil_exprt();
  const std::string cls = func["value"]["id"].get<std::string>();
  const code_typet &type = to_code_type(func_symbol.get_type());
  if (
    !json_utils::is_class(cls, converter_.get_ast_json()) ||
    type.arguments().empty() || type.arguments()[0].get_base_name() != "self")
    return nil_exprt();

  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "TypeError",
    cls + "." + func["attr"].get<std::string>() +
      "() missing 1 required positional argument: 'self'");
  raise.location() = converter_.get_location_from_decl(call_);
  return raise;
}

bool function_call_expr::is_input_call() const
{
  const std::string &func_name = function_id_.get_function();
  return func_name == "input";
}

static std::string format_double_for_complex(double d)
{
  // Use snprintf instead of std::to_string to avoid locale dependence
  // (std::to_string may emit ',' instead of '.' in some locales).
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%f", d);
  std::string s(buf);
  // Remove trailing zeros: "5.500000" → "5.5"
  s.erase(s.find_last_not_of('0') + 1, std::string::npos);
  if (s.back() == '.')
    s.pop_back();
  return s;
}

// Try to extract constant real and imaginary parts from a JSON node
// that represents a complex value. Returns true and sets real_val/imag_val
// if the values can be extracted statically.
static bool try_extract_complex_parts_from_json(
  const nlohmann::json &arg,
  const nlohmann::json &ast,
  const std::string &current_func,
  double &real_val,
  double &imag_val)
{
  // Helper: extract a numeric literal from a JSON node, supporting
  // Constant nodes, UnaryOp(USub/UAdd, Constant), etc.
  std::function<std::optional<double>(const nlohmann::json &)> get_numeric;
  get_numeric = [&](const nlohmann::json &node) -> std::optional<double> {
    if (!node.contains("_type"))
      return std::nullopt;

    const auto &type = node["_type"];

    // Direct Constant node.
    if (type == "Constant" && node.contains("value"))
    {
      const auto &val = node["value"];
      if (val.is_number_integer())
        return static_cast<double>(val.get<int64_t>());
      if (val.is_number_float())
        return val.get<double>();
      return std::nullopt;
    }

    // UnaryOp: -x or +x
    if (type == "UnaryOp" && node.contains("op") && node.contains("operand"))
    {
      const auto &op = node["op"]["_type"];
      auto operand = get_numeric(node["operand"]);
      if (!operand)
        return std::nullopt;
      if (op == "USub")
        return -(*operand);
      if (op == "UAdd")
        return *operand;
    }

    return std::nullopt;
  };

  // Case 1: arg is a Call to complex() with literal numeric arguments.
  if (
    arg.contains("_type") && arg["_type"] == "Call" && arg.contains("func") &&
    arg["func"].contains("id") && arg["func"]["id"] == "complex")
  {
    const auto &args =
      arg.contains("args") ? arg["args"] : nlohmann::json::array();
    real_val = 0.0;
    imag_val = 0.0;
    if (!args.empty())
    {
      auto r = get_numeric(args[0]);
      if (!r)
        return false;
      real_val = *r;
    }
    if (args.size() >= 2)
    {
      auto i = get_numeric(args[1]);
      if (!i)
        return false;
      imag_val = *i;
    }
    return true;
  }

  // Case 2: arg is a Name referencing a variable assigned to complex().
  if (arg.contains("_type") && arg["_type"] == "Name" && arg.contains("id"))
  {
    const std::string &var_name = arg["id"].get_ref<const std::string &>();
    nlohmann::json var_decl =
      json_utils::find_var_decl(var_name, current_func, ast);
    if (!var_decl.empty() && var_decl.contains("value"))
    {
      return try_extract_complex_parts_from_json(
        var_decl["value"], ast, current_func, real_val, imag_val);
    }
  }

  return false;
}

static std::string format_complex_string(double real_val, double imag_val)
{
  // Format according to Python's complex repr rules:
  //   real == 0 → "{imag}j"     (e.g., "2j", "-1j", "0j")
  //   real != 0 → "({real}{sign}{imag}j)"  (e.g., "(1+2j)", "(1-2j)")
  std::string result;
  std::string imag_str = format_double_for_complex(std::abs(imag_val));

  // Python distinguishes -0.0 from 0.0: complex(-0.0, 1) → "(-0+1j)".
  // IEEE 754: -0.0 == 0.0, so we must check the sign bit explicitly.
  const bool real_is_zero = real_val == 0.0 && !std::signbit(real_val);

  if (real_is_zero)
  {
    if (imag_val < 0.0)
      result = "-" + imag_str + "j";
    else
      result = imag_str + "j";
  }
  else
  {
    std::string real_str = format_double_for_complex(real_val);
    std::string sign = (imag_val >= 0.0) ? "+" : "-";
    result = "(" + real_str + sign + imag_str + "j)";
  }

  return result;
}

size_t function_call_expr::handle_str(nlohmann::json &arg) const
{
  if (!arg.contains("value") || !arg["value"].is_string())
    throw std::runtime_error("TypeError: str() expects a string argument");

  return arg["value"].get<std::string>().size();
}

const symbolt *
function_call_expr::lookup_python_symbol(const std::string &var_name) const
{
  std::string filename = function_id_.get_filename();
  std::string enclosing_function = converter_.current_function_name();

  // Construct the full symbol identifier with function scope
  std::string var_symbol =
    "py:" + filename + "@F@" + enclosing_function + "@" + var_name;
  const symbolt *sym = converter_.find_symbol(var_symbol);

  // If not found in function scope, try module-level scope
  if (!sym)
  {
    var_symbol = "py:" + filename + "@" + var_name;
    sym = converter_.find_symbol(var_symbol);
  }

  if (!sym)
  {
    // Don't warn for built-in type constructors (int, float, str, etc.)
    // as they may reference variables from our operational models
    const std::string &func_name = function_id_.get_function();
    if (
      func_name != "int" && func_name != "float" && func_name != "str" &&
      func_name != "bool" && func_name != "bytes" && func_name != "complex")
    {
      log_warning("Symbol not found: {}", var_name);
    }
  }

  return sym;
}

std::optional<BigInt> function_call_expr::try_fold_constant_arith_json(
  const nlohmann::json &node) const
{
  if (!node.is_object() || !node.contains("_type"))
    return std::nullopt;

  const std::string &type = node["_type"];

  if (type == "Constant" && node.contains("_bigint"))
    return BigInt(node["_bigint"].get<std::string>().c_str());

  if (
    type == "Constant" && node.contains("value") &&
    node["value"].is_number_integer())
    return BigInt(node["value"].get<long long>());

  if (type == "UnaryOp" && node.contains("op") && node.contains("operand"))
  {
    const std::optional<BigInt> operand =
      try_fold_constant_arith_json(node["operand"]);
    if (operand.has_value() && node["op"]["_type"] == "USub")
      return -(*operand);
    return std::nullopt;
  }

  if (
    type != "BinOp" || !node.contains("op") || !node.contains("left") ||
    !node.contains("right"))
    return std::nullopt;

  const std::optional<BigInt> lhs = try_fold_constant_arith_json(node["left"]);
  if (!lhs.has_value())
    return std::nullopt;
  const std::optional<BigInt> rhs = try_fold_constant_arith_json(node["right"]);
  if (!rhs.has_value())
    return std::nullopt;

  const std::string &op = node["op"]["_type"];
  if (op == "Add")
    return *lhs + *rhs;
  if (op == "Sub")
    return *lhs - *rhs;
  if (op == "Mult")
    return *lhs * *rhs;
  if (op == "Pow" && *rhs >= 0 && *rhs <= python_math::kMaxConstantFoldExponent)
    return python_math::pow_bigint_non_negative(*lhs, *rhs);

  return std::nullopt;
}

// Convert `expr` to `target`. Relabelling a scalar instead leaves an
// operation whose type tag disagrees with its operands: a floatbv keeps its
// ieee_* id and aborts simplify_floatbv_2ops, and bool(~k) became a
// bool-typed bitnot over an int that the solver rejects. A call is stored with
// its own return type first, so the cast applies to its value in any context.
// Other types are relabelled as before.
exprt function_call_expr::retype_or_typecast(exprt expr, const typet &target)
  const
{
  const type2tc source_kind = scalar_probe_type(expr.type());
  if (
    expr.type() == target ||
    !(is_floatbv_type(source_kind) ||
      (type_utils::is_number_type(source_kind) &&
       type_utils::is_number_type(scalar_probe_type(target)))))
  {
    expr.type() = target;
    return expr;
  }
  if (expr.is_function_call())
    expr = converter_.store_call_result(
      expr, converter_.get_location_from_decl(call_), "cast");
  return build_typecast(expr, target);
}

exprt function_call_expr::handle_bool_call(
  const nlohmann::json &arg,
  size_t arg_size) const
{
  const restore_on_exit<decltype(converter_.tested_boolops_)> tested_scope(
    converter_.tested_boolops_, converter_.boolops_tested_by(arg));
  exprt value_expr = converter_.get_expr(arg);
  if (value_expr.is_nil())
    return value_expr;
  if (value_expr.statement() == "cpp-throw")
    return value_expr;

  // An and/or value is as true as the operand it picks.
  const exprt chosen = converter_.chosen_branch_truthiness(
    value_expr, converter_.get_location_from_decl(call_));
  if (chosen.is_not_nil())
    return chosen;

  // A custom object defining __bool__ decides its own truthiness; otherwise
  // the value's own type (numeric/pointer) is cast to bool below.
  exprt dunder_result = converter_.dispatch_unary_dunder_operator(
    "bool", value_expr, converter_.get_location_from_decl(call_));
  if (!dunder_result.is_nil())
    return dunder_result;

  if (is_complex_type(value_expr.type()))
    return complex_to_bool_expr(value_expr);

  if (type_utils::is_string_type(value_expr.type()))
  {
    const locationt location = converter_.get_location_from_decl(call_);
    if (value_expr.is_function_call())
      value_expr = converter_.store_call_result(value_expr, location, "bool");
    return converter_.apply_string_truthiness(value_expr, location);
  }

  // A container is true when non-empty; relabelling its pointer as a bool
  // leaves a term the solver rejects.
  const exprt is_empty = converter_.build_emptiness_check(value_expr, call_);
  if (is_empty.is_not_nil())
    return not_exprt(is_empty);

  // So is an Optional or an instance held by value (#12355).
  value_expr = converter_.optional_or_instance_truth(
    value_expr, converter_.get_location_from_decl(call_));
  const typet bool_t = type_handler_.get_typet("bool", arg_size);
  // An element of a parameter whose type was lost has no type to test, so it
  // may be true or false.
  if (value_expr.id() == "dereference" && value_expr.type().is_empty())
    return side_effect_expr_nondett(bool_t);
  // An instance held by reference is true unless it is None.
  if (converter_.is_user_class_pointer(value_expr.type()))
    return typecast_exprt(value_expr, bool_t);
  return retype_or_typecast(value_expr, bool_t);
}

exprt function_call_expr::build_fresh_object() const
{
  const symbolt *new_obj_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_new_object");
  assert(new_obj_sym && "__ESBMC_new_object model required");

  if (!call_["args"].empty() || !call_["keywords"].empty())
    throw std::runtime_error("TypeError: object() takes no arguments");

  // __ESBMC_new_object sizes the allocation by the result's pointee, which
  // void has none of: allocate one char and hand it back as an object.
  symbolt &tmp = converter_.create_tmp_symbol(
    call_, "$object$", gen_pointer_type(char_type()), exprt());
  const exprt obj = symbol_expr(tmp);
  const locationt location = converter_.get_location_from_decl(call_);

  code_declt decl(obj);
  decl.location() = location;
  converter_.add_instruction(decl);

  code_function_callt alloc_call;
  alloc_call.lhs() = obj;
  alloc_call.function() = symbol_expr(*new_obj_sym);
  alloc_call.location() = location;
  converter_.add_instruction(alloc_call);

  return typecast_exprt(obj, any_type());
}

/// The class @p arg evaluates to when the source alone fixes it: a class
/// name, or type() of a constructor call or of a non-str literal (ast2json
/// spells str, bytes and complex constants alike). "" otherwise, as the class
/// type() derives from a static type may be a base of the runtime class.
static std::string
exact_class_of(const nlohmann::json &arg, const nlohmann::json &ast)
{
  if (arg["_type"] == "Name")
    return arg["id"].get<std::string>();
  if (
    arg["_type"] != "Call" || arg["func"].value("id", "") != "type" ||
    arg["args"].size() != 1 || count_bindings(ast, "type") != 0)
    return "";
  const nlohmann::json &value = arg["args"][0];
  if (value["_type"] == "Call" && value["func"]["_type"] == "Name")
    return value["func"]["id"].get<std::string>();
  if (value["_type"] != "Constant")
    return "";
  const nlohmann::json &constant = value["value"];
  if (constant.is_null())
    return "NoneType";
  if (constant.is_boolean())
    return "bool";
  if (constant.is_number_integer())
    return "int";
  if (constant.is_number_float())
    return "float";
  return "";
}

/// Rewrite the None literal of `str(None)` to "None", which is repr(None):
/// NoneType inherits object.__str__. With an encoding, CPython raises
/// TypeError instead, so only a lone argument is rewritten.
static void fold_str_of_none(const nlohmann::json &call, nlohmann::json &arg)
{
  if (
    call["args"].size() == 1 && arg["_type"] == "Constant" &&
    arg["value"].is_null())
    arg["value"] = "None";
}

/// Rewrite the bytes argument of `str(b, encoding)` to `b.decode(encoding)`,
/// which is what CPython computes.
static void fold_str_of_bytes(
  python_converter &converter,
  const nlohmann::json &call,
  nlohmann::json &arg)
{
  const nlohmann::json &args = call["args"];
  const nlohmann::json keywords =
    call.value("keywords", nlohmann::json::array());
  const bool positional = args.size() == 2 && keywords.empty();
  const bool by_keyword = args.size() == 1 && keywords.size() == 1 &&
                          keywords[0].value("arg", "") == "encoding";
  if (
    (!positional && !by_keyword) ||
    !(arg.contains("encoded_bytes") ||
      (arg.value("_type", "") == "Name" &&
       type_utils::is_bytes_array(converter.get_expr(arg).type()))))
    return;
  nlohmann::json decode = {
    {"_type", "Call"},
    {"func",
     {{"_type", "Attribute"},
      {"value", arg},
      {"attr", "decode"},
      {"ctx", {{"_type", "Load"}}}}},
    {"args",
     positional ? nlohmann::json::array({args[1]}) : nlohmann::json::array()},
    {"keywords", keywords}};
  converter.copy_location_fields_from_decl(call, decode);
  converter.copy_location_fields_from_decl(call, decode["func"]);
  arg = decode;
}

/// Whether @p name is a builtin class that the module never rebinds.
static bool is_builtin_class(const std::string &name, const nlohmann::json &ast)
{
  return (type_utils::is_type_identifier(name) ||
          type_utils::is_python_exceptions(name)) &&
         count_bindings(ast, name) == 0 && !is_class(name, ast);
}

bool function_call_expr::builds_exception_from_non_str() const
{
  if (
    call_["func"].value("_type", "") != "Name" ||
    call_.contains("esbmc_exception_message"))
    return false;
  const std::string name = call_["func"]["id"].get<std::string>();
  if (
    !type_utils::is_python_exceptions(name) ||
    !is_builtin_class(name, converter_.ast()) || call_["args"].empty() ||
    !call_["keywords"].empty())
    return false;
  const nlohmann::json &args = call_["args"];
  if (args.size() > 1)
    return true;
  const std::string kind = args[0].value("_type", "");
  if (kind == "Constant")
    return !args[0]["value"].is_string();
  // Reading a name has no side effect, so its type is the converted one.
  if (kind == "Name")
    return !type_utils::is_string_type(converter_.get_expr(args[0]).type());
  // Converting any other argument twice would run it twice.
  const std::string type = type_handler_.get_operand_type(args[0]);
  return type == "int" || type == "float" || type == "bool";
}

exprt function_call_expr::build_exception_from_message()
{
  nlohmann::json message =
    converter_.get_exception_handler().message_argument(call_["args"]);
  if (call_["args"].size() == 1 && message.value("_type", "") != "Constant")
  {
    nlohmann::json str = {
      {"_type", "Call"},
      {"func",
       {{"_type", "Name"}, {"id", "str"}, {"ctx", {{"_type", "Load"}}}}},
      {"args", nlohmann::json::array({message})},
      {"keywords", nlohmann::json::array()}};
    converter_.copy_location_fields_from_decl(message, str);
    converter_.copy_location_fields_from_decl(message, str["func"]);
    message = str;
  }
  nlohmann::json call = call_;
  call["args"] = nlohmann::json::array({message});
  call["esbmc_exception_message"] = true;
  return converter_.get_expr(call);
}

/// Whether @p name is a class defined once at the top level of @p ast whose
/// construction yields an instance of it: no decorator or metaclass on it or
/// its bases, and no __new__ anywhere in the module. The preprocessor names
/// the classes it hoists or renames with a "__" (Outer__Inner,
/// C__esbmc_shadowed), which CPython would not print.
static bool is_plain_class(const std::string &name, const nlohmann::json &ast)
{
  if (name.contains("__") || count_bindings(ast, name) != 1)
    return false;
  const nlohmann::json cls = find_class(ast["body"], name);
  if (
    cls.empty() || !cls["decorator_list"].empty() || !cls["keywords"].empty() ||
    search_function_in_ast(ast, "__new__"))
    return false;
  return std::all_of(
    cls["bases"].begin(), cls["bases"].end(), [&](const nlohmann::json &b) {
      if (b["_type"] != "Name")
        return false;
      const std::string base = b["id"].get<std::string>();
      return base == "object" || is_builtin_class(base, ast) ||
             is_plain_class(base, ast);
    });
}

/// Whether @p node stores to, or deletes, an attribute that changes how an
/// instance prints, or calls setattr, which can do either.
bool rebinds_repr_attribute(const nlohmann::json &node)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    const std::string attr = node.value("attr", "");
    if (
      kind == "Attribute" && node["ctx"].value("_type", "") != "Load" &&
      (attr == "__str__" || attr == "__repr__" || attr == "__class__"))
      return true;
    if (kind == "Call" && node["func"].value("id", "") == "setattr")
      return true;
  }
  for (const auto &child : node)
    if (child.is_structured() && rebinds_repr_attribute(child))
      return true;
  return false;
}

/// Whether @p name, a class of @p ast, or a base of it other than object may
/// define @p dunder: a class not found in @p ast counts as defining it.
static bool mro_defines(
  const std::string &name,
  const nlohmann::json &ast,
  const std::string &dunder)
{
  const nlohmann::json cls = find_class(ast["body"], name);
  if (cls.empty() || count_bindings(cls, dunder))
    return true;
  return std::any_of(
    cls["bases"].begin(), cls["bases"].end(), [&](const nlohmann::json &b) {
      const std::string base = b.value("id", "");
      return base != "object" && mro_defines(base, ast, dunder);
    });
}

/// The class whose __repr__ or default repr applies to @p value, or "" when
/// that is not known: a plain class of the main module with no subclass, so
/// the static type is the runtime class.
static std::string
default_repr_class(const exprt &value, const python_converter &converter)
{
  typet type = value.type();
  if (type.is_pointer())
    type = type.subtype();
  if (type.id() != "symbol")
    return "";
  const typet &followed = converter.name_space().follow(type);
  if (!followed.is_struct())
    return "";
  const std::string name = struct_name_of(followed).as_string();
  const nlohmann::json &ast = converter.get_ast_json();
  if (
    converter.python_file() != converter.main_python_filename() ||
    !is_plain_class(name, ast) || json_utils::has_subclass(name, ast) ||
    rebinds_repr_attribute(ast))
    return "";
  return name;
}

/// What str() of the class object @p name, converted from @p arg, gives, or
/// "" when that is not known: a class object holds only the bare name.
static std::string class_object_str(
  const std::string &name,
  const nlohmann::json &arg,
  const python_converter &converter)
{
  const nlohmann::json &ast = converter.get_ast_json();
  if (
    converter.python_file() != converter.main_python_filename() ||
    exact_class_of(arg, ast) != name)
    return "";
  if (is_builtin_class(name, ast))
    return "<class '" + name + "'>";
  if (is_plain_class(name, ast))
    return "<class '__main__." + name + "'>";
  return "";
}

exprt function_call_expr::str_of_object(exprt &value, const nlohmann::json &arg)
  const
{
  const locationt location = converter_.get_location_from_decl(call_);
  if (!python_converter::is_class_object(value))
  {
    exprt dunder =
      converter_.dispatch_unary_dunder_operator("str", value, location);
    if (!dunder.is_nil())
      return dunder;
    // object.__str__ returns repr() of the instance.
    return repr_of_object(value);
  }
  const std::string text =
    class_object_str(value.get_string("value"), arg, converter_);
  if (text.empty())
    return converter_.get_string_handler().build_nondet_string_fallback(
      location);
  return converter_.get_string_builder().build_string_literal(text);
}

exprt function_call_expr::none_or(const exprt &value, const exprt &other) const
{
  const locationt location = converter_.get_location_from_decl(call_);
  const exprt none =
    converter_.get_string_builder().build_string_literal("None");
  // Symex bounds a string model's loops only over a named object (#7559).
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$none_str$", none.type(), exprt());
  code_declt decl(symbol_expr(tmp));
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt assign(symbol_expr(tmp), none);
  assign.location() = location;
  converter_.add_instruction(assign);
  return if_exprt(
    equality_exprt(value, gen_zero(value.type())),
    build_address_of(
      build_index(symbol_expr(tmp), from_integer(0, size_type()))),
    other);
}

exprt function_call_expr::repr_of_object(exprt &value) const
{
  const locationt location = converter_.get_location_from_decl(call_);
  // Only a null name is None: a None-typed slot holding 0 or False is null
  // too. str(x, encoding) decodes, which raises TypeError for None.
  const bool one_arg =
    call_["args"].size() == 1 &&
    (!call_.contains("keywords") || call_["keywords"].empty());
  if (one_arg && value.is_symbol() && type_utils::is_none_type(value.type()))
    return none_or(
      value,
      converter_.get_string_handler().build_nondet_string_fallback(location));
  const std::string cls = default_repr_class(value, converter_);
  if (cls.empty())
    return nil_exprt();
  exprt dunder =
    converter_.dispatch_unary_dunder_operator("repr", value, location);
  if (!dunder.is_nil())
    return dunder;
  if (mro_defines(cls, converter_.get_ast_json(), "__repr__"))
    return nil_exprt();
  if (value.id() == "sideeffect")
  {
    code_expressiont call(value);
    call.location() = location;
    converter_.add_instruction(call);
  }
  const exprt repr = converter_.get_string_handler().build_default_object_repr(
    "<__main__." + cls + " object at 0x", location);
  if (value.id() == "sideeffect" || !value.type().is_pointer())
    return repr;
  return none_or(value, repr);
}

exprt function_call_expr::handle_repr_call()
{
  const auto &arg = call_["args"][0];
  double real_val = 0.0;
  double imag_val = 0.0;
  if (
    try_extract_complex_parts_from_json(
      arg,
      converter_.ast(),
      converter_.current_function_name(),
      real_val,
      imag_val))
  {
    return converter_.get_string_builder().build_string_literal(
      format_complex_string(real_val, imag_val));
  }
  exprt value_expr = converter_.get_expr(arg);
  if (!value_expr.is_nil() && value_expr.statement() != "cpp-throw")
  {
    if (is_complex_type(value_expr.type()))
      return handle_complex_to_str();
    exprt object_value = value_expr;
    converter_.convert_function_call_to_side_effect(object_value);
    exprt object_repr = repr_of_object(object_value);
    if (object_repr.is_not_nil())
      return object_repr;
    converter_.run_element_reprs(value_expr, arg);
    // Types without a repr model keep the general-call fallback: a clean
    // error, never a wrong fold.
    exprt repr = converter_.get_string_handler().build_repr(
      value_expr, converter_.get_location_from_decl(call_));
    if (repr.is_not_nil())
      return repr;
  }
  return handle_general_function_call();
}

// float() ignores outer whitespace: str.isspace(), which also counts \x1c-\x1f.
static std::string strip_py_space(const std::string &s)
{
  auto is_space = [](unsigned char c) {
    return std::isspace(c) || (c >= 0x1c && c <= 0x1f);
  };
  const auto first = std::find_if_not(s.begin(), s.end(), is_space);
  const auto last = std::find_if_not(s.rbegin(), s.rend(), is_space).base();
  return first < last ? std::string(first, last) : std::string();
}

// bytes([i0, i1, ...]) or bytes((i0, ...)): constant ints in range(0, 256).
static std::optional<std::vector<uint8_t>>
constant_byte_elements(const nlohmann::json &arg)
{
  const std::string kind = arg.is_object() ? arg.value("_type", "") : "";
  if ((kind != "List" && kind != "Tuple") || !arg.contains("elts"))
    return std::nullopt;
  std::vector<uint8_t> bytes;
  for (const auto &e : arg["elts"])
  {
    if (
      !e.is_object() || e.value("_type", "") != "Constant" ||
      !e.contains("value") || !e["value"].is_number_integer())
      throw std::runtime_error(
        "bytes(): only a list of constant integers is supported");
    const long long v = e["value"].get<long long>();
    if (v < 0 || v > 255)
      throw std::runtime_error("ValueError: bytes must be in range(0, 256)");
    bytes.push_back(static_cast<uint8_t>(v));
  }
  return bytes;
}

// bytes(n): a constant non-negative count of zero bytes.
static std::optional<std::vector<uint8_t>>
constant_zero_bytes(const nlohmann::json &arg)
{
  if (
    !arg.is_object() || arg.value("_type", "") != "Constant" ||
    !arg.contains("value") || !arg["value"].is_number_integer())
    return std::nullopt;
  const long long n = arg["value"].get<long long>();
  if (n < 0)
    throw std::runtime_error("ValueError: negative count");
  return std::vector<uint8_t>(static_cast<size_t>(n), 0);
}

// The literal a name is bound to, when the program binds it once and reads it
// only at @p arg, so no store, call or alias can have changed it; else @p arg.
nlohmann::json
function_call_expr::once_bound_literal(const nlohmann::json &arg) const
{
  if (!arg.is_object() || arg.value("_type", "") != "Name")
    return arg;
  const std::string name = arg.value("id", "");
  const nlohmann::json &ast = converter_.ast();
  if (
    json_utils::count_name_bindings(ast, name) != 1 ||
    json_utils::count_name_nodes(ast, name) != 2)
    return arg;
  const nlohmann::json decl =
    json_utils::find_var_decl(name, converter_.current_function_name(), ast);
  return decl.contains("value") ? decl["value"] : arg;
}

// bytes(...) constructor. The generic constructor path relabels the
// argument expression's type as the bytes array type without converting the
// value; for a list/int argument that yields a list-pointer (or scalar) value
// tagged as an array, which trips base_type_eq in value_set (a crash). Build
// a real byte array here instead, matching the bytes-literal representation.
exprt function_call_expr::handle_bytes_constructor(
  const nlohmann::json &arg) const
{
  const nlohmann::json source = once_bound_literal(arg);
  std::optional<std::vector<uint8_t>> bytes = constant_byte_elements(source);
  // The name is still read, for the NameError of a global not yet bound.
  if (bytes && source != arg)
    converter_.get_expr(arg);
  if (!bytes)
    bytes = constant_zero_bytes(arg);
  if (bytes)
  {
    // An empty byte array is modelled as a size-0 (variable-length) array,
    // which len()/iteration then route through strlen; reuse the no-argument
    // bytes() representation, which the size-0 path handles correctly.
    if (bytes->empty())
      return exprt("constant", type_handler_.get_typet("bytes", 0));
    return converter_.get_string_builder().build_raw_byte_array(*bytes);
  }

  // bytes(b) of a bytes value is b itself (bytes are immutable).
  exprt value = converter_.get_expr(arg);
  const bool no_keywords =
    !call_.contains("keywords") || call_["keywords"].empty();
  if (
    call_["args"].size() == 1 && no_keywords &&
    type_utils::is_bytes_array(value.type()))
    return value;

  // The generic constructor tail would relabel any other argument (a list
  // variable, a str, a non-constant count, ...) as a byte array without
  // converting it, giving a wrong length and contents (#10208).
  throw std::runtime_error(
    "bytes(): only a bytes value, a constant count, or a list or tuple of "
    "constant integers is supported");
}

// A type convert_to_string renders: scalars, strings and lists.
static bool is_stringifiable_type(const type_handler &th, const typet &t)
{
  return type_utils::is_number_type(scalar_probe_type(t)) ||
         type_utils::is_string_type(t) || th.is_tagged_scalar_type(t) ||
         type_handler::is_list_type(t);
}

exprt function_call_expr::build_constructor_without_args(
  const std::string &func_name) const
{
  if (func_name == "str")
    return converter_.get_string_builder().build_string_literal("");
  // tuple() is the empty tuple literal ().
  if (func_name == "tuple")
    return converter_.get_expr(build_char_sequence_node("Tuple", "", call_));
  return exprt("constant", type_handler_.get_typet(func_name, 0));
}

exprt function_call_expr::build_constant_from_arg() const
{
  const std::string &func_name = function_id_.get_function();

  if (func_name == "complex")
    return handle_complex();

  if (call_["args"].empty())
    return build_constructor_without_args(func_name);

  auto arg = call_["args"][0];

  // tuple(iterable): model the result as a shallow copy of the underlying
  // list (CPython copy semantics: later mutations of the source list must
  // not show through the tuple; element references are shared, not deep-
  // copied). ==, len(), subscript and iteration then route through the
  // existing list machinery. The generic constructor tail below would
  // instead relabel the expression with get_typet("tuple") — an empty type —
  // and every comparison over the result silently lowers to the nondet-bool
  // fallback in get_binary_operator_expr (#4807).
  if (func_name == "tuple")
  {
    if (call_["args"].size() > 1)
      throw std::runtime_error("TypeError: tuple expected at most 1 argument");
    exprt expr = converter_.get_expr(arg);
    const typet &et = expr.type();
    if (converter_.get_tuple_handler().is_tuple_type(et))
      return expr; // returned unchanged — CPython tuple(t) also returns t
    if (type_handler::is_list_type(et))
    {
      // Covers list literals, variables, and list-returning calls.
      python_list list_handler(converter_, call_);
      return list_handler.build_tuple_copy_call(expr, call_);
    }
    // tuple("...") — a constant string yields a tuple of single-character
    // strings (CPython: tuple("ab") == ('a', 'b')). Lower to a tuple literal so
    // it routes through the proven tuple-literal path. Gate on a genuine string
    // (char-element) operand: a bytes literal serialises to an identical
    // Constant JSON, but tuple(b"ab") is (97, 98) in CPython — its operand type
    // is an int array (not char), so it correctly falls through to the error.
    const bool is_string_operand = (et.is_array() || et.is_pointer()) &&
                                   type_utils::is_char_storage(et.subtype());
    std::string str_val;
    if (
      is_string_operand &&
      string_handler::extract_constant_string(arg, converter_, str_val))
      return converter_.get_expr(
        build_char_sequence_node("Tuple", str_val, call_));
    throw std::runtime_error(
      "tuple() is only supported over list and tuple arguments");
  }

  if (func_name == "bytes")
    return handle_bytes_constructor(arg);

  // Handle str(z) / repr(z) where z is a complex expression.
  // Must check before the arg["value"]-based dispatch below, since
  // complex args come from Name/Call nodes without a "value" field.
  if (func_name == "str" || func_name == "repr")
  {
    // First try to extract complex parts directly from the JSON AST.
    double real_val = 0.0;
    double imag_val = 0.0;
    if (
      try_extract_complex_parts_from_json(
        arg,
        converter_.ast(),
        converter_.current_function_name(),
        real_val,
        imag_val))
    {
      return converter_.get_string_builder().build_string_literal(
        format_complex_string(real_val, imag_val));
    }
    // A value typed complex is found by the str branch's own conversion, so
    // the argument, a walrus say, is converted and run once (#12985).
  }

  // Handle str(): convert int to str
  if (func_name == "str" && arg["value"].is_number_integer())
    return handle_int_to_str(arg);

  // Handle str(): convert float to str
  else if (func_name == "str" && arg["value"].is_number_float())
    return handle_float_to_str(arg);

  // Handle int(): convert to integer
  else if (func_name == "int")
  {
    // Get the arguments list from the call
    const nlohmann::json &arguments =
      call_.contains("args") ? call_["args"] : nlohmann::json::array();

    // int() with no arguments returns 0
    if (arguments.empty())
    {
      return from_integer(0, int_type());
    }

    const nlohmann::json &first_arg = arguments[0];

    // Check if we have a base argument (second parameter)
    exprt base_expr = nil_exprt();
    if (arguments.size() > 1)
    {
      // Get the base expression
      base_expr = converter_.get_expr(arguments[1]);
    }

    // Evaluate the operand once so that method-call arguments (e.g.
    // int(d.copy_abs())) are not lowered twice by the branches below.
    exprt operand_expr = converter_.get_expr(first_arg);
    operand_expr = guard_nonfinite_float_to_int(operand_expr, base_expr);

    // Dispatch int() to the operand's __int__ when the operand is a class
    // instance (e.g. Decimal). Under the object-model migration (#3067/#4773)
    // an instance is a `Class*` pointer, so resolve through it to the pointee
    // struct before dispatching; int() of strings and numbers has no struct
    // operand and falls through to the conversions below.
    if (base_expr.is_nil())
    {
      // Recover the operand's value type. A method-call operand
      // (e.g. int(x.negate())) is returned as a statement-form call carrying
      // no value type, so fall back to the callee's declared return type.
      const bool operand_is_call = operand_expr.is_function_call();
      typet value_type = operand_expr.type();
      if (operand_is_call && (value_type.is_nil() || value_type.is_empty()))
      {
        typet fn_type =
          to_code_function_call(to_code(operand_expr)).function().type();
        if (fn_type.id() == "symbol")
          fn_type = converter_.ns.follow(fn_type);
        if (fn_type.id() == "code")
          value_type = to_code_type(fn_type).return_type();
      }

      // Resolve through the object-model `Class*` pointer (#3067/#4773) to the
      // pointee struct. Only a class instance has a __int__ to dispatch to;
      // int() of strings/numbers has no struct operand and falls through to
      // the conversions below.
      typet resolved = value_type;
      if (resolved.id() == "symbol")
        resolved = converter_.ns.follow(resolved);
      if (resolved.is_pointer())
      {
        typet sub = resolved.subtype();
        if (sub.id() == "symbol")
          sub = converter_.ns.follow(sub);
        resolved = std::move(sub);
      }

      if (resolved.is_struct())
      {
        // Materialise an rvalue call result into a typed temp (emitted once)
        // so its address can feed the dunder self argument, and the
        // conversions below read the temp instead of calling again.
        if (operand_is_call)
        {
          operand_expr.type() = std::move(value_type);
          operand_expr = converter_.store_call_result(
            operand_expr, converter_.get_location_from_decl(call_), "int_obj");
        }
        exprt dunder = converter_.dispatch_unary_dunder_operator(
          "int", operand_expr, converter_.get_location_from_decl(call_));
        if (!dunder.is_nil())
          return dunder;
      }
    }

    // A statement-form call left under the conversion's typecast crashes
    // symex (#8274).
    operand_expr = to_value_expr(operand_expr, converter_.ns);

    // Handle Name type (variable reference)
    if (first_arg["_type"] == "Name")
    {
      // Numeric symbols must not take the string fold: an int 65 decodes to
      // 'A' and a float to no string at all (GitHub #4770).
      const std::string name = first_arg["id"].get<std::string>();
      const symbolt *sym = lookup_python_symbol(name);
      if (base_expr.is_nil() && is_single_assignment_str_symbol(sym, name))
        if (const auto folded = handle_str_symbol_to_int(sym))
          return *folded;

      // Reuse the already-evaluated operand (see hoist above).
      const exprt &expr = operand_expr;
      if (base_expr.is_nil())
        return converter_.get_string_handler().handle_int_conversion(
          expr, converter_.get_location_from_decl(call_));
      return converter_.get_string_handler().handle_int_conversion_with_base(
        expr, base_expr, converter_.get_location_from_decl(call_));
    }
    // Handle other types (Constant, etc.)
    else
    {
      // Reuse the already-evaluated operand (see hoist above).
      exprt value_expr = operand_expr;

      // If it's a constant string, we need to ensure proper conversion
      if (
        first_arg["_type"] == "Constant" && first_arg.contains("value") &&
        first_arg["value"].is_string())
      {
        // This is a string literal - use string conversion
        if (base_expr.is_nil())
        {
          return converter_.get_string_handler().handle_string_to_int_base10(
            value_expr, converter_.get_location_from_decl(call_));
        }
        else
        {
          return converter_.get_string_handler().handle_string_to_int(
            value_expr, base_expr, converter_.get_location_from_decl(call_));
        }
      }

      if (base_expr.is_nil())
      {
        // No base provided
        return converter_.get_string_handler().handle_int_conversion(
          value_expr, converter_.get_location_from_decl(call_));
      }
      else
      {
        // Base provided
        return converter_.get_string_handler().handle_int_conversion_with_base(
          value_expr, base_expr, converter_.get_location_from_decl(call_));
      }
    }
  }

  size_t arg_size = 1;

  // Handle int(): convert float to int
  if (func_name == "int" && arg["value"].is_number_float())
    handle_float_to_int(arg);

  else if (func_name == "float" && is_string_arg(arg))
  {
    const std::string raw_val = arg["value"].get<std::string>();
    const std::string trimmed = strip_py_space(raw_val);

    std::string str_val = trimmed;
    std::transform(str_val.begin(), str_val.end(), str_val.begin(), ::tolower);

    // Handle special float string values
    if (const auto special = nonfinite_float_from_spelling(str_val))
      return special->to_expr();
    {
      // Try to parse as regular float
      {
        double dval;
        if (!type_utils::parse_py_float(trimmed, dval))
        {
          std::string m =
            "could not convert string to float : '" + raw_val + "'";
          return converter_.get_exception_handler().gen_exception_raise(
            "ValueError", m);
        }
        return from_double(dval, type_handler_.get_typet("float", 0));
      }
    }
  }

  // Handle float(): convert string (from symbol) to float
  else if (func_name == "float" && arg["_type"] == "Name")
  {
    // A numeric variable conditionally reassigned a string leaves a stale
    // string value on its symbol (#5161), and a string chosen on a branch
    // leaves only one of its values (#8251), so fold only a string assigned
    // once; anything else takes the runtime conversion below.
    const std::string name = arg["id"].get<std::string>();
    const symbolt *sym = lookup_python_symbol(name);
    if (is_single_assignment_str_symbol(sym, name))
      if (const auto folded = handle_str_symbol_to_float(sym))
        return *folded;
    // Try to get the expression type directly, even if symbol lookup failed
    exprt expr = guard_none_to_float(converter_.get_expr(arg));
    if (type_utils::is_string_type(expr.type()))
    {
      // Runtime string -> float. float("10") must succeed, but float() of an
      // arbitrary string may raise ValueError. Gate the conversion on a
      // runtime validity check so a concrete valid literal folds away while a
      // genuinely non-float string still raises a reachable ValueError (the
      // same exception path used by the string-literal case above).
      auto &sh = converter_.get_string_handler();
      auto loc = converter_.get_location_from_decl(call_);

      exprt valid = sh.handle_string_is_float(expr, loc);
      exprt raise = converter_.get_exception_handler().gen_exception_raise(
        "ValueError", "could not convert string to float");
      codet throw_code("expression");
      throw_code.operands().push_back(raise);
      code_ifthenelset guard;
      guard.cond() = build_not(valid);
      guard.then_case() = std::move(throw_code);
      guard.location() = loc;
      guard.location().property("skipped");
      converter_.add_instruction(guard);

      return sh.handle_string_to_float(expr, loc);
    }
    // Numeric variable: emit a proper typecast to avoid mislabeled IR
    if (!is_floatbv_type(scalar_probe_type(expr.type())))
      return build_float_conversion(expr, type_handler_.get_typet("float", 0));
    return expr;
  }

  // Handle float(): convert bool to float
  else if (func_name == "float" && arg["value"].is_boolean())
  {
    bool bool_val = arg["value"].get<bool>();
    arg["value"] = bool_val ? 1.0 : 0.0;
  }

  // Handle float(): convert int to float
  else if (func_name == "float" && arg["value"].is_number_integer())
    handle_int_to_float(arg);

  // Handle chr(): convert integer to single-character string
  else if (func_name == "chr")
    return handle_chr(arg);

  // Handle ord(): convert single-character string to integer Unicode code point
  else if (func_name == "ord")
    return handle_ord(arg);

  // Handle hex: Handles hexadecimal string arguments
  else if (func_name == "hex")
    return handle_hex(arg);

  // Handle oct: Handles octal string arguments
  else if (func_name == "oct")
    return handle_oct(arg);

  // Handle bin: Handles binary string arguments
  else if (func_name == "bin")
    return handle_bin(arg);

  // Handle abs: Returns the absolute value of an integer or float literal
  else if (func_name == "abs")
    return handle_abs(arg);

  else if (func_name == "bool")
    return handle_bool_call(arg, arg_size);

  else if (func_name == "str")
  {
    fold_str_of_none(call_, arg);
    fold_str_of_bytes(converter_, call_, arg);

    // Try __str__ dispatch for custom objects with __str__ defined.
    exprt value_expr = converter_.get_expr(arg);
    // convert_to_string folds a call statement it cannot type to a constant,
    // dropping the call (#9084).
    converter_.convert_function_call_to_side_effect(value_expr);
    if (!value_expr.is_nil() && value_expr.statement() != "cpp-throw")
    {
      if (is_complex_type(value_expr.type()))
        return handle_complex_to_str();
      exprt dunder_result = str_of_object(value_expr, arg);
      if (!dunder_result.is_nil())
        return dunder_result;

      converter_.run_element_reprs(value_expr, arg);
      // Numeric / boolean variables: convert_to_string folds constants to a
      // char array literal and dispatches non-constants to the matching
      // __python_*_to_str operational model. Strings flow through unchanged.
      const typet &vt = value_expr.type();
      if (is_stringifiable_type(type_handler_, vt))
        return converter_.get_string_handler().convert_to_string(value_expr);
      if (value_expr.is_symbol() && python_expr::is_void_pointer(vt))
        return converter_.get_string_handler().untyped_to_string(
          value_expr, converter_.get_location_from_decl(call_));
    }

    // A string literal argument folds to its length below.
    if (arg.contains("value") && arg["value"].is_string())
      arg_size = handle_str(arg);
    else
      // The argument has no statically stringifiable type. This happens for an
      // unannotated parameter, modelled as Any (void*): its dynamic type is
      // unknown, so str() cannot be folded. Fall back to a sound nondet string
      // rather than aborting conversion of the whole program — subsequent ops
      // see arbitrary content, which over-approximates str() of an unknown
      // value without wrongly concluding any specific result.
      return converter_.get_string_handler().build_nondet_string_fallback(
        converter_.get_location_from_decl(call_));
  }

  typet t = type_handler_.get_typet(func_name, arg_size);
  exprt expr;
  try
  {
    expr = converter_.get_expr(arg);
  }
  catch (const python_int_overflow_excp &)
  {
    // e.g. uint64(2**64 - 1): 2**64 alone overflows, retry against t's width.
    const std::optional<BigInt> folded = try_fold_constant_arith_json(arg);
    const type2tc kind = scalar_probe_type(t);
    if (
      !folded.has_value() || !is_bv_type(kind) ||
      !python_math::fits_in_width(
        *folded, kind->get_width(), is_signedbv_type(kind)))
      throw;
    return from_integer(*folded, t);
  }

  // For float(), emit a proper typecast instead of relabeling the type.
  // Simply changing expr.type() on an integer expression creates IR where
  // the type tag says float but the operation is bitvector arithmetic,
  // causing sort mismatches in the SMT encoder.
  // A call statement nested in that cast is never hoisted, and reaches the
  // solver as is (#10359).
  if (func_name == "float" && !is_floatbv_type(scalar_probe_type(expr.type())))
  {
    converter_.convert_function_call_to_side_effect(expr);
    return build_float_conversion(guard_none_to_float(expr), t);
  }

  if (func_name != "str")
    expr = retype_or_typecast(expr, t);

  return expr;
}

exprt function_call_expr::handle_int_literal_method() const
{
  if (
    !call_["args"].empty() ||
    (call_.contains("keywords") && !call_["keywords"].empty()))
    throw std::runtime_error(
      function_id_.get_function() + "() takes no arguments");

  long long v = 0;
  if (!json_utils::extract_constant_integer(
        call_["func"]["value"],
        converter_.get_current_func_name(),
        converter_.get_ast_json(),
        v))
    throw std::runtime_error(
      function_id_.get_function() +
      "() literal receiver is not a constant integer");
  const std::string &method = function_id_.get_function();

  long long result;
  if (method == "conjugate")
    result = v; // an int is its own complex conjugate
  else
  {
    // bit_length/bit_count operate on the magnitude (CPython ignores the sign).
    // Negate in the unsigned domain so LLONG_MIN does not overflow.
    unsigned long long mag = v < 0 ? 0ULL - static_cast<unsigned long long>(v)
                                   : static_cast<unsigned long long>(v);
    result = 0;
    if (method == "bit_length")
      for (; mag != 0; mag >>= 1)
        ++result;
    else // bit_count
      for (; mag != 0; mag >>= 1)
        result += static_cast<long long>(mag & 1ULL);
  }

  return from_integer(result, long_long_int_type());
}

exprt function_call_expr::handle_float_is_integer_literal() const
{
  if (
    !call_["args"].empty() ||
    (call_.contains("keywords") && !call_["keywords"].empty()))
    throw std::runtime_error("is_integer() takes no arguments");

  // Receiver is a constant float literal, or a unary +/- over one. Read the
  // operand value and apply the sign.
  const auto &obj = call_["func"]["value"];
  const nlohmann::json &lit = obj["_type"] == "UnaryOp" ? obj["operand"] : obj;
  double d = lit["value"].get<double>();
  if (
    obj["_type"] == "UnaryOp" && obj.contains("op") &&
    ((obj["op"].is_object() && obj["op"].value("_type", "") == "USub") ||
     (obj["op"].is_string() && obj["op"] == "USub")))
    d = -d;

  // CPython: float.is_integer() is True iff the value is finite and has no
  // fractional part (mirrors the float OM's `x == int(x)`).
  const bool is_int = std::isfinite(d) && d == std::trunc(d);
  return migrate_expr_back(is_int ? gen_true_expr() : gen_false_expr());
}

// Render a double as CPython's float.hex() does: sign, a leading hex digit,
// 13 hex mantissa digits (the 52-bit significand), and a binary exponent
// "p{sign}{n}". This mirrors CPython's float_hex() (Objects/floatobject.c)
// bit-for-bit rather than delegating to "%a": the C standard leaves the
// leading-digit normalisation of %a implementation-defined, and glibc keeps a
// subnormal's leading digit 0 with exponent -1022 while macOS/BSD libc
// renormalises to a leading 1 with a smaller exponent — so %a is not portable
// for subnormals (e.g. 5e-324). A float literal can never be inf/nan here:
// those overflow the AST-JSON parser before reaching this fold.
static std::string py_float_hex(double d)
{
  if (d == 0.0)
    return std::signbit(d) ? "-0x0.0p+0" : "0x0.0p+0";

  const bool neg = std::signbit(d);
  int e;
  double m = std::frexp(std::fabs(d), &e); // 0.5 <= m < 1, |d| = m * 2^e
  // Subnormals share the minimum exponent (-1022): keep a leading 0 digit
  // rather than renormalising to a leading 1.
  const int shift = 1 - std::max(-1021 - e, 0);
  m = std::ldexp(m, shift);
  e -= shift;
  const int lead = static_cast<int>(m); // 0 (subnormal) or 1 (normal)
  m -= lead;

  std::string mantissa;
  for (int i = 0; i < 13; ++i)
  {
    m *= 16.0;
    const int digit = static_cast<int>(m);
    mantissa += "0123456789abcdef"[digit];
    m -= digit;
  }

  char exponent[16];
  std::snprintf(exponent, sizeof(exponent), "p%+d", e);
  return std::string(neg ? "-0x" : "0x") + static_cast<char>('0' + lead) + '.' +
         mantissa + exponent;
}

exprt function_call_expr::handle_float_hex_literal() const
{
  if (
    !call_["args"].empty() ||
    (call_.contains("keywords") && !call_["keywords"].empty()))
    throw std::runtime_error("hex() takes no arguments");

  // Receiver is a constant float literal, or a unary +/- over one.
  const auto &obj = call_["func"]["value"];
  const nlohmann::json &lit = obj["_type"] == "UnaryOp" ? obj["operand"] : obj;
  double d = lit["value"].get<double>();
  if (
    obj["_type"] == "UnaryOp" && obj.contains("op") &&
    ((obj["op"].is_object() && obj["op"].value("_type", "") == "USub") ||
     (obj["op"].is_string() && obj["op"] == "USub")))
    d = -d;

  return converter_.get_string_builder().build_string_literal(py_float_hex(d));
}

exprt function_call_expr::handle_float_fromhex() const
{
  if (call_["args"].size() != 1)
    throw std::runtime_error("float.fromhex() takes exactly one argument");

  std::string s;
  if (!string_handler::extract_constant_string(call_["args"][0], converter_, s))
    throw std::runtime_error(
      "float.fromhex() is only supported on a constant string");

  // Strip leading/trailing ASCII whitespace, as CPython does.
  std::size_t b = 0;
  std::size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
    ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
    --e;
  const std::string t = s.substr(b, e - b);

  // Fold only the strict C99 hex-float form [sign]0x<hex>[.<hex>]p[sign]<dec>,
  // i.e. exactly what float.hex() emits. strtod parses that byte-identically to
  // CPython (verified over ~2000 doubles), so the round trip is exact. CPython
  // also accepts lenient spellings (hex digits without "0x", a missing "p",
  // "inf"/"nan") and raises OverflowError on overflow; those are left
  // unsupported rather than risk a wrong fold.
  static const std::regex hex_float(
    R"(^[+-]?0[xX](?:[0-9A-Fa-f]+\.?[0-9A-Fa-f]*|\.[0-9A-Fa-f]+)[pP][+-]?[0-9]+$)");
  if (!std::regex_match(t, hex_float))
    throw std::runtime_error(
      "float.fromhex() only supports the 0x...p... hexadecimal form");

  const host_rounding_mode rounding_guard(FE_TONEAREST);
  char *end = nullptr;
  const double d = std::strtod(t.c_str(), &end);
  if (end != t.c_str() + t.size() || !std::isfinite(d))
    throw std::runtime_error("float.fromhex() argument is out of range");

  return from_double(d, type_handler_.get_typet("float", 0));
}

exprt function_call_expr::handle_bytes_fromhex() const
{
  // bytes.fromhex("0102") == b"\x01\x02". Fold a constant hex string into a
  // byte array (the same representation as a bytes literal / the bytes()
  // constructor). CPython skips ASCII whitespace between byte pairs but
  // requires the two hex digits of a byte to be adjacent.
  if (call_["args"].size() != 1)
    throw std::runtime_error("bytes.fromhex() takes exactly one argument");

  std::string hexstr;
  if (!string_handler::extract_constant_string(
        call_["args"][0], converter_, hexstr))
    throw std::runtime_error(
      "bytes.fromhex() is only supported on a constant string");

  auto hexval = [](char c) -> int {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    return -1;
  };

  std::vector<uint8_t> bytes;
  const std::size_t n = hexstr.size();
  for (std::size_t i = 0; i < n;)
  {
    if (std::isspace(static_cast<unsigned char>(hexstr[i])))
    {
      ++i;
      continue;
    }
    const int hi = hexval(hexstr[i]);
    const int lo = (i + 1 < n) ? hexval(hexstr[i + 1]) : -1;
    if (hi < 0 || lo < 0)
      throw std::runtime_error(
        "ValueError: non-hexadecimal number found in fromhex() arg");
    bytes.push_back(static_cast<uint8_t>((hi << 4) | lo));
    i += 2;
  }

  // An empty byte array reuses the no-argument bytes() representation, which
  // the size-0 (variable-length) path handles correctly for len()/iteration.
  if (bytes.empty())
    return exprt("constant", type_handler_.get_typet("bytes", 0));
  return converter_.get_string_builder().build_raw_byte_array(bytes);
}

std::string function_call_expr::get_object_name() const
{
  const nlohmann::json &func_json =
    (call_.contains("func") && call_["func"].is_object())
      ? call_["func"]
      : nlohmann::json::object();
  if (!func_json.contains("value") || !func_json["value"].is_object())
    return std::string();
  const auto &subelement = func_json["value"];
  const std::string node_type = node_type_of(subelement);

  std::string obj_name;
  if (node_type == "Attribute")
  {
    /* For attribute chains, use the class name resolved by build_function_id()
     *
     * When we have self.f.foo(), the function ID builder has already determined
     * that f's type is Foo and stored it in function_id_. We reuse that result
     * rather than re-extracting "f" which would be incorrect.
     */
    if (!function_id_.get_class().empty())
    {
      std::string class_name = function_id_.get_class();
      obj_name =
        (class_name.starts_with("tag-")) ? class_name.substr(4) : class_name;
    }
    else
    {
      if (subelement.contains("attr") && subelement["attr"].is_string())
        obj_name = subelement["attr"].get<std::string>();
    }
  }
  else if (node_type == "Constant" || node_type == "BinOp")
    obj_name = function_id_.get_class();
  else if (node_type == "Call")
  {
    const bool has_name_callee =
      subelement.contains("func") && subelement["func"].is_object() &&
      node_type_of(subelement["func"]) == "Name" &&
      subelement["func"].contains("id") && subelement["func"]["id"].is_string();
    if (has_name_callee)
    {
      obj_name = subelement["func"]["id"].get<std::string>();
    }
    else
    {
      // Nested call receivers (e.g. u.encode(...).decode(...)) do not have
      // a func.id field in the inner Call AST node.
      obj_name = type_handler_.get_operand_type(subelement);
    }

    if (obj_name.empty())
      obj_name = function_id_.get_class();

    if (obj_name == "super")
      obj_name = "self";
  }
  else if (node_type == "Subscript")
  {
    // Method call on a subscript result, e.g. d["key"].method().
    // We intentionally leave obj_name empty: the subscript result is a
    // temporary value, not a named symbol, so resolving obj_name to the base
    // variable (e.g. 'd' from d["k"]) would cause method handlers to operate
    // on the wrong object.  For-loop uses of dict.items() are rewritten by the
    // preprocessor into a named temp before reaching here; a method on an item
    // of a list of instances dispatches on the class build_function_id found.
  }
  else
  {
    // Expect a plain Name node with an "id" field. Guard against
    // missing "id" to avoid nlohmann::json::type_error on unexpected node
    // shapes.
    if (subelement.contains("id") && subelement["id"].is_string())
      obj_name = subelement["id"].get<std::string>();
  }

  if (obj_name.empty())
    return obj_name;

  return json_utils::get_object_alias(converter_.ast(), obj_name);
}

/// Whether @p value builds a set: `set(...)`, `frozenset(...)`, a set display
/// or a set comprehension.
static bool builds_set(const nlohmann::json &value)
{
  const std::string kind = value.value("_type", "");
  if (kind == "Set" || kind == "SetComp")
    return true;
  return kind == "Call" && value["func"].value("_type", "") == "Name" &&
         (value["func"].value("id", "") == "set" ||
          value["func"].value("id", "") == "frozenset");
}

/// The def of the module-level function @p name, or null.
static const nlohmann::json *
module_function(const nlohmann::json &ast, const std::string &name)
{
  for (const auto &stmt : ast["body"])
    if (
      stmt.value("_type", "") == "FunctionDef" &&
      stmt.value("name", "") == name)
      return &stmt;
  return nullptr;
}

/// Collects the values of the `return` statements of @p body, without entering
/// nested defs or classes.
static void collect_returns(
  const nlohmann::json &body,
  std::vector<const nlohmann::json *> &returns,
  bool &bare)
{
  if (!body.is_array())
    return;
  for (const auto &stmt : body)
  {
    const std::string kind = stmt.value("_type", "");
    if (kind == "FunctionDef" || kind == "ClassDef" || kind == "Lambda")
      continue;
    if (kind == "Return")
    {
      if (stmt.contains("value") && stmt["value"].is_object())
        returns.push_back(&stmt["value"]);
      else
        bare = true;
    }
    for (const char *key : {"body", "orelse", "finalbody"})
      if (stmt.contains(key))
        collect_returns(stmt[key], returns, bare);
    if (stmt.contains("handlers"))
      for (const auto &handler : stmt["handlers"])
        collect_returns(handler["body"], returns, bare);
  }
}

/// Whether @p value, or the call it makes, yields a set: it builds one, or it
/// calls a module function that returns a set on every path.
static bool yields_set(const nlohmann::json &ast, const nlohmann::json &value)
{
  if (builds_set(value))
    return true;
  if (
    value.value("_type", "") != "Call" ||
    value["func"].value("_type", "") != "Name")
    return false;
  const nlohmann::json *callee =
    module_function(ast, value["func"].value("id", ""));
  if (!callee)
    return false;
  std::vector<const nlohmann::json *> returns;
  bool bare = false;
  collect_returns((*callee)["body"], returns, bare);
  if (bare || returns.empty())
    return false;
  return std::all_of(
    returns.begin(), returns.end(), [](const nlohmann::json *r) {
      return builds_set(*r);
    });
}

/// The enclosing def of an attribute store and the class around it.
struct store_scope
{
  const nlohmann::json *function = nullptr;
  std::string cls;
};

/// The index of parameter @p name among the parameters of @p function after
/// `self`, or -1.
static int
parameter_position(const nlohmann::json &function, const std::string &name)
{
  const auto &params = function["args"]["args"];
  for (size_t i = 1; i < params.size(); ++i)
    if (params[i].value("arg", "") == name)
      return static_cast<int>(i) - 1;
  return -1;
}

/// The argument a constructor call passes for the parameter at @p position
/// named @p name, or null.
static const nlohmann::json *constructor_argument(
  const nlohmann::json &call,
  int position,
  const std::string &name)
{
  if (call["args"].size() > static_cast<size_t>(position))
    return &call["args"][position];
  if (call.contains("keywords"))
    for (const auto &keyword : call["keywords"])
      if (keyword.value("arg", "") == name)
        return &keyword["value"];
  return nullptr;
}

/// Counts the calls of class @p cls, and those that pass a set for the
/// constructor parameter at @p position.
static void count_constructor_sets(
  const nlohmann::json &ast,
  const nlohmann::json &node,
  const std::string &cls,
  int position,
  const std::string &name,
  size_t &calls,
  size_t &set_calls)
{
  if (!node.is_structured())
    return;
  if (
    node.is_object() && node.value("_type", "") == "Call" &&
    node["func"].value("_type", "") == "Name" &&
    node["func"].value("id", "") == cls)
  {
    ++calls;
    const nlohmann::json *arg = constructor_argument(node, position, name);
    set_calls += arg != nullptr && yields_set(ast, *arg);
  }
  for (const auto &child : node)
    count_constructor_sets(ast, child, cls, position, name, calls, set_calls);
}

/// Whether @p value is a parameter of the constructor around the store that
/// every construction of the class, or its annotation, makes a set.
static bool is_set_parameter(
  const nlohmann::json &ast,
  const nlohmann::json &value,
  const store_scope &scope)
{
  if (
    value.value("_type", "") != "Name" || scope.function == nullptr ||
    scope.function->value("name", "") != "__init__" || scope.cls.empty())
    return false;
  const std::string name = value.value("id", "");
  const int position = parameter_position(*scope.function, name);
  if (
    position < 0 || json_utils::count_name_bindings(*scope.function, name) != 1)
    return false;
  const auto &param = (*scope.function)["args"]["args"][position + 1];
  if (
    type_utils::is_set_annotation(param.value("annotation", nlohmann::json())))
    return true;
  size_t calls = 0;
  size_t set_calls = 0;
  count_constructor_sets(
    ast, ast["body"], scope.cls, position, name, calls, set_calls);
  return calls > 0 && calls == set_calls;
}

/// Whether the value stored to an attribute is a set.
static bool stores_set(
  const nlohmann::json &ast,
  const nlohmann::json &value,
  const store_scope &scope)
{
  return yields_set(ast, value) || is_set_parameter(ast, value, scope);
}

/// The targets of an Assign or AnnAssign that has a value; empty otherwise.
static std::vector<const nlohmann::json *>
assignment_targets(const nlohmann::json &node)
{
  std::vector<const nlohmann::json *> targets;
  const std::string kind = node.value("_type", "");
  if (
    (kind != "Assign" && kind != "AnnAssign") || !node.contains("value") ||
    !node["value"].is_object())
    return targets;
  if (kind == "AnnAssign")
    targets.push_back(&node["target"]);
  else
    for (const auto &target : node["targets"])
      targets.push_back(&target);
  return targets;
}

/// A store other than a plain assignment: augmented, or a loop or `with`
/// target.
static bool is_other_store(const nlohmann::json &node, const std::string &attr)
{
  const std::string kind = node.value("_type", "");
  return (kind == "AugAssign" || kind == "For" || kind == "With") &&
         node.contains("target") && is_attribute_named(node["target"], attr);
}

/// The scope a child of @p node sits in.
static store_scope
inner_scope(const nlohmann::json &node, const store_scope &scope)
{
  store_scope inner = scope;
  const std::string kind = node.value("_type", "");
  if (kind == "ClassDef")
  {
    inner.cls = node.value("name", "");
    inner.function = nullptr;
  }
  else if (kind == "FunctionDef")
    inner.function = &node;
  return inner;
}

/// Counts the stores of an attribute named @p attr, and how many of them
/// store a set.
using store_test = bool (*)(
  const nlohmann::json &ast,
  const nlohmann::json &value,
  const store_scope &scope);

static void count_attribute_stores(
  const nlohmann::json &ast,
  const nlohmann::json &node,
  const std::string &attr,
  const store_scope &scope,
  store_test stores_kind,
  size_t &stores,
  size_t &kind_stores)
{
  if (node.is_array())
  {
    for (const auto &child : node)
      count_attribute_stores(
        ast, child, attr, scope, stores_kind, stores, kind_stores);
    return;
  }
  if (!node.is_object())
    return;
  for (const nlohmann::json *target : assignment_targets(node))
    if (is_attribute_named(*target, attr))
    {
      ++stores;
      kind_stores += stores_kind(ast, node["value"], scope);
    }
  stores += is_other_store(node, attr);
  const store_scope inner = inner_scope(node, scope);
  for (auto it = node.begin(); it != node.end(); ++it)
    if (it.value().is_structured())
      count_attribute_stores(
        ast, it.value(), attr, inner, stores_kind, stores, kind_stores);
}

/// Whether every store to an attribute named @p attr passes @p stores_kind, so
/// a value read from it is of that kind whichever instance holds it.
static bool attribute_only_stores(
  const nlohmann::json &ast,
  const std::string &attr,
  store_test stores_kind)
{
  size_t stores = 0;
  size_t kind_stores = 0;
  count_attribute_stores(
    ast, ast, attr, store_scope(), stores_kind, stores, kind_stores);
  return stores > 0 && stores == kind_stores;
}

static bool
attribute_only_stores_sets(const nlohmann::json &ast, const std::string &attr)
{
  return attribute_only_stores(ast, attr, stores_set);
}

const symbolt *
function_call_expr::get_object_list_symbol(std::string &display_name) const
{
  const auto &func_value = call_["func"]["value"];

  // Subscript case: e.g. nested[0].append(99) — resolve the inner list symbol
  // via the compile-time element-type registry rather than a plain name lookup.
  if (func_value["_type"] == "Subscript")
  {
    const auto &base_node = func_value["value"];
    const auto &slice_node = func_value["slice"];
    const typet list_type = converter_.get_type_handler().get_list_type();
    std::string base_name;

    // Lists are reference-typed (PyListObject *), so a method called through
    // a temp holding the element mutates the element itself.
    auto hold_in_temp = [&](const exprt &element) -> const symbolt * {
      if (!type_handler::is_list_type(element.type()))
        return nullptr;
      symbolt &tmp =
        converter_.create_tmp_symbol(call_, "$dict_list$", list_type, element);
      std::string idx_str = "(expr)";
      if (slice_node.contains("id"))
        idx_str = slice_node["id"].get<std::string>();
      else if (
        slice_node["_type"] == "Constant" &&
        slice_node["value"].is_number_integer())
        idx_str = std::to_string(slice_node["value"].get<size_t>());
      display_name = base_name + "[" + idx_str + "]";
      return &tmp;
    };

    // `self.cells[i].remove(v)`: no name to look the base up by (#8916).
    if (!base_node.contains("id"))
      return hold_in_temp(converter_.get_expr(func_value));

    base_name = json_utils::get_object_alias(
      converter_.ast(), base_node["id"].get<std::string>());

    symbol_id base_sym_id = converter_.create_symbol_id();
    base_sym_id.set_object(base_name);
    const symbolt *base_sym = converter_.find_symbol(base_sym_id.to_string());
    if (!base_sym)
      return nullptr;
    const std::string &base_id = base_sym->id.as_string();

    // Nested list (list-of-list) path: only meaningful when the base is itself
    // a list, since the registry keys list-of-list types.  For non-list bases
    // (e.g. dicts whose value is a list) we fall through to the get_expr
    // dispatch below, which can also resolve dict-subscript receivers.
    if (type_handler::is_list_type(base_sym->get_type()))
    {
      // The inner list is read at runtime: the symbol the registry recorded
      // for the element may since have been rebound, as the one created in a
      // comprehension or loop body is on every iteration (#9766), or may be
      // a user variable that must not be assigned the element.
      const exprt subscript_expr = converter_.get_expr(func_value);
      if (subscript_expr.is_symbol())
      {
        const symbolt *sym =
          converter_.find_symbol(subscript_expr.identifier().as_string());
        if (sym && type_handler::is_list_type(sym->get_type()))
        {
          std::string idx_str = "(expr)";
          if (slice_node.contains("id"))
            idx_str = slice_node["id"].get<std::string>();
          else if (
            slice_node["_type"] == "Constant" &&
            slice_node["value"].is_number_integer())
          {
            const size_t index = slice_node["value"].get<size_t>();
            idx_str = std::to_string(index);
            // Element types the method records on sym stay visible to
            // later reads of base[index].
            element_type_registry &registry =
              converter_.get_element_type_registry();
            if (!registry.element_id(base_id, index).empty())
              registry.replace(base_id, index, sym->id.as_string(), list_type);
          }
          display_name = base_name + "[" + idx_str + "]";
          return sym;
        }
      }
      // The element is read at runtime, as from a parameter whose inner
      // lists were never recorded (#8916).
      return hold_in_temp(subscript_expr);
    }

    // Dict subscript whose value is a list (e.g. d[k].append(v) where
    // d is a dict[K, list[V]] or a defaultdict(list)).  The dict-subscript
    // expression returns the stored PyListObject pointer; wrap it in a
    // temp symbol so list method handlers can treat it as a named list.
    // List mutations through the temp alias the dict slot because lists in
    // the Python model are reference-typed (PyListObject *).  Mirrors the
    // $attr_list$ / $call_list$ pattern below.
    return hold_in_temp(converter_.get_expr(func_value));
  }

  // Attribute case: e.g. obj.mutable_attr.append(1)
  // Resolve the attribute access via get_expr(), which already handles the
  // class-attribute fallback (instance attr not set → class-level symbol).
  if (func_value["_type"] == "Attribute")
  {
    const exprt attr_expr = converter_.get_expr(func_value);
    const typet list_type = converter_.get_type_handler().get_list_type();

    if (
      func_value.contains("value") && func_value["value"].contains("id") &&
      func_value.contains("attr"))
    {
      display_name = func_value["value"]["id"].get<std::string>() + "." +
                     func_value["attr"].get<std::string>();
    }

    if (attr_expr.is_symbol())
    {
      const symbolt *sym =
        converter_.find_symbol(attr_expr.identifier().as_string());
      if (sym && type_handler::is_list_type(sym->get_type()))
        return sym;
    }

    // Instance attribute: attr_expr is a member_exprt (struct field access) of
    // list pointer type. list_type is PyListObject*, so both the temp and the
    // struct member point to the same PyListObject. All list mutations through
    // the temp are visible via the original member (same pointer, same object).
    //
    // The temp symbol stores attr_expr as its value so that
    // materialize_list_symbol() can emit the declaration lazily — only in
    // handler methods, never inside discriminators (is_list_method_call, etc.).
    if (type_handler::is_list_type(attr_expr.type()))
    {
      symbolt &tmp = converter_.create_tmp_symbol(
        call_, "$attr_list$", list_type, attr_expr);
      tmp.is_set = attribute_only_stores_sets(
        converter_.ast(), func_value["attr"].get<std::string>());
      return &tmp;
    }

    return nullptr;
  }

  // Call case: e.g. a.setdefault(k, []).append(99)
  // receiver is a function call whose return value is a list pointer.
  // Materialize the call result into a $call_list$ temp symbol
  // so list method handlers can treat it as a named list.
  // The declaration of the temp is emitted lazily by materialize_list_symbol().
  if (func_value["_type"] == "Call")
  {
    const exprt call_expr = converter_.get_expr(func_value);
    const typet list_type = converter_.get_type_handler().get_list_type();
    if (type_handler::is_list_type(call_expr.type()))
    {
      symbolt &tmp = converter_.create_tmp_symbol(
        call_,
        "$call_list$",
        list_type,
        to_value_expr(call_expr, converter_.ns));
      display_name = "$call_list$";
      return &tmp;
    }
    return nullptr;
  }

  // Plain name case: e.g. mylist.append(99)
  display_name = get_object_name();
  symbol_id list_symbol_id = converter_.create_symbol_id();
  list_symbol_id.set_object(display_name);
  return converter_.find_symbol(list_symbol_id.to_string());
}

// Emit the IR declaration for an instance-attribute list temp symbol.
//
// get_object_list_symbol() creates a temp symbol (named "$attr_list$...") that
// holds the member_exprt of an instance attribute list as its value.  This is
// kept as a pure lookup so that discriminators (is_list_method_call, etc.) do
// not emit IR as a side-effect.  Each list method handler calls this function
// once, just after get_object_list_symbol(), to emit the actual code_declt that
// initialises the temp pointer from the struct member.
//
// For non-instance-attribute symbols (global lists, class-level lists) the
// function is a no-op.
void function_call_expr::materialize_list_symbol(const symbolt *sym) const
{
  if (!sym || sym->get_value().is_nil())
    return;
  // Only emit a declaration for temp symbols produced by
  // get_object_list_symbol() from non-named receivers.  These are identified
  // by the prefixes "$attr_list$", "$call_list$", and "$dict_list$".
  // Regular list symbols have a nil value and are declared elsewhere; this
  // guard prevents re-declaring them.
  const std::string &name = sym->name.as_string();
  if (
    !name.contains("$attr_list$") && !name.contains("$call_list$") &&
    !name.contains("$dict_list$"))
    return;
  code_declt decl(build_symbol(*sym));
  decl.location() = sym->location;
  exprt value = sym->get_value();
  // A call is a statement, not a value: as a declaration initialiser it
  // reaches the solver unconverted (#10817), so store its result instead.
  if (value.is_function_call())
  {
    value.op0() = build_symbol(*sym);
    converter_.current_block->copy_to_operands(decl);
    converter_.current_block->copy_to_operands(value);
    return;
  }
  decl.copy_to_operands(value);
  converter_.current_block->copy_to_operands(decl);
}

bool function_call_expr::is_min_max_call() const
{
  const std::string &func_name = function_id_.get_function();
  bool is_min_or_max = (func_name == "min" || func_name == "max");

  if (!is_min_or_max)
    return false;

  const auto &args = call_["args"];

  // Handle N >= 2 direct arguments: min(a, b), min(a, b, c), etc.
  if (args.size() >= 2)
    return true;

  // Handle single-argument case if it's a tuple. Only its type is read, so it
  // is probed: converting it would plant its calls a second time.
  if (args.size() == 1)
  {
    exprt arg = converter_.probe_expr(args[0]);
    return tuple_handler::is_tuple_type(converter_.ns.follow(arg.type()));
  }

  // Single argument that's not a tuple falls through to general handler (for
  // lists)
  return false;
}

exprt to_value_expr(const exprt &arg, const namespacet &ns)
{
  if (!arg.is_code() || !arg.is_function_call())
    return arg;

  side_effect_expr_function_callt func_call;
  func_call.function() = arg.op1();
  for (const auto &operand : to_code(arg).op2().operands())
    func_call.arguments().push_back(operand);

  const exprt &func_expr = arg.op1();
  if (func_expr.is_symbol())
  {
    const symbolt *sym = ns.lookup(to_symbol_expr(func_expr));
    if (sym)
      func_call.type() = to_code_type(sym->get_type()).return_type();
  }
  if (
    func_call.type().id().empty() || func_call.type().is_nil() ||
    func_call.type().id() == "empty")
    func_call.type() = arg.type();
  return func_call;
}

exprt function_call_expr::handle_list_insert() const
{
  const auto &args = call_["args"];

  if (args.size() != 2)
    throw std::runtime_error("insert() takes exactly two arguments");

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  exprt index_expr = converter_.get_expr(args[0]);
  exprt value_to_insert =
    decay_function_to_pointer(get_expr_without_lhs(args[1]));

  if (value_to_insert.is_constant())
  {
    symbolt &insert_value_symbol = converter_.create_tmp_symbol(
      call_, "insert_value", size_type(), gen_zero(size_type()));
    code_declt insert_value(build_symbol(insert_value_symbol));
    insert_value.copy_to_operands(value_to_insert);
    converter_.current_block->copy_to_operands(insert_value);
  }

  python_list list(converter_, nlohmann::json());
  value_to_insert = list.as_object_reference(call_, value_to_insert);
  // A position not known here, or counted from the end, keeps the entry last.
  BigInt position;
  if (to_integer(index_expr, position) || position.is_negative())
    position = SIZE_MAX;
  converter_.get_element_type_registry().insert(
    list_symbol->id.as_string(),
    position.to_uint64(),
    value_to_insert.identifier().as_string(),
    value_to_insert.type());
  list.note_added_element(*list_symbol, value_to_insert.type());

  return list.build_insert_list_call(
    *list_symbol, index_expr, call_, value_to_insert);
}

exprt function_call_expr::handle_list_clear() const
{
  std::string list_display_name;
  const symbolt *list_symbol = resolve_list_receiver_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  if (
    std::optional<exprt> error = converter_.raise_extra_arguments(
      call_, list_symbol->is_set ? "set" : "list", 0))
    return *error;

  // Find the list_clear C function
  const symbolt *clear_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_clear");
  assert(clear_func);

  // Build function call
  code_function_callt clear_call;
  clear_call.function() = build_symbol(*clear_func);
  clear_call.arguments().push_back(build_symbol(*list_symbol));
  clear_call.type() = empty_typet();
  clear_call.location() = converter_.get_location_from_decl(call_);

  return clear_call;
}

exprt function_call_expr::handle_list_pop() const
{
  const auto &args = call_["args"];

  // pop() can take 0 or 1 arguments (default pops last element)
  if (args.size() > 1)
    throw std::runtime_error("pop() takes at most 1 argument");

  const symbolt *list_symbol = nullptr;

  // Create temporary symbols from binary expressions (e.g., (x-y).pop()).
  if (
    call_["func"].contains("value") &&
    call_["func"]["value"].contains("_type") &&
    call_["func"]["value"]["_type"] == "BinOp")
  {
    exprt list_expr = converter_.get_expr(call_["func"]["value"]);
    if (list_expr.is_symbol())
    {
      list_symbol = converter_.symbol_table().find_symbol(
        to_symbol_expr(list_expr).get_identifier());
    }
  }

  if (!list_symbol)
  {
    std::string list_display_name;
    list_symbol = resolve_list_receiver_symbol(list_display_name);
    materialize_list_symbol(list_symbol);
    if (!list_symbol)
      throw std::runtime_error("List variable not found: " + list_display_name);
  }

  // set.pop() takes no index.
  if (list_symbol->is_set)
    if (
      std::optional<exprt> error =
        converter_.raise_extra_arguments(call_, "set", 0))
      return *error;

  // Determine the index (default is -1 for last element)
  exprt index_expr;
  if (args.empty())
  {
    // No argument: pop last element (index -1)
    index_expr = from_integer(-1, signedbv_typet(64));
  }
  else
  {
    // Use provided index
    index_expr = converter_.get_expr(args[0]);
  }

  // Delegate to python_list to build the pop operation
  python_list list_helper(converter_, call_);
  return list_helper.build_pop_list_call(*list_symbol, index_expr, call_);
}

exprt function_call_expr::handle_list_popleft() const
{
  // collections.deque.popleft(): remove and return the front element.
  // deque is modelled as a list, so this is pop(0).
  if (!call_["args"].empty())
    throw std::runtime_error("popleft() takes no arguments");

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);
  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  // pop(0) takes the front entry's type from the type map.
  python_list list_helper(converter_, call_);
  return list_helper.build_pop_list_call(
    *list_symbol, from_integer(0, signedbv_typet(64)), call_);
}

exprt function_call_expr::handle_list_appendleft() const
{
  // collections.deque.appendleft(x): prepend x. deque is modelled as a list,
  // so this is insert(0, x).
  const auto &args = call_["args"];
  if (args.size() != 1)
    throw std::runtime_error("appendleft() takes exactly one argument");

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);
  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  exprt index_expr = from_integer(0, signedbv_typet(64));
  exprt value_to_insert =
    decay_function_to_pointer(get_expr_without_lhs(args[0]));

  if (value_to_insert.is_constant())
  {
    symbolt &insert_value_symbol = converter_.create_tmp_symbol(
      call_, "insert_value", size_type(), gen_zero(size_type()));
    code_declt insert_value(build_symbol(insert_value_symbol));
    insert_value.copy_to_operands(value_to_insert);
    converter_.current_block->copy_to_operands(insert_value);
  }

  python_list list(converter_, nlohmann::json());
  value_to_insert = list.as_object_reference(call_, value_to_insert);
  converter_.get_element_type_registry().insert(
    list_symbol->id.as_string(),
    0,
    value_to_insert.identifier().as_string(),
    value_to_insert.type());
  list.note_added_element(*list_symbol, value_to_insert.type());

  return list.build_insert_list_call(
    *list_symbol, index_expr, call_, value_to_insert);
}

bool function_call_expr::is_tuple_method_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;

  const std::string &method_name = function_id_.get_function();
  if (method_name != "count" && method_name != "index")
    return false;

  const nlohmann::json &receiver_node = call_["func"]["value"];
  if (
    converter_.is_module_receiver(
      receiver_node.value("id", ""), receiver_node, call_))
    return false;

  exprt receiver = converter_.get_expr(receiver_node);
  return converter_.get_tuple_handler().is_tuple_type(receiver.type());
}

exprt function_call_expr::handle_tuple_method() const
{
  const std::string &method_name = function_id_.get_function();
  const auto &args = call_["args"];
  if (args.size() != 1)
    throw std::runtime_error(
      "tuple." + method_name + "() takes exactly one argument");

  exprt receiver = converter_.get_expr(call_["func"]["value"]);
  const struct_typet &tuple_type = to_struct_type(receiver.type());
  const auto &components = tuple_type.components();

  exprt elem = get_expr_without_lhs(args[0]);

  if (method_name == "count")
  {
    // sum(t.element_i == elem ? 1 : 0), built in IREP2 (V.3).
    const type2tc result_type = long_long_int_type2();
    expr2tc elem2;
    migrate_expr(elem, elem2);
    expr2tc total = gen_zero(result_type);
    for (const auto &comp : components)
    {
      const expr2tc member2 =
        build_member2(receiver, comp.get_name(), comp.type());
      expr2tc sel = if2tc(
        result_type,
        converter_.member_equal(member2, elem2),
        gen_one(result_type),
        gen_zero(result_type));
      total = add2tc(result_type, total, sel);
    }
    return migrate_expr_back(total);
  }

  // method_name == "index"
  // Return the smallest k for which t.element_k == elem; assert if absent.
  if (components.empty())
    throw std::runtime_error("tuple.index() on empty tuple");

  // Build "any matched" guard so we can assert the element is present (V.3).
  const type2tc result_type = long_long_int_type2();
  expr2tc elem2;
  migrate_expr(elem, elem2);
  expr2tc any_match = gen_false_expr();
  for (const auto &comp : components)
  {
    const expr2tc member2 =
      build_member2(receiver, comp.get_name(), comp.type());
    any_match = or2tc(any_match, converter_.member_equal(member2, elem2));
  }
  code_assertt found_assert(migrate_expr_back(any_match));
  found_assert.location() = converter_.get_location_from_decl(call_);
  found_assert.location().comment("ValueError: tuple.index(x): x not in tuple");
  converter_.add_instruction(found_assert);

  // Build chain right-to-left: result_(n-1) is index n-1, falling back to
  // earlier matches as we walk backwards. Net effect: leftmost match wins.
  size_t n = components.size();
  expr2tc result = from_integer(BigInt(n - 1), result_type);
  for (size_t k = n - 1; k-- > 0;)
  {
    const expr2tc member2 =
      build_member2(receiver, components[k].get_name(), components[k].type());
    result = if2tc(
      result_type,
      converter_.member_equal(member2, elem2),
      from_integer(BigInt(k), result_type),
      result);
  }
  return migrate_expr_back(result);
}

bool function_call_expr::is_dict_method_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;

  const std::string &method_name = function_id_.get_function();

  if (
    !python_dict_handler::is_value_returning_method(method_name) &&
    method_name != "update" && method_name != "clear")
    return false;

  // A receiver that resolves to a non-dict object (e.g. a class instance whose
  // own method shadows the same-named dict method, such as queue.Queue.get())
  // must defer to instance-method dispatch. Real dicts carry the
  // "__python_dict__" struct tag; class instances carry "tag-<Class>". An
  // unresolved or genuinely dict-typed receiver is left to the dict handler, so
  // existing dict dispatch is unchanged. Mirrors the list guard for pop below.
  if (
    receiver_is_non_dict_object() || receiver_class_defines_method(method_name))
    return false;

  // For "pop", which exists on both list and dict, treat as dict.pop() when
  // the receiver does not resolve to a list symbol.
  if (method_name == "pop")
  {
    std::string dummy;
    const symbolt *sym = get_object_list_symbol(dummy);
    return sym == nullptr || !type_handler::is_list_type(sym->get_type());
  }

  return true;
}

bool function_call_expr::receiver_is_non_dict_object() const
{
  const auto &recv = call_["func"]["value"];

  // An attribute receiver (`self.q.get()`) carries no name to resolve, but
  // build_function_id has already typed the chain, so reuse its answer. A
  // genuine dict attribute types as "__python_dict__" and still defers to the
  // dict handler.
  if (node_type_of(recv) == "Attribute")
  {
    std::string cls = function_id_.get_class();
    if (cls.starts_with("tag-"))
      cls = cls.substr(4);
    return !cls.empty() && cls != "__python_dict__";
  }

  // A list element (`ps[0].get()`) whose class build_function_id resolved is
  // an instance; any other subscript (`d["k"].get()`) stays with the dict
  // handler, since an unresolved receiver defaults to "str".
  if (node_type_of(recv) == "Subscript")
    return is_class(function_id_.get_class(), converter_.ast());

  // A constructor call as the receiver (`C().get()`) is a class instance, so
  // the class's own method must win over the same-named dict method. Without
  // this the dict handler claims the call and then fails looking `C` up as a
  // dict variable. Only the name collides -- `C().value()` never came here.
  if (node_type_of(recv) == "Call")
    return type_handler_.is_constructor_call(recv);

  if (recv["_type"] != "Name" || !recv.contains("id"))
    return false;

  // Resolve the receiver name in function then module scope. This mirrors
  // lookup_python_symbol but is kept warning-free: is_dict_method_call is a
  // discriminator, so a miss here must stay silent (a genuine dict whose
  // receiver does not resolve through these scopes still defers to the dict
  // handler below — the safe direction). The receiver lives in the file being
  // converted, not in the callee's: a model class such as Counter has its
  // methods in the model file (#10500).
  const std::string var_name = recv["id"].get<std::string>();
  const std::string &filename = converter_.python_file();
  const symbolt *sym = converter_.find_symbol(
    "py:" + filename + "@F@" + converter_.current_function_name() + "@" +
    var_name);
  if (!sym)
    sym = converter_.find_symbol("py:" + filename + "@" + var_name);
  if (!sym)
    return false;

  typet t = sym->get_type();
  if (t.is_pointer())
    t = t.subtype();
  if (t.id() == "symbol")
    t = converter_.ns.follow(t);

  // Only a positively-resolved non-dict struct defers to instance dispatch; an
  // unresolved or "__python_dict__"-tagged receiver stays with the dict
  // handler. list/set receivers also resolve to a (non-dict) struct here, but
  // their dict-overlapping methods (pop/copy/update) are claimed by the
  // list/set discriminators earlier in the dispatch table, so they never reach
  // this.
  return t.is_struct() && !python_dict_handler::is_dict_type(t);
}

exprt function_call_expr::handle_dict_method() const
{
  const std::string &method_name = function_id_.get_function();
  // The other methods count their arguments themselves.
  if (
    method_name == "get" || method_name == "setdefault" || method_name == "pop")
    if (
      std::optional<exprt> error =
        converter_.raise_extra_arguments(call_, "dict", 2))
      return *error;

  // Resolve the dict to a symbol.
  // Named receivers look up by name;
  // inline literals (e.g. `{"a":1}.get(...)`) have none,
  // so spill into a tmp first.
  exprt dict_expr;
  std::string dict_name = get_object_name();
  if (!dict_name.empty())
  {
    symbol_id dict_symbol_id = converter_.create_symbol_id();
    dict_symbol_id.set_object(dict_name);
    const symbolt *dict_symbol =
      converter_.find_symbol(dict_symbol_id.to_string());
    if (!dict_symbol)
      throw std::runtime_error("Dictionary variable not found: " + dict_name);
    dict_expr = build_symbol(*dict_symbol);
  }
  else
  {
    exprt literal = converter_.get_expr(call_["func"]["value"]);
    symbolt &tmp = converter_.create_tmp_symbol(
      call_, "$dict_lit$", literal.type(), exprt());
    converter_.add_instruction(code_declt(build_symbol(tmp)));
    converter_.add_instruction(code_assignt(build_symbol(tmp), literal));
    dict_expr = build_symbol(tmp);
  }

  if (method_name == "get")
    return converter_.get_dict_handler()->handle_dict_get(dict_expr, call_);

  if (method_name == "setdefault")
    return converter_.get_dict_handler()->handle_dict_setdefault(
      dict_expr, call_);

  if (method_name == "update")
    return converter_.get_dict_handler()->handle_dict_update(dict_expr, call_);

  if (method_name == "pop")
    return converter_.get_dict_handler()->handle_dict_pop(dict_expr, call_);

  if (method_name == "popitem")
    return converter_.get_dict_handler()->handle_dict_popitem(dict_expr, call_);

  if (method_name == "copy")
    return converter_.get_dict_handler()->handle_dict_copy(dict_expr, call_);

  if (method_name == "clear")
    return converter_.get_dict_handler()->handle_dict_clear(dict_expr, call_);

  throw std::runtime_error("Unsupported dict method: " + method_name);
}

bool function_call_expr::is_dict_class_method_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  const auto &value = call_["func"]["value"];
  if (!value.contains("_type") || value["_type"] != "Name")
    return false;
  if (value["id"] != "dict")
    return false;

  const std::string &method_name = function_id_.get_function();
  return method_name == "fromkeys";
}

exprt function_call_expr::handle_list_copy() const
{
  const auto &args = call_["args"];

  if (!args.empty())
    throw std::runtime_error("copy() takes no arguments");

  std::string list_display_name;
  const symbolt *list_symbol = resolve_list_receiver_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  python_list list_helper(converter_, call_);
  const exprt source = build_symbol(*list_symbol);
  const exprt copy = list_helper.build_shallow_copy_call(source, call_);
  if (
    type_handler::is_list_type(copy.type()) &&
    type_handler::is_list_type(source.type()))
    list_helper.build_mark_like_call(copy, source);
  // The copy of a set is a set, so a later s.add() on it is a set method.
  if (copy.is_symbol())
    if (
      symbolt *copied =
        converter_.symbol_table().find_symbol(copy.identifier().as_string()))
      copied->is_set = list_symbol->is_set;
  return copy;
}

exprt function_call_expr::handle_list_remove() const
{
  const auto &args = call_["args"];

  if (args.size() != 1)
    throw std::runtime_error("remove() takes exactly one argument");

  std::string list_display_name;
  const symbolt *list_symbol = resolve_list_receiver_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  exprt value_to_remove = get_expr_without_lhs(args[0]);

  python_list list_helper(converter_, call_);
  exprt result =
    list_helper.build_remove_list_call(*list_symbol, call_, value_to_remove);

  return result;
}

const symbolt *function_call_expr::resolve_list_receiver_symbol(
  std::string &display_name) const
{
  if (const symbolt *named = get_object_list_symbol(display_name))
    return named;

  const nlohmann::json &receiver = call_["func"]["value"];
  const std::string kind = receiver.value("_type", "");
  if (kind != "List" && kind != "Set")
    return nullptr;

  // Converting the literal emits its list_create/list_push instructions and
  // yields the temporary symbol that holds the list (a set is one too).
  display_name = "[" + kind + " literal]";
  const exprt list = converter_.get_expr(receiver);
  if (!list.is_symbol())
    return nullptr;

  return converter_.find_symbol(list.identifier().as_string());
}

std::optional<exprt> function_call_expr::fold_constant_list_query() const
{
  // A wholly literal `[...].count(x)` / `[...].index(x[, start[, end]])` folds
  // here so the result stays independent of --unwind: the list model searches
  // with a loop, and a truncated one silently mis-verifies. The evaluator
  // implements CPython's semantics, including index()'s start/end slicing and
  // numeric equality across bool/int/float. An absent element (index raises
  // ValueError) yields no value and falls through to the model, which lowers
  // the exception.
  //
  // Only a *literal* receiver folds: a named receiver may have been mutated
  // (append/insert/subscript store) or shadowed in an inner scope, neither of
  // which module-level constant seeding can see, so folding it would bake in
  // a stale value. The evaluator is likewise given an empty module so the
  // needle and start/end operands fold only when they are literals
  // themselves, never through seeded globals with the same blind spots.
  if (call_["func"]["value"].value("_type", "") != "List")
    return std::nullopt;

  static const nlohmann::json no_module;
  python_consteval evaluator(no_module);
  const auto folded = evaluator.try_eval_global_expr(call_);
  if (!folded || folded->kind != PyConstValue::INT)
    return std::nullopt;

  return from_integer(folded->int_val, long_long_int_type());
}

exprt function_call_expr::handle_list_count() const
{
  const auto &args = call_["args"];
  if (args.size() != 1)
    throw std::runtime_error("list.count() takes exactly one argument");

  if (std::optional<exprt> folded = fold_constant_list_query())
    return *folded;

  std::string list_display_name;
  const symbolt *list_symbol = resolve_list_receiver_symbol(list_display_name);
  materialize_list_symbol(list_symbol);
  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  exprt value = get_expr_without_lhs(args[0]);
  python_list list_helper(converter_, call_);
  return list_helper.build_count_list_call(*list_symbol, call_, value);
}

exprt function_call_expr::handle_list_index() const
{
  const auto &args = call_["args"];
  if (args.empty() || args.size() > 3)
    throw std::runtime_error("list.index() takes one to three arguments");

  if (std::optional<exprt> folded = fold_constant_list_query())
    return *folded;

  std::string list_display_name;
  const symbolt *list_symbol = resolve_list_receiver_symbol(list_display_name);
  materialize_list_symbol(list_symbol);
  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  exprt value = get_expr_without_lhs(args[0]);
  python_list list_helper(converter_, call_);

  if (args.size() == 1)
    return list_helper.build_index_list_call(*list_symbol, call_, value);

  // list.index(x, start[, end]) searches the slice l[start:end]. A missing end
  // means "to the end of the list" — pass a large sentinel the model clamps to
  // the list size. start/end normalization (negatives, clamping) lives in the
  // model.
  exprt start = converter_.get_expr(args[1]);
  exprt end =
    args.size() == 3
      ? converter_.get_expr(args[2])
      : from_integer(BigInt(std::numeric_limits<int32_t>::max()), int_type());
  return list_helper.build_index_range_list_call(
    *list_symbol, call_, value, start, end);
}

bool function_call_expr::refuse_skipped_ordering(const typet &t) const
{
  // A tuple orders by its items.
  const typet &followed = converter_.ns.follow(t);
  if (tuple_handler::is_tuple_type(followed))
  {
    const auto &items = to_struct_type(followed).components();
    return std::any_of(items.begin(), items.end(), [this](const auto &item) {
      return refuse_skipped_ordering(item.type());
    });
  }

  const std::string &name = function_id_.get_function();
  return (name == "sorted" || name == "sort" || name == "min" ||
          name == "max") &&
         converter_.refuse_skipped_dunder(
           t,
           {"__lt__", "__gt__"},
           name == "sort" ? "list.sort()" : name + "()",
           converter_.get_location_from_decl(call_));
}

bool function_call_expr::refuse_skipped_ordering(
  const std::string &list_id) const
{
  const auto *recorded = converter_.get_element_type_registry().find(list_id);
  if (recorded)
    for (const auto &entry : *recorded)
      if (refuse_skipped_ordering(entry.second))
        return true;
  return false;
}

void function_call_expr::raise_on_unordered_items(
  const std::string &list_id) const
{
  static const std::set<std::string> ordering = {
    "sorted", "sort", "min", "max"};
  const std::string &function = function_id_.get_function();
  const auto *recorded = converter_.get_element_type_registry().find(list_id);
  const symbolt *list = converter_.find_symbol(list_id);
  if (
    !ordering.count(function) || !recorded || recorded->empty() || !list ||
    !type_handler::is_list_type(list->get_type()) ||
    !converter_.can_emit_runtime_guard())
    return;

  for (const auto &keyword : call_.value("keywords", nlohmann::json::array()))
    if (keyword["arg"] == "key")
      return;
  for (const auto &entry : *recorded)
    if (!converter_.is_unordered_instance(entry.second))
      return;

  const std::string name =
    "'" + type_handler_.get_python_type_name(recorded->front().second) + "'";
  converter_.emit_guarded_raise(
    build_greater_than(
      build_deref_member(build_symbol(*list), "size", size_type()),
      from_integer(1, size_type())),
    "TypeError",
    std::string(function == "max" ? "'>'" : "'<'") +
      " not supported between instances of " + name + " and " + name,
    converter_.get_location_from_decl(call_));
}

std::optional<typet>
function_call_expr::sorted_tuple_type(const std::string &list_id) const
{
  const auto *recorded = converter_.get_element_type_registry().find(list_id);
  if (!recorded || recorded->empty())
    return std::nullopt;
  const typet first = converter_.ns.follow(recorded->front().second);
  bool holds_tuple = false;
  bool differ = false;
  for (const auto &entry : *recorded)
  {
    const typet type = converter_.ns.follow(entry.second);
    holds_tuple |= tuple_handler::is_tuple_type(type);
    differ |= type != first;
  }
  if (!holds_tuple)
    return std::nullopt;
  // Element reads are typed by position, and which element lands at a
  // position depends on the values.
  if (differ)
    throw std::runtime_error(
      "Unsupported: " + function_id_.get_function() +
      "() over a list of tuples of different types");
  return first;
}

code_function_callt function_call_expr::tuple_sort_call(
  const typet &tuple_type,
  const exprt &list,
  const exprt &reverse) const
{
  // The model reads item k at byte 8 * k, as a double where bit k of the mask
  // is set and as an int64 otherwise.
  const auto &items =
    to_struct_type(converter_.ns.follow(tuple_type)).components();
  uint64_t float_items = 0;
  for (size_t k = 0; k < items.size(); ++k)
  {
    const type2tc item = migrate_type(items[k].type());
    const bool is_float = is_floatbv_type(item) && item->get_width() == 64;
    if (
      k >= 64 ||
      !(is_float || (is_signedbv_type(item) && item->get_width() == 64)))
      throw std::runtime_error(
        "Unsupported: " + function_id_.get_function() +
        "() over tuples holding an item that is not an int or a float");
    float_items |= uint64_t(is_float) << k;
  }

  const symbolt *sort_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_sort_tuples");
  if (!sort_func)
    throw std::runtime_error(
      "__ESBMC_list_sort_tuples function not found in symbol table");

  code_function_callt sort_call;
  sort_call.function() = build_symbol(*sort_func);
  sort_call.arguments().push_back(list);
  sort_call.arguments().push_back(from_integer(items.size(), size_type()));
  sort_call.arguments().push_back(
    from_integer(BigInt(float_items), unsignedbv_typet(64)));
  sort_call.arguments().push_back(reverse);
  sort_call.type() = empty_typet();
  sort_call.location() = converter_.get_location_from_decl(call_);
  return sort_call;
}

exprt function_call_expr::end_of_sorted_list(
  const exprt &sorted,
  const typet &elem_type) const
{
  // Nothing is recorded for the elements of a list that a call returns.
  element_type_registry &types = converter_.get_element_type_registry();
  const std::string id = sorted.identifier().as_string();
  if (tuple_handler::is_tuple_type(elem_type) && !types.find(id))
    types.assign(id, elem_type);

  // What sorted(x)[0] and sorted(x)[-1] read.
  const auto node = [this](const char *type) {
    nlohmann::json n = {{"_type", type}};
    for (const char *key :
         {"lineno", "col_offset", "end_lineno", "end_col_offset"})
      if (call_.contains(key))
        n[key] = call_[key];
    return n;
  };
  const bool is_max = function_id_.get_function() == "max";
  nlohmann::json position = node("Constant");
  position["value"] = is_max ? 1 : 0;
  if (is_max)
  {
    nlohmann::json negated = node("UnaryOp");
    negated["op"] = {{"_type", "USub"}};
    negated["operand"] = position;
    position = negated;
  }
  nlohmann::json read = node("Subscript");
  read["value"] = call_;
  read["slice"] = position;
  read["ctx"] = {{"_type", "Load"}};
  return python_list(converter_, read).index(sorted, position);
}

void function_call_expr::raise_on_empty_list(const exprt &list) const
{
  codet raise("expression");
  raise.operands().push_back(
    converter_.get_exception_handler().gen_exception_raise(
      "ValueError",
      function_id_.get_function() + "() arg is an empty sequence"));
  code_ifthenelset guard;
  guard.cond() = build_equal(
    build_deref_member(list, "size", size_type()), gen_zero(size_type()));
  guard.then_case() = std::move(raise);
  guard.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(guard);
}

static bool is_min_or_max(const std::string &function)
{
  return function == "min" || function == "max";
}

bool function_call_expr::may_reorder_by_copy(const typet &elem_type) const
{
  // The models read an int, float or str element; a list of other elements,
  // such as tuples, is copied as it is and reordered.
  if (
    elem_type.is_nil() ||
    type_utils::is_number_type(scalar_probe_type(elem_type)) ||
    type_utils::is_string_type(elem_type))
    return false;
  const std::string &func_name = function_id_.get_function();
  if (is_min_or_max(func_name))
    return call_.value("keywords", nlohmann::json::array()).empty();
  return func_name == "reversed" || func_name == "sorted";
}

std::optional<exprt> function_call_expr::reorder_by_copy(
  const exprt &list_arg,
  const typet &elem_type,
  bool ordering_refused) const
{
  if (!may_reorder_by_copy(elem_type))
    return std::nullopt;

  if (function_id_.get_function() == "reversed")
    return python_list(converter_, call_)
      .build_shallow_copy_call(list_arg, call_, "__ESBMC_list_reversed");

  const typet tuple_type = converter_.ns.follow(elem_type);
  int inner_flag = 0;
  size_t float_type_id = 0;
  const bool lists = list_arg.is_symbol() &&
                     converter_.get_element_type_registry().nested_type_flags(
                       list_arg.identifier().as_string(),
                       converter_.get_type_handler(),
                       inner_flag,
                       float_type_id);
  if (ordering_refused || (!lists && !tuple_handler::is_tuple_type(tuple_type)))
    return std::nullopt;

  exprt reverse = false_exprt();
  for (const auto &kw : call_.value("keywords", nlohmann::json::array()))
    if (kw.value("arg", "") == "reverse")
    {
      reverse = converter_.get_expr(kw["value"]);
      if (!is_bool_type(scalar_probe_type(reverse.type())))
        reverse = typecast_exprt(reverse, bool_typet());
    }

  const exprt copy =
    python_list(converter_, call_).build_shallow_copy_call(list_arg, call_);
  const bool extremum = is_min_or_max(function_id_.get_function());
  if (extremum)
    raise_on_empty_list(copy);
  if (lists)
    converter_.add_instruction(
      list_sort_code(copy, 4 + inner_flag, float_type_id, reverse));
  else
    converter_.add_instruction(tuple_sort_call(tuple_type, copy, reverse));
  return extremum ? end_of_sorted_list(copy, tuple_type) : copy;
}

exprt function_call_expr::handle_list_sort() const
{
  const auto &args = call_["args"];
  if (!args.empty())
    throw std::runtime_error(
      "sort() positional arguments are not supported; "
      "use sort() with no arguments");

  // sort() supports a `reverse=` keyword. `key=` is not handled yet; reject
  // explicitly rather than dropping it silently.
  exprt reverse = false_exprt();
  if (call_.contains("keywords"))
  {
    for (const auto &kw : call_["keywords"])
    {
      const std::string name = kw.value("arg", "");
      if (name == "reverse")
      {
        reverse = converter_.get_expr(kw["value"]);
        if (!is_bool_type(scalar_probe_type(reverse.type())))
          reverse = typecast_exprt(reverse, bool_typet());
      }
      else
        throw std::runtime_error(
          "sort() keyword argument '" + name +
          "' is not supported (only reverse=)");
    }
  }

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  const std::string &list_id = list_symbol->id.as_string();
  raise_on_unordered_items(list_id);
  // After a refusal of the elements' ordering, the call is lowered as before.
  if (!refuse_skipped_ordering(list_id))
    if (const std::optional<typet> tuple_type = sorted_tuple_type(list_id))
      return tuple_sort_call(*tuple_type, build_symbol(*list_symbol), reverse);

  // ── Determine type_flag and float_type_id ─────────────────────────────────
  //
  // type_flag:
  //   0 = all-integer          → int64_t comparison    (SMT-fast, no FP)
  //   1 = all-float            → *(double*) bit-read
  //   2 = string/lexicographic → memcmp
  //   3 = mixed int + float    → per-element dispatch via float_type_id

  int type_flag = 0;
  size_t float_type_id = 0;
  const element_type_registry &registry =
    converter_.get_element_type_registry();
  if (
    registry.nested_type_flags(
      list_id, converter_.get_type_handler(), type_flag, float_type_id))
    type_flag += 4;
  else
  {
    registry.type_flags(
      list_id, converter_.get_type_handler(), type_flag, float_type_id);
    // Element reads are typed by position, and the positions of the int and
    // float elements after the sort depend on their values.
    if (type_flag == 3)
      throw std::runtime_error(
        "Unsupported: sort() over a list mixing int and float");
  }
  return list_sort_code(
    build_symbol(*list_symbol), type_flag, float_type_id, reverse);
}

codet function_call_expr::list_sort_code(
  const exprt &list,
  int type_flag,
  size_t float_type_id,
  const exprt &reverse) const
{
  // ── Locate the C model function ────────────────────────────────────────────
  const symbolt *sort_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_sort");
  if (!sort_func)
    throw std::runtime_error(
      "__ESBMC_list_sort function not found in symbol table");

  // ── Emit the call: __ESBMC_list_sort(list, type_flag, float_type_id) ──────
  code_function_callt sort_call;
  sort_call.function() = build_symbol(*sort_func);
  sort_call.arguments().push_back(list);
  sort_call.arguments().push_back(from_integer(type_flag, int_type()));
  sort_call.arguments().push_back(
    from_integer(float_type_id, unsignedbv_typet(config.ansi_c.address_width)));
  sort_call.type() = empty_typet();
  sort_call.location() = converter_.get_location_from_decl(call_);

  // For reverse=True, reverse, sort ascending and reverse back, as sorted()
  // does: the sort is stable, so equal elements keep their order.
  if (reverse.is_false())
    return sort_call;

  const symbolt *reverse_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_reverse");
  if (!reverse_func)
    throw std::runtime_error(
      "__ESBMC_list_reverse function not found in symbol table");

  code_function_callt reverse_call;
  reverse_call.function() = build_symbol(*reverse_func);
  reverse_call.arguments().push_back(list);
  reverse_call.type() = empty_typet();
  reverse_call.location() = converter_.get_location_from_decl(call_);

  code_blockt block;
  if (reverse.is_true())
  {
    block.copy_to_operands(reverse_call, sort_call, reverse_call);
    return block;
  }

  // reverse= is tested twice, so it is evaluated once into a temporary.
  const symbolt &flag =
    converter_.create_tmp_symbol(call_, "$reverse$", bool_typet(), exprt());
  code_declt decl(symbol_expr(flag));
  decl.location() = reverse_call.location();
  code_assignt assign(symbol_expr(flag), reverse);
  assign.location() = reverse_call.location();
  code_ifthenelset reverse_if;
  reverse_if.cond() = symbol_expr(flag);
  reverse_if.then_case() = std::move(reverse_call);
  block.copy_to_operands(decl, assign, reverse_if);
  block.copy_to_operands(sort_call, reverse_if);
  return block;
}

exprt function_call_expr::handle_list_reverse() const
{
  const auto &args = call_["args"];

  if (!args.empty())
    throw std::runtime_error("reverse() takes no arguments");

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  // Locate the C model function __ESBMC_list_reverse
  const symbolt *reverse_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_reverse");
  assert(reverse_func);

  // Emit: __ESBMC_list_reverse(list)
  code_function_callt reverse_call;
  reverse_call.function() = build_symbol(*reverse_func);
  reverse_call.arguments().push_back(build_symbol(*list_symbol));
  reverse_call.type() = empty_typet();
  reverse_call.location() = converter_.get_location_from_decl(call_);

  // Reverse the compile-time type-info vector to mirror the runtime
  // reordering, so that subsequent index-based type lookups remain valid.
  converter_.get_element_type_registry().reverse(list_symbol->id.as_string());

  return reverse_call;
}

/// Whether @p value builds a list: a display, a comprehension or `list(...)`.
static bool builds_list(const nlohmann::json &value)
{
  const std::string kind = value.value("_type", "");
  if (kind == "List" || kind == "ListComp")
    return true;
  return kind == "Call" && value["func"].value("_type", "") == "Name" &&
         value["func"].value("id", "") == "list";
}

static bool is_list_annotation(const nlohmann::json &annotation)
{
  if (!annotation.is_object())
    return false;
  const nlohmann::json &base = annotation.value("_type", "") == "Subscript"
                                 ? annotation["value"]
                                 : annotation;
  const std::string name = base.value("id", "");
  return name == "list" || name == "List";
}

/// Whether @p value is a constructor parameter annotated as a list. An
/// unannotated one gets its annotation from the calls, which the annotation
/// pass fills in only when they agree.
static bool
is_list_parameter(const nlohmann::json &value, const store_scope &scope)
{
  if (
    value.value("_type", "") != "Name" || scope.function == nullptr ||
    scope.function->value("name", "") != "__init__" || scope.cls.empty())
    return false;
  const std::string name = value.value("id", "");
  const int position = parameter_position(*scope.function, name);
  return position >= 0 &&
         json_utils::count_name_bindings(*scope.function, name) == 1 &&
         is_list_annotation(
           (*scope.function)["args"]["args"][position + 1].value(
             "annotation", nlohmann::json()));
}

static bool stores_list(
  const nlohmann::json &,
  const nlohmann::json &value,
  const store_scope &scope)
{
  return builds_list(value) || is_list_parameter(value, scope);
}

bool function_call_expr::is_unknown_method_on_list_attribute() const
{
  const auto &func = call_["func"];
  if (
    func["_type"] != "Attribute" ||
    func["value"].value("_type", "") != "Attribute" ||
    type_utils::is_list_method(function_id_.get_function()))
    return false;
  // The AST test comes first: reading the receiver can emit code or fail for
  // an attribute of a module or an unknown object.
  return attribute_only_stores(
           converter_.ast(), func["value"].value("attr", ""), stores_list) &&
         type_handler::is_list_type(converter_.get_expr(func["value"]).type());
}

exprt function_call_expr::raise_has_no_method(const std::string &type) const
{
  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "AttributeError",
    "'" + type + "' object has no attribute '" + function_id_.get_function() +
      "'");
  raise.location() = converter_.get_location_from_decl(call_);
  return raise;
}

std::string function_call_expr::display_missing_method_type() const
{
  // The methods of a tuple, dict and set, as CPython 3.12 defines them.
  static const std::map<std::string, std::set<std::string>> methods = {
    {"tuple", {"count", "index"}},
    {"dict",
     {"clear",
      "copy",
      "fromkeys",
      "get",
      "items",
      "keys",
      "pop",
      "popitem",
      "setdefault",
      "update",
      "values"}},
    {"set",
     {"add",
      "clear",
      "copy",
      "difference",
      "difference_update",
      "discard",
      "intersection",
      "intersection_update",
      "isdisjoint",
      "issubset",
      "issuperset",
      "pop",
      "remove",
      "symmetric_difference",
      "symmetric_difference_update",
      "union",
      "update"}}};
  const auto &func = call_["func"];
  if (func["_type"] != "Attribute")
    return "";
  // A display's node type names its type: List, Tuple, Dict or Set.
  std::string type = func["value"].value("_type", "");
  std::transform(type.begin(), type.end(), type.begin(), ::tolower);
  const std::string &name = function_id_.get_function();
  if (type == "list")
    return type_utils::is_list_method(name) ? "" : type;
  const auto display = methods.find(type);
  if (
    display == methods.end() || name.starts_with("__") ||
    display->second.contains(name))
    return "";
  return type;
}

bool function_call_expr::is_set_method_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;

  static const std::set<std::string> set_methods = {
    "add",
    "discard",
    "issubset",
    "issuperset",
    "isdisjoint",
    "update",
    "symmetric_difference",
    "union",
    "intersection",
    "difference"};
  static const std::set<std::string> in_place_methods = {
    "difference_update", "intersection_update", "symmetric_difference_update"};
  const bool in_place = in_place_methods.contains(function_id_.get_function());
  if (!in_place && !set_methods.contains(function_id_.get_function()))
    return false;

  // set()/frozenset() constructor receivers (e.g. set(x).issuperset(y)) are
  // sets by construction. Decide from the AST: resolving a Call receiver
  // through get_object_list_symbol() would emit the set-construction IR as a
  // side-effect, and discriminators must stay pure.
  const auto &func_value = call_["func"]["value"];
  if (func_value["_type"] == "Set")
    return true;
  if (func_value["_type"] == "Call")
    return func_value["func"].contains("id") &&
           (func_value["func"]["id"] == "set" ||
            func_value["func"]["id"] == "frozenset");

  std::string dummy;
  const symbolt *sym = get_object_list_symbol(dummy);
  // A frozenset has no method that changes it, so the call raises.
  return sym != nullptr && sym->is_set &&
         !(in_place &&
           python_set(converter_, call_).is_declared_frozenset(func_value));
}

exprt function_call_expr::handle_set_method() const
{
  const std::string &method_name = function_id_.get_function();
  const auto &args = call_["args"];

  // union / intersection / difference are variadic in CPython:
  // s.union(*others). symmetric_difference and the relation/mutation methods
  // remain exactly-one-argument.
  const bool is_variadic_set_op = method_name == "union" ||
                                  method_name == "intersection" ||
                                  method_name == "difference";

  if (args.size() != 1 && !is_variadic_set_op)
    throw std::runtime_error(method_name + "() takes exactly one argument");

  // set(<iterable>).issubset/issuperset/isdisjoint(y): set() here only
  // deduplicates, which cannot change a subset/superset/disjoint verdict. Use
  // the iterable directly and skip materializing the set — a guard like
  // `set(xs).issuperset(...)` inside a loop would otherwise rebuild the set
  // (one push plus one containment scan per element) on every iteration
  // (#4805).
  static const std::set<std::string> relation_methods = {
    "issubset", "issuperset", "isdisjoint"};
  if (relation_methods.contains(method_name))
  {
    const auto &receiver = call_["func"]["value"];
    const bool is_set_literal = receiver["_type"] == "Set";
    const std::string ctor =
      receiver["_type"] == "Call" ? receiver["func"].value("id", "") : "";
    if (
      is_set_literal ||
      ((ctor == "set" || ctor == "frozenset") && receiver["args"].size() == 1))
    {
      exprt iterable =
        converter_.get_expr(is_set_literal ? receiver : receiver["args"][0]);
      if (type_handler::is_list_type(iterable.type()))
      {
        python_set set_helper(converter_, call_);
        exprt other = set_helper.iterable_argument(args[0]);
        return set_helper.build_set_relation_call(
          iterable, other, call_, method_name);
      }
    }
  }

  std::string set_display_name;
  const symbolt *set_symbol = resolve_list_receiver_symbol(set_display_name);
  materialize_list_symbol(set_symbol);
  if (!set_symbol)
    throw std::runtime_error("Set variable not found: " + set_display_name);

  // add/discard take a single element value.
  if (method_name == "add" || method_name == "discard")
  {
    exprt elem = get_expr_without_lhs(args[0]);
    converter_.raise_if_unhashable(args[0]);
    python_list helper(converter_, call_);
    return helper.build_set_membership_call(
      *set_symbol, call_, elem, method_name);
  }

  python_set set_helper(converter_, call_);

  // Variadic union/intersection/difference: fold left over the arguments
  // (s.union(a, b) == s.union(a).union(b)); the zero-argument form returns a
  // copy of the set. Each step's result is a fresh set symbol to feed the next.
  if (is_variadic_set_op)
  {
    if (args.empty())
      return set_helper.build_set_copy(*set_symbol, call_);

    const symbolt *cur = set_symbol;
    exprt result;
    for (const auto &arg : args)
    {
      exprt other = set_helper.iterable_argument(arg);
      result =
        set_helper.build_set_method_call(*cur, other, call_, method_name);
      const symbolt *next =
        converter_.find_symbol(result.identifier().as_string());
      if (!next)
        return result; // last step; nothing further to chain from
      cur = next;
    }
    return result;
  }

  // issubset / issuperset / isdisjoint / update / symmetric_difference take
  // another set/iterable.
  exprt other = set_helper.iterable_argument(args[0]);
  return set_helper.build_set_method_call(
    *set_symbol, other, call_, method_name);
}

// True when the receiver is a Name resolving to a tracked numpy view
// (a copied row/column/diagonal, a transpose, or a reshape) rather than a
// genuine list/other object. Split out of is_list_method_call() to keep
// that already-large function's own decision count down.
bool function_call_expr::receiver_is_tracked_numpy_view(
  const std::string &recv_type) const
{
  if (recv_type != "Name")
    return false;

  const std::string root_id = converter_.resolve_name_symbol_id(
    call_["func"]["value"]["id"].get<std::string>());
  return !root_id.empty() &&
         (converter_.is_tracked_numpy_view_id(root_id) ||
          converter_.numpy_pointer_view_info_.contains(root_id));
}

// pop()/copy()/clear() are each shared between list and dict; disambiguate
// by treating a BinOp receiver (dicts have no arithmetic operators) or one
// resolving to a list-typed symbol as the list method, anything else as not
// (falling through to handle_dict_method()). Split out of
// is_list_method_call() -- shared by its three near-identical call sites --
// to keep that function's own decision count down.
bool function_call_expr::receiver_is_binop_or_list_symbol() const
{
  // A list or set display is list-like too: a dict display is a Dict node.
  const std::string kind = call_["func"]["value"].value("_type", "");
  if (kind == "BinOp" || kind == "List" || kind == "Set")
    return true;

  std::string dummy;
  const symbolt *sym = get_object_list_symbol(dummy);
  return sym != nullptr && type_handler::is_list_type(sym->get_type());
}

const symbolt *
function_call_expr::find_callee_symbol(const std::string &func_symbol_id)
{
  if (function_type_ != FunctionType::InstanceMethod)
  {
    const symbolt *symbol = cached_find_symbol(func_symbol_id);
    const bool module_global = symbol && !symbol->is_type &&
                               !is_code_type(migrate_symbol_type(*symbol)) &&
                               call_["func"]["_type"] == "Attribute";
    return module_global ? converter_.module_alias_target(*symbol) : symbol;
  }
  if (function_id_.get_class().empty())
    return nullptr;
  // find_symbol falls back to a module global of the method's name, which is
  // not the method; an inherited one is then found in the bases (#9817).
  const symbolt *symbol = cached_find_symbol(func_symbol_id);
  return symbol && is_code_type(migrate_symbol_type(*symbol)) ? symbol
                                                              : nullptr;
}

bool function_call_expr::receiver_class_defines_method(
  const std::string &method_name) const
{
  std::string cls = function_id_.get_class();
  if (cls.starts_with("tag-"))
    cls = cls.substr(4);
  return converter_.class_defines_method(cls, method_name);
}

/// `s.sum(x)` where the class of s defines sum, or `sum(x)` after
/// `from other import sum`: the builtin of that name must not claim the call.
bool function_call_expr::names_user_function() const
{
  return receiver_class_defines_method(function_id_.get_function()) ||
         converter_.find_imported_symbol(function_id_.to_string()) != nullptr;
}

/// `b.set()` or `b.print()` where b's class defines the method, or `float(x)`
/// in a module that defines `float`: the builtin of that name must not claim
/// the call. A model's calls keep the builtin.
bool function_call_expr::is_user_def_named_like_builtin() const
{
  const std::string &name = function_id_.get_function();
  if (call_["func"]["_type"] == "Attribute")
    return receiver_class_defines_method(name);
  if (
    !type_utils::is_builtin_type(name) && !type_utils::is_consensus_type(name))
    return false;
  return function_id_.get_filename() == converter_.python_file() &&
         !try_find_function(converter_.ast()["body"], name).empty();
}

bool function_call_expr::receiver_is_literal() const
{
  static const std::unordered_set<std::string> literal_kinds = {
    "Constant",
    "List",
    "Tuple",
    "Set",
    "Dict",
    "JoinedStr",
    "ListComp",
    "SetComp",
    "DictComp"};
  return literal_kinds.contains(call_["func"]["value"].value("_type", ""));
}

/// Whether the function being converted is a method of one of @p classes.
bool function_call_expr::caller_is_method_of(
  const std::vector<std::string> &classes) const
{
  const std::string &current_func = converter_.current_function_name();
  const symbolt *current_func_sym =
    converter_.find_symbol(converter_.create_symbol_id().to_string());
  for (const auto &check_class : classes)
  {
    // An unknown class is the fallback "", which a module-level caller's
    // empty function name would otherwise match (#8915).
    if (check_class.empty())
      continue;
    if (current_func == check_class || current_func == "__init__")
      return true;
    const std::string class_marker =
      std::string(CLASS_MARKER) + check_class + std::string(FUNCTION_MARKER);
    if (
      current_func_sym &&
      current_func_sym->id.as_string().contains(class_marker))
      return true;
  }
  return false;
}

/// Refuse a call whose receiver class is not known when some module of the
/// program defines a class with a method named @p method_name. Such a method
/// may write to its receiver, so the null fallback would drop those writes and
/// prove what Python fails (#8915). A literal display is never such an
/// instance.
void function_call_expr::reject_unresolved_user_method(
  const std::string &method_name) const
{
  if (receiver_is_literal())
    return;

  const auto defines = [&](const nlohmann::json &module) {
    return json_utils::any_class_defines_method(module, method_name);
  };
  bool user_method = false;
  for (const nlohmann::json *body : converter_.reachable_module_bodies())
    user_method = user_method || defines(*body);
  if (converter_.extra_asts_)
    for (const nlohmann::json &module : *converter_.extra_asts_)
      user_method = user_method || defines(module);
  if (user_method)
    throw std::runtime_error(
      "unsupported: calling method '" + method_name +
      "' on a value whose class is not known");
}

/// The null fallback for an unresolved method drops whatever the call would
/// raise (#9530), so a reachable call is reported rather than proved.
void function_call_expr::flag_unresolved_method_call(
  const std::string &method_name,
  const locationt &location) const
{
  if (receiver_is_literal())
    return;
  code_assertt check(migrate_expr_back(gen_false_expr()));
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: calling method '" + method_name +
    "' on a value whose class is not known");
  converter_.current_block->copy_to_operands(check);
}

bool function_call_expr::is_list_method_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;

  static const std::unordered_set<std::string> list_methods = {
    "append",
    "pop",
    "insert",
    "remove",
    "clear",
    "extend",
    "copy",
    "sort",
    "reverse",
    "popleft",
    "appendleft",
    "count",
    "index"};

  const std::string &method_name = function_id_.get_function();
  if (!list_methods.contains(method_name))
    return false;

  // A user class's own method of the same name (`e.remove(1)`) wins.
  if (receiver_class_defines_method(method_name))
    return false;

  // Tuples are claimed earlier; only claim count/index here when the receiver
  // resolves to a list symbol so str receivers fall through. A list *literal*
  // receiver has no symbol yet, so claim it on the AST node: otherwise it fell
  // through to the general-call handler, which folded `[1, 2, 1].index(1, 1)`
  // to a constant 0 and verified false assertions.
  if (method_name == "count" || method_name == "index")
  {
    if (call_["func"]["value"].value("_type", "") == "List")
      return true;

    std::string dummy;
    const symbolt *sym = get_object_list_symbol(dummy);
    return sym != nullptr && type_handler::is_list_type(sym->get_type());
  }

  // "pop"/"copy"/"clear" are each shared between list and dict; a BinOp
  // receiver (e.g. (s1 - s2).pop()) is always list-like, since dicts do not
  // support arithmetic operators, and otherwise only a receiver resolving to
  // a list-typed symbol counts -- see receiver_is_binop_or_list_symbol().
  // Without the "clear" case of this guard a dict receiver was claimed by
  // the catch-all below and passed to __ESBMC_list_clear, which dereferenced
  // the dict struct as a PyListObject and reported a spurious out-of-bounds
  // (VERIFICATION FAILED).
  if (method_name == "pop" || method_name == "copy" || method_name == "clear")
    return receiver_is_binop_or_list_symbol();

  // append/insert/remove/extend/sort/reverse/appendleft/popleft are list-only
  // mutators. The #6264 crash is specifically a *character array* (str/bytes)
  // receiver routed into the list model, where __ESBMC_list_push is handed an
  // array where it expects a PyListObject* and aborts GOTO conversion. Claim
  // the call unless the receiver resolves to such an array type. Every other
  // receiver is routed into the list model, matching the historical catch-all
  // here:
  //   - a genuine list is a PyListObject* (a pointer, not an array);
  //   - a value the annotator can only type loosely still routes correctly —
  //     e.g. `m = min([l]); m.append(x)`, where min() is typed int though it
  //     returns the list itself (#5955). A pure `resolves-to-list_type`
  //     positive check is unsound here: it drops that receiver (whose static
  //     type is int) and regresses the test.
  // str/bytes reached through a Name, an attribute, or a subscript all resolve
  // to an array type, so this also excludes `self.s.append(...)` and
  // `xs[0].append(...)` (#6264 review), which then fall through to the correct
  // AttributeError path.
  {
    const std::string recv_type = call_["func"]["value"].value("_type", "");
    if (recv_type == "List" || recv_type == "BinOp" || recv_type == "ListComp")
      return true;
    // Converting a receiver that contains a call would re-emit that call: a
    // discriminator must stay free of IR side effects (see
    // materialize_list_symbol). Such a receiver is materialised exactly once by
    // get_object_list_symbol() in the handler, so claim it without converting.
    if (json_utils::ast_contains_call(call_["func"]["value"]))
      return true;

    // A numpy view (a copied row/column/diagonal, a transpose, or a reshape)
    // is never a PyListObject*, whatever its own resolved type looks like --
    // a copied view in particular is backed by the same array_typet as a
    // plain array, so the is_array() check below would otherwise still
    // claim it here. Decline so a mutating call like sort() falls through to
    // try_numpy_inplace_sort()'s own correct rejection ("writing through a
    // copied numpy view is not supported") instead of being misrouted into
    // the list model, which dereferences the array as a PyListObject* and
    // crashes (confirmed: `row = a[0]; row.sort()` used as a value). Split
    // out to keep this already-large function's own decision count down.
    if (receiver_is_tracked_numpy_view(recv_type))
      return false;

    const exprt recv = converter_.get_expr(call_["func"]["value"]);
    return !converter_.ns.follow(recv.type()).is_array();
  }
}

exprt function_call_expr::handle_list_method() const
{
  const std::string &method_name = function_id_.get_function();

  if (python_list::is_typed(call_))
    return handle_typed_list_method();
  if (method_name == "append")
    return handle_list_append();
  if (method_name == "insert")
    return handle_list_insert();
  if (method_name == "extend")
    return handle_list_extend();
  if (method_name == "clear")
    return handle_list_clear();
  if (method_name == "pop")
    return handle_list_pop();
  if (method_name == "popleft")
    return handle_list_popleft();
  if (method_name == "appendleft")
    return handle_list_appendleft();
  if (method_name == "copy")
    return handle_list_copy();
  if (method_name == "remove")
    return handle_list_remove();
  if (method_name == "sort")
    return handle_list_sort();
  if (method_name == "reverse")
    return handle_list_reverse();
  if (method_name == "count")
    return build_typecast(
      handle_list_count(), type_handler_.get_typet("int", 0));
  if (method_name == "index")
    return build_typecast(
      handle_list_index(), type_handler_.get_typet("int", 0));
  // Add other methods as needed

  throw std::runtime_error("Unsupported list method: " + method_name);
}

/// An in-place list, set or dict method returns None, so assigned to a name or
/// read as an and/or operand the call runs and its value is None rather than
/// the model function's own result (#10160, #13737). Other value positions are
/// left alone: the conditional and str() lowerings copy or fold a None-typed
/// operand and would drop or repeat the call.
exprt function_call_expr::none_if_assigned(exprt call) const
{
  static const std::set<std::string> in_place = {
    "add",
    "append",
    "appendleft",
    "clear",
    "discard",
    "extend",
    "insert",
    "remove",
    "reverse",
    "sort",
    "update"};
  if (
    !converter_.assigned_call_ || call_ != *converter_.assigned_call_ ||
    !in_place.contains(function_id_.get_function()))
    return call;
  code_blockt block;
  block.copy_to_operands(converter_.convert_expression_to_code(call));
  block.copy_to_operands(code_expressiont(gen_zero(none_type())));
  side_effect_exprt value("statement_expression", none_type());
  value.copy_to_operands(block);
  value.location() = converter_.get_location_from_decl(call_);
  return value;
}

bool function_call_expr::is_numpy_astype_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  return function_id_.get_function() == "astype";
}

// The target element type, by the same normalization as a constructor's dtype=.
static typet resolve_astype_target_type(
  const nlohmann::json &dtype_node,
  const nlohmann::json &ast)
{
  const std::string kind = dtype_node.value("_type", std::string());
  const bool spelled = kind == "Attribute" || kind == "Name" ||
                       (kind == "Constant" && dtype_node.contains("value") &&
                        dtype_node["value"].is_string());
  if (!spelled)
    throw std::runtime_error(
      "TypeError: astype() requires a dtype argument (e.g. np.float64, "
      "float, int, bool)");
  std::string name = kind == "Name" ? dtype_node.value("id", "") : "";
  try
  {
    name = extract_numpy_dtype_name(dtype_node, ast);
  }
  catch (const std::runtime_error &)
  {
    if (kind != "Name")
      throw;
  }
  const auto dtype = numpy_dtype_from_name(name);
  if (!dtype || dtype->kind == numpy_dtypet::kindt::string)
    throw std::runtime_error(
      "TypeError: astype() target dtype '" + name + "' is not supported");
  return dtype->element_type();
}

// The dtype a target spelled as a string dtype gives over elements of @p
// source: a bare `str` holds what NumPy reserves for any value of the source's
// dtype.
static std::optional<std::size_t> astype_string_width(
  const nlohmann::json &dtype_node,
  const nlohmann::json &ast,
  const typet &source)
{
  std::string name;
  try
  {
    name = extract_numpy_dtype_name(dtype_node, ast);
  }
  catch (const std::runtime_error &)
  {
    name = dtype_node.value("id", "");
  }
  const auto dtype = numpy_dtype_from_name(name);
  if (!dtype || dtype->kind != numpy_dtypet::kindt::string)
    return std::nullopt;
  if (dtype->bits)
    return dtype->bits / 32;
  const type2tc source_kind = scalar_probe_type(source);
  if (is_bool_type(source_kind))
    return 5;
  if (source.is_array())
  {
    BigInt capacity;
    to_integer(to_array_type(source).size(), capacity);
    return capacity.to_uint64() - 1;
  }
  if (is_bv_type(source_kind))
  {
    static const std::map<std::size_t, std::size_t> digits = {
      {8, 4}, {16, 6}, {32, 11}, {64, 21}};
    return digits.at(source_kind->get_width()) -
           (is_unsignedbv_type(source_kind) ? 1 : 0);
  }
  throw std::runtime_error(
    "TypeError: astype(str) of this numpy dtype is not supported");
}

// `a.astype(str)`: each cell holds the first characters of str(element), up to
// the terminator str() wrote.
exprt function_call_expr::numpy_astype_to_string(
  const nlohmann::json &receiver,
  const exprt &source,
  std::size_t width) const
{
  const locationt location = converter_.get_location_from_decl(call_);
  const auto &array = to_array_type(source.type());
  BigInt length;
  if (to_integer(array.size(), length))
    throw std::runtime_error(
      "TypeError: astype(str) of an array of run-time length is not supported");
  const typet cell = type_handler_.build_array(char_type(), width + 1);
  const typet result_type = type_handler_.build_array(cell, length.to_uint64());
  symbolt &result = converter_.create_tmp_symbol(
    call_, "$astype_str$", result_type, gen_zero(result_type));
  code_declt decl(build_symbol(result));
  decl.operands().push_back(gen_zero(result_type));
  decl.location() = location;
  converter_.add_instruction(decl);
  const bool integer = is_bv_type(scalar_probe_type(array.subtype()));
  for (long long i = 0; i < length.to_int64(); ++i)
  {
    nlohmann::json read = {
      {"_type", "Subscript"},
      {"value", receiver},
      {"slice", {{"_type", "Constant"}, {"value", i}}}};
    converter_.copy_location_fields_from_decl(call_, read);
    converter_.copy_location_fields_from_decl(call_, read["slice"]);
    const auto builtin = [&](const char *name, const nlohmann::json &argument) {
      nlohmann::json applied = {
        {"_type", "Call"},
        {"func",
         {{"_type", "Name"}, {"id", name}, {"ctx", {{"_type", "Load"}}}}},
        {"args", nlohmann::json::array({argument})},
        {"keywords", nlohmann::json::array()}};
      converter_.copy_location_fields_from_decl(call_, applied);
      converter_.copy_location_fields_from_decl(call_, applied["func"]);
      return applied;
    };
    const exprt text = converter_.get_expr(
      array.subtype().is_array()
        ? read
        : builtin("str", integer ? builtin("int", read) : read));
    const typet text_type =
      text.type().is_array() ? pointer_typet(char_type()) : text.type();
    symbolt &chars =
      converter_.create_tmp_symbol(call_, "$astype_text$", text_type, exprt());
    code_declt chars_decl(build_symbol(chars));
    chars_decl.location() = location;
    converter_.add_instruction(chars_decl);
    if (text.id() == "code" && text.get("statement") == "function_call")
    {
      code_function_callt bound = to_code_function_call(to_code(text));
      bound.lhs() = build_symbol(chars);
      converter_.add_instruction(bound);
    }
    else
    {
      code_assignt bound(
        build_symbol(chars),
        text.type().is_array() ? address_of_exprt(index_exprt(
                                   text, gen_zero(size_type()), char_type()))
                               : text);
      bound.location() = location;
      converter_.add_instruction(bound);
    }
    symbolt &ended = converter_.create_tmp_symbol(
      call_, "$astype_ended$", bool_type(), gen_boolean(false));
    code_declt ended_decl(build_symbol(ended));
    ended_decl.operands().push_back(gen_boolean(false));
    ended_decl.location() = location;
    converter_.add_instruction(ended_decl);
    const exprt target_cell =
      index_exprt(build_symbol(result), from_integer(i, size_type()), cell);
    for (std::size_t j = 0; j < width; ++j)
    {
      const exprt character = dereference_exprt(
        build_add(build_symbol(chars), from_integer(j, size_type()), text_type),
        char_type());
      code_blockt copy;
      code_assignt stop(
        build_symbol(ended), equality_exprt(character, gen_zero(char_type())));
      stop.location() = location;
      copy.copy_to_operands(stop);
      code_assignt store(
        index_exprt(target_cell, from_integer(j, size_type()), char_type()),
        character);
      store.location() = location;
      copy.copy_to_operands(store);
      code_ifthenelset unfinished;
      unfinished.cond() = not_exprt(build_symbol(ended));
      unfinished.then_case() = copy;
      unfinished.location() = location;
      converter_.add_instruction(unfinished);
    }
  }
  converter_.numpy_result_is_fresh_copy_ = true;
  return build_symbol(result);
}

exprt function_call_expr::handle_numpy_astype() const
{
  if (call_["args"].size() != 1)
    throw std::runtime_error(
      "TypeError: astype() takes exactly one argument (the target dtype)");

  exprt arr_expr = converter_.get_expr(call_["func"]["value"]);
  if (is_cpp_throw_expr(arr_expr))
    return arr_expr;

  const namespacet ns(converter_.symbol_table());
  const typet arr_type = ns.follow(arr_expr.type());
  if (!arr_type.is_array())
    throw std::runtime_error(
      "TypeError: astype() is only supported on numpy arrays");

  const array_typet &src_array = static_cast<const array_typet &>(arr_type);
  if (type_utils::is_numpy_string_array(arr_type))
  {
    const auto width = astype_string_width(
      call_["args"][0], converter_.ast(), src_array.subtype());
    if (
      !width || src_array.subtype().subtype().is_array() ||
      call_["func"]["value"].value("_type", "") != "Name")
      throw std::runtime_error(
        "TypeError: astype() of a numpy string array to this dtype is not "
        "supported");
    return numpy_astype_to_string(call_["func"]["value"], arr_expr, *width);
  }
  if (ns.follow(src_array.subtype()).is_array())
    throw std::runtime_error(
      "TypeError: astype() on a multi-dimensional array is not supported "
      "yet; cast the innermost rows individually");

  if (
    const auto width = astype_string_width(
      call_["args"][0], converter_.ast(), src_array.subtype()))
  {
    if (call_["func"]["value"].value("_type", "") != "Name")
      throw std::runtime_error(
        "TypeError: astype(str) of an unnamed array is not supported");
    return numpy_astype_to_string(call_["func"]["value"], arr_expr, *width);
  }

  const typet target_type =
    resolve_astype_target_type(call_["args"][0], converter_.ast());
  if (is_complex_type(src_array.subtype()) && !is_complex_type(target_type))
    throw std::runtime_error(
      "TypeError: astype() from a complex dtype to a real one is not "
      "supported");
  const locationt location = converter_.get_location_from_decl(call_);

  array_typet result_type(target_type, src_array.size());
  symbolt &result_sym = converter_.create_tmp_symbol(
    call_, "$astype_result$", result_type, exprt());
  code_declt result_decl(build_symbol(result_sym));
  result_decl.location() = location;
  converter_.add_instruction(result_decl);

  symbolt &index_var = converter_.create_tmp_symbol(
    call_, "$astype_i$", size_type(), gen_zero(size_type()));
  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  converter_.add_instruction(index_decl);

  code_assignt index_init(build_symbol(index_var), gen_zero(size_type()));
  index_init.location() = location;
  converter_.add_instruction(index_init);

  code_blockt loop_body;

  exprt src_elem =
    build_index(arr_expr, build_symbol(index_var), src_array.subtype());
  const exprt complex_elem = promote_to_complex(src_elem);
  exprt casted_elem = is_complex_type(target_type)
                        ? complex_as_element(
                            complex_part(complex_elem, "real"),
                            complex_part(complex_elem, "imag"),
                            target_type)
                        : build_typecast(src_elem, target_type);
  exprt dest_elem =
    build_index(build_symbol(result_sym), build_symbol(index_var), target_type);

  code_assignt elem_assign(dest_elem, casted_elem);
  elem_assign.location() = location;
  loop_body.copy_to_operands(elem_assign);

  exprt increment =
    build_add(build_symbol(index_var), gen_one(size_type()), size_type());
  code_assignt index_increment(build_symbol(index_var), increment);
  index_increment.location() = location;
  loop_body.copy_to_operands(index_increment);

  exprt loop_condition =
    build_less_than(build_symbol(index_var), src_array.size());

  codet while_stmt;
  while_stmt.set_statement("while");
  while_stmt.copy_to_operands(loop_condition, loop_body);
  while_stmt.location() = location;
  converter_.add_instruction(while_stmt);

  if (converter_.current_lhs)
  {
    converter_.current_lhs->type() = std::move(result_type);
    converter_.update_symbol(*converter_.current_lhs);
  }
  return build_symbol(result_sym);
}

/// A method call on a typed list (#10451), one the gate's _METHOD_RULES
/// accepted.
exprt function_call_expr::handle_typed_list_method() const
{
  const std::string &method_name = function_id_.get_function();
  python_list list(converter_, call_);
  const exprt receiver = converter_.get_expr(call_["func"]["value"]);
  if (method_name == "append")
    return list.typed_append(receiver, converter_.get_expr(call_["args"][0]));
  if (method_name == "copy")
    return list.typed_copy(receiver);
  if (method_name == "extend")
    return list.typed_extend(receiver, converter_.get_expr(call_["args"][0]));
  throw std::runtime_error("Unsupported typed list method: " + method_name);
}

// Whether @p node holds the call at @p call's position.
static bool holds_call(const nlohmann::json &node, const nlohmann::json &call)
{
  if (node.is_array())
    return std::any_of(node.begin(), node.end(), [&](const nlohmann::json &n) {
      return holds_call(n, call);
    });
  if (!node.is_object())
    return false;
  if (
    node.value("_type", "") == "Call" &&
    node.value("lineno", -1) == call.value("lineno", -2) &&
    node.value("col_offset", -1) == call.value("col_offset", -2))
    return true;
  return std::any_of(node.begin(), node.end(), [&](const nlohmann::json &n) {
    return holds_call(n, call);
  });
}

// Whether @p test is `isinstance(name, list)`.
static bool is_list_check(const nlohmann::json &test, const std::string &name)
{
  return test.value("_type", "") == "Call" &&
         test["func"].value("id", "") == "isinstance" &&
         test["args"].size() == 2 && test["args"][0].value("id", "") == name &&
         test["args"][1].value("id", "") == "list";
}

// Whether @p call runs only where `isinstance(name, list)` is false: in the
// else of `if isinstance(name, list)` or the body of `if not isinstance(...)`.
static bool runs_where_not_list(
  const nlohmann::json &node,
  const nlohmann::json &call,
  const std::string &name)
{
  if (node.is_object() && node.value("_type", "") == "If")
  {
    const nlohmann::json &test = node["test"];
    if (is_list_check(test, name) && holds_call(node["orelse"], call))
      return true;
    if (
      test.value("_type", "") == "UnaryOp" &&
      test["op"].value("_type", "") == "Not" &&
      is_list_check(test["operand"], name) && holds_call(node["body"], call))
      return true;
  }
  if (!node.is_object() && !node.is_array())
    return false;
  return std::any_of(node.begin(), node.end(), [&](const nlohmann::json &n) {
    return runs_where_not_list(n, call, name);
  });
}

// A list-typed name appended where isinstance() says it is not a list holds
// a tuple, which the list type would misread, so its type is left unknown.
void function_call_expr::record_appended_type(
  const symbolt &list,
  const nlohmann::json &arg,
  const exprt &value) const
{
  if (
    arg.value("_type", "") == "Name" &&
    value.type() == type_handler_.get_list_type() &&
    runs_where_not_list(converter_.ast(), call_, arg["id"]))
    return;
  converter_.get_element_type_registry().record(
    list.id.as_string(), value.identifier().as_string(), value.type());
}

exprt function_call_expr::handle_list_append() const
{
  const auto &args = call_["args"];

  if (args.size() != 1)
    throw std::runtime_error("append() takes exactly one argument");

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  // Get the value to append
  exprt value_to_append = get_expr_without_lhs(args[0]);

  // A function name stored in a list decays to a function pointer, mirroring
  // the implicit conversion the call-argument path already applies. Storing
  // the code symbol itself aborts with "got invalid code for function"
  // (#6640).
  value_to_append = decay_function_to_pointer(value_to_append);

  // If value_to_append is a function call, materialize its return value
  bool is_func_call = (value_to_append.is_code() &&
                       value_to_append.get("statement") == "function_call") ||
                      (value_to_append.id() == "sideeffect" &&
                       value_to_append.get("statement") == "function_call");

  if (is_func_call)
  {
    exprt func_expr;
    exprt::operandst func_args;
    typet ret_type;

    if (value_to_append.is_code())
    {
      const code_function_callt &call =
        to_code_function_call(to_code(value_to_append));
      func_expr = call.function();
      func_args = call.arguments();
      ret_type = call.type();
    }
    else
    {
      // side_effect_expr_function_callt
      const side_effect_expr_function_callt &call =
        to_side_effect_expr_function_call(value_to_append);
      func_expr = call.function();
      func_args = call.arguments();
      ret_type = call.type();
    }

    if (ret_type.is_nil() || ret_type.is_empty())
    {
      log_warning(
        "list.append with function call: unknown return type, assuming int");
      ret_type = int_type();
    }

    // No initial value: sorted() would take it for the element.
    symbolt &tmp_var =
      converter_.create_tmp_symbol(call_, "$append_ret$", ret_type, exprt());

    code_declt tmp_decl(build_symbol(tmp_var));
    tmp_decl.location() = converter_.get_location_from_decl(call_);
    converter_.current_block->copy_to_operands(tmp_decl);

    // Create function call with lhs
    code_function_callt new_call;
    new_call.function() = std::move(func_expr);
    new_call.arguments() = func_args;
    new_call.lhs() = build_symbol(tmp_var);
    new_call.type() = std::move(ret_type);
    new_call.location() = converter_.get_location_from_decl(call_);
    converter_.current_block->copy_to_operands(new_call);

    // Replace value_to_append with the temporary variable
    value_to_append = build_symbol(tmp_var);
  }

  // Treat a single-element char array (`char[1]`) as a `char *` for storage
  // semantics — list elements of string type are stored as pointer values
  // (see build_push_list_call). The in-place type rewrite is safe for a
  // symbol-expr value (a real variable whose storage decays to char*), but
  // would corrupt a constant char[1] expression: rewriting the type produces
  // a malformed `constant{type=char *, op0=char '\0'}` that crashes
  // migrate_expr at GOTO-program generation (#4807). Keep constants on the
  // generic array path; build_push_list_call then takes their address.
  if (
    !value_to_append.is_constant() && value_to_append.type().is_array() &&
    type_utils::is_char_storage(value_to_append.type().subtype()))
  {
    const array_typet &array_type = to_array_type(value_to_append.type());
    if (array_type.size().is_constant())
    {
      const constant_exprt &size_const = to_constant_expr(array_type.size());
      BigInt size_value = binary2integer(size_const.value().c_str(), false);
      if (size_value == 1)
        value_to_append.type() = gen_pointer_type(char_type());
    }
  }

  if (value_to_append.is_constant())
  {
    // Create tmp variable to hold value
    symbolt &append_value_symbol = converter_.create_tmp_symbol(
      call_, "append_value", size_type(), gen_zero(size_type()));
    code_declt append_value(build_symbol(append_value_symbol));
    append_value.copy_to_operands(value_to_append);
    converter_.current_block->copy_to_operands(append_value);
  }

  python_list list(converter_, nlohmann::json());
  value_to_append = list.as_object_reference(call_, value_to_append);

  record_appended_type(*list_symbol, args[0], value_to_append);
  list.note_added_element(*list_symbol, value_to_append.type());

  return list.build_push_list_call(*list_symbol, call_, value_to_append);
}

exprt function_call_expr::handle_list_extend() const
{
  const auto &args = call_["args"];

  if (args.size() != 1)
    throw std::runtime_error("extend() takes exactly one argument");

  std::string list_display_name;
  const symbolt *list_symbol = get_object_list_symbol(list_display_name);
  materialize_list_symbol(list_symbol);

  if (!list_symbol)
    throw std::runtime_error("List variable not found: " + list_display_name);

  exprt other_list = get_expr_without_lhs(args[0]);

  python_list list(converter_, nlohmann::json());

  return list.build_extend_list_call(*list_symbol, call_, other_list);
}

bool function_call_expr::is_print_call() const
{
  const std::string &func_name = function_id_.get_function();
  return func_name == "print";
}

bool function_call_expr::is_re_module_call() const
{
  const std::string &func_name = function_id_.get_function();

  return (func_name == "match" || func_name == "search" ||
          func_name == "fullmatch" || func_name == "sub") &&
         call_["func"]["_type"] == "Attribute" && get_object_name() == "re";
}

exprt function_call_expr::validate_re_module_args() const
{
  const auto &args = call_["args"];
  // re.sub(pattern, repl, string) takes a third str.
  const size_t str_args = function_id_.get_function() == "sub" ? 3 : 2;

  for (size_t i = 0; i < std::min(args.size(), str_args); ++i)
  {
    exprt arg_expr = converter_.get_expr(args[i]);
    const typet &arg_type = arg_expr.type();

    if (!type_utils::is_string_type(arg_type))
    {
      std::ostringstream msg;
      msg << "expected string or bytes-like object, got '"
          << type_handler_.type_to_string(arg_type) << "'";
      return converter_.get_exception_handler().gen_exception_raise(
        "TypeError", msg.str());
    }
  }

  return nil_exprt(); // Validation passed
}
// `re.match(p, s, flags)` goes to the model's `_match_flags`, which keeps
// the flag handling out of the matchers themselves (#8223).
void function_call_expr::route_re_flags_call()
{
  // The sub model takes its flags itself.
  if (function_id_.get_function() == "sub")
    return;
  bool has_flags = call_["args"].size() > 2;
  for (const auto &kw : call_.value("keywords", nlohmann::json::array()))
    has_flags |= kw.value("arg", "") == "flags";
  if (has_flags)
    function_id_.set_function("_" + function_id_.get_function() + "_flags");
}

bool function_call_expr::is_any_call() const
{
  const std::string &func_name = function_id_.get_function();
  return func_name == "any";
}

bool function_call_expr::is_all_call() const
{
  const std::string &func_name = function_id_.get_function();
  return func_name == "all";
}

bool function_call_expr::is_math_comb_call() const
{
  const std::string &func_name = function_id_.get_function();

  // Check if it's the wrapper function
  // Verify it's being called from the math module
  if ((func_name == "comb") && (call_["func"]["_type"] == "Attribute"))
  {
    std::string caller = get_object_name();
    return (caller == "math");
  }

  return false;
}

bool function_call_expr::is_int_to_bytes_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  if (function_id_.get_function() != "to_bytes")
    return false;

  const auto &obj = call_["func"]["value"];
  return (obj["_type"] == "Name" && obj["id"] == "int") ||
         (obj["_type"] == "Name" &&
          type_handler_.get_var_type(obj["id"]) == "int") ||
         // Literal receiver, e.g. (258).to_bytes(2, "big").
         (obj["_type"] == "Constant" && obj.contains("value") &&
          obj["value"].is_number_integer());
}

bool function_call_expr::is_int_literal_method_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  const std::string &m = function_id_.get_function();
  if (m != "bit_length" && m != "bit_count" && m != "conjugate")
    return false;
  // A constant int literal, or a unary +/- over one (e.g. (-5)); a Name
  // receiver is left to the int operational model. The magnitude must fit
  // a signed 64-bit value (folding a larger literal would truncate it),
  // and only USub/UAdd are accepted -- the operators
  // extract_constant_integer resolves; ~ / not fall through to the model.
  auto fits_int64 = [](const nlohmann::json &c) {
    return c.contains("value") && c["value"].is_number_integer() &&
           !(c["value"].is_number_unsigned() &&
             c["value"].get<unsigned long long>() > 0x7fffffffffffffffULL);
  };
  const auto &obj = call_["func"]["value"];
  if (obj["_type"] == "Constant")
    return fits_int64(obj);
  if (
    obj["_type"] == "UnaryOp" && obj.contains("op") && obj.contains("operand"))
  {
    const auto &op = obj["op"];
    const bool is_sign =
      (op.is_object() &&
       (op.value("_type", "") == "USub" || op.value("_type", "") == "UAdd")) ||
      (op.is_string() && (op == "USub" || op == "UAdd"));
    return is_sign && fits_int64(obj["operand"]);
  }
  return false;
}

bool function_call_expr::is_float_is_integer_literal_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  if (function_id_.get_function() != "is_integer")
    return false;
  const auto &obj = call_["func"]["value"];
  // A constant float literal, or a unary +/- over one (e.g. (-2.0)); a
  // Name receiver is left to the float operational model.
  if (
    obj["_type"] == "Constant" && obj.contains("value") &&
    obj["value"].is_number_float())
    return true;
  return obj["_type"] == "UnaryOp" && obj.contains("op") &&
         obj.contains("operand") && obj["operand"].contains("value") &&
         obj["operand"]["value"].is_number_float() &&
         ((obj["op"].is_object() && (obj["op"].value("_type", "") == "USub" ||
                                     obj["op"].value("_type", "") == "UAdd")) ||
          (obj["op"].is_string() &&
           (obj["op"] == "USub" || obj["op"] == "UAdd")));
}

bool function_call_expr::is_float_hex_literal_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  if (function_id_.get_function() != "hex")
    return false;
  const auto &obj = call_["func"]["value"];
  // A constant float literal, or a unary +/- over one; a Name receiver has no
  // float.hex() operational model and is left unsupported.
  if (
    obj["_type"] == "Constant" && obj.contains("value") &&
    obj["value"].is_number_float())
    return true;
  return obj["_type"] == "UnaryOp" && obj.contains("op") &&
         obj.contains("operand") && obj["operand"].contains("value") &&
         obj["operand"]["value"].is_number_float() &&
         ((obj["op"].is_object() && (obj["op"].value("_type", "") == "USub" ||
                                     obj["op"].value("_type", "") == "UAdd")) ||
          (obj["op"].is_string() &&
           (obj["op"] == "USub" || obj["op"] == "UAdd")));
}

bool function_call_expr::is_builtin_name_call(const std::string &name) const
{
  return function_id_.get_function() == name &&
         function_id_.get_prefix() == "py:" && call_["func"]["_type"] == "Name";
}

std::string function_call_expr::typing_introspection_name() const
{
  // Through the module's imports, so `typing.get_origin` after `import
  // typing` is found as well as a `from typing import` of the name (#13063).
  const std::string callee = json_utils::resolve_import(
    converter_.ast(), json_utils::dotted_name(call_["func"]));
  if (callee == "typing.get_origin" || callee == "typing.get_args")
    return callee.substr(sizeof("typing.") - 1);
  return "";
}

bool function_call_expr::is_typing_introspection_call() const
{
  return !typing_introspection_name().empty();
}

bool function_call_expr::is_iter_on_builtin_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  if (function_id_.get_function() != "__iter__")
    return false;
  std::string obj_type = type_handler_.get_var_type(get_object_name());
  return type_utils::is_builtin_type(obj_type);
}

bool function_call_expr::is_str_on_builtin_scalar_call() const
{
  if (call_["func"]["_type"] != "Attribute")
    return false;
  if (function_id_.get_function() != "__str__" || !call_["args"].empty())
    return false;
  const auto &recv = call_["func"]["value"];
  if (recv.value("_type", std::string()) == "Constant")
    return recv.contains("value") &&
           (recv["value"].is_number() || recv["value"].is_boolean() ||
            recv["value"].is_string());
  const std::string t = type_handler_.get_var_type(get_object_name());
  return t == "int" || t == "float" || t == "bool" || t == "str";
}

exprt function_call_expr::handle_str_on_builtin_scalar()
{
  exprt recv_expr = converter_.get_expr(call_["func"]["value"]);
  return converter_.get_string_handler().convert_to_string(recv_expr);
}

exprt function_call_expr::handle_isnan_isinf()
{
  const std::string &func_name = function_id_.get_function();
  const auto &args = call_["args"];

  if (func_name == "__ESBMC_isnan")
  {
    if (args.size() != 1)
      throw std::runtime_error("isnan() expects exactly 1 argument");

    exprt arg_expr = converter_.get_expr(args[0]);
    if (is_cpp_throw_expr(arg_expr))
      return arg_expr;
    if (is_complex_type(arg_expr.type()))
      return complex_utils::raise_math_real_type_error_expr(converter_);
    // V.3: build isnan in IREP2.
    expr2tc arg2;
    migrate_expr(arg_expr, arg2);
    return migrate_expr_back(isnan2tc(arg2));
  }
  else // __ESBMC_isinf
  {
    if (args.size() != 1)
      throw std::runtime_error("isinf() expects exactly 1 argument");

    exprt arg_expr = converter_.get_expr(args[0]);
    if (is_cpp_throw_expr(arg_expr))
      return arg_expr;
    if (is_complex_type(arg_expr.type()))
      return complex_utils::raise_math_real_type_error_expr(converter_);
    // V.3: build isinf in IREP2.
    expr2tc arg2;
    migrate_expr(arg_expr, arg2);
    return migrate_expr_back(isinf2tc(arg2));
  }
}

bool function_call_expr::is_cmath_log_call() const
{
  if (!(call_.contains("func") && call_["func"].contains("_type") &&
        call_["func"]["_type"] == "Attribute"))
    return false;
  const std::string caller = get_object_name();
  if (caller != "cmath")
    return false;
  const std::string &func_name = function_id_.get_function();
  return func_name == "log" || func_name == "log10";
}

exprt function_call_expr::handle_cmath_log_dispatch()
{
  const std::string &raw_func_name = function_id_.get_function();
  std::string func_name = raw_func_name;
  if (raw_func_name.size() > 8 && raw_func_name.starts_with("__ESBMC_"))
  {
    func_name = raw_func_name.substr(8);
  }
  const auto &args = call_["args"];
  const auto &keywords =
    call_.contains("keywords") ? call_["keywords"] : nlohmann::json::array();

  // Budget guard: when the argument is structurally expensive and the
  // model symbol exists, delegate to avoid solver blow-up.
  if (args.size() == 1 && !cmath_lowering_policy::within_budget(args[0]))
  {
    const symbolt *model_sym = cached_find_symbol(function_id_.to_string());
    if (model_sym)
    {
      exprt z = converter_.get_expr(args[0]);
      if (!is_cpp_throw_expr(z))
        z = promote_to_complex(z);
      if (!is_cpp_throw_expr(z))
      {
        side_effect_expr_function_callt model_call;
        model_call.function() = build_symbol(*model_sym);
        model_call.arguments() = {z};
        model_call.type() = to_code_type(model_sym->get_type()).return_type();
        model_call.location() = converter_.get_location_from_decl(call_);
        return model_call;
      }
    }
  }

  return converter_.get_complex_handler().handle_cmath_log(
    func_name, call_, args, keywords);
}

bool function_call_expr::is_cmath_inverse_call() const
{
  if (!(call_.contains("func") && call_["func"].contains("_type") &&
        call_["func"]["_type"] == "Attribute"))
    return false;
  const std::string caller = get_object_name();
  if (caller != "cmath")
    return false;
  const std::string &func_name = function_id_.get_function();
  return (
    func_name == "asin" || func_name == "atan" || func_name == "asinh" ||
    func_name == "atanh" || func_name == "acos" || func_name == "acosh");
}

exprt function_call_expr::handle_cmath_inverse_fast_path()
{
  const std::string &raw_func_name = function_id_.get_function();
  const std::string func_name = raw_func_name.starts_with("__ESBMC_")
                                  ? raw_func_name.substr(8)
                                  : raw_func_name;
  const auto &args = call_["args"];
  const auto keywords =
    call_.contains("keywords") ? call_["keywords"] : nlohmann::json::array();

  auto raise_type_error = [this](const std::string &msg) -> exprt {
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", msg);
  };

  if (!keywords.empty())
    return raise_type_error(
      "cmath." + func_name + "() takes no keyword arguments");
  if (args.size() != 1)
    return raise_type_error(func_name + "() takes exactly 1 argument");

  exprt z = converter_.get_expr(args[0]);
  if (is_cpp_throw_expr(z))
    return z;
  z = promote_to_complex(z);
  if (is_cpp_throw_expr(z))
    return z;

  const symbolt *model_symbol = cached_find_symbol(function_id_.to_string());
  if (model_symbol == nullptr)
  {
    return converter_.get_exception_handler().gen_exception_raise(
      "AttributeError", "module 'cmath' has no attribute '" + func_name + "'");
  }

  side_effect_expr_function_callt model_call;
  model_call.function() = build_symbol(*model_symbol);
  model_call.arguments() = {z};
  model_call.type() = to_code_type(model_symbol->get_type()).return_type();
  model_call.location() = converter_.get_location_from_decl(call_);

  python_math &math = converter_.get_math_handler();
  exprt zi = complex_part(z, "imag");
  exprt zero = from_double(0.0, double_type());
  // V.3: build the pure-imaginary guard (zr == 0) in IREP2.
  expr2tc z2;
  migrate_expr(z, z2);
  expr2tc fast_guard =
    equality2tc(complex_part(z2, "real"), from_double(0.0, double_type2()));

  // acos(i*y) and acosh(i*y) have a nonzero real part, but a closed form
  // valid for every real y, so their fast path covers all pure-imaginary
  // inputs (zr == 0):
  //   acos(i*y)  = (pi/2, -asinh(y))
  //   acosh(i*y) = (asinh(|y|), copysign(pi/2, y))
  if (func_name == "acos" || func_name == "acosh")
  {
    // pi/2 at double precision (CPython's exact value); the fast path is
    // CPython-faithful and supersedes the model on the imaginary axis.
    exprt half_pi = from_double(1.5707963267948966, double_type());
    exprt fast_path;
    if (func_name == "acos")
    {
      exprt asinh_zi = math.handle_asinh(zi, call_);
      if (is_cpp_throw_expr(asinh_zi))
        return asinh_zi;
      expr2tc asinh_zi2;
      migrate_expr(asinh_zi, asinh_zi2);
      exprt neg_asinh = migrate_expr_back(neg2tc(double_type2(), asinh_zi2));
      fast_path = make_complex(half_pi, neg_asinh);
    }
    else
    {
      exprt abs_zi = math.handle_fabs(zi, call_);
      if (is_cpp_throw_expr(abs_zi))
        return abs_zi;
      exprt real_part = math.handle_asinh(abs_zi, call_);
      if (is_cpp_throw_expr(real_part))
        return real_part;
      exprt imag_part = math.handle_copysign(half_pi, zi, call_);
      if (is_cpp_throw_expr(imag_part))
        return imag_part;
      fast_path = make_complex(real_part, imag_part);
    }
    return build_if(migrate_expr_back(fast_guard), fast_path, model_call);
  }

  // asin/atan/asinh/atanh map the imaginary axis onto itself, so their
  // fast path has a zero real part.
  exprt imag_result;
  if (func_name == "asin")
    imag_result = math.handle_asinh(zi, call_);
  else if (func_name == "atan")
    imag_result = math.handle_atanh(zi, call_);
  else if (func_name == "asinh")
    imag_result = math.handle_asin(zi, call_);
  else
    imag_result = math.handle_atan(zi, call_);

  if (is_cpp_throw_expr(imag_result))
    return imag_result;

  exprt fast_path = make_complex(zero, imag_result);

  // For atan(i*y) and asinh(i*y), the pure-imag shortcut only matches
  // the principal branch safely within the unit interval.
  if (func_name == "atan" || func_name == "asinh")
  {
    exprt abs_zi = math.handle_fabs(zi, call_);
    if (is_cpp_throw_expr(abs_zi))
      return abs_zi;

    const expr2tc one2 = from_double(1.0, double_type2());
    expr2tc abs_zi2;
    migrate_expr(abs_zi, abs_zi2);
    expr2tc imag_guard = func_name == "atan" ? lessthan2tc(abs_zi2, one2)
                                             : lessthanequal2tc(abs_zi2, one2);
    fast_guard = and2tc(fast_guard, imag_guard);
  }

  return build_if(migrate_expr_back(fast_guard), fast_path, model_call);
}

static bool is_bounded_math(const std::string &function)
{
  return bounded_math::is_bounded(function) ||
         bounded_math::is_bounded_binary(function);
}

static std::string numpy_spelling(const std::string &math_name)
{
  static const std::map<std::string, std::string> numpy_names = {
    {"asin", "arcsin"},
    {"acos", "arccos"},
    {"atan", "arctan"},
    {"asinh", "arcsinh"},
    {"acosh", "arccosh"},
    {"atanh", "arctanh"},
    {"atan2", "arctan2"}};
  auto renamed = numpy_names.find(math_name);
  return renamed == numpy_names.end() ? math_name : renamed->second;
}

// The math function that `name` is bound to by a top-level
// `from math import f as name` of a module that does not redefine it.
static std::optional<std::string>
math_import_of(const nlohmann::json &ast, const std::string &name)
{
  std::optional<std::string> imported;
  for (const auto &node : ast.value("body", nlohmann::json::array()))
  {
    const std::string type = node.value("_type", "");
    if (type == "FunctionDef" && node.value("name", "") == name)
      return std::nullopt;
    // `from . import x` has a null module.
    if (type != "ImportFrom" || node["module"] != "math")
      continue;
    for (const auto &alias : node["names"])
    {
      const std::string original = alias.value("name", "");
      const nlohmann::json &as = alias["asname"];
      if ((as.is_string() ? as.get<std::string>() : original) == name)
        imported = original;
    }
  }
  return imported;
}

// A bounded math function imported by name into the program, which its
// math.* spelling would dispatch.
std::optional<std::string> function_call_expr::bounded_math_import() const
{
  if (
    call_["func"].value("_type", "") != "Name" ||
    converter_.is_model_file(call_))
    return std::nullopt;
  std::optional<std::string> imported =
    math_import_of(converter_.ast(), function_id_.get_function());
  if (!imported || !is_bounded_math(numpy_spelling(*imported)))
    return std::nullopt;
  return imported;
}

bool function_call_expr::is_math_function_dispatch_call() const
{
  const std::string &func_name = function_id_.get_function();
  std::string caller;
  if (
    call_.contains("func") && call_["func"].is_object() &&
    call_["func"].contains("_type") && call_["func"]["_type"] == "Attribute")
  {
    caller = get_object_name();
  }
  return converter_.get_math_handler().is_math_dispatch_target_cached(
           caller, func_name) ||
         bounded_math_import().has_value();
}

static bool overflows(const std::string &f)
{
  return f == "exp" || f == "exp2" || f == "expm1" || f == "sinh" ||
         f == "cosh";
}

static bool is_finite_constant(const exprt &e)
{
  return e.is_constant() && is_floatbv_type(scalar_probe_type(e.type())) &&
         ieee_floatt(to_constant_expr(e)).is_finite();
}

static bool is_numeric_literal(const nlohmann::json &node)
{
  if (node.value("_type", "") == "UnaryOp")
    return is_numeric_literal(node["operand"]);
  const nlohmann::json &value = node.value("value", nlohmann::json());
  return node.value("_type", "") == "Constant" &&
         (value.is_number() || value.is_boolean());
}

static bool is_number_literal(const nlohmann::json &node)
{
  const std::string type = node.value("_type", "");
  if (type == "UnaryOp")
    return is_number_literal(node["operand"]);
  return type == "Constant";
}

static std::optional<double> literal_value(const nlohmann::json &node)
{
  if (node.value("_type", "") == "UnaryOp")
  {
    const std::optional<double> operand = literal_value(node["operand"]);
    const std::string op = node["op"].value("_type", "");
    if (!operand || (op != "USub" && op != "UAdd"))
      return std::nullopt;
    return op == "USub" ? -*operand : *operand;
  }
  const nlohmann::json &value = node.value("value", nlohmann::json());
  if (node.value("_type", "") != "Constant" || !value.is_number())
    return std::nullopt;
  return value.get<double>();
}

// A call whose arguments are all number literals keeps the C library's value
// (handle_math_function_dispatch), unless it raises a domain error the C
// library would turn into a NaN or an infinity. cbrt, erf and erfc have no
// C library model, only approximations in models/math.py, so they never do.
static bool
keeps_library_value(const std::string &function, const nlohmann::json &args)
{
  static const std::set<std::string> approximated = {
    "cbrt", "erf", "erfc", "gamma", "lgamma", "pow"};
  if (
    approximated.contains(function) ||
    !std::all_of(args.begin(), args.end(), is_number_literal) ||
    (function == "hypot" && args.size() != 2))
    return false;
  const std::optional<double> x =
    args.size() == 1 ? literal_value(args[0]) : std::nullopt;
  return !x || !bounded_math::outside_domain(function, *x);
}

bool function_call_expr::takes_bounded_math(const std::string &function) const
{
  const nlohmann::json &args = call_["args"];
  const std::size_t arity = bounded_math::is_bounded_binary(function) ? 2 : 1;
  return is_bounded_math(function) &&
         (args.size() == arity || function == "hypot") &&
         call_.value("keywords", nlohmann::json::array()).empty() &&
         !keeps_library_value(function, args) &&
         !converter_.is_model_file(call_) &&
         !math_guard_utils::call_has_complex_in_args_or_keywords(
           call_,
           converter_,
           type_handler_,
           converter_.current_function_name());
}

// math.exp(x) in the program, of a number known only at run time: the model
// numpy.exp(x) uses, with math's ValueError and OverflowError. Calls inside
// the models keep the C library models their own algorithms are tuned to.
// math.atan2 takes exactly two arguments; math.hypot takes any number.
void function_call_expr::reject_bounded_math_arity(
  const std::string &func_name) const
{
  const std::size_t given = call_["args"].size();
  if (converter_.is_model_file(call_) || given == 2 || func_name != "atan2")
    return;
  throw std::runtime_error(
    "TypeError: atan2 expected 2 arguments, got " + std::to_string(given));
}

std::optional<exprt>
function_call_expr::try_bounded_math_call(const std::string &func_name)
{
  const std::string function = numpy_spelling(func_name);
  if (bounded_math::is_bounded_binary(function))
    reject_bounded_math_arity(func_name);
  if (!takes_bounded_math(function))
    return std::nullopt;
  if (bounded_math::is_bounded_binary(function))
    return bounded_binary_math_call(function);
  const nlohmann::json &arg = call_["args"][0];
  const exprt x = converter_.get_expr(arg);
  if (is_cpp_throw_expr(x))
    return x;
  if (!type_utils::is_number_type(x.type()))
  {
    if (!json_utils::ast_contains_call(arg))
      return std::nullopt;
    return converter_.get_math_handler().handle(func_name, x, call_);
  }
  exprt::operandst operand = {x};
  guard_math_arguments(function, operand, {true});
  return bounded_math(converter_, call_)
    .runtime(function, operand[0], math_module::math);
}

std::optional<exprt>
function_call_expr::bounded_binary_math_call(const std::string &function)
{
  bounded_math model(converter_, call_);
  std::vector<exprt> args;
  for (const nlohmann::json &arg : call_["args"])
  {
    const exprt x = converter_.get_expr(arg);
    if (is_cpp_throw_expr(x))
      return x;
    // The arguments are converted, so falling back would convert them again.
    if (!type_utils::is_number_type(x.type()))
      throw std::runtime_error("TypeError: must be real number");
    args.push_back(x);
  }
  guard_math_arguments(function, args, std::vector<bool>(args.size(), true));
  for (exprt &arg : args)
    arg = model.capture(arg);
  if (function == "hypot")
    return model.hypot_of(args);
  return model.binary(function, args[0], args[1], math_module::math);
}

static std::string math_function_name(const std::string &raw_func_name)
{
  // Kept apart from math.remainder, whose model checks its arguments first.
  if (raw_func_name == "__ESBMC_remainder")
    return raw_func_name;
  return raw_func_name.starts_with("__ESBMC_") ? raw_func_name.substr(8)
                                               : raw_func_name;
}

exprt function_call_expr::dispatch_math_call()
{
  if (std::optional<std::string> imported = bounded_math_import())
    function_id_.set_function(*imported);
  if (
    std::optional<exprt> bounded =
      try_bounded_math_call(math_function_name(function_id_.get_function())))
    return *bounded;
  const std::string func_name = math_function_name(function_id_.get_function());
  if (calls_raising_model(func_name))
    return to_value_expr(handle_general_function_call(), converter_.ns);
  const exprt result = handle_math_function_dispatch();
  return may_overflow(func_name, result) ? handle_general_function_call()
                                         : result;
}

// These math.py models raise CPython's errors themselves; as calls they also
// keep short-circuit evaluation of the expression around them. A literal
// argument is folded instead (may_overflow), and exp/sinh/cosh of a run-time
// number take bounded_math, which raises too.
bool function_call_expr::calls_raising_model(const std::string &f) const
{
  const nlohmann::json &args = call_["args"];
  const bool modelled = f == "ldexp" || f == "fmod" ||
                        ((f == "expm1" || f == "exp2") && args.size() == 1 &&
                         !is_number_literal(args[0]));
  if (!modelled || converter_.is_model_file(call_))
    return false;
  if (
    math_guard_utils::call_has_complex_in_args_or_keywords(
      call_, converter_, type_handler_, converter_.current_function_name()))
    return false;
  // A call in an argument is converted once, by the model call; any other
  // argument must be a number, as the models compare it with floats.
  return std::all_of(args.begin(), args.end(), [&](const nlohmann::json &a) {
    return json_utils::ast_contains_call(a) ||
           type_utils::is_number_type(converter_.get_expr(a).type());
  });
}

// Only a finite folded result of a number literal is known not to overflow.
bool function_call_expr::may_overflow(const std::string &f, const exprt &result)
  const
{
  const nlohmann::json &args = call_["args"];
  return overflows(f) && !converter_.is_model_file(call_) && args.size() == 1 &&
         is_numeric_literal(args[0]) && !is_finite_constant(result);
}

// The logarithm of one operand of math.log, raising "math domain error" for
// an operand <= 0 as the one-argument form does.
exprt function_call_expr::math_log_of(const nlohmann::json &arg)
{
  const exprt arg_expr = converter_.get_expr(arg);
  if (is_cpp_throw_expr(arg_expr))
    return arg_expr;
  if (is_complex_type(arg_expr.type()))
    return complex_utils::raise_math_real_type_error_expr(converter_);
  if (
    !is_number_literal(arg) && type_utils::is_number_type(arg_expr.type()) &&
    !converter_.is_model_file(call_))
    return bounded_math(converter_, call_)
      .runtime("log", arg_expr, math_module::math);
  expr2tc fp_operand;
  migrate_expr(arg_expr, fp_operand);
  if (!is_floatbv_type(fp_operand))
    fp_operand = typecast2tc(double_type2(), fp_operand);
  exprt raise_expr = converter_.get_exception_handler().gen_exception_raise(
    "ValueError", "math domain error");
  const locationt loc = converter_.get_location_from_decl(call_);
  raise_expr.location() = loc;
  raise_expr.location().user_provided(true);
  code_expressiont raise_code(raise_expr);
  raise_code.location() = loc;
  code_ifthenelset guard;
  guard.cond() =
    migrate_expr_back(lessthanequal2tc(fp_operand, gen_zero(fp_operand->type)));
  guard.then_case() = std::move(raise_code);
  guard.location() = loc;
  guard.location().property("skipped");
  converter_.current_block->copy_to_operands(guard);
  return converter_.get_math_handler().handle_log(arg_expr, call_);
}

// math.log(x, base) is log(x) / log(base), as in CPython, so a base of 1
// raises ZeroDivisionError.
exprt function_call_expr::handle_math_log()
{
  const nlohmann::json &args = call_["args"];
  if (args.empty() || args.size() > 2)
    throw std::runtime_error("log() expects 1 or 2 arguments");
  const exprt ln_x = math_log_of(args[0]);
  if (args.size() == 1 || is_cpp_throw_expr(ln_x))
    return ln_x;
  exprt ln_base = math_log_of(args[1]);
  if (is_cpp_throw_expr(ln_base))
    return ln_base;
  ln_base = converter_.guard_operand(
    ln_base,
    call_,
    "log_base",
    [this](const expr2tc &value, const locationt &loc) {
      converter_.emit_guarded_raise(
        equality2tc(value, gen_zero(value->type)),
        "ZeroDivisionError",
        "float division by zero",
        loc);
    });
  exprt quotient("ieee_div", double_type());
  quotient.copy_to_operands(ln_x, ln_base);
  return quotient;
}

exprt function_call_expr::handle_math_function_dispatch()
{
  const std::string func_name = math_function_name(function_id_.get_function());
  const auto &args = call_["args"];
  auto raise_math_real_type_error = [this] -> exprt {
    return complex_utils::raise_math_real_type_error_expr(converter_);
  };
  auto raise_math_int_type_error = [this] -> exprt {
    return complex_utils::raise_math_int_type_error_expr(converter_);
  };
  auto has_complex_arg = [](const exprt &arg_expr) -> bool {
    return is_complex_type(arg_expr.type());
  };
  const auto call_has_complex = [&] -> bool {
    return math_guard_utils::call_has_complex_in_args_or_keywords(
      call_, converter_, type_handler_, converter_.current_function_name());
  };

  // A call such as max(l) is typed by its callee's return type.
  auto arg_value = [&](const nlohmann::json &arg) -> exprt {
    return to_value_expr(converter_.get_expr(arg), converter_.ns);
  };
  auto require_one_arg = [&] -> exprt {
    if (args.size() != 1)
      throw std::runtime_error(func_name + "() expects exactly 1 argument");
    return arg_value(args[0]);
  };

  auto require_two_args = [&] -> std::pair<exprt, exprt> {
    if (args.size() != 2)
      throw std::runtime_error(func_name + "() expects exactly 2 arguments");
    return {arg_value(args[0]), arg_value(args[1])};
  };
  auto validate_real_arg = [&](const exprt &arg_expr) -> std::optional<exprt> {
    if (is_cpp_throw_expr(arg_expr))
      return arg_expr;
    if (has_complex_arg(arg_expr))
      return raise_math_real_type_error();
    return std::nullopt;
  };
  auto validate_real_args =
    [&](const exprt &lhs_expr, const exprt &rhs_expr) -> std::optional<exprt> {
    if (is_cpp_throw_expr(lhs_expr))
      return lhs_expr;
    if (is_cpp_throw_expr(rhs_expr))
      return rhs_expr;
    if (has_complex_arg(lhs_expr) || has_complex_arg(rhs_expr))
      return raise_math_real_type_error();
    return std::nullopt;
  };

  // Fast dispatch path for math functions that do not need extra
  // domain guards in this layer (e.g., sqrt/log/acos stay in slow path).
  if (args.size() == 1)
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;

    exprt dispatched = dispatch_math(func_name, {arg_expr});
    if (!dispatched.is_nil())
      return dispatched;
  }

  if (args.size() == 2)
  {
    auto [lhs_expr, rhs_expr] = require_two_args();
    if (
      std::optional<exprt> type_error = validate_real_args(lhs_expr, rhs_expr);
      type_error.has_value())

      return *type_error;

    exprt dispatched = dispatch_math(func_name, {lhs_expr, rhs_expr});
    if (!dispatched.is_nil())
      return dispatched;
  }

  // Enforce canonical arity/error behavior for handled names even when
  // args count is wrong, without duplicating per-function dispatch here.
  if (converter_.get_math_handler().is_unary_dispatch_function(func_name))
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    return converter_.get_math_handler().handle(func_name, arg_expr, call_);
  }
  if (converter_.get_math_handler().is_binary_dispatch_function(func_name))
  {
    auto [lhs_expr, rhs_expr] = require_two_args();
    if (
      std::optional<exprt> type_error = validate_real_args(lhs_expr, rhs_expr);
      type_error.has_value())

      return *type_error;
    return converter_.get_math_handler().handle(
      func_name, lhs_expr, rhs_expr, call_);
  }

  if (func_name == "sin")
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    return converter_.get_math_handler().handle_sin(arg_expr, call_);
  }
  else if (func_name == "cos")
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    return converter_.get_math_handler().handle_cos(arg_expr, call_);
  }
  else if (func_name == "exp")
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    return converter_.get_math_handler().handle_exp(arg_expr, call_);
  }
  else if (func_name == "sqrt")
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    arg_expr = converter_.guard_int_to_float(arg_expr, call_);
    // Domain check for sqrt: operand must be >= 0.
    exprt domain_check;
    if (arg_expr.type().is_pointer())
    {
      // A pointer-typed ("any") operand -- e.g. an unannotated parameter
      // bound to a dynamic-list element (#2848) -- has no numeric value,
      // so typecasting it to float builds an FP op over a pointer sort
      // that aborts the SMT backend (get_significand_width; see
      // humaneval/39). Its sign is unknown, so guard the domain error
      // with a nondet condition: both the math-domain-error path and the
      // normal path stay reachable (sound), while handle_sqrt below
      // over-approximates the result as nondet.
      domain_check =
        side_effect_expr_nondett(type_handler_.get_typet("bool", 0));
    }
    else
    {
      // V.3: build the "operand < 0" guard in IREP2.
      expr2tc double_operand;
      migrate_expr(arg_expr, double_operand);
      if (!is_floatbv_type(double_operand))
        double_operand = typecast2tc(double_type2(), double_operand);

      domain_check = migrate_expr_back(
        lessthan2tc(double_operand, gen_zero(double_operand->type)));
    }

    // Create the exception raise as a code expression
    exprt raise_expr = converter_.get_exception_handler().gen_exception_raise(
      "ValueError", "math domain error");
    locationt loc = converter_.get_location_from_decl(call_);
    raise_expr.location() = loc;
    raise_expr.location().user_provided(true);

    // Convert expression to code statement
    code_expressiont raise_code(raise_expr);
    raise_code.location() = loc;

    // Create the guard condition
    code_ifthenelset guard;
    guard.cond() = std::move(domain_check);
    guard.then_case() = std::move(raise_code);
    guard.location() = std::move(loc);
    guard.location().property("skipped");

    // Add the guard to the current block
    converter_.current_block->copy_to_operands(guard);

    // Now compute sqrt (>= 0 enforced above for numeric operands).
    exprt sqrt_result =
      converter_.get_math_handler().handle_sqrt(arg_expr, call_);

    return sqrt_result;
  }
  else if (func_name == "log")
    return handle_math_log();
  else if (func_name == "acos")
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    arg_expr = converter_.guard_int_to_float(arg_expr, call_);
    // Domain check for acos: operand must be in [-1.0, 1.0]
    // (V.3: built in IREP2).
    const type2tc float_type2 = double_type2();
    expr2tc double_operand;
    migrate_expr(arg_expr, double_operand);
    if (!is_floatbv_type(double_operand))
      double_operand = typecast2tc(float_type2, double_operand);

    expr2tc pos_one = gen_one(float_type2);
    expr2tc neg_one = neg2tc(float_type2, pos_one);

    exprt domain_check = migrate_expr_back(or2tc(
      lessthan2tc(double_operand, neg_one),
      greaterthan2tc(double_operand, pos_one)));

    exprt raise_expr = converter_.get_exception_handler().gen_exception_raise(
      "ValueError", "math domain error");
    locationt loc = converter_.get_location_from_decl(call_);
    raise_expr.location() = loc;
    raise_expr.location().user_provided(true);

    code_expressiont raise_code(raise_expr);
    raise_code.location() = loc;

    code_ifthenelset guard;
    guard.cond() = std::move(domain_check);
    guard.then_case() = std::move(raise_code);
    guard.location() = std::move(loc);
    guard.location().property("skipped");

    converter_.current_block->copy_to_operands(guard);

    return converter_.get_math_handler().handle_acos(arg_expr, call_);
  }
  else if (
    math_guard_utils::math_guard_real_general_functions().contains(func_name))
  {
    exprt arg_expr = require_one_arg();
    if (
      std::optional<exprt> type_error = validate_real_arg(arg_expr);
      type_error.has_value())

      return *type_error;
    return handle_general_function_call();
  }
  else if (
    math_guard_utils::math_guard_int_general_functions().contains(func_name))
  {
    exprt throw_expr;
    if (
      math_guard_utils::call_first_cpp_throw_in_args_or_keywords(
        call_, converter_, throw_expr))
      return throw_expr;
    if (call_has_complex())
      return raise_math_int_type_error();
    return handle_general_function_call();
  }
  else if (
    math_guard_utils::math_guard_real_general_twoarg_functions().contains(
      func_name))
  {
    exprt throw_expr;
    if (
      math_guard_utils::call_first_cpp_throw_in_args_or_keywords(
        call_, converter_, throw_expr))
      return throw_expr;
    if (call_has_complex())
      return raise_math_real_type_error();
    return handle_general_function_call();
  }
  else if (func_name == "dist")
  {
    exprt throw_expr;
    if (
      math_guard_utils::call_first_cpp_throw_in_args_or_keywords(
        call_, converter_, throw_expr))
      return throw_expr;
    if (call_has_complex())
      return raise_math_real_type_error();
    auto [lhs_expr, rhs_expr] = require_two_args();
    if (
      std::optional<exprt> type_error = validate_real_args(lhs_expr, rhs_expr);
      type_error.has_value())

      return *type_error;
    // Native handler for tuple arguments; lists use the model
    if (lhs_expr.type().is_struct() && rhs_expr.type().is_struct())
    {
      // If either argument is a constant struct (tuple literal), store it
      // in a temporary local variable so that the GOTO IR has a proper
      // symbol whose address the solver can track.
      auto materialize = [&](exprt &arg) {
        if (arg.is_constant())
        {
          symbolt &tmp =
            converter_.create_tmp_symbol(call_, "$dist_arg$", arg.type(), arg);
          code_declt decl(build_symbol(tmp));
          decl.location() = converter_.get_location_from_decl(call_);
          converter_.current_block->copy_to_operands(decl);
          arg = build_symbol(tmp);
        }
      };
      materialize(lhs_expr);
      materialize(rhs_expr);
      return converter_.get_math_handler().handle_dist(
        lhs_expr, rhs_expr, call_);
    }
    return handle_general_function_call();
  }
  else if (func_name == "fsum")
  {
    exprt throw_expr;
    if (
      math_guard_utils::call_first_cpp_throw_in_args_or_keywords(
        call_, converter_, throw_expr))
      return throw_expr;
    if (call_has_complex())
      return raise_math_real_type_error();
    return handle_general_function_call();
  }
  else if (func_name == "sumprod" || func_name == "prod")
  {
    return handle_general_function_call();
  }

  throw std::runtime_error("Unsupported math function: " + func_name);
}

std::vector<function_call_expr::FunctionHandler>
function_call_expr::get_dispatch_table()
{
  return {
    {[this] { return is_unmodelled_base_instantiation(); },
     [this] -> exprt {
       refuse_unmodelled_base_instance(function_id_.get_class());
     },
     "instantiating a class derived from an unmodelled one"},

    {[this] { return is_module_object_call(); },
     [this] {
       exprt raise = converter_.get_exception_handler().gen_exception_raise(
         "TypeError", "'module' object is not callable");
       raise.location() = converter_.get_location_from_decl(call_);
       return raise;
     },
     "calling a module"},

    {[this] { return is_abstract_instantiation(); },
     [this] { return abstract_instantiation_error(call_); },
     "instantiating an abstract class"},

    // hash() on a non-bytes argument: Python's real hash(), not the
    // consensus spec's bytes-returning one, which only applies to bytes.
    {[this] { return is_generic_hash_call(); },
     [this] { return handle_generic_hash(); },
     "hash() on a non-bytes argument"},

    // Print function
    {[this] { return is_print_call(); },
     [this] { return handle_print(); },
     "print()"},

    // Non-deterministic functions
    {[this] { return is_nondet_call(); },
     [this] { return build_nondet_call(); },
     "nondet functions"},

    // Introspection functions (isinstance, hasattr)
    {[this] { return is_introspection_call(); },
     [this] {
       if (function_id_.get_function() == "isinstance")
         return handle_isinstance();
       else
         return handle_hasattr();
     },
     "isinstance/hasattr"},

    {[this] { return is_getattr_call(); },
     [this] { return handle_getattr(); },
     "getattr()"},

    // Input function
    {[this] { return is_input_call(); },
     [this] { return handle_input(); },
     "input()"},

    // Any function
    {[this] { return is_any_call(); },
     [this] { return handle_any(); },
     "any()"},

    // All function
    {[this] { return is_all_call(); },
     [this] { return handle_all(); },
     "all()"},

    // int.to_bytes()
    {[this] { return is_int_to_bytes_call(); },
     [this] { return handle_int_to_bytes(); },
     "int.to_bytes()"},

    // Zero-arg int methods on a constant literal receiver, e.g.
    // (255).bit_length() / (7).bit_count() / (5).conjugate(). A Name/BinOp
    // receiver already routes through the int operational model; a bare
    // literal is not classified as an int instance, so fold it here.
    {[this] { return is_int_literal_method_call(); },
     [this] { return handle_int_literal_method(); },
     "int-literal method"},

    // float.is_integer() on a constant literal receiver, e.g.
    // (2.0).is_integer(). A Name receiver routes through the float operational
    // model; a bare literal is not classified as a float instance, so fold it.
    {[this] { return is_float_is_integer_literal_call(); },
     [this] { return handle_float_is_integer_literal(); },
     "float.is_integer()"},

    // float.hex() on a constant literal receiver, e.g. (3.5).hex(). A Name
    // receiver has no float OM for hex() and stays unsupported.
    {[this] { return is_float_hex_literal_call(); },
     [this] { return handle_float_hex_literal(); },
     "float.hex()"},

    // Min/Max functions
    {[this] { return is_min_max_call(); },
     [this] {
       const std::string &func_name = function_id_.get_function();
       if (func_name == "min")
         return handle_min_max("min", exprt::i_lt);
       else
         return handle_min_max("max", exprt::i_gt);
     },
     "min/max"},

    // __iter__ on builtin iterables (range, list, tuple, str, set, etc.)
    // Returns the object itself: we model iteration via index-based while
    // loops, so the iterable is the iterator.
    {[this] { return is_iter_on_builtin_call(); },
     [this] { return converter_.get_expr(call_["func"]["value"]); },
     "__iter__ on builtin iterables"},

    // x.__str__() on a built-in scalar (int/float/bool/str) — route to str(x).
    // A user object's __str__ has a class var_type (not a builtin scalar) and
    // falls through to the instance-method path so its definition is used.
    {[this] { return is_str_on_builtin_scalar_call(); },
     [this] { return handle_str_on_builtin_scalar(); },
     "__str__ on builtin scalars"},

    // A method a list, tuple, dict or set display lacks: such a receiver
    // resolves to no class, so the call would read as a null (#13062).
    {[this] { return !display_missing_method_type().empty(); },
     [this] { return raise_has_no_method(display_missing_method_type()); },
     "unknown method on a container display"},

    // Tuple methods (count, index) — matched before list/dict so a tuple
    // receiver doesn't fall through to either.
    {[this] { return is_tuple_method_call(); },
     [this] { return handle_tuple_method(); },
     "tuple methods"},

    // Set methods (add, discard) — matched before list methods so set
    // receivers don't fall through to the list handler.
    {[this] { return is_set_method_call(); },
     [this] { return none_if_assigned(handle_set_method()); },
     "set methods"},

    // A method a list lacks, on an attribute that only ever holds a list.
    {[this] { return is_unknown_method_on_list_attribute(); },
     [this] { return raise_has_no_method("list"); },
     "unknown method on a list attribute"},

    // List methods
    {[this] { return is_list_method_call(); },
     [this] { return none_if_assigned(handle_list_method()); },
     "list methods"},

    // numpy ndarray.astype(dtype)
    {[this] { return is_numpy_astype_call(); },
     [this] { return handle_numpy_astype(); },
     "numpy astype"},

    // Dict class methods (dict.fromkeys), matched before instance-method
    // dispatch
    // The receiver is the class name, not a dict symbol.
    {[this] { return is_dict_class_method_call(); },
     [this] {
       return converter_.get_dict_handler()->handle_dict_fromkeys(call_);
     },
     "dict class methods"},

    // Dict methods
    {[this] { return is_dict_method_call(); },
     [this] { return none_if_assigned(handle_dict_method()); },
     "dict methods"},

    // Math module functions (isnan, isinf)
    {[this] {
       const std::string &func_name = function_id_.get_function();
       return func_name == "__ESBMC_isnan" || func_name == "__ESBMC_isinf";
     },
     [this] { return handle_isnan_isinf(); },
     "isnan/isinf"},

    // cmath.log / cmath.log10: lower directly to complex-safe IR to avoid
    // backend typing mismatches from model-level dispatch.
    {[this] { return is_cmath_log_call(); },
     [this] { return handle_cmath_log_dispatch(); },
     "cmath log/log10"},

    // cmath inverse functions: on pure-imaginary inputs they have an exact
    // closed form, so use a fast path there and delegate every other input to
    // the Python cmath model. asin/atan/asinh/atanh are purely imaginary on
    // the imaginary axis; acos/acosh keep a nonzero real part.
    {[this] { return is_cmath_inverse_call(); },
     [this] { return handle_cmath_inverse_fast_path(); },
     "cmath inverse pure-imag fast path"},

    // Math module functions (sin, cos, sqrt, exp, log, etc.)
    {[this] { return is_math_function_dispatch_call(); },
     [this] { return dispatch_math_call(); },
     "math.sin/cos/sqrt/exp/log/etc"},

    // Math.comb function with type checking
    {[this] { return is_math_comb_call(); },
     [this] { return handle_math_comb(); },
     "math.comb"},

    // divmod function
    {[this] {
       const std::string &func_name = function_id_.get_function();
       return func_name == "divmod";
     },
     [this] { return handle_divmod(); },
     "divmod"},

    // pow() builtin (2- and 3-argument forms)
    {[this] {
       return function_id_.get_function() == "pow" &&
              function_id_.get_prefix() == "py:";
     },
     [this] { return handle_pow(); },
     "pow() builtin"},

    // issubclass() builtin
    {[this] {
       return function_id_.get_function() == "issubclass" &&
              function_id_.get_prefix() == "py:";
     },
     [this] { return handle_issubclass(); },
     "issubclass() builtin"},

    // callable() builtin
    {[this] {
       return function_id_.get_function() == "callable" &&
              function_id_.get_prefix() == "py:";
     },
     [this] { return handle_callable(); },
     "callable() builtin"},

    // typing.get_origin() / typing.get_args() on a plain class
    {[this] { return is_typing_introspection_call(); },
     [this] { return handle_typing_introspection(); },
     "typing.get_origin/get_args"},

    // ascii() builtin
    {[this] {
       return function_id_.get_function() == "ascii" &&
              function_id_.get_prefix() == "py:";
     },
     [this] { return handle_ascii(); },
     "ascii() builtin"},

    // format() builtin — a bare Name call (not the str.format() method).
    {[this] {
       return function_id_.get_function() == "format" &&
              function_id_.get_prefix() == "py:" &&
              call_["func"]["_type"] == "Name";
     },
     [this] { return handle_format(); },
     "format() builtin"},

    // round() builtin function; np.round is the numpy model's.
    {[this] { return is_builtin_name_call("round"); },
     [this] {
       if (call_["args"].empty())
         return converter_.get_exception_handler().gen_exception_raise(
           "TypeError", "round() missing required argument");
       auto arg = call_["args"][0];
       return handle_round(arg);
     },
     "round() builtin"},

    // str(type(x))
    {[this] { return is_str_of_type_call(); },
     [this] { return handle_str_of_type_call(); },
     "str(type())"},

    // type() built-in
    {[this] { return function_id_.get_function() == "type"; },
     [this] { return handle_type_call(); },
     "type()"},

    // repr() built-in — handle complex, delegate rest to general call
    {[this] {
       return function_id_.get_function() == "repr" && !call_["args"].empty();
     },
     [this] { return handle_repr_call(); },
     "repr()"},

    // bytes.fromhex("..") classmethod — fold a constant hex string to bytes
    {[this] {
       return function_id_.get_function() == "fromhex" &&
              get_object_name() == "bytes";
     },
     [this] { return handle_bytes_fromhex(); },
     "bytes.fromhex()"},

    // float.fromhex("0x1.8p3") classmethod — fold the strict hex-float form to
    // a double (the inverse of float.hex()).
    {[this] {
       return function_id_.get_function() == "fromhex" &&
              get_object_name() == "float";
     },
     [this] { return handle_float_fromhex(); },
     "float.fromhex()"},

    {[this] { return function_id_.get_function() == "object"; },
     [this] { return build_fresh_object(); },
     "object()"},

    {[this] { return builds_exception_from_non_str(); },
     [this] { return build_exception_from_message(); },
     "builtin exception from non-str arguments"},

    // Built-in type constructors (int, float, str, bool, etc.)
    {[this] {
       const std::string &func_name = function_id_.get_function();
       return type_utils::is_builtin_type(func_name) ||
              type_utils::is_consensus_type(func_name);
     },
     [this] { return build_constant_from_arg(); },
     "built-in type constructors"},

    // Regex module validation
    {[this] { return is_re_module_call(); },
     [this] {
       exprt validation_result = validate_re_module_args();
       if (!validation_result.is_nil())
         return validation_result;
       route_re_flags_call();

       // If validation passes, handle as general function call
       return handle_general_function_call();
     },
     "re module functions"}};
}

// Whether some class of the program derives from both `a` and `b`.
static bool has_common_subclass(
  const type_handler &th,
  const nlohmann::json &ast,
  const std::string &a,
  const std::string &b)
{
  for (const auto &stmt : ast["body"])
  {
    if (stmt.value("_type", "") != "ClassDef")
      continue;
    const std::string name = stmt.value("name", "");
    if (th.class_derives_from(name, a) && th.class_derives_from(name, b))
      return true;
  }
  return false;
}

std::optional<exprt> function_call_expr::check_explicit_super() const
{
  const nlohmann::json &func = call_["func"];
  if (
    func.value("_type", "") != "Attribute" ||
    func["value"].value("_type", "") != "Call" ||
    func["value"]["func"].value("id", "") != "super" ||
    func["value"]["args"].empty())
    return std::nullopt;

  // In a method of `current`, self is an instance of `current` or of one of
  // its subclasses. super(named, self) is valid only when that instance is a
  // `named`, which holds for every such instance when `current` derives from
  // `named`, and for none when no class derives from both.
  const std::string named = func["value"]["args"][0].value("id", "");
  const std::string &current = converter_.current_classname();
  const nlohmann::json &ast = converter_.ast();
  if (
    current.empty() || !json_utils::is_class(named, ast) ||
    type_handler_.class_derives_from(current, named))
    return std::nullopt;
  if (has_common_subclass(type_handler_, ast, current, named))
    throw std::runtime_error(
      "unsupported: super(" + named + ", self) in class " + current +
      ", where self is a " + named + " only for some subclasses");

  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "TypeError",
    "super(type, obj): obj must be an instance or subtype of type");
  raise.location() = converter_.get_location_from_decl(call_);
  return raise;
}

exprt function_call_expr::get()
{
  if (std::optional<exprt> raise = check_explicit_super())
    return *raise;
  if (std::optional<exprt> number = try_int_of_numpy_scalar())
    return *number;
  if (is_user_def_named_like_builtin())
    return handle_general_function_call();

  // Use dispatch table to handle special function types
  auto dispatch_table = get_dispatch_table();

  for (const auto &handler : dispatch_table)
  {
    if (handler.predicate())
      return handler.handler();
  }

  // General function call handling
  return handle_general_function_call();
}

symbolt *
function_call_expr::find_receiver_symbol(symbol_id &obj_symbol_id) const
{
  const std::string caller = get_object_name();
  // A receiver with no name (`ps[0].m()`) has no symbol: looking one up would
  // find the enclosing function, whose id is what an empty object leaves.
  if (caller.empty())
    return nullptr;
  obj_symbol_id.set_object(caller);
  return converter_.follow_retype_alias(
    converter_.find_symbol(obj_symbol_id.to_string()));
}

// `sum(a)` over a narrow array: Python adds the elements to 0, a weak int, so
// the running total stays at the element's width rather than the reducer's.
std::optional<exprt> function_call_expr::try_builtin_sum_over_numpy_scalars()
{
  const auto &args = call_["args"];
  if (
    function_id_.get_function() != "sum" || args.size() != 1 ||
    args[0].value("_type", "") != "Name" ||
    !try_find_function(converter_.ast()["body"], "sum").empty())
    return std::nullopt;
  const std::string id =
    converter_.resolve_name_symbol_id(args[0].value("id", ""));
  const symbolt *symbol = converter_.symbol_table().find_symbol(id);
  const typet type =
    symbol ? converter_.ns.follow(symbol->get_type()) : typet();
  if (
    !type.is_array() ||
    (!type_utils::is_numpy_scalar_type(type_utils::array_scalar_type(type)) &&
     !type_utils::is_numpy_complex_array(type)))
    return std::nullopt;
  BigInt length;
  if (to_integer(to_array_type(type).size(), length))
    return std::nullopt;
  nlohmann::json total = {{"_type", "Constant"}, {"value", 0}};
  converter_.copy_location_fields_from_decl(call_, total);
  for (long long i = 0; i < length.to_int64(); ++i)
  {
    nlohmann::json index = {{"_type", "Constant"}, {"value", i}};
    nlohmann::json item = {
      {"_type", "Subscript"}, {"value", args[0]}, {"slice", index}};
    nlohmann::json sum = {
      {"_type", "BinOp"},
      {"left", total},
      {"op", {{"_type", "Add"}}},
      {"right", item}};
    converter_.copy_location_fields_from_decl(call_, index);
    converter_.copy_location_fields_from_decl(call_, item);
    converter_.copy_location_fields_from_decl(call_, sum);
    total = std::move(sum);
  }
  return converter_.get_expr(total);
}

// int(x) of a narrow scalar is a Python int, no longer wrapping at the width.
std::optional<exprt> function_call_expr::try_int_of_numpy_scalar()
{
  const auto &args = call_["args"];
  const std::string &function = function_id_.get_function();
  const bool text = function == "str" || function == "repr";
  if (
    (function != "int" && function != "float" && !text) || args.size() != 1 ||
    args[0].value("_type", "") != "Subscript" ||
    json_utils::ast_contains_call(args[0]))
    return std::nullopt;
  const exprt value = converter_.get_expr(args[0]);
  if (text)
  {
    converter_.reject_numpy_scalar_crossing(value.type(), function + "() of");
    return std::nullopt;
  }
  if (is_complex_type(converter_.ns.follow(value.type())))
    throw std::runtime_error(
      "TypeError: " + function + "() of a complex number is not supported");
  if (function != "int" || !type_utils::is_numpy_numeric_element(value.type()))
    return std::nullopt;
  const type2tc kind = scalar_probe_type(value.type());
  if (is_unsignedbv_type(kind) && kind->get_width() == 64)
    throw std::runtime_error(
      "TypeError: int() of a numpy uint64 scalar is not supported");
  return typecast_exprt(value, long_long_int_type());
}

exprt function_call_expr::handle_general_function_call()
{
  // Handle single-argument min/max/sum/sorted by dispatching to typed builtins
  const std::string &func_name = function_id_.get_function();
  std::string actual_func_name = func_name;

  if (std::optional<exprt> numpy_method = try_numpy_tolist_or_inplace_sort())
    return *numpy_method;

  // Fast-path: sorted() over a concrete int/tuple list can be materialized
  // directly in the frontend (see try_fold_sorted), avoiding the runtime
  // list sort/equality model.
  if (std::optional<exprt> folded = try_fold_sorted())
    return *folded;

  // A pure `def f(a): return a` over an array-shaped parameter is inlined
  // to the caller's own argument (see try_fold_identity_array_return):
  // arrays aren't a valid by-value return type yet.
  if (std::optional<exprt> identity = try_fold_identity_array_return())
    return *identity;

  // Skip builtin dispatch if the user imported a function with the same name
  // e.g. "from other import sum" defines a user sum that shadows the builtin
  bool is_user_imported = names_user_function();
  const bool is_numpy_model_call =
    model_path::is_model(function_id_.get_filename(), "numpy.py");

  if (std::optional<exprt> rounded = try_handle_round(is_user_imported))
    return *rounded;

  // Typed-builtin dispatch (min/max/sum/sorted/reversed): may rewrite
  // actual_func_name or early-return an inline mixed-numeric comparison.
  if (
    std::optional<exprt> dispatched = apply_builtin_dispatch(
      actual_func_name, is_user_imported, is_numpy_model_call))
    return *dispatched;

  // Get object symbol
  symbolt *obj_symbol = nullptr;
  symbol_id obj_symbol_id = converter_.create_symbol_id();

  if (call_["func"]["_type"] == "Attribute")
    obj_symbol = find_receiver_symbol(obj_symbol_id);

  // Indirect call through a variable holding a function pointer, e.g.:
  // times3 = make_multiplier(3); times3(4)
  if (std::optional<exprt> indirect = try_indirect_variable_call())
    return *indirect;

  // Same, for a function pointer held in an instance field: `self.cb(x)`.
  if (std::optional<exprt> indirect = try_indirect_member_call())
    return *indirect;

  // Get function symbol id - use actual_func_name for typed dispatch
  std::string func_symbol_id;
  if (actual_func_name != func_name)
  {
    symbol_id modified_function_id = function_id_;
    modified_function_id.set_function(actual_func_name);
    func_symbol_id = modified_function_id.to_string();
  }
  else
    func_symbol_id = function_id_.to_string();

  assert(!func_symbol_id.empty());

  // Find function symbol (O1: use per-call cache to avoid redundant lookups)
  const symbolt *func_symbol = find_callee_symbol(func_symbol_id);

  if (func_symbol == nullptr)
  {
    // The call may have been renamed (a typed variant, a NumPy alias) to a
    // model function left unconverted.
    converter_.refuse_unconverted_model_function(func_symbol_id);
    if (
      std::optional<exprt> resolved = resolve_missing_function_symbol(
        func_symbol, func_symbol_id, obj_symbol, obj_symbol_id))
      return *resolved;
  }

  if (func_symbol != nullptr)
  {
    exprt type_error = call_argument_error(*func_symbol);
    if (!type_error.is_nil())
      return type_error;
  }

  locationt location = converter_.get_location_from_decl(call_);

  code_function_callt call;
  call.location() = location;
  call.function() = build_symbol(*func_symbol);
  const typet &return_type =
    to_code_type(func_symbol->get_type()).return_type();
  call.type() = return_type;

  size_t param_offset =
    bind_call_receiver(call, obj_symbol, func_symbol, location);

  if (
    std::optional<exprt> early =
      positional_arguments_or_raise(call, param_offset, location, func_symbol))
    return *early;

  return finalize_call(call, param_offset, location, func_symbol, obj_symbol);
}

/// The TypeError CPython raises when this method call passes more positional
/// arguments than \p func_symbol accepts (#8385). Only a method declared in
/// the program under verification is checked: an operational model may
/// declare fewer parameters than CPython does, *args takes any surplus, a
/// decorator may rebind the method, and a subclass override may be the one
/// that runs.
std::optional<exprt> function_call_expr::raise_positional_oversupply(
  const symbolt &func_symbol) const
{
  if (function_type_ != FunctionType::InstanceMethod)
    return std::nullopt;

  const symbol_id sid = symbol_id::from_string(func_symbol.id.as_string());
  const std::string &cls = sid.get_class();
  const std::string &method = sid.get_function();
  if (
    sid.get_filename() != converter_.python_file() ||
    !converter_.is_program_file(sid.get_filename()))
    return std::nullopt;

  const nlohmann::json *def = converter_.sole_method_def(cls, method);
  if (
    def == nullptr || !def->value("decorator_list", nlohmann::json()).empty() ||
    !def->at("args").value("vararg", nlohmann::json()).is_null())
    return std::nullopt;

  const nlohmann::json &params = def->at("args");
  const size_t accepted =
    params.value("posonlyargs", nlohmann::json::array()).size() +
    params["args"].size();
  const size_t given = call_["args"].size() + 1;
  if (given <= accepted || converter_.overridden_below(cls, method))
    return std::nullopt;

  std::ostringstream msg;
  msg << cls << "." << method << "() takes " << accepted
      << " positional argument" << (accepted == 1 ? "" : "s") << " but "
      << given << (given == 1 ? " was" : " were") << " given";
  exprt exception = converter_.get_exception_handler().gen_exception_raise(
    "TypeError", msg.str());
  exception.location() = converter_.get_location_from_decl(call_);
  exception.location().user_provided(true);
  return exception;
}

// === handle_general_function_call() decomposition helpers (see expr.h) ===
// Each helper is an extracted, behaviour-preserving slice. A returned value
// is what the caller must return immediately; std::nullopt means "fall
// through", reproducing the original sequential control flow exactly.

std::optional<exprt> function_call_expr::try_materialize_numpy_tolist()
{
  if (
    function_id_.get_function() != "tolist" ||
    call_["func"]["_type"] != "Attribute" || !call_["func"].contains("value"))
    return std::nullopt;

  const nlohmann::json &receiver = call_["func"]["value"];
  if (
    std::optional<exprt> materialized =
      converter_.build_numpy_descriptor_materialized_list(receiver, true))
    return materialized;

  exprt receiver_expr = converter_.get_expr(receiver);
  if (type_handler_.get_array_type_shape(receiver_expr.type()).size() > 2)
    throw std::runtime_error(
      "TypeError: numpy.ndarray.tolist() currently supports rank 1 or 2 "
      "arrays");

  return std::nullopt;
}

static const nlohmann::json *
find_any_all_axis_keyword(const nlohmann::json &call)
{
  if (!call.contains("keywords"))
    return nullptr;
  for (const auto &kw : call["keywords"])
    if (kw.value("arg", "") == "axis")
      return &kw["value"];
  return nullptr;
}

exprt function_call_expr::reduce_any_all_axis_slice(
  const std::vector<exprt> &elems,
  const std::vector<std::size_t> &shape,
  long long normalized_axis,
  std::size_t k,
  ReduceOp op) const
{
  const std::size_t cols = shape[1];
  const std::size_t count = normalized_axis == 0 ? shape[0] : cols;
  const std::size_t first_idx = normalized_axis == 0 ? k : k * cols;
  const std::size_t stride = normalized_axis == 0 ? cols : 1;

  exprt result = compute_element_truthiness(elems[first_idx]);
  for (std::size_t i = 1; i < count; ++i)
    result = combine_truthiness(
      result, compute_element_truthiness(elems[first_idx + (i * stride)]), op);
  return result;
}

exprt function_call_expr::reduce_any_all_rank1(
  const std::vector<exprt> &elems,
  ReduceOp op) const
{
  exprt result = compute_element_truthiness(elems.front());
  for (std::size_t i = 1; i < elems.size(); ++i)
    result =
      combine_truthiness(result, compute_element_truthiness(elems[i]), op);
  return result;
}

void function_call_expr::validate_any_all_axis_shape(
  const std::vector<std::size_t> &shape,
  const std::string &func_name,
  const std::string &qualifier)
{
  const std::size_t rank = shape.size();
  if (rank != 1 && rank != 2)
    throw std::runtime_error(
      "TypeError: " + qualifier + func_name +
      "() axis requires a 1-D or 2-D array");

  if (shape[0] == 0 || (rank == 2 && shape[1] == 0))
    throw std::runtime_error(
      "ValueError: zero-size array to " + qualifier + func_name +
      "() reduction has no identity");
}

std::optional<exprt> function_call_expr::try_reduce_any_all_along_axis(
  const std::string &func_name,
  const std::string &qualifier,
  const std::pair<std::vector<std::size_t>, std::vector<exprt>> &materialized,
  std::size_t positional_offset)
{
  const nlohmann::json *axis_kw = find_any_all_axis_keyword(call_);
  // axis=None (a Constant node whose value is JSON null, not a bare JSON
  // null at this position) means "flatten", falling through to the
  // no-axis path -- axis_kw->is_null() alone never matches that shape, so
  // an explicit axis=None fell into the literal-axis extraction below and
  // threw "requires a literal axis" instead.
  if (
    axis_kw == nullptr || axis_kw->is_null() || is_json_none_literal(*axis_kw))
    return std::nullopt;

  std::optional<long long> axis = try_extract_integer_constant(*axis_kw);
  if (!axis)
    throw std::runtime_error(
      "TypeError: " + qualifier + func_name + "() requires a literal axis");

  if (
    call_["args"].size() > positional_offset ||
    numpy_reducer_has_unsupported_keywords_besides_axis(call_))
    throw std::runtime_error(
      "TypeError: " + qualifier + func_name +
      "() does not support keepdims, where or out arguments yet");

  validate_any_all_axis_shape(materialized.first, func_name, qualifier);
  const std::size_t rank = materialized.first.size();
  const long long normalized = normalize_reducer_axis(*axis, rank);
  const ReduceOp op = func_name == "any" ? ReduceOp::Any : ReduceOp::All;

  if (rank == 1)
    return reduce_any_all_rank1(materialized.second, op);

  const std::size_t out_len =
    normalized == 0 ? materialized.first[1] : materialized.first[0];

  std::vector<exprt> results;
  results.reserve(out_len);
  for (std::size_t k = 0; k < out_len; ++k)
    results.push_back(reduce_any_all_axis_slice(
      materialized.second, materialized.first, normalized, k, op));

  return build_1d_numpy_array_value(results, type_handler_);
}

std::optional<function_call_expr::any_all_receiver>
function_call_expr::resolve_any_all_receiver(const std::string &func_name)
{
  // Method form `a.any(...)`: the receiver is the Attribute's own base and
  // any real argument arrives via keywords (any/all are not in
  // dispatch_rewrite_methods, so unlike sum/mean/..., this call is never
  // normalized into the free-function shape first).
  if (
    auto materialized = converter_.build_numpy_descriptor_materialized_elements(
      call_["func"]["value"],
      "TypeError: numpy.ndarray." + func_name +
        "() currently supports rank 1 or 2 arrays"))
    return any_all_receiver{std::move(*materialized), "numpy.ndarray.", 0};

  // Free-function form `np.any(a, ...)`: the array is the first positional
  // argument instead.
  if (call_["args"].empty())
    return std::nullopt;

  auto materialized = converter_.build_numpy_descriptor_materialized_elements(
    call_["args"][0],
    "TypeError: numpy." + func_name +
      "() currently supports rank 1 or 2 arrays");
  if (!materialized)
    return std::nullopt;

  return any_all_receiver{std::move(*materialized), "numpy.", 1};
}

std::optional<exprt> function_call_expr::try_reduce_numpy_descriptor_method()
{
  const std::string &func_name = function_id_.get_function();
  if (
    (func_name != "any" && func_name != "all") ||
    call_["func"]["_type"] != "Attribute" || !call_["func"].contains("value"))
    return std::nullopt;

  const nlohmann::json &reduced_operand =
    call_["args"].empty() ? call_["func"]["value"] : call_["args"][0];
  if (
    std::optional<exprt> runtime_result =
      python_list(converter_, call_)
        .try_reduce_symbolic_view(func_name, reduced_operand))
    return runtime_result;

  std::optional<any_all_receiver> receiver =
    resolve_any_all_receiver(func_name);
  if (!receiver)
    return std::nullopt;
  const std::string &qualifier = receiver->qualifier;
  const std::size_t positional_offset = receiver->positional_offset;
  const auto &materialized = receiver->materialized;

  if (
    std::optional<exprt> axis_result = try_reduce_any_all_along_axis(
      func_name, qualifier, materialized, positional_offset))
    return axis_result;

  // An "axis" keyword can only still be present here with value None:
  // try_reduce_any_all_along_axis() above already handled (accepted or
  // rejected) any other axis value, returning nullopt for axis=None
  // specifically -- meaning "flatten", which is exactly the fallback below.
  // numpy_reducer_has_unsupported_keywords_besides_axis() already tolerates
  // an axis keyword for that reason; reuse it instead of rejecting every
  // keyword unconditionally.
  if (
    call_["args"].size() > positional_offset ||
    numpy_reducer_has_unsupported_keywords_besides_axis(call_))
    throw std::runtime_error(
      "TypeError: " + qualifier + func_name +
      "() does not support axis, keepdims, where or out arguments yet");

  const std::vector<exprt> &elems = materialized.second;
  if (elems.empty())
    return func_name == "all" ? migrate_expr_back(gen_true_expr())
                              : migrate_expr_back(gen_false_expr());

  const ReduceOp op = func_name == "any" ? ReduceOp::Any : ReduceOp::All;
  exprt result = compute_element_truthiness(elems.front());
  for (std::size_t i = 1; i < elems.size(); ++i)
    result =
      combine_truthiness(result, compute_element_truthiness(elems[i]), op);
  return result;
}

void function_call_expr::reject_numpy_sort_write_through_view(
  const nlohmann::json &receiver_node) const
{
  if (receiver_node.value("_type", "") != "Name")
    return;

  const std::string root_id =
    converter_.resolve_name_symbol_id(receiver_node["id"].get<std::string>());
  if (!root_id.empty() && converter_.is_tracked_numpy_view_id(root_id))
    throw std::runtime_error(
      "TypeError: numpy.ndarray.sort() does not support writing through a "
      "numpy view yet");
}

long long function_call_expr::extract_numpy_inplace_sort_axis() const
{
  // axis is positional-or-keyword in numpy's ndarray.sort(); a(0) and
  // a(axis=0) must both resolve to the same value, and supplying both is a
  // TypeError rather than the keyword silently winning.
  const nlohmann::json *axis_node = nullptr;
  if (!call_["args"].empty())
    axis_node = &call_["args"][0];

  if (call_.contains("keywords"))
  {
    for (const auto &kw : call_["keywords"])
    {
      if (
        kw["_type"] != "keyword" || kw["arg"].is_null() || kw["arg"] != "axis")
        continue;

      if (axis_node != nullptr)
        throw std::runtime_error(
          "TypeError: numpy.ndarray.sort() got multiple values for argument "
          "'axis'");
      axis_node = &kw["value"];
    }
  }

  if (axis_node == nullptr)
    return -1;

  numeric_value axis_value;
  if (
    !try_extract_numeric_constant(*axis_node, axis_value) || !axis_value.is_int)
    throw std::runtime_error(
      "TypeError: numpy.ndarray.sort() axis must be a literal integer");
  return axis_value.int_value;
}

std::optional<exprt> function_call_expr::try_numpy_inplace_sort()
{
  if (
    function_id_.get_function() != "sort" ||
    call_["func"]["_type"] != "Attribute" || !call_["func"].contains("value"))
    return std::nullopt;

  const nlohmann::json &receiver_node = call_["func"]["value"];
  auto materialized = converter_.build_numpy_descriptor_materialized_elements(
    receiver_node,
    "TypeError: numpy.ndarray.sort() currently supports rank 1 or 2 arrays");
  if (!materialized)
    return std::nullopt;

  // Writing through a copied view is rejected everywhere else this call
  // shape mutates (fill()/the bare-statement form of sort() itself); this
  // is the same check, reused so the assignment/expression-value form
  // (`x = row.sort()`) is rejected identically instead of falling through
  // to materialize and sort the copy's own storage.
  converter_.reject_numpy_view_mutating_method_call(call_);

  reject_numpy_sort_write_through_view(receiver_node);

  if (call_.contains("keywords"))
    for (const auto &kw : call_["keywords"])
    {
      if (kw.value("arg", std::string()) == "kind")
        validate_numpy_sort_kind_keyword_value(kw["value"], "ndarray.sort");
      else if (kw.value("arg", std::string()) == "stable")
        validate_numpy_stable_bool_keyword_value(kw["value"], "ndarray.sort");
    }

  // One positional argument (the axis) is accepted; extra positional args
  // and keywords besides axis=/kind=/stable= are rejected ahead of the shape
  // check so a 2-D receiver called with an unsupported argument reports the
  // argument error, matching argsort()/searchsorted()'s own validation
  // order in this file.
  if (
    call_["args"].size() > 1 || numpy_reducer_has_unsupported_keywords_besides(
                                  call_, {"axis", "kind", "stable"}))
    throw std::runtime_error(
      "TypeError: numpy.ndarray.sort() does not support kind or order "
      "arguments yet");

  const long long axis = extract_numpy_inplace_sort_axis();

  std::vector<exprt> elems = materialized->second;
  if (elems.empty())
    return gen_zero(none_type()); // sorting an empty array is a no-op

  if (elems.size() > max_numpy_sort_elements)
    throw std::runtime_error(
      "TypeError: numpy.ndarray.sort() currently supports arrays up to " +
      std::to_string(max_numpy_sort_elements) + " elements");

  const typet elem_type = elems.front().type();
  exprt sorted_value = build_numpy_sort_or_argsort_result(
    converter_,
    type_handler_,
    materialized->first,
    std::move(elems),
    /*flatten=*/false,
    axis,
    /*want_indices=*/false,
    elem_type);

  exprt receiver = converter_.get_expr(receiver_node);
  if (
    !receiver.is_symbol() || !converter_.ns.follow(receiver.type()).is_array())
    throw std::runtime_error(
      "TypeError: numpy.ndarray.sort() requires a named array variable");

  code_assignt assign(receiver, sorted_value);
  assign.location() = converter_.get_location_from_decl(call_);
  converter_.add_instruction(assign);

  return gen_zero(none_type()); // sort() mutates in place, returns None
}

std::optional<exprt> function_call_expr::try_numpy_tolist_or_inplace_sort()
{
  if (std::optional<exprt> materialized = try_materialize_numpy_tolist())
    return materialized;
  if (std::optional<exprt> summed = try_builtin_sum_over_numpy_scalars())
    return summed;
  return try_numpy_inplace_sort();
}

std::optional<exprt> function_call_expr::try_fold_sorted()
{
  if (
    function_id_.get_function() != "sorted" || names_user_function() ||
    call_["args"].size() != 1)
    return std::nullopt;

  bool fast_path_reverse = false;
  bool fast_path_ok = true;
  if (call_.contains("keywords"))
  {
    for (const auto &kw : call_["keywords"])
    {
      if (kw.value("arg", "") != "reverse")
      {
        fast_path_ok = false;
        break;
      }
      exprt v = converter_.get_expr(kw["value"]);
      if (!v.is_constant())
      {
        fast_path_ok = false;
        break;
      }
      fast_path_reverse = v.is_true();
    }
  }

  if (!fast_path_ok)
    return std::nullopt;

  // `sorted(d)` lowers to `sorted(d.keys())`, whose argument is a call rather
  // than a named list, so resolve the dict's internal keys list directly.
  // Without it the fold declines and the generic path retypes tuple keys as
  // int, which a later `u, v = key` cannot unpack.
  std::string list_id = dict_keys_list_id_for_call(call_["args"][0]);

  if (list_id.empty())
  {
    exprt list_arg = converter_.get_expr(call_["args"][0]);
    if (!list_arg.is_symbol())
      return std::nullopt;
    list_id = list_arg.identifier().as_string();
  }
  refuse_skipped_ordering(list_id);

  const size_t map_size = converter_.get_element_type_registry().size(list_id);
  if (map_size == 0 || map_size > 32)
    return std::nullopt;

  if (auto r = fold_sorted_int_list(list_id, map_size, fast_path_reverse))
    return r;
  if (
    auto r = fold_sorted_constant_tuples(list_id, map_size, fast_path_reverse))
    return r;
  return fold_sorted_symbolic_tuples(list_id, map_size, fast_path_reverse);
}

/// The parser's literal for @p value, which --ir does not limit to 64 bits: a
/// negative int is UnaryOp(USub, Constant(|v|)), since a bare negative Constant
/// nested in a tuple takes a slow conversion path. -2**63 stays one Constant,
/// as its magnitude does not fit 64 bits.
static nlohmann::json int_literal_node(
  const python_converter &converter,
  const nlohmann::json &call,
  const BigInt &value)
{
  nlohmann::json node = {{"_type", "Constant"}, {"kind", nullptr}};
  if (value < 0 && value != -BigInt::power2(63))
    node = {
      {"_type", "UnaryOp"},
      {"op", {{"_type", "USub"}}},
      {"operand", int_literal_node(converter, call, -value)}};
  else if (value.is_int64())
    node["value"] = value.to_int64();
  else
  {
    node["value"] = nullptr;
    node["_bigint"] = integer2string(value);
  }
  converter.copy_location_fields_from_decl(call, node);
  return node;
}

/// The internal keys-list symbol of the dict `<name>.keys()` reads, or empty
/// when the argument is not that shape or the dict has no literal keys list.
std::string
function_call_expr::dict_keys_list_id_for_call(const nlohmann::json &arg) const
{
  if (
    !arg.is_object() || arg.value("_type", "") != "Call" ||
    !arg.contains("func") || !arg["func"].is_object() ||
    arg["func"].value("_type", "") != "Attribute" ||
    arg["func"].value("attr", "") != "keys" || !arg["func"].contains("value") ||
    arg["func"]["value"].value("_type", "") != "Name")
    return {};

  const std::string dict_id = converter_.resolve_name_symbol_id(
    arg["func"]["value"]["id"].get<std::string>());
  if (dict_id.empty())
    return {};

  return python_dict_handler::get_internal_list_id(dict_id, true);
}

std::optional<exprt> function_call_expr::fold_sorted_int_list(
  const std::string &list_id,
  size_t map_size,
  bool fast_path_reverse) const
{
  struct sortable_elem
  {
    BigInt key;
    size_t pos;
  };

  std::vector<sortable_elem> elems;
  elems.reserve(map_size);
  bool all_constant_ints = true;

  for (size_t i = 0; i < map_size; ++i)
  {
    const std::string elem_id =
      converter_.get_element_type_registry().element_id(list_id, i);
    if (elem_id.empty())
    {
      all_constant_ints = false;
      break;
    }

    const symbolt *elem_sym = converter_.find_symbol(elem_id);
    if (
      !elem_sym || !elem_sym->get_value().is_constant() ||
      !(is_signedbv_type(migrate_symbol_type(*elem_sym)) ||
        is_unsignedbv_type(migrate_symbol_type(*elem_sym))))
    {
      all_constant_ints = false;
      break;
    }

    BigInt key = binary2integer(elem_sym->get_value().value().c_str(), true);
    elems.push_back({key, i});
  }

  if (all_constant_ints)
  {
    std::stable_sort(
      elems.begin(),
      elems.end(),
      [](const sortable_elem &a, const sortable_elem &b) {
        if (a.key == b.key)
          return a.pos < b.pos;
        return a.key < b.key;
      });

    if (fast_path_reverse)
      std::reverse(elems.begin(), elems.end());

    nlohmann::json sorted_list;
    sorted_list["_type"] = "List";
    sorted_list["elts"] = nlohmann::json::array();
    converter_.copy_location_fields_from_decl(call_, sorted_list);
    for (const auto &elem : elems)
      sorted_list["elts"].push_back(
        int_literal_node(converter_, call_, elem.key));

    python_list sorted_list_expr(converter_, sorted_list);
    return sorted_list_expr.get();
  }
  return std::nullopt;
}

/// Fold a constant integer component, following symbols, unary minus and
/// widening typecasts.
bool function_call_expr::eval_const_int(const exprt &e, BigInt &out) const
{
  if (e.is_constant())
  {
    const type2tc kind = scalar_probe_type(e.type());
    if (!is_bv_type(kind) && !is_bool_type(kind))
      return false;
    out = binary2integer(
      to_constant_expr(e).value().c_str(), is_signedbv_type(kind));
    return true;
  }
  if (e.is_symbol())
  {
    const symbolt *s = converter_.find_symbol(e.identifier().as_string());
    return s && eval_const_int(s->get_value(), out);
  }
  // A negative literal reaches here as unary-minus over a constant
  // (the parser emits UnaryOp(USub, Constant(n))); a widened literal
  // as a typecast. Fold both.
  if (e.id() == "unary-" && e.operands().size() == 1)
  {
    if (!eval_const_int(e.op0(), out))
      return false;
    out = -out;
    return true;
  }
  if (e.id() == "typecast" && e.operands().size() == 1)
    return eval_const_int(e.op0(), out);
  return false;
}

/// Fold a constant str component. A Python str is a char array, so its
/// constant form is an array of character constants (#6883).
bool function_call_expr::eval_const_str(const exprt &e, std::string &out) const
{
  if (e.is_symbol())
  {
    const symbolt *sym = converter_.find_symbol(e.identifier().as_string());
    return sym && eval_const_str(sym->get_value(), out);
  }
  if (e.id() == "typecast" && e.operands().size() == 1)
    return eval_const_str(e.op0(), out);
  if (!e.type().is_array())
    return false;
  if (
    !is_byte_type(scalar_probe_type(e.type().subtype())) ||
    e.operands().empty())
    return false;
  out.clear();
  for (const exprt &c : e.operands())
  {
    if (!c.is_constant())
      return false;
    BigInt v = binary2integer(
      to_constant_expr(c).value().c_str(),
      is_signedbv_type(python_expr::scalar_probe_type(c.type())));
    if (v == 0)
      break;
    out.push_back(static_cast<char>(v.to_int64()));
  }
  return true;
}

std::optional<exprt> function_call_expr::fold_sorted_constant_tuples(
  const std::string &list_id,
  size_t map_size,
  bool fast_path_reverse) const
{
  // Concrete tuple path: a literal list of constant integer tuples
  // (e.g. sorted([(3,1),(1,2)])). The runtime tuple-sort model retypes
  // elements as int; sort here at convert time and rebuild a list of
  // tuple literals so the element type is preserved and verification is
  // cheap. Symbolic tuple lists fall through (still unsupported).

  // One tuple component: an integer or a string, ordered as Python orders
  // tuples, lexicographically component by component.
  struct comp_key
  {
    bool is_str = false;
    BigInt i;
    std::string s;

    bool operator<(const comp_key &o) const
    {
      return is_str ? s < o.s : i < o.i;
    }
    bool operator==(const comp_key &o) const
    {
      return is_str == o.is_str && (is_str ? s == o.s : i == o.i);
    }
  };

  struct sortable_tuple
  {
    std::vector<comp_key> key;
    size_t pos;
  };
  std::vector<sortable_tuple> telems;
  bool all_constant_tuples = true;
  size_t arity = 0;

  for (size_t i = 0; i < map_size && all_constant_tuples; ++i)
  {
    const std::string elem_id =
      converter_.get_element_type_registry().element_id(list_id, i);
    const symbolt *elem_sym =
      elem_id.empty() ? nullptr : converter_.find_symbol(elem_id);
    exprt val = elem_sym ? elem_sym->get_value() : exprt();
    while (val.is_symbol())
    {
      const symbolt *s = converter_.find_symbol(val.identifier().as_string());
      if (!s)
        break;
      val = s->get_value();
    }
    if (
      !elem_sym ||
      !converter_.get_tuple_handler().is_tuple_type(elem_sym->get_type()) ||
      val.id() != "struct" || val.operands().empty())
    {
      all_constant_tuples = false;
      break;
    }
    if (i == 0)
      arity = val.operands().size();
    else if (val.operands().size() != arity)
    {
      all_constant_tuples = false;
      break;
    }
    std::vector<comp_key> key;
    for (const auto &comp : val.operands())
    {
      comp_key k;
      BigInt v;
      std::string t;
      if (eval_const_int(comp, v))
        k.i = v;
      else if (eval_const_str(comp, t))
      {
        k.is_str = true;
        k.s = t;
      }
      else
      {
        all_constant_tuples = false;
        break;
      }
      // Python raises TypeError comparing int with str, so a column that is
      // not uniformly one or the other must not be folded.
      if (
        !telems.empty() && key.size() < telems[0].key.size() &&
        telems[0].key[key.size()].is_str != k.is_str)
      {
        all_constant_tuples = false;
        break;
      }
      key.push_back(k);
    }
    if (!all_constant_tuples)
      break;
    telems.push_back({std::move(key), i});
  }

  if (all_constant_tuples && !telems.empty())
  {
    std::stable_sort(
      telems.begin(),
      telems.end(),
      [](const sortable_tuple &a, const sortable_tuple &b) {
        if (a.key == b.key)
          return a.pos < b.pos;
        return a.key < b.key; // lexicographic on the component vector
      });
    if (fast_path_reverse)
      std::reverse(telems.begin(), telems.end());

    nlohmann::json sorted_list;
    sorted_list["_type"] = "List";
    sorted_list["elts"] = nlohmann::json::array();
    converter_.copy_location_fields_from_decl(call_, sorted_list);
    for (const auto &te : telems)
    {
      nlohmann::json tup;
      tup["_type"] = "Tuple";
      tup["elts"] = nlohmann::json::array();
      converter_.copy_location_fields_from_decl(call_, tup);
      for (const comp_key &ck : te.key)
      {
        if (ck.is_str)
        {
          nlohmann::json scst;
          scst["_type"] = "Constant";
          scst["value"] = ck.s;
          scst["kind"] = nullptr;
          converter_.copy_location_fields_from_decl(call_, scst);
          tup["elts"].push_back(scst);
          continue;
        }
        tup["elts"].push_back(int_literal_node(converter_, call_, ck.i));
      }
      sorted_list["elts"].push_back(tup);
    }

    python_list sorted_list_expr(converter_, sorted_list);
    return sorted_list_expr.get();
  }
  return std::nullopt;
}

std::optional<exprt> function_call_expr::fold_sorted_symbolic_tuples(
  const std::string &list_id,
  size_t map_size,
  bool fast_path_reverse)
{
  // Symbolic tuple path: a list of tuples whose components may be
  // symbolic (e.g. sorted([(a, b), (b, a)])). The runtime sort model
  // compares the tuple storage as reinterpreted integers — not
  // Python's lexicographic order — and retypes the result elements as
  // int. Instead emit a convert-time oblivious sorting network
  // (selection sort) that compares tuples lexicographically and
  // selects elements with ite, producing a correctly ordered list
  // whose elements keep their tuple type. Bounded to a small length to
  // keep the ite trees manageable.
  if (map_size > 16)
    return std::nullopt;
  std::vector<exprt> vals;
  vals.reserve(map_size);
  bool all_tuples = true;
  typet tuple_type;
  for (size_t i = 0; i < map_size; ++i)
  {
    const std::string elem_id =
      converter_.get_element_type_registry().element_id(list_id, i);
    const symbolt *elem_sym =
      elem_id.empty() ? nullptr : converter_.find_symbol(elem_id);
    if (
      !elem_sym ||
      !converter_.get_tuple_handler().is_tuple_type(elem_sym->get_type()))
    {
      all_tuples = false;
      break;
    }
    // Heterogeneous tuples (different arity/component types) are left
    // to the model; a homogeneous list is the sortable case.
    if (i == 0)
      tuple_type = elem_sym->get_type();
    else if (elem_sym->get_type() != tuple_type)
    {
      all_tuples = false;
      break;
    }
    vals.push_back(build_symbol(*elem_sym));
  }

  if (all_tuples && vals.size() == map_size && map_size > 0)
  {
    const locationt loc = converter_.get_location_from_decl(call_);
    // Materialize a value into a fresh temp symbol so later
    // comparisons reference the symbol rather than a nested ite tree.
    // exprt has value semantics (no subexpression sharing), so
    // threading raw ite trees through the network would blow up
    // exponentially in the number of compare-exchanges.
    auto materialize = [&](const exprt &value) -> exprt {
      symbolt &tmp =
        converter_.create_tmp_symbol(call_, "$sort_tmp$", value.type(), value);
      code_declt decl(build_symbol(tmp));
      decl.copy_to_operands(value);
      decl.location() = loc;
      converter_.add_instruction(decl);
      return build_symbol(tmp);
    };

    // Each compare-exchange puts the smaller (or larger, when
    // reverse=True) tuple at the earlier slot. This selection-sort
    // network is not stable, but stability is moot here: the
    // comparison is over the whole tuple, so two elements that
    // compare equal are bit-identical and reordering them is
    // unobservable. (Do not reuse this network for a partial-key
    // sort, where ties would be distinguishable.)
    const std::string cmp_op = fast_path_reverse ? "Gt" : "Lt";
    bool network_ok = true;
    for (size_t i = 0; i < vals.size() && network_ok; ++i)
    {
      for (size_t j = i + 1; j < vals.size(); ++j)
      {
        exprt a = vals[j];
        exprt b = vals[i];
        exprt cond = converter_.handle_tuple_operations(cmp_op, a, b, call_);
        if (cond.is_nil() || !is_bool_type(scalar_probe_type(cond.type())))
        {
          network_ok = false; // non-orderable components
          break;
        }
        exprt old_i = vals[i];
        exprt old_j = vals[j];
        vals[i] = materialize(build_if(cond, old_j, old_i));
        vals[j] = materialize(build_if(cond, old_i, old_j));
      }
    }

    if (network_ok)
    {
      python_list result(converter_, call_);
      return result.build_list_from_exprs(vals);
    }
  }
  return std::nullopt;
}

std::optional<exprt> function_call_expr::try_fold_identity_array_return()
{
  std::optional<nlohmann::json> ret_val =
    converter_.select_return_value_for_call(call_);
  if (!ret_val)
    return std::nullopt;
  if (!converter_.return_value_uses_call_argument(*ret_val, call_))
    return std::nullopt;

  nlohmann::json substituted =
    converter_.substitute_call_arguments(*ret_val, call_);
  exprt ret_expr = converter_.get_expr(substituted);
  const typet &arg_type = converter_.ns.follow(ret_expr.type());
  typet element_candidate;
  if (arg_type.is_array())
    element_candidate = arg_type;
  else if (arg_type.is_pointer())
    element_candidate = converter_.ns.follow(arg_type.subtype());

  if (!element_candidate.is_array())
    return std::nullopt;

  // Strings are also modelled as char arrays in this codebase; restrict this
  // fold to numpy-shaped (non-char) arrays so plain `def f(s): return s`
  // string passthroughs -- already handled correctly elsewhere -- are left
  // to their existing path.
  typet innermost = converter_.ns.follow(element_candidate);
  while (innermost.is_array())
    innermost = converter_.ns.follow(to_array_type(innermost).subtype());
  if (
    type_utils::is_char_storage(innermost) &&
    !type_utils::is_numpy_string_array(element_candidate))
    return std::nullopt;

  return ret_expr;
}

std::optional<exprt> function_call_expr::try_handle_round(bool is_user_imported)
{
  const std::string &func_name = function_id_.get_function();
  const bool has_user_round =
    !try_find_function(converter_.ast()["body"], func_name).empty();
  if (
    func_name == "round" && call_.contains("func") &&
    call_["func"].value("_type", "") == "Name" && !has_user_round &&
    !is_user_imported)
  {
    if (call_["args"].empty())
      return converter_.get_exception_handler().gen_exception_raise(
        "TypeError", "round() missing required argument");
    auto arg = call_["args"][0];
    return handle_round(arg);
  }
  return std::nullopt;
}

/// Reaching the runtime model means the preprocessor could not fold the call,
/// and the model has no key parameter -- the key is dropped, which silently
/// reorders the result (sorted([a, a + 1], key=lambda v: -v) then reports a
/// spurious counterexample). Refuse instead of answering wrongly.
static void reject_unfoldable_key(
  const nlohmann::json &call,
  const std::string &func_name,
  bool is_sorted_min_max)
{
  if (!is_sorted_min_max || !call.contains("keywords"))
    return;

  for (const auto &kw : call["keywords"])
    if (kw.value("arg", "") == "key")
      throw std::runtime_error(
        func_name +
        "() with key= is only supported over a constant iterable; here "
        "the key function cannot be applied and would be ignored");
}

// A str variable is passed as &s[0]: a later rebinding to a str of another
// length retypes it to char*, and &s would then name the pointer itself.
// An array argument with no object to take the address of: a constant, or a
// str conditional expression.
static bool is_value_only_array(const exprt &arg)
{
  return arg.is_constant() ||
         (arg.id() == "if" && type_utils::is_string_type(arg.type()));
}

exprt array_argument_address(const exprt &arg)
{
  // build_address_of drops the tag that tells bytes from a numpy array.
  if (type_utils::is_bytes_array(arg.type()))
    return address_of_exprt(arg);
  if (!arg.is_symbol() || !type_utils::is_string_type(arg.type()))
    return build_address_of(arg);
  return build_address_of(build_index(arg, from_integer(0, size_type())));
}

// Suffix naming the models/random.py variant for an element type, matching the
// min/max/sorted convention in models/builtins.py: integers keep the base name.
static std::string random_element_suffix(const typet &elem_type)
{
  if (is_floatbv_type(scalar_probe_type(elem_type)))
    return "_float";
  if (type_utils::is_string_type(elem_type))
    return "_str";
  return "";
}

std::optional<exprt>
function_call_expr::fold_random_choice_over_tuple(const exprt &seq)
{
  const typet &seq_type = converter_.ns.follow(seq.type());
  if (!tuple_handler::is_tuple_type(seq_type))
    return std::nullopt;

  tuple_handler &tuples = converter_.get_tuple_handler();

  const struct_typet &tuple_type = to_struct_type(seq_type);
  const struct_typet::componentst &members = tuple_type.components();
  if (members.empty())
    throw std::runtime_error("random.choice(): empty tuple");

  // The conditional below carries one type, so members of differing types
  // would be coerced to the first one's and every later comparison against the
  // result would silently answer against the wrong type. Compare the types
  // themselves: an int and a None both map to the same element-type suffix,
  // and folding those together proved `c is not None` on a tuple holding None.
  const typet &first = converter_.ns.follow(members.front().type());
  for (const auto &member : members)
    if (converter_.ns.follow(member.type()) != first)
      throw std::runtime_error("random.choice(): unsupported mixed-type tuple");

  exprt result = tuples.get_tuple_element(seq, tuple_type, members.size() - 1);
  if (members.size() == 1)
    return result;

  // The index is only compared, never used to address memory, so it needs no
  // range assumption: the final else arm makes every out-of-range value pick
  // the last member, leaving the result's value set exactly the tuple's
  // members -- which is what choice() promises.
  locationt loc = converter_.get_location_from_decl(call_);
  exprt idx = build_symbol(
    converter_.create_tmp_symbol(call_, "$choice_idx$", int_type(), exprt()));
  code_declt decl(idx);
  decl.location() = loc;
  converter_.add_instruction(decl);
  code_assignt assign(idx, side_effect_expr_nondett(int_type()));
  assign.location() = loc;
  converter_.add_instruction(assign);

  for (size_t i = members.size() - 1; i-- > 0;)
    result = if_exprt(
      equality_exprt(idx, from_integer(BigInt(i), idx.type())),
      tuples.get_tuple_element(seq, tuple_type, i),
      result);
  return result;
}

std::string function_call_expr::random_sequence_suffix(
  const exprt &seq,
  const std::string &func_name)
{
  // A str is a sequence of one-character strings, not a list, so it has its
  // own variant rather than an element-type suffix.
  if (type_utils::is_string_type(seq.type()))
    return "_chars";

  // homogeneous_element_type throws, naming func_name, when the elements mix
  // incompatibly -- which is the diagnostic an unmodelled list should get.
  if (seq.is_symbol())
    return random_element_suffix(
      converter_.get_element_type_registry().homogeneous_element_type(
        seq.identifier().as_string(), func_name));

  // A tuple reaching here is a sample() call: no model parameter can name one
  // arity and one member type, and the list model would raise a spurious
  // memory-safety claim on it, so report it.
  if (tuple_handler::is_tuple_type(converter_.ns.follow(seq.type())))
    throw std::runtime_error(
      "random." + func_name + "(): unsupported sequence type 'tuple'");

  // Anything else -- a call result, say -- keeps the base model it had before
  // this dispatch existed. Erroring here would turn a verdict into no verdict
  // on programs that already verified.
  return "";
}

// Whether every tuple member is numeric, setting @p any_float when at least
// one is a float. Non-numeric members (nested tuples, strings -- a TypeError in
// CPython anyway) leave the tuple unfoldable.
static bool tuple_members_are_numeric(
  const struct_typet::componentst &members,
  const namespacet &ns,
  bool &any_float)
{
  any_float = false;
  for (const auto &member : members)
  {
    const type2tc kind = scalar_probe_type(ns.follow(member.type()));
    if (is_fractional_type(kind))
      any_float = true;
    else if (!type_utils::is_number_type(kind))
      return false;
  }
  return true;
}

// sum() over a tuple: the sum/sum_float models iterate a *list* representation
// that a tuple struct does not have, so they return garbage
// (e.g. sum((1, 2, 3)) != 6). Fold the tuple's members directly with '+',
// promoting to double when any member is float so mixed int/float tuples keep
// Python semantics (sum((1, 2.5, 3)) == 6.5).
std::optional<exprt> function_call_expr::fold_sum_over_tuple(
  bool is_user_imported,
  bool is_numpy_model_call)
{
  const std::string &func_name = function_id_.get_function();
  const size_t n_args = call_["args"].size();
  if (
    func_name != "sum" || is_user_imported || is_numpy_model_call ||
    (n_args != 1 && n_args != 2) ||
    !try_find_function(converter_.ast()["body"], func_name).empty())
    return std::nullopt;

  exprt arg = converter_.get_expr(call_["args"][0]);
  const typet &arg_type = converter_.ns.follow(arg.type());
  if (!tuple_handler::is_tuple_type(arg_type))
    return std::nullopt;

  const struct_typet::componentst &members =
    to_struct_type(arg_type).components();
  bool any_float = false;
  if (!tuple_members_are_numeric(members, converter_.ns, any_float))
    return std::nullopt;

  const type2tc sum_type = any_float ? double_type2() : long_long_int_type2();

  expr2tc acc;
  if (n_args == 2)
  {
    migrate_expr(converter_.get_expr(call_["args"][1]), acc);
    if (acc->type != sum_type)
      acc = typecast2tc(sum_type, acc);
  }
  else
    acc = gen_zero(sum_type);

  for (const auto &member : members)
  {
    expr2tc value = build_member2(arg, member.get_name(), member.type());
    if (value->type != sum_type)
      value = typecast2tc(sum_type, value);
    acc = add2tc(sum_type, acc, value);
  }
  return migrate_expr_back(acc);
}

std::optional<exprt>
function_call_expr::build_mixed_numeric_call(const std::string &list_id)
{
  const std::string &func_name = function_id_.get_function();
  if (
    (func_name != "sorted" && func_name != "min" && func_name != "max") ||
    !sorts_mixed_numeric(list_id))
    return std::nullopt;
  if (func_name == "sorted")
    return sort_mixed_numeric_literal();
  return select_mixed_numeric_literal(func_name == "max");
}

namespace
{
// A numeric constant of a list literal: an int, or a finite float.
struct numeric_constant
{
  bool is_int;
  long long int_value;
  double float_value;
};

// An int constant, negated when @p negated. An int beyond long long, or a
// negative one under negation, is refused.
std::optional<numeric_constant>
int_constant_of(const nlohmann::json &value, bool negated)
{
  if (
    !value.is_number_integer() ||
    (value.is_number_unsigned() &&
     value.get<unsigned long long>() >
       static_cast<unsigned long long>(std::numeric_limits<long long>::max())))
    return std::nullopt;
  const long long i = value.get<long long>();
  if (negated && i < 0)
    return std::nullopt;
  return numeric_constant{true, negated ? -i : i, 0.0};
}

std::optional<numeric_constant> numeric_constant_of(const nlohmann::json &elt)
{
  const bool negated = elt.value("_type", "") == "UnaryOp" &&
                       elt["op"].value("_type", "") == "USub";
  const nlohmann::json &node = negated ? elt["operand"] : elt;
  if (node.value("_type", "") != "Constant")
    return std::nullopt;
  const nlohmann::json &value = node["value"];
  if (value.is_number_float())
  {
    const double f = negated ? -value.get<double>() : value.get<double>();
    if (!std::isfinite(f))
      return std::nullopt;
    return numeric_constant{false, 0, f};
  }
  if (value.is_boolean() && !negated)
    return numeric_constant{true, value.get<bool>() ? 1 : 0, 0.0};
  return int_constant_of(value, negated);
}

// Python's exact comparison of an int with a finite float. A double of
// magnitude 2^53 or more is integral, so it compares as an integer. Below
// that, converting the int to double keeps the order, and only an int of
// magnitude below 2^53, which converts exactly, can compare equal.
int compare_int_float(long long i, double f)
{
  const double two_63 = 9223372036854775808.0;
  if (std::fabs(f) < 9007199254740992.0)
  {
    const double d = static_cast<double>(i);
    return (d > f) - (d < f);
  }
  if (f >= two_63)
    return -1;
  if (f < -two_63)
    return 1;
  const long long g = static_cast<long long>(f);
  return (i > g) - (i < g);
}

bool numeric_less(const numeric_constant &a, const numeric_constant &b)
{
  if (a.is_int && b.is_int)
    return a.int_value < b.int_value;
  if (!a.is_int && !b.is_int)
    return a.float_value < b.float_value;
  if (a.is_int)
    return compare_int_float(a.int_value, b.float_value) < 0;
  return compare_int_float(b.int_value, a.float_value) > 0;
}

// The constant reverse= of a sorted() call; throws for any other keyword.
bool constant_reverse_keyword(const nlohmann::json &call)
{
  bool reverse = false;
  for (const auto &kw : call.value("keywords", nlohmann::json::array()))
  {
    const nlohmann::json &value = kw["value"];
    if (
      kw.value("arg", "") != "reverse" ||
      value.value("_type", "") != "Constant" || !value["value"].is_boolean())
      throw std::runtime_error(
        "Unsupported: sorted() over a mixed int/float list takes only a "
        "constant reverse= keyword");
    reverse = value["value"].get<bool>();
  }
  return reverse;
}

// Whether @p node passes the list @p name holds, alone, to sorted(), min(),
// max() or len(), none of which changes it.
bool passes_list_to_reader(const nlohmann::json &node, const std::string &name)
{
  static const std::set<std::string> readers = {"sorted", "min", "max", "len"};
  return json_utils::is_named_call(node) &&
         readers.contains(node["func"]["id"].get<std::string>()) &&
         node["args"].size() == 1 && json_utils::is_name(node["args"][0], name);
}

// The name the statement @p node binds to @p name, as `alias = name` or
// `alias: T = name`, or "".
std::string alias_of(const nlohmann::json &node, const std::string &name)
{
  const std::string kind = node.value("_type", "");
  if (!json_utils::is_name(node.value("value", nlohmann::json()), name))
    return "";
  if (kind == "AnnAssign")
    return node["target"].value("id", "");
  return kind == "Assign" && node["targets"].size() == 1
           ? node["targets"][0].value("id", "")
           : "";
}

// Whether every use of @p name under @p node, other than a binding, reads the
// list it holds without changing it: an element read, a reader call, or an
// alias used only that way, as a lowered for loop over it binds. @p body is
// the module's.
bool only_reads_list(
  const nlohmann::json &body,
  const nlohmann::json &node,
  const std::string &name)
{
  if (json_utils::is_name(node, name))
    return node["ctx"].value("_type", "") != "Load";
  if (passes_list_to_reader(node, name))
    return only_reads_list(body, node["keywords"], name);
  if (node.is_object())
  {
    if (
      node.value("_type", "") == "Subscript" &&
      json_utils::is_name(node["value"], name))
      return node["ctx"].value("_type", "") == "Load" &&
             only_reads_list(body, node["slice"], name);
    const std::string alias = alias_of(node, name);
    if (!alias.empty())
      return dynamic_type_detail::count_bindings(body, alias) == 1 &&
             only_reads_list(body, body, alias);
  }
  for (const auto &child : node)
    if (child.is_structured() && !only_reads_list(body, child, name))
      return false;
  return true;
}

// The elements of a literal of int and float constants, in order: @p arg
// itself, or the literal a name bound once to it holds when no use of the
// name can change the list (#10465).
std::vector<std::pair<numeric_constant, nlohmann::json>> mixed_numeric_literal(
  const nlohmann::json &arg,
  const std::string &func_name,
  const nlohmann::json &module)
{
  const std::string unsupported = "Unsupported: " + func_name +
                                  "() over a mixed int/float list that is not "
                                  "a literal of numeric constants";
  const nlohmann::json *literal = &arg;
  if (json_utils::is_name(arg))
  {
    const std::string name = arg["id"].get<std::string>();
    literal = dynamic_type_detail::single_assigned_value(module["body"], name);
    if (literal && !only_reads_list(module["body"], module["body"], name))
      literal = nullptr;
  }
  if (!literal || literal->value("_type", "") != "List")
    throw std::runtime_error(unsupported);

  std::vector<std::pair<numeric_constant, nlohmann::json>> elements;
  for (const auto &elt : (*literal)["elts"])
  {
    const std::optional<numeric_constant> value = numeric_constant_of(elt);
    if (!value)
      throw std::runtime_error(unsupported);
    elements.emplace_back(*value, elt);
  }
  return elements;
}
} // namespace

bool function_call_expr::sorts_mixed_numeric(const std::string &list_id) const
{
  const element_type_registry &registry =
    converter_.get_element_type_registry();
  if (registry.has_mixed_numeric(list_id))
    return true;
  // A list literal mixing int and float is stored as floats, so its record
  // shows only the int elements' promotion to double.
  const auto *recorded = registry.find(list_id);
  if (!recorded)
    return false;
  bool has_int = false;
  bool has_float = false;
  for (const auto &[elem_id, elem_type] : *recorded)
  {
    const symbolt *elem = converter_.find_symbol(elem_id);
    const bool promoted =
      elem && elem->get_value().id() == "typecast" &&
      is_bv_type(scalar_probe_type(elem->get_value().op0().type()));
    has_int |= promoted;
    has_float |= !promoted && is_floatbv_type(scalar_probe_type(elem_type));
  }
  return has_int && has_float;
}

exprt function_call_expr::select_mixed_numeric_literal(bool is_max)
{
  const auto elements = mixed_numeric_literal(
    call_["args"][0], function_id_.get_function(), converter_.ast());
  // The first of equal extremes wins, as in Python.
  auto best = elements.begin();
  for (auto it = std::next(best); it != elements.end(); ++it)
    if (
      is_max ? numeric_less(best->first, it->first)
             : numeric_less(it->first, best->first))
      best = it;
  return converter_.get_expr(best->second);
}

exprt function_call_expr::sort_mixed_numeric_literal()
{
  const bool reverse = constant_reverse_keyword(call_);
  const nlohmann::json &arg = call_["args"][0];
  auto elements = mixed_numeric_literal(arg, "sorted", converter_.ast());

  // Python's sort is stable for reverse=True too, so equal elements keep
  // their order either way.
  std::stable_sort(
    elements.begin(), elements.end(), [reverse](const auto &a, const auto &b) {
      return reverse ? numeric_less(b.first, a.first)
                     : numeric_less(a.first, b.first);
    });

  // Built from the converted elements, not as a literal, which would store
  // the ints promoted to float.
  std::vector<exprt> sorted_elems;
  sorted_elems.reserve(elements.size());
  for (const auto &element : elements)
    sorted_elems.push_back(converter_.get_expr(element.second));
  return python_list(converter_, arg).build_list_from_exprs(sorted_elems);
}

// A call argument is typed by the list its callee returns, and `d.keys()` by
// the keys stored in d.
std::string function_call_expr::list_arg_id(const exprt &list_arg) const
{
  if (list_arg.is_symbol())
    return list_arg.identifier().as_string();
  const std::string keys_id = dict_keys_list_id_for_call(call_["args"][0]);
  return keys_id.empty() ? converter_.returned_list_id(list_arg) : keys_id;
}

std::optional<exprt> function_call_expr::apply_builtin_dispatch(
  std::string &actual_func_name,
  bool is_user_imported,
  bool is_numpy_model_call)
{
  const std::string &func_name = function_id_.get_function();
  // sum() accepts an optional start argument (sum(iterable, start)); accept
  // both 1- and 2-arg forms so the typed dispatch picks sum / sum_float
  // consistently. The other builtins below remain 1-arg only.
  const size_t n_args = call_["args"].size();

  if (
    std::optional<exprt> summed =
      fold_sum_over_tuple(is_user_imported, is_numpy_model_call))
    return *summed;

  // random.choice / random.sample dispatch to the models/random.py variant
  // matching the argument's sequence type; without it every non-int-list
  // sequence runs the int-list model and raises a spurious memory-safety
  // claim (issue #7673).
  if (
    (func_name == "choice" || func_name == "sample") && !is_user_imported &&
    !is_numpy_model_call && n_args >= 1 && get_object_name() == "random")
  {
    const exprt seq = converter_.get_expr(call_["args"][0]);
    if (func_name == "choice")
      if (std::optional<exprt> element = fold_random_choice_over_tuple(seq))
        return element;
    actual_func_name += random_sequence_suffix(seq, func_name);
  }

  const bool is_sorted_min_max = func_name == "min" || func_name == "max" ||
                                 func_name == "sorted" ||
                                 func_name == "reversed";

  // min(iter, default=...) / max(iter, default=...) route to *_default
  // variants that fall back to the supplied default when iter is empty
  // instead of raising ValueError.
  bool has_default_kwarg = false;
  exprt default_kwarg_value;
  if ((func_name == "min" || func_name == "max") && call_.contains("keywords"))
  {
    for (const auto &kw : call_["keywords"])
    {
      if (kw.value("arg", "") == "default")
      {
        has_default_kwarg = true;
        default_kwarg_value = converter_.get_expr(kw["value"]);
        break;
      }
    }
  }

  if (
    !is_user_imported && !is_numpy_model_call &&
    ((is_sorted_min_max && n_args == 1) ||
     (func_name == "sum" && (n_args == 1 || n_args == 2))))
  {
    exprt list_arg = converter_.get_expr(call_["args"][0]);
    if (func_name == "reversed" && python_list::may_be_str(list_arg))
      return python_list(converter_, call_).build_reversed_str_call(list_arg);
    typet elem_type;
    const std::string list_id = list_arg_id(list_arg);
    const bool ordering_refused = refuse_skipped_ordering(list_id);
    raise_on_unordered_items(list_id);
    if (!list_id.empty())
    {
      // Check that all elements have the same type and get the common type
      // Returns double_type() for mixed int/float lists (Python semantics)
      elem_type =
        converter_.get_element_type_registry().homogeneous_element_type(
          list_id, func_name);

      if (std::optional<exprt> mixed = build_mixed_numeric_call(list_id))
        return mixed;
    }
    else
      elem_type = python_list(converter_, call_).attribute_elem_type(list_arg);
    reject_unfoldable_key(call_, func_name, is_sorted_min_max);

    if (
      std::optional<exprt> reordered =
        reorder_by_copy(list_arg, elem_type, ordering_refused))
      return reordered;

    // Dispatch to typed builtin based on element type
    if (has_default_kwarg)
      actual_func_name += "_default";
    if (!elem_type.is_nil())
    {
      if (is_floatbv_type(scalar_probe_type(elem_type)))
        actual_func_name += "_float";
      else if (
        (elem_type.is_pointer() &&
         type_utils::is_char_storage(elem_type.subtype())) ||
        (elem_type.is_array() &&
         type_utils::is_char_storage(elem_type.subtype())))
        actual_func_name += "_str";
      // Integer types use base name without suffix
    }
  }
  return std::nullopt;
}

std::optional<exprt> function_call_expr::try_indirect_variable_call()
{
  const std::string &func_name = function_id_.get_function();
  auto &symbol_table = converter_.symbol_table();
  if (call_["func"]["_type"] == "Name")
  {
    symbol_id var_sid = converter_.create_symbol_id();
    var_sid.set_object(func_name);
    symbolt *var_symbol = symbol_table.find_symbol(var_sid.to_string());
    if (var_symbol && !is_code_type(migrate_symbol_type(*var_symbol)))
    {
      const nlohmann::json positional =
        converter_.keywords_as_positional(call_);
      side_effect_expr_function_callt call;
      call.location() = converter_.get_location_from_decl(call_);
      call.type() = any_type();
      exprt func_expr = build_symbol(*var_symbol);
      const type2tc var_type = migrate_symbol_type(*var_symbol);
      if (
        !is_pointer_type(var_type) ||
        !is_code_type(to_pointer_type(var_type).subtype))
        func_expr = build_typecast(func_expr, gen_pointer_type(code_typet()));
      call.function() = func_expr;

      bool resolved = false;
      if (
        var_symbol->get_value().is_address_of() &&
        !var_symbol->get_value().operands().empty() &&
        var_symbol->get_value().op0().is_symbol())
      {
        const symbolt *target_symbol =
          symbol_table.find_symbol(var_symbol->get_value().op0().identifier());
        if (target_symbol && is_code_type(migrate_symbol_type(*target_symbol)))
        {
          call.type() = to_code_type(target_symbol->get_type()).return_type();
          resolved = true;
        }
      }
      if (
        !resolved && is_pointer_type(var_type) &&
        is_code_type(to_pointer_type(var_type).subtype))
      {
        call.type() =
          to_code_type(var_symbol->get_type().subtype()).return_type();
        resolved = true;
      }

      for (const auto &arg_node : positional["args"])
      {
        exprt arg = converter_.convert_argument(
          call_, arg_node, call.arguments(), call.arguments().size());
        if (type_handler_.is_tagged_scalar_type(arg.type()))
          converter_.dynamic_type_handler_.refuse_tagged_argument();
        if (arg.type().is_code() && arg.is_symbol())
          arg = build_address_of(arg);
        call.arguments().push_back(arg);
      }
      if (!resolved)
        return converter_.dispatch_mismatched_callees(
          build_symbol(*var_symbol), positional, call);
      return call;
    }
  }
  return std::nullopt;
}

std::optional<exprt> function_call_expr::try_indirect_member_call()
{
  const auto &func_json = call_["func"];
  if (node_type_of(func_json) != "Attribute" || !func_json.contains("attr"))
    return std::nullopt;
  if (!func_json.contains("value") || !func_json["value"].is_object())
    return std::nullopt;

  const std::string attr = func_json["attr"].get<std::string>();

  // Decide from the receiver's *type* before evaluating it. get_expr can emit
  // instructions (temporaries, constructor calls), so probing with it and then
  // declining would duplicate them into the enclosing block -- which broke
  // class10/class13/inheritance2 when this ran on every attribute call.
  std::string class_name = function_id_.get_class();
  if (class_name.starts_with("tag-"))
    class_name = class_name.substr(4);
  if (class_name.empty())
    return std::nullopt;

  const symbolt *class_sym = converter_.find_symbol("tag-" + class_name);
  if (!class_sym || !is_struct_type(migrate_symbol_type(*class_sym)))
    return std::nullopt;

  const struct_typet &st = to_struct_type(class_sym->get_type());
  if (!st.has_component(attr))
  {
    refuse_unheld_attribute(class_name, attr);
    return std::nullopt;
  }

  // Only a member that actually holds a function pointer routes here; a
  // regular method is not a component of the struct at all, so ordinary
  // dispatch is untouched.
  const typet &field_type = st.get_component(attr).type();
  const python_converter::attribute_functions *held =
    held_functions(class_name, attr, field_type);
  if (!held && (!field_type.is_pointer() || !field_type.subtype().is_code()))
  {
    refuse_untyped_attribute(class_name, attr, field_type);
    return std::nullopt;
  }

  exprt recv = converter_.get_expr(func_json["value"]);
  typet recv_type = recv.type();
  if (recv_type.is_pointer())
    recv_type = recv_type.subtype();
  if (recv_type.id() == "symbol")
    recv_type = converter_.ns.follow(recv_type);
  if (!recv_type.is_struct())
    return std::nullopt;

  expr2tc recv2;
  migrate_expr(recv, recv2);
  if (recv.type().is_pointer())
    recv2 = dereference2tc(migrate_type(recv_type), recv2);
  exprt member =
    migrate_expr_back(member2tc(migrate_type(field_type), recv2, attr));
  return call_field(held, class_name, recv, member);
}

void function_call_expr::refuse_unheld_attribute(
  const std::string &class_name,
  const std::string &attr) const
{
  const python_converter::attribute_functions *held =
    converter_.function_attribute(attr);
  if (!held || !held->bound || mro_may_bind(class_name, attr))
    return;
  throw std::runtime_error(
    "calling attribute '" + attr + "' on a '" + class_name +
    "' receiver, which may be a subclass instance holding it, is not "
    "supported");
}

void function_call_expr::refuse_untyped_attribute(
  const std::string &class_name,
  const std::string &attr,
  const typet &field_type) const
{
  if (
    python_expr::is_void_pointer(field_type) && !mro_may_bind(class_name, attr))
    throw std::runtime_error(
      "calling attribute '" + attr +
      "', whose value is not known, is not supported");
}

const python_converter::attribute_functions *function_call_expr::held_functions(
  const std::string &class_name,
  const std::string &attr,
  const typet &field_type) const
{
  if (
    !python_expr::is_void_pointer(field_type) || mro_may_bind(class_name, attr))
    return nullptr;
  return converter_.function_attribute(attr);
}

bool function_call_expr::mro_may_bind(
  const std::string &class_name,
  const std::string &attr) const
{
  const auto mro = converter_.class_mro(class_name);
  return !mro || std::any_of(mro->begin(), mro->end(), [&](const auto &cls) {
    return converter_.class_binds_name(cls, attr);
  });
}

code_typet function_call_expr::held_signature(
  const python_converter::attribute_functions &held,
  const std::string &class_name) const
{
  const std::string unsupported =
    "calling attribute '" + call_["func"]["attr"].get<std::string>() + "'";
  std::optional<code_typet> signature;
  for (const std::string &id : converter_.held_ids(held, class_name))
  {
    const symbolt *fn = converter_.find_symbol(id);
    if (!fn || !is_code_type(migrate_symbol_type(*fn)))
      throw std::runtime_error(
        unsupported +
        " before the functions it holds are defined is not supported");
    if (!signature)
      signature = to_code_type(fn->get_type());
    else if (!python_converter::same_signature(
               *signature, to_code_type(fn->get_type())))
      throw std::runtime_error(
        unsupported +
        ", which holds functions of different signatures, is not supported");
  }

  if (
    !call_["keywords"].empty() ||
    call_["args"].size() + held.bound != signature->arguments().size())
    throw std::runtime_error(
      unsupported +
      " with arguments other than its functions' parameters is not supported");
  return *signature;
}

exprt function_call_expr::call_field(
  const python_converter::attribute_functions *held,
  const std::string &class_name,
  const exprt &recv,
  const exprt &member) const
{
  side_effect_expr_function_callt call;
  call.location() = converter_.get_location_from_decl(call_);
  exprt callee = member;
  if (held)
  {
    const code_typet signature = held_signature(*held, class_name);
    callee = typecast_exprt(member, gen_pointer_type(signature));
    if (held->bound)
      call.arguments().push_back(typecast_exprt(
        recv.type().is_pointer() ? recv : build_address_of(recv),
        signature.arguments()[0].type()));
  }
  call.type() = to_code_type(callee.type().subtype()).return_type();

  converter_.convert_held_call(call_, callee, call);
  for (exprt &arg : call.arguments())
    if (arg.type().is_code() && arg.is_symbol())
      arg = build_address_of(arg);
  return call;
}

/// The declaration a ClassMethod call resolves to when the called class's own
/// symbol does not exist, or a null pointer when there is none. Throws when
/// the declaration the MRO selects has no converted symbol (#7546).
const symbolt *function_call_expr::find_inherited_classmethod(
  const std::string &func_symbol_id) const
{
  if (function_type_ != FunctionType::ClassMethod)
    return nullptr;

  const std::string &method = function_id_.get_function();
  if (const auto mro = converter_.class_mro(function_id_.get_class()))
    for (const std::string &cls : *mro)
    {
      if (!converter_.class_binds_name(cls, method))
        continue;
      if (
        const symbolt *declared = converter_.symbol_table().find_symbol(
          symbol_id(converter_.python_file(), cls, method).to_string()))
        return declared;
      // No function symbol: the call precedes the definition in the source, or
      // the binding is not one converted to a function. Binding a declaration
      // further along the MRO would prove that one's result instead.
      throw std::runtime_error(
        "calling " + cls + "." + method +
        " without a converted definition is not yet supported");
    }

  return converter_.find_function_in_base_classes(
    function_id_.get_class(), func_symbol_id, method, false);
}

const symbolt *function_call_expr::find_inherited_method(
  const std::string &func_symbol_id) const
{
  const std::string &cls = function_id_.get_class();
  const std::string &method = function_id_.get_function();
  const bool is_ctor = function_type_ == FunctionType::Constructor;
  if (
    !is_ctor &&
    find_method_def(
      json_utils::find_class(converter_.ast()["body"], cls), method))
    return nullptr;
  return converter_.find_function_in_base_classes(
    cls, func_symbol_id, method, is_ctor);
}

/// A forward-reference call for `Class.__post_init__(...)`, which a dataclass's
/// synthesized constructor may issue before the method symbol is registered.
/// Keeping class scope here stops the lookup falling back to global scope.
std::optional<exprt> function_call_expr::build_post_init_forward_call(
  const std::string &func_symbol_id)
{
  if (
    function_type_ != FunctionType::ClassMethod ||
    function_id_.get_function() != "__post_init__" ||
    function_id_.get_class().empty())
    return std::nullopt;

  code_function_callt call;
  call.location() = converter_.get_location_from_decl(call_);
  call.function() = symbol_exprt(func_symbol_id, code_typet());
  call.type() = empty_typet();

  for (const auto &arg_node : call_["args"])
  {
    exprt arg = converter_.get_expr(arg_node);
    if (type_handler_.is_tagged_scalar_type(arg.type()))
      converter_.dynamic_type_handler_.refuse_tagged_argument();
    call.arguments().push_back(
      arg.type().is_array() ? build_address_of(arg) : arg);
  }

  return exprt(call);
}

/// The FunctionDef for a call's callee: a module-level name, or a nested path
/// such as "outer@F@b" for a sibling the enclosing body defines later.
static nlohmann::json
forward_function_node(const nlohmann::json &ast, const std::string &name)
{
  if (!name.contains("@F@"))
    return json_utils::try_find_function(ast["body"], name);
  return json_utils::find_function_by_path(
    ast, json_utils::split_function_path(name));
}

/// The type a forward-referenced function annotated `-> ret_cls` returns,
/// mirroring the type its `def` is converted to. A str is a char pointer, not
/// the char array get_typet names: typing the call as an array while the callee
/// returns a pointer leaves the caller's result a different type (#10442).
/// Stage 1 object-model migration (#3067): a user-defined class is a Cls*
/// reference, not the value struct. Resolving it by value leaves the call typed
/// as a struct while the callee actually returns a pointer, which crashes on
/// `return f(...)` with a struct-vs-pointer irep2_cast_error. @overload stubs
/// resolve per call site, so they stay by value (consistent with
/// call_return_class).
static typet forward_return_type(
  const std::string &ret_cls,
  const nlohmann::json &func_node,
  const nlohmann::json &ast,
  const type_handler &types)
{
  // A def the preprocessor marked returns a tagged value (#13314).
  if (func_node.contains("esbmc_tagged_return"))
    return types.get_tagged_object_type();
  if (ret_cls == "str")
    return gen_pointer_type(char_type());
  const typet type = types.get_typet(ret_cls);
  if (
    json_utils::is_class(ret_cls, ast) &&
    !json_utils::has_overload_decorator(func_node))
    return gen_pointer_type(type);
  return type;
}

static typet forward_annotated_return_type(
  const nlohmann::json &func_node,
  python_converter &converter,
  const type_handler &types)
{
  // The annotation may not tell the elements of a tuple, as the returns do.
  const typet shape = converter.returned_tuple_shape(func_node);
  if (!shape.is_empty())
    return shape;
  if (!func_node.contains("returns") || !func_node["returns"].is_object())
    return empty_typet();
  const nlohmann::json &returns = func_node["returns"];
  if (returns.contains("id"))
    return forward_return_type(
      returns["id"].get<std::string>(), func_node, converter.ast(), types);
  if (returns["_type"] == "Constant" && returns["value"].is_string())
    return forward_return_type(
      type_utils::remove_quotes(returns["value"].get<std::string>()),
      func_node,
      converter.ast(),
      types);
  // A generic annotation such as Iterator[int] may give a nil type, which
  // would overwrite the type of the variable the call is assigned to.
  const typet t = converter.get_type_from_annotation(returns, func_node);
  return t.id().empty() ? empty_typet() : t;
}

/// The constant a forward-referenced function always returns, or nil. Only a
/// body that is a lone `return <constant>` is converted: the callee's
/// statements would otherwise be converted in the caller's scope.
exprt function_call_expr::forward_constant_return(
  const nlohmann::json &func_node) const
{
  const nlohmann::json &body = func_node["body"];
  if (
    body.size() != 1 || body[0].value("_type", "") != "Return" ||
    !body[0]["value"].is_object() ||
    body[0]["value"].value("_type", "") != "Constant")
    return nil_exprt();
  return converter_.get_function_constant_return(converter_.get_block(body));
}

/// The list under @p key of @p node, empty when there is none.
static nlohmann::json list_at(const nlohmann::json &node, const char *key)
{
  return node.value(key, nlohmann::json::array());
}

/// Whether @p node is a constant, or an operator such as the `-` of `-1` on
/// one.
static bool is_literal(const nlohmann::json &node)
{
  return node.is_object() &&
         (node_type_of(node) == "UnaryOp" ? is_literal(node["operand"])
                                          : node_type_of(node) == "Constant");
}

/// The value that @p call passes by keyword for parameter @p name, else the
/// literal @p fallback, or null when it is neither.
static nlohmann::json keyword_or_default(
  const nlohmann::json &call,
  const std::string &name,
  const nlohmann::json &fallback)
{
  for (const auto &keyword : list_at(call, "keywords"))
    if (keyword["arg"] == name)
      return keyword["value"];
  return is_literal(fallback) ? fallback : nlohmann::json();
}

/// Whether @p call or the signature @p params packs or unpacks arguments.
static bool
packs_arguments(const nlohmann::json &call, const nlohmann::json &params)
{
  const nlohmann::json args = list_at(call, "args");
  const nlohmann::json keywords = list_at(call, "keywords");
  return !params.value("vararg", nlohmann::json()).is_null() ||
         !params.value("kwarg", nlohmann::json()).is_null() ||
         std::any_of(
           args.begin(),
           args.end(),
           [](const auto &arg) { return node_type_of(arg) == "Starred"; }) ||
         std::any_of(keywords.begin(), keywords.end(), [](const auto &keyword) {
           return keyword["arg"].is_null();
         });
}

/// The arguments of @p call in the order of the parameters of @p def, a method
/// that is not converted yet, without the receiver. Only the positional ones
/// when a parameter is left without a value.
static nlohmann::json
forward_arguments(const nlohmann::json &call, const nlohmann::json &def)
{
  const nlohmann::json passed = list_at(call, "args");
  if (def.empty() || packs_arguments(call, def["args"]))
    return passed;

  nlohmann::json params = list_at(def["args"], "posonlyargs");
  for (const auto &param : list_at(def["args"], "args"))
    params.push_back(param);
  if (passed.size() >= params.size())
    return passed;

  const nlohmann::json tail = list_at(def["args"], "defaults");
  nlohmann::json defaults(params.size() - tail.size(), nullptr);
  defaults.insert(defaults.end(), tail.begin(), tail.end());
  for (const auto &fallback : list_at(def["args"], "kw_defaults"))
    defaults.push_back(fallback);
  for (const auto &param : list_at(def["args"], "kwonlyargs"))
    params.push_back(param);

  nlohmann::json args = passed;
  for (std::size_t i = args.size() + 1; i < params.size(); ++i)
  {
    args.push_back(keyword_or_default(call, params[i]["arg"], defaults[i]));
    if (args.back().is_null())
      return passed;
  }
  return args;
}

/// What the argument @p arg passes: a call is a statement, not a value, so its
/// result (#13288). A constructor call keeps its form.
static exprt passed_value(const exprt &arg, const namespacet &ns)
{
  const exprt value = to_value_expr(arg, ns);
  return value.type().id() == "constructor" ? arg : value;
}

/// Whether the program defines the function @p name that @p func, the callee's
/// node, calls. A bare name is no method.
static bool defines_function(
  const nlohmann::json &ast,
  const std::string &name,
  const nlohmann::json &func)
{
  if (!name.contains("@F@"))
    return json_utils::search_function_in_ast(
      ast, name, func.value("_type", "") != "Name");
  return !forward_function_node(ast, name).empty();
}

std::optional<exprt> function_call_expr::resolve_missing_function_symbol(
  const symbolt *&func_symbol,
  const std::string &func_symbol_id,
  symbolt *obj_symbol,
  const symbol_id &obj_symbol_id)
{
  if (std::optional<exprt> call = build_post_init_forward_call(func_symbol_id))
    return call;

  // A @staticmethod inherited from a base is called as a ClassMethod on the
  // derived class, whose own body does not declare it (#7546). Only the
  // lookup applies here: there is no receiver to bind and no constructor to
  // record, and a miss keeps the unresolved-call handling below.
  if (const symbolt *inherited = find_inherited_classmethod(func_symbol_id))
  {
    func_symbol = inherited;
    return std::nullopt;
  }

  if (
    function_type_ == FunctionType::Constructor ||
    function_type_ == FunctionType::InstanceMethod)
  {
    // Get method from a base class when it is not defined in the current class
    func_symbol = find_inherited_method(func_symbol_id);

    if (function_type_ == FunctionType::Constructor)
    {
      if (!func_symbol)
      {
        // If __init__() is not defined for the class and bases,
        // an assignment (x = MyClass()) is converted to a declaration
        // (x:MyClass) in python_converter::get_var_assign().
        return exprt("_init_undefined");
      }
      converter_.base_ctor_called.insert(function_id_.get_class());
    }
    else if (function_type_ == FunctionType::InstanceMethod)
    {
      if (obj_symbol && func_symbol)
      {
        converter_.update_instance_from_self(
          get_classname_from_symbol_id(func_symbol->id.as_string()),
          function_id_.get_function(),
          obj_symbol_id.to_string());
      }

      // Handle forward reference: method not yet in symbol table
      if (!func_symbol)
      {
        std::string class_name = function_id_.get_class();
        std::string method_name = function_id_.get_function();

        // Find all possible class types for this object
        std::vector<std::string> possible_classes =
          find_possible_class_types(obj_symbol);

        // If no classes found, use the inferred class name as a best-effort
        // fallback (it may come from weak type inference in dynamic code).
        bool inferred_classes_from_fallback = false;
        if (possible_classes.empty())
        {
          possible_classes.push_back(class_name);
          inferred_classes_from_fallback = true;
        }

        // When there are multiple possible classes (polymorphic object),
        // the method must exist in ALL of them; otherwise it is an
        // AttributeError (the object could be any of those types at
        // runtime and at least one path would fail).
        // For a single class, it suffices that the method exists.
        bool method_exists = false;
        if (possible_classes.size() > 1)
        {
          bool all_have_method = true;
          for (const auto &check_class : possible_classes)
          {
            if (check_class.empty())
              continue;
            if (!method_exists_in_class_hierarchy(check_class, method_name))
            {
              all_have_method = false;
              break;
            }
          }
          method_exists = all_have_method;
        }
        else
        {
          for (const auto &check_class : possible_classes)
          {
            if (check_class.empty())
              continue;
            if (method_exists_in_class_hierarchy(check_class, method_name))
            {
              method_exists = true;
              break;
            }
          }
        }

        // Only report AttributeError if:
        // 1. Method doesn't exist in the class hierarchy, AND
        // 2. We're not currently processing any method in the same class
        //    (methods may reference other methods not yet in the symbol table)
        const bool is_in_same_class = caller_is_method_of(possible_classes);

        if (!method_exists && !is_in_same_class)
        {
          // In dynamic/untyped flows we may only have fallback class guesses,
          // so do not inject a hard failure from uncertain inference. Keep the
          // null void*: it is a constant, and the folding it enables is what
          // keeps method-heavy programs tractable (making it nondet here takes
          // regression/python/jpl from 300 to 2173 VCCs and ~0.01s to >120s of
          // solving). Its one unsound use is truthiness -- a null reads as
          // False, so `assert not obj.unresolved()` was *proved* rather than
          // left unknown -- so tag it and let the `not` arm nondet just that.
          // Every method on a container literal lands here, since a literal
          // receiver never resolves to a class (`{1}.isdisjoint({2})`).
          if (inferred_classes_from_fallback)
          {
            reject_unresolved_user_method(method_name);
            locationt location = converter_.get_location_from_decl(call_);
            flag_unresolved_method_call(method_name, location);
            exprt zero_fallback =
              migrate_expr_back(gen_zero(pointer_type2tc(get_empty_type())));
            zero_fallback.set(PYTHON_UNRESOLVED_CALL_ATTR, true);
            zero_fallback.location() = std::move(location);
            zero_fallback.location().user_provided(true);
            return zero_fallback;
          }

          // Generate AttributeError for concrete class information.
          return generate_attribute_error(method_name, possible_classes);
        }

        // Method exists or we're in a constructor - create forward reference
        locationt location = converter_.get_location_from_decl(call_);
        code_function_callt call;
        call.location() = location;
        call.function() = symbol_exprt(func_symbol_id, code_typet());
        // `d[k] = self.m()` needs the type before m is converted (#10960)
        const nlohmann::json def = json_utils::find_function_by_path(
          converter_.ast(), {class_name + CLASS_MARKER + method_name});
        call.type() =
          forward_annotated_return_type(def, converter_, type_handler_);

        if (obj_symbol)
        {
          exprt receiver = build_symbol(*obj_symbol);
          call.arguments().push_back(
            receiver.type().is_pointer() ? receiver : gen_address_of(receiver));
        }

        for (const auto &arg_node : forward_arguments(call_, def))
        {
          exprt arg = passed_value(
            converter_.convert_argument(
              call_, arg_node, call.arguments(), call.arguments().size()),
            converter_.ns);
          if (type_handler_.is_tagged_scalar_type(arg.type()))
            converter_.dynamic_type_handler_.refuse_tagged_argument();
          if (arg.type().is_array())
          {
            if (
              arg_node["_type"] == "Constant" && arg_node["value"].is_string())
            {
              arg = string_constantt(
                arg_node["value"].get<std::string>(),
                arg.type(),
                string_constantt::k_default);
            }
            else if (arg.is_constant())
            {
              // Constant array (e.g., folded string concat) must be
              // materialized before address_of_exprt.
              symbolt &tmp = converter_.create_tmp_symbol(
                call_, "$const_str_arg$", arg.type(), arg);
              code_declt tmp_decl(build_symbol(tmp));
              tmp_decl.location() = location;
              converter_.current_block->copy_to_operands(tmp_decl);
              arg = build_symbol(tmp);
            }
            call.arguments().push_back(build_address_of(arg));
          }
          else
            call.arguments().push_back(arg);
        }

        return call;
      }
    }
  }
  else
  {
    // Find in global scope
    function_id_.set_class("");
    func_symbol = find_callee_symbol(function_id_.to_string());

    if (!func_symbol)
    {
      // Check if this function is defined anywhere in the current Python source
      // by searching the AST directly. A call routed to an imported module
      // (`os.getcwd()`) carries that module's filename, so it must not bind a
      // same-named function of the current file as a forward reference: the
      // module attribute is unresolved, not user code (#6742).
      const bool is_forward_reference =
        function_id_.get_filename() == converter_.python_file() &&
        defines_function(
          converter_.ast(), function_id_.get_function(), call_["func"]);

      if (is_forward_reference)
      {
        // Create a forward reference that can be resolved later
        locationt location = converter_.get_location_from_decl(call_);

        code_function_callt call;
        call.location() = location;

        // Create symbol expression for the function (forward reference)
        symbol_exprt func_sym(function_id_.to_string(), code_typet());
        call.function() = func_sym;

        // Extract return type from function definition in AST
        typet return_type = empty_typet();
        const nlohmann::json func_node =
          forward_function_node(converter_.ast(), function_id_.get_function());
        if (!func_node.empty())
        {
          if (func_node.contains("returns") && !func_node["returns"].is_null())
          {
            const auto &returns = func_node["returns"];
            if (returns.contains("id"))
              return_type = forward_return_type(
                returns["id"].get<std::string>(),
                func_node,
                converter_.ast(),
                type_handler_);
          }
          exprt const_return = forward_constant_return(func_node);
          if (!const_return.is_nil())
            return const_return;
        }

        call.type() = return_type;

        // Process arguments normally
        for (const auto &arg_node : call_["args"])
        {
          exprt arg = converter_.convert_argument(
            call_, arg_node, call.arguments(), call.arguments().size());
          if (type_handler_.is_tagged_scalar_type(arg.type()))
            converter_.dynamic_type_handler_.refuse_tagged_argument();
          if (arg.type().is_array())
          {
            if (
              arg_node["_type"] == "Constant" && arg_node["value"].is_string())
            {
              arg = string_constantt(
                arg_node["value"].get<std::string>(),
                arg.type(),
                string_constantt::k_default);
            }
            else if (arg.is_constant())
            {
              // Constant array (e.g., folded string concat) must be
              // materialized before address_of_exprt.
              symbolt &tmp = converter_.create_tmp_symbol(
                call_, "$const_str_arg$", arg.type(), arg);
              code_declt tmp_decl(build_symbol(tmp));
              tmp_decl.location() = location;
              converter_.current_block->copy_to_operands(tmp_decl);
              arg = build_symbol(tmp);
            }
            call.arguments().push_back(build_address_of(arg));
          }
          else
            call.arguments().push_back(arg);
        }

        return call;
      }
      else
      {
        const std::string &func_name = function_id_.get_function();
        locationt location = converter_.get_location_from_decl(call_);

        // Namespace introspection has no model: refuse it rather than report
        // the unsupported call as a property violation (#9467).
        static const std::set<std::string> introspection{
          "dir", "globals", "locals", "vars"};
        if (
          introspection.contains(func_name) && call_.contains("func") &&
          call_["func"].value("_type", "") == "Name")
          throw std::runtime_error(func_name + "() is not supported");

        // A method call `recv.foo()` on a receiver of a *known* type that has
        // no such method is a Python AttributeError, not an unsupported free
        // function. Raise a catchable AttributeError (issue #5904) so it can
        // escape main() (uncaught) or be suppressed by `except AttributeError`.
        // When the receiver's type is unknown (an imported module such as
        // `random.choice(...)`, or an unannotated value) we cannot prove the
        // attribute is missing — the module/object may genuinely provide it and
        // ESBMC simply does not model it — so fall through to the generic
        // unsupported-function stub. Bare free-function calls (`func()`, a
        // Name) likewise keep that stub.
        if (
          call_.contains("func") && call_["func"].is_object() &&
          call_["func"].value("_type", "") == "Attribute")
        {
          const std::string recv = get_object_name();
          const std::string recv_type = type_handler_.get_var_type(recv);
          if (!recv_type.empty())
          {
            // Return the cpp-throw directly (not a nondet placeholder) so it
            // propagates through nested expression contexts via
            // contains_cpp_throw, matching how attribute access and the binop
            // TypeError raise are consumed.
            exprt raise =
              converter_.get_exception_handler().gen_exception_raise(
                "AttributeError",
                "'" + recv_type + "' object has no attribute '" + func_name +
                  "'");
            raise.location() = std::move(location);
            return raise;
          }
        }

        log_warning(
          "Undefined function '{}' - replacing with assert(false)", func_name);
        // Create a side effect expression with nondet for assignments
        // Create a nondet expression as a placeholder that won't crash
        // This allows the code to continue but marks it as undefined behavior
        exprt nondet_expr("sideeffect", empty_typet());
        nondet_expr.statement("nondet");
        nondet_expr.location() = location;
        nondet_expr.location().user_provided(true);
        nondet_expr.location().comment(
          "Unsupported function '" + func_name + "' called");
        // Also add an assertion to the current block to flag this as an
        // error (V.3: build the always-fail condition in IREP2).
        code_assertt assert_code(migrate_expr_back(gen_false_expr()));
        assert_code.location() = std::move(location);
        assert_code.location().user_provided(true);
        assert_code.location().comment(
          "Unsupported function '" + func_name + "' is reached");
        converter_.current_block->copy_to_operands(assert_code);

        return nondet_expr;
      }
    }
  }
  return std::nullopt;
}

size_t function_call_expr::bind_call_receiver(
  code_function_callt &call,
  symbolt *obj_symbol,
  const symbolt *func_symbol,
  const locationt &location)
{
  auto bind_instance_receiver = [&](exprt receiver) -> exprt {
    return receiver.type().is_pointer() ? receiver : gen_address_of(receiver);
  };

  auto bind_instance_receiver_symbol =
    [&](const symbolt &receiver_symbol) -> exprt {
    exprt receiver = build_symbol(receiver_symbol);
    return bind_instance_receiver(receiver);
  };

  // Determine parameter offset for Optional wrapping logic
  size_t param_offset = 0;

  // Add self as first parameter
  if (function_type_ == FunctionType::Constructor)
  {
    // Keep the constructor result as the requested class type, even when
    // __init__ is resolved in a base class.
    const std::string requested_class = function_id_.get_class();
    if (!requested_class.empty())
      call.type() = type_handler_.get_typet(requested_class);
    else
      call.type() = type_handler_.get_typet(func_symbol->name.as_string());

    // Detect super().__init__() pattern: call parent ctor on current self,
    // not on a newly allocated object.
    bool is_super_init = call_["func"]["_type"] == "Attribute" &&
                         call_["func"]["value"]["_type"] == "Call" &&
                         call_["func"]["value"].contains("func") &&
                         call_["func"]["value"]["func"].contains("id") &&
                         call_["func"]["value"]["func"]["id"] == "super";

    if (is_super_init)
    {
      if (obj_symbol)
        call.arguments().push_back(bind_instance_receiver_symbol(*obj_symbol));
      param_offset = 1;
    }
    // Self is the LHS
    else if (converter_.current_lhs)
    {
      // Stage 1 object-model migration (#3067/#4773): when the LHS has been
      // typed as a pointer-to-class reference, allocate the instance as a
      // typed, non-expiring object and pass the pointer itself as `self`, so
      // the object survives escaping its defining function. Otherwise keep the
      // legacy in-place struct construction (self = &lhs). `__ESBMC_new_object`
      // is intercepted in symex (symex_mem_inf): the LHS pointer type carries
      // the class type, so the object is sized symbolically by the struct at
      // symex time — robust to the class struct still gaining fields after this
      // construction (which a byte-sized allocation cannot handle).
      // If the lvalue is `object`/Any (a pointer to void/empty) or a `None`
      // placeholder (a prior `g = None` binding, pointer-to-bool per
      // none_type()), the new_object interception cannot size the allocation
      // correctly — the pointee type has no width, or the wrong (bool)
      // width. Retype the lvalue (and its symbol) to the class being
      // constructed; a `void*`/Any or `None` slot legitimately holds the
      // resulting `Class*` pointer once rebound. Without this, `t: object =
      // Box()` aborts in symex (#4773), and `g = None; g = Box()` allocates
      // a bool-sized object and overruns it as soon as the constructor
      // writes a real field (#6243). The none_type() check is a structural
      // match on pointer-to-bool: this frontend reserves that shape
      // exclusively for the None sentinel (see util/python_types.cpp), so
      // it cannot collide with a real user-level bool pointer (Python
      // exposes no raw pointers).
      if (
        converter_.current_lhs->type().is_pointer() &&
        (python_expr::is_void_pointer(converter_.current_lhs->type()) ||
         converter_.current_lhs->type().subtype().id().empty() ||
         type_utils::is_none_type(converter_.current_lhs->type())))
      {
        const typet class_ptr = gen_pointer_type(call.type());
        converter_.current_lhs->type() = class_ptr;
        if (converter_.current_lhs->is_symbol())
          if (
            symbolt *s = converter_.symbol_table().find_symbol(
              converter_.current_lhs->identifier()))
            s->set_type(migrate_type(class_ptr));
      }
      if (converter_.current_lhs->type().is_pointer())
        call.arguments().push_back(
          python_list(converter_, call_)
            .allocate_constructed_object(*converter_.current_lhs));
      else
        call.arguments().push_back(gen_address_of(*converter_.current_lhs));
      param_offset = 1;
    }
    else
    {
      // For constructor calls without assignment, delay creating temp var
      // get_return_statements() will handle return statements, we only handle
      // standalone calls (e.g., Positive(2))
      // A nil placeholder holds self's slot until the end of finalize_call
      // fills it, so keyword and default arguments, which are stored by
      // parameter index, land in their own slots.
      call.arguments().push_back(nil_exprt());
      param_offset = 1;
    }
  }
  else if (function_type_ == FunctionType::InstanceMethod)
  {
    converter_.reject_model_private_name(
      func_symbol->name.as_string(),
      func_symbol->location.get_file().as_string());
    if (obj_symbol)
    {
      call.arguments().push_back(bind_instance_receiver_symbol(*obj_symbol));
    }
    else
    {
      // Nested attribute or temporary instance: build expression dynamically
      if (
        call_["func"]["_type"] == "Attribute" &&
        call_["func"].contains("value"))
      {
        const auto &func_value = call_["func"]["value"];
        if (
          func_value["_type"] == "Call" && func_value.contains("func") &&
          func_value["func"]["_type"] == "Name")
        {
          // A().f(...): the receiver is a freshly constructed A.
          call.arguments().push_back(
            bind_instance_receiver(build_temporary_receiver(func_value)));
        }
        else if (func_value["_type"] == "Call")
        {
          // Chained method call (e.g., B().g().f()): the receiver is the return
          // value of an inner method call. Create a temp to hold it and use it
          // as self so that self is addressable in the GOTO IR.
          //
          // Type the temp from the inner call's *actual* return type, not from
          // get_operand_type's value-struct name: a method whose return was
          // migrated to a class reference (#3067) returns `Cls*`, so a value
          // `Cls` temp would receive a pointer (a struct-vs-pointer mismatch
          // that trips value-set's make_member assertion). bind_instance_-
          // receiver then forwards the pointer temp directly, or takes the
          // address of a value temp — matching either representation.
          exprt inner_call = converter_.get_expr(func_value);
          if (inner_call.is_code() && inner_call.statement() == "function_call")
          {
            symbolt &tmp = converter_.create_tmp_symbol(
              func_value, "$inst$", inner_call.type(), exprt());
            converter_.symbol_table().add(tmp);
            code_declt tmp_decl(build_symbol(tmp));
            tmp_decl.location() = location;
            converter_.current_block->copy_to_operands(tmp_decl);

            // Store the inner call's return value in tmp
            // (emits: FUNCTION_CALL: tmp = inner_call(...)).
            inner_call.op0() = build_symbol(tmp);
            inner_call.location() = location;
            converter_.add_instruction(inner_call);
            call.arguments().push_back(
              bind_instance_receiver(build_symbol(tmp)));
          }
          else
            call.arguments().push_back(bind_instance_receiver(inner_call));
        }
        else
        {
          // Member/variable receiver (e.g., self.builder.build()): use the
          // actual receiver expression instead of a nondet temporary.
          call.arguments().push_back(
            bind_instance_receiver(build_value_receiver(*func_symbol)));
        }
      }
      else
      {
        assert(
          false &&
          "InstanceMethod requires obj_symbol or valid attribute chain");
      }
    }
    param_offset = 1;
  }
  else if (function_type_ == FunctionType::ClassMethod)
  {
    // Check if this is an instance method being called through the class
    // e.g., MyClass.method(instance) where the first param should be 'self'
    const code_typet &func_type = to_code_type(func_symbol->get_type());
    std::string first_param;

    if (!func_type.arguments().empty())
      first_param = func_type.arguments()[0].get_base_name().as_string();

    // If first parameter is 'self' and we have positional arguments,
    // the first positional arg should be treated as 'self', not as a regular
    // argument
    if (
      first_param == "self" && !call_["args"].empty() &&
      (!call_.contains("keywords") || call_["keywords"].empty() ||
       call_["keywords"][0]["arg"] != "self"))
    {
      // First positional argument will be added in the loop below as 'self'
      // Don't add a NULL cls parameter
      param_offset = 1;
    }
    else if (first_param != "self" && first_param != "cls")
    {
      // A genuine @staticmethod (or any call whose callee declares no
      // bound-receiver parameter at all): no implicit argument is bound
      // here. Previously this branch unconditionally pushed a bogus null
      // "cls" argument, shifting every real argument one slot and
      // corrupting arity (github #6255).
      param_offset = 0;
    }
    else
    {
      // first_param == "cls" (a real @classmethod, or an int/float OM
      // method using the same cls-first convention for an always-null
      // receiver slot -- see the int/float special-casing below), or
      // first_param == "self" with no usable positional argument.
      //
      // A real cls must be typed like self -- a pointer to the callee's
      // own class -- so cls.<attr> resolves through the same
      // struct-component lookup that already works for self.<attr>
      // (github #6255); a bare "self" fallback keeps the prior
      // pointer-to-void placeholder.
      std::string cls_name = function_id_.get_class();
      if (cls_name.empty())
        cls_name =
          symbol_id::from_string(func_symbol->id.as_string()).get_class();
      typet t = (first_param == "cls" && !cls_name.empty())
                  ? gen_pointer_type(type_handler_.get_typet(cls_name))
                  : pointer_typet(empty_typet());
      call.arguments().push_back(migrate_expr_back(gen_zero(migrate_type(t))));
      param_offset = 1;

      // All methods for the int/float classes without parameters act solely
      // on the encapsulated scalar value. Therefore, we always pass the caller
      // (obj) as a parameter in these functions. For example, if x is an int
      // instance, x.bit_length() call becomes bit_length(x); likewise a float
      // instance's x.is_integer() becomes is_integer(x).
      const std::string recv_type =
        obj_symbol ? type_handler_.get_var_type(obj_symbol->name.as_string())
                   : std::string();
      // Tagged receiver takes priority: recv_type is a static guess that
      // can be stale (e.g. it names the first branch's type after a join).
      if (
        obj_symbol && call_["args"].empty() &&
        type_handler_.is_tagged_scalar_type(obj_symbol->get_type()) &&
        func_type.arguments().size() > 1)
      {
        // isinstance() already narrowed the type_id; unbox instead of
        // passing the tagged struct.
        const typet &param_type = func_type.arguments()[1].type();
        exprt value_ptr = build_typecast(
          build_member(
            build_symbol(*obj_symbol), "value", pointer_typet(empty_typet())),
          pointer_typet(param_type));
        call.arguments().push_back(build_dereference(value_ptr, param_type));
      }
      else if (
        obj_symbol && call_["args"].empty() &&
        (recv_type == "int" || recv_type == "float"))
      {
        call.arguments().push_back(build_symbol(*obj_symbol));
      }
      else if (call_["func"]["value"]["_type"] == "BinOp")
      {
        // Handling function call from binary expressions such as:
        // (x+1).bit_length()
        call.arguments().push_back(converter_.get_expr(call_["func"]["value"]));
      }
    }
  }
  return param_offset;
}

exprt function_call_expr::coerce_tagged_argument(
  exprt arg,
  const typet &param_type,
  const locationt &location) const
{
  const bool param_is_tagged = type_handler_.is_tagged_scalar_type(param_type);

  if (type_handler_.is_tagged_scalar_type(arg.type()))
  {
    if (!param_is_tagged)
      converter_.dynamic_type_handler_.refuse_tagged_argument();
    return arg;
  }

  if (!param_is_tagged)
    return arg;

  // Excludes floatbv: tagged comparisons mishandle float vs int type_id.
  if (
    (type_handler_.is_numeric_scalar_type(arg.type()) &&
     !is_floatbv_type(scalar_probe_type(arg.type()))) ||
    type_handler_.is_string_type(arg.type()))
    return converter_.dynamic_type_handler_.build_tagged_value(
      arg, location, *converter_.current_block);

  throw std::runtime_error(
    "passing a value of this type to a dynamically-typed parameter is not "
    "yet supported");
}

// range(x) for a local x bound once, to a float literal, raises the TypeError
// CPython raises. Any other float name may hold an int at run time: a
// parameter whose annotation CPython does not enforce, or a name rebound.
std::optional<exprt>
function_call_expr::float_range_bound(const symbolt &callee) const
{
  if (callee.name != "ESBMC_range_has_next_")
    return std::nullopt;
  for (const nlohmann::json &arg_node : call_["args"])
  {
    const symbolt *sym =
      arg_node.value("_type", "") == "Name"
        ? converter_.find_symbol(
            converter_.get_expr(arg_node).identifier().as_string())
        : nullptr;
    if (
      !sym || sym->is_parameter || !sym->get_value().is_constant() ||
      !is_floatbv_type(scalar_probe_type(sym->get_value().type())) ||
      json_utils::has_multiple_assignments_in_scope(
        arg_node["id"],
        converter_.get_current_func_name(),
        converter_.get_ast_json()))
      continue;
    exprt raise = converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "'float' object cannot be interpreted as an integer");
    raise.location() = converter_.get_location_from_decl(call_);
    return raise;
  }
  return std::nullopt;
}

std::optional<exprt> function_call_expr::positional_arguments_or_raise(
  code_function_callt &call,
  size_t param_offset,
  const locationt &location,
  const symbolt *func_symbol)
{
  if (std::optional<exprt> raise = float_range_bound(*func_symbol))
    return raise;
  return build_positional_arguments(call, param_offset, location, func_symbol);
}

// CPython does not enforce the annotation and the callee sees the float, so
// the C conversion to the int parameter would truncate it (#8222). An
// operational model may declare int where it converts the float itself.
void function_call_expr::refuse_float_to_int_argument(
  const exprt &arg,
  const typet &param_type,
  const symbolt &callee) const
{
  if (
    is_floatbv_type(scalar_probe_type(arg.type())) &&
    is_signedbv_type(scalar_probe_type(param_type)) &&
    converter_.is_program_file(
      symbol_id::from_string(callee.id.as_string()).get_filename()))
    throw std::runtime_error(
      "passing a float to an int parameter is not supported");
}

// An unannotated parameter called with a number and with a list is typed as a
// list, so the number would be read as a list pointer.
void function_call_expr::refuse_number_to_list_argument(
  const exprt &arg,
  const typet &param_type) const
{
  if (
    type_handler_.is_numeric_scalar_type(arg.type()) &&
    type_handler::is_list_type(param_type))
    throw std::runtime_error(
      "passing a number to a list parameter is not supported");
}

// An operational model's complex parameter, such as cmath.sqrt's, takes an
// int, float or bool as complex(x), as the C module converts it in CPython. A
// program's own function sees the argument unconverted, so it is left alone.
exprt function_call_expr::real_to_complex_argument(
  const exprt &arg,
  const typet &param_type,
  const symbolt &callee) const
{
  if (
    !is_complex_type(param_type) ||
    !type_utils::is_number_type(scalar_probe_type(arg.type())) ||
    converter_.is_program_file(
      symbol_id::from_string(callee.id.as_string()).get_filename()))
    return arg;
  return promote_to_complex(arg);
}

/// Raises OverflowError before the math function \p function converts an int
/// among \p args that is too large to a float.
void function_call_expr::guard_math_arguments(
  const std::string &function,
  exprt::operandst &args,
  const std::vector<bool> &converted) const
{
  // CPython computes these on the int itself.
  static const std::set<std::string> exact = {
    "ceil", "floor", "log", "log10", "log2", "trunc"};
  if (!exact.contains(function))
    converter_.guard_ints_to_float(args, converted, call_);
}

exprt function_call_expr::dispatch_math(
  const std::string &function,
  exprt::operandst args) const
{
  python_math &math = converter_.get_math_handler();
  if (
    math.is_unary_dispatch_function(function) ||
    math.is_binary_dispatch_function(function))
    guard_math_arguments(function, args, std::vector<bool>(args.size(), true));
  return args.size() == 1 ? math.handle(function, args[0], call_)
                          : math.handle(function, args[0], args[1], call_);
}

/// The same for a call of a function of models/math.py, of which only the
/// parameters typed float convert.
void function_call_expr::guard_math_model_arguments(
  exprt::operandst &args,
  const symbolt &callee) const
{
  const symbol_id id = symbol_id::from_string(callee.id.as_string());
  const std::string file = id.get_filename();
  if (
    !boost::algorithm::ends_with(file, "/math.py") ||
    converter_.is_program_file(file))
    return;
  std::vector<bool> converted(args.size(), false);
  const auto &params = to_code_type(callee.get_type()).arguments();
  for (size_t i = 0; i < std::min(args.size(), params.size()); ++i)
    converted[i] = is_floatbv_type(scalar_probe_type(params[i].type()));
  guard_math_arguments(id.get_function(), args, converted);
}

// `2 ** e` with a non-constant int `e` is lowered to an exact double by
// power_of_two, so it can be passed to an int parameter where it is an int in
// CPython. A negative `e` gives a float and a large one does not fit the
// parameter; both are refused at run time (#10228).
exprt function_call_expr::int_power_of_two_argument(
  const nlohmann::json &node,
  const exprt &arg,
  const typet &param_type) const
{
  if (
    !is_floatbv_type(scalar_probe_type(arg.type())) ||
    !is_signedbv_type(scalar_probe_type(param_type)) ||
    node.value("_type", "") != "BinOp" ||
    node["op"].value("_type", "") != "Pow" ||
    node["left"].value("_type", "") != "Constant" ||
    !node["left"]["value"].is_number_integer() ||
    node["left"]["value"].get<long long>() != 2 ||
    node["right"].value("_type", "") != "Name" ||
    config.ansi_c.double_width != 64 || !converter_.can_emit_runtime_guard())
    return arg;

  const typet exponent_type = converter_.get_expr(node["right"]).type();
  if (!is_bv_type(scalar_probe_type(exponent_type)))
    return arg;

  // Read the power once, here, so the guard and the argument see one value
  // even if a later argument rebinds the exponent.
  const locationt location = converter_.get_location_from_decl(call_);
  symbolt &tmp =
    converter_.create_tmp_symbol(call_, "$pow_arg$", arg.type(), exprt());
  code_declt decl(build_symbol(tmp));
  decl.location() = location;
  converter_.add_instruction(decl);
  code_assignt assign(build_symbol(tmp), arg);
  assign.location() = location;
  converter_.add_instruction(assign);
  const exprt power = build_symbol(tmp);

  // power_of_two is exact, so 1 <= 2 ** e <= 2 ** (width - 2) holds exactly
  // when 0 <= e <= width - 2.
  const exprt in_range = and_exprt(
    binary_relation_exprt(power, ">=", from_double(1.0, arg.type())),
    binary_relation_exprt(
      power,
      "<=",
      from_double(std::ldexp(1.0, bv_width(param_type) - 2), arg.type())));
  code_assertt check(in_range);
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: an int raised to a power that is negative or too large, "
    "passed to an int parameter");
  converter_.add_instruction(check);
  converter_.add_instruction(code_assumet(in_range));
  return typecast_exprt(power, param_type);
}

static std::optional<std::string> string_literal(const nlohmann::json &node)
{
  if (node.value("_type", "") == "Constant" && node["value"].is_string())
    return node["value"].get<std::string>();
  return std::nullopt;
}

// The string a byteorder argument denotes: a literal, or a module-level name
// bound exactly once, to a literal. Any other binding of the name (`global`,
// walrus, a shadowing local) makes its value flow-dependent, so it is refused.
static std::optional<std::string>
constant_byteorder(const nlohmann::json &node, const nlohmann::json &module)
{
  if (node.value("_type", "") != "Name")
    return string_literal(node);

  const std::string name = node["id"].get<std::string>();
  if (json_utils::count_name_bindings(module, name) != 1)
    return std::nullopt;
  const nlohmann::json *value = json_utils::top_level_value(module, name);
  return value ? string_literal(*value) : std::nullopt;
}

// Keyed on the resolved callee so an aliased call folds too (#7945).
bool function_call_expr::is_size_builtin() const
{
  return function_id_.get_function() == "__ESBMC_get_object_size" ||
         function_id_.get_function() == "strlen";
}

exprt function_call_expr::build_dict_size_call(const exprt &dict)
{
  const exprt bound = converter_.materialize_list_function_call(
    dict, call_, *converter_.current_block);
  const symbolt *list_size_func_sym =
    converter_.find_symbol("c:@F@__ESBMC_list_size");
  assert(list_size_func_sym);
  code_function_callt list_size_func_call;
  list_size_func_call.function() = build_symbol(*list_size_func_sym);
  list_size_func_call.arguments().push_back(
    build_member(bound, "keys", type_handler_.get_list_type()));
  list_size_func_call.type() = signedbv_typet(64);
  return list_size_func_call;
}

// Whether a class in @p ast lists @p cls as a base, by name or as a module
// attribute (`class A(array.array)`).
static bool names_as_base(const std::string &cls, const nlohmann::json &ast)
{
  if (ast.is_object() && ast.value("_type", "") == "ClassDef")
    for (const auto &base : ast["bases"])
      if (base.value("id", "") == cls || base.value("attr", "") == cls)
        return true;
  return ast.is_structured() &&
         std::any_of(ast.begin(), ast.end(), [&](const nlohmann::json &c) {
           return names_as_base(cls, c);
         });
}

// len(f()) of a dict or of a class instance, len(a * 2): a named one takes
// its own path, but an inline value reaches the size builtin, where strlen
// would read the struct bytes (#10505).
exprt function_call_expr::size_of_aggregate(
  const exprt &arg,
  const locationt &location)
{
  if (!is_size_builtin())
    return nil_exprt();
  if (
    converter_.get_dict_handler()->is_dict_type(
      converter_.ns.follow(arg.type())))
    return build_dict_size_call(arg);
  if (
    function_id_.get_function() == "strlen" &&
    converter_.is_user_class_pointer(arg.type()))
    return len_of_instance(arg, location);
  // strlen's scan has no bound when the NUL position is symbolic, as in
  // str(n) for a symbolic n; this one stops at the object's end (#10395).
  const symbolt *str_len_sym = converter_.find_symbol("c:@F@__python_str_len");
  if (
    function_id_.get_function() == "strlen" && str_len_sym && !arg.is_code() &&
    arg.type().is_pointer() &&
    type_utils::is_char_integer(arg.type().subtype()))
  {
    code_function_callt str_len_call;
    str_len_call.function() = build_symbol(*str_len_sym);
    str_len_call.arguments().push_back(arg);
    str_len_call.type() = long_long_int_type();
    str_len_call.location() = location;
    return str_len_call;
  }
  return nil_exprt();
}

exprt function_call_expr::len_of_instance(
  exprt object,
  const locationt &location)
{
  if (object.is_function_call())
    object = converter_.store_call_result(object, location, "len");
  const std::string cls = converter_.class_name_of(object.type().subtype());
  // The object may be an instance of any subclass of its static class (#9835).
  const std::optional<std::string> owner =
    converter_.family_method_owner(cls, "__len__");
  if (owner && owner->empty())
    return converter_.get_exception_handler().gen_exception_raise(
      "TypeError", "object of type '" + cls + "' has no len()");
  // A model class such as array has no MRO in the program's AST; its static
  // class is exact when no class in the program derives from it.
  const exprt dunder =
    owner || !names_as_base(cls, converter_.ast())
      ? converter_.dispatch_unary_dunder_operator("len", object, location)
      : nil_exprt();
  if (dunder.is_nil())
    throw std::runtime_error(
      "len() of an instance of class '" + cls +
      "' is not supported when its subclasses or bases leave __len__ "
      "unresolved");

  // A call typed Optional[C] may return None.
  code_ifthenelset none_guard;
  none_guard.cond() = equality_exprt(object, gen_zero(object.type()));
  codet raise("expression");
  raise.copy_to_operands(converter_.get_exception_handler().gen_exception_raise(
    "TypeError", "object of type 'NoneType' has no len()"));
  none_guard.then_case() = std::move(raise);
  none_guard.location() = location;
  converter_.current_block->copy_to_operands(none_guard);

  return converter_.checked_len_result(dunder, location);
}

exprt function_call_expr::fold_from_bytes_byteorder(
  exprt arg,
  const nlohmann::json &node,
  const symbolt &func_symbol,
  const code_typet::argumentst &params,
  std::size_t param_idx,
  const nlohmann::json &module)
{
  if (
    param_idx >= params.size() ||
    params[param_idx].get_base_name() != "byteorder" ||
    !boost::algorithm::ends_with(
      func_symbol.id.as_string(), "@C@int@F@from_bytes"))
    return arg;

  const std::optional<std::string> byteorder = constant_byteorder(node, module);
  if (byteorder != "big" && byteorder != "little")
    throw std::runtime_error(
      "int.from_bytes() byteorder must be the constant 'big' or 'little'");
  return *byteorder == "big" ? exprt(true_exprt()) : exprt(false_exprt());
}

/// The value type of \p func's `dict[K, V]` parameter \p idx, or an empty
/// type (#8016).
typet function_call_expr::dict_param_value_type(const symbolt *func, size_t idx)
  const
{
  const nlohmann::json fn = json_utils::try_find_function(
    converter_.ast()["body"], func->name.as_string());
  if (fn.empty() || idx >= fn["args"]["args"].size())
    return typet();
  return converter_.dict_annotation_value_type(
    fn["args"]["args"][idx].value("annotation", nlohmann::json()));
}

/// The indices of the call's arguments in evaluation order. The preprocessor
/// makes keywords positional and notes the order they were written in.
std::vector<size_t> function_call_expr::argument_evaluation_order(
  const code_typet::argumentst &params,
  size_t param_offset) const
{
  std::vector<size_t> order(call_["args"].size());
  std::iota(order.begin(), order.end(), 0);
  const auto noted = call_.find("esbmc_keyword_order");
  if (noted == call_.end() || order.size() + param_offset > params.size())
    return order;

  // One past a keyword's place, or 0 for a positional argument or a default.
  const auto rank = [&](size_t i) {
    const auto it = std::find(
      noted->rbegin(),
      noted->rend(),
      params[i + param_offset].get_base_name().as_string());
    return noted->rend() - it;
  };
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return rank(a) < rank(b);
  });
  return order;
}

std::optional<exprt> function_call_expr::build_positional_arguments(
  code_function_callt &call,
  size_t param_offset,
  const locationt &location,
  const symbolt *func_symbol)
{
  const auto &params = to_code_type(func_symbol->get_type()).arguments();
  const nlohmann::json &arg_nodes = call_["args"];
  const size_t first_slot = call.arguments().size();
  call.arguments().resize(first_slot + arg_nodes.size());
  for (const size_t arg_index : argument_evaluation_order(params, param_offset))
  {
    const nlohmann::json &arg_node = arg_nodes[arg_index];
    exprt &slot = call.arguments()[first_slot + arg_index];
    // An argument expression does not bind to the outer assignment's LHS.
    // Clearing `current_lhs` while evaluating each argument prevents inner
    // constructor calls (e.g. `f(A())`) from using an unrelated LHS as their
    // `self` storage; they will allocate a `$ctor_self$` temp instead
    // (GitHub #4552).
    exprt *saved_lhs = converter_.current_lhs;
    converter_.current_lhs = nullptr;
    size_t param_idx = arg_index + param_offset;
    // A dict literal argument stores its values as the parameter's dict does.
    typet &value_hint = converter_.get_dict_handler()->literal_value_type_hint;
    value_hint = dict_param_value_type(func_symbol, param_idx);
    exprt arg = converter_.convert_argument(
      call_,
      converter_.bind_numpy_constructor_argument(arg_node),
      call.arguments(),
      first_slot + arg_index);
    value_hint = typet();
    converter_.current_lhs = saved_lhs;

    // Check if the corresponding parameter is Optional / tagged.

    if (param_idx < params.size())
    {
      arg = int_power_of_two_argument(arg_node, arg, params[param_idx].type());
      refuse_float_to_int_argument(arg, params[param_idx].type(), *func_symbol);
      refuse_number_to_list_argument(arg, params[param_idx].type());
      converter_.reject_retyped_argument(arg, params[param_idx].type());
      arg = coerce_tagged_argument(arg, params[param_idx].type(), location);
    }
    else if (type_handler_.is_tagged_scalar_type(arg.type()))
      converter_.dynamic_type_handler_.refuse_tagged_argument();

    // A list passed to a callee may be mutated there (e.g. appended to), which
    // the caller's static length tracking does not observe. Mark the symbol so
    // later constant-index accesses fall back to the runtime bounds check
    // instead of a stale convert-time IndexError (GitHub #5991). Marking a
    // non-list symbol is harmless -- the flag is only read on the list
    // constant-index path.
    if (arg.is_symbol())
      converter_.mark_list_call_escaped(arg.identifier().as_string());

    // A function name passed as an argument decays to a function pointer,
    // mirroring C's implicit function-to-pointer conversion.
    if (arg.type().is_code() && arg.is_symbol())
      arg = build_address_of(arg);

    if (param_idx < params.size())
    {
      const typet &param_type = params[param_idx].type();

      // Handle character-to-string-pointer conversion
      if (
        param_type.is_pointer() &&
        type_utils::is_char_storage(param_type.subtype()) &&
        type_utils::is_char_integer(arg.type()))
      {
        // Create a single-element array to hold the character
        typet char_array_type =
          array_typet(char_type(), from_integer(2, size_type()));

        // Create a temporary variable to hold the array
        symbolt &temp_symbol = converter_.create_tmp_symbol(
          call_,
          "$char_to_str$",
          char_array_type,
          exprt()); // No initial value here

        // Declare the temporary in the current block
        code_declt temp_decl(build_symbol(temp_symbol));
        temp_decl.location() = location;
        converter_.current_block->copy_to_operands(temp_decl);

        // Assign the character to the first element. V.3: build the index in
        // IREP2 (resolved array-typed symbol source) — the byte-identical
        // round-trip of index_exprt(temp_array, .., char_type()).
        exprt temp_array = build_symbol(temp_symbol);
        exprt first_element =
          build_index(temp_array, from_integer(0, size_type()));
        code_assignt assign_char(first_element, arg);
        assign_char.location() = location;
        converter_.current_block->copy_to_operands(assign_char);

        // Assign null terminator to the second element
        exprt second_element =
          build_index(temp_array, from_integer(1, size_type()));
        code_assignt assign_null(second_element, from_integer(0, char_type()));
        assign_null.location() = location;
        converter_.current_block->copy_to_operands(assign_null);

        // Take address of the temporary variable
        arg = build_address_of(build_symbol(temp_symbol));
      }

      // An Optional parameter takes the argument wrapped; any other takes an
      // optional argument's value, since the caller narrowed it first.
      if (type_utils::is_optional_struct(param_type))
        arg = converter_.wrap_in_optional(arg, param_type);
      else
        arg = converter_.unwrap_optional_if_needed(arg, call_);

      arg = real_to_complex_argument(arg, param_type, *func_symbol);

      // Handle struct argument passed to a union-typed parameter (e.g. str |
      // T). Union parameters are stored as pointer(char[0]). When the actual
      // argument is a struct (class instance), take its address and cast to the
      // pointer type so that the attribute access handler can safely cast back
      // and dereference. Follow symbol types because class symbols use
      // symbol_typet, not struct_typet. NOTE: python_converter.cpp has a
      // complementary post-processing pass that handles the general
      // pointer-to-struct coercion case. This earlier pass is specific to the
      // char[0]* union representation and materialises non-symbol struct
      // temporaries before taking their address.
      typet arg_followed_type = converter_.ns.follow(arg.type());
      if (
        param_type.is_pointer() && param_type.subtype().is_array() &&
        type_utils::is_char_storage(param_type.subtype().subtype()) &&
        arg_followed_type.is_struct())
      {
        if (!arg.is_symbol())
        {
          // Materialize the struct in a temp variable first
          symbolt &tmp = converter_.create_tmp_symbol(
            call_, "$union_arg$", arg.type(), gen_zero(arg.type()));
          code_declt tmp_decl(build_symbol(tmp));
          tmp_decl.location() = location;
          converter_.current_block->copy_to_operands(tmp_decl);
          code_assignt tmp_assign(build_symbol(tmp), arg);
          tmp_assign.location() = location;
          converter_.current_block->copy_to_operands(tmp_assign);
          arg = build_symbol(tmp);
        }
        arg = build_typecast(build_address_of(arg), param_type);
      }

      // General object-reference coercion:
      // when a pointer parameter receives a struct object argument, pass the
      // object's address (materializing temporaries when required).
      if (
        function_type_ == FunctionType::Constructor &&
        param_type.is_pointer() && arg_followed_type.is_struct() &&
        !arg.is_address_of())
      {
        if (!arg.is_symbol())
        {
          symbolt &tmp = converter_.create_tmp_symbol(
            call_, "$ptr_arg$", arg.type(), gen_zero(arg.type()));
          code_declt tmp_decl(build_symbol(tmp));
          tmp_decl.location() = location;
          converter_.current_block->copy_to_operands(tmp_decl);
          code_assignt tmp_assign(build_symbol(tmp), arg);
          tmp_assign.location() = location;
          converter_.current_block->copy_to_operands(tmp_assign);
          arg = build_symbol(tmp);
        }

        arg = build_address_of(arg);
        if (!base_type_eq(arg.type(), param_type, converter_.ns))
          arg = build_typecast(arg, param_type);
      }
    }

    // Handle string literal constants
    // Ensure they are proper null-terminated arrays.
    // Guard: skip complex literals whose JSON "value" field is a string
    // representation of the complex number (e.g. "0.5j") — get_expr already
    // returned the correct complex struct via get_literal's annotation check.
    // Overwriting it with a string literal here would produce an
    // address-of-string argument ("got pointer, expected struct" crash).
    const bool arg_is_complex_literal =
      arg_node["_type"] == "Constant" &&
      arg_node.value("esbmc_type_annotation", std::string()) == "complex";
    // A bytes literal's JSON carries a string "value" too, but get_literal
    // already built it as a raw byte array (elements are long_long_int).
    // Rebuilding it as a NUL-terminated char array here left the callee
    // reading 8-byte elements out of a 3-byte object -- "array bounds
    // violated" on valid Python (#7550).
    const bool arg_is_bytes_literal =
      arg_node["_type"] == "Constant" && converter_.is_bytes_literal(arg_node);
    // Same issue as the complex-literal guard above: coerce_tagged_argument
    // already boxed this literal, so don't rebuild and discard the wrapper.
    const bool arg_is_tagged_param =
      param_idx < params.size() &&
      type_handler_.is_tagged_scalar_type(params[param_idx].type());
    if (
      !arg_is_complex_literal && !arg_is_bytes_literal &&
      !arg_is_tagged_param && arg_node["_type"] == "Constant" &&
      arg_node["value"].is_string())
    {
      std::string str_value = arg_node["value"].get<std::string>();
      arg = converter_.get_string_builder().build_string_literal(str_value);
    }

    arg = fold_from_bytes_byteorder(
      arg, arg_node, *func_symbol, params, param_idx, converter_.ast());

    if (is_size_builtin() && type_handler::is_list_type(arg.type()))
    {
      symbolt *list_symbol = nullptr;

      if (arg.is_symbol())
      {
        list_symbol = converter_.find_symbol(arg.identifier().as_string());
      }
      else
      {
        // get_expr() may hand back an inline list-returning call -- e.g. the
        // sorted(m) in len(sorted(m)) -- as a code_function_callt statement
        // rather than a value. Assigning that statement to a temp discards the
        // call's return value, leaving the temp at its NONDET decl and giving a
        // wrong size (#5464). materialize_list_function_call() binds the return
        // value into a temp and yields that symbol (the same path the
        // sorted()[i] subscript sibling uses, #4807); non-call args pass
        // through unchanged.
        arg = converter_.materialize_list_function_call(
          arg, call_, *converter_.current_block);

        if (arg.is_symbol())
          list_symbol = converter_.find_symbol(arg.identifier().as_string());
        else
        {
          const typet list_type = type_handler_.get_list_type();
          symbolt &tmp_list = converter_.create_tmp_symbol(
            call_, "$obj_size_list_arg$", list_type, exprt());

          code_declt tmp_decl(build_symbol(tmp_list));
          tmp_decl.location() = location;
          converter_.current_block->copy_to_operands(tmp_decl);

          code_assignt tmp_assign(build_symbol(tmp_list), arg);
          tmp_assign.location() = location;
          converter_.current_block->copy_to_operands(tmp_assign);

          list_symbol = &tmp_list;
        }
      }

      assert(list_symbol);

      const symbolt *list_size_func_sym =
        converter_.find_symbol("c:@F@__ESBMC_list_size");
      assert(list_size_func_sym);

      code_function_callt list_size_func_call;
      list_size_func_call.function() = build_symbol(*list_size_func_sym);

      // passing arguments to list_size
      list_size_func_call.arguments().push_back(build_symbol(*list_symbol));

      // setting return type
      list_size_func_call.type() = signedbv_typet(64);

      return list_size_func_call;
    }

    if (exprt size = size_of_aggregate(arg, location); size.is_not_nil())
      return size;

    // Handle function calls used as arguments
    if (arg.is_code() && arg.is_function_call())
    {
      // This is a function call being used as an argument
      // Instead of using the code expression directly, we need to create
      // a side effect expression that represents the function call's result

      // Create a side effect expression for the function call
      side_effect_expr_function_callt func_call;
      func_call.function() = arg.op1(); // The function being called

      // Handle the arguments - op2() is an arguments expression containing
      // operands
      const exprt &args_expr = to_code(arg).op2();

      // Set the type to the return type of the function
      const exprt &func_expr = arg.op1();
      bool is_constructor = false;
      typet return_type;

      if (func_expr.is_symbol())
      {
        const symbolt *func_symbol =
          converter_.ns.lookup(to_symbol_expr(func_expr));
        if (func_symbol != nullptr)
        {
          const code_typet &func_type = to_code_type(func_symbol->get_type());
          return_type = func_type.return_type();

          // Special handling for constructors
          if (return_type.id() == "constructor")
          {
            is_constructor = true;
            // For constructors, use the class type instead of "constructor"
            return_type =
              type_handler_.get_typet(func_symbol->name.as_string());
          }

          func_call.type() = return_type;
        }
        else
          // A method defined below its caller is not converted yet; its call
          // carries the type the annotation gives (#13288).
          func_call.type() = arg.type();
      }

      // Strip temporary $ctor_self$ parameters when constructors are used as
      // arguments (e.g., foo(Positive(2))). goto_sideeffects will add the
      // correct self parameter later.
      if (is_constructor)
      {
        exprt::operandst temp_args(
          args_expr.operands().begin(), args_expr.operands().end());
        func_call.arguments() = strip_ctor_self_parameters(temp_args);
      }
      else
      {
        // For non-constructors, just copy arguments
        for (const auto &operand : args_expr.operands())
          func_call.arguments().push_back(operand);
      }

      // Use the side effect expression as the argument
      arg = func_call;
    }

    if (type_handler::is_list_type(arg.type()))
    {
      // Update list element type mapping for function parameters
      const code_typet &type =
        static_cast<const code_typet &>(func_symbol->get_type());
      // `#identifier`, not the plain key: only it crosses the seam.
      const std::string arg_id =
        type_utils::argument_identifier(type.arguments().at(0)).as_string();

      converter_.get_element_type_registry().assign_from(
        arg.identifier().as_string(), arg_id);
    }

    // A `bytes`-typed parameter with a resolved length is array-by-value, so
    // the matching call-site argument is passed by value too.
    if (
      type_utils::is_bytes_array(arg.type()) && param_idx < params.size() &&
      params[param_idx].type().is_array())
    {
      slot = arg;
      continue;
    }

    reject_list_for_numpy_parameter(arg.type(), params, param_idx);
    reject_scalar_crossing_into_parameter(arg.type(), params, param_idx);

    // All array function arguments (e.g. bytes type) are handled as pointers.
    if (arg.type().is_array())
    {
      // A numpy array is modeled as a fixed-size C array, not the heap
      // PyListObject struct backing Python's `list`. Passing its address to
      // a list-typed parameter (the default for both `List[T]`-annotated and
      // untyped parameters) reinterprets raw element bytes as PyListObject
      // fields instead of decaying to a compatible element pointer, which
      // silently produced wrong results/alignment faults instead of a real
      // bug (no regression relied on this, since it never worked). Reject it
      // explicitly rather than emit an unsound cast.
      if (
        !type_utils::is_char_storage(arg.type().subtype()) &&
        param_idx < params.size() &&
        type_handler::is_list_type(params[param_idx].type()))
        throw std::runtime_error(
          "TypeError: numpy arrays cannot be passed as function "
          "parameters yet");

      if (
        arg_node["_type"] == "Constant" && arg_node["value"].is_string() &&
        !arg_is_bytes_literal)
      {
        arg = string_constantt(
          arg_node["value"].get<std::string>(),
          arg.type(),
          string_constantt::k_default);
      }
      else if (is_value_only_array(arg))
      {
        // Constant array (e.g. a folded string concat or a str-method result
        // like "{}".format(x)) or a str conditional expression must be
        // materialized before address_of_exprt.
        // The DECL alone leaves the temp uninitialised, so
        // strlen/get_object_size over it reads nondet bytes and runs past the
        // array bounds; emit an explicit assignment of the constant value
        // (mirrors the list path).
        symbolt &tmp = converter_.create_tmp_symbol(
          call_, "$const_str_arg$", arg.type(), exprt());
        code_declt tmp_decl(build_symbol(tmp));
        tmp_decl.location() = location;
        converter_.current_block->copy_to_operands(tmp_decl);
        code_assignt tmp_assign(build_symbol(tmp), arg);
        tmp_assign.location() = location;
        converter_.current_block->copy_to_operands(tmp_assign);
        arg = build_symbol(tmp);
      }
      reject_numpy_layout_mismatch(
        arg.type(), *func_symbol, param_idx, arg_is_bytes_literal);
      slot = array_argument_address(arg);
    }
    else
      slot = arg;
  }
  guard_math_model_arguments(call.arguments(), *func_symbol);
  return raise_positional_oversupply(*func_symbol);
}

// A list where a numpy array parameter is expected would be read as the
// array's elements.
void function_call_expr::reject_scalar_crossing_into_parameter(
  const typet &arg_type,
  const code_typet::argumentst &params,
  std::size_t param_idx) const
{
  if (param_idx >= params.size() || params[param_idx].type() != arg_type)
    converter_.reject_numpy_scalar_crossing(arg_type, "passing");
}

void function_call_expr::reject_list_for_numpy_parameter(
  const typet &arg_type,
  const code_typet::argumentst &params,
  size_t param_idx) const
{
  // The type probe of an assignment's value is discarded.
  if (
    param_idx >= params.size() || converter_.in_rhs_type_probe_ ||
    !type_handler::is_list_type(arg_type))
    return;
  const typet &param_type = params[param_idx].type();
  if (!param_type.is_pointer())
    return;
  typet leaf = converter_.ns.follow(param_type.subtype());
  while (leaf.is_array())
    leaf = leaf.subtype();
  if (
    type_utils::is_number_type(scalar_probe_type(leaf)) &&
    !type_utils::is_char_integer(leaf))
    throw std::runtime_error(
      "TypeError: a list passed where a numpy array parameter is expected is "
      "not supported");
}

// A numpy array passed where its parameter was typed from another call site
// would be read through the wrong element type or row length. C models take
// flat element pointers by design.
void function_call_expr::reject_numpy_layout_mismatch(
  const typet &arg_type,
  const symbolt &callee,
  size_t param_idx,
  bool is_bytes_literal) const
{
  const code_typet::argumentst &params =
    to_code_type(callee.get_type()).arguments();
  // A bytes literal is not a numpy array.
  if (
    is_bytes_literal || callee.mode != "Python" || param_idx >= params.size() ||
    !params[param_idx].type().is_pointer())
    return;
  const typet &param_type = params[param_idx].type();
  typet leaf = arg_type;
  while (leaf.is_array())
    leaf = leaf.subtype();
  if (
    !type_utils::is_number_type(scalar_probe_type(leaf)) ||
    type_utils::is_char_integer(leaf))
    return;
  const typet &target = converter_.ns.follow(param_type.subtype());
  const bool matches = target == arg_type || target == arg_type.subtype();
  if (!matches && (target.is_array() || target.id() == leaf.id()))
    throw std::runtime_error(
      "TypeError: a numpy array whose element type or shape differs from "
      "the one inferred for its parameter is not supported");
}

/// Forward keyword arguments to their parameter slots so the callee
/// receives the supplied value. The validation loop in finalize_call only
/// fills in default values for *missing* params, so kwargs would otherwise be
/// marked "provided" yet never actually passed. Subsumes the min/max-default
/// specific path: with the *_default models exposing a named `default`
/// parameter, the generic forwarding lands the value in the right slot for
/// free.
void function_call_expr::forward_keyword_arguments(
  code_function_callt &call,
  const code_typet::argumentst &params,
  const locationt &location,
  const symbolt &func_symbol)
{
  if (call_.contains("keywords") && call_["keywords"].is_array())
  {
    for (const auto &kw : call_["keywords"])
    {
      if (!kw.contains("arg") || kw["arg"].is_null())
      {
        // The preprocessor spells out a splat whose keys it knows (#9329).
        const auto &value = kw["value"];
        if (value["_type"] == "Dict" && value["keys"].empty())
          continue;
        throw std::runtime_error(
          "unsupported: a ** argument whose keys are not known statically");
      }
      const std::string kw_name = kw["arg"].get<std::string>();
      for (size_t i = 0; i < params.size(); ++i)
      {
        if (params[i].get_base_name().as_string() == kw_name)
        {
          if (call.arguments().size() <= i)
            call.arguments().resize(i + 1);
          exprt kw_val = converter_.convert_argument(
            call_, kw["value"], call.arguments(), i);
          kw_val =
            int_power_of_two_argument(kw["value"], kw_val, params[i].type());
          refuse_float_to_int_argument(kw_val, params[i].type(), func_symbol);
          refuse_number_to_list_argument(kw_val, params[i].type());
          kw_val = coerce_tagged_argument(kw_val, params[i].type(), location);
          // finalize_call emits a constructor's call itself.
          call.arguments()[i] = call_as_value(kw_val);
          break;
        }
      }
    }
  }
}

exprt function_call_expr::finalize_call(
  code_function_callt &call,
  size_t param_offset,
  const locationt &location,
  const symbolt *func_symbol,
  symbolt *obj_symbol)
{
  const auto &params = to_code_type(func_symbol->get_type()).arguments();
  forward_keyword_arguments(call, params, location, *func_symbol);

  // Add default arguments for missing parameters
  size_t num_provided_args = call_["args"].size();
  size_t total_params = params.size();

  // Calculate how many arguments will actually be present after implicit
  // additions
  size_t num_actual_args = num_provided_args;

  // For ClassMethod with no explicit args, check if object will be implicitly
  // added
  if (function_type_ == FunctionType::ClassMethod && call_["args"].empty())
  {
    // Check the exact conditions where the object is added as an argument
    bool will_add_object = false;

    if (obj_symbol)
    {
      if (type_handler_.is_tagged_scalar_type(obj_symbol->get_type()))
        will_add_object = true;
      else
      {
        std::string var_type =
          type_handler_.get_var_type(obj_symbol->name.as_string());

        if (var_type == "int" || var_type == "float")
          will_add_object = true;
      }
    }

    if (call_["func"]["value"]["_type"] == "BinOp")
      will_add_object = true;

    if (will_add_object)
      num_actual_args = 1;
  }

  // Check if we should skip validation for numpy functions
  // Numpy stub files often have incomplete/incorrect default parameter info
  // TODO: we have to revisit the function signature handling for numpy
  // functions
  bool skip_validation = false;

  if (call_["func"]["_type"] == "Attribute")
  {
    auto current = call_["func"]["value"];

    // Walk up the attribute chain to get full module path
    while (current["_type"] == "Attribute")
      current = current["value"];

    if (current["_type"] == "Name")
    {
      std::string root = current["id"].get<std::string>();

      // Check if it starts with np or numpy
      skip_validation = (root == "np" || root == "numpy");
    }
  }

  // Check which parameters are already provided (by position or keyword)
  // and fill missing parameters with default values
  std::vector<bool> provided_params(total_params, false);

  // Mark positional arguments as provided
  for (size_t i = 0; i < num_actual_args && (i + param_offset) < total_params;
       ++i)
  {
    provided_params[i + param_offset] = true;
  }

  // For constructors, self is always implicitly provided
  if (function_type_ == FunctionType::Constructor && total_params > 0)
  {
    provided_params[0] = true;
  }

  // Mark keyword arguments as provided
  if (call_.contains("keywords") && call_["keywords"].is_array())
  {
    for (const auto &kw : call_["keywords"])
    {
      if (kw.contains("arg") && !kw["arg"].is_null())
      {
        std::string kw_name = kw["arg"].get<std::string>();
        for (size_t i = 0; i < params.size(); ++i)
        {
          if (params[i].get_base_name().as_string() == kw_name)
          {
            provided_params[i] = true;
            break;
          }
        }
      }
    }
  }

  // Validate required parameters and fill missing parameters with default
  // values
  for (size_t param_idx = param_offset; param_idx < total_params; ++param_idx)
  {
    if (!provided_params[param_idx])
    {
      const auto &param_info = params[param_idx];

      // Check if parameter has a default value
      if (param_info.has_default_value())
      {
        exprt default_val = param_info.default_value();

        // Handle string default values: ensure they are properly initialized
        // Check if default value is a string array type
        // For constant string arrays, convert to string_constantt to ensure
        // proper initialization
        if (
          (default_val.type().is_array() &&
           type_utils::is_char_storage(default_val.type().subtype())) &&
          (default_val.is_constant() || default_val.id() == "constant"))
        {
          // Use existing string extraction utility
          std::string str_content =
            converter_.get_string_handler().extract_string_from_array_operands(
              default_val);

          // Create string_constantt with proper type
          if (!str_content.empty() || default_val.operands().empty())
          {
            typet string_type = default_val.type();
            default_val = string_constantt(
              str_content, string_type, string_constantt::k_default);
          }
        }

        // Handle Optional types: wrap default in Optional if needed
        default_val =
          converter_.wrap_if_optional(default_val, param_info.type());

        // Convert array to pointer if parameter type is pointer, matching the
        // conversion applied to positional arguments in
        // build_positional_arguments().
        const typet &param_type = param_info.type();
        if (default_val.type().is_array() && param_type.is_pointer())
        {
          // For string constants, use address_of
          if (default_val.id() == "string-constant")
          {
            default_val = build_address_of(default_val);
          }
          else
          {
            // For regular arrays, get base address
            default_val =
              converter_.get_string_handler().get_array_base_address(
                default_val);
          }
        }

        // Ensure arguments vector is large enough
        if (call.arguments().size() <= param_idx)
          call.arguments().resize(param_idx + 1);

        call.arguments()[param_idx] = default_val;
      }
      else if (!skip_validation)
      {
        // Parameter is missing and has no default value - this is an error
        std::string param_name = param_info.get_base_name().as_string();
        std::string func_name = function_id_.get_function();

        std::ostringstream msg;
        msg << func_name << "() missing required positional argument: '"
            << param_name << "'";

        exprt exception =
          converter_.get_exception_handler().gen_exception_raise(
            "TypeError", msg.str());
        locationt loc = converter_.get_location_from_decl(call_);
        exception.location() = std::move(loc);
        exception.location().user_provided(true);

        return exception;
      }
    }
  }

  // For constructors without current_lhs, create temp var and add self if
  // needed
  // Only add self if its placeholder is still unfilled
  if (
    (function_type_ == FunctionType::Constructor && !converter_.current_lhs) &&
    (call.arguments().front().is_nil()))
  {
    // Create temporary object as self parameter
    const std::string requested_class = function_id_.get_class();
    typet class_type =
      requested_class.empty()
        ? type_handler_.get_typet(func_symbol->name.as_string())
        : type_handler_.get_typet(requested_class);
    symbolt &temp_self =
      converter_.create_tmp_symbol(call_, "$ctor_self$", class_type, exprt());
    converter_.symbol_table().add(temp_self);

    // Add declaration for temporary object
    code_declt temp_decl(build_symbol(temp_self));
    temp_decl.location() = location;
    converter_.current_block->copy_to_operands(temp_decl);

    call.arguments().front() = gen_address_of(build_symbol(temp_self));

    converter_.coerce_dict_arguments(
      call_, to_code_type(func_symbol->get_type()), call.arguments());

    // Emit the constructor call directly as a FUNCTION_CALL instruction so
    // ESBMC inlines it (codet("expression") would produce OTHER and be
    // skipped).  Return the initialised temp_self symbol so callers such as
    // list literals receive the properly constructed object.
    call.location() = location;
    converter_.add_instruction(call);
    return build_symbol(temp_self);
  }

  return call;
}

exprt::operandst
function_call_expr::strip_ctor_self_parameters(const exprt::operandst &args)
{
  exprt::operandst new_args;
  for (const auto &arg : args)
  {
    bool is_ctor_self = false;
    if (arg.is_address_of() && !arg.operands().empty() && arg.op0().is_symbol())
    {
      const std::string &arg_id = arg.op0().identifier().as_string();
      if (arg_id.contains("$ctor_self$"))
      {
        is_ctor_self = true;
      }
    }
    if (!is_ctor_self)
    {
      new_args.push_back(arg);
    }
  }
  return new_args;
}

std::vector<std::string>
function_call_expr::find_possible_class_types(const symbolt *obj_symbol) const
{
  std::vector<std::string> possible_classes;

  if (!obj_symbol)
    return possible_classes;

  // Build cache key from symbol id; fallback to function + symbol name.
  std::string cache_key = obj_symbol->id.as_string();
  if (cache_key.empty())
    cache_key =
      converter_.current_function_name() + "::" + obj_symbol->name.as_string();

  // Check cache first.
  if (
    auto cached =
      converter_.get_function_call_cache().get_possible_class_types(cache_key))
    return *cached;

  try
  {
    typet obj_type = obj_symbol->get_type();
    if (obj_type.is_pointer())
      obj_type = obj_type.subtype();
    if (obj_type.id() == "symbol")
      obj_type = converter_.ns.follow(obj_type);

    // If type is a struct, extract the class name from the struct tag
    if (obj_type.is_struct())
    {
      possible_classes.push_back(converter_.class_name_of(obj_type));
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    // Type is a primitive (e.g., floatbv) - trace through AST to find actual
    // types
    std::string var_name = obj_symbol->name.as_string();
    nlohmann::json var_decl = json_utils::find_var_decl(
      var_name, converter_.current_function_name(), converter_.ast());

    if (
      var_decl.empty() || !var_decl.is_object() || !var_decl.contains("value"))
    {
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    const auto &value = var_decl["value"];

    // Validate JSON shape before accessing nested fields.
    if (
      !value.is_object() || !value.contains("_type") ||
      !value["_type"].is_string())
    {
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    // Check if assigned from a function call
    if (value["_type"] != "Call")
    {
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    if (
      !value.contains("func") || !value["func"].is_object() ||
      !value["func"].contains("_type") || !value["func"]["_type"].is_string() ||
      value["func"]["_type"] != "Name" || !value["func"].contains("id") ||
      !value["func"]["id"].is_string())
    {
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    std::string func_name = value["func"]["id"].get<std::string>();

    // Look up the function definition
    const auto &func_node =
      json_utils::try_find_function(converter_.ast()["body"], func_name);

    if (
      func_node.empty() || !func_node.is_object() ||
      !func_node.contains("returns") || func_node["returns"].is_null())
    {
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    const auto &returns = func_node["returns"];
    if (
      !returns.is_object() || !returns.contains("_type") ||
      !returns["_type"].is_string() || returns["_type"] != "Name" ||
      !returns.contains("id") || !returns["id"].is_string())
    {
      converter_.get_function_call_cache().set_possible_class_types(
        cache_key, possible_classes);
      return possible_classes;
    }

    std::string return_type = returns["id"].get<std::string>();

    // If return type is 'Any', analyze the function body to find actual return
    // classes
    if (
      return_type == "Any" && func_node.contains("body") &&
      func_node["body"].is_array())
    {
      std::function<void(const nlohmann::json &)> find_returns;
      find_returns = [&](const nlohmann::json &node) {
        if (
          !node.is_object() || !node.contains("_type") ||
          !node["_type"].is_string())
          return;

        std::string node_type = node["_type"].get<std::string>();

        if (
          node_type == "Return" && node.contains("value") &&
          node["value"].is_object())
        {
          const auto &ret_val = node["value"];
          if (
            ret_val.contains("_type") && ret_val["_type"].is_string() &&
            ret_val["_type"] == "Call" && ret_val.contains("func") &&
            ret_val["func"].is_object() && ret_val["func"].contains("_type") &&
            ret_val["func"]["_type"].is_string() &&
            ret_val["func"]["_type"] == "Name" &&
            ret_val["func"].contains("id") && ret_val["func"]["id"].is_string())
          {
            std::string class_name = ret_val["func"]["id"].get<std::string>();
            if (json_utils::is_class(class_name, converter_.ast()))
              possible_classes.push_back(class_name);
          }
        }
        else if (node_type == "If")
        {
          // Check both branches
          if (node.contains("body") && node["body"].is_array())
            for (const auto &stmt : node["body"])
              find_returns(stmt);
          if (node.contains("orelse") && node["orelse"].is_array())
            for (const auto &stmt : node["orelse"])
              find_returns(stmt);
        }
      };

      for (const auto &stmt : func_node["body"])
        find_returns(stmt);
    }
  }
  catch (...)
  {
    // Malformed AST — return whatever we gathered so far.
  }

  // Remove empty class names before caching.
  possible_classes.erase(
    std::remove_if(
      possible_classes.begin(),
      possible_classes.end(),
      [](const std::string &s) { return s.empty(); }),
    possible_classes.end());

  // Deduplicate while preserving order of appearance in the AST.
  {
    std::vector<std::string> unique;
    std::unordered_set<std::string> seen;
    for (const auto &cls : possible_classes)
    {
      if (seen.insert(cls).second)
        unique.push_back(cls);
    }
    possible_classes = std::move(unique);
  }

  converter_.get_function_call_cache().set_possible_class_types(
    cache_key, possible_classes);
  return possible_classes;
}

bool function_call_expr::method_exists_in_class_hierarchy(
  const std::string &class_name,
  const std::string &method_name) const
{
  // Reject empty inputs early.
  if (class_name.empty() || method_name.empty())
    return false;

  std::string cache_key = class_name + "::" + method_name;

  // Cache lookup first.
  auto cached =
    converter_.get_function_call_cache().get_method_exists(cache_key);
  if (cached.has_value())
    return cached.value();

  // Provisional negative cache write to break recursive cycles (A->B->A).
  converter_.get_function_call_cache().set_method_exists(cache_key, false);

  const auto &ast = converter_.ast();
  if (!ast.is_object() || !ast.contains("body") || !ast["body"].is_array())
    return false;

  const auto &class_node = json_utils::find_class(ast["body"], class_name);

  if (class_node.empty() || !class_node.is_object())
  {
    // Already cached as false.
    return false;
  }

  // Check only top-level class methods (FunctionDef / AsyncFunctionDef).
  if (class_node.contains("body") && class_node["body"].is_array())
  {
    for (const auto &member : class_node["body"])
    {
      if (
        !member.is_object() || !member.contains("_type") ||
        !member["_type"].is_string())
        continue;

      const std::string &member_type = member["_type"].get<std::string>();
      if (
        (member_type == "FunctionDef" || member_type == "AsyncFunctionDef") &&
        member.contains("name") && member["name"].is_string() &&
        member["name"].get<std::string>() == method_name)
      {
        // Method found — upgrade cache to true.
        converter_.get_function_call_cache().set_method_exists(cache_key, true);
        return true;
      }
    }
  }

  // Traverse bases — only if base node is valid and base id is non-empty.
  if (class_node.contains("bases") && class_node["bases"].is_array())
  {
    for (const auto &base : class_node["bases"])
    {
      if (!base.is_object() || !base.contains("id") || !base["id"].is_string())
        continue;

      std::string base_name = base["id"].get<std::string>();
      if (base_name.empty())
        continue;

      if (method_exists_in_class_hierarchy(base_name, method_name))
      {
        // Found in ancestor — upgrade cache to true.
        converter_.get_function_call_cache().set_method_exists(cache_key, true);
        return true;
      }
    }
  }

  return false;
}

exprt function_call_expr::generate_attribute_error(
  const std::string &method_name,
  const std::vector<std::string> &possible_classes,
  const typet &expected_type) const
{
  locationt location = converter_.get_location_from_decl(call_);
  std::ostringstream detail;

  if (possible_classes.size() > 1)
  {
    // Multiple possible classes
    std::string display_classes;
    for (size_t i = 0; i < possible_classes.size(); ++i)
    {
      if (i > 0)
        display_classes += ", ";
      display_classes += "'" + possible_classes[i] + "'";
    }
    detail << "object has no attribute '" << method_name
           << "' (possible types: " << display_classes << ")";
  }
  else if (possible_classes.size() == 1)
  {
    detail << "'" << possible_classes[0] << "' object has no attribute '"
           << method_name << "'";
  }
  else
  {
    detail << "object has no attribute '" << method_name << "'";
  }

  log_warning("AttributeError: {}", detail.str());

  // Raise a catchable Python AttributeError (issue #5904) rather than a bare
  // assert(false), so it can escape main() (uncaught) or be suppressed by a
  // matching `except AttributeError`.
  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "AttributeError", detail.str());
  codet throw_code("expression");
  throw_code.location() = location;
  throw_code.operands().push_back(raise);
  converter_.add_instruction(throw_code);

  // Compute fallback type: use expected_type if valid, otherwise Any
  typet fallback_type = expected_type;
  if (
    fallback_type.is_nil() || fallback_type == empty_typet() ||
    fallback_type == typet())
    fallback_type = any_type();

  exprt nondet_fallback("sideeffect", fallback_type);
  nondet_fallback.statement("nondet");
  nondet_fallback.location() = std::move(location);
  nondet_fallback.location().user_provided(true);
  nondet_fallback.location().comment("AttributeError: " + detail.str());

  return nondet_fallback;
}

/// A parameter accepts an argument of its declared type. A union parameter
/// with no representative type is opaque, and accepts any type its annotation
/// names -- the list --is-instance-check asserts over (#7876).
bool function_call_expr::argument_matches_parameter(
  const code_typet::argumentt &param,
  const typet &actual) const
{
  auto matches = [&](const typet &expected) {
    // A tagged parameter also accepts a concrete scalar that gets auto-boxed
    // later; base_type_eq alone wouldn't recognise either as a match.
    if (type_handler_.is_tagged_scalar_type(expected))
      return type_handler_.is_tagged_scalar_type(actual) ||
             type_handler_.is_numeric_scalar_type(actual) ||
             type_handler_.is_string_type(actual);

    return base_type_eq(expected, actual, converter_.ns) ||
           (type_utils::is_string_type(expected) &&
            type_utils::is_string_type(actual));
  };

  if (matches(param.type()))
    return true;

  // Only an opaque parameter can hold every member of its annotation; a typed
  // one would reinterpret a member it cannot represent.
  if (!python_expr::is_void_pointer(param.type()))
    return false;

  // A C-declared or frontend-built callee, such as len's object-size
  // intrinsic, names no parameter and has no annotation to check.
  if (param.get_identifier().empty())
    return true;

  // Python parameters are registered as symbols alongside their identifier.
  const symbolt *param_symbol = converter_.ns.lookup(param.get_identifier());
  assert(param_symbol != nullptr);

  // Compared as typets: migrate_type crashes on an argument whose type is an
  // array without a size.
  for (const type2tc &alternative : param_symbol->python_annotation_types)
    if (matches(migrate_type_back(alternative)))
      return true;

  return false;
}

exprt function_call_expr::check_argument_types(
  const symbolt *func_symbol,
  const nlohmann::json &args,
  const nlohmann::json &keywords) const
{
  // Only perform type checking if --strict-types is enabled
  if (!config.options.get_bool_option("strict-types"))
    return nil_exprt();

  const code_typet &func_type = to_code_type(func_symbol->get_type());
  const auto &params = func_type.arguments();

  // Determine parameter offset based on actual function signature
  size_t param_offset = 0;

  if (function_type_ == FunctionType::InstanceMethod)
  {
    // Instance methods always have 'self' as first parameter
    param_offset = 1;
  }
  else if ((function_type_ == FunctionType::ClassMethod) && (!params.empty()))

  // For class methods, check if first parameter is actually 'self' or 'cls'
  // Static methods are called as ClassMethod but don't have self/cls
  {
    const std::string &first_param = params[0].get_base_name().as_string();
    if (first_param == "self" || first_param == "cls")
      param_offset = 1;
    // Otherwise it's a static method, param_offset stays 0
  }

  for (size_t i = 0; i < args.size(); ++i)
  {
    size_t param_idx = i + param_offset;
    if (param_idx >= params.size())
      break;

    exprt arg = converter_.get_expr(args[i]);
    const typet &expected_type = params[param_idx].type();
    const typet &actual_type = arg.type();

    // Check for type mismatch
    if (!argument_matches_parameter(params[param_idx], actual_type))
    {
      std::string expected_str = type_handler_.type_to_string(expected_type);
      std::string actual_str = type_handler_.type_to_string(actual_type);

      std::ostringstream msg;
      msg << "TypeError: Argument " << (i + 1) << " has incompatible type '"
          << actual_str << "'; expected '" << expected_str << "'";

      exprt exception = converter_.get_exception_handler().gen_exception_raise(
        "TypeError", msg.str());

      // Add location information from the call
      locationt loc = converter_.get_location_from_decl(call_);
      exception.location() = std::move(loc);
      exception.location().user_provided(true);

      return exception;
    }
  }

  if (keywords.is_array())
  {
    for (const auto &keyword : keywords)
    {
      if (!keyword.contains("arg") || keyword["arg"].is_null())
        continue;

      const std::string &param_name = keyword["arg"].get<std::string>();

      size_t param_idx = params.size();
      for (size_t i = param_offset; i < params.size(); ++i)
      {
        if (params[i].get_base_name().as_string() == param_name)
        {
          param_idx = i;
          break;
        }
      }

      if (param_idx >= params.size() || !keyword.contains("value"))
        continue;

      exprt arg = converter_.get_expr(keyword["value"]);
      const typet &expected_type = params[param_idx].type();
      const typet &actual_type = arg.type();

      if (!argument_matches_parameter(params[param_idx], actual_type))
      {
        std::string expected_str = type_handler_.type_to_string(expected_type);
        std::string actual_str = type_handler_.type_to_string(actual_type);

        std::ostringstream msg;
        msg << "TypeError: Argument '" << param_name
            << "' has incompatible type '" << actual_str << "'; expected '"
            << expected_str << "'";

        exprt exception =
          converter_.get_exception_handler().gen_exception_raise(
            "TypeError", msg.str());

        locationt loc = converter_.get_location_from_decl(call_);
        exception.location() = std::move(loc);
        exception.location().user_provided(true);

        return exception;
      }
    }
  }

  return nil_exprt();
}
