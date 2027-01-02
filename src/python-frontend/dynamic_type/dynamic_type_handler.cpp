#include <python-frontend/dynamic_type/dynamic_type_handler.h>
#include <python-frontend/dynamic_type/literal_divergence.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/string/string_handler.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <util/arith/arith_tools.h>
#include <util/config/config.h>
#include <util/irep/migrate.h>
#include <util/irep/std_code.h>
#include <util/irep/std_expr.h>
#include <util/lang/c_types.h>
#include <util/lang/python_types.h>
#include <algorithm>
#include <functional>
#include <optional>
#include <cctype>

using namespace python_expr;

namespace
{
using dynamic_type_detail::assigned_value_at;
using dynamic_type_detail::collect_if_node_literal_kinds;
using dynamic_type_detail::count_bindings;
using dynamic_type_detail::single_assigned_value;

using param_kinds_t = std::unordered_map<std::string, std::string>;

bool is_int_or_bool_type(const typet &t)
{
  const type2tc probe = scalar_probe_type(t);
  return is_signedbv_type(probe) || is_unsignedbv_type(probe) ||
         is_bool_type(probe);
}

// A three-way compare result is -1/0/1, or 2 when a NaN leaves the operands
// unordered, so every ordered comparison is then false.
exprt decode_three_way(const std::string &op, const exprt &cmp)
{
  exprt zero = from_integer(BigInt(0), int_type());
  exprt one = from_integer(BigInt(1), int_type());
  if (op == "Lt")
    return build_less_than(cmp, zero);
  if (op == "LtE")
    return build_less_equal(cmp, zero);
  if (op == "Gt")
    return build_equal(cmp, one);
  assert(op == "GtE" && "unexpected operator for a three-way compare");
  return build_or(build_equal(cmp, zero), build_equal(cmp, one));
}

// Kinds of the parameters annotated (or inferred from call sites) as int,
// bool, float or str, so `return x` counts like a literal of that kind
// (#8523). With @p optional, also those annotated `Optional` of one (#9285).
param_kinds_t
collect_param_kinds(const nlohmann::json &function_node, bool optional = false)
{
  param_kinds_t kinds;
  if (!function_node.contains("args") || !function_node["args"].is_object())
    return kinds;
  for (const auto &arg : function_node["args"].value("args", nlohmann::json()))
  {
    const auto &ann = arg.value("annotation", nlohmann::json());
    std::string type = optional ? type_utils::optional_inner_name(ann) : "";
    if (type.empty() && ann.is_object())
      type = ann.value("id", "");
    if (type == "int" || type == "bool")
      kinds[arg["arg"].get<std::string>()] = "num";
    else if (type == "str" || type == "float")
      kinds[arg["arg"].get<std::string>()] = type;
  }
  return kinds;
}

// The body of `function_node` behind one assignment per parameter of a known
// kind, so that a name bound to the parameter classifies like it.
nlohmann::json body_with_param_kinds(const nlohmann::json &function_node)
{
  nlohmann::json body = nlohmann::json::array();
  for (const auto &[name, kind] : collect_param_kinds(function_node))
    body.push_back(
      {{"_type", "Assign"},
       {"targets", {{{"_type", "Name"}, {"id", name}}}},
       {"value",
        {{"_type", "Constant"},
         {"value",
          kind == "str"     ? nlohmann::json("")
          : kind == "float" ? nlohmann::json(0.0)
                            : nlohmann::json(0)}}}});
  for (const auto &stmt : function_node["body"])
    body.push_back(stmt);
  return body;
}

// "str" for `nondet_str()`, "num" for `nondet_int()` or `nondet_bool()`.
std::string nondet_call_kind(const nlohmann::json &call)
{
  if (call["func"].value("_type", "") != "Name" || !call["args"].empty())
    return "";
  const std::string callee = call["func"].value("id", "");
  if (callee == "nondet_str")
    return "str";
  return callee == "nondet_int" || callee == "nondet_bool" ? "num" : "";
}

// The kind of arithmetic on operands of kind `operand_kind`, e.g. `n + 1`
// (#9812), `-n` or `abs(n)`; none when `value` is no such arithmetic.
std::optional<std::string> arithmetic_kind(
  const nlohmann::json &value,
  const std::function<std::string(const nlohmann::json &)> &operand_kind)
{
  const std::string type = value.value("_type", "");
  if (type == "BinOp")
    return dynamic_type_detail::binop_kind(
      value["op"].value("_type", ""),
      operand_kind(value["left"]),
      operand_kind(value["right"]));
  if (type == "UnaryOp")
    return dynamic_type_detail::unary_kind(
      value["op"].value("_type", ""), operand_kind(value["operand"]));
  if (
    type == "Call" && value["func"].value("id", "") == "abs" &&
    value["args"].size() == 1 &&
    value.value("keywords", nlohmann::json::array()).empty())
    return dynamic_type_detail::unary_kind(
      "UAdd", operand_kind(value["args"][0]));
  return std::nullopt;
}

// Classifies a single `return <literal>` or `return <param>` statement:
// "num", "str", or "" if neither applies.
std::string classify_return_literal_kind(
  const nlohmann::json &ret_stmt,
  const param_kinds_t &param_kinds,
  const nlohmann::json &module_body)
{
  if (!ret_stmt.is_object() || ret_stmt.value("_type", "") != "Return")
    return "";
  if (!ret_stmt.contains("value") || ret_stmt["value"].is_null())
    return "";

  const auto &value = ret_stmt["value"];
  if (value.value("_type", "") == "Name")
  {
    auto it = param_kinds.find(value.value("id", ""));
    return it == param_kinds.end() ? "" : it->second;
  }
  const auto arithmetic = arithmetic_kind(value, [&](const nlohmann::json &op) {
    return classify_return_literal_kind(
      {{"_type", "Return"}, {"value", op}}, param_kinds, module_body);
  });
  if (arithmetic)
    return *arithmetic;
  if (value.value("_type", "") == "Call")
  {
    const std::string kind = nondet_call_kind(value);
    return kind.empty() ? dynamic_type_detail::classify_literal_value_kind(
                            value, module_body)
                        : kind;
  }
  return dynamic_type_detail::classify_literal_value_kind(value);
}

// Collects every literal return kind reachable from the tail of `block`,
// following elif chains (a nested If as the block's last statement) into
// both of their arms.
void collect_branch_return_kinds(
  const nlohmann::json &block,
  const param_kinds_t &param_kinds,
  const nlohmann::json &module_body,
  std::unordered_set<std::string> &kinds)
{
  if (!block.is_array() || block.empty())
    return;

  const auto &last = block.back();
  if (last.is_object() && last.value("_type", "") == "If")
  {
    if (last.contains("body"))
      collect_branch_return_kinds(
        last["body"], param_kinds, module_body, kinds);
    if (last.contains("orelse"))
      collect_branch_return_kinds(
        last["orelse"], param_kinds, module_body, kinds);
    return;
  }

  const std::string kind =
    classify_return_literal_kind(last, param_kinds, module_body);
  if (!kind.empty())
    kinds.insert(kind);
}

bool has_divergent_literal_returns(
  const nlohmann::json &function_node,
  const param_kinds_t &param_kinds,
  const nlohmann::json &module_body)
{
  const nlohmann::json &function_body = function_node["body"];
  if (!function_body.is_array())
    return false;

  for (size_t i = 0; i < function_body.size(); ++i)
  {
    const auto &stmt = function_body[i];
    if (!stmt.is_object() || stmt.value("_type", "") != "If")
      continue;
    if (!stmt.contains("body") || stmt["body"].empty())
      continue;

    std::unordered_set<std::string> kinds;
    collect_branch_return_kinds(stmt["body"], param_kinds, module_body, kinds);

    if (stmt.contains("orelse") && !stmt["orelse"].empty())
      collect_branch_return_kinds(
        stmt["orelse"], param_kinds, module_body, kinds);
    else if (i + 1 < function_body.size())
    {
      // No else: an idiomatic early return falls through to the next
      // statement at this level.
      const std::string next_kind = classify_return_literal_kind(
        function_body[i + 1], param_kinds, module_body);
      if (!next_kind.empty())
        kinds.insert(next_kind);
    }

    if (dynamic_type_detail::kinds_diverge(kinds))
      return true;
  }

  return false;
}

// A top-level `return a if t else b` whose arms are of different literal kinds.
bool has_divergent_ifexp_return(
  const nlohmann::json &function_node,
  const param_kinds_t &param_kinds,
  const nlohmann::json &module_body)
{
  for (const auto &stmt : function_node["body"])
  {
    if (stmt.value("_type", "") != "Return" || !stmt["value"].is_object())
      continue;
    const nlohmann::json &value = stmt["value"];
    if (value.value("_type", "") != "IfExp")
      continue;
    std::unordered_set<std::string> kinds;
    for (const char *arm : {"body", "orelse"})
      kinds.insert(classify_return_literal_kind(
        {{"_type", "Return"}, {"value", value[arm]}},
        param_kinds,
        module_body));
    kinds.erase("");
    if (dynamic_type_detail::kinds_diverge(kinds))
      return true;
  }
  return false;
}

bool has_divergent_returns(
  const nlohmann::json &function_node,
  const param_kinds_t &param_kinds,
  const nlohmann::json &module_body)
{
  // The preprocessor marks the functions a call through a function value may
  // reach when they return scalars of different types.
  return function_node.contains("esbmc_tagged_return") ||
         has_divergent_literal_returns(
           function_node, param_kinds, module_body) ||
         has_divergent_ifexp_return(function_node, param_kinds, module_body);
}

bool returns_dynamic_value(
  const nlohmann::json &function_node,
  const nlohmann::json &module_body,
  unsigned depth);

bool is_param(const nlohmann::json &function_node, const std::string &name)
{
  for (const auto &arg : function_node["args"].value("args", nlohmann::json()))
    if (arg.value("arg", "") == name)
      return true;
  return false;
}

// True when `value` reads a Name that is not one of `function_node`'s own
// parameters.
bool reads_free_name(
  const nlohmann::json &value,
  const nlohmann::json &function_node)
{
  if (
    value.is_object() && value.value("_type", "") == "Name" &&
    !is_param(function_node, value.value("id", "")))
    return true;
  if (value.is_structured())
    for (const auto &child : value)
      if (reads_free_name(child, function_node))
        return true;
  return false;
}

// True when a return in `block` (if/else arms included) yields a value that
// reads a Name that is not one of `function_node`'s own parameters.
bool returns_free_name(
  const nlohmann::json &block,
  const nlohmann::json &function_node)
{
  for (const auto &stmt : block)
  {
    if (
      stmt.value("_type", "") == "Return" &&
      reads_free_name(stmt.value("value", nlohmann::json()), function_node))
      return true;
    for (const char *arm : {"body", "orelse"})
      if (
        stmt.value("_type", "") == "If" &&
        returns_free_name(stmt[arm], function_node))
        return true;
  }
  return false;
}

// The def whose body directly holds `fn`, searched from `node` down.
const nlohmann::json *
enclosing_def(const nlohmann::json &node, const nlohmann::json &fn)
{
  if (node.is_object() && node.value("_type", "") == "FunctionDef")
    for (const auto &stmt : node["body"])
      if (&stmt == &fn)
        return &node;
  if (node.is_structured())
    for (const auto &child : node)
      if (const nlohmann::json *def = enclosing_def(child, fn))
        return def;
  return nullptr;
}

// Kinds of `function_node`'s parameters, plus those of the def enclosing it
// that a nested def can return through its closure.
param_kinds_t return_param_kinds(
  const nlohmann::json &function_node,
  const nlohmann::json &module_body)
{
  param_kinds_t kinds = collect_param_kinds(function_node, true);
  if (!returns_free_name(function_node["body"], function_node))
    return kinds;
  if (const nlohmann::json *outer = enclosing_def(module_body, function_node))
    kinds.merge(collect_param_kinds(*outer, true));
  return kinds;
}

// The def `name` names: one nested in `function_body`, else a module-level one.
const nlohmann::json *find_callee_def(
  const nlohmann::json &function_body,
  const nlohmann::json &module_body,
  const std::string &name)
{
  for (const nlohmann::json *scope : {&function_body, &module_body})
    for (const auto &stmt : *scope)
      if (
        stmt.value("_type", "") == "FunctionDef" &&
        stmt.value("name", "") == name)
        return &stmt;
  return nullptr;
}

struct argument_kinds
{
  size_t tagged = 0;
  size_t other = 0;
};

// Counts the leaves of `arg` that name a def returning a dynamic value and
// those that are anything else.
void classify_argument(
  const nlohmann::json &arg,
  const nlohmann::json &module_body,
  unsigned depth,
  argument_kinds &kinds)
{
  if (arg.value("_type", "") == "IfExp")
  {
    classify_argument(arg["body"], module_body, depth, kinds);
    classify_argument(arg["orelse"], module_body, depth, kinds);
    return;
  }
  const nlohmann::json *def =
    arg.value("_type", "") == "Name"
      ? find_callee_def(nlohmann::json::array(), module_body, arg["id"])
      : nullptr;
  if (
    const nlohmann::json *bound =
      !def && depth < 8 && arg.value("_type", "") == "Name"
        ? single_assigned_value(module_body, arg["id"])
        : nullptr)
    classify_argument(*bound, module_body, depth + 1, kinds);
  else if (
    def && count_bindings(module_body, arg["id"]) == 1 &&
    returns_dynamic_value(*def, module_body, depth + 1))
    ++kinds.tagged;
  else
    ++kinds.other;
}

// Classifies what every call of `function_node` passes for parameter `index`.
void collect_argument_kinds(
  const nlohmann::json &node,
  const nlohmann::json &function_node,
  size_t index,
  const nlohmann::json &module_body,
  unsigned depth,
  argument_kinds &kinds)
{
  if (!node.is_structured())
    return;
  if (
    node.is_object() && node.value("_type", "") == "Call" &&
    node["func"].value("_type", "") == "Name" &&
    node["func"].value("id", "") == function_node.value("name", ""))
  {
    const std::string param =
      function_node["args"]["args"][index].value("arg", "");
    bool by_keyword = false;
    for (const auto &kw : node["keywords"])
      by_keyword = by_keyword || kw.value("arg", "") == param;
    if (by_keyword || node["args"].size() <= index)
      ++kinds.other;
    else
      classify_argument(node["args"][index], module_body, depth, kinds);
  }
  for (const auto &child : node)
    collect_argument_kinds(
      child, function_node, index, module_body, depth, kinds);
}

// What `function_node`'s callers pass for the parameter `call` calls through.
argument_kinds parameter_argument_kinds(
  const nlohmann::json &call,
  const nlohmann::json &function_node,
  const nlohmann::json &module_body,
  unsigned depth)
{
  argument_kinds kinds;
  const std::string name = call["func"].value("id", "");
  const auto &params = function_node["args"]["args"];
  for (size_t i = 0; i < params.size(); ++i)
    if (params[i].value("arg", "") == name)
      collect_argument_kinds(
        module_body, function_node, i, module_body, depth, kinds);
  return kinds;
}

// A call through a parameter of `function_node` may reach a def that returns
// a dynamic value (#9030).
bool calls_dynamic_parameter(
  const nlohmann::json &call,
  const nlohmann::json &function_node,
  const nlohmann::json &module_body,
  unsigned depth)
{
  return parameter_argument_kinds(call, function_node, module_body, depth)
           .tagged > 0;
}

// `value` is a call to a function that itself returns a dynamic value.
bool calls_dynamic_function(
  const nlohmann::json &value,
  const nlohmann::json &function_node,
  const nlohmann::json &module_body,
  unsigned depth)
{
  if (!value.is_object() || value.value("_type", "") != "Call")
    return false;
  if (value.contains("esbmc_tagged_call"))
    return true;
  if (value["func"].value("_type", "") != "Name")
    return false;
  const nlohmann::json *callee = find_callee_def(
    function_node["body"], module_body, value["func"].value("id", ""));
  if (!callee)
    return calls_dynamic_parameter(value, function_node, module_body, depth);
  return callee != &function_node &&
         returns_dynamic_value(*callee, module_body, depth + 1);
}

// `node` or a node under it binds `name`: as a parameter, a def, class, import
// or except alias, or a Name stored or deleted.
bool subtree_binds_name(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_structured())
    return false;
  if (node.is_object())
  {
    const std::string type = node.value("_type", "");
    if (type == "Name")
      return node.value("id", "") == name &&
             node.value("ctx", nlohmann::json::object()).value("_type", "") !=
               "Load";
    const char *key =
      type == "arg" ? "arg"
      : type == "alias" && node.value("asname", nlohmann::json()).is_string()
        ? "asname"
        : "name";
    const nlohmann::json bound = node.value(key, nlohmann::json());
    if (bound.is_string() && bound == name)
      return true;
  }
  for (const auto &child : node)
    if (subtree_binds_name(child, name))
      return true;
  return false;
}

// `function_node` sits directly in the module body or in the body of a
// module-level class, so a name it never binds is the module-level one.
bool is_module_level_def(
  const nlohmann::json &function_node,
  const nlohmann::json &module_body)
{
  for (const auto &stmt : module_body)
  {
    if (&stmt == &function_node)
      return true;
    if (stmt.value("_type", "") == "ClassDef")
      for (const auto &member : stmt["body"])
        if (&member == &function_node)
          return true;
  }
  return false;
}

// `name`, returned by `function_node`, is bound to divergent kinds by the
// function itself (`scope_body`, its body behind its parameters) or, when the
// function is module-level and never binds it, by the module body (#9156).
bool returns_divergent_name(
  const std::string &name,
  const nlohmann::json &function_node,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body)
{
  if (
    dynamic_type_detail::scope_assigns_divergent_literal_types(
      name, scope_body, module_body))
    return true;
  return !name.empty() &&
         dynamic_type_detail::scope_assigns_divergent_literal_types(
           name, module_body, module_body) &&
         is_module_level_def(function_node, module_body) &&
         !subtree_binds_name(function_node["args"], name) &&
         !subtree_binds_name(function_node["body"], name);
}

// `pred` holds for an operand of `node`, looking through binary arithmetic.
bool any_operand(
  const nlohmann::json &node,
  const std::function<bool(const nlohmann::json &)> &pred)
{
  if (!node.is_object())
    return false;
  if (node.value("_type", "") == "BinOp")
    return any_operand(node["left"], pred) || any_operand(node["right"], pred);
  return pred(node);
}

// A return in `block` (if/else arms included) yields `name`, or arithmetic
// on it.
bool returns_operand_name(const nlohmann::json &block, const std::string &name)
{
  const auto is_name = [&](const nlohmann::json &node) {
    return node.value("_type", "") == "Name" && node.value("id", "") == name;
  };
  for (const auto &stmt : block)
  {
    const std::string kind = stmt.value("_type", "");
    if (kind == "Return" && any_operand(stmt["value"], is_name))
      return true;
    if (kind == "If")
      for (const char *arm : {"body", "orelse"})
        if (returns_operand_name(stmt[arm], name))
          return true;
  }
  return false;
}

// `call`, made in `function_node`, passes an argument `is_dynamic` accepts to
// a parameter its callee returns, or returns arithmetic on.
bool calls_returning_argument(
  const nlohmann::json &call,
  const nlohmann::json &function_node,
  const nlohmann::json &module_body,
  const std::function<bool(const nlohmann::json &)> &is_dynamic)
{
  if (call["func"].value("_type", "") != "Name")
    return false;
  const nlohmann::json *callee = find_callee_def(
    function_node["body"], module_body, call["func"].value("id", ""));
  if (!callee || callee == &function_node)
    return false;
  nlohmann::json params =
    (*callee)["args"].value("posonlyargs", nlohmann::json::array());
  for (const auto &param : (*callee)["args"]["args"])
    params.push_back(param);
  const nlohmann::json &args = call["args"];
  for (size_t i = 0; i < args.size() && i < params.size(); ++i)
    if (
      is_dynamic(args[i]) &&
      returns_operand_name((*callee)["body"], params[i].value("arg", "")))
      return true;
  return false;
}

// `value`, returned by `function_node`, is a divergent name or a forwarded
// dynamic result, arithmetic on one such as `v + v`, or a call that returns
// its divergent argument or arithmetic on it (#8971).
bool returns_divergent_operand(
  const nlohmann::json &value,
  const nlohmann::json &function_node,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body,
  const std::unordered_set<std::string> &forwarded)
{
  return any_operand(value, [&](const nlohmann::json &leaf) {
    const std::string kind = leaf.value("_type", "");
    if (kind == "Call")
      return calls_returning_argument(
        leaf, function_node, module_body, [&](const nlohmann::json &arg) {
          return returns_divergent_operand(
            arg, function_node, scope_body, module_body, forwarded);
        });
    const std::string name = kind == "Name" ? leaf.value("id", "") : "";
    return forwarded.contains(name) ||
           returns_divergent_name(name, function_node, scope_body, module_body);
  });
}

// True when `function_node` returns divergent literal kinds, or forwards the
// result of a function that does, directly or through a local (#8890).
bool returns_dynamic_value(
  const nlohmann::json &function_node,
  const nlohmann::json &module_body,
  unsigned depth)
{
  if (
    has_divergent_returns(
      function_node,
      return_param_kinds(function_node, module_body),
      module_body))
    return true;
  if (depth > 8)
    return false;
  std::unordered_set<std::string> forwarded;
  const nlohmann::json scope_body = body_with_param_kinds(function_node);
  for (const auto &stmt : function_node["body"])
  {
    const std::string type = stmt.value("_type", "");
    if (type != "Return" && type != "Assign" && type != "AnnAssign")
      continue;
    const nlohmann::json &value = stmt["value"];
    if (
      type == "Return" &&
      returns_divergent_operand(
        value, function_node, scope_body, module_body, forwarded))
      return true;
    if (!calls_dynamic_function(value, function_node, module_body, depth))
      continue;
    if (type == "Return")
      return true;
    if (type == "AnnAssign")
      forwarded.insert(stmt["target"].value("id", ""));
    else if (stmt["targets"].size() == 1)
      forwarded.insert(stmt["targets"][0].value("id", ""));
  }
  return false;
}
// The literal kind a value of `type` has, as classify_literal_value_kind
// names it: "num" for an int or bool, "str" for a str, else "".
std::string scalar_kind(const typet &type)
{
  if (is_int_or_bool_type(type))
    return "num";
  if (is_floatbv_type(scalar_probe_type(type)))
    return "float";
  return type_utils::is_string_type(type) ? "str" : "";
}

// The text of `node` when it is a str literal that CPython interns, i.e. one
// spelled as an identifier: every occurrence of it is one object. Decided on
// the source, since the converter folds computed strings into the same
// constant a literal gives.
std::optional<std::string> interned_str_text(const nlohmann::json &node)
{
  if (
    node.value("_type", "") != "Constant" || !node["value"].is_string() ||
    node.contains("encoded_bytes"))
    return std::nullopt;
  const std::string text = node["value"];

  auto is_word = [](unsigned char c) { return std::isalnum(c) || c == '_'; };
  if (
    text.empty() || std::isdigit(static_cast<unsigned char>(text[0])) ||
    !std::all_of(text.begin(), text.end(), is_word))
    return std::nullopt;
  return text;
}

// `name` has one binding in the whole module, a top-level assignment, so it
// names one object for the whole run.
bool bound_once_at_top_level(
  const nlohmann::json &module_body,
  const std::string &name)
{
  return count_bindings(module_body, name) == 1 &&
         std::any_of(
           module_body.begin(), module_body.end(), [&](const auto &stmt) {
             return assigned_value_at(stmt, name) != nullptr;
           });
}
} // namespace

dynamic_type_handler::dynamic_type_handler(
  python_converter &converter,
  type_handler &type_handler)
  : converter_(converter), type_handler_(type_handler)
{
}

std::unordered_set<std::string> dynamic_type_handler::detect_dynamic_type_names(
  const nlohmann::json &if_node) const
{
  std::unordered_set<std::string> dynamic_type_names;

  std::unordered_map<std::string, std::unordered_set<std::string>> kinds;
  std::unordered_map<std::string, int> leaf_count;
  int leaf_total = 0;

  // Module scope by default, or the current function's body.
  const nlohmann::json &module_body = converter_.ast()["body"];
  nlohmann::json func_def;
  nlohmann::json scoped_body;
  const nlohmann::json *scope_body = &module_body;
  if (!converter_.current_function_name().empty())
  {
    func_def = json_utils::try_find_function(
      module_body, converter_.current_function_name());
    if (!func_def.empty() && func_def.contains("body"))
    {
      scoped_body = body_with_param_kinds(func_def);
      scope_body = &scoped_body;
    }
  }

  if (!collect_if_node_literal_kinds(
        if_node,
        kinds,
        leaf_count,
        leaf_total,
        *scope_body,
        converter_.kind_module_body()))
    return dynamic_type_names;

  // A path through a leaf that assigns nothing keeps the name's value, or
  // leaves it unbound, so that a read there raises.
  for (auto &[name, kind_set] : kinds)
  {
    const symbolt *existing =
      converter_.symbol_table().find_symbol(bound_symbol_id(name).to_string());
    if (
      joins_divergent_kinds(
        name, existing, kind_set, existing && leaf_count[name] < leaf_total))
      dynamic_type_names.insert(name);
  }

  return dynamic_type_names;
}

bool dynamic_type_handler::joins_divergent_kinds(
  const std::string &name,
  const symbolt *existing,
  std::unordered_set<std::string> &kinds,
  bool keeps_value) const
{
  const bool declared_any =
    existing && python_expr::is_void_pointer(migrate_symbol_type(*existing));
  if (
    existing && !declared_any &&
    !type_handler_.is_numeric_scalar_type(migrate_symbol_type(*existing)) &&
    !type_handler_.is_string_type(migrate_symbol_type(*existing)))
    return false;
  // `C.v` is tagged only at module level, where its store is a global one.
  if (
    name.contains('.') &&
    (!existing || !converter_.current_function_name().empty()))
    return false;

  // The value bound before the `if` is the one a path that skips every
  // assignment keeps. An already tagged name keeps its slot, and a retyped
  // one holds its value in a symbol other than `existing`.
  if (
    existing && !declared_any && !is_tagged(name) &&
    !converter_.is_retyped(existing->id))
    kinds.insert(scalar_kind(existing->get_type()));
  else if (keeps_value)
    return false;
  kinds.erase("");
  return dynamic_type_detail::kinds_diverge(kinds);
}

std::unordered_set<std::string>
dynamic_type_handler::detect_dynamic_type_attributes(
  const std::string &class_name) const
{
  std::unordered_set<std::string> result;
  const nlohmann::json &module_body = converter_.ast()["body"];

  const nlohmann::json *class_node = nullptr;
  for (const auto &stmt : module_body)
  {
    if (
      stmt.is_object() && stmt.value("_type", "") == "ClassDef" &&
      stmt.value("name", "") == class_name)
    {
      class_node = &stmt;
      break;
    }
  }
  if (!class_node || !class_node->contains("body"))
    return result;

  // Attribute names this class assigns via self.<attr>.
  std::unordered_set<std::string> self_attrs;
  for (const auto &member : (*class_node)["body"])
  {
    if (member.value("_type", "") != "FunctionDef" || !member.contains("body"))
      continue;
    for (const auto &stmt : member["body"])
    {
      auto [target, value] = dynamic_type_detail::assign_target_value(stmt);
      (void)value;
      if (
        target && target->value("_type", "") == "Attribute" &&
        target->contains("value") && (*target)["value"].is_object() &&
        (*target)["value"].value("_type", "") == "Name" &&
        (*target)["value"].value("id", "") == "self")
        self_attrs.insert(target->value("attr", ""));
    }
  }

  for (const auto &attr : self_attrs)
    if (attribute_kinds_diverge(attr))
      result.insert(attr);
  return result;
}

// Only one class declares `attr`, and the stores into an attribute of that
// name across every module the program reaches assign it diverging literal
// kinds: an instance of an imported class may be rebound by the entry module.
bool dynamic_type_handler::attribute_kinds_diverge(
  const std::string &attr) const
{
  std::unordered_set<std::string> owners;
  std::unordered_set<std::string> kinds;
  for (const nlohmann::json *body : converter_.reachable_module_bodies())
  {
    const auto declaring =
      dynamic_type_detail::classes_declaring_attribute(*body, attr);
    owners.insert(declaring.begin(), declaring.end());
    const auto assigned =
      dynamic_type_detail::collect_attribute_literal_kinds(*body, attr);
    kinds.insert(assigned.begin(), assigned.end());
  }
  return owners.size() <= 1 && dynamic_type_detail::kinds_diverge(kinds);
}

void dynamic_type_handler::declare_dynamic_type_names(
  const std::unordered_set<std::string> &dynamic_type_names,
  const nlohmann::json &ast_node,
  bool copy_existing)
{
  for (const auto &name : dynamic_type_names)
  {
    const symbol_id tag_sid = bound_symbol_id(name);

    // A pre-existing variable already has GOTO instructions carrying its old
    // (non-struct) type; retyping that symbol in place would leave those
    // instructions inconsistent with the symbol table, which whole-program
    // pointer analysis assumes agree. Create a new struct-typed symbol
    // instead and alias the name to it, mirroring the straight-line retype
    // heuristic, but without ever reverting the alias, since surviving the
    // join is the point.
    std::string tag_id = tag_sid.to_string();
    symbolt *existing_symbol = converter_.symbol_table().find_symbol(tag_id);
    if (existing_symbol != nullptr)
    {
      std::string new_id;
      unsigned gen = 1;
      do
      {
        new_id = tag_id + "$tag" + std::to_string(gen++);
      } while (converter_.symbol_table().find_symbol(new_id) != nullptr);

      locationt alias_location = converter_.get_location_from_decl(ast_node);
      std::string alias_module_name = alias_location.get_file().as_string();
      symbolt alias_symbol = converter_.create_symbol(
        alias_module_name,
        name,
        new_id,
        alias_location,
        type_handler_.get_tagged_object_type());
      alias_symbol.lvalue = true;
      alias_symbol.file_local = !converter_.get_current_func_name().empty();
      alias_symbol.is_extern = false;

      symbolt *alias_symbol_ptr =
        converter_.symbol_table().move_symbol_to_context(alias_symbol);
      aliases_[tag_id] = new_id;

      if (
        !converter_.get_current_func_name().empty() &&
        !converter_.is_global_variable(tag_sid))
      {
        code_declt alias_decl(build_symbol(*alias_symbol_ptr));
        alias_decl.location() = alias_location;
        converter_.add_instruction(alias_decl);
      }

      // Initialize from the pre-existing value, in case something reads the
      // alias before a branch's assign() runs.
      // A name declared Any holds no scalar to copy, and both arms assign it.
      if (
        !copy_existing ||
        python_expr::is_void_pointer(migrate_symbol_type(*existing_symbol)))
        continue;
      exprt existing_value = build_symbol(*existing_symbol);
      for (const codet &instr : build_tag_field_assigns(
             build_symbol(*alias_symbol_ptr), existing_value, alias_location))
        converter_.add_instruction(instr);
      continue;
    }

    locationt tag_location = converter_.get_location_from_decl(ast_node);
    std::string tag_module_name = tag_location.get_file().as_string();
    symbolt tag_symbol = converter_.create_symbol(
      tag_module_name,
      name,
      tag_sid.to_string(),
      tag_location,
      type_handler_.get_tagged_object_type());
    tag_symbol.lvalue = true;
    tag_symbol.file_local = !converter_.get_current_func_name().empty();
    tag_symbol.is_extern = false;

    symbolt *tag_symbol_ptr =
      converter_.symbol_table().move_symbol_to_context(tag_symbol);

    if (
      !converter_.get_current_func_name().empty() &&
      !converter_.is_global_variable(tag_sid))
    {
      code_declt tag_decl(build_symbol(*tag_symbol_ptr));
      tag_decl.location() = tag_location;
      converter_.add_instruction(tag_decl);
    }
  }
}

symbol_id dynamic_type_handler::bound_symbol_id(const std::string &name) const
{
  symbol_id sid = converter_.create_symbol_id();
  const std::size_t dot = name.find('.');
  if (dot == std::string::npos)
  {
    sid.set_object(name);
    return sid;
  }
  sid.set_function("");
  sid.set_class(name.substr(0, dot));
  sid.set_object(name.substr(dot + 1));
  return sid;
}

bool dynamic_type_handler::is_tagged(const std::string &name) const
{
  if (tagged_names_.contains(name))
    return true;

  const std::string tag_id = bound_symbol_id(name).to_string();
  if (aliases_.contains(tag_id))
    return true;

  const symbolt *sym = converter_.symbol_table().find_symbol(tag_id);
  return sym && type_handler_.is_tagged_scalar_type(sym->get_type());
}

std::string
dynamic_type_handler::tagged_symbol_id(const std::string &name) const
{
  const std::string tag_id = bound_symbol_id(name).to_string();
  auto alias = aliases_.find(tag_id);
  return alias != aliases_.end() ? alias->second : tag_id;
}

bool dynamic_type_handler::tagged_binop_result_may_be_tagged(
  const std::string &op) const
{
  return op == "Add";
}

exprt dynamic_type_handler::interned_str_payload(
  const std::string &text,
  const exprt &rhs,
  exprt &elem_size)
{
  elem_size = from_integer(text.size() + 1, size_type());
  const std::string id = "py:@interned_str@" + text;
  if (!converter_.symbol_table().find_symbol(id))
  {
    symbolt sym;
    sym.id = id;
    sym.name = "interned_str$" + text;
    sym.set_type(migrate_type(rhs.type()));
    sym.set_value(migrate_expr(rhs));
    sym.static_lifetime = true;
    sym.is_extern = false;
    converter_.symbol_table().add(sym);
  }
  const symbolt *sym = converter_.symbol_table().find_symbol(id);
  return build_typecast(
    converter_.get_string_handler().get_array_base_address(build_symbol(*sym)),
    pointer_typet(empty_typet()));
}

exprt dynamic_type_handler::module_name_payload(
  const exprt &rhs,
  const locationt &location,
  std::vector<codet> &instructions,
  exprt &elem_size)
{
  if (!rhs.is_symbol())
    return nil_exprt();
  const type2tc rhs_probe = scalar_probe_type(rhs.type());
  if (
    !is_signedbv_type(rhs_probe) && !is_unsignedbv_type(rhs_probe) &&
    !is_floatbv_type(rhs_probe))
    return nil_exprt();
  const symbolt *source =
    converter_.symbol_table().find_symbol(to_symbol_expr(rhs).get_identifier());
  if (!source)
    return nil_exprt();
  const std::string name = source->name.as_string();
  symbol_id sid = converter_.create_symbol_id();
  sid.set_object(name);
  if (
    sid.global_to_string() != source->id.as_string() ||
    !bound_once_at_top_level(converter_.ast()["body"], name))
    return nil_exprt();

  const std::string object_id = source->id.as_string() + "$object";
  if (!converter_.symbol_table().find_symbol(object_id))
  {
    symbolt object;
    object.id = object_id;
    object.name = name + "$object";
    object.set_type(migrate_type(rhs.type()));
    object.lvalue = true;
    object.static_lifetime = true;
    object.is_extern = false;
    converter_.symbol_table().add(object);
  }
  const symbolt *object = converter_.symbol_table().find_symbol(object_id);

  // The name is never rebound, so every store writes the same value.
  code_assignt store(build_symbol(*object), rhs);
  store.location() = location;
  instructions.push_back(store);

  elem_size = type_handler_.tagged_scalar_byte_size(rhs);
  return build_typecast(
    build_address_of(build_symbol(*object)), pointer_typet(empty_typet()));
}

exprt dynamic_type_handler::int_payload(const exprt &value) const
{
  const symbolt *copy_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_int_copy");
  assert(copy_func && "__python_scalar_int_copy not found in symbol table");
  return build_call_expr(*copy_func, pointer_typet(empty_typet()), {value});
}

exprt dynamic_type_handler::double_payload(const exprt &value) const
{
  const symbolt *copy_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_double_copy");
  assert(copy_func && "__python_scalar_double_copy not found in symbol table");
  return build_call_expr(*copy_func, pointer_typet(empty_typet()), {value});
}

exprt dynamic_type_handler::build_scalar_payload(
  const exprt &rhs,
  const locationt &location,
  std::vector<codet> &instructions,
  exprt &elem_size)
{
  exprt value_to_store = rhs;
  if (is_bool_type(type_utils::scalar_kind(rhs.type())))
    value_to_store =
      build_typecast(rhs, signedbv_typet(config.ansi_c.long_long_int_width));

  symbolt &backing = converter_.create_tmp_symbol(
    location, "$scalar_tag$", value_to_store.type(), value_to_store);
  code_declt backing_decl(build_symbol(backing));
  backing_decl.copy_to_operands(value_to_store);
  backing_decl.location() = location;
  instructions.push_back(backing_decl);

  // A runtime string has no statically known length -- measure it with
  // the bounded-length helper, +1 for the trailing NUL.
  if (
    value_to_store.type().is_pointer() &&
    type_utils::is_char_integer(value_to_store.type().subtype()))
  {
    const symbolt *strlen_func = converter_.symbol_table().find_symbol(
      "c:@F@__python_scalar_strlen_bounded");
    assert(
      strlen_func &&
      "__python_scalar_strlen_bounded not found in symbol table");
    exprt base_addr = converter_.get_string_handler().get_array_base_address(
      build_symbol(backing));
    exprt len_call = build_call_expr(*strlen_func, size_type(), {base_addr});
    elem_size = build_add(len_call, from_integer(1, size_type()), size_type());
  }
  else
    elem_size = type_handler_.tagged_scalar_byte_size(value_to_store);

  // A pointer `backing` already refers to non-expiring storage, so use it
  // as `.value` directly. Anything else lives in `backing`'s own stack
  // storage, which goes DEAD at branch exit, so it needs an explicit copy.
  if (value_to_store.type().is_pointer())
    return build_typecast(build_symbol(backing), pointer_typet(empty_typet()));

  const type2tc stored_kind = type_utils::scalar_kind(value_to_store.type());
  if (stored_kind == long_long_int_type2())
    return int_payload(build_symbol(backing));

  if (stored_kind == double_type2())
    return double_payload(build_symbol(backing));

  const symbolt *copy_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_tag_copy");
  assert(copy_func && "__python_scalar_tag_copy not found in symbol table");
  exprt backing_addr = build_typecast(
    build_address_of(build_symbol(backing)), pointer_typet(empty_typet()));
  return build_call_expr(
    *copy_func, pointer_typet(empty_typet()), {backing_addr, elem_size});
}

std::vector<codet> dynamic_type_handler::build_tag_field_assigns(
  const exprt &tag_expr,
  const exprt &rhs,
  const locationt &location,
  const std::optional<std::string> &interned_text)
{
  std::vector<codet> instructions;

  // Tags built from one object share it as their payload, so `is` between
  // them holds (#9348).
  exprt elem_size;
  exprt tag_value;
  if (
    interned_text && rhs.type().is_array() &&
    type_utils::is_char_integer(rhs.type().subtype()))
    tag_value = interned_str_payload(*interned_text, rhs, elem_size);
  else
    tag_value = module_name_payload(rhs, location, instructions, elem_size);
  if (tag_value.is_nil())
    tag_value = build_scalar_payload(rhs, location, instructions, elem_size);

  // Normalise to the canonical str type before hashing, so type_id
  // doesn't vary with length or array-vs-pointer shape. A bool keeps its
  // own tag although its payload was widened to an int above.
  typet type_id_source = rhs.type();
  if (type_handler_.is_string_type(type_id_source))
    type_id_source = pointer_typet(char_type());
  exprt type_id_value = type_handler_.tagged_scalar_type_id(type_id_source);

  code_assignt value_assign(
    build_member(tag_expr, "value", pointer_typet(empty_typet())), tag_value);
  value_assign.location() = location;
  instructions.push_back(value_assign);

  code_assignt type_id_assign(
    build_member(tag_expr, "type_id", size_type()), type_id_value);
  type_id_assign.location() = location;
  instructions.push_back(type_id_assign);

  code_assignt size_assign(
    build_member(tag_expr, "size", size_type()), elem_size);
  size_assign.location() = location;
  instructions.push_back(size_assign);

  code_assignt float_idx_assign(
    build_member(tag_expr, "float_idx", size_type()),
    from_integer(BigInt(0), size_type()));
  float_idx_assign.location() = location;
  instructions.push_back(float_idx_assign);

  return instructions;
}

symbolt *dynamic_type_handler::find_tag_symbol(const std::string &name) const
{
  symbolt *tag_symbol =
    converter_.symbol_table().find_symbol(tagged_symbol_id(name));
  assert(
    tag_symbol &&
    "tagged scalar symbol must already be declared before its branches are "
    "converted");
  return tag_symbol;
}

void dynamic_type_handler::assign(
  const exprt &rhs,
  const locationt &location,
  const std::string &name,
  codet &target_block,
  const nlohmann::json &value_node)
{
  symbolt *tag_symbol = find_tag_symbol(name);

  for (const codet &instr : build_tag_field_assigns(
         build_symbol(*tag_symbol),
         rhs,
         location,
         interned_str_text(value_node)))
    target_block.copy_to_operands(instr);
}

void dynamic_type_handler::assign_to_lvalue(
  const exprt &rhs,
  const locationt &location,
  const exprt &tagged_lvalue,
  codet &target_block)
{
  for (const codet &instr :
       build_tag_field_assigns(tagged_lvalue, rhs, location))
    target_block.copy_to_operands(instr);
}

void dynamic_type_handler::resolve_read(symbolt *&symbol) const
{
  auto alias = aliases_.find(symbol->id.as_string());
  if (alias != aliases_.end())
  {
    if (symbolt *tagged = converter_.symbol_table().find_symbol(alias->second))
      symbol = tagged;
  }
}

exprt dynamic_type_handler::float_type_id() const
{
  return type_handler_.tagged_scalar_type_id(double_type());
}

exprt dynamic_type_handler::is_number_arg(const exprt &tagged) const
{
  return build_typecast(
    type_handler_.tagged_scalar_is_number(
      build_member(tagged, "type_id", size_type())),
    int_type());
}

exprt dynamic_type_handler::tagged_is_zero(const exprt &tagged) const
{
  const exprt payload =
    build_member(tagged, "value", pointer_typet(empty_typet()));
  auto read_as = [&](const typet &type) {
    return build_dereference(
      build_typecast(payload, pointer_typet(type)), type);
  };
  const typet ll = signedbv_typet(config.ansi_c.long_long_int_width);
  return if_exprt(
    build_equal(build_member(tagged, "type_id", size_type()), float_type_id()),
    build_equal(read_as(double_type()), from_double(0.0, double_type())),
    build_equal(read_as(ll), from_integer(BigInt(0), ll)));
}

exprt dynamic_type_handler::build_literal_compare_call(
  const std::string &num_func_name,
  const std::string &float_func_name,
  const std::string &str_func_name,
  const exprt &tagged,
  const exprt &literal)
{
  exprt tagged_addr = build_address_of(tagged);

  if (literal.type().is_array())
  {
    const symbolt *str_func =
      converter_.symbol_table().find_symbol("c:@F@" + str_func_name);
    assert(
      str_func && "tagged-vs-literal str helper not found in symbol table");
    exprt lit_type_id = type_handler_.tagged_scalar_type_id(literal.type());
    exprt lit_addr =
      converter_.get_string_handler().get_array_base_address(literal);
    exprt lit_size = type_handler_.tagged_scalar_byte_size(literal);

    return build_call_expr(
      *str_func, int_type(), {tagged_addr, lit_type_id, lit_addr, lit_size});
  }

  if (!type_utils::is_number_type(literal.type()))
    throw std::runtime_error(
      "comparing a dynamically-typed variable against this literal type is "
      "not yet supported");

  const bool float_literal = is_floatbv_type(scalar_probe_type(literal.type()));
  exprt lit_value = build_typecast(
    literal,
    float_literal ? double_type()
                  : signedbv_typet(config.ansi_c.long_long_int_width));
  const symbolt *num_func = converter_.symbol_table().find_symbol(
    "c:@F@" + (float_literal ? float_func_name : num_func_name));
  assert(num_func && "tagged-vs-literal num helper not found in symbol table");
  return build_call_expr(
    *num_func,
    int_type(),
    {tagged_addr, is_number_arg(tagged), lit_value, float_type_id()});
}

exprt dynamic_type_handler::build_eq_literal(
  const exprt &tagged,
  const exprt &literal)
{
  exprt call = build_literal_compare_call(
    "__python_scalar_eq_num",
    "__python_scalar_eq_float",
    "__python_scalar_eq_str",
    tagged,
    literal);
  return build_equal(call, from_integer(1, int_type()));
}

exprt dynamic_type_handler::handle_comparison(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  const bool lhs_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  const bool rhs_tagged = type_handler_.is_tagged_scalar_type(rhs.type());
  const bool ordered = type_utils::is_ordered_comparison(op);

  if (lhs_tagged && rhs_tagged)
  {
    if (ordered)
      return build_ordered_obj(op, lhs, rhs);

    const symbolt *eq_obj_func =
      converter_.symbol_table().find_symbol("c:@F@__python_scalar_eq_obj");
    assert(eq_obj_func && "__python_scalar_eq_obj not found in symbol table");
    exprt call = build_call_expr(
      *eq_obj_func,
      int_type(),
      {build_address_of(lhs),
       build_address_of(rhs),
       type_handler_.tagged_scalar_type_id(long_long_int_type()),
       type_handler_.tagged_scalar_type_id(bool_type()),
       float_type_id()});
    exprt equal = build_equal(call, from_integer(1, int_type()));
    return op == "NotEq" ? build_not(equal) : equal;
  }

  const exprt &tagged = lhs_tagged ? lhs : rhs;
  const exprt &other = lhs_tagged ? rhs : lhs;
  if (ordered)
  {
    // Comparison isn't symmetric like ==, so a literal on the left (e.g.
    // `5 < x`) needs the operator mirrored before dispatch.
    static const std::unordered_map<std::string, std::string> mirrored_op = {
      {"Lt", "Gt"}, {"Gt", "Lt"}, {"LtE", "GtE"}, {"GtE", "LtE"}};
    const std::string effective_op = lhs_tagged ? op : mirrored_op.at(op);
    return build_ordered_literal(effective_op, tagged, other);
  }

  // A tagged value is never None, so it equals an Optional only when the
  // Optional holds an equal value (#11153).
  const bool optional_other = type_utils::is_optional_struct(other.type()) &&
                              (other.is_symbol() || other.id() == "member");
  const exprt equal =
    optional_other
      ? build_and(
          build_not(build_member(other, "is_none", bool_type())),
          build_eq_literal(tagged, converter_.unwrap_optional_if_needed(other)))
      : build_eq_literal(tagged, other);
  return op == "NotEq" ? build_not(equal) : equal;
}

exprt dynamic_type_handler::build_ordered_literal(
  const std::string &op,
  const exprt &tagged,
  const exprt &literal)
{
  return decode_three_way(
    op,
    build_literal_compare_call(
      "__python_scalar_cmp_num",
      "__python_scalar_cmp_float",
      "__python_scalar_cmp_str",
      tagged,
      literal));
}

exprt dynamic_type_handler::build_ordered_obj(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  const symbolt *cmp_obj_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_cmp_obj");
  assert(cmp_obj_func && "__python_scalar_cmp_obj not found in symbol table");
  exprt cmp = build_call_expr(
    *cmp_obj_func,
    int_type(),
    {build_address_of(lhs),
     build_address_of(rhs),
     type_handler_.tagged_scalar_type_id(long_long_int_type()),
     type_handler_.tagged_scalar_type_id(bool_type()),
     float_type_id()});
  return decode_three_way(op, cmp);
}

exprt dynamic_type_handler::build_add_literal(
  const exprt &tagged,
  const exprt &literal,
  bool tagged_is_left)
{
  exprt tagged_addr = build_address_of(tagged);

  if (literal.type().is_array())
  {
    const symbolt *add_str_func =
      converter_.symbol_table().find_symbol("c:@F@__python_scalar_add_str");
    assert(add_str_func && "__python_scalar_add_str not found in symbol table");
    exprt lit_type_id = type_handler_.tagged_scalar_type_id(literal.type());
    exprt lit_addr =
      converter_.get_string_handler().get_array_base_address(literal);
    exprt lit_size = type_handler_.tagged_scalar_byte_size(literal);

    return build_call_expr(
      *add_str_func,
      pointer_typet(char_type()),
      {tagged_addr,
       lit_type_id,
       lit_addr,
       lit_size,
       from_integer(BigInt(tagged_is_left ? 1 : 0), int_type())});
  }

  if (!is_int_or_bool_type(literal.type()))
    throw std::runtime_error(
      "adding a dynamically-typed variable to this literal type is not yet "
      "supported");

  exprt lit_value =
    build_typecast(literal, signedbv_typet(config.ansi_c.long_long_int_width));

  const symbolt *add_num_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_add_num");
  assert(add_num_func && "__python_scalar_add_num not found in symbol table");
  return build_call_expr(
    *add_num_func,
    signedbv_typet(config.ansi_c.long_long_int_width),
    {tagged_addr, is_number_arg(tagged), lit_value, float_type_id()});
}

exprt dynamic_type_handler::build_sub_literal(
  const exprt &tagged,
  const exprt &literal,
  bool tagged_is_left)
{
  if (!is_int_or_bool_type(literal.type()))
    throw std::runtime_error(
      "subtracting a dynamically-typed variable and this literal type is "
      "not yet supported");

  const symbolt *sub_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_sub_num");
  assert(sub_func && "__python_scalar_sub_num not found in symbol table");

  exprt tagged_addr = build_address_of(tagged);
  exprt lit_value =
    build_typecast(literal, signedbv_typet(config.ansi_c.long_long_int_width));

  return build_call_expr(
    *sub_func,
    signedbv_typet(config.ansi_c.long_long_int_width),
    {tagged_addr,
     is_number_arg(tagged),
     lit_value,
     from_integer(BigInt(tagged_is_left ? 1 : 0), int_type()),
     float_type_id()});
}

exprt dynamic_type_handler::build_addsub_literal(
  const std::string &op,
  const exprt &tagged,
  const exprt &literal,
  bool tagged_is_left)
{
  const bool float_literal =
    is_floatbv_type(python_expr::scalar_probe_type(literal.type()));
  if (!float_literal && !is_int_or_bool_type(literal.type()))
    throw std::runtime_error(
      "operator '" + op +
      "' between a dynamically-typed variable and this literal type is not "
      "yet supported");

  const symbolt *func = converter_.symbol_table().find_symbol(
    "c:@F@__python_scalar_addsub_num_obj");
  assert(func && "__python_scalar_addsub_num_obj not found in symbol table");

  const typet long_long = signedbv_typet(config.ansi_c.long_long_int_width);
  return build_call_expr(
    *func,
    type_handler_.get_tagged_object_type(),
    {build_address_of(tagged),
     is_number_arg(tagged),
     float_literal ? from_integer(BigInt(0), long_long)
                   : build_typecast(literal, long_long),
     float_literal
       ? build_typecast(literal, double_type())
       : build_typecast(from_integer(BigInt(0), long_long), double_type()),
     from_integer(BigInt(float_literal ? 1 : 0), int_type()),
     from_integer(BigInt(tagged_is_left ? 1 : 0), int_type()),
     from_integer(BigInt(op == "Sub" ? 1 : 0), int_type()),
     type_handler_.tagged_scalar_type_id(long_long_int_type()),
     float_type_id()});
}

/// The scalar.c function and result type of `/`, `//` (#10555), `*` or `%`
/// on numbers, with @p suffix ("" for a literal operand, "_dyn" for two tags).
static std::pair<std::string, typet>
division_function(const std::string &op, const std::string &suffix)
{
  static const std::unordered_map<std::string, std::string> names = {
    {"FloorDiv", "floordiv"}, {"Mult", "mul"}, {"Mod", "mod"}};
  const auto name = names.find(op);
  if (name == names.end())
    return {"c:@F@__python_scalar_div_num" + suffix, double_type()};
  return {
    "c:@F@__python_scalar_" + name->second + "_num" + suffix,
    signedbv_typet(config.ansi_c.long_long_int_width)};
}

bool dynamic_type_handler::is_tagged_arithmetic(const std::string &op)
{
  static const std::unordered_set<std::string> ops = {
    "Add", "Sub", "Div", "FloorDiv", "Mult", "Mod"};
  return ops.contains(op);
}

/// Where `*` or `%` on @p lhs and @p rhs is valid in CPython but not on
/// numbers: a str repeated by an int, or a str formatted by `%`. Neither is
/// modelled here. False for any other operator.
exprt dynamic_type_handler::unmodelled_str_operand(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs) const
{
  if (op != "Mult" && op != "Mod")
    return false_exprt();
  const exprt str_id =
    type_handler_.tagged_scalar_type_id(pointer_typet(char_type()));
  // Whether @p operand holds a str, or else an int or a bool.
  auto kind = [&](const exprt &operand, bool str) -> exprt {
    const typet &type = operand.type();
    if (!type_handler_.is_tagged_scalar_type(type))
    {
      return gen_boolean(!str && is_int_or_bool_type(type));
    }
    const exprt type_id = build_member(operand, "type_id", size_type());
    if (str)
      return build_equal(type_id, str_id);
    return type_handler_.tagged_scalar_type_matches(
      type_id, long_long_int_type());
  };
  if (op == "Mod")
    return kind(lhs, true);
  return build_or(
    build_and(kind(lhs, true), kind(rhs, false)),
    build_and(kind(lhs, false), kind(rhs, true)));
}

/// Claims, as unsupported, that @p lhs `op` @p rhs is not a str repeated or
/// formatted, then assumes it.
void dynamic_type_handler::claim_numeric_operands(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location)
{
  const exprt unmodelled = unmodelled_str_operand(op, lhs, rhs);
  if (unmodelled.is_false())
    return;
  if (!converter_.can_emit_runtime_guard())
    throw std::runtime_error(
      "operator '" + op + "' on a dynamically-typed str is not yet supported");
  code_assertt check(build_not(unmodelled));
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    op == "Mod" ? "Unsupported: % formatting of a dynamically-typed str"
                : "Unsupported: repeating a dynamically-typed str");
  converter_.add_instruction(check);
  converter_.add_instruction(code_assumet(build_not(unmodelled)));
}

exprt dynamic_type_handler::build_div_literal(
  const std::string &op,
  const exprt &tagged,
  const exprt &literal,
  bool tagged_is_left,
  const locationt &location)
{
  if (!is_int_or_bool_type(literal.type()))
    throw std::runtime_error(
      "operator '" + op +
      "' between a dynamically-typed variable and this literal type is not "
      "yet supported");

  const auto [div_name, div_type] = division_function(op, "");
  const symbolt *div_func = converter_.symbol_table().find_symbol(div_name);
  assert(div_func && "scalar division function not found in symbol table");

  exprt tagged_addr = build_address_of(tagged);
  exprt lit_value =
    build_typecast(literal, signedbv_typet(config.ansi_c.long_long_int_width));

  // A catchable raise, not an assert, so it's guarded only when the tag
  // holds a number.
  if (op != "Mult")
    guard_zero_division(
      tagged_is_left
        ? build_equal(lit_value, from_integer(BigInt(0), lit_value.type()))
        : tagged_is_zero(tagged),
      type_handler_.tagged_scalar_is_number(
        build_member(tagged, "type_id", size_type())),
      location);

  return build_call_expr(
    *div_func,
    div_type,
    {tagged_addr,
     is_number_arg(tagged),
     lit_value,
     from_integer(BigInt(tagged_is_left ? 1 : 0), int_type()),
     float_type_id()});
}

bool dynamic_type_handler::yields_tagged_number(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs) const
{
  return (op == "Add" || op == "Sub") &&
         !type_handler_.is_string_type(lhs.type()) &&
         !type_handler_.is_string_type(rhs.type());
}

exprt dynamic_type_handler::handle_arithmetic(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location)
{
  const bool lhs_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  const bool rhs_tagged = type_handler_.is_tagged_scalar_type(rhs.type());
  // `/` always gives a float, so its helpers read a float payload. `+` and `-`
  // give a tagged number whenever a float is possible (#10459).
  const bool tagged_number_result = yields_tagged_number(op, lhs, rhs);
  if (op != "Div" && !tagged_number_result)
    refuse_float_tag_operation(lhs, rhs, location);
  claim_numeric_operands(op, lhs, rhs, location);

  // Equality can settle a type_id mismatch without knowing either type;
  // arithmetic cannot, since it needs the concrete type to pick an operation.
  if (lhs_tagged && rhs_tagged)
  {
    if (op == "Add")
      return build_add_tagged(lhs, rhs);
    if (op == "Sub")
      return tagged_number_result ? build_sub_obj_tagged(lhs, rhs)
                                  : build_sub_tagged(lhs, rhs);
    return build_div_tagged(op, lhs, rhs, location);
  }

  if (tagged_number_result)
    return lhs_tagged ? build_addsub_literal(op, lhs, rhs, true)
                      : build_addsub_literal(op, rhs, lhs, false);

  if (op == "Add")
    return lhs_tagged ? build_add_literal(lhs, rhs, /*tagged_is_left=*/true)
                      : build_add_literal(rhs, lhs, /*tagged_is_left=*/false);

  if (op == "Sub")
    return lhs_tagged ? build_sub_literal(lhs, rhs, /*tagged_is_left=*/true)
                      : build_sub_literal(rhs, lhs, /*tagged_is_left=*/false);

  return lhs_tagged ? build_div_literal(op, lhs, rhs, true, location)
                    : build_div_literal(op, rhs, lhs, false, location);
}

exprt dynamic_type_handler::build_neg_tagged(
  const exprt &tagged,
  const locationt &location)
{
  exprt zero = from_integer(0, signedbv_typet(config.ansi_c.int_width));
  refuse_float_tag_operation(zero, tagged, location);
  guard_type_error("Sub", zero, tagged, location);
  return build_sub_literal(tagged, zero, /*tagged_is_left=*/false);
}

exprt dynamic_type_handler::build_add_tagged(const exprt &lhs, const exprt &rhs)
{
  const symbolt *add_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_add_obj_dyn");
  assert(add_func && "__python_scalar_add_obj_dyn not found in symbol table");

  exprt lhs_type_id = build_member(lhs, "type_id", size_type());
  exprt rhs_type_id = build_member(rhs, "type_id", size_type());
  exprt str_type_id =
    type_handler_.tagged_scalar_type_id(pointer_typet(char_type()));
  exprt lhs_is_str =
    build_typecast(build_equal(lhs_type_id, str_type_id), int_type());
  exprt rhs_is_str =
    build_typecast(build_equal(rhs_type_id, str_type_id), int_type());

  return build_call_expr(
    *add_func,
    type_handler_.get_tagged_object_type(),
    {build_address_of(lhs),
     is_number_arg(lhs),
     lhs_is_str,
     build_address_of(rhs),
     is_number_arg(rhs),
     rhs_is_str,
     type_handler_.tagged_scalar_type_id(long_long_int_type()),
     str_type_id,
     float_type_id()});
}

exprt dynamic_type_handler::build_sub_tagged(const exprt &lhs, const exprt &rhs)
{
  const symbolt *sub_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_sub_num_dyn");
  assert(sub_func && "__python_scalar_sub_num_dyn not found in symbol table");

  return build_call_expr(
    *sub_func,
    signedbv_typet(config.ansi_c.long_long_int_width),
    {build_address_of(lhs),
     is_number_arg(lhs),
     build_address_of(rhs),
     is_number_arg(rhs),
     float_type_id()});
}

exprt dynamic_type_handler::build_sub_obj_tagged(
  const exprt &lhs,
  const exprt &rhs)
{
  const symbolt *sub_func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_sub_obj_dyn");
  assert(sub_func && "__python_scalar_sub_obj_dyn not found in symbol table");

  return build_call_expr(
    *sub_func,
    type_handler_.get_tagged_object_type(),
    {build_address_of(lhs),
     is_number_arg(lhs),
     build_address_of(rhs),
     is_number_arg(rhs),
     type_handler_.tagged_scalar_type_id(long_long_int_type()),
     float_type_id()});
}

exprt dynamic_type_handler::build_div_tagged(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location)
{
  const auto [div_name, div_type] = division_function(op, "_dyn");
  const symbolt *div_func = converter_.symbol_table().find_symbol(div_name);
  assert(div_func && "scalar division function not found in symbol table");

  if (op != "Mult")
    guard_zero_division(
      tagged_is_zero(rhs),
      build_and(
        type_handler_.tagged_scalar_is_number(
          build_member(lhs, "type_id", size_type())),
        type_handler_.tagged_scalar_is_number(
          build_member(rhs, "type_id", size_type()))),
      location);

  return build_call_expr(
    *div_func,
    div_type,
    {build_address_of(lhs),
     is_number_arg(lhs),
     build_address_of(rhs),
     is_number_arg(rhs),
     float_type_id()});
}

exprt dynamic_type_handler::operands_type_ok(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs) const
{
  const bool lhs_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  const bool rhs_tagged = type_handler_.is_tagged_scalar_type(rhs.type());
  if (!lhs_tagged || !rhs_tagged)
  {
    const exprt &tagged = lhs_tagged ? lhs : rhs;
    const typet &literal_type = (lhs_tagged ? rhs : lhs).type();
    exprt tagged_type_id = build_member(tagged, "type_id", size_type());
    return build_or(
      type_utils::is_number_type(literal_type)
        ? type_handler_.tagged_scalar_is_number(tagged_type_id)
        : type_handler_.tagged_scalar_type_matches(
            tagged_type_id, literal_type),
      unmodelled_str_operand(op, lhs, rhs));
  }

  exprt lhs_type_id = build_member(lhs, "type_id", size_type());
  exprt rhs_type_id = build_member(rhs, "type_id", size_type());
  exprt lhs_is_num = type_handler_.tagged_scalar_is_number(lhs_type_id);
  exprt rhs_is_num = type_handler_.tagged_scalar_is_number(rhs_type_id);
  exprt both_num = build_and(lhs_is_num, rhs_is_num);
  if (op != "Add" && is_tagged_arithmetic(op))
    return build_or(both_num, unmodelled_str_operand(op, lhs, rhs));
  if (op == "Add")
  {
    exprt str_type_id =
      type_handler_.tagged_scalar_type_id(pointer_typet(char_type()));
    return build_or(
      both_num,
      build_and(
        build_equal(lhs_type_id, str_type_id),
        build_equal(rhs_type_id, str_type_id)));
  }
  return build_and(
    build_equal(lhs_is_num, rhs_is_num),
    build_or(lhs_is_num, build_equal(lhs_type_id, rhs_type_id)));
}

void dynamic_type_handler::guard_type_error(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location)
{
  if (!converter_.can_emit_catchable_guard())
    return;

  static const std::unordered_map<std::string, std::string> symbols = {
    {"Add", "+"},
    {"Sub", "-"},
    {"Div", "/"},
    {"FloorDiv", "//"},
    {"Mult", "*"},
    {"Mod", "%"}};
  auto symbol = symbols.find(op);
  const std::string message =
    symbol == symbols.end()
      ? "comparison not supported between these types"
      : "unsupported operand type(s) for " + symbol->second;
  converter_.emit_guarded_raise(
    build_not(operands_type_ok(op, lhs, rhs)), "TypeError", message, location);
}

void dynamic_type_handler::guard_zero_division(
  const exprt &is_zero,
  const exprt &type_ok,
  const locationt &location)
{
  exprt raise = converter_.get_exception_handler().gen_exception_raise(
    "ZeroDivisionError", "division by zero");
  code_expressiont throw_code(raise);

  code_ifthenelset guard;
  guard.cond() = build_and(type_ok, is_zero);
  guard.then_case() = std::move(throw_code);
  guard.location() = location;
  guard.location().property("skipped");
  converter_.add_instruction(guard);
}

exprt dynamic_type_handler::build_isinstance_check(
  const exprt &tagged,
  const std::string &type_name,
  bool type_is_user_class) const
{
  exprt tagged_type_id = build_member(tagged, "type_id", size_type());

  if (type_name == "bool")
    return build_equal(
      tagged_type_id, type_handler_.tagged_scalar_type_id(bool_type()));

  // len() results are stored with size_t's type_id.
  if (type_name == "int")
    return build_or(
      type_handler_.tagged_scalar_type_matches(
        tagged_type_id, long_long_int_type()),
      build_equal(
        tagged_type_id, type_handler_.tagged_scalar_type_id(size_type())));

  if (type_name == "float")
    return build_equal(
      tagged_type_id, type_handler_.tagged_scalar_type_id(double_type()));

  if (type_name == "str")
    return build_equal(
      tagged_type_id,
      type_handler_.tagged_scalar_type_id(pointer_typet(char_type())));

  // object is Python's top type; every value is an instance of it.
  if (type_name == "object")
    return true_exprt();

  // A tag only ever holds a bool, int, float or str -- get_var_assign refuses
  // every other rvalue -- so no aggregate or user class can ever match (#7075).
  static const std::unordered_set<std::string> unholdable = {
    "NoneType",
    "bytearray",
    "bytes",
    "complex",
    "dict",
    "frozenset",
    "list",
    "range",
    "set",
    "tuple",
    "type"};
  if (type_is_user_class || unholdable.contains(type_name))
    return false_exprt();

  throw std::runtime_error(
    "isinstance() against this type is not yet supported for a "
    "dynamically-typed variable");
}

exprt dynamic_type_handler::build_len(
  const exprt &tagged,
  const locationt &location)
{
  if (!converter_.in_type_probe())
  {
    if (!converter_.can_emit_operand_statement())
      throw std::runtime_error(
        "len() of a dynamically-typed variable here is not yet supported");
    exprt is_str = build_equal(
      build_member(tagged, "type_id", size_type()),
      type_handler_.tagged_scalar_type_id(pointer_typet(char_type())));
    converter_.emit_guarded_raise(
      build_not(is_str), "TypeError", "object has no len()", location);
  }

  const symbolt *strlen_func = converter_.symbol_table().find_symbol(
    "c:@F@__python_scalar_strlen_bounded");
  assert(
    strlen_func && "__python_scalar_strlen_bounded not found in symbol table");
  exprt chars = build_typecast(
    build_member(tagged, "value", pointer_typet(empty_typet())),
    pointer_typet(char_type()));
  return build_typecast(
    build_call_expr(*strlen_func, size_type(), {chars}), long_long_int_type());
}

exprt dynamic_type_handler::build_truthiness(const exprt &tagged)
{
  const symbolt *func =
    converter_.symbol_table().find_symbol("c:@F@__python_scalar_truthy");
  assert(func && "__python_scalar_truthy not found in symbol table");
  exprt call = build_call_expr(
    *func,
    int_type(),
    {build_address_of(tagged),
     type_handler_.tagged_scalar_type_id(pointer_typet(char_type())),
     type_handler_.tagged_scalar_type_id(double_type())});
  return build_not(build_equal(call, from_integer(0, int_type())));
}

bool dynamic_type_handler::parameter_call_returns_tagged(
  const nlohmann::json &call) const
{
  const nlohmann::json &module_body = converter_.ast()["body"];
  const nlohmann::json function_node = json_utils::try_find_function(
    module_body, converter_.current_function_name());
  if (function_node.empty() || !function_node.contains("args"))
    return false;
  const argument_kinds kinds =
    parameter_argument_kinds(call, function_node, module_body, 0);
  return kinds.tagged > 0 && kinds.other == 0;
}

bool dynamic_type_handler::detect_dynamic_return_type(
  const nlohmann::json &function_node) const
{
  return returns_dynamic_value(function_node, converter_.ast()["body"], 0) ||
         returns_tagged_value(function_node) ||
         returns_divergent_self_attribute(function_node);
}

// A method returning `self.<attr>` of one kind and a literal or another
// attribute of another, such as `return self.v` (an int) beside
// `return "neg"`. Every return must have a known kind.
bool dynamic_type_handler::returns_divergent_self_attribute(
  const nlohmann::json &function_node) const
{
  const symbolt *tag = converter_.symbol_table().find_symbol(
    "tag-" + converter_.current_classname());
  if (tag == nullptr || !tag->get_type().is_struct())
    return false;
  const struct_typet &clazz = to_struct_type(tag->get_type());
  std::vector<nlohmann::json> returns;
  json_utils::collect_return_values(function_node["body"], returns);
  std::unordered_set<std::string> kinds;
  bool reads_attribute = false;
  for (const auto &value : returns)
  {
    const bool self_attr = value.value("_type", "") == "Attribute" &&
                           value["value"].value("id", "") == "self";
    const irep_idt attr = self_attr ? value.value("attr", "") : "";
    if (self_attr && !clazz.has_component(attr))
      return false;
    const std::string kind =
      self_attr ? scalar_kind(clazz.get_component(attr).type())
                : dynamic_type_detail::classify_literal_value_kind(value);
    if (kind.empty())
      return false;
    kinds.insert(kind);
    reads_attribute |= self_attr;
  }
  return reads_attribute && dynamic_type_detail::kinds_diverge(kinds);
}

bool dynamic_type_handler::reads_tagged_attribute(
  const nlohmann::json &value,
  const nlohmann::json &function_node) const
{
  if (
    value.value("_type", "") != "Attribute" ||
    value["value"].value("_type", "") != "Name")
    return false;
  const std::string owner = value["value"].value("id", "");
  const nlohmann::json *bound =
    count_bindings(function_node, owner) == 1
      ? dynamic_type_detail::assigned_value_in(function_node, owner)
      : nullptr;
  if (
    bound == nullptr || bound->value("_type", "") != "Call" ||
    (*bound)["func"].value("_type", "") != "Name")
    return false;
  const symbolt *tag = converter_.symbol_table().find_symbol(
    "tag-" + (*bound)["func"].value("id", ""));
  if (tag == nullptr || !tag->get_type().is_struct())
    return false;
  const struct_typet &clazz = to_struct_type(tag->get_type());
  const irep_idt attr = value.value("attr", "");
  return clazz.has_component(attr) &&
         type_handler_.is_tagged_scalar_type(clazz.get_component(attr).type());
}

bool dynamic_type_handler::calls_tagged_def(const nlohmann::json &value) const
{
  if (
    value.value("_type", "") != "Call" ||
    value["func"].value("_type", "") != "Name")
    return false;
  symbol_id sid = converter_.create_symbol_id();
  sid.set_class("");
  sid.set_function(value["func"].value("id", ""));
  const symbolt *def = converter_.symbol_table().find_symbol(sid.to_string());
  return def != nullptr && def->get_type().is_code() &&
         type_handler_.is_tagged_scalar_type(
           to_code_type(def->get_type()).return_type());
}

bool dynamic_type_handler::returns_tagged_value(
  const nlohmann::json &function_node) const
{
  std::vector<nlohmann::json> returns;
  json_utils::collect_return_values(function_node["body"], returns);
  return std::any_of(returns.begin(), returns.end(), [&](const auto &value) {
    return reads_tagged_attribute(value, function_node) ||
           calls_tagged_def(value) ||
           (value.value("_type", "") == "Name" &&
            converter_.reads_mixed_param_element(
              value.value("id", ""),
              function_node,
              function_node.value("name", "")));
  });
}

bool dynamic_type_handler::scope_assigns_divergent_literal_types(
  const std::string &name,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body) const
{
  return dynamic_type_detail::scope_assigns_divergent_literal_types(
    name, scope_body, module_body);
}

exprt dynamic_type_handler::build_tagged_value(
  const exprt &value,
  const locationt &location,
  codet &target_block)
{
  symbolt &tag_symbol = converter_.create_tmp_symbol(
    location,
    "$tagged_value$",
    type_handler_.get_tagged_object_type(),
    exprt());

  code_declt tag_decl(build_symbol(tag_symbol));
  tag_decl.location() = location;
  target_block.copy_to_operands(tag_decl);

  for (const codet &instr :
       build_tag_field_assigns(build_symbol(tag_symbol), value, location))
    target_block.copy_to_operands(instr);

  return build_symbol(tag_symbol);
}

exprt dynamic_type_handler::build_numeric_conversion(
  const exprt &tagged,
  const typet &result_type,
  const locationt &location)
{
  const bool to_float = is_floatbv_type(scalar_probe_type(result_type));
  const typet int_t = signedbv_typet(config.ansi_c.long_long_int_width);

  // Built as a statement expression, so the operand, the ValueError and the
  // parse run where Python evaluates the call: once, and only when reached
  // (an and/or tail, a while test, a lambda body).
  code_blockt block;
  auto declare = [&](const std::string &name, const typet &type) {
    symbolt &sym = converter_.create_tmp_symbol(location, name, type, exprt());
    code_declt decl(build_symbol(sym));
    decl.location() = location;
    block.copy_to_operands(decl);
    return build_symbol(sym);
  };
  auto assign = [&](const exprt &lhs, const exprt &rhs) {
    code_assignt code(lhs, rhs);
    code.location() = location;
    return code;
  };

  exprt object = declare("$numeric_operand$", tagged.type());
  block.copy_to_operands(assign(object, tagged));
  exprt result = declare("$numeric_conversion$", result_type);

  exprt type_id = build_member(object, "type_id", size_type());
  exprt value = build_member(object, "value", pointer_typet(empty_typet()));

  // The parse runs only on the str path: the models read a NUL-terminated
  // string, which the bytes of an int or a float are not.
  const symbolt *is_valid = converter_.symbol_table().find_symbol(
    to_float ? "c:@F@__python_str_is_float" : "c:@F@__python_str_is_int");
  const symbolt *parse = converter_.symbol_table().find_symbol(
    to_float ? "c:@F@__python_str_to_float" : "c:@F@__python_int");
  if (!is_valid || !parse)
    throw std::runtime_error("str conversion models not in symbol table");

  const exprt text = build_typecast(value, pointer_typet(char_type()));
  std::vector<exprt> valid_args{text};
  std::vector<exprt> parse_args{text};
  if (!to_float)
  {
    const exprt base = from_integer(10, int_type());
    valid_args = {text, base};
    parse_args = {
      text, base, gen_boolean(!config.options.get_bool_option("int-encoding"))};
  }

  auto raise_if = [&](
                    code_blockt &target,
                    const exprt &cond,
                    const std::string &exception,
                    const std::string &message) {
    code_ifthenelset guard;
    guard.cond() = cond;
    guard.then_case() =
      code_expressiont(converter_.get_exception_handler().gen_exception_raise(
        exception, message));
    guard.location() = location;
    guard.location().property("skipped");
    target.copy_to_operands(guard);
  };

  code_blockt from_str;
  raise_if(
    from_str,
    build_not(build_call_expr(*is_valid, bool_type(), valid_args)),
    "ValueError",
    to_float ? "could not convert string to float"
             : "invalid literal for int()");
  from_str.copy_to_operands(
    assign(result, build_call_expr(*parse, result_type, parse_args)));

  // A bool is stored as an int (build_tag_field_assigns).
  exprt is_float =
    build_equal(type_id, type_handler_.tagged_scalar_type_id(double_type()));
  // A float payload is read through its bits: a double-typed read of a
  // pointer that may also target a str payload's bytes trips the solvers.
  exprt as_int =
    build_dereference(build_typecast(value, pointer_typet(int_t)), int_t);
  expr2tc int2;
  migrate_expr(as_int, int2);
  const expr2tc as_float2 = bitcast2tc(double_type2(), int2);
  exprt as_float = migrate_expr_back(as_float2);

  code_blockt from_number;
  if (to_float)
    from_number.copy_to_operands(assign(
      result,
      build_if(is_float, as_float, build_typecast(as_int, result_type))));
  else
  {
    raise_if(
      from_number,
      build_and(is_float, migrate_expr_back(isinf2tc(as_float2))),
      "OverflowError",
      "cannot convert float infinity to integer");
    raise_if(
      from_number,
      build_and(is_float, migrate_expr_back(isnan2tc(as_float2))),
      "ValueError",
      "cannot convert float NaN to integer");
    from_number.copy_to_operands(assign(
      result,
      build_if(is_float, build_typecast(as_float, result_type), as_int)));
  }

  code_ifthenelset dispatch;
  dispatch.cond() = build_equal(
    type_id, type_handler_.tagged_scalar_type_id(pointer_typet(char_type())));
  dispatch.then_case() = std::move(from_str);
  dispatch.else_case() = std::move(from_number);
  dispatch.location() = location;
  block.copy_to_operands(dispatch);

  code_expressiont value_of(result);
  value_of.location() = location;
  block.copy_to_operands(value_of);

  side_effect_exprt conversion("statement_expression", result_type);
  conversion.copy_to_operands(block);
  conversion.location() = location;
  return conversion;
}

void dynamic_type_handler::refuse_float_tag_operation(
  const exprt &lhs,
  const exprt &rhs,
  const locationt &location) const
{
  if (
    !dynamic_type_detail::float_tags_possible() ||
    type_handler_.is_string_type(lhs.type()) ||
    type_handler_.is_string_type(rhs.type()) || converter_.in_type_probe())
    return;
  const bool lhs_tagged = type_handler_.is_tagged_scalar_type(lhs.type());
  const bool rhs_tagged = type_handler_.is_tagged_scalar_type(rhs.type());
  if (
    !converter_.can_emit_runtime_guard() ||
    (!lhs_tagged && is_floatbv_type(scalar_probe_type(lhs.type()))) ||
    (!rhs_tagged && is_floatbv_type(scalar_probe_type(rhs.type()))))
    throw std::runtime_error(
      "arithmetic or comparison on a dynamically-typed variable that may "
      "hold a float is not yet supported");
  // The operations do not model a float payload, so a path that reaches
  // them with one is reported as unsupported and goes no further.
  for (const exprt *operand : {&lhs, &rhs})
  {
    if (!type_handler_.is_tagged_scalar_type(operand->type()))
      continue;
    const exprt not_float = build_not(build_equal(
      build_member(*operand, "type_id", size_type()),
      type_handler_.tagged_scalar_type_id(double_type())));
    code_assertt check(not_float);
    check.location() = location;
    check.location().user_provided(true);
    check.location().comment(
      "Unsupported: arithmetic or comparison on a dynamically-typed float");
    converter_.add_instruction(check);
    converter_.add_instruction(code_assumet(not_float));
  }
}

void dynamic_type_handler::refuse_tagged_argument() const
{
  throw std::runtime_error(
    "passing a dynamically-typed variable to a function is not yet "
    "supported");
}

void dynamic_type_handler::assign_tagged_object(
  const exprt &rhs,
  const locationt &location,
  const std::string &name,
  codet &target_block)
{
  symbolt *tag_symbol = find_tag_symbol(name);

  code_assignt whole_struct_copy(build_symbol(*tag_symbol), rhs);
  whole_struct_copy.location() = location;
  target_block.copy_to_operands(whole_struct_copy);
}

dynamic_type_handler::scope_guard::scope_guard(
  dynamic_type_handler &handler,
  const std::unordered_set<std::string> &dynamic_type_names)
  : handler_(handler)
{
  for (const auto &c : dynamic_type_names)
    if (handler_.tagged_names_.insert(c).second)
      added_.insert(c);
}

dynamic_type_handler::scope_guard::~scope_guard()
{
  for (const auto &a : added_)
    handler_.tagged_names_.erase(a);
}
