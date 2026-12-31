#pragma once

#include <algorithm>
#include <functional>
#include <optional>
#include <nlohmann/json.hpp>
#include <python-frontend/json_utils.h>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Pure-AST literal-kind divergence detection, shared by dynamic_type_handler
// and the annotation pre-pass (which has no symbol table to check against).
namespace dynamic_type_detail
{
inline bool
field_is(const nlohmann::json &node, const char *field, const std::string &name)
{
  return node.contains(field) && node[field].is_string() &&
         node[field].get<std::string>() == name;
}

inline std::string context_of(const nlohmann::json &node)
{
  if (!node.contains("ctx") || !node["ctx"].is_object())
    return "";
  return node["ctx"].value("_type", "");
}

inline bool lists_name(const nlohmann::json &node, const std::string &name)
{
  if (!node.contains("names") || !node["names"].is_array())
    return false;
  for (const auto &listed : node["names"])
    if (listed.is_string() && listed.get<std::string>() == name)
      return true;
  return false;
}

// `node` binds `name` by assignment, parameter, def, class, import, pattern,
// `global`, `nonlocal`, `except`, `del` or any other target.
inline bool binds_name_at(const nlohmann::json &node, const std::string &name)
{
  const std::string type = node.value("_type", "");
  if (type == "Name")
    return field_is(node, "id", name) && context_of(node) != "Load";
  if (type == "arg")
    return field_is(node, "arg", name);
  return field_is(node, "name", name) || field_is(node, "asname", name) ||
         field_is(node, "rest", name) || lists_name(node, name);
}

inline size_t
count_bindings(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_structured())
    return 0;
  size_t count = node.is_object() && binds_name_at(node, name);
  for (const auto &child : node)
    count += count_bindings(child, name);
  return count;
}

// The value `node` binds to `name` when it is `name = value`.
inline const nlohmann::json *
assigned_value_at(const nlohmann::json &node, const std::string &name)
{
  const std::string type = node.value("_type", "");
  if (
    type == "Assign" && node["targets"].size() == 1 &&
    node["targets"][0].value("id", "") == name)
    return &node["value"];
  if (
    type == "AnnAssign" && node["target"].value("id", "") == name &&
    node.contains("value") && !node["value"].is_null())
    return &node["value"];
  return nullptr;
}

inline const nlohmann::json *
assigned_value_in(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_structured())
    return nullptr;
  if (node.is_object())
    if (const nlohmann::json *value = assigned_value_at(node, name))
      return value;
  for (const auto &child : node)
    if (const nlohmann::json *found = assigned_value_in(child, name))
      return found;
  return nullptr;
}

// The value `name = value` binds, when that is the only binding of `name`
// anywhere in the module.
inline const nlohmann::json *single_assigned_value(
  const nlohmann::json &module_body,
  const std::string &name)
{
  return count_bindings(module_body, name) == 1
           ? assigned_value_in(module_body, name)
           : nullptr;
}

// The name a call's `func` spells, `m.f` for an attribute of a name, and
// its last component; both "" for any other shape.
inline std::pair<std::string, std::string>
callee_names(const nlohmann::json &func)
{
  if (
    func.value("_type", "") != "Attribute" || !func.contains("value") ||
    func["value"].value("_type", "") != "Name")
    return {func.value("id", ""), func.value("id", "")};
  const std::string attr = func.value("attr", "");
  return {func["value"].value("id", "") + "." + attr, attr};
}

// The kind of a scalar type named `type`, "" for any other name.
inline std::string scalar_name_kind(const std::string &type)
{
  if (type == "str")
    return "str";
  if (type == "int" || type == "bool")
    return "num";
  return type == "float" ? "float" : "";
}

// The kind a nondet_<type> function named `leaf` returns, "" for any other.
inline std::string nondet_leaf_kind(const std::string &leaf)
{
  return leaf.starts_with("nondet_") ? scalar_name_kind(leaf.substr(7)) : "";
}

// The kind of a literal constant's value.
inline std::string constant_kind(const nlohmann::json &lit)
{
  if (lit.is_string())
    return "str";
  if (lit.is_number_integer() || lit.is_boolean())
    return "num";
  return lit.is_number_float() ? "float" : "";
}

// Classifies a literal constant, a nondet_<type> call, plain or qualified
// by a module as in `_sv_verifier.nondet_str()`, or a call to a function
// with a scalar return annotation (e.g. `mk()` where `def mk() -> str`);
// "" otherwise. `module_body` holds the FunctionDefs a call may name, a
// qualified call `m.mk()` naming one called `m.mk`. It may be left empty
// where a caller has no access to the full module (the annotation
// pre-pass).
inline std::string classify_literal_value_kind(
  const nlohmann::json &value,
  const nlohmann::json &module_body = nlohmann::json(),
  unsigned depth = 0);

// The kind a builtin conversion or measure returns, "" for any other name.
inline std::string builtin_call_kind(const std::string &callee)
{
  static const std::unordered_map<std::string, std::string> kinds = {
    {"str", "str"}, {"int", "num"}, {"len", "num"}, {"float", "float"}};
  const auto it = kinds.find(callee);
  return it == kinds.end() ? "" : it->second;
}

// The kind of `left op right` for integer arithmetic; "" for any other
// operands, whose result depends on the values.
inline std::string binop_kind(
  const std::string &op,
  const std::string &left,
  const std::string &right)
{
  static const std::unordered_set<std::string> integer_ops = {
    "Add", "Sub", "Mult", "Mod", "FloorDiv"};
  if (left == "str" && right == "str" && op == "Add")
    return "str";
  return left == "num" && right == "num" && integer_ops.contains(op) ? "num"
                                                                     : "";
}

// The kind of `op operand`: `not` gives a bool, `-`, `+` and `~` keep a
// number's kind (`~` only an int's); "" for any other operand.
inline std::string unary_kind(const std::string &op, const std::string &operand)
{
  if (op == "Not")
    return "num";
  if (op == "Invert")
    return operand == "num" ? "num" : "";
  return (op == "USub" || op == "UAdd") &&
             (operand == "num" || operand == "float")
           ? operand
           : "";
}

// The kind a module-level def named `callee` returns, by its annotation.
inline std::string annotated_return_kind(
  const std::string &callee,
  const nlohmann::json &module_body)
{
  if (module_body.is_array())
  {
    for (const auto &stmt : module_body)
    {
      if (
        !stmt.is_object() || stmt.value("_type", "") != "FunctionDef" ||
        stmt.value("name", "") != callee || !stmt.contains("returns") ||
        stmt["returns"].is_null())
        continue;

      const std::string ret_kind =
        scalar_name_kind(stmt["returns"].value("id", ""));
      if (!ret_kind.empty())
        return ret_kind;
    }
  }

  return "";
}

// The kind `self.<name>()` returns: every class defining `name` must agree on
// one scalar return annotation, as `self` may be an instance of any of them.
inline std::string
method_return_kind(const std::string &name, const nlohmann::json &module_body)
{
  std::string agreed;
  if (!module_body.is_array())
    return agreed;
  for (const auto &cls : module_body)
  {
    if (!cls.is_object() || cls.value("_type", "") != "ClassDef")
      continue;
    for (const auto &stmt : cls["body"])
    {
      if (
        stmt.value("_type", "") != "FunctionDef" ||
        stmt.value("name", "") != name)
        continue;
      const std::string kind =
        stmt.contains("returns") && stmt["returns"].is_object()
          ? scalar_name_kind(stmt["returns"].value("id", ""))
          : "";
      if (kind.empty() || (!agreed.empty() && kind != agreed))
        return "";
      agreed = kind;
    }
  }
  return agreed;
}

// Whether some `global` statement declares `name`.
inline bool declares_global(const nlohmann::json &node, const std::string &name)
{
  if (!node.is_structured())
    return false;
  if (node.is_object() && node.value("_type", "") == "Global")
    for (const auto &declared : node["names"])
      if (declared == name)
        return true;
  for (const auto &child : node)
    if (declares_global(child, name))
      return true;
  return false;
}

// The value of the one module-level `name = value`, where no function can
// rebind `name`; a parameter or local of the same name elsewhere is another
// variable.
inline const nlohmann::json *module_instance_value(
  const nlohmann::json &module_body,
  const std::string &name)
{
  if (!module_body.is_array() || declares_global(module_body, name))
    return nullptr;
  const nlohmann::json *bound = nullptr;
  for (const auto &stmt : module_body)
  {
    if (!stmt.is_object())
      continue;
    const std::string type = stmt.value("_type", "");
    if (
      (type == "FunctionDef" || type == "ClassDef") &&
      stmt.value("name", "") == name)
      return nullptr;
    if (const nlohmann::json *value = assigned_value_at(stmt, name))
    {
      if (bound)
        return nullptr;
      bound = value;
    }
  }
  return bound;
}

// Whether `callee` spells `self.<leaf>` or `<name>.<leaf>` for a module-level
// `name = Class(...)` of a class defined in the module.
inline bool is_instance_call(
  const std::string &callee,
  const std::string &leaf,
  const nlohmann::json &module_body)
{
  if (callee.size() <= leaf.size() + 1)
    return false;
  const std::string receiver =
    callee.substr(0, callee.size() - leaf.size() - 1);
  if (receiver == "self")
    return true;
  const nlohmann::json *bound = module_instance_value(module_body, receiver);
  if (
    !bound || !bound->is_object() || bound->value("_type", "") != "Call" ||
    !bound->contains("func") || (*bound)["func"].value("_type", "") != "Name")
    return false;
  const std::string cls = (*bound)["func"].value("id", "");
  for (const auto &stmt : module_body)
    if (
      stmt.is_object() && stmt.value("_type", "") == "ClassDef" &&
      stmt.value("name", "") == cls)
      return true;
  return false;
}

// The kind of `value` when it names a parameter of `def`, which shadows any
// module-level binding of the name: its annotation's kind, as on a
// `__esbmc_poly_<kind>` copy, or "" when it has none or is starred.
inline std::optional<std::string>
parameter_kind(const nlohmann::json &def, const nlohmann::json &value)
{
  if (value.value("_type", "") != "Name" || !def.contains("args"))
    return std::nullopt;
  const nlohmann::json &args = def["args"];
  const std::string id = value.value("id", "");
  for (const char *group : {"posonlyargs", "args", "kwonlyargs"})
    for (const auto &arg : args.value(group, nlohmann::json::array()))
      if (arg.value("arg", "") == id)
      {
        const auto &ann = arg.value("annotation", nlohmann::json());
        return ann.is_object() ? scalar_name_kind(ann.value("id", "")) : "";
      }
  for (const char *star : {"vararg", "kwarg"})
    if (
      args.contains(star) && args[star].is_object() &&
      args[star].value("arg", "") == id)
      return "";
  return std::nullopt;
}

// `value` with each read of a parameter of `def` replaced by the argument
// `call` passes for it, or by a constant of the parameter's annotated kind
// when the argument's kind is not known. Null when `call` or `def` is not
// plain positional or `value` opens a scope that could rebind a parameter.
inline nlohmann::json substitute_arguments(
  const nlohmann::json &def,
  const nlohmann::json &call,
  const nlohmann::json &value,
  const nlohmann::json &module_body,
  unsigned depth)
{
  const nlohmann::json &args = def["args"];
  const nlohmann::json &params = args.value("args", nlohmann::json::array());
  const nlohmann::json &passed = call.value("args", nlohmann::json::array());
  for (const char *field : {"posonlyargs", "kwonlyargs", "defaults"})
    if (!args.value(field, nlohmann::json::array()).empty())
      return nullptr;
  if (
    !args.value("vararg", nlohmann::json()).is_null() ||
    !args.value("kwarg", nlohmann::json()).is_null() ||
    !call.value("keywords", nlohmann::json::array()).empty() ||
    params.size() != passed.size())
    return nullptr;
  static const std::unordered_map<std::string, nlohmann::json> samples = {
    {"num", 0}, {"float", 0.0}, {"str", ""}};
  std::unordered_map<std::string, nlohmann::json> argument;
  for (size_t i = 0; i < params.size(); ++i)
  {
    if (passed[i].value("_type", "") == "Starred")
      return nullptr;
    nlohmann::json replacement = passed[i];
    const auto annotated = parameter_kind(
      def, {{"_type", "Name"}, {"id", params[i].value("arg", "")}});
    const auto sample = samples.find(annotated.value_or(""));
    if (
      classify_literal_value_kind(passed[i], module_body, depth + 1).empty() &&
      sample != samples.end())
      replacement = {{"_type", "Constant"}, {"value", sample->second}};
    argument[params[i].value("arg", "")] = replacement;
  }
  static const std::unordered_set<std::string> scopes = {
    "Lambda", "ListComp", "SetComp", "DictComp", "GeneratorExp", "NamedExpr"};
  bool opens_scope = false;
  std::function<void(nlohmann::json &)> substitute = [&](nlohmann::json &node) {
    if (node.is_object())
    {
      opens_scope |= scopes.contains(node.value("_type", ""));
      const auto it = node.value("_type", "") == "Name"
                        ? argument.find(node.value("id", ""))
                        : argument.end();
      if (it != argument.end())
      {
        node = it->second;
        return;
      }
    }
    if (node.is_structured())
      for (auto &child : node)
        substitute(child);
  };
  nlohmann::json copy = value;
  substitute(copy);
  return opens_scope ? nlohmann::json() : copy;
}

// The kind of an unannotated module-level def whose body is one `return`,
// called as `call`.
inline std::string forwarded_return_kind(
  const nlohmann::json &call,
  const std::string &callee,
  const nlohmann::json &module_body,
  unsigned depth)
{
  if (!module_body.is_array())
    return "";
  for (const auto &stmt : module_body)
  {
    if (
      !stmt.is_object() || stmt.value("_type", "") != "FunctionDef" ||
      stmt.value("name", "") != callee || !stmt.contains("body"))
      continue; // kind_module_body lists body-less stubs before the defs
    const nlohmann::json &body = stmt["body"];
    if (!body.is_array() || body.size() != 1)
      return "";
    const nlohmann::json &ret = body.front();
    if (
      !ret.is_object() || ret.value("_type", "") != "Return" ||
      !ret.contains("value") || !ret["value"].is_object())
      return "";
    const nlohmann::json &value = ret["value"];
    const nlohmann::json substituted =
      substitute_arguments(stmt, call, value, module_body, depth);
    if (!substituted.is_null())
      return classify_literal_value_kind(substituted, module_body, depth + 1);
    if (const auto kind = parameter_kind(stmt, value))
      return *kind;
    return classify_literal_value_kind(value, module_body, depth + 1);
  }
  return "";
}

// The method `name` a module-level class `cls` defines itself, or null.
inline const nlohmann::json *own_method(
  const nlohmann::json &module_body,
  const std::string &cls,
  const std::string &name)
{
  for (const auto &stmt : module_body)
    if (
      stmt.is_object() && stmt.value("_type", "") == "ClassDef" &&
      stmt.value("name", "") == cls)
      for (const auto &member : stmt["body"])
        if (
          member.value("_type", "") == "FunctionDef" &&
          member.value("name", "") == name)
          return &member;
  return nullptr;
}

// Whether `node` reads `self.<attr>`.
inline bool is_self_attribute(const nlohmann::json &node)
{
  return node.is_object() && node.value("_type", "") == "Attribute" &&
         node.contains("value") && node["value"].value("_type", "") == "Name" &&
         node["value"].value("id", "") == "self";
}

// The `self.<attr>` target a store statement writes, or null. The annotator
// spells a store `self.a: T = a`.
inline nlohmann::json self_store_target(const nlohmann::json &stmt)
{
  const std::string type = stmt.value("_type", "");
  if (type == "AnnAssign")
    return stmt.value("target", nlohmann::json());
  if (type == "Assign" && stmt["targets"].size() == 1)
    return stmt["targets"][0];
  return nlohmann::json();
}

// What `__init__` stores in each `self.<attr>`, with `bound`'s arguments in
// place of its parameters. Null when `__init__` does anything but store.
inline std::optional<std::unordered_map<std::string, nlohmann::json>>
init_stored_values(
  const nlohmann::json &init,
  const nlohmann::json &bound,
  const nlohmann::json &module_body,
  unsigned depth)
{
  nlohmann::json init_def = init;
  nlohmann::json &params = init_def["args"]["args"];
  if (params.empty())
    return std::nullopt;
  params.erase(params.begin());
  std::unordered_map<std::string, nlohmann::json> stored;
  for (const auto &stmt : init["body"])
  {
    const nlohmann::json target = self_store_target(stmt);
    if (
      !target.is_object() || !is_self_attribute(target) ||
      !stmt.value("value", nlohmann::json()).is_object())
      return std::nullopt;
    const nlohmann::json value =
      substitute_arguments(init_def, bound, stmt["value"], module_body, depth);
    if (
      value.is_null() ||
      !stored.emplace(target.value("attr", ""), value).second)
      return std::nullopt;
  }
  return stored;
}

// Replaces each `self.<attr>` read in `value` by the value stored for it,
// without recursion. False when an attribute has no stored value or `self` is
// used otherwise.
inline bool substitute_self_reads(
  nlohmann::json &value,
  const std::unordered_map<std::string, nlohmann::json> &stored)
{
  std::vector<nlohmann::json *> pending{&value};
  while (!pending.empty())
  {
    nlohmann::json &node = *pending.back();
    pending.pop_back();
    if (is_self_attribute(node))
    {
      const auto it = stored.find(node.value("attr", ""));
      if (it == stored.end())
        return false;
      node = it->second;
      continue;
    }
    if (
      node.is_object() && node.value("_type", "") == "Name" &&
      node.value("id", "") == "self")
      return false;
    if (node.is_structured())
      for (auto &child : node)
        pending.push_back(&child);
  }
  return true;
}

// The kind `o.<leaf>()` returns, where `o` is bound once at module level to
// `C(args)` and `leaf` is C's own method that stores `self.<attr>` values and
// ends in one `return`, over attributes that C's `__init__` only stores: each
// `self.<attr>` read becomes the value last stored, with `args` in place of
// `__init__`'s parameters (#11677, #11153).
inline std::string instance_method_kind(
  const nlohmann::json &call,
  const std::string &callee,
  const std::string &leaf,
  const nlohmann::json &module_body,
  unsigned depth)
{
  if (
    callee.size() <= leaf.size() + 1 ||
    !call.value("args", nlohmann::json::array()).empty())
    return "";
  const nlohmann::json *bound = module_instance_value(
    module_body, callee.substr(0, callee.size() - leaf.size() - 1));
  if (!bound)
    return "";
  // Only a `C(args)` call has a `func` with an `id`; own_method finds no "".
  const std::string cls =
    bound->value("func", nlohmann::json::object()).value("id", "");
  const nlohmann::json *init = own_method(module_body, cls, "__init__");
  const nlohmann::json *method = own_method(module_body, cls, leaf);
  if (!init || !method)
    return "";
  const nlohmann::json &body = (*method)["body"];
  if (
    body.empty() || body.back().value("_type", "") != "Return" ||
    !body.back()["value"].is_object())
    return "";
  auto stored = init_stored_values(*init, *bound, module_body, depth);
  if (!stored)
    return "";
  for (std::size_t i = 0; i + 1 < body.size(); ++i)
  {
    const nlohmann::json target = self_store_target(body[i]);
    nlohmann::json stored_value = body[i].value("value", nlohmann::json());
    if (
      !is_self_attribute(target) || !stored_value.is_object() ||
      !substitute_self_reads(stored_value, *stored))
      return "";
    (*stored)[target.value("attr", "")] = stored_value;
  }
  nlohmann::json value = body.back()["value"];
  if (!substitute_self_reads(value, *stored))
    return "";
  return classify_literal_value_kind(value, module_body, depth + 1);
}

// The kind of a call: a nondet_<type> function, a builtin conversion, abs of
// a number, or a function with a scalar return annotation.
inline std::string classify_call_kind(
  const nlohmann::json &call,
  const nlohmann::json &module_body,
  unsigned depth)
{
  const auto [callee, leaf] = callee_names(call["func"]);
  const std::string nondet_kind = nondet_leaf_kind(leaf);
  if (!nondet_kind.empty())
    return nondet_kind;

  const std::string builtin_kind = builtin_call_kind(callee);
  if (!builtin_kind.empty())
    return builtin_kind;

  if (callee == "abs" && call.contains("args") && call["args"].size() == 1)
  {
    const std::string kind =
      classify_literal_value_kind(call["args"][0], module_body, depth + 1);
    return kind == "num" || kind == "float" ? kind : "";
  }

  const std::string kind = annotated_return_kind(callee, module_body);
  if (!kind.empty())
    return kind;
  // The values the constructor stored give the method's result; an inferred
  // annotation types every copy of a class the same way (#11677).
  const std::string instance_kind =
    instance_method_kind(call, callee, leaf, module_body, depth);
  if (!instance_kind.empty())
    return instance_kind;
  const std::string method_kind = is_instance_call(callee, leaf, module_body)
                                    ? method_return_kind(leaf, module_body)
                                    : "";
  return method_kind.empty()
           ? forwarded_return_kind(call, callee, module_body, depth)
           : method_kind;
}

inline std::string classify_literal_value_kind(
  const nlohmann::json &value,
  const nlohmann::json &module_body,
  unsigned depth)
{
  const std::string type = value.value("_type", "");
  if (type == "Constant" && value.contains("value"))
    return constant_kind(value["value"]);

  if (depth >= 8)
    return "";

  if (type == "Name" && module_body.is_array())
  {
    const nlohmann::json *bound =
      single_assigned_value(module_body, value.value("id", ""));
    return bound ? classify_literal_value_kind(*bound, module_body, depth + 1)
                 : "";
  }

  if (type == "BinOp" && value.contains("left") && value.contains("right"))
    return binop_kind(
      value["op"].value("_type", ""),
      classify_literal_value_kind(value["left"], module_body, depth + 1),
      classify_literal_value_kind(value["right"], module_body, depth + 1));

  return type == "Call" && value.contains("func")
           ? classify_call_kind(value, module_body, depth)
           : "";
}

// Whether a name joining these literal kinds has a type that depends on the
// path. An int and a float alone are a number of path dependent type, which
// is refused where it is read (#8973).
// Whether any name was found to join a float with another kind, so that a
// tag may hold a float, which the tagged arithmetic and comparison helpers
// do not model.
inline bool &float_tags_possible()
{
  static bool possible = false;
  return possible;
}

inline bool kinds_diverge(const std::unordered_set<std::string> &kinds)
{
  const bool int_float_only =
    kinds.size() == 2 && kinds.contains("num") && kinds.contains("float");
  const bool diverge = kinds.size() >= 2 && !int_float_only;
  if (diverge && kinds.contains("float"))
    float_tags_possible() = true;
  return diverge;
}

// Resolves `x = n` via name's own assignment in scope_body.
inline std::string classify_name_kind(
  const std::string &name,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body = nlohmann::json())
{
  if (!scope_body.is_array())
    return "";

  std::string kind;
  for (const auto &stmt : scope_body)
  {
    if (!stmt.is_object())
      continue;

    const std::string stmt_type = stmt.value("_type", "");
    nlohmann::json target;
    if (stmt_type == "Assign")
    {
      if (!stmt.contains("targets") || stmt["targets"].size() != 1)
        continue;
      target = stmt["targets"][0];
    }
    else if (stmt_type == "AnnAssign")
    {
      if (!stmt.contains("target"))
        continue;
      target = stmt["target"];
    }
    else
      continue;

    if (target.value("_type", "") != "Name" || target.value("id", "") != name)
      continue;

    if (!stmt.contains("value") || stmt["value"].is_null())
      kind.clear();
    else
      kind = classify_literal_value_kind(stmt["value"], module_body);
  }
  return kind;
}

// `x` for a Name target, `C.v` for an attribute of a name, else "".
inline std::string assigned_name(const nlohmann::json &target)
{
  if (target.value("_type", "") == "Name")
    return target.value("id", "");
  if (
    target.value("_type", "") == "Attribute" && target.contains("value") &&
    target["value"].value("_type", "") == "Name")
    return target["value"].value("id", "") + "." + target.value("attr", "");
  return "";
}

// Classifies a branch's top-level assignments by literal type; a Name
// value (e.g. `x = n`) is resolved via scope_body.
inline std::unordered_map<std::string, std::string>
classify_branch_literal_assigns(
  const nlohmann::json &block,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body = nlohmann::json())
{
  std::unordered_map<std::string, std::string> types;
  if (!block.is_array())
    return types;

  for (const auto &stmt : block)
  {
    if (!stmt.is_object())
      continue;

    const std::string stmt_type = stmt.value("_type", "");
    nlohmann::json target;
    if (stmt_type == "Assign")
    {
      if (!stmt.contains("targets") || stmt["targets"].size() != 1)
        continue;
      target = stmt["targets"][0];
    }
    else if (stmt_type == "AnnAssign")
    {
      if (!stmt.contains("target"))
        continue;
      target = stmt["target"];
    }
    else
      continue;

    const std::string name = assigned_name(target);
    if (name.empty())
      continue;

    // A later reassignment invalidates an earlier recorded kind for `name`.
    if (!stmt.contains("value") || stmt["value"].is_null())
    {
      types.erase(name);
      continue;
    }
    const auto &value = stmt["value"];
    std::string kind = classify_literal_value_kind(value, module_body);
    if (
      kind.empty() && value.value("_type", "") == "Name" &&
      value.contains("id"))
      kind = classify_name_kind(
        value["id"].get<std::string>(), scope_body, module_body);

    if (kind.empty())
      types.erase(name);
    else
      types[name] = kind;
  }

  return types;
}

// Collects, per name, the literal kinds assigned to it across every leaf
// reachable from `block`, following elif/nested if-else chains. A chain with
// no final else ends in an empty leaf, which assigns nothing.
inline bool collect_branch_literal_kinds(
  const nlohmann::json &block,
  std::unordered_map<std::string, std::unordered_set<std::string>> &kinds,
  std::unordered_map<std::string, int> &leaf_count,
  int &leaf_total,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body = nlohmann::json())
{
  if (
    block.is_array() && block.size() == 1 && block[0].is_object() &&
    block[0].value("_type", "") == "If")
  {
    const auto &nested = block[0];
    if (!nested.contains("body") || !nested.contains("orelse"))
      return false;

    return collect_branch_literal_kinds(
             nested["body"],
             kinds,
             leaf_count,
             leaf_total,
             scope_body,
             module_body) &&
           collect_branch_literal_kinds(
             nested["orelse"],
             kinds,
             leaf_count,
             leaf_total,
             scope_body,
             module_body);
  }

  leaf_total++;
  for (const auto &[name, kind] :
       classify_branch_literal_assigns(block, scope_body, module_body))
  {
    kinds[name].insert(kind);
    leaf_count[name]++;
  }
  return true;
}

// Same as above, but starting from an `If` node's body/orelse directly.
inline bool collect_if_node_literal_kinds(
  const nlohmann::json &if_node,
  std::unordered_map<std::string, std::unordered_set<std::string>> &kinds,
  std::unordered_map<std::string, int> &leaf_count,
  int &leaf_total,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body = nlohmann::json())
{
  if (!if_node.contains("body") || !if_node.contains("orelse"))
    return false;

  return collect_branch_literal_kinds(
           if_node["body"],
           kinds,
           leaf_count,
           leaf_total,
           scope_body,
           module_body) &&
         collect_branch_literal_kinds(
           if_node["orelse"],
           kinds,
           leaf_count,
           leaf_total,
           scope_body,
           module_body);
}

// Whether `stmt` assigns to `name`.
inline bool assigns_name(const nlohmann::json &stmt, const std::string &name)
{
  const std::string kind = stmt.value("_type", "");
  const nlohmann::json *target = nullptr;
  if (kind == "AnnAssign")
    target = &stmt["target"];
  else if (kind == "Assign" && stmt["targets"].size() == 1)
    target = &stmt["targets"][0];
  return target && target->is_object() &&
         target->value("_type", "") == "Name" &&
         target->value("id", "") == name;
}

// Whether `value` is a conditional expression whose arms have incompatible
// literal kinds.
inline bool ifexp_arms_diverge(
  const nlohmann::json &value,
  const nlohmann::json &module_body)
{
  if (
    !value.is_object() || value.value("_type", "") != "IfExp" ||
    !value.contains("body") || !value.contains("orelse"))
    return false;
  const std::string then_kind =
    classify_literal_value_kind(value["body"], module_body);
  const std::string else_kind =
    classify_literal_value_kind(value["orelse"], module_body);
  return !then_kind.empty() && !else_kind.empty() &&
         kinds_diverge({then_kind, else_kind});
}

// The literal kind `stmt` leaves `name` bound to, given `prior`, the kind
// before it: `prior` when `stmt` does not bind `name`, else the kind of a
// plain assignment, else "".
inline std::string kind_after_statement(
  const nlohmann::json &stmt,
  const std::string &name,
  const std::string &prior,
  const nlohmann::json &module_body)
{
  if (
    assigns_name(stmt, name) && stmt.contains("value") &&
    !stmt["value"].is_null())
    return classify_literal_value_kind(stmt["value"], module_body);
  return count_bindings(stmt, name) == 0 ? prior : "";
}

// Whether `name` is bound once, in `scope_body`, to an element of a list or
// tuple literal of incompatible kinds, as the lowering of a `for` loop or a
// comprehension over such a literal binds its target.
inline bool name_reads_divergent_literal(
  const std::string &name,
  const nlohmann::json &scope_body)
{
  const nlohmann::json *element = single_assigned_value(scope_body, name);
  if (
    element == nullptr || element->value("_type", "") != "Subscript" ||
    (*element)["value"].value("_type", "") != "Name")
    return false;
  const nlohmann::json *list =
    single_assigned_value(scope_body, (*element)["value"].value("id", ""));
  if (
    list == nullptr ||
    (list->value("_type", "") != "List" && list->value("_type", "") != "Tuple"))
    return false;
  std::unordered_set<std::string> kinds;
  for (const auto &elt : (*list)["elts"])
    kinds.insert(classify_literal_value_kind(elt, scope_body));
  return !kinds.contains("") && kinds_diverge(kinds);
}

// True if some top-level `If` in `scope_body`, a conditional expression bound
// to `name`, or the literal list `name` reads an element of, gives `name`
// genuinely incompatible literal kinds. An
// `If` whose branches do not all assign `name` joins them with the kind
// bound before it.
inline bool scope_assigns_divergent_literal_types(
  const std::string &name,
  const nlohmann::json &scope_body,
  const nlohmann::json &module_body = nlohmann::json())
{
  if (!scope_body.is_array())
    return false;
  if (name_reads_divergent_literal(name, scope_body))
    return true;

  std::string prior_kind;
  for (const auto &stmt : scope_body)
  {
    if (!stmt.is_object())
      continue;
    const std::string before = prior_kind;
    prior_kind = kind_after_statement(stmt, name, before, module_body);
    if (
      assigns_name(stmt, name) && stmt.contains("value") &&
      ifexp_arms_diverge(stmt["value"], module_body))
      return true;
    if (stmt.value("_type", "") != "If")
      continue;

    std::unordered_map<std::string, std::unordered_set<std::string>> kinds;
    std::unordered_map<std::string, int> leaf_count;
    int leaf_total = 0;
    if (!collect_if_node_literal_kinds(
          stmt, kinds, leaf_count, leaf_total, scope_body, module_body))
      continue;

    auto it = kinds.find(name);
    if (it == kinds.end())
      continue;
    if (leaf_count[name] < leaf_total)
    {
      if (before.empty())
        continue;
      it->second.insert(before);
    }
    if (kinds_diverge(it->second))
      return true;
  }
  return false;
}

// A binding of a name to a number: its kind, "int" (bool included) or
// "float", the value bound, and whether it sits inside a block.
struct numeric_bindingt
{
  std::string kind;
  nlohmann::json value;
  bool in_block;
};

// The kind of number a call returns or an augmented assignment stores: "int",
// "float" or "" when not known.
using call_kindt = std::function<std::string(const nlohmann::json &)>;

// The kind of number a binding of `name` stores: "int" (bool included),
// "float", or "" for anything else or another name. An unannotated call
// takes the kind `call_kind` gives it.
inline std::string numeric_binding_kind(
  const nlohmann::json &stmt,
  const std::string &name,
  const call_kindt &call_kind)
{
  if (!assigns_name(stmt, name))
    return "";
  const nlohmann::json &annotation = stmt.value("annotation", nlohmann::json());
  const std::string type =
    annotation.is_object() ? annotation.value("id", "") : "";
  if (type == "int" || type == "bool")
    return "int";
  if (type == "float")
    return "float";
  const auto value = stmt.find("value");
  return type.empty() && call_kind && value != stmt.end() &&
             value->is_object() && value->value("_type", "") == "Call"
           ? call_kind(*value)
           : "";
}

// A line field of `node`, or -1 when the preprocessor left it unset.
inline int line_field(const nlohmann::json &node, const char *key)
{
  const auto it = node.find(key);
  return it != node.end() && it->is_number_integer() ? it->get<int>() : -1;
}

// Whether `stmt` starts after line `before`, so that, outside a loop that
// spans `before`, nothing it binds reaches that line.
inline bool starts_after(const nlohmann::json &stmt, int before)
{
  return line_field(stmt, "lineno") >= before;
}

// Whether `stmt` is a loop whose body runs again after line `before`. A loop
// the preprocessor built without an end line is taken to span it.
inline bool loop_spans(const nlohmann::json &stmt, int before)
{
  const std::string kind = stmt.value("_type", "");
  const int end = line_field(stmt, "end_lineno");
  return (kind == "While" || kind == "For" || kind == "AsyncFor") &&
         line_field(stmt, "lineno") <= before && (end < 0 || end >= before);
}

// Python binds a name to its last def.
inline const nlohmann::json *
called_module_def(const nlohmann::json &call, const nlohmann::json &module_body)
{
  if (!module_body.is_array() || call["func"].value("_type", "") != "Name")
    return nullptr;
  const std::string callee = call["func"].value("id", "");
  for (auto it = module_body.rbegin(); it != module_body.rend(); ++it)
    if (
      it->is_object() && it->value("_type", "") == "FunctionDef" &&
      it->value("name", "") == callee && it->contains("body"))
      return &*it;
  return nullptr;
}

// The values `value` may give on different paths, each with its number
// kind: the arms of a conditional expression and the `return`s of a
// module-level def it calls. The annotator widens an int and a float joined
// there to float, so the C type alone does not show the int. A def already
// being expanded adds nothing new, which bounds recursion.
inline void collect_number_leaves(
  const nlohmann::json &value,
  const nlohmann::json &module_body,
  std::vector<const nlohmann::json *> &expanding,
  std::vector<numeric_bindingt> &leaves)
{
  const std::string type = value.value("_type", "");
  if (type == "IfExp")
  {
    collect_number_leaves(value["body"], module_body, expanding, leaves);
    collect_number_leaves(value["orelse"], module_body, expanding, leaves);
    return;
  }
  if (type == "Call")
    if (const nlohmann::json *def = called_module_def(value, module_body))
    {
      if (std::find(expanding.begin(), expanding.end(), def) != expanding.end())
        return;
      expanding.push_back(def);
      std::vector<nlohmann::json> returns;
      json_utils::collect_return_values((*def)["body"], returns);
      for (const nlohmann::json &ret : returns)
      {
        const auto param = parameter_kind(*def, ret);
        if (param && (*param == "num" || *param == "float"))
          leaves.push_back({*param == "num" ? "int" : *param, ret, true});
        else
          collect_number_leaves(ret, module_body, expanding, leaves);
      }
      expanding.pop_back();
      return;
    }
  const std::string kind = classify_literal_value_kind(value, module_body);
  if (kind == "num" || kind == "float")
    leaves.push_back({kind == "num" ? "int" : kind, value, true});
}

// Records the number `stmt` binds to `name`. A binding on the straight-line
// spine before line `before` replaces every binding ahead of it on all paths,
// so those are dropped.
inline void record_numeric_binding(
  const nlohmann::json &stmt,
  const std::string &name,
  bool nested,
  int before,
  std::vector<numeric_bindingt> &bindings,
  const call_kindt &call_kind,
  const nlohmann::json &module_body)
{
  const int line = line_field(stmt, "lineno");
  if (!nested && line >= 0 && line < before && assigns_name(stmt, name))
    bindings.clear();
  if (
    assigns_name(stmt, name) && stmt.contains("value") &&
    stmt["value"].is_object())
  {
    std::vector<numeric_bindingt> leaves;
    std::vector<const nlohmann::json *> expanding;
    collect_number_leaves(stmt["value"], module_body, expanding, leaves);
    const auto has = [&leaves](const char *kind) {
      return std::any_of(
        leaves.begin(), leaves.end(), [kind](const numeric_bindingt &leaf) {
          return leaf.kind == kind;
        });
    };
    if (has("int") && has("float"))
    {
      bindings.insert(bindings.end(), leaves.begin(), leaves.end());
      return;
    }
  }
  const std::string number = numeric_binding_kind(stmt, name, call_kind);
  if (!number.empty() && stmt.contains("value") && !stmt["value"].is_null())
    bindings.push_back({number, stmt["value"], nested});
}

// Records the number an augmented assignment stores in `name`, as
// record_numeric_binding does. Its operand is not the value it stores, so the
// statement itself stands for that value.
inline void record_augmented_binding(
  const nlohmann::json &stmt,
  const std::string &name,
  bool nested,
  int before,
  std::vector<numeric_bindingt> &bindings,
  const call_kindt &call_kind)
{
  if (
    stmt.value("_type", "") != "AugAssign" ||
    stmt["target"].value("_type", "") != "Name" ||
    stmt["target"].value("id", "") != name)
    return;
  const std::string number = call_kind(stmt);
  if (number.empty())
    return;
  const int line = line_field(stmt, "lineno");
  if (!nested && line >= 0 && line < before)
    bindings.clear();
  bindings.push_back({number, stmt, nested});
}

// The number bindings of `name` in `body`, outside nested scopes, that are
// live at line `before`. With `include_later`, those starting after it count
// too, as they do inside a loop that spans it.
inline void collect_numeric_bindings(
  const nlohmann::json &body,
  const std::string &name,
  bool nested,
  int before,
  bool include_later,
  std::vector<numeric_bindingt> &bindings,
  const call_kindt &call_kind,
  const nlohmann::json &module_body)
{
  for (const auto &stmt : body)
  {
    if (!stmt.is_object() || (!include_later && starts_after(stmt, before)))
      continue;
    const std::string kind = stmt.value("_type", "");
    if (kind == "FunctionDef" || kind == "ClassDef")
      continue;
    record_numeric_binding(
      stmt, name, nested, before, bindings, call_kind, module_body);
    record_augmented_binding(stmt, name, nested, before, bindings, call_kind);
    const bool later = include_later || loop_spans(stmt, before);
    for (const char *key : {"body", "orelse", "finalbody", "handlers", "cases"})
      if (stmt.contains(key) && stmt[key].is_array())
        collect_numeric_bindings(
          stmt[key],
          name,
          true,
          before,
          later,
          bindings,
          call_kind,
          module_body);
  }
}

// Whether the bindings store an int on one path and a float on another: an
// int and a float, at least one of them inside a block. A name rebound on
// the straight-line spine has the same type on every path.
inline bool
is_path_dependent_number(const std::vector<numeric_bindingt> &bindings)
{
  bool has_int = false;
  bool has_float = false;
  bool in_block = false;
  for (const auto &binding : bindings)
  {
    has_int |= binding.kind == "int";
    has_float |= binding.kind == "float";
    in_block |= binding.in_block;
  }
  return has_int && has_float && in_block;
}

// Target/value pair of an Assign or AnnAssign, or nulls otherwise.
inline std::pair<const nlohmann::json *, const nlohmann::json *>
assign_target_value(const nlohmann::json &stmt)
{
  if (!stmt.is_object() || !stmt.contains("value"))
    return {nullptr, nullptr};
  const std::string &kind = stmt.value("_type", "");
  if (
    kind == "Assign" && stmt.contains("targets") &&
    stmt["targets"].is_array() && !stmt["targets"].empty())
    return {&stmt["targets"][0], &stmt["value"]};
  if (kind == "AnnAssign" && stmt.contains("target"))
    return {&stmt["target"], &stmt["value"]};
  return {nullptr, nullptr};
}

// Literal kinds assigned anywhere in the module to `.<attr_name>`.
inline std::unordered_set<std::string> collect_attribute_literal_kinds(
  const nlohmann::json &module_body,
  const std::string &attr_name)
{
  std::unordered_set<std::string> kinds;

  std::function<void(const nlohmann::json &)> scan =
    [&](const nlohmann::json &body) {
      if (!body.is_array())
        return;
      for (const auto &stmt : body)
      {
        if (!stmt.is_object())
          continue;

        auto [target, value] = assign_target_value(stmt);
        if (
          target && value && !value->is_null() &&
          target->value("_type", "") == "Attribute" &&
          target->value("attr", "") == attr_name)
        {
          std::string kind = classify_literal_value_kind(*value, module_body);
          if (!kind.empty())
            kinds.insert(kind);
        }

        if (stmt.contains("body"))
          scan(stmt["body"]);
        if (stmt.contains("orelse"))
          scan(stmt["orelse"]);
      }
    };

  scan(module_body);
  return kinds;
}

// Classes (by name) whose own methods assign `self.<attr_name>` somewhere.
inline std::unordered_set<std::string> classes_declaring_attribute(
  const nlohmann::json &module_body,
  const std::string &attr_name)
{
  std::unordered_set<std::string> owners;
  if (!module_body.is_array())
    return owners;

  for (const auto &stmt : module_body)
  {
    if (!stmt.is_object() || stmt.value("_type", "") != "ClassDef")
      continue;
    const std::string &class_name = stmt.value("name", "");
    if (!stmt.contains("body"))
      continue;

    for (const auto &member : stmt["body"])
    {
      if (!member.is_object() || member.value("_type", "") != "FunctionDef")
        continue;
      if (!member.contains("body"))
        continue;

      std::function<bool(const nlohmann::json &)> assigns_self_attr =
        [&](const nlohmann::json &body) -> bool {
        if (!body.is_array())
          return false;
        for (const auto &inner : body)
        {
          if (!inner.is_object())
            continue;
          auto [target, value] = assign_target_value(inner);
          if (
            target && value && target->value("_type", "") == "Attribute" &&
            target->value("attr", "") == attr_name &&
            target->contains("value") && (*target)["value"].is_object() &&
            (*target)["value"].value("_type", "") == "Name" &&
            (*target)["value"].value("id", "") == "self")
            return true;
          if (inner.contains("body") && assigns_self_attr(inner["body"]))
            return true;
          if (inner.contains("orelse") && assigns_self_attr(inner["orelse"]))
            return true;
        }
        return false;
      };

      if (assigns_self_attr(member["body"]))
        owners.insert(class_name);
    }
  }
  return owners;
}
} // namespace dynamic_type_detail
