#pragma once

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>

#define DUMP_OBJECT(obj) printf("%s\n", (obj).dump(2).c_str())

namespace json_utils
{
inline bool
ast_equal_ignoring_location(const nlohmann::json &a, const nlohmann::json &b);

inline constexpr const char *ast_location_keys[] =
  {"lineno", "col_offset", "end_lineno", "end_col_offset"};

inline bool ast_location_key(const std::string &k)
{
  for (const char *lk : ast_location_keys)
    if (k == lk)
      return true;
  return false;
}

/// Copies the source-location fields @p from has to @p to.
inline void copy_location(const nlohmann::json &from, nlohmann::json &to)
{
  for (const char *k : ast_location_keys)
    if (from.contains(k))
      to[k] = from[k];
}

// Object case of ast_equal_ignoring_location. Split out to keep that
// function's own decision count down.
inline bool ast_objects_equal_ignoring_location(
  const nlohmann::json &a,
  const nlohmann::json &b)
{
  for (auto it = a.begin(); it != a.end(); ++it)
  {
    if (ast_location_key(it.key()))
      continue;
    if (
      !b.contains(it.key()) ||
      !ast_equal_ignoring_location(it.value(), b[it.key()]))
      return false;
  }
  for (auto it = b.begin(); it != b.end(); ++it)
    if (!ast_location_key(it.key()) && !a.contains(it.key()))
      return false;
  return true;
}

// Array case of ast_equal_ignoring_location. Split out to keep that
// function's own decision count down.
inline bool ast_arrays_equal_ignoring_location(
  const nlohmann::json &a,
  const nlohmann::json &b)
{
  if (a.size() != b.size())
    return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!ast_equal_ignoring_location(a[i], b[i]))
      return false;
  return true;
}

// Structural equality of two AST JSON nodes, ignoring source-location keys
// (lineno/col_offset/...). Two textually distinct occurrences of the same
// expression -- e.g. the `l[i+1:]` on each side of
// `l[i+1:] = reversed(l[i+1:])`, or `np.zeros(3)` spelled on both arms of an
// if/else -- differ only in their location fields, so a raw `==` would
// wrongly report them as different.
inline bool
ast_equal_ignoring_location(const nlohmann::json &a, const nlohmann::json &b)
{
  if (a.type() != b.type())
    return false;
  if (a.is_object())
    return ast_objects_equal_ignoring_location(a, b);
  if (a.is_array())
    return ast_arrays_equal_ignoring_location(a, b);
  return a == b;
}

/// True for `X = Y` between two bare names, such as `_Elem = int`.
/// Visits each statement of @p body and of the blocks nested in it, such as an
/// if, try, with or loop body, in source order. With @p into_defs false a
/// function or class body is not entered.
inline void for_each_statement(
  const nlohmann::json &body,
  bool into_defs,
  const std::function<void(const nlohmann::json &)> &visit)
{
  if (!body.is_array())
    return;
  for (const auto &stmt : body)
  {
    visit(stmt);
    const std::string type = stmt.value("_type", "");
    if (
      !into_defs && (type == "FunctionDef" || type == "AsyncFunctionDef" ||
                     type == "ClassDef"))
      continue;
    for (const char *block : {"body", "orelse", "finalbody"})
      if (stmt.contains(block))
        for_each_statement(stmt[block], into_defs, visit);
    for (const char *clauses : {"handlers", "cases"})
      if (stmt.contains(clauses) && stmt[clauses].is_array())
        for (const auto &clause : stmt[clauses])
          if (clause.contains("body"))
            for_each_statement(clause["body"], into_defs, visit);
  }
}

/// Visits each import statement of the module whose statements are @p body:
/// its own, also in a try, an if or another block (#12899), and then those in
/// its functions and methods (#13059).
inline void for_each_import(
  const nlohmann::json &body,
  const std::function<void(const nlohmann::json &)> &visit)
{
  const auto import = [&visit](const nlohmann::json &stmt) {
    const std::string type = stmt.value("_type", "");
    if (type == "Import" || type == "ImportFrom")
      visit(stmt);
  };
  for_each_statement(body, false, import);
  for_each_statement(body, false, [&import](const nlohmann::json &stmt) {
    const std::string type = stmt.value("_type", "");
    if (
      (type == "FunctionDef" || type == "AsyncFunctionDef" ||
       type == "ClassDef") &&
      stmt.contains("body"))
      for_each_statement(stmt["body"], true, import);
  });
}

// True if the AST subtree contains a function-call node. Used to gate
// constant-folding of assertion tests to expressions that actually invoke a
// (potentially pure) function — plain symbolic asserts stay on the solver path.
inline bool ast_contains_call(const nlohmann::json &n)
{
  if (n.is_object())
  {
    if (n.contains("_type") && n["_type"] == "Call")
      return true;
    for (auto it = n.begin(); it != n.end(); ++it)
      if (ast_contains_call(it.value()))
        return true;
  }
  else if (n.is_array())
  {
    for (const auto &e : n)
      if (ast_contains_call(e))
        return true;
  }
  return false;
}

inline bool is_name(const nlohmann::json &node)
{
  return node.is_object() && node.value("_type", "") == "Name" &&
         node.contains("id");
}

inline bool is_name(const nlohmann::json &node, const std::string &name)
{
  return node.is_object() && node.value("_type", "") == "Name" &&
         node.value("id", "") == name;
}

/// Whether any Name node lies under `node`.
inline bool contains_name(const nlohmann::json &node)
{
  if (is_name(node))
    return true;
  if (!node.is_structured())
    return false;
  for (const auto &child : node)
    if (contains_name(child))
      return true;
  return false;
}

inline bool
is_attribute_named(const nlohmann::json &node, const std::string &attr)
{
  return node.is_object() && node.value("_type", "") == "Attribute" &&
         node.value("attr", "") == attr;
}

/// Whether any string in `node` is `name`: an identifier, attribute or
/// import of it, or a string naming it.
inline bool mentions(const nlohmann::json &node, const std::string &name)
{
  if (node.is_string())
    return node.get_ref<const std::string &>() == name;
  if (!node.is_structured())
    return false;
  for (const auto &child : node)
    if (mentions(child, name))
      return true;
  return false;
}

// A call of a bare name, such as `f(x)`.
inline bool is_named_call(const nlohmann::json &node)
{
  return node.is_object() && node.value("_type", "") == "Call" &&
         node.contains("func") && is_name(node["func"]) &&
         node.contains("args") && node["args"].is_array();
}

// A bare `:` slice: Slice(lower=None, upper=None, step=None).
inline bool is_full_slice_node(const nlohmann::json &node)
{
  if (!(node.contains("_type") && node["_type"] == "Slice"))
    return false;
  auto is_absent = [&](const char *key) {
    return !node.contains(key) || node[key].is_null();
  };
  return is_absent("lower") && is_absent("upper") && is_absent("step");
}

inline bool is_none_literal(const nlohmann::json &node)
{
  return node.value("_type", "") == "Constant" && node.contains("value") &&
         node["value"].is_null();
}

inline bool is_name_alias(const nlohmann::json &stmt)
{
  return stmt.value("_type", "") == "Assign" && stmt["targets"].size() == 1 &&
         stmt["targets"][0].value("_type", "") == "Name" &&
         stmt["value"].value("_type", "") == "Name";
}

/// Convert a dotted Python module name to a filesystem path segment.
/// Example: "pkg.mod4" -> "pkg/mod4", "l.ks.foo" -> "l/ks/foo"
inline std::string dotted_to_path(const std::string &module_name)
{
  std::string result = module_name;
  std::replace(result.begin(), result.end(), '.', '/');
  return result;
}

/// The classes of @p module that the class copy pass made from the same class
/// as @p cls, other than @p cls itself: `<base>` and each
/// `<base>__esbmc_poly_<signature>`. A `self` store in one of them reaches only
/// its own instances.
template <typename JsonType>
std::set<const JsonType *>
class_copies_of(const JsonType &module, const std::string &cls)
{
  static const std::string marker = "__esbmc_poly_";
  const std::string base = cls.substr(0, cls.find(marker));
  std::set<const JsonType *> copies;
  for (const auto &stmt : module["body"])
  {
    const std::string name = stmt.value("name", "");
    if (
      stmt.value("_type", "") == "ClassDef" && name != cls &&
      (name == base || name.starts_with(base + marker)))
      copies.insert(&stmt);
  }
  return copies;
}

/// Whether \p node defines the function \p func_name at any depth, or as a
/// method if \p methods.
template <typename JsonType>
bool search_function_in_ast(
  const JsonType &node,
  const std::string &func_name,
  bool methods = true)
{
  if (!node.is_object() || (!methods && node.value("_type", "") == "ClassDef"))
    return false;

  // Check if this is a function definition with matching name
  if (
    node.contains("_type") && node["_type"] == "FunctionDef" &&
    node.contains("name") && node["name"] == func_name)
  {
    return true;
  }

  // Recursively search all child nodes
  for (const auto &[key, value] : node.items())
  {
    if (value.is_array())
    {
      for (const auto &item : value)
      {
        if (search_function_in_ast(item, func_name, methods))
          return true;
      }
    }
    else if (value.is_object())
    {
      if (search_function_in_ast(value, func_name, methods))
        return true;
    }
  }
  return false;
}

template <typename JsonType>
JsonType find_class(const JsonType &ast_json, const std::string &class_name)
{
  auto it =
    std::find_if(ast_json.begin(), ast_json.end(), [&](const JsonType &obj) {
      return obj.contains("_type") && obj["_type"] == "ClassDef" &&
             obj["name"] == class_name;
    });

  return (it != ast_json.end()) ? *it : JsonType();
}

/// The annotation of `self.<attr>` in the `__init__` of @p class_node, or of
/// `<attr>` in its body, or an empty Json.
template <class Json>
Json find_attr_annotation(const Json &class_node, const std::string &attr)
{
  auto annotation_of = [&](const Json &stmt, bool on_self) -> Json {
    if (stmt.value("_type", "") != "AnnAssign" || !stmt.contains("target"))
      return Json();
    const Json &target = stmt["target"];
    const bool matches =
      on_self
        ? target.value("_type", "") == "Attribute" &&
            target.value("attr", "") == attr && target.contains("value") &&
            target["value"].value("id", "") == "self"
        : target.value("_type", "") == "Name" && target.value("id", "") == attr;
    return matches ? stmt["annotation"] : Json();
  };

  for (const Json &member : class_node["body"])
  {
    Json annotation = annotation_of(member, false);
    if (!annotation.empty())
      return annotation;
    if (
      member.value("_type", "") != "FunctionDef" ||
      member["name"] != "__init__")
      continue;
    for (const Json &stmt : member["body"])
    {
      annotation = annotation_of(stmt, true);
      if (!annotation.empty())
        return annotation;
    }
  }
  return Json();
}

/// Counts the stores and deletions of `<obj>.<attr>` under @p node; with
/// @p non_self_only, only those whose receiver is not `self`.
template <class Json>
std::size_t
count_attr_stores(const Json &node, const std::string &attr, bool non_self_only)
{
  std::size_t n = 0;
  if (
    node.is_object() && node.value("_type", "") == "Attribute" &&
    node.value("attr", "") == attr && node.contains("ctx") &&
    node["ctx"].value("_type", "") != "Load")
    n += !non_self_only || node["value"].value("id", "") != "self";
  for (const auto &child : node)
    if (child.is_structured())
      n += count_attr_stores(child, attr, non_self_only);
  return n;
}

/// `C` when the `__init__` of @p class_node holds `self.<attr> = C(...)` as a
/// top-level statement, or empty.
template <class Json>
std::string
constructed_attr_class(const Json &class_node, const std::string &attr)
{
  for (const Json &member : class_node["body"])
  {
    if (
      member.value("_type", "") != "FunctionDef" ||
      member["name"] != "__init__")
      continue;
    for (const Json &stmt : member["body"])
    {
      if (stmt.value("_type", "") != "Assign" || stmt["targets"].size() != 1)
        continue;
      const Json &target = stmt["targets"][0];
      const Json &value = stmt["value"];
      if (
        target.value("_type", "") == "Attribute" &&
        target.value("attr", "") == attr &&
        target["value"].value("id", "") == "self" &&
        value.value("_type", "") == "Call" &&
        value["func"].value("_type", "") == "Name")
        return value["func"]["id"].template get<std::string>();
    }
  }
  return "";
}

template <typename JsonType>
bool is_property_def(const JsonType &function_def)
{
  if (function_def.contains("decorator_list"))
    for (const auto &dec : function_def["decorator_list"])
      if (
        dec.value("_type", std::string()) == "Name" &&
        dec.value("id", std::string()) == "property")
        return true;
  return false;
}

/// Whether @p function_def carries the builtin @staticmethod decorator; a
/// dotted spelling names some other object.
template <typename JsonType>
bool is_staticmethod_def(const JsonType &function_def)
{
  if (function_def.contains("decorator_list"))
    for (const auto &dec : function_def["decorator_list"])
      if (
        dec.value("_type", std::string()) == "Name" &&
        dec.value("id", std::string()) == "staticmethod")
        return true;
  return false;
}

/// True when a module-level class in @p ast_body defines a @property named
/// @p name.
template <typename JsonType>
bool any_class_has_property(const JsonType &ast_body, const std::string &name)
{
  for (const auto &cls : ast_body)
    if (cls.value("_type", std::string()) == "ClassDef" && cls.contains("body"))
      for (const auto &stmt : cls["body"])
        if (
          stmt.value("_type", std::string()) == "FunctionDef" &&
          stmt.value("name", std::string()) == name && is_property_def(stmt))
          return true;
  return false;
}

/// True when a class anywhere under @p node defines a method named @p name.
template <typename JsonType>
bool any_class_defines_method(const JsonType &node, const std::string &name)
{
  if (
    node.is_object() && node.value("_type", "") == "ClassDef" &&
    node.contains("body"))
    for (const auto &stmt : node["body"])
      if (
        stmt.value("_type", "") == "FunctionDef" &&
        stmt.value("name", "") == name)
        return true;
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      if (any_class_defines_method(child, name))
        return true;
  return false;
}

// True when `method_name` is a method decorated with @property in `class_name`
// or one of its (transitive) base classes. Reading `obj.prop` then invokes the
// getter. A same-named non-property method in a derived class shadows a base
// property (Python MRO), so a match that is not @property stops the search.
template <typename JsonType>
bool is_property_method(
  const JsonType &ast_body,
  const std::string &class_name,
  const std::string &method_name)
{
  const JsonType cls = find_class(ast_body, class_name);
  if (cls.empty() || !cls.contains("body"))
    return false;

  for (const auto &stmt : cls["body"])
  {
    if (
      stmt.value("_type", std::string()) != "FunctionDef" ||
      stmt.value("name", std::string()) != method_name)
      continue;
    return is_property_def(stmt); // a plain method shadows any base property
  }

  if (cls.contains("bases"))
    for (const auto &base : cls["bases"])
      if (
        base.contains("id") &&
        is_property_method(
          ast_body, base["id"].template get<std::string>(), method_name))
        return true;

  return false;
}

/// True when `class_name` or one of its (transitive) base classes defines a
/// method named `method_name`.
template <typename JsonType>
bool class_defines_method(
  const JsonType &ast_body,
  const std::string &class_name,
  const std::string &method_name)
{
  const JsonType cls = find_class(ast_body, class_name);
  if (cls.empty() || !cls.contains("body"))
    return false;

  for (const auto &stmt : cls["body"])
    if (
      stmt.value("_type", std::string()) == "FunctionDef" &&
      stmt.value("name", std::string()) == method_name)
      return true;

  if (cls.contains("bases"))
    for (const auto &base : cls["bases"])
      if (
        base.contains("id") && base["id"] != class_name &&
        class_defines_method(
          ast_body, base["id"].template get<std::string>(), method_name))
        return true;

  return false;
}

/// A method of @p derived, or of a class between it and @p base, that @p base
/// also defines, or "". `__init__` is left out: a constructor call runs its own
/// class's.
template <typename JsonType>
std::string overridden_method(
  const JsonType &body,
  const std::string &derived,
  const std::string &base)
{
  if (derived == base)
    return "";
  const JsonType cls = find_class(body, derived);
  if (cls.empty())
    return "";
  for (const auto &stmt : cls["body"])
  {
    const std::string name = stmt.value("name", "");
    if (
      stmt.value("_type", "") == "FunctionDef" && name != "__init__" &&
      class_defines_method(body, base, name))
      return name;
  }
  for (const auto &parent : cls["bases"])
  {
    const std::string found =
      overridden_method(body, parent.value("id", ""), base);
    if (!found.empty())
      return found;
  }
  return "";
}

/// Counts every ClassDef under @p node, at any depth.
template <typename JsonType>
std::size_t count_class_defs(const JsonType &node)
{
  std::size_t count = 0;
  if (node.is_object() && node.value("_type", "") == "ClassDef")
    ++count;
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      count += count_class_defs(child);
  return count;
}

/// Counts the ClassDef nodes named @p class_name that sit inside a function
/// body under @p body. Module-scope definitions are not counted: find_class
/// already reports those.
template <typename JsonType>
unsigned count_function_scope_classes(
  const JsonType &body,
  const std::string &class_name,
  bool in_function = false)
{
  unsigned count = 0;
  for (const auto &node : body)
  {
    if (!node.is_object() || !node.contains("_type"))
      continue;

    const auto &type = node["_type"];
    if (in_function && type == "ClassDef" && node["name"] == class_name)
      ++count;

    if (
      (type == "FunctionDef" || type == "AsyncFunctionDef") &&
      node.contains("body"))
      count += count_function_scope_classes(node["body"], class_name, true);
  }
  return count;
}

/// Source lines of every ClassDef named @p class_name under @p node that the
/// converter registers: at any scope except directly inside a class body.
template <typename JsonType>
void collect_class_definition_lines(
  const JsonType &node,
  const std::string &class_name,
  std::vector<int> &lines)
{
  if (node.is_array())
  {
    for (const auto &child : node)
      collect_class_definition_lines(child, class_name, lines);
    return;
  }

  if (!node.is_object())
    return;

  const bool is_class_def = node.value("_type", "") == "ClassDef";
  if (is_class_def && node.value("name", "") == class_name)
    lines.push_back(node.value("lineno", 0));

  for (const auto &child : node.items())
  {
    // A class nested directly in a class body is never registered.
    if (is_class_def && child.key() == "body")
    {
      for (const auto &stmt : child.value())
        if (stmt.value("_type", "") != "ClassDef")
          collect_class_definition_lines(stmt, class_name, lines);
      continue;
    }
    collect_class_definition_lines(child.value(), class_name, lines);
  }
}

/// Whether a class under @p ast lists @p name as a base.
template <typename JsonType>
bool has_subclass(const std::string &name, const JsonType &ast)
{
  if (ast.is_object() && ast.value("_type", "") == "ClassDef")
    for (const auto &base : ast["bases"])
      if (base.value("id", "") == name)
        return true;
  if (!ast.is_object() && !ast.is_array())
    return false;
  return std::any_of(ast.begin(), ast.end(), [&](const auto &child) {
    return has_subclass(name, child);
  });
}

template <typename JsonType>
bool is_class(const std::string &name, const JsonType &ast_json)
{
  // Find class definition in the current json
  if (find_class(ast_json["body"], name) != JsonType())
    return true;

  // A class defined in a function body is an ordinary class (#6743). Accept
  // it only when the name is unambiguous: a class symbol is keyed by name
  // alone, so same-named classes in two functions share one symbol and
  // resolving here would answer for whichever was converted last.
  if (count_function_scope_classes(ast_json["body"], name) == 1)
    return true;

  // Cache loaded module JSONs
  // To avoid repeated filesystem reads across calls
  static std::unordered_map<std::string, JsonType> module_cache;

  // ast_output_dir may be absent in minimal/test JSON documents
  // that have no imported modules;
  // skip the import scan in that case.
  if (!ast_json.contains("ast_output_dir"))
    return false;

  const std::string output_dir =
    ast_json["ast_output_dir"].template get<std::string>();

  // Check whether name is a class defined in an imported module
  // Use continue after a negative result
  // so that all Import&ImportFrom nodes are scanned
  auto load_and_check = [&](const std::string &module_name) -> bool {
    const std::string path =
      output_dir + "/" + dotted_to_path(module_name) + ".json";
    auto it = module_cache.find(path);
    if (it == module_cache.end())
    {
      std::ifstream f(path);
      if (!f.is_open())
        return false;
      JsonType j;
      f >> j;
      it = module_cache.emplace(path, std::move(j)).first;
    }
    return is_class(name, it->second);
  };

  for (const auto &obj : ast_json["body"])
  {
    if (obj["_type"] == "ImportFrom")
    {
      // `from . import X` (relative, no module name) has module == null; skip
      // it rather than crashing on a null-to-string conversion (#6281).
      if (
        !obj["module"].is_null() &&
        load_and_check(obj["module"].template get<std::string>()))
        return true;
    }
    else if (obj["_type"] == "Import")
    {
      for (const auto &imported : obj["names"])
      {
        if (load_and_check(imported["name"].template get<std::string>()))
          return true;
      }
    }
  }

  return false;
}

template <typename JsonType>
bool is_module(const std::string &module_name, const JsonType &ast)
{
  static std::unordered_map<std::string, bool> is_module_cache;

  if (!ast.contains("ast_output_dir"))
    return false;

  const std::string rel = dotted_to_path(module_name) + ".json";
  const std::string dir = ast["ast_output_dir"].template get<std::string>();
  const std::string path = dir + "/" + rel;

  auto it = is_module_cache.find(path);
  if (it != is_module_cache.end())
    return it->second;

  // Opening the path is not enough to decide the name *is* a module: on a
  // case-insensitive filesystem (macOS, Windows) `Queue.json` opens
  // `queue.json`, so the class `Queue` imported from `queue` is taken for a
  // module and every method call on it fails to dispatch. Require a directory
  // entry that matches byte-for-byte.
  const std::filesystem::path full(path);
  std::error_code ec;
  bool result = false;
  for (std::filesystem::directory_iterator dit(full.parent_path(), ec), end;
       !ec && dit != end;
       dit.increment(ec))
  {
    if (dit->path().filename() == full.filename())
    {
      result = true;
      break;
    }
  }
  is_module_cache.emplace(path, result);
  return result;
}

/// Returns an empty JsonType on a miss. Never throws.
template <typename JsonType>
JsonType try_find_function(const JsonType &json, const std::string &func_name)
{
  for (const auto &elem : json)
  {
    if (elem["_type"] == "FunctionDef" && elem["name"] == func_name)
      return elem;
  }
  return JsonType();
}

/// Throws std::runtime_error on a miss.
template <typename JsonType>
JsonType &find_function_or_throw(JsonType &json, const std::string &func_name)
{
  for (auto &elem : json)
  {
    if (elem["_type"] == "FunctionDef" && elem["name"] == func_name)
      return elem;
  }
  throw std::runtime_error("Function " + func_name + " not found\n");
}

/// True when `from <module> import <entity>` appears at the AST top level.
template <typename JsonType>
bool is_imported_from(
  const JsonType &ast,
  const std::string &module,
  const std::string &entity)
{
  for (const auto &stmt : ast["body"])
  {
    if (
      stmt.contains("_type") && stmt["_type"] == "ImportFrom" &&
      stmt.contains("module") && stmt["module"] == module &&
      stmt.contains("names"))
    {
      for (const auto &name : stmt["names"])
        if (name.contains("name") && name["name"] == entity)
          return true;
    }
  }
  return false;
}

template <typename JsonType>
const JsonType &
find_imported_function(const JsonType &ast, const std::string &func_name)
{
  for (const auto &node : ast["body"])
  {
    if (node["_type"] == "ImportFrom" || node["_type"] == "Import")
    {
      for (const auto &name : node["names"])
      {
        // `from m import f as h` binds h, not f (#13183).
        const bool aliased =
          name.contains("asname") && !name["asname"].is_null();
        if ((aliased ? name["asname"] : name["name"]) == func_name)
          return node;
      }
    }
  }
  throw std::runtime_error("Function " + func_name + " not found\n");
}

/// The dotted name a Name or Attribute node spells, e.g. "collections.abc.Set".
inline std::string dotted_name(const nlohmann::json &node)
{
  if (!node.is_object())
    return {};

  const std::string type = node.value("_type", "");
  if (type == "Name")
    return node.value("id", "");

  if (type == "Attribute")
  {
    std::string left =
      dotted_name(node.value("value", nlohmann::json::object()));
    std::string right = node.value("attr", "");
    if (!left.empty() && !right.empty())
      return left + "." + right;
    return right.empty() ? left : right;
  }

  return {};
}

/// What dotted @p name denotes through the module's imports, e.g. "m.Set"
/// after `import collections.abc as m` is "collections.abc.Set"; @p name
/// itself when no import binds its head.
inline std::string
resolve_import(const nlohmann::json &ast, const std::string &name)
{
  for (const auto &node : ast["body"])
  {
    const std::string type = node.value("_type", "");
    if (type != "Import" && type != "ImportFrom")
      continue;
    const std::string from = type == "ImportFrom" && node["module"].is_string()
                               ? node["module"].get<std::string>() + "."
                               : "";
    for (const auto &alias : node["names"])
    {
      const std::string bound = alias["asname"].is_string()
                                  ? alias["asname"].get<std::string>()
                                  : alias["name"].get<std::string>();
      if (name == bound || name.starts_with(bound + "."))
        return from + alias["name"].get<std::string>() +
               name.substr(bound.size());
    }
  }
  return name;
}

/// The collections.abc class that dotted @p name denotes, or empty.
inline std::string
collections_abc_class(const nlohmann::json &ast, const std::string &name)
{
  const std::string prefix = "collections.abc.";
  const std::string resolved = resolve_import(ast, name);
  if (
    !resolved.starts_with(prefix) ||
    resolved.find('.', prefix.size()) != std::string::npos)
    return {};
  return resolved.substr(prefix.size());
}

template <typename JsonType>
const std::string
get_object_alias(const JsonType &ast, const std::string &obj_name)
{
  for (auto &node : ast["body"])
  {
    if (node["_type"] == "ImportFrom" || node["_type"] == "Import")
    {
      for (const auto &name : node["names"])
      {
        if (name["_type"] == "alias" && name["asname"] == obj_name)
          return name["name"];
      }
    }
  }

  std::size_t dot_pos = obj_name.rfind('.');
  if (dot_pos == std::string::npos)
    return obj_name;

  std::string prefix = obj_name.substr(0, dot_pos);
  std::string suffix = obj_name.substr(dot_pos);
  std::string resolved_prefix = get_object_alias(ast, prefix);

  if (resolved_prefix != prefix)
    return resolved_prefix + suffix;

  return obj_name;
}

template <typename JsonType>
const JsonType get_var_node(const std::string &var_name, const JsonType &block)
{
  auto find_in_body = [&](const JsonType &body, const auto &self) -> JsonType {
    for (auto &element : body)
    {
      // Check for annotated assignment (AnnAssign)
      if (
        element["_type"] == "AnnAssign" && element.contains("target") &&
        element["target"].contains("id") && element["target"]["id"] == var_name)
        return element;

      // Check for regular assignment (Assign)
      if (
        element["_type"] == "Assign" && element.contains("targets") &&
        !element["targets"].empty() &&
        element["targets"][0].contains("_type") &&
        element["targets"][0]["_type"] == "Name" &&
        element["targets"][0].contains("id") &&
        element["targets"][0]["id"] == var_name)
        return element;

      // Avoid descending into new scopes
      if (
        element.contains("_type") &&
        (element["_type"] == "FunctionDef" || element["_type"] == "ClassDef" ||
         element["_type"] == "Lambda"))
        continue;

      // Recurse into nested blocks
      for (const auto &key : {"body", "orelse", "finalbody"})
      {
        if (element.contains(key) && element[key].is_array())
        {
          JsonType nested = self(element[key], self);
          if (!nested.empty())
            return nested;
        }
      }

      // Try/Except handlers
      if (element.contains("handlers") && element["handlers"].is_array())
      {
        for (auto &handler : element["handlers"])
        {
          if (handler.contains("body") && handler["body"].is_array())
          {
            JsonType nested = self(handler["body"], self);
            if (!nested.empty())
              return nested;
          }
        }
      }

      // Match cases
      if (element.contains("cases") && element["cases"].is_array())
      {
        for (auto &case_node : element["cases"])
        {
          if (case_node.contains("body") && case_node["body"].is_array())
          {
            JsonType nested = self(case_node["body"], self);
            if (!nested.empty())
              return nested;
          }
        }
      }
    }
    return JsonType();
  };

  if (block.contains("body") && block["body"].is_array())
  {
    JsonType found = find_in_body(block["body"], find_in_body);
    if (!found.empty())
      return found;
  }

  if (block.contains("args"))
  {
    for (auto &arg : block["args"]["args"])
      if (arg.contains("arg") && arg["arg"] == var_name)
        return arg;
  }

  return JsonType();
}

// Split function path "foo@F@bar@F@baz" -> ["foo", "bar", "baz"]
inline std::vector<std::string> split_function_path(const std::string &function)
{
  std::vector<std::string> path;
  size_t start = 0;
  size_t pos = function.find("@F@");

  while (pos != std::string::npos)
  {
    path.push_back(function.substr(start, pos - start));
    start = pos + 3; // Skip "@F@"
    pos = function.find("@F@", start);
  }

  if (start < function.length())
    path.push_back(function.substr(start));

  return path;
}

// The annotation pass names a method "Cls@C@m". For such a @p name, return the
// body of class Cls in @p body (null if absent) and strip @p name to "m";
// otherwise return @p body unchanged.
template <typename JsonType>
const JsonType *class_method_scope(const JsonType &body, std::string &name)
{
  const size_t sep = name.find("@C@");
  if (sep == std::string::npos)
    return &body;
  const std::string class_name = name.substr(0, sep);
  name.erase(0, sep + 3);
  const JsonType *scope = nullptr;
  for (const auto &elem : body)
    if (elem["_type"] == "ClassDef" && elem["name"] == class_name)
      scope = &elem["body"];
  return scope;
}

// Find a function in AST by hierarchical path
// Example: ["foo", "bar"] finds nested function bar() inside foo(), and
// ["Cls@C@m"] finds method m() of class Cls
template <typename JsonType>
JsonType
find_function_by_path(const JsonType &ast, const std::vector<std::string> &path)
{
  if (path.empty())
    return JsonType();

  std::function<JsonType(const JsonType &, size_t)> search_recursive;
  search_recursive =
    [&](const JsonType &parent_body, size_t depth) -> JsonType {
    if (depth >= path.size())
      return JsonType();

    std::string target_name = path[depth];
    const JsonType *scope = class_method_scope(parent_body, target_name);
    if (scope == nullptr)
      return JsonType();

    for (const auto &elem : *scope)
    {
      if (elem["_type"] == "FunctionDef" && elem["name"] == target_name)
      {
        // Found at this level
        if (depth == path.size() - 1)
          return elem; // This is the target function

        // Need to go deeper into nested functions
        if (elem.contains("body") && elem["body"].is_array())
          return search_recursive(elem["body"], depth + 1);
      }
    }
    return JsonType();
  };

  // First, try to find in top-level functions
  JsonType result = search_recursive(ast["body"], 0);
  if (!result.empty())
    return result;

  // If not found, search inside class methods
  for (const auto &elem : ast["body"])
  {
    if (elem["_type"] == "ClassDef" && elem.contains("body"))
    {
      result = search_recursive(elem["body"], 0);
      if (!result.empty())
        return result;
    }
  }

  return JsonType(); // Not found
}

// Find variable in a specific function node (searches params + body)
template <typename JsonType>
JsonType
find_var_in_function(const std::string &var_name, const JsonType &func_node)
{
  if (func_node.empty())
    return JsonType();

  // First, search in function parameters
  if (func_node.contains("args") && func_node["args"].contains("args"))
  {
    for (const auto &arg : func_node["args"]["args"])
    {
      if (arg.contains("arg") && arg["arg"] == var_name)
        return arg;
    }
  }

  // Search in keyword-only arguments (after *)
  if (func_node.contains("args") && func_node["args"].contains("kwonlyargs"))
  {
    for (const auto &arg : func_node["args"]["kwonlyargs"])
    {
      if (arg.contains("arg") && arg["arg"] == var_name)
        return arg;
    }
  }

  // Then search in function body
  return get_var_node(var_name, func_node);
}

/// The innermost function on the path of @p function that declares
/// @p var_name, or an empty node when the name is the module's.
template <typename JsonType>
JsonType find_var_function(
  const std::string &var_name,
  const std::string &function,
  const JsonType &ast)
{
  // Parse function path (e.g., "foo@F@bar" -> ["foo", "bar"])
  std::vector<std::string> function_path = split_function_path(function);

  // Search from innermost to outermost scope (closure semantics)
  // Example: for "foo@F@bar", search first in bar(), then in foo()
  for (int scope_level = static_cast<int>(function_path.size()) - 1;
       scope_level >= 0;
       --scope_level)
  {
    // Build partial path up to current scope level
    std::vector<std::string> partial_path(
      function_path.begin(), function_path.begin() + scope_level + 1);

    // Find the function node at this scope level
    JsonType func_node = find_function_by_path(ast, partial_path);

    if (
      !func_node.empty() && !find_var_in_function(var_name, func_node).empty())
      return func_node;
  }
  return JsonType();
}

template <typename JsonType>
const JsonType find_var_decl(
  const std::string &var_name,
  const std::string &function,
  const JsonType &ast)
{
  const JsonType func_node = find_var_function(var_name, function, ast);
  return func_node.empty() ? get_var_node(var_name, ast)
                           : find_var_in_function(var_name, func_node);
}

template <typename JsonType>
std::string get_annotation_type_name(const JsonType &annotation)
{
  if (annotation.contains("id"))
    return annotation["id"];

  if (
    annotation.contains("_type") && annotation["_type"] == "Subscript" &&
    annotation.contains("value") && annotation["value"].contains("id"))
  {
    std::string base_type =
      annotation["value"]["id"].template get<std::string>();
    if (annotation.contains("slice") && annotation["slice"].contains("id"))
      return base_type + "[" +
             annotation["slice"]["id"].template get<std::string>() + "]";
    return base_type;
  }

  if (annotation.contains("value") && annotation["value"].contains("id"))
    return annotation["value"]["id"];

  return "";
}

/// Split a rendered parameter list on commas that are not inside brackets,
/// trimming each part. "str, list[int, int]" -> {"str", "list[int, int]"}.
inline std::vector<std::string> split_top_level_params(const std::string &s)
{
  std::vector<std::string> parts;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i)
  {
    if (i == s.size() || (s[i] == ',' && depth == 0))
    {
      std::string part = s.substr(start, i - start);
      const size_t b = part.find_first_not_of(" \t");
      if (b != std::string::npos)
        parts.push_back(part.substr(b, part.find_last_not_of(" \t") - b + 1));
      start = i + 1;
    }
    else if (s[i] == '[')
      ++depth;
    else if (s[i] == ']')
      --depth;
  }
  return parts;
}

/// The full generic spelling of an annotation node, e.g. "int",
/// "list[tuple[int, int]]". Unlike get_annotation_type_name, which flattens a
/// parameterized slice to its base, this recurses, so an element type that is
/// itself a generic survives round-tripping through
/// python_annotation::create_annotation_from_type. Empty when the node is not
/// an annotation this renderer understands.
template <typename JsonType>
std::string render_annotation_type(const JsonType &annotation)
{
  if (!annotation.is_object())
    return "";

  if (annotation.contains("id") && annotation["id"].is_string())
    return annotation["id"];

  if (annotation.value("_type", "") != "Subscript")
    return "";

  const std::string base = render_annotation_type(annotation["value"]);
  if (base.empty() || !annotation.contains("slice"))
    return base;

  const auto &slice = annotation["slice"];

  // tuple[A, B] and dict[K, V] carry their parameters in a Tuple slice.
  if (slice.value("_type", "") == "Tuple" && slice.contains("elts"))
  {
    std::string params;
    for (const auto &elt : slice["elts"])
    {
      const std::string rendered = render_annotation_type(elt);
      if (rendered.empty())
        return "";
      if (!params.empty())
        params += ", ";
      params += rendered;
    }
    return params.empty() ? base : base + "[" + params + "]";
  }

  const std::string param = render_annotation_type(slice);
  return param.empty() ? "" : base + "[" + param + "]";
}

template <typename JsonType>
const JsonType get_var_value(
  const std::string &var_name,
  const std::string &function,
  const JsonType &ast)
{
  JsonType value = find_var_decl(var_name, function, ast);
  while (!value.empty() && value["_type"] != "arg" &&
         value["value"]["_type"] == "Name")
  {
    value = find_var_decl(value["value"]["id"], function, ast);
  }
  return value;
}

// Whether `node` itself binds `name`, other than as a Store/Del Name.
inline std::size_t binds_by_field(
  const nlohmann::json &node,
  const std::string &kind,
  const std::string &name)
{
  static const std::map<std::string, std::string> name_field = {
    {"arg", "arg"},
    {"FunctionDef", "name"},
    {"AsyncFunctionDef", "name"},
    {"ClassDef", "name"},
    {"ExceptHandler", "name"},
    {"MatchAs", "name"},
    {"MatchStar", "name"},
    {"Global", "names"},
    {"Nonlocal", "names"}};
  const auto it = name_field.find(kind);
  if (it == name_field.end() || !node.contains(it->second))
    return 0;
  const nlohmann::json &field = node[it->second];
  return field.is_array() ? std::count(field.begin(), field.end(), name)
                          : field == name;
}

// Append every value of a dict literal, or `value` itself when it is not one.
inline void
push_dict_values(const nlohmann::json &value, std::vector<nlohmann::json> &out)
{
  if (value.is_object() && value.value("_type", "") == "Dict")
    for (const auto &v : value["values"])
      out.push_back(v);
  else
    out.push_back(value);
}

// The values a store statement puts into the dict `name`: `name = {...}`,
// `name[k] = v`, `name.update({...})` and `name.setdefault(k, v)`.
inline void collect_dict_stores(
  const nlohmann::json &node,
  const std::string &name,
  std::vector<nlohmann::json> &out)
{
  const std::string type = node.value("_type", "");
  if (type == "Assign" || type == "AnnAssign")
  {
    const nlohmann::json targets = type == "Assign"
                                     ? node["targets"]
                                     : nlohmann::json::array({node["target"]});
    for (const auto &t : targets)
      if (is_name(t, name))
        push_dict_values(node["value"], out);
      else if (t.value("_type", "") == "Subscript" && is_name(t["value"], name))
        out.push_back(node["value"]);
    return;
  }
  if (
    type != "Call" || node["func"].value("_type", "") != "Attribute" ||
    !is_name(node["func"]["value"], name) || node["args"].empty())
    return;
  const std::string attr = node["func"].value("attr", "");
  if (attr == "update")
    push_dict_values(node["args"][0], out);
  else if (attr == "setdefault" && node["args"].size() > 1)
    out.push_back(node["args"][1]);
}

// Every value the program may store into the dict named `name`. Scoping is
// ignored, so a same-named dict elsewhere only adds candidates.
inline void collect_dict_values(
  const nlohmann::json &node,
  const std::string &name,
  std::vector<nlohmann::json> &out)
{
  if (node.is_object())
    collect_dict_stores(node, name, out);
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
      collect_dict_values(child, name, out);
}

// Counts every construct under `node` that binds `name`, in any scope: a
// Store/Del Name (assignment, walrus, loop and with targets), a
// global/nonlocal declaration, a parameter, a def/class, an import alias.
inline std::size_t
count_name_bindings(const nlohmann::json &node, const std::string &name)
{
  std::size_t n = 0;
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (kind == "Name")
      n += node.value("id", "") == name && node.contains("ctx") &&
           node["ctx"].is_object() && node["ctx"].value("_type", "") != "Load";
    else if (kind == "alias")
      n += (node["asname"].is_null() ? node["name"] : node["asname"]) == name;
    else
      n += binds_by_field(node, kind, name);
  }
  for (const auto &child : node)
    if (child.is_structured())
      n += count_name_bindings(child, name);
  return n;
}

// Counts the global and nonlocal declarations of `name` under `node`.
inline std::size_t
count_outer_declarations(const nlohmann::json &node, const std::string &name)
{
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  if (kind == "Global" || kind == "Nonlocal")
    return binds_by_field(node, kind, name);
  std::size_t n = 0;
  for (const auto &child : node)
    if (child.is_structured())
      n += count_outer_declarations(child, name);
  return n;
}

// Whether a function under `node` binds the `name` of a scope around it.
inline bool rebinds_outer(const nlohmann::json &node, const std::string &name)
{
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  if (kind == "FunctionDef" || kind == "AsyncFunctionDef")
  {
    const std::size_t declared = count_outer_declarations(node, name);
    return declared != 0 && count_name_bindings(node, name) > declared;
  }
  return std::any_of(
    node.begin(), node.end(), [&](const nlohmann::json &child) {
      return child.is_structured() && rebinds_outer(child, name);
    });
}

// Counts every Name node under `node` that is `name`, read or bound.
inline std::size_t
count_name_nodes(const nlohmann::json &node, const std::string &name)
{
  std::size_t n = node.is_object() && node.value("_type", "") == "Name" &&
                  node.value("id", "") == name;
  for (const auto &child : node)
    if (child.is_structured())
      n += count_name_nodes(child, name);
  return n;
}

// The value `stmt` assigns when it is a plain `name = ...` or `name: T = ...`.
inline const nlohmann::json *
plain_assigned_value(const nlohmann::json &stmt, const std::string &name)
{
  auto binds = [&](const nlohmann::json &target) {
    return target.value("_type", "") == "Name" && target["id"] == name;
  };
  const std::string type = stmt.is_object() ? stmt.value("_type", "") : "";
  if (
    type == "Assign" && stmt["targets"].size() == 1 &&
    binds(stmt["targets"][0]))
    return &stmt["value"];
  if (type == "AnnAssign" && binds(stmt["target"]) && !stmt["value"].is_null())
    return &stmt["value"];
  return nullptr;
}

// Collect values from plain assignments to `name` under `node`.
// Skipping nested definitions is useful for function-local analysis; callers
// that account for bindings across the full AST must include those scopes.
inline void collect_plain_assigned_values(
  const nlohmann::json &node,
  const std::string &name,
  std::vector<const nlohmann::json *> &values,
  bool stop_at_nested_scopes)
{
  if (!node.is_structured())
    return;
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (
      stop_at_nested_scopes &&
      (kind == "FunctionDef" || kind == "AsyncFunctionDef" ||
       kind == "ClassDef" || kind == "Lambda"))
      return;
    if (const auto *value = plain_assigned_value(node, name))
      values.push_back(value);
  }
  for (const auto &child : node)
    if (child.is_structured())
      collect_plain_assigned_values(child, name, values, stop_at_nested_scopes);
}

// The value a top-level `name = ...` or `name: T = ...` statement assigns.
inline const nlohmann::json *
top_level_value(const nlohmann::json &module, const std::string &name)
{
  for (const auto &stmt : module["body"])
    if (const nlohmann::json *value = plain_assigned_value(stmt, name))
      return value;
  return nullptr;
}

template <typename JsonType>
bool has_multiple_assignments_in_block(
  const std::string &var_name,
  const JsonType &block)
{
  unsigned count = 0;
  auto visit = [&](const JsonType &body, const auto &self) -> bool {
    for (const auto &element : body)
    {
      const auto &t = element["_type"];

      // Check for annotated assignment (AnnAssign)
      const bool is_ann = t == "AnnAssign" && element.contains("target") &&
                          element["target"].contains("id") &&
                          element["target"]["id"] == var_name;
      // Check for regular assignment (Assign)
      const bool is_assign = t == "Assign" && element.contains("targets") &&
                             !element["targets"].empty() &&
                             element["targets"][0].contains("_type") &&
                             element["targets"][0]["_type"] == "Name" &&
                             element["targets"][0].contains("id") &&
                             element["targets"][0]["id"] == var_name;
      // Check for augmented assignment (AugAssign)
      const bool is_aug = t == "AugAssign" && element.contains("target") &&
                          element["target"].contains("id") &&
                          element["target"]["id"] == var_name;
      if ((is_ann || is_assign || is_aug) && ++count > 1)
        return true;

      // A new scope binds the name only through global or nonlocal, whenever
      // it runs
      if (t == "FunctionDef" || t == "ClassDef" || t == "Lambda")
      {
        count += 2 * rebinds_outer(element, var_name);
        continue;
      }

      // Recurse into nested blocks
      for (const auto &key : {"body", "orelse", "finalbody"})
        if (
          element.contains(key) && element[key].is_array() &&
          self(element[key], self))
          return true;

      // Try/Except handlers
      if (element.contains("handlers") && element["handlers"].is_array())
        for (const auto &h : element["handlers"])
          if (
            h.contains("body") && h["body"].is_array() && self(h["body"], self))
            return true;

      // Match cases
      if (element.contains("cases") && element["cases"].is_array())
        for (const auto &c : element["cases"])
          if (
            c.contains("body") && c["body"].is_array() && self(c["body"], self))
            return true;
    }
    return count > 1;
  };
  return block.contains("body") && block["body"].is_array() &&
         visit(block["body"], visit);
}

template <typename JsonType>
bool has_multiple_assignments_in_scope(
  const std::string &var_name,
  const std::string &function,
  const JsonType &ast)
{
  // If no function context, search in global scope
  if (function.empty())
    return has_multiple_assignments_in_block(var_name, ast);

  // Parse function path (e.g., "foo@F@bar" -> ["foo", "bar"])
  std::vector<std::string> function_path = split_function_path(function);

  // Search from innermost to outermost scope (closure semantics)
  for (int level = static_cast<int>(function_path.size()) - 1; level >= 0;
       --level)
  {
    std::vector<std::string> partial_path(
      function_path.begin(), function_path.begin() + level + 1);
    JsonType func_node = find_function_by_path(ast, partial_path);
    if (!func_node.empty() && !get_var_node(var_name, func_node).empty())
      return has_multiple_assignments_in_block(var_name, func_node);
  }

  // Fallback: global scope
  return has_multiple_assignments_in_block(var_name, ast);
}

template <typename JsonType>
bool extract_constant_integer(
  const JsonType &node,
  const std::string &function,
  const JsonType &ast,
  long long &value)
{
  if (
    node.contains("_type") && node["_type"] == "Constant" &&
    node.contains("value") && node["value"].is_number_integer())
  {
    value = node["value"].template get<long long>();
    return true;
  }

  if (
    node.contains("_type") && node["_type"] == "UnaryOp" &&
    node.contains("operand") && node["operand"].contains("value") &&
    node["operand"]["value"].is_number_integer() && node.contains("op"))
  {
    const auto &op = node["op"];
    const bool is_usub =
      (op.is_object() && op.contains("_type") && op["_type"] == "USub") ||
      (op.is_string() && op == "USub");
    const bool is_uadd =
      (op.is_object() && op.contains("_type") && op["_type"] == "UAdd") ||
      (op.is_string() && op == "UAdd");

    if (is_usub || is_uadd)
    {
      value = node["operand"]["value"].template get<long long>();
      if (is_usub)
        value = -value;
      return true;
    }
  }

  if (node.contains("_type") && node["_type"] == "Name" && node.contains("id"))
  {
    const std::string var_name = node["id"].template get<std::string>();
    JsonType var_value = get_var_value(var_name, function, ast);

    if (
      !var_value.empty() && var_value.contains("value") &&
      var_value["value"].contains("_type") &&
      var_value["value"]["_type"] == "Constant" &&
      var_value["value"].contains("value") &&
      var_value["value"]["value"].is_number_integer())
    {
      value = var_value["value"]["value"].template get<long long>();
      return true;
    }
  }

  return false;
}

template <typename JsonType>
const JsonType get_list_element(const JsonType &list_value, int pos)
{
  // Handle direct List node
  if (
    list_value["_type"] == "List" && list_value.contains("elts") &&
    !list_value["elts"].empty())
  {
    return list_value["elts"][pos];
  }

  // Handle BinOp (e.g., list concatenation or repetition)
  if (list_value["_type"] == "BinOp")
  {
    if (list_value["left"]["_type"] == "List")
      return list_value["left"]["elts"][pos];
    if (list_value["right"]["_type"] == "List")
      return list_value["right"]["elts"][pos];
  }

  // Handle Subscript (e.g., d['a'] where d is a dict containing lists)
  // Return empty JSON: caller should use type annotations instead
  if (list_value["_type"] == "Subscript")
    return JsonType();

  // Handle Name reference (variable that holds a list)
  // Return empty JSON: caller should resolve the variable
  if (list_value["_type"] == "Name")
    return JsonType();

  return JsonType();
}

template <typename JsonType>
const JsonType find_return_node(const JsonType &block)
{
  for (const auto &stmt : block)
  {
    if (stmt.contains("_type") && stmt["_type"] == "Return")
      return stmt;
  }
  return JsonType();
}

/// Extract the variable name from a symbol identifier
/// Examples:
///   "py:test.py@l" -> "l"
///   "py:test.py@F@foo@x" -> "x"
///   "py:test.py@C@MyClass@F@method@var" -> "var"
inline std::string extract_var_name_from_symbol_id(const std::string &symbol_id)
{
  size_t last_at = symbol_id.find_last_of('@');
  return (last_at != std::string::npos) ? symbol_id.substr(last_at + 1)
                                        : symbol_id;
}

// Build a List/Tuple/Set AST node whose elements are the single-character
// strings of @p chars, in UTF-8. Used to lower list("abc") / tuple("abc") /
// set("abc") to the proven literal path. Location fields are copied from
// @p loc_src.
template <typename JsonType>
JsonType build_char_sequence_node(
  const char *kind,
  const std::string &chars,
  const JsonType &loc_src)
{
  JsonType node;
  node["_type"] = kind;
  node["elts"] = JsonType::array();
  for (size_t start = 0, end; start < chars.size(); start = end)
  {
    // The bytes after the first one of a character are 0b10xxxxxx.
    end = start + 1;
    while (end < chars.size() && (chars[end] & 0xC0) == 0x80)
      ++end;
    JsonType elt;
    elt["_type"] = "Constant";
    elt["value"] = chars.substr(start, end - start);
    copy_location(loc_src, elt);
    node["elts"].push_back(elt);
  }
  copy_location(loc_src, node);
  return node;
}

template <typename JsonType>
bool has_overload_decorator(const JsonType &func_node)
{
  // Check for @overload decorators
  if (!func_node.contains("decorator_list"))
    return false;

  for (const auto &decorator : func_node["decorator_list"])
  {
    if (decorator["_type"] == "Name" && decorator["id"] == "overload")
      return true;
  }
  return false;
}

/// The declared return-type name of a function `name` defined in a module this
/// AST imports, or "" if there is none. Some operational models implement what
/// Python calls a class as a function (collections.deque -> list[int]), and
/// such a name is still legal in an annotation; resolving it to the return type
/// is what makes `d: collections.deque` usable (#6639). Only imported modules
/// are scanned, so a user function never shadows a type name this way.
template <typename JsonType>
std::string
imported_function_return_type(const std::string &name, const JsonType &ast_json)
{
  if (!ast_json.contains("ast_output_dir") || !ast_json.contains("body"))
    return "";

  const std::string output_dir =
    ast_json["ast_output_dir"].template get<std::string>();

  auto lookup = [&](const std::string &module_name) -> std::string {
    std::ifstream f(output_dir + "/" + dotted_to_path(module_name) + ".json");
    if (!f.is_open())
      return "";
    JsonType module_json;
    f >> module_json;
    if (!module_json.contains("body"))
      return "";
    JsonType fn = try_find_function(module_json["body"], name);
    if (fn.empty() || !fn.contains("returns") || fn["returns"].is_null())
      return "";
    return get_annotation_type_name(fn["returns"]);
  };

  for (const auto &obj : ast_json["body"])
  {
    if (obj["_type"] == "ImportFrom")
    {
      if (obj["module"].is_null())
        continue;
      const std::string r = lookup(obj["module"].template get<std::string>());
      if (!r.empty())
        return r;
    }
    else if (obj["_type"] == "Import")
    {
      for (const auto &imported : obj["names"])
      {
        const std::string r =
          lookup(imported["name"].template get<std::string>());
        if (!r.empty())
          return r;
      }
    }
  }

  return "";
}

// Every `return` value under `node`, through nested blocks but not nested
// definitions.
inline void collect_return_values(
  const nlohmann::json &node,
  std::vector<nlohmann::json> &values)
{
  if (!node.is_object() && !node.is_array())
    return;
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  if (type == "FunctionDef" || type == "ClassDef" || type == "Lambda")
    return;
  if (type == "Return" && node.contains("value") && !node["value"].is_null())
    values.push_back(node["value"]);
  for (const auto &child : node)
    collect_return_values(child, values);
}

} // namespace json_utils
