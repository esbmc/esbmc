#include <python-frontend/param_annotations.h>
#include <python-frontend/dynamic_type/literal_divergence.h>
#include <python-frontend/json_utils.h>

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>

namespace
{
bool is_node(const nlohmann::json &node, const char *type)
{
  return node.is_object() && node.value("_type", "") == type;
}

/// The top-level FunctionDef named @p name in @p body, or null. Unlike
/// json_utils::try_find_function this hands back the node itself, so that a
/// call site can be probed, and a parameter rewritten, without copying it.
template <typename Json>
Json *find_function(Json &body, const std::string &name)
{
  for (auto &elem : body)
    if (is_node(elem, "FunctionDef") && elem["name"] == name)
      return &elem;
  return nullptr;
}

/// The `__init__` a call to the undecorated class @p name reaches, or null.
template <typename Json>
Json *find_init(Json &body, const std::string &name)
{
  for (auto &elem : body)
    if (
      is_node(elem, "ClassDef") && elem["name"] == name &&
      elem["decorator_list"].empty())
      return find_function(elem["body"], "__init__");
  return nullptr;
}

/// True for `list` and `list[T]` (and their typing.List spellings).
bool is_list_annotation(const nlohmann::json &annotation)
{
  const bool subscript =
    is_node(annotation, "Subscript") && annotation.contains("value");
  const nlohmann::json &name = subscript ? annotation["value"] : annotation;
  return name.is_object() && name.contains("id") &&
         (name["id"] == "list" || name["id"] == "List");
}

bool is_tuple_annotation(const nlohmann::json &annotation)
{
  if (
    !is_node(annotation, "Subscript") || !annotation.contains("slice") ||
    !annotation.contains("value"))
    return false;

  const nlohmann::json &name = annotation["value"];
  return name.contains("id") &&
         (name["id"] == "tuple" || name["id"] == "Tuple");
}

/// The element annotation of `list[T]`, or null for a bare `list`.
const nlohmann::json &list_elem_annotation(const nlohmann::json &annotation)
{
  static const nlohmann::json none;
  return is_node(annotation, "Subscript") && is_list_annotation(annotation)
           ? annotation["slice"]
           : none;
}

/// Python type name of a literal constant, or "" when this pass cannot type it.
/// A bool member is deliberately left untyped: reading one back out of a stored
/// tuple is already broken without this pass (`h = [(True, 5)]; h[0][1]`
/// reports a spurious violation), so binding it would trade a false proof for a
/// false alarm.
std::string constant_type_name(const nlohmann::json &node)
{
  if (!is_node(node, "Constant") || !node.contains("value"))
    return "";

  const nlohmann::json &value = node["value"];
  if (value.is_boolean())
    return "";
  if (value.is_number_integer())
    return "int";
  if (value.is_number_float())
    return "float";
  if (value.is_string())
    return "str";
  return "";
}

bool is_none_constant(const nlohmann::json &node)
{
  return is_node(node, "Constant") && node.contains("value") &&
         node["value"].is_null();
}

/// `int`, `float` or `str` for an annotation naming one of them, else "".
std::string annotated_type_name(const nlohmann::json &annotation)
{
  const std::string type =
    is_node(annotation, "Name") ? annotation["id"].get<std::string>() : "";
  return type == "int" || type == "float" || type == "str" ? type : "";
}

/// The type a tuple element names: a constant's type, or the `int`, `float`
/// or `str` annotation of a parameter or variable that @p scope (the innermost
/// enclosing def or the module, or null) binds exactly once. "" otherwise.
/// The variable's assignment must be a statement of the scope's own body: one
/// under an `if` or `try` may not run, leaving the name unbound.
std::string
element_type_name(const nlohmann::json &elt, const nlohmann::json *scope)
{
  if (!is_node(elt, "Name") || scope == nullptr)
    return constant_type_name(elt);

  const std::string &id = elt["id"].get<std::string>();
  if (json_utils::count_name_bindings(*scope, id) != 1)
    return "";
  const nlohmann::json decl = json_utils::find_var_in_function(id, *scope);
  const nlohmann::json &body = (*scope)["body"];
  if (
    !decl.is_object() ||
    (!decl.contains("arg") &&
     std::find(body.begin(), body.end(), decl) == body.end()))
    return "";
  return annotated_type_name(decl.value("annotation", nlohmann::json()));
}

nlohmann::json without_locations(nlohmann::json annotation);

/// The value @p scope binds @p id to, when it binds it once and by a plain
/// assignment. Null otherwise.
nlohmann::json single_value(const std::string &id, const nlohmann::json &scope)
{
  if (json_utils::count_name_bindings(scope, id) != 1)
    return nlohmann::json();
  const nlohmann::json decl = json_utils::find_var_in_function(id, scope);
  return decl.is_object() && !decl.contains("arg")
           ? decl.value("value", nlohmann::json())
           : nlohmann::json();
}

/// The `list[T]` annotation of @p node, a list parameter of @p scope or a
/// slice of one, followed through names @p scope binds once. Null otherwise.
nlohmann::json list_annotation_in(
  const nlohmann::json &node,
  const nlohmann::json &scope,
  unsigned depth = 0)
{
  if (depth > 8)
    return nlohmann::json();
  if (is_node(node, "Subscript") && is_node(node["slice"], "Slice"))
    return list_annotation_in(node["value"], scope, depth + 1);
  if (!is_node(node, "Name"))
    return nlohmann::json();

  const std::string &id = node["id"].get<std::string>();
  const nlohmann::json decl = json_utils::find_var_in_function(id, scope);
  if (decl.is_object() && decl.contains("arg"))
  {
    const nlohmann::json annotation =
      decl.value("annotation", nlohmann::json());
    return json_utils::count_name_bindings(scope, id) == 1 &&
               !list_elem_annotation(annotation).is_null()
             ? annotation
             : nlohmann::json();
  }
  return list_annotation_in(single_value(id, scope), scope, depth + 1);
}

/// The annotation of a tuple element: a constant's type, a typed parameter or
/// variable as element_type_name reads it, or an element of a `list[T]`
/// parameter, read directly (`l[0]`) or through a name bound once to one, as
/// a lowered `for y in l[1:]` binds `y`. Null when this pass cannot type it.
nlohmann::json element_annotation(
  const nlohmann::json &elt,
  const nlohmann::json *scope,
  unsigned depth = 0)
{
  const std::string type_name = element_type_name(elt, scope);
  if (!type_name.empty())
    return nlohmann::json{{"_type", "Name"}, {"id", type_name}};
  if (scope == nullptr || depth > 8)
    return nlohmann::json();
  if (is_node(elt, "Subscript") && !is_node(elt["slice"], "Slice"))
    return without_locations(
      list_elem_annotation(list_annotation_in(elt["value"], *scope)));
  if (is_node(elt, "Name"))
    return element_annotation(
      single_value(elt["id"].get<std::string>(), *scope), scope, depth + 1);
  return nlohmann::json();
}

/// A `tuple[T0, ...]` annotation for a tuple literal of elements
/// element_annotation types, so that the parameter is typed by the very code
/// path a hand-written annotation takes; `tuple[()]` for an empty tuple. Null
/// for a tuple holding an element element_annotation cannot type.
nlohmann::json tuple_annotation_of(
  const nlohmann::json &tuple_literal,
  const nlohmann::json *scope = nullptr)
{
  nlohmann::json elts = nlohmann::json::array();
  for (const auto &elt : tuple_literal["elts"])
  {
    nlohmann::json annotation = element_annotation(elt, scope);
    if (annotation.is_null())
      return nlohmann::json();
    elts.push_back(std::move(annotation));
  }

  // A 1-tuple annotation carries the lone element node directly as its slice.
  nlohmann::json slice = elts.size() == 1
                           ? elts[0]
                           : nlohmann::json{{"_type", "Tuple"}, {"elts", elts}};

  return nlohmann::json{
    {"_type", "Subscript"},
    {"value", {{"_type", "Name"}, {"id", "tuple"}}},
    {"slice", slice}};
}

/// The `tuple[...]` annotation shared by every element of a list literal. Null
/// when the literal is empty, holds non-tuples, or is heterogeneous.
nlohmann::json tuple_annotation_of_list(const nlohmann::json &list_literal)
{
  const nlohmann::json &elts = list_literal["elts"];
  if (elts.empty() || !is_node(elts[0], "Tuple"))
    return nlohmann::json();

  const nlohmann::json annotation = tuple_annotation_of(elts[0]);
  for (const auto &elt : elts)
    if (!is_node(elt, "Tuple") || tuple_annotation_of(elt) != annotation)
      return nlohmann::json();

  return annotation;
}

/// @p annotation without source locations, so that call sites annotated on
/// different lines compare equal.
nlohmann::json without_locations(nlohmann::json annotation)
{
  if (annotation.is_object())
    for (const char *field :
         {"lineno", "col_offset", "end_lineno", "end_col_offset"})
      annotation.erase(field);
  if (annotation.is_structured())
    for (auto &child : annotation)
      child = without_locations(std::move(child));
  return annotation;
}

/// `list[<elem>]`, keeping the location fields the annotator reads off @p
/// origin.
nlohmann::json
list_annotation_of(const nlohmann::json &elem, const nlohmann::json &origin)
{
  nlohmann::json annotation{
    {"_type", "Subscript"},
    {"value", {{"_type", "Name"}, {"id", "list"}}},
    {"slice", elem}};

  json_utils::copy_location(origin, annotation);

  return annotation;
}

/// True when @p annotation names a module-level alias (`_Elem = int`). A model
/// spells its element type through one to mark every parameter and return
/// sharing it as that element, so that they are retyped together with the list.
bool names_alias(const nlohmann::json &body, const nlohmann::json &annotation)
{
  if (!is_node(annotation, "Name"))
    return false;

  for (const auto &stmt : body)
    if (
      json_utils::is_name_alias(stmt) &&
      stmt["targets"][0]["id"] == annotation["id"])
      return true;
  return false;
}

/// True when two annotations spell the same type, ignoring source locations.
bool same_type(const nlohmann::json &a, const nlohmann::json &b)
{
  if (is_node(a, "Name") && is_node(b, "Name"))
    return a["id"] == b["id"];
  return a == b;
}

/// Rewrite @p def's scalar parameters and return annotated @p placeholder to
/// @p elem.
void retype_placeholder(
  nlohmann::json &def,
  const nlohmann::json &placeholder,
  const nlohmann::json &elem)
{
  const auto same = [&](const nlohmann::json &annotation) {
    return is_node(annotation, "Name") && annotation["id"] == placeholder["id"];
  };

  for (auto &arg : def["args"]["args"])
    if (arg.contains("annotation") && same(arg["annotation"]))
      arg["annotation"] = elem;
  if (def.contains("returns") && same(def["returns"]))
    def["returns"] = elem;
}

/// A call's callee name: `f(...)` or `m.f(...)`. Empty when neither.
std::string callee_name(const nlohmann::json &func)
{
  if (is_node(func, "Attribute"))
    return func["attr"].get<std::string>();
  if (is_node(func, "Name"))
    return func["id"].get<std::string>();
  return "";
}

/// Identifies one parameter: its module, its function's name, its position.
using param_key = std::tuple<size_t, std::string, size_t>;

/// The tuple element annotation inferred for a parameter, reset to none once a
/// call site disagrees with another or cannot be typed.
using bindings = std::map<param_key, std::optional<nlohmann::json>>;

/// Resolves a call site to the top-level function it reaches, across modules.
class call_resolver
{
protected:
  explicit call_resolver(
    const std::vector<python_param_annotations::module_ast> &modules)
    : modules_(modules)
  {
    for (const auto &module : modules_)
      collect_shadowing_names(module.read->at("body"), true);
    index_imports();
  }

  const std::vector<python_param_annotations::module_ast> &modules_;

  /// Names of functions defined anywhere below module scope (nested in another
  /// function, or a method). A call to such a name may bind to the inner
  /// definition, which this pass does not track, so it must not be attributed
  /// to a same-named top-level function.
  std::set<std::string> shadowing_names_;

  void collect_shadowing_names(const nlohmann::json &node, bool at_module_scope)
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        collect_shadowing_names(elem, at_module_scope);
      return;
    }
    if (!node.is_object())
      return;

    const bool is_function = is_node(node, "FunctionDef");
    if (is_function && !at_module_scope)
      shadowing_names_.insert(node["name"].get<std::string>());

    if (is_function || is_node(node, "ClassDef"))
      collect_shadowing_names(node["body"], false);
  }

  /// Whether a name that is a class, not only a function, resolves to its
  /// module.
  bool resolves_classes_ = false;

  /// Whether a name bound to a def, as `f` by `f = k`, resolves to the def.
  bool resolves_def_aliases_ = false;

  bool defines(size_t module, const std::string &func) const
  {
    const nlohmann::json &body = modules_[module].read->at("body");
    return find_function(body, def_named(module, func)) != nullptr ||
           (resolves_classes_ && class_defined(body, func));
  }

  /// The def a call to @p name in @p module reaches: `k` when the module binds
  /// @p name once, by `name = k`, and the def `k` once, else @p name. The
  /// preprocessor reads such an alias as `k` in its own module only, so a call
  /// from another module would miss `k` (#13182).
  std::string def_named(size_t module, const std::string &name) const
  {
    if (!resolves_def_aliases_)
      return name;
    const nlohmann::json &ast = *modules_[module].read;
    const nlohmann::json *value = json_utils::top_level_value(ast, name);
    if (
      !value || !is_node(*value, "Name") ||
      json_utils::count_name_bindings(ast, name) != 1)
      return name;
    const std::string def = (*value)["id"];
    return find_function(ast["body"], def) && !shadowing_names_.contains(def) &&
               json_utils::count_name_bindings(ast, def) == 1
             ? def
             : name;
  }

  static bool class_defined(const nlohmann::json &body, const std::string &name)
  {
    for (const auto &elem : body)
      if (is_node(elem, "ClassDef") && elem["name"] == name)
        return true;
    return false;
  }

  /// The module @p id names in @p caller: `lib` after `import lib as id`, or
  /// none when the caller also binds `id` otherwise.
  std::optional<std::string>
  module_named_by(const std::string &id, size_t caller) const
  {
    const nlohmann::json &ast = *modules_[caller].read;
    for (const auto &stmt : ast["body"])
      if (is_node(stmt, "Import"))
        for (const auto &alias : stmt["names"])
          if (alias["asname"] == id)
          {
            if (json_utils::count_name_bindings(ast, id) != 1)
              return std::nullopt;
            return alias["name"].get<std::string>();
          }
    return id;
  }

  struct imported_name
  {
    std::string module;
    std::string name;

    bool operator==(const imported_name &) const = default;
  };
  using import_map = std::map<std::string, std::vector<imported_name>>;

  /// What `from m import f as g` in any scope binds each name to, per module.
  std::vector<import_map> imports_;

  static void collect_imports(const nlohmann::json &node, import_map &imports)
  {
    if (is_node(node, "ImportFrom"))
    {
      const nlohmann::json &module = node["module"];
      for (const auto &alias : node["names"])
        imports[alias[alias["asname"].is_null() ? "name" : "asname"]].push_back(
          {module.is_null() ? "" : module.get<std::string>(), alias["name"]});
    }
    for (const auto &child : node)
      if (child.is_structured())
        collect_imports(child, imports);
  }

  void index_imports()
  {
    imports_.assign(modules_.size(), {});
    for (size_t i = 0; i < modules_.size(); ++i)
      collect_imports(modules_[i].read->at("body"), imports_[i]);
  }

  /// What @p id is in @p caller after `from module import name as id`, or none
  /// when the caller does not import it so or also binds @p id otherwise.
  std::optional<imported_name>
  import_of(const std::string &id, size_t caller) const
  {
    const auto it = imports_[caller].find(id);
    if (it == imports_[caller].end())
      return std::nullopt;
    const std::vector<imported_name> &found = it->second;
    if (
      std::count(found.begin(), found.end(), found[0]) !=
      static_cast<ptrdiff_t>(
        json_utils::count_name_bindings(*modules_[caller].read, id)))
      return std::nullopt;
    return found[0];
  }

  /// The module imported as @p name, when it defines @p func itself. The entry
  /// module's name is empty, as is that of `from . import f`.
  std::optional<size_t>
  module_defining(const std::string &name, const std::string &func) const
  {
    for (size_t i = 0; i < modules_.size(); ++i)
      if (!name.empty() && modules_[i].name == name && defines(i, func))
        return i;
    return std::nullopt;
  }

  static bool imports_name(const nlohmann::json &ast, const std::string &name)
  {
    for (const auto &stmt : ast["body"])
      if (is_node(stmt, "ImportFrom"))
        for (const auto &alias : stmt["names"])
          if (alias["name"] == name && alias["asname"].is_null())
            return true;
    return false;
  }

  /// Whether the module imported as @p name binds @p func itself, if only on
  /// some path, rather than passing on one it imports.
  bool binds_itself(const std::string &name, const std::string &func) const
  {
    for (size_t i = 0; i < modules_.size(); ++i)
      if (
        modules_[i].name == name &&
        (find_function(modules_[i].read->at("body"), func) ||
         (json_utils::count_name_bindings(*modules_[i].read, func) &&
          !imports_name(*modules_[i].read, func))))
        return true;
    return false;
  }

  /// The name of the function a call to @p func in @p caller reaches, seen
  /// through an import alias (#10454).
  std::string callee_key(const nlohmann::json &func, size_t caller) const
  {
    if (is_node(func, "Name"))
      if (const auto import = import_of(func["id"], caller))
        return import->name;
    return callee_name(func);
  }

  /// The module defining @p func, or none when it is unknown or ambiguous.
  std::optional<size_t>
  resolve_callee(const nlohmann::json &func, size_t caller) const
  {
    const std::string name = callee_key(func, caller);
    if (name.empty() || shadowing_names_.contains(name))
      return std::nullopt;

    // m.f(...): only the named module can define the callee.
    if (is_node(func, "Attribute"))
    {
      if (!is_node(func["value"], "Name"))
        return std::nullopt;
      const std::optional<std::string> module =
        module_named_by(func["value"]["id"].get<std::string>(), caller);
      return module_defining(module.value_or(""), name);
    }

    // `from m import f as g` names m's f, whatever the caller or another
    // module calls f (#12898).
    const std::optional<imported_name> import = import_of(func["id"], caller);
    if (import ? binds_itself(import->module, name) : defines(caller, name))
      return import ? module_defining(import->module, name) : caller;

    // m passes on a function that exactly one other module defines.
    std::optional<size_t> found;
    for (size_t i = 0; i < modules_.size(); ++i)
    {
      if ((import && i == caller) || !defines(i, name))
        continue;
      if (found)
        return std::nullopt;
      found = i;
    }
    return found;
  }
};

class propagator : call_resolver
{
public:
  explicit propagator(
    const std::vector<python_param_annotations::module_ast> &modules)
    : call_resolver(modules)
  {
    for (const auto &module : modules_)
      collect_live_names(module.read->at("body"));
  }

  /// One pass over every call site. Returns true if an annotation changed.
  bool run() const
  {
    bindings bound;
    for (size_t module = 0; module < modules_.size(); ++module)
      visit(modules_[module].read->at("body"), "", module, bound);
    return apply(bound);
  }

private:
  /// Every name that is called, or mentioned as a value. A function whose name
  /// never appears in either position is *assumed* unreachable, so the calls in
  /// its body say nothing about what its callees receive. Dispatch through a
  /// string (`getattr(m, "f")()`, `globals()["f"]()`) or through a decorator
  /// alone hides the name and is not modelled — like the rest of this
  /// monomorphic pass, such programs are out of scope.
  ///
  /// Operational models make this gate essential: heapq's `_siftup` is called
  /// by `heapify` (with the caller's tuples) and also by the unused `heappop`,
  /// whose own `heap` parameter is unbound — counting the latter would conflict
  /// the former away and leave `_siftup` mis-typed.
  ///
  /// The set is keyed by bare name across every module, which
  /// over-approximates: an unrelated variable named `f` marks a dead `f` live.
  /// That direction only forgoes a binding; it never produces a wrong one.
  std::set<std::string> live_names_;

  void collect_live_names(const nlohmann::json &node)
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        collect_live_names(elem);
      return;
    }
    if (!node.is_object())
      return;

    if (is_node(node, "Call"))
      live_names_.insert(callee_name(node["func"]));
    // A bare mention (`f = heappop`) may call it later with unknown arguments.
    if (is_node(node, "Name"))
      live_names_.insert(node["id"].get<std::string>());

    for (const auto &child : node)
      collect_live_names(child);
  }

  /// The tuple element annotation of a call argument, when it is a list of
  /// uniform tuples. Null otherwise.
  nlohmann::json elem_annotation_of(
    const nlohmann::json &arg,
    const std::string &caller_func,
    size_t caller,
    unsigned depth = 0) const
  {
    if (is_node(arg, "List"))
      return tuple_annotation_of_list(arg);

    if (is_node(arg, "Call"))
      return returned_elem_annotation(arg["func"], caller);

    if (!is_node(arg, "Name"))
      return nlohmann::json();

    const nlohmann::json decl = json_utils::find_var_decl(
      arg["id"].get<std::string>(), caller_func, *modules_[caller].read);
    if (decl.is_null())
      return nlohmann::json();

    // A parameter, or a `list[tuple[...]]`-annotated variable, names its
    // element type directly. An earlier round may have written that annotation.
    if (decl.contains("annotation"))
    {
      const nlohmann::json &elem = list_elem_annotation(decl["annotation"]);
      if (is_tuple_annotation(elem))
        return without_locations(elem);
    }

    if (decl.contains("value") && is_node(decl["value"], "List"))
      return decl["value"]["elts"].empty()
               ? stored_elem_annotation(arg["id"].get<std::string>(), caller)
               : tuple_annotation_of_list(decl["value"]);

    if (decl.contains("value") && is_node(decl["value"], "Call"))
      return returned_elem_annotation(decl["value"]["func"], caller);

    // A copy of another name, as a default hoisted out of a signature is.
    if (decl.contains("value") && is_node(decl["value"], "Name") && depth < 8)
      return elem_annotation_of(decl["value"], caller_func, caller, depth + 1);

    return nlohmann::json();
  }

  /// The tuple element annotation of the list a call to @p func returns, when
  /// the callee returns only a list it declares empty and fills by `append`
  /// (#8917). Null otherwise.
  nlohmann::json
  returned_elem_annotation(const nlohmann::json &func, size_t caller) const
  {
    const std::optional<size_t> callee = resolve_callee(func, caller);
    if (!callee)
      return nlohmann::json();
    const nlohmann::json *def = find_function(
      modules_[*callee].read->at("body"), callee_key(func, caller));
    if (def == nullptr)
      return nlohmann::json();

    std::set<std::string> returned;
    collect_returned_names((*def)["body"], returned);
    if (returned.size() != 1)
      return nlohmann::json();
    const std::string &var = *returned.begin();
    const nlohmann::json value = single_value(var, *def);
    return is_node(value, "List") && value["elts"].empty()
             ? stored_elem_annotation(var, *callee)
             : nlohmann::json();
  }

  /// The names the returns of a function body give back, with "" for a
  /// return of anything else. Nested defs and lambdas are not entered.
  static void
  collect_returned_names(const nlohmann::json &node, std::set<std::string> &out)
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        collect_returned_names(elem, out);
      return;
    }
    if (
      !node.is_object() || is_node(node, "FunctionDef") ||
      is_node(node, "Lambda") || is_node(node, "ClassDef"))
      return;
    if (is_node(node, "Return"))
      out.insert(
        is_node(node["value"], "Name") ? node["value"]["id"].get<std::string>()
                                       : "");
    for (const auto &child : node)
      collect_returned_names(child, out);
  }

  /// The tuple annotation of every item stored into the list variable @p var,
  /// declared empty in module @p module. Items arrive through `var.append(x)`
  /// or `f(var, x)` whose callee annotates the list `list[_Elem]` and the item
  /// `_Elem` (`heappush(h, (2, 20))`). Null when there is no such item, items
  /// disagree, or the list may be filled some other way. Every scope of the
  /// module is searched, which only ever forgoes a binding.
  nlohmann::json
  stored_elem_annotation(const std::string &var, size_t module) const
  {
    std::vector<nlohmann::json> items;
    const nlohmann::json &module_ast = *modules_[module].read;
    collect_stored_items(
      module_ast.at("body"), var, module, &module_ast, items);

    if (items.empty())
      return nlohmann::json();
    for (const auto &item : items)
      if (item.is_null() || item != items[0])
        return nlohmann::json();
    return items[0];
  }

  /// Push onto @p items the tuple annotation of each item stored into @p var,
  /// or null for a store this pass cannot type. @p scope is the innermost def
  /// enclosing @p node; a lambda's parameters may shadow it, so none is
  /// tracked inside one.
  void collect_stored_items(
    const nlohmann::json &node,
    const std::string &var,
    size_t module,
    const nlohmann::json *scope,
    std::vector<nlohmann::json> &items) const
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        collect_stored_items(elem, var, module, scope, items);
      return;
    }
    if (!node.is_object())
      return;

    if (is_node(node, "FunctionDef"))
      scope = &node;
    else if (is_node(node, "Lambda"))
      scope = nullptr;

    if (is_untyped_store(node, var))
      items.emplace_back();
    else if (is_node(node, "Call"))
    {
      const std::optional<nlohmann::json> item = stored_item(node, var, module);
      if (item)
        items.push_back(
          is_node(*item, "Tuple") ? tuple_annotation_of(*item, scope)
                                  : nlohmann::json());
    }

    for (const auto &child : node)
      collect_stored_items(child, var, module, scope, items);
  }

  /// The item a call stores into @p var, or none when it stores nothing.
  std::optional<nlohmann::json> stored_item(
    const nlohmann::json &call,
    const std::string &var,
    size_t module) const
  {
    const nlohmann::json &func = call["func"];
    const nlohmann::json &args = call["args"];
    if (is_node(func, "Attribute") && names_var(func["value"], var))
    {
      const std::string &method = func["attr"].get<std::string>();
      if (method == "append" && args.size() == 1)
        return args[0];
      if (method == "extend" || method == "insert" || method == "append")
        return nlohmann::json();
      return std::nullopt;
    }

    for (size_t i = 0; i < args.size(); ++i)
      if (names_var(args[i], var))
        return item_param_arg(call, i, module);
    return std::nullopt;
  }

  /// The argument a call passes for the `_Elem` item parameter of a callee
  /// whose parameter @p list_pos is `list[_Elem]`. None for any other callee.
  std::optional<nlohmann::json> item_param_arg(
    const nlohmann::json &call,
    size_t list_pos,
    size_t caller) const
  {
    const std::optional<size_t> callee = resolve_callee(call["func"], caller);
    if (!callee)
      return std::nullopt;

    const nlohmann::json &body = modules_[*callee].read->at("body");
    const nlohmann::json &params =
      find_function(body, callee_key(call["func"], caller))
        ->at("args")
        .at("args");
    if (list_pos >= params.size())
      return std::nullopt;

    const nlohmann::json placeholder = list_elem_annotation(
      params[list_pos].value("annotation", nlohmann::json()));
    if (!names_alias(body, placeholder) && !is_tuple_annotation(placeholder))
      return std::nullopt;

    for (size_t i = 0; i < params.size() && i < call["args"].size(); ++i)
      if (
        same_type(params[i].value("annotation", nlohmann::json()), placeholder))
        return call["args"][i];
    return std::nullopt;
  }

  static bool names_var(const nlohmann::json &node, const std::string &var)
  {
    return is_node(node, "Name") && node["id"] == var;
  }

  /// True for `var += ...`, `var[i] = ...` and a rebinding of @p var to
  /// anything but `[]`, which may store items this pass does not see.
  static bool
  is_untyped_store(const nlohmann::json &node, const std::string &var)
  {
    if (is_node(node, "AugAssign"))
      return names_var(node["target"], var);

    nlohmann::json targets;
    if (is_node(node, "Assign"))
      targets = node["targets"];
    else if (is_node(node, "AnnAssign"))
      targets = nlohmann::json::array({node["target"]});
    else
      return false;

    const nlohmann::json &value = node.value("value", nlohmann::json());
    const bool empty_list = is_node(value, "List") && value["elts"].empty();
    for (const auto &target : targets)
      if (
        (is_node(target, "Subscript") && names_var(target["value"], var)) ||
        (names_var(target, var) && !empty_list))
        return true;
    return false;
  }

  void visit_call(
    const nlohmann::json &call,
    const std::string &caller_func,
    size_t caller,
    bindings &bound) const
  {
    const std::optional<size_t> callee = resolve_callee(call["func"], caller);
    if (!callee)
      return;

    const std::string name = callee_key(call["func"], caller);
    const nlohmann::json &params =
      find_function(modules_[*callee].read->at("body"), name)
        ->at("args")
        .at("args");

    for (size_t i = 0; i < params.size() && i < call["args"].size(); ++i)
    {
      // An unannotated parameter is bound only when every call site passes a
      // list of tuples, so it is retyped exactly as a bare `list` would be.
      const nlohmann::json annotation =
        params[i].value("annotation", nlohmann::json());
      if (!annotation.is_null() && !is_list_annotation(annotation))
        continue;

      const nlohmann::json elem =
        elem_annotation_of(call["args"][i], caller_func, caller);
      std::optional<nlohmann::json> inferred;
      if (!elem.is_null())
        inferred = elem;

      auto [entry, inserted] =
        bound.emplace(param_key{*callee, name, i}, inferred);
      if (!inserted && entry->second != inferred)
        entry->second = std::nullopt; // call sites disagree
    }
  }

  /// Walk every expression, tracking the enclosing function so that a Name
  /// argument resolves against it. Class bodies are skipped: methods are not
  /// retyped by this pass.
  void visit(
    const nlohmann::json &node,
    const std::string &func,
    size_t module,
    bindings &bound) const
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        visit(elem, func, module, bound);
      return;
    }
    if (!node.is_object() || is_node(node, "ClassDef"))
      return;

    if (is_node(node, "FunctionDef"))
    {
      const std::string &name = node["name"].get<std::string>();
      if (live_names_.contains(name))
        visit(
          node["body"],
          func.empty() ? name : func + "@F@" + name,
          module,
          bound);
      return;
    }

    if (is_node(node, "Call"))
      visit_call(node, func, module, bound);

    for (const auto &child : node)
      visit(child, func, module, bound);
  }

  bool apply(const bindings &bound) const
  {
    bool changed = false;
    for (const auto &[key, elem] : bound)
    {
      const auto &[module, func, param] = key;
      if (!elem || modules_[module].write == nullptr)
        continue;

      nlohmann::json &body = modules_[module].write->at("body");
      nlohmann::json &def = *find_function(body, func);
      nlohmann::json &arg = def["args"]["args"][param];
      nlohmann::json &annotation = arg["annotation"];

      // Write once. A binding is only produced in the round where every call
      // site of the parameter is typable, and each site's type then comes from
      // a literal or from an annotation this pass has already fixed, so it can
      // never improve later. Refusing to rewrite an element type that is
      // already a tuple makes each changing round strictly reduce the number of
      // non-tuple list parameters, which is what bounds the loop below.
      if (is_tuple_annotation(list_elem_annotation(annotation)))
        continue;

      const nlohmann::json &placeholder = list_elem_annotation(annotation);
      if (names_alias(body, placeholder))
        retype_placeholder(def, placeholder, *elem);

      annotation =
        list_annotation_of(*elem, annotation.is_null() ? arg : annotation);
      changed = true;
    }
    return changed;
  }
};

std::string literal_scalar_type(const nlohmann::json &node);

/// int or float for +, -, *, /, // or % over int and float operands
/// literal_scalar_type types, the way Python does, or "".
std::string arithmetic_type(const nlohmann::json &node)
{
  static const std::set<std::string> arithmetic = {
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod"};
  const std::string op = node["op"]["_type"];
  const std::string lhs = literal_scalar_type(node["left"]);
  const std::string rhs = literal_scalar_type(node["right"]);
  const auto numeric = [](const std::string &t) {
    return t == "int" || t == "float";
  };
  if (!arithmetic.contains(op) || !numeric(lhs) || !numeric(rhs))
    return "";
  return op == "Div" || lhs == "float" || rhs == "float" ? "float" : "int";
}

/// Python type name of a scalar argument that this pass can type without a
/// symbol table: a literal, a nondet_<T>() call, plain or module-qualified, or
/// arithmetic over operands it can type.
std::string literal_scalar_type(const nlohmann::json &node)
{
  if (is_node(node, "Constant") && node["value"].is_boolean())
    return "bool";

  if (
    is_node(node, "UnaryOp") &&
    (is_node(node["op"], "USub") || is_node(node["op"], "UAdd")))
  {
    const std::string type = literal_scalar_type(node["operand"]);
    return type == "int" || type == "float" ? type : "";
  }

  if (is_node(node, "BinOp"))
    return arithmetic_type(node);

  if (is_node(node, "Call") && node["args"].empty() && node["keywords"].empty())
  {
    static const std::map<std::string, std::string> nondet = {
      {"nondet_int", "int"},
      {"nondet_float", "float"},
      {"nondet_bool", "bool"},
      {"nondet_str", "str"}};
    const auto it = nondet.find(callee_name(node["func"]));
    return it == nondet.end() ? "" : it->second;
  }

  return constant_type_name(node);
}

/// The `name = ...` or `name: T = ...` statement under @p node, in whatever
/// block it sits.
const nlohmann::json *
plain_assignment(const nlohmann::json &node, const std::string &name)
{
  if (json_utils::plain_assigned_value(node, name))
    return &node;
  if (node.is_structured())
    for (const auto &child : node)
      if (const nlohmann::json *stmt = plain_assignment(child, name))
        return stmt;
  return nullptr;
}

bool has_star_import(const nlohmann::json &body)
{
  for (const auto &stmt : body)
    if (is_node(stmt, "ImportFrom"))
      for (const auto &alias : stmt["names"])
        if (alias["name"] == "*")
          return true;
  return false;
}

/// Types the unannotated parameters of functions in imported modules from
/// their call sites. Each module is annotated on its own and sees only its own
/// calls, so `lib.f(2.5)` left `f`'s parameter as Any and the value was
/// reinterpreted as a pointer (GitHub #8501). A parameter is annotated only
/// when every call site passes the same type, and specialised when the sites
/// pass two; any site this pass cannot type, or any use of the function's name
/// other than as a callee, leaves it alone.
class scalar_propagator : call_resolver
{
public:
  explicit scalar_propagator(
    const std::vector<python_param_annotations::module_ast> &modules)
    : call_resolver(modules)
  {
    resolves_classes_ = true;
    resolves_def_aliases_ = true;
    for (const auto &module : modules_)
      collect_base_names(module.read->at("body"));
  }

  /// A parameter annotated in one round types the calls its function passes
  /// it to in the next (#10431). Each round annotates a parameter or points
  /// the calls of one at copies that annotate it, so fewer calls pass an
  /// unannotated parameter and the rounds end.
  void run()
  {
    do
    {
      bound_.clear();
      poisoned_.clear();
      calls_.clear();
      index_imports();
      for (size_t module = 0; module < modules_.size(); ++module)
        visit(modules_[module].read->at("body"), module, nullptr, false);
    } while (apply());
  }

private:
  /// Names some class derives from. A call to the subclass can reach the
  /// base's `__init__` without being a call to the base.
  std::set<std::string> base_names_;

  void collect_base_names(const nlohmann::json &node)
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        collect_base_names(elem);
      return;
    }
    if (!node.is_object())
      return;
    if (is_node(node, "ClassDef"))
      for (const auto &base : node["bases"])
        base_names_.insert(callee_name(base));
    for (const auto &child : node)
      collect_base_names(child);
  }

  /// The function a call to @p name reaches, or for a class its `__init__`.
  template <typename Json>
  static Json *callee_def(Json &body, const std::string &name)
  {
    Json *def = find_function(body, name);
    return def ? def : find_init(body, name);
  }

  /// What a call reaches. \p key is the function or class name, or
  /// `Class.method`; \p skipped counts the leading `self` parameters.
  struct call_target
  {
    size_t module;
    std::string key;
    const nlohmann::json *def;
    size_t skipped;
    bool constructor;
  };

  struct instance
  {
    const nlohmann::json *ctor;
    size_t module;
  };

  /// The `Cls(...)` a method receiver is: the call itself, or a name one module
  /// binds once, at top level, to it that the caller is or imports.
  std::optional<instance>
  resolve_instance(const nlohmann::json &receiver, size_t caller) const
  {
    if (is_node(receiver, "Call"))
      return instance{&receiver, caller};
    if (!is_node(receiver, "Name"))
      return std::nullopt;
    const std::string id = receiver["id"];
    std::optional<instance> found;
    for (size_t i = 0; i < modules_.size(); ++i)
    {
      const nlohmann::json &ast = *modules_[i].read;
      const nlohmann::json *value = json_utils::top_level_value(ast, id);
      if (
        !value || !is_node(*value, "Call") ||
        json_utils::count_name_bindings(ast, id) != 1)
        continue;
      if (found)
        return std::nullopt;
      found = instance{value, i};
    }
    const nlohmann::json &caller_ast = *modules_[caller].read;
    if (
      found && found->module != caller &&
      (!imports_name(caller_ast, id) ||
       json_utils::count_name_bindings(caller_ast, id) != 1))
      return std::nullopt;
    return found;
  }

  static const nlohmann::json *find_method(
    const nlohmann::json &body,
    const std::string &cls,
    const std::string &method)
  {
    for (const auto &elem : body)
      if (is_node(elem, "ClassDef") && elem["name"] == cls)
        return elem["decorator_list"].empty() &&
                   json_utils::count_name_bindings(elem["body"], method) == 1
                 ? find_function(elem["body"], method)
                 : nullptr;
    return nullptr;
  }

  std::optional<call_target>
  resolve_method(const nlohmann::json &func, size_t caller) const
  {
    if (!is_node(func, "Attribute"))
      return std::nullopt;
    const std::optional<instance> receiver =
      resolve_instance(func["value"], caller);
    if (!receiver || !is_node((*receiver->ctor)["func"], "Name"))
      return std::nullopt;
    const nlohmann::json &ctor_func = (*receiver->ctor)["func"];
    const std::string cls = callee_key(ctor_func, receiver->module);
    const std::optional<size_t> cls_module =
      resolve_callee(ctor_func, receiver->module);
    if (
      !cls_module ||
      json_utils::count_name_bindings(*modules_[*cls_module].read, cls) != 1)
      return std::nullopt;
    const std::string method = func["attr"];
    const nlohmann::json *def =
      find_method(modules_[*cls_module].read->at("body"), cls, method);
    if (!def)
      return std::nullopt;
    return call_target{*cls_module, cls + "." + method, def, 1, false};
  }

  /// Null when the callee is unknown, or a bare name the caller also binds
  /// otherwise (`from lib import f` beside its own `def f`).
  std::optional<call_target>
  resolve_target(const nlohmann::json &func, size_t caller) const
  {
    if (std::optional<call_target> method = resolve_method(func, caller))
      return method;
    const std::optional<size_t> callee = resolve_callee(func, caller);
    if (
      !callee || (is_node(func, "Name") && !import_of(func["id"], caller) &&
                  json_utils::count_name_bindings(
                    *modules_[caller].read, func["id"].get<std::string>()) > 1))
      return std::nullopt;
    const std::string name = def_named(*callee, callee_key(func, caller));
    const nlohmann::json &body = modules_[*callee].read->at("body");
    const bool plain = find_function(body, name) != nullptr;
    return call_target{
      *callee, name, callee_def(body, name), plain ? 0u : 1u, !plain};
  }

  static std::string key_owner(const std::string &key)
  {
    return key.substr(0, key.find('.'));
  }

  static std::string key_member(const std::string &key)
  {
    const size_t dot = key.find('.');
    return dot == std::string::npos ? key : key.substr(dot + 1);
  }

  /// The def a binding key names: a function, a class's `__init__` or a method.
  static nlohmann::json *key_def(nlohmann::json &body, const std::string &key)
  {
    if (key_owner(key) == key)
      return callee_def(body, key);
    for (auto &elem : body)
      if (is_node(elem, "ClassDef") && elem["name"] == key_owner(key))
        return find_function(elem["body"], key_member(key));
    return nullptr;
  }

  struct site
  {
    const nlohmann::json *call;
    size_t caller;
    std::string type;
  };
  struct binding
  {
    std::optional<std::string> type;
    bool from_other_module;
    std::set<std::string> kinds;
    std::vector<site> sites;
  };
  std::map<param_key, binding> bound_;
  std::set<std::string> poisoned_;
  /// The calls of each function (module, name) that bind by position.
  std::map<std::pair<size_t, std::string>, size_t> calls_;

  /// A Name argument is typed only when it is a parameter of @p scope, by the
  /// annotation element_type_name reads (#10431), or when its module binds it
  /// exactly once, by a plain assignment, to a value literal_scalar_type can
  /// type or with an annotation naming its type. A name whose type depends on
  /// the path, as `s = a if c else 1` gives, is left to the converter.
  std::string name_type(
    const nlohmann::json &name,
    size_t module,
    const nlohmann::json *scope) const
  {
    const std::string id = name["id"];
    if (scope && json_utils::count_name_bindings((*scope)["args"], id))
      return element_type_name(name, scope);
    const nlohmann::json &ast = *modules_[module].read;
    if (
      has_star_import(ast["body"]) ||
      json_utils::count_name_bindings(ast, id) != 1 ||
      dynamic_type_detail::scope_assigns_divergent_literal_types(
        id, ast["body"]))
      return "";
    const nlohmann::json *stmt = plain_assignment(ast, id);
    if (!stmt)
      return "";
    const std::string annotated =
      annotated_type_name(stmt->value("annotation", nlohmann::json()));
    return annotated.empty()
             ? literal_scalar_type(*json_utils::plain_assigned_value(*stmt, id))
             : annotated;
  }

  std::string arg_type(
    const nlohmann::json &arg,
    size_t module,
    const nlohmann::json *scope) const
  {
    return is_node(arg, "Name") ? name_type(arg, module, scope)
                                : literal_scalar_type(arg);
  }

  void bind(const param_key &key, const site &at, bool other_module)
  {
    const std::string &type = at.type;
    std::optional<std::string> inferred;
    if (!type.empty())
      inferred = type;
    auto [entry, inserted] =
      bound_.emplace(key, binding{inferred, other_module, {}, {}});
    if (!type.empty())
      entry->second.kinds.insert(type);
    entry->second.sites.push_back(at);
    if (inserted)
      return;
    if (entry->second.type != inferred)
      entry->second.type = std::nullopt;
    entry->second.from_other_module |= other_module;
  }

  static bool
  binds_by_position_only(const nlohmann::json &call, const nlohmann::json &def)
  {
    if (!call["keywords"].empty() || !def["decorator_list"].empty())
      return false;
    if (!def["args"]["posonlyargs"].empty())
      return false;
    for (const auto &arg : call["args"])
      if (is_node(arg, "Starred"))
        return false;
    return true;
  }

  /// A None passed to parameter @p i whose default is None does not disagree
  /// with the other call sites: the converter tracks the None of a `T = None`
  /// parameter (#9263).
  static bool passes_none_default(
    const nlohmann::json &arg,
    const nlohmann::json &defaults,
    size_t i,
    size_t required)
  {
    return i >= required && is_none_constant(arg) &&
           is_none_constant(defaults[i - required]);
  }

  /// Whether @p func names an import whose module only binds it where this pass
  /// types no def, as under an `if`: no def of that name elsewhere is called.
  bool reaches_untyped_def(const nlohmann::json &func, size_t caller) const
  {
    const std::optional<imported_name> import =
      is_node(func, "Name") ? import_of(func["id"], caller) : std::nullopt;
    for (size_t i = 0; import && i < modules_.size(); ++i)
      if (modules_[i].name == import->module)
        return !defines(i, import->name) &&
               !imports_[i].contains(import->name) &&
               !has_star_import(modules_[i].read->at("body")) &&
               json_utils::count_name_bindings(*modules_[i].read, import->name);
    return false;
  }

  /// @p scope is the function or lambda the call is made in, or null.
  void visit_call(
    const nlohmann::json &call,
    size_t caller,
    const nlohmann::json *scope)
  {
    const std::string name = callee_key(call["func"], caller);
    const std::optional<call_target> target =
      resolve_target(call["func"], caller);
    if (!target)
    {
      if (!reaches_untyped_def(call["func"], caller))
        poison(name);
      return;
    }
    if (modules_[target->module].name.empty() || !target->def)
      return;

    const nlohmann::json *def = target->def;
    const size_t skipped = target->skipped;
    if (
      !binds_by_position_only(call, *def) ||
      (target->constructor && base_names_.contains(name)))
    {
      poison(name);
      return;
    }

    const nlohmann::json &params = (*def)["args"]["args"];
    const size_t required = params.size() - (*def)["args"]["defaults"].size();
    if (call["args"].size() + skipped < required)
    {
      poison(name);
      return;
    }
    ++calls_[{target->module, target->key}];
    // A parameter the call leaves out takes its default, typed in the
    // callee's module (#8968).
    const nlohmann::json &defaults = (*def)["args"]["defaults"];
    for (size_t i = skipped; i < params.size(); ++i)
    {
      if (
        params[i].contains("annotation") && !params[i]["annotation"].is_null())
        continue;
      const bool passed = i - skipped < call["args"].size();
      const nlohmann::json &arg =
        passed ? call["args"][i - skipped] : defaults[i - required];
      if (passes_none_default(arg, defaults, i, required))
        continue;
      bind(
        param_key{target->module, target->key, i},
        {&call,
         caller,
         passed ? arg_type(arg, caller, scope)
                : arg_type(arg, target->module, nullptr)},
        target->module != caller);
    }
  }

  /// The function name @p node may carry outside callee position: a Name or
  /// Attribute value.
  static std::string escaped_name(const nlohmann::json &node)
  {
    if (is_node(node, "Name") || is_node(node, "Attribute"))
      return callee_name(node);
    return "";
  }

  /// Poison @p name and the def it names in any module, as `k` after
  /// `name = k`.
  void poison_def(const std::string &name)
  {
    poisoned_.insert(name);
    for (size_t module = 0; module < modules_.size(); ++module)
      poisoned_.insert(def_named(module, name));
  }

  /// Poison @p name and every function some module imports as @p name, whose
  /// calls through that alias this pass may not see.
  void poison(const std::string &name)
  {
    if (name.empty())
      return;
    poison_def(name);
    for (const auto &module : modules_)
      for (const auto &stmt : module.read->at("body"))
        if (is_node(stmt, "ImportFrom"))
          for (const auto &alias : stmt["names"])
            if (alias["asname"] == name)
              poison_def(alias["name"].get<std::string>());
  }

  /// Whether @p node is the `f = k` def_named reads `f` through. It passes `k`
  /// on to the calls of `f` alone, which reach `k`.
  bool binds_def_alias(const nlohmann::json &node, size_t module) const
  {
    const bool assign = is_node(node, "Assign") && node["targets"].size() == 1;
    if (!assign && !is_node(node, "AnnAssign"))
      return false;
    const nlohmann::json &target = assign ? node["targets"][0] : node["target"];
    if (!is_node(target, "Name"))
      return false;
    const std::string name = target["id"];
    return json_utils::top_level_value(*modules_[module].read, name) ==
             &node["value"] &&
           def_named(module, name) != name;
  }

  static bool opens_scope(const nlohmann::json &node)
  {
    return is_node(node, "FunctionDef") || is_node(node, "AsyncFunctionDef") ||
           is_node(node, "Lambda");
  }

  /// Walk every node, class and function bodies included. A Name or Attribute
  /// outside callee position may carry the function anywhere, so its name is
  /// poisoned, unless it only names a type in an annotation.
  void visit(
    const nlohmann::json &node,
    size_t module,
    const nlohmann::json *scope,
    bool is_callee,
    bool in_annotation = false)
  {
    if (node.is_array())
    {
      for (const auto &elem : node)
        visit(elem, module, scope, false, in_annotation);
      return;
    }
    if (!node.is_object() || binds_def_alias(node, module))
      return;

    if (!is_callee && !in_annotation)
      poison(escaped_name(node));

    const bool is_call = is_node(node, "Call");
    if (is_call)
      visit_call(node, module, scope);

    const nlohmann::json *inner = opens_scope(node) ? &node : scope;
    for (auto it = node.begin(); it != node.end(); ++it)
      visit(
        it.value(),
        module,
        inner,
        is_call && it.key() == "func",
        in_annotation || it.key() == "annotation" || it.key() == "returns");
  }

  /// Whether @p node reads @p name only as `isinstance(name, ...)`, which
  /// symex answers from the type the value had before its cast to `void *`,
  /// or, when @p may_return, as `return name`, which hands the caller the
  /// value it passed.
  static bool read_only_opaquely(
    const nlohmann::json &node,
    const std::string &name,
    bool may_return)
  {
    if (node.is_array())
      return std::all_of(node.begin(), node.end(), [&](const auto &elem) {
        return read_only_opaquely(elem, name, may_return);
      });
    if (!node.is_object())
      return true;
    if (is_node(node, "Name"))
      return node["id"] != name;
    if (
      may_return && is_node(node, "Return") && is_node(node["value"], "Name") &&
      node["value"]["id"] == name)
      return true;
    const bool tests_name =
      is_node(node, "Call") && callee_name(node["func"]) == "isinstance" &&
      node["args"].size() == 2 && is_node(node["args"][0], "Name") &&
      node["args"][0]["id"] == name;
    if (tests_name)
      return read_only_opaquely(node["args"][1], name, may_return);
    return std::all_of(node.begin(), node.end(), [&](const auto &child) {
      return read_only_opaquely(child, name, may_return);
    });
  }

  /// A parameter passed values of different types stays untyped and is read
  /// through `void *`, which truncates a float and makes a str operation
  /// dereference an int as a pointer (#9284).
  static void refuse_mixed_kinds(
    const std::string &function,
    const nlohmann::json &def,
    const std::string &param,
    const std::set<std::string> &kinds)
  {
    const bool has_float = kinds.contains("float");
    if (
      kinds.size() < 2 || (!has_float && !kinds.contains("str")) ||
      read_only_opaquely(def["body"], param, !has_float))
      return;
    std::string spelled;
    for (const std::string &kind : kinds)
      spelled += (spelled.empty() ? "" : ", ") + kind;
    throw std::runtime_error(
      "unsupported: parameter '" + param + "' of imported '" + function +
      "' is passed values of different types (" + spelled + ")");
  }

  static void annotate(nlohmann::json &arg, const std::string &type)
  {
    nlohmann::json annotation{{"_type", "Name"}, {"id", type}};
    json_utils::copy_location(arg, annotation);
    arg["annotation"] = annotation;
  }

  static bool reads_name(const nlohmann::json &node, const std::string &name)
  {
    if (is_node(node, "Name") && node["id"] == name)
      return true;
    return node.is_structured() &&
           std::any_of(node.begin(), node.end(), [&](const auto &child) {
             return reads_name(child, name);
           });
  }

  /// Import @p copies beside the `from ... import name` of @p module.
  void import_copies(
    size_t module,
    const std::string &name,
    const std::map<std::string, std::string> &copies) const
  {
    for (auto &stmt : modules_[module].write->at("body"))
    {
      if (!is_node(stmt, "ImportFrom"))
        continue;
      nlohmann::json &aliases = stmt["names"];
      const auto it =
        std::find_if(aliases.begin(), aliases.end(), [&](const auto &alias) {
          return alias["name"] == name && alias["asname"].is_null();
        });
      if (it == aliases.end())
        continue;
      const nlohmann::json original = *it;
      for (const auto &[kind, copy] : copies)
      {
        nlohmann::json alias = original;
        alias["name"] = copy;
        aliases.push_back(std::move(alias));
      }
      return;
    }
  }

  /// Whether @p node, an AnnAssign, annotates the variable it assigns
  /// @p call to with the class @p call constructs.
  static bool
  annotates_instance(const nlohmann::json &node, const nlohmann::json &call)
  {
    return &node["value"] == &call &&
           callee_name(node["annotation"]) == callee_name(call["func"]);
  }

  /// Point each call in @p node that @p copies maps at its copy, and the
  /// annotation naming the class such a call constructs at the copy.
  static void redirect(
    nlohmann::json &node,
    const std::map<const nlohmann::json *, std::string> &copies)
  {
    if (!node.is_structured())
      return;
    if (const auto it = copies.find(&node); it != copies.end())
      node["func"][is_node(node["func"], "Name") ? "id" : "attr"] = it->second;
    else if (is_node(node, "AnnAssign"))
    {
      const auto call = copies.find(&node["value"]);
      if (call != copies.end() && annotates_instance(node, *call->first))
        node["annotation"]
            [is_node(node["annotation"], "Name") ? "id" : "attr"] =
              call->second;
    }
    for (auto &child : node)
      redirect(child, copies);
  }

  /// Whether the variable @p node may assign the instance @p call makes to is
  /// bound once in @p module: one variable cannot hold two copies of a class.
  static bool holds_one_instance(
    const nlohmann::json &node,
    const nlohmann::json &module,
    const nlohmann::json &call)
  {
    if (!node.is_structured())
      return true;
    if (is_node(node, "AnnAssign") && annotates_instance(node, call))
      return is_node(node["target"], "Name") &&
             json_utils::count_name_bindings(module, node["target"]["id"]) == 1;
    return std::all_of(node.begin(), node.end(), [&](const auto &child) {
      return holds_one_instance(child, module, call);
    });
  }

  /// Whether each call of @p entry can be pointed at its type's copy in
  /// @p names: a call this pass typed, to a copy @p module does not define yet,
  /// that is a bare name made in @p module or in one that imports its @p name
  /// by name, or `m.name` with `m` a module name, which the resolver has
  /// already tied to @p module.
  bool redirectable(
    const binding &entry,
    size_t module,
    const std::string &name,
    const std::map<std::string, std::string> &names) const
  {
    const nlohmann::json &body = modules_[module].read->at("body");
    const nlohmann::json bare_name{{"_type", "Name"}, {"id", name}};
    return std::all_of(
      entry.sites.begin(), entry.sites.end(), [&](const site &at) {
        const nlohmann::json &func = (*at.call)["func"];
        const bool by_name = is_node(func, "Name") &&
                             (at.caller == module ||
                              (imports_name(*modules_[at.caller].read, name) &&
                               resolve_callee(bare_name, at.caller) == module));
        const bool by_module =
          is_node(func, "Attribute") && is_node(func["value"], "Name");
        const nlohmann::json &caller = *modules_[at.caller].read;
        return !at.type.empty() && (by_name || by_module) &&
               modules_[at.caller].write &&
               !json_utils::count_name_bindings(body, names.at(at.type)) &&
               holds_one_instance(caller, caller, *at.call);
      });
  }

  /// Copy the function @p key names once per type its parameter is passed,
  /// and point each call at the copy for its argument's type, as the
  /// annotator does for the calls a module makes to its own functions
  /// (#10431). Nothing changes unless every call is redirectable, the
  /// function does not name itself, and @p entry is its only parameter whose
  /// calls disagree.
  bool specialise(const param_key &key, const binding &entry) const
  {
    const auto &[module, name, param] = key;
    nlohmann::json &body = modules_[module].write->at("body");
    // A class is copied whole, with the parameter of its `__init__` annotated.
    const nlohmann::json *def = find_function(body, name);
    const bool is_class = !def && find_init(body, name);
    if (is_class)
      def = &*std::find_if(body.begin(), body.end(), [&](const auto &elem) {
        return is_node(elem, "ClassDef") && elem["name"] == name;
      });
    const auto disagrees = [&](const auto &other) {
      return std::get<0>(other.first) == module &&
             std::get<1>(other.first) == name && !other.second.type;
    };
    std::map<std::string, std::string> names;
    for (const std::string &kind : entry.kinds)
      names[kind] = name + "__esbmc_poly_" + kind;
    if (
      !def || names.size() < 2 || poisoned_.contains(name) ||
      entry.sites.size() != calls_.at({module, name}) ||
      reads_name((*def)["body"], name) ||
      std::count_if(bound_.begin(), bound_.end(), disagrees) != 1 ||
      !redirectable(entry, module, name, names))
      return false;

    std::map<size_t, std::map<const nlohmann::json *, std::string>> copies;
    for (const site &at : entry.sites)
      copies[at.caller][at.call] = names[at.type];
    for (const auto &[caller, calls] : copies)
    {
      redirect(*modules_[caller].write, calls);
      if (caller != module)
        import_copies(caller, name, names);
    }
    const ptrdiff_t at = def - &body[0];
    for (auto it = names.rbegin(); it != names.rend(); ++it)
    {
      nlohmann::json copy = body[at];
      copy["name"] = it->second;
      nlohmann::json &args =
        is_class ? (*find_function(copy["body"], "__init__"))["args"]["args"]
                 : copy["args"]["args"];
      annotate(args[param], it->first);
      body.insert(body.begin() + at + 1, std::move(copy));
    }
    return true;
  }

  /// Whether the ASTs changed: a parameter was annotated or a function
  /// specialised.
  bool apply() const
  {
    bool annotated = false;
    for (const auto &[key, entry] : bound_)
    {
      const auto &[module, key_name, param] = key;
      // A function its module binds again (a second def in an `if`) is not
      // the one find_function returns.
      if (
        !entry.from_other_module ||
        json_utils::count_name_bindings(
          *modules_[module].read, key_owner(key_name)) != 1)
        continue;

      nlohmann::json &def =
        *key_def(modules_[module].write->at("body"), key_name);
      nlohmann::json &arg = def["args"]["args"][param];
      // A use of the name outside a call only adds call sites, so the kinds
      // already seen still disagree (#9828).
      if (!entry.type)
      {
        // One copy per round: the next round sees the calls it redirected.
        if (specialise(key, entry))
          return true;
        refuse_mixed_kinds(key_name, def, arg["arg"], entry.kinds);
        continue;
      }
      if (poisoned_.contains(key_member(key_name)))
        continue;
      annotate(arg, *entry.type);
      annotated = true;
    }
    return annotated;
  }
};
} // namespace

namespace python_param_annotations
{
void propagate_tuple_list_params(const std::vector<module_ast> &modules)
{
  const propagator pass(modules);

  // Iterate: an argument may itself be a parameter of the enclosing function,
  // whose annotation is only corrected once its own callers have been seen
  // (`heapify(heap)` -> `_siftup(heap, pos)`). Every changing round retypes at
  // least one list parameter to a tuple and never back (see apply()), so the
  // number of list parameters bounds the rounds and the loop terminates. A
  // fixed cap would instead leave a deep enough call chain mis-typed, i.e.
  // silently unsound.
  while (pass.run())
    ;
}

void propagate_scalar_params(const std::vector<module_ast> &modules)
{
  scalar_propagator(modules).run();
}
} // namespace python_param_annotations
