// Out-of-class member definitions for `python_annotation<Json>` that
// implement class-inheritance reasoning and per-class function
// specialisation:
//
//   - are_all_user_classes
//   - are_specializable_types
//   - is_specialization_pending
//   - build_specialized_function_name
//   - resolve_name_assigned_class
//   - rewrite_specialized_calls
//   - retype_builtin_copy
//   - apply_pending_specializations
//   - get_class_ancestors
//   - find_common_ancestor
//
// This file is `#include`d from python_annotation.h after the class
// definition. Bodies are verbatim from the previous in-class
// definitions; only the `template <class Json>` line and the
// `python_annotation<Json>::` qualifier are new. No semantic change.

#pragma once

template <class Json>
bool python_annotation<Json>::are_all_user_classes(
  const std::vector<std::string> &types) const
{
  if (types.empty())
    return false;

  for (const auto &type_name : types)
  {
    if (type_name.empty() || !json_utils::is_class(type_name, ast_))
      return false;
  }

  return true;
}

// Whether a parameter annotated `type` may be retyped from its call sites: a
// bare container, whose element type they give, or a class the program
// subclasses. Python does not enforce annotations, so `def run(a: A)` called
// with a B must run B's overrides (#10304).
template <class Json>
bool python_annotation<Json>::is_refinable_annotation(
  const std::string &type) const
{
  if (type == "list" || type == "dict" || type == "set")
    return true;
  if (!json_utils::is_class(type, ast_))
    return false;
  for (const Json &stmt : ast_["body"])
    if (
      stmt.value("_type", std::string()) == "ClassDef" &&
      stmt.contains("bases"))
      for (const Json &base : stmt["bases"])
        if (base.value("id", std::string()) == type)
          return true;
  return false;
}

/// Marks each parameter of a module class's method annotated with a class
/// the program subclasses, so that what every kind of call passes it is
/// weighed together (#13679).
template <class Json>
void python_annotation<Json>::mark_base_annotated_params()
{
  for (Json &cls : ast_["body"])
  {
    if (cls.value("_type", "") != "ClassDef")
      continue;
    for (Json &method : cls["body"])
    {
      if (method.value("_type", "") != "FunctionDef")
        continue;
      for (Json &param : method["args"]["args"])
      {
        const Json annotation = param.value("annotation", Json());
        const std::string type =
          annotation.is_object() ? annotation.value("id", std::string()) : "";
        if (
          !type.empty() && is_refinable_annotation(type) &&
          json_utils::is_class(type, ast_))
        {
          param["_annotated_base"] = type;
          has_base_annotated_params_ = true;
        }
      }
    }
  }
}

/// Records the type @p arg passes to a parameter mark_base_annotated_params
/// marked, for retype_noted_base_params.
template <class Json>
void python_annotation<Json>::note_base_annotated_arg(
  Json &param,
  const Json &arg)
{
  if (!param.contains("_annotated_base"))
    return;
  const Json &scope =
    current_func != nullptr ? (*current_func)["body"] : ast_["body"];
  base_annotated_args_[&param].insert(
    is_dynamically_typed_name(arg, scope) ? "" : get_argument_type(arg));
}

/// Retypes @p param, annotated with a module class, to the subclass its
/// calls pass (@p types) when that subclass overrides one of the class's
/// methods: annotations are not enforced, so a method call through the
/// parameter must run the override (#13679). A parameter holds one class,
/// so such a subclass passed alongside another type is refused. Returns
/// whether it retyped @p param.
template <class Json>
bool python_annotation<Json>::retype_base_annotated_param(
  Json &param,
  std::set<std::string> types)
{
  const Json annotation = param.value("annotation", Json());
  const std::string declared =
    annotation.is_object() ? annotation.value("id", std::string()) : "";
  const std::string base = param.value("_annotated_base", declared);
  types.erase("NoneType");
  if (base.empty() || types.contains(""))
    return false;
  for (const std::string &type : types)
  {
    const std::vector<std::string> ancestors = get_class_ancestors(type);
    const std::string method =
      json_utils::overridden_method(ast_["body"], type, base);
    if (
      method.empty() ||
      std::find(ancestors.begin(), ancestors.end(), base) == ancestors.end())
      continue;
    if (types.size() > 1)
      throw std::runtime_error(
        "unsupported: parameter '" + param["arg"].template get<std::string>() +
        "' annotated '" + base + "' is passed a '" + type +
        "', which overrides '" + method +
        "', and another type; a method call through the parameter would run "
        "one class's method for both");
    if (declared == type)
      return false;
    param["_annotated_base"] = base;
    add_parameter_annotation(param, type);
    return true;
  }
  return false;
}

/// Retypes @p param from the types the calls of kind @p calls pass it
/// (@p types, replacing what they passed before) together with what the
/// other kinds pass it: a constructor, a method call on a temporary, on a
/// named receiver or on `self`. A parameter that is not marked is retyped
/// from @p types alone.
template <class Json>
bool python_annotation<Json>::retype_from_calls(
  Json &param,
  const std::string &calls,
  const std::set<std::string> &types)
{
  if (!param.contains("_annotated_base"))
    return retype_base_annotated_param(param, types);
  auto &by_kind = base_param_calls_[&param];
  by_kind[calls] = types;
  std::set<std::string> all;
  for (const auto &kind : by_kind)
    all.insert(kind.second.begin(), kind.second.end());
  return retype_base_annotated_param(param, all);
}

/// Retypes each parameter note_base_annotated_arg recorded from calls of
/// kind @p calls.
template <class Json>
void python_annotation<Json>::retype_noted_base_params(const std::string &calls)
{
  for (const auto &[param, types] : base_annotated_args_)
    retype_from_calls(*param, calls, types);
  base_annotated_args_.clear();
}

/// Records in @p seen the class each argument of `self.m(args)` call @p call,
/// made in method @p caller of class @p cls, passes to a marked parameter of
/// each method the call can run: m as @p cls finds it, or an override of m in
/// a subclass of @p cls.
template <class Json>
void python_annotation<Json>::note_self_call_base_args(
  const std::string &cls,
  const Json &call,
  const Json &caller,
  std::map<Json *, std::set<std::string>> &seen)
{
  const Json &attr = call["func"]["attr"];
  std::vector<Json *> methods;
  for (const std::string &owner : get_class_ancestors(cls))
    if (Json *method = class_method(owner, attr))
    {
      methods.push_back(method);
      break;
    }
  for (const Json &stmt : ast_["body"])
  {
    const std::string name = stmt.value("name", "");
    if (stmt.value("_type", "") != "ClassDef" || name == cls)
      continue;
    Json *method = class_method(name, attr);
    if (method == nullptr)
      continue;
    const std::vector<std::string> ancestors = get_class_ancestors(name);
    if (std::find(ancestors.begin(), ancestors.end(), cls) != ancestors.end())
      methods.push_back(method);
  }
  const Json &args = call["args"];
  for (Json *method : methods)
  {
    Json &params = (*method)["args"]["args"];
    for (size_t i = 1; i < params.size(); ++i)
    {
      if (
        !(*method)["decorator_list"].empty() ||
        !params[i].contains("_annotated_base"))
        continue;
      std::string type;
      if (i - 1 < args.size() && call["keywords"].empty())
      {
        const Json &arg = args[i - 1];
        const std::string name = arg.value("_type", "") == "Call"
                                   ? arg["func"].value("id", std::string())
                                   : "";
        type = !name.empty() && json_utils::is_class(name, ast_)
                 ? name
                 : self_call_arg_type(arg, caller);
      }
      seen[&params[i]].insert(is_unresolved_arg_type(type) ? "" : type);
    }
  }
}

// Lists whose element types differ between call sites, e.g. list[str] and
// list[int]: no one annotation types the parameter (#9545).
template <class Json>
bool python_annotation<Json>::are_scalar_list_types(
  const std::vector<std::string> &types)
{
  static const std::set<std::string> scalar_lists = {
    "list[int]", "list[float]", "list[str]", "list[bool]"};
  return std::all_of(types.begin(), types.end(), [](const std::string &t) {
    return scalar_lists.contains(t);
  });
}

// Whether call sites passing `types` get a copy of the function per type.
// Besides user classes, a parameter given an int at one call and a float at
// another gets one: widening it to float gives the int call a float result,
// which then fails isinstance(..., int) (#8627). So does one given a bool and
// an int or float, as in f(0.5) and f(False).
template <class Json>
bool python_annotation<Json>::are_specializable_types(
  const std::vector<std::string> &types) const
{
  if (are_all_user_classes(types) || are_scalar_list_types(types))
    return true;
  bool has_int = false;
  bool has_float = false;
  bool has_str = false;
  bool has_bool = false;
  for (const auto &t : types)
  {
    if (t != "int" && t != "float" && t != "str" && t != "bool")
      return false;
    has_int |= t == "int";
    has_float |= t == "float";
    has_str |= t == "str";
    has_bool |= t == "bool";
  }
  // A str or a bool among numbers would otherwise leave the parameter void *,
  // which a str comparison then dereferences as a pointer (#9284, #8314), and
  // a float model parameter such as math.radians's reads through its address,
  // dropping any fraction.
  return (has_int && has_float) ||
         ((has_str || has_bool) && (has_int || has_float));
}

// Whether `func_name` already has a specialization pending that covers
// parameter `param_index`. Copies made for builtin types annotate every
// parameter from their own calls, so one such specialization per function
// suffices.
template <class Json>
bool python_annotation<Json>::is_specialization_pending(
  const std::string &func_name,
  size_t param_index,
  const std::vector<std::string> &types) const
{
  for (const auto &spec : pending_specializations_)
    if (
      spec.function_name == func_name &&
      (spec.param_index == param_index || !are_all_user_classes(types)))
      return true;
  return false;
}

template <class Json>
std::string python_annotation<Json>::build_specialized_function_name(
  const std::string &base_name,
  const std::string &class_name) const
{
  std::string suffix = class_name;
  std::replace_if(
    suffix.begin(),
    suffix.end(),
    [](unsigned char c) { return !std::isalnum(c); },
    '_');
  return base_name + "__esbmc_poly_" + suffix;
}

template <class Json>
std::string python_annotation<Json>::resolve_name_assigned_class(
  const std::string &name,
  const Json &node)
{
  if (name.empty())
    return "";

  if (node.is_object())
  {
    if (
      node.contains("_type") && node["_type"] == "Assign" &&
      node.contains("targets") && node["targets"].is_array() &&
      !node["targets"].empty() && node["targets"][0].is_object() &&
      node["targets"][0].contains("_type") &&
      node["targets"][0]["_type"] == "Name" &&
      node["targets"][0].contains("id") && node["targets"][0]["id"] == name &&
      node.contains("value") && node["value"].is_object() &&
      node["value"].contains("_type") && node["value"]["_type"] == "Call" &&
      node["value"].contains("func") && node["value"]["func"].is_object() &&
      node["value"]["func"].contains("_type") &&
      node["value"]["func"]["_type"] == "Name" &&
      node["value"]["func"].contains("id"))
    {
      std::string class_name =
        node["value"]["func"]["id"].template get<std::string>();
      if (json_utils::is_class(class_name, ast_))
        return class_name;
    }

    for (auto it = node.begin(); it != node.end(); ++it)
    {
      std::string found = resolve_name_assigned_class(name, it.value());
      if (!found.empty())
        return found;
    }
  }
  else if (node.is_array())
  {
    for (const auto &element : node)
    {
      std::string found = resolve_name_assigned_class(name, element);
      if (!found.empty())
        return found;
    }
  }

  return "";
}

template <class Json>
void python_annotation<Json>::rewrite_specialized_calls(
  const std::string &original_name,
  size_t param_index,
  const std::unordered_map<std::string, std::string> &specialized_names,
  Json &node,
  const caller_scopet &scope)
{
  if (node.is_object())
  {
    if (
      node.contains("_type") && node["_type"] == "Call" &&
      node.contains("func") && node["func"].is_object() &&
      node["func"].contains("_type") && node["func"]["_type"] == "Name" &&
      node["func"].contains("id") && node["func"]["id"] == original_name &&
      node.contains("args") && node["args"].is_array() &&
      param_index < node["args"].size())
    {
      // Typed in the caller's scope, as specializable_at_call_sites typed it.
      std::string arg_type = caller_arg_type(node["args"][param_index], scope);
      if (
        arg_type.empty() && node["args"][param_index].contains("_type") &&
        node["args"][param_index]["_type"] == "Name" &&
        node["args"][param_index].contains("id"))
      {
        const std::string arg_name =
          node["args"][param_index]["id"].template get<std::string>();
        arg_type = resolve_name_assigned_class(arg_name, ast_["body"]);
      }

      auto it = specialized_names.find(arg_type);
      if (it != specialized_names.end())
        node["func"]["id"] = it->second;
    }

    const caller_scopet inner = inner_scope(node, scope);
    for (auto it = node.begin(); it != node.end(); ++it)
      rewrite_specialized_calls(
        original_name, param_index, specialized_names, it.value(), inner);
  }
  else if (node.is_array())
  {
    for (auto &element : node)
      rewrite_specialized_calls(
        original_name, param_index, specialized_names, element, scope);
  }
}

// Retype `fn`, specialized for the builtin `type` of one parameter, from the
// calls that pass a `type` there (#8627). Each other parameter left
// unannotated, because its calls disagree on its type, takes the type those
// calls agree on. The return type inferred for the original came from all
// calls, so it is dropped and the converter infers it from the copy's body.
template <class Json>
void python_annotation<Json>::retype_builtin_copy(
  Json &fn,
  const pending_specializationt &spec,
  const std::string &type,
  const std::vector<Json> &calls)
{
  if (are_all_user_classes(spec.class_types))
    return;
  const size_t param_index = spec.param_index;
  std::vector<Json> reaching;
  for (const Json &call : calls)
    if (
      param_index < call["args"].size() &&
      get_argument_type(call["args"][param_index]) == type)
      reaching.push_back(call);

  Json &params = fn["args"]["args"];
  for (size_t j = 0; j < params.size(); ++j)
  {
    if (
      j == param_index ||
      (params[j].contains("annotation") && !params[j]["annotation"].is_null()))
      continue;
    const std::vector<std::string> types =
      collect_parameter_types_from_calls(j, reaching);
    if (types.size() > 1)
      throw std::runtime_error(
        "unsupported: function '" + fn["name"].template get<std::string>() +
        "' is called with differing types in more than one parameter");
    if (types.size() == 1)
      add_parameter_annotation(params[j], types.front());
  }
  if (
    fn["returns"].is_object() &&
    fn["returns"].value("_inferred_annotation", false))
    fn["returns"] = nullptr;
}

template <class Json>
void python_annotation<Json>::apply_pending_specializations()
{
  for (const auto &spec : pending_specializations_)
  {
    const std::string &func_name = spec.function_name;
    size_t param_index = spec.param_index;

    Json original_function;
    bool found = false;
    size_t original_index = 0;
    size_t idx = 0;
    for (const auto &node : ast_["body"])
    {
      if (
        node.contains("_type") && node["_type"] == "FunctionDef" &&
        node.contains("name") && node["name"] == func_name)
      {
        original_function = node;
        found = true;
        original_index = idx;
        break;
      }
      ++idx;
    }

    if (!found)
      continue;

    const std::vector<Json> calls =
      find_function_calls(func_name, ast_["body"]);
    // A call the rewrite below misses, e.g. through an alias of the function,
    // must not reach a list parameter typed for another call's elements, so
    // a list specialization leaves the original as its calls typed it.
    if (!spec.class_types.empty() && !are_scalar_list_types(spec.class_types))
    {
      for (auto &node : ast_["body"])
      {
        if (
          node.contains("_type") && node["_type"] == "FunctionDef" &&
          node.contains("name") && node["name"] == func_name &&
          node.contains("args") && node["args"].is_object() &&
          node["args"].contains("args") && node["args"]["args"].is_array() &&
          param_index < node["args"]["args"].size())
        {
          Json &param = node["args"]["args"][param_index];
          add_parameter_annotation(param, spec.class_types.front());
          retype_builtin_copy(node, spec, spec.class_types.front(), calls);
          break;
        }
      }
    }

    std::unordered_map<std::string, std::string> specialized_names;
    Json specialized_nodes = Json::array();
    for (const auto &class_name : spec.class_types)
    {
      Json specialized = original_function;
      const std::string specialized_name =
        build_specialized_function_name(func_name, class_name);
      specialized["name"] = specialized_name;

      if (
        specialized.contains("args") && specialized["args"].is_object() &&
        specialized["args"].contains("args") &&
        specialized["args"]["args"].is_array() &&
        param_index < specialized["args"]["args"].size())
      {
        Json &param = specialized["args"]["args"][param_index];
        add_parameter_annotation(param, class_name);
        retype_builtin_copy(specialized, spec, class_name, calls);
      }

      specialized_names[class_name] = specialized_name;
      specialized_nodes.push_back(std::move(specialized));
    }

    auto insert_it =
      ast_["body"].begin() + static_cast<ptrdiff_t>(original_index + 1);
    ast_["body"].insert(
      insert_it, specialized_nodes.begin(), specialized_nodes.end());

    rewrite_specialized_calls(
      func_name, param_index, specialized_names, ast_, caller_scopet());

    if (deferred_none_functions_.contains(func_name))
      for (Json &node : ast_["body"])
      {
        const std::string name = node.value("name", "");
        const bool is_copy = std::any_of(
          specialized_names.begin(),
          specialized_names.end(),
          [&](const auto &entry) { return entry.second == name; });
        if (
          node.value("_type", "") == "FunctionDef" &&
          (name == func_name || is_copy))
        {
          node["returns"] = nullptr;
          annotate_function(node);
        }
      }
  }

  pending_specializations_.clear();
}

// A per-type copy passes its now-typed parameter on to top-level functions
// whose parameters were inferred before the copy existed, and so stayed
// untyped. Infer those again so the copies' calls specialize them in turn
// (#10438). Returns whether a specialization is pending.
template <class Json>
bool python_annotation<Json>::specialize_callees_of_copies()
{
  for (Json &element : ast_["body"])
  {
    if (element.value("_type", "") != "FunctionDef")
      continue;
    const Json &params = element["args"]["args"];
    if (std::all_of(params.begin(), params.end(), has_annotation))
      continue;
    current_func_name_context_ = element["name"].template get<std::string>();
    current_func = &element;
    infer_parameter_types(element);
  }
  current_func_name_context_.clear();
  current_func = nullptr;
  // A bool copy types `x + x` as bool rather than int, so such a callee is
  // left untyped, where its arithmetic is refused rather than truncated. A
  // function already copied is not copied again, which bounds the rounds.
  pending_specializations_.erase(
    std::remove_if(
      pending_specializations_.begin(),
      pending_specializations_.end(),
      [&](const pending_specializationt &spec) {
        return std::count(
                 spec.class_types.begin(), spec.class_types.end(), "bool") ||
               !json_utils::try_find_function(
                  ast_["body"],
                  build_specialized_function_name(
                    spec.function_name, spec.class_types.front()))
                  .empty();
      }),
    pending_specializations_.end());
  return !pending_specializations_.empty();
}

// Returns the ancestors of a class (including itself) in BFS order via
// "bases". Handles multiple inheritance and cycle-safe (visited guard).
// "object" is intentionally excluded — it has no ESBMC IR representation.
template <class Json>
std::vector<std::string>
python_annotation<Json>::get_class_ancestors(const std::string &class_name)
{
  std::vector<std::string> ancestors;
  std::unordered_set<std::string> visited;
  std::vector<std::string> worklist = {class_name};
  size_t idx = 0;
  while (idx < worklist.size())
  {
    std::string cur = worklist[idx++];
    if (cur.empty() || cur == "object" || visited.contains(cur))
      continue;
    visited.insert(cur);
    ancestors.push_back(cur);
    Json cls = json_utils::find_class(ast_["body"], cur);
    if (cls.empty() || !cls.contains("bases"))
      continue;
    for (const auto &base : cls["bases"])
      if (base.contains("id"))
        worklist.push_back(base["id"].template get<std::string>());
  }
  return ancestors;
}

// Returns the lowest common ancestor of two user-defined class types, or "".
template <class Json>
std::string python_annotation<Json>::find_common_ancestor(
  const std::string &type_a,
  const std::string &type_b)
{
  std::vector<std::string> ancestors_a = get_class_ancestors(type_a);
  std::unordered_set<std::string> ancestors_b_set;
  for (const auto &anc : get_class_ancestors(type_b))
    ancestors_b_set.insert(anc);
  for (const auto &anc : ancestors_a)
    if (ancestors_b_set.contains(anc))
      return anc;
  return "";
}
