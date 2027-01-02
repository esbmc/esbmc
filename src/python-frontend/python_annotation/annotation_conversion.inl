// Out-of-class member definitions for `python_annotation<Json>` that
// implement type inference. This is the bulk of the annotation pass —
// every reach into the JSON AST that asks "what type is this?" lives
// here. Definitions are kept in topological order: leaf inspectors
// first, then the dispatch entrypoints that call into them.
//
// This file is `#include`d from python_annotation.h after the class
// definition. Bodies are verbatim from the previous in-class
// definitions; only the `template <class Json>` line and the
// `python_annotation<Json>::` qualifier are new. No semantic change.

#pragma once

// Implemented in converter_stmt.cpp; declared there (via python_converter.h)
// for python_converter/numpy_call_expr, and forward-declared here so this
// template-only translation unit can share the same numpy-alias resolution
// without pulling in python_converter.h (which this file predates in the
// pipeline and must not depend on).
bool is_imported_numpy_module_alias(
  const nlohmann::json &ast,
  const std::string &name);

// ---------- leaf inspectors ----------

template <class Json>
std::string python_annotation<Json>::get_current_func_name()
{
  return current_func_name_context_;
}

template <class Json>
std::string python_annotation<Json>::get_type_from_constant(const Json &element)
{
  if (element.contains("esbmc_type_annotation"))
    return element["esbmc_type_annotation"].template get<std::string>();

  auto rhs = element["value"];

  if (rhs.is_number_integer() || rhs.is_number_unsigned())
    return "int";
  if (rhs.is_number_float())
    return "float";
  if (rhs.is_boolean())
    return "bool";
  if (rhs.is_string())
    return "str";
  if (rhs.is_null())
    return "NoneType";

  return std::string();
}

template <class Json>
std::string python_annotation<Json>::get_type_from_lhs(
  const std::string &id,
  const Json &body)
{
  // Search for LHS annotation in the current scope (e.g., while/if block)
  Json node = find_annotated_assign(id, body["body"]);

  // Fall back to the current function
  if (node.empty() && current_func != nullptr)
    node = find_annotated_assign(id, (*current_func)["body"]);

  // Closure capture: fall back to the enclosing function before the
  // global scope. See find_var_node_for_inference for an analogous pattern.
  if (node.empty() && parent_func != nullptr)
    node = find_annotated_assign(id, (*parent_func)["body"]);

  // Fall back to variables in the global scope
  if (node.empty())
    node = find_annotated_assign(id, ast_["body"]);

  // Check if node is empty first
  if (node.empty())
    return "";

  // Check if "annotation" field exists and is not null
  if (!node.contains("annotation") || node["annotation"].is_null())
    return "";

  // Check if "annotation"."id" field exists and is not null
  if (!node["annotation"].contains("id") || node["annotation"]["id"].is_null())
    return "";

  // Safe to access the nested field now
  return node["annotation"]["id"];
}

template <class Json>
std::string python_annotation<Json>::get_list_subtype(const Json &list)
{
  std::string list_subtype;

  if (
    list["_type"] == "Call" && list.contains("func") &&
    list["func"].contains("attr") && list["func"]["attr"] == "array")
    return get_list_subtype(list["args"][0]);

  if (!list.contains("elts"))
    return "";

  // A complex literal's value is its spelling, a string.
  auto element_type = [this](const Json &elem) -> std::string {
    if (elem.value("esbmc_type_annotation", std::string()) == "complex")
      return "complex";
    return elem.contains("value") ? get_type_from_json(elem["value"]) : "";
  };

  for (const auto &elem : list["elts"])
  {
    const std::string type = element_type(elem);
    if (list_subtype.empty())
      list_subtype = type;
    else if (!type.empty() && type != list_subtype)
      throw std::runtime_error("Multiple typed lists are not supported\n");
  }

  return list_subtype;
}

template <class Json>
bool python_annotation<Json>::extract_type_info(
  const Json &annotation,
  std::string &base_type,
  std::string &element_type)
{
  // Handle simple Name annotations
  if (annotation.contains("id"))
  {
    std::string full_type = annotation["id"];

    // Parse generic notation such as "list[dict]"
    size_t bracket_pos = full_type.find('[');
    if (bracket_pos != std::string::npos)
    {
      base_type = full_type.substr(0, bracket_pos);
      element_type =
        full_type.substr(bracket_pos + 1, full_type.length() - bracket_pos - 2);
    }
    else
      base_type = full_type;

    return true;
  }

  // Handle generic annotations represented as Subscript nodes, e.g. the
  // `list[int]` written `Subscript(value=Name("list"), slice=Name("int"))`.
  // The previous Name-only path missed these, so an annotated `list[T]`
  // without a usable initializer degraded to "Any" (Fixes #5122 review).
  if (
    annotation.contains("_type") && annotation["_type"] == "Subscript" &&
    annotation.contains("value") && annotation["value"].contains("id"))
  {
    base_type = annotation["value"]["id"];

    // Only a Name slice yields a concrete element type (list[int]). A
    // Subscript slice (list[list[int]]) or Tuple slice (dict[K, V]) is left
    // unresolved, matching the prior behaviour for those shapes.
    if (annotation.contains("slice") && annotation["slice"].contains("id"))
      element_type = annotation["slice"]["id"];

    return true;
  }

  return false;
}

/// The type of a unary operation on an operand of @p operand_type: `not` is a
/// bool, and the numeric operators promote a bool to int (-True is -1).
template <class Json>
std::string
unary_result_type(const Json &unary, const std::string &operand_type)
{
  if (unary["op"]["_type"] == "Not")
    return "bool";
  return operand_type == "bool" ? "int" : operand_type;
}

/// A bare `Optional` or `Union` head cannot hold None, so the read keeps the
/// type of the dict it comes from instead.
inline std::string dict_value_head_type(const std::string &head)
{
  return head == "Optional" || head == "Union" ? "Any" : head;
}

template <class Json>
std::string python_annotation<Json>::infer_dict_value_type(const Json &var_node)
{
  if (!var_node.contains("value") || var_node["value"].is_null())
    return "Any";

  const Json &dict_init = var_node["value"];

  // Handle function calls that return dict[K, V]
  if (dict_init["_type"] == "Call" && dict_init["func"]["_type"] == "Name")
  {
    Json func_def = find_function_recursive(
      dict_init["func"]["id"].template get<std::string>(), ast_["body"]);
    if (
      !func_def.empty() && func_def.contains("returns") &&
      func_def["returns"]["_type"] == "Subscript" &&
      func_def["returns"]["value"]["id"] == "dict" &&
      func_def["returns"]["slice"]["elts"].size() >= 2)
    {
      const Json &val_type = func_def["returns"]["slice"]["elts"][1];
      if (val_type["_type"] == "Subscript" && val_type["value"].contains("id"))
        return dict_value_head_type(
          val_type["value"]["id"].template get<std::string>());
    }
  }

  // Handle dict initialized from function call
  if (
    dict_init["_type"] == "Dict" && dict_init.contains("values") &&
    !dict_init["values"].empty())
  {
    const Json &first_value = dict_init["values"][0];
    std::string value_type = get_argument_type(first_value);

    if (!value_type.empty())
      return value_type;
  }

  return "Any";
}

template <class Json>
std::string
python_annotation<Json>::subscript_type_from_call(const Json &subscript_node)
{
  const Json &call = subscript_node["value"];
  if (
    call["_type"] != "Call" || call["func"]["_type"] != "Name" ||
    config.options.get_bool_option("override-return-annotation"))
    return "Any";

  const Json func_def = find_function_recursive(
    call["func"]["id"].template get<std::string>(), ast_["body"]);
  if (func_def.empty() || !func_def.contains("returns"))
    return "Any";

  const Json &ret = func_def["returns"];
  if (
    !ret.is_object() || ret.value("_type", "") != "Subscript" ||
    ret["value"].value("id", "") != "list" || !ret.contains("slice"))
    return "Any";

  const std::string elem = json_utils::render_annotation_type(ret["slice"]);
  if (elem.empty())
    return "Any";
  return subscript_node["slice"].value("_type", "") == "Slice"
           ? "list[" + elem + "]"
           : elem;
}

template <class Json>
std::string python_annotation<Json>::subscript_type_from_list_literal(
  const Json &subscript_node)
{
  const Json &elts = subscript_node["value"]["elts"];
  if (elts.empty() || subscript_node["slice"].value("_type", "") == "Slice")
    return "Any";

  const std::string elem = get_argument_type(elts[0]);
  for (const Json &e : elts)
    if (get_argument_type(e) != elem)
      return "Any";
  return elem.empty() ? "Any" : elem;
}

/// The type of element @p index of a value typed @p type: the matching
/// parameter of `tuple[...]`, the element of `list[T]`, else "Any".
inline std::string
unpacked_name_element_type(const std::string &type, size_t index)
{
  if (type.empty() || type.back() != ']')
    return "Any";
  if (type.starts_with("list["))
    return type.substr(5, type.size() - 6);
  if (!type.starts_with("tuple["))
    return "Any";
  const auto elems =
    json_utils::split_top_level_params(type.substr(6, type.size() - 7));
  return index < elems.size() ? elems[index] : "Any";
}

inline std::string
subscript_result_type(const std::string &container, bool is_slice);

template <class Json>
std::string python_annotation<Json>::nested_dict_value_type(
  const Json &var_node,
  unsigned depth)
{
  // Step from dict[K, V] to V once per subscript in the chain.
  std::string type =
    json_utils::render_annotation_type(var_node.value("annotation", Json()));
  for (unsigned i = 0; i <= depth && !type.empty(); ++i)
  {
    const bool is_dict =
      type.starts_with("dict[") || type.starts_with("Dict[");
    const auto params =
      is_dict && type.back() == ']'
        ? json_utils::split_top_level_params(type.substr(5, type.size() - 6))
        : std::vector<std::string>{};
    type = params.size() == 2 ? params[1] : "";
  }
  if (!type.empty())
    return type;

  // Unannotated: every value that many dict displays down must share a type.
  std::function<std::string(const Json &, unsigned)> leaf_type =
    [&](const Json &node, unsigned levels) -> std::string {
    if (levels == 0)
    {
      const std::string type = get_argument_type(node);
      return type.empty() ? "Any" : type;
    }
    if (node.value("_type", "") != "Dict" || node["values"].empty())
      return "Any";
    std::string common;
    for (const Json &value : node["values"])
    {
      const std::string type = leaf_type(value, levels - 1);
      if (type == "Any" || (!common.empty() && type != common))
        return "Any";
      common = type;
    }
    return common;
  };
  return var_node.contains("value") && var_node["value"].is_object()
           ? leaf_type(var_node["value"], depth + 1)
           : "Any";
}

template <class Json>
std::string python_annotation<Json>::resolve_subscript_type(
  const Json &subscript_node,
  const Json &body,
  unsigned depth)
{
  const Json &base = subscript_node["value"];
  const bool nested = depth > 0;

  // Recursively resolve nested subscripts
  if (base["_type"] == "Subscript")
    return resolve_subscript_type(base, body, depth + 1);

  if (base["_type"] == "List")
    return subscript_type_from_list_literal(subscript_node);

  if (base["_type"] != "Name")
    return subscript_type_from_call(subscript_node);

  std::string var_name = base["id"];
  Json var_node =
    json_utils::find_var_decl(var_name, get_current_func_name(), ast_);

  if (
    var_node.empty() || !var_node.contains("annotation") ||
    var_node["annotation"].is_null())
    return "Any";

  std::string base_type;
  std::string element_type;

  if (!extract_type_info(var_node["annotation"], base_type, element_type))
    return "Any";

  // Dict subscript: infer value type from initialization. A further
  // subscript on a dict value reads from that inner dict (#13417).
  if (base_type == "dict")
  {
    const std::string value_type = infer_dict_value_type(var_node);
    // "Any" when no literal is bound, as for a parameter: its annotation
    // may still name the inner value type.
    const bool value_is_dict = value_type == "dict" ||
                               value_type.starts_with("dict[") ||
                               value_type == "Any";
    return nested && value_is_dict ? nested_dict_value_type(var_node, depth)
                                   : value_type;
  }

  // List subscript
  if (base_type == "list")
  {
    // A Name slice referencing a *list*-typed variable is fancy indexing
    // through a variable (`idx = [0, 2]; a[idx]`); unlike a Name slice
    // referencing a scalar variable (plain `a[i]`), it selects multiple
    // elements and stays list-typed, same as a literal index list.
    bool slice_is_list_var = false;
    if (
      subscript_node.contains("slice") &&
      subscript_node["slice"].contains("_type") &&
      subscript_node["slice"]["_type"] == "Name" &&
      subscript_node["slice"].contains("id"))
    {
      const std::string idx_name = subscript_node["slice"]["id"];
      Json idx_node =
        json_utils::find_var_decl(idx_name, get_current_func_name(), ast_);
      std::string idx_base_type;
      std::string idx_element_type;
      if (
        !idx_node.empty() && idx_node.contains("annotation") &&
        !idx_node["annotation"].is_null() &&
        extract_type_info(
          idx_node["annotation"], idx_base_type, idx_element_type) &&
        idx_base_type == "list")
        slice_is_list_var = true;
      // No (or non-list) annotation resolved -- idx may still be an
      // unannotated `idx = [0, 2]` whose type is only inferable from its
      // initializer; a literal list value is as unambiguous a signal as an
      // explicit annotation.
      else if (
        !idx_node.empty() && idx_node.contains("value") &&
        idx_node["value"].value("_type", std::string()) == "List")
        slice_is_list_var = true;
    }

    // A `Slice` (`a[1:3]`) or a literal index list (`a[[0, 2]]`, NumPy fancy
    // indexing) both select multiple elements and stay list-typed; only a
    // single Name/Constant/UnaryOp index narrows to the element type.
    const bool is_multi_result =
      (subscript_node.contains("slice") &&
       subscript_node["slice"].contains("_type") &&
       (subscript_node["slice"]["_type"] == "Slice" ||
        subscript_node["slice"]["_type"] == "List")) ||
      slice_is_list_var;

    // Use the element_type from the annotation (e.g., list[int]), else infer
    // it from the initializer.
    if (
      element_type.empty() && var_node.contains("value") &&
      !var_node["value"].is_null())
      element_type = get_list_subtype(var_node["value"]);

    // A list of None literals is a placeholder that later stores fill.
    if (!element_type.empty() && element_type != "null")
    {
      if (is_multi_result)
        return "list[" + element_type + "]";
      // An item of another type stored later makes some element differ.
      return list_gains_other_type(var_name, element_type, body)
               ? "Any"
               : element_type;
    }

    // Last resort: return Any for unknown list element types
    return is_multi_result ? "list" : "Any";
  }

  // A str subscript is a str, and an element of bytes an int (#13013).
  const std::string by_container = subscript_result_type(
    base_type,
    subscript_node.value("slice", Json()).value("_type", "") == "Slice");
  if (!by_container.empty())
    return by_container;

  // tuple[A, B, ...] at a constant index yields that member's type (#8928).
  // This pass returns the inner subscript's type for a whole chain, so a
  // nested read such as t[0][1] is left untyped.
  if (base_type == "tuple" && nested)
    return "Any";
  const Json &slice = subscript_node.value("slice", Json());
  if (
    base_type == "tuple" && slice.value("_type", "") == "Constant" &&
    slice["value"].is_number_unsigned())
  {
    const std::string elem = unpacked_name_element_type(
      json_utils::render_annotation_type(var_node["annotation"]),
      slice["value"].template get<size_t>());
    if (elem != "Any")
      return elem;
  }

  // For other types, return the base type
  return base_type;
}

template <class Json>
bool python_annotation<Json>::is_imported_name_in_body(
  const std::string &name,
  const Json &stmts) const
{
  // Imported names inside a function body are visible to later calls in that
  // same body, even though they are not present in the module AST.
  for (const auto &stmt : stmts)
  {
    if (!stmt.contains("_type"))
      continue;

    const std::string &stype = stmt["_type"];
    if ((stype == "ImportFrom" || stype == "Import") && stmt.contains("names"))
    {
      for (const auto &alias : stmt["names"])
      {
        if (
          alias.contains("name") &&
          alias["name"].template get<std::string>() == name)
          return true;
        if (
          alias.contains("asname") && !alias["asname"].is_null() &&
          alias["asname"].template get<std::string>() == name)
          return true;
      }
    }
  }

  return false;
}

template <class Json>
bool python_annotation<Json>::is_imported_name(const std::string &name) const
{
  return is_imported_name_in_body(name, ast_["body"]) ||
         (current_func != nullptr && (*current_func).contains("body") &&
          is_imported_name_in_body(name, (*current_func)["body"]));
}

template <class Json>
std::string python_annotation<Json>::get_object_name(
  const Json &call,
  const std::string &prefix)
{
  if (call["value"]["_type"] == "Attribute")
  {
    std::string append = call["value"]["attr"].template get<std::string>();
    if (!prefix.empty())
      append = prefix + std::string(".") + append;

    return get_object_name(call["value"], append);
  }
  std::string obj_name("");
  if (!prefix.empty())
  {
    obj_name = prefix + std::string(".");
  }

  // Handle method calls on constant literals
  // Python allows: " ".join(l), 123.to_bytes(), etc.
  // Before this fix, accessing call["value"]["id"] would crash because
  // Constant nodes don't have an "id" field
  if (call["value"]["_type"] == "Constant")
    return get_type_from_constant(call["value"]);

  // Handle method calls on temporary instances: A().method()
  // A() is a Call node with no "id" field; return the class name so that
  // get_type_from_method() can look up the method in the class definition.
  if (
    call["value"]["_type"] == "Call" && call["value"].contains("func") &&
    call["value"]["func"]["_type"] == "Name" &&
    call["value"]["func"].contains("id"))
    return call["value"]["func"]["id"].template get<std::string>();

  // Handle chained method calls: B().g().f() where B().g() is itself a method
  // call returning an object. Recursively resolve the return type of B().g()
  // so that the outer call .f() can look up the method in the right class.
  if (
    call["value"]["_type"] == "Call" && call["value"].contains("func") &&
    call["value"]["func"]["_type"] == "Attribute")
    return get_type_from_method(call["value"]);

  // Handle normal Name values (variable references)
  if (!call["value"].contains("id"))
    return "";

  obj_name += call["value"]["id"].template get<std::string>();
  if (obj_name.find('.') != std::string::npos)
    obj_name = invert_substrings(obj_name);

  return json_utils::get_object_alias(ast_, obj_name);
}

template <class Json>
std::string python_annotation<Json>::get_string_method_return_type(
  const std::string &method) const
{
  if (
    method == "join" || method == "lower" || method == "upper" ||
    method == "strip" || method == "lstrip" || method == "rstrip" ||
    method == "format" || method == "replace")
    return "str";

  if (
    method == "startswith" || method == "endswith" || method == "isdigit" ||
    method == "isalpha" || method == "isspace" || method == "islower" ||
    method == "isupper")
    return "bool";

  if (method == "find" || method == "rfind")
    return "int";

  if (method == "split" || method == "rsplit")
    return "list";

  // str.encode() returns a bytes object, not str.
  if (method == "encode")
    return "bytes";

  // partition()/rpartition() return a 3-tuple (before, sep, after). Map to
  // "tuple", which resolves to an empty type so the concrete struct type of the
  // 3-tuple produced by handle_string_partition is copied onto the target
  // symbol. Mapping it to the default "str" mistypes the target as a scalar
  // char, which makes len()/subscript on the result wrong (unsound — proves
  // false assertions, #5114).
  if (method == "partition" || method == "rpartition")
    return "tuple";

  // Keep previous behavior for unmapped string methods.
  return "str";
}

template <class Json>
std::string python_annotation<Json>::match_literal_argument(
  const Json &call_node,
  std::vector<Json> overloads) const
{
  if (overloads.empty())
    return "";

  // Try to match based on literal arguments
  if (!call_node.contains("args") || call_node["args"].empty())
    return "";

  for (const auto &overload : overloads)
  {
    if (!overload.contains("args") || !overload["args"].contains("args"))
      continue;

    const auto &params = overload["args"]["args"];
    const auto &call_args = call_node["args"];

    // Try to match first parameter (literal type check)
    if (params.size() > 0 && call_args.size() > 0)
    {
      const auto &param_annotation = params[0]["annotation"];
      const auto &call_arg = call_args[0];

      // Check for Literal["foo"] pattern
      if (
        param_annotation["_type"] == "Subscript" &&
        param_annotation["value"]["id"] == "Literal" &&
        param_annotation["slice"]["_type"] == "Constant")
      {
        std::string literal_value =
          param_annotation["slice"]["value"].template get<std::string>();

        // Check if call argument matches
        if (
          call_arg["_type"] == "Constant" && call_arg["value"].is_string() &&
          call_arg["value"].template get<std::string>() == literal_value)
        {
          // Found matching overload, return its type
          if (
            overload.contains("returns") && !overload["returns"].is_null() &&
            overload["returns"].contains("id"))
          {
            return overload["returns"]["id"];
          }
        }
      }
    }
  }

  return "";
}

// Find the best matching overload
template <class Json>
std::string python_annotation<Json>::resolve_overload_return_type(
  const std::string &func_name,
  const Json &call_node) const
{
  std::vector<Json> overloads;

  // Find all overload definitions
  for (const Json &elem : ast_["body"])
  {
    if (
      elem["_type"] == "FunctionDef" && elem["name"] == func_name &&
      json_utils::has_overload_decorator(elem))
      overloads.push_back(elem);
  }

  return match_literal_argument(call_node, overloads);
}

template <class Json>
std::string
python_annotation<Json>::resolve_object_class_name(const std::string &obj)
{
  auto read_name_id = [](const Json &annotation) -> std::string {
    if (
      annotation.is_object() && !annotation.is_null() &&
      annotation.contains("_type") && annotation["_type"] == "Name" &&
      annotation.contains("id") && annotation["id"].is_string())
      return annotation["id"].template get<std::string>();
    return "";
  };

  if (
    current_func != nullptr && (*current_func).contains("args") &&
    (*current_func)["args"].contains("args"))
  {
    Json param = find_annotated_assign(obj, (*current_func)["args"]["args"]);
    if (param.contains("annotation"))
    {
      std::string id = read_name_id(param["annotation"]);
      if (!id.empty())
        return id;
    }
  }

  Json var = json_utils::find_var_decl(obj, get_current_func_name(), ast_);
  if (var.empty())
    return "";

  if (var.contains("annotation"))
  {
    std::string id = read_name_id(var["annotation"]);
    if (!id.empty())
      return id;
  }

  if (
    var.contains("value") && var["value"].is_object() &&
    var["value"].contains("_type") && var["value"]["_type"] == "Call" &&
    var["value"].contains("func") && var["value"]["func"].is_object() &&
    var["value"]["func"].contains("_type") &&
    var["value"]["func"]["_type"] == "Name" &&
    var["value"]["func"].contains("id") &&
    var["value"]["func"]["id"].is_string())
    return var["value"]["func"]["id"].template get<std::string>();

  return "";
}

template <class Json>
std::string python_annotation<Json>::infer_unpacked_element_type(
  const Json &rhs,
  size_t index)
{
  if (!rhs.is_object() || !rhs.contains("_type"))
    return "Any";

  const std::string &kind = rhs["_type"];

  if (
    (kind == "Tuple" || kind == "List") && rhs.contains("elts") &&
    index < rhs["elts"].size())
  {
    std::string t = get_argument_type(rhs["elts"][index]);
    return t.empty() ? "Any" : t;
  }

  // A target typed "Any" makes `return x + 1` a float, which loses precision
  // past 2**53 (GitHub #8358).
  if (kind == "Name")
  {
    // get_argument_type flattens a parameter's `tuple[int, int]` to "tuple".
    const Json decl =
      find_var_node_for_inference(rhs["id"].template get<std::string>());
    const std::string type =
      has_annotation(decl)
        ? json_utils::render_annotation_type(decl["annotation"])
        : get_argument_type(rhs);
    return unpacked_name_element_type(type, index);
  }

  if (
    kind == "Attribute" && rhs.contains("value") && rhs["value"].is_object() &&
    rhs["value"]["_type"] == "Name" && rhs.contains("attr"))
  {
    std::string cls =
      resolve_object_class_name(rhs["value"]["id"].template get<std::string>());
    if (cls.empty())
      return "Any";
    Json attr_rhs = python_annotation_parser::find_self_attr_init_rhs(
      cls, rhs["attr"].template get<std::string>(), ast_["body"]);
    if (attr_rhs.empty())
      return "Any";
    return infer_unpacked_element_type(attr_rhs, index);
  }

  return "Any";
}

/// Whether @p n is `name[...]` read as a value.
template <class Json>
static bool is_element_read(const Json &n, const std::string &name)
{
  return n.is_object() && n.value("_type", "") == "Subscript" &&
         n["ctx"].value("_type", "") == "Load" &&
         n["value"].value("_type", "") == "Name" &&
         n["value"].value("id", "") == name;
}

/// Whether @p body uses @p param only to read its elements whole: no bare
/// use (alias, call argument), no store into or through an element, and no
/// attribute of one, any of which could change what an element holds.
template <class Json>
static bool
only_reads_whole_elements(const Json &body, const std::string &param)
{
  std::function<bool(const Json &, bool)> walk =
    [&](const Json &n, bool changed) -> bool {
    if (!n.is_object() && !n.is_array())
      return true;
    if (n.is_object() && n.value("_type", "") == "Name")
      return n.value("id", "") != param;
    if (is_element_read(n, param))
      return !changed && walk(n["slice"], false);
    const std::string kind = n.is_object() ? n.value("_type", "") : "";
    if (
      kind == "Attribute" ||
      (kind == "Subscript" && n["ctx"].value("_type", "") != "Load"))
      return walk(n["value"], true) &&
             (kind == "Attribute" || walk(n["slice"], false));
    for (const auto &child : n)
      if (!walk(child, false))
        return false;
    return true;
  };
  return walk(body, false);
}

/// Whether every use of @p name in @p ast, apart from at most one binding,
/// passes one of its elements straight to a module-level function that only
/// reads that parameter's elements whole. A store, a method call, an alias,
/// a store into the element itself (`name[1][0] = x`) or one by the callee
/// could change what the element holds.
template <class Json>
static bool only_element_arguments(const Json &ast, const std::string &name)
{
  unsigned bindings = 0;
  auto passed_unchanged = [&](const Json &call, size_t position) {
    const Json def =
      json_utils::try_find_function(ast["body"], call["func"].value("id", ""));
    if (def.empty() || def["args"]["args"].size() <= position)
      return false;
    return only_reads_whole_elements(
      def["body"], def["args"]["args"][position].value("arg", ""));
  };
  std::function<bool(const Json &)> walk = [&](const Json &n) -> bool {
    if (!n.is_object() && !n.is_array())
      return true;
    if (n.is_object() && n.value("_type", "") == "Name")
      return n.value("id", "") != name ||
             (n["ctx"].value("_type", "") == "Store" && ++bindings == 1);
    if (n.is_object() && n.value("_type", "") == "Call")
    {
      const Json &args = n["args"];
      for (size_t i = 0; i < args.size(); ++i)
      {
        const bool element = is_element_read(args[i], name);
        if (element && !passed_unchanged(n, i))
          return false;
        if (!walk(element ? args[i]["slice"] : args[i]))
          return false;
      }
      return walk(n["func"]) && walk(n["keywords"]);
    }
    for (const auto &child : n)
      if (!walk(child))
        return false;
    return true;
  };
  return walk(ast);
}

/// The type of element @p subscript reads from @p value, a list display
/// bound to @p var_name, when the index is a constant. The element keeps its
/// own type when the display mixes types, which leaves the list itself
/// without one (#8914), provided the list's elements are only passed to calls.
template <class Json>
std::string python_annotation<Json>::fixed_element_type(
  const Json &subscript,
  const Json &value,
  const std::string &var_name)
{
  const Json &index = subscript["slice"];
  if (
    value.value("_type", "") != "List" ||
    index.value("_type", "") != "Constant" ||
    !index["value"].is_number_unsigned())
    return "";
  const Json &elts = value["elts"];
  const size_t i = index["value"].template get<size_t>();
  // A starred element shifts every position after it.
  if (
    i >= elts.size() ||
    std::any_of(
      elts.begin(),
      elts.end(),
      [](const Json &e) { return e.value("_type", "") == "Starred"; }) ||
    !only_element_arguments(ast_, var_name))
    return "";
  return get_argument_type(elts[i]);
}

/// The type a subscript of a `container`-typed value yields, or empty.
inline std::string
subscript_result_type(const std::string &container, bool is_slice)
{
  // Indexing or slicing a str yields a str.
  if (container == "str")
    return "str";
  // An element of bytes is an int; a slice is bytes (#13013).
  if (container == "bytes")
    return is_slice ? "bytes" : "int";
  // The trailing ']' is redundant against every current producer, and is
  // kept only to hold the invariant the substr calls rely on.
  if (container.size() < 6 || container.back() != ']')
    return "";
  const std::string params = container.substr(5, container.size() - 6);
  if (container.starts_with("list["))
    return is_slice ? container : params;
  // A dict lookup yields the value type (GitHub #8358).
  const auto kv = json_utils::split_top_level_params(params);
  if (container.starts_with("dict[") && !is_slice && kv.size() == 2)
    return kv[1];
  return "";
}

/// True when `node` binds the empty list literal `[]`, which is how a
/// comprehension's result list starts before its appends.
template <class Json>
bool is_empty_list_literal(const Json &node)
{
  if (node.empty() || !node.contains("value") || node["value"].is_null())
    return false;
  const Json &value = node["value"];
  return value.value("_type", "") == "List" &&
         (!value.contains("elts") || value["elts"].empty());
}

/// True when `type` spells a tuple without its element types anywhere. A
/// later round of call-site inference may still resolve the elements.
inline bool has_bare_tuple(const std::string &type)
{
  for (size_t pos = type.find("tuple"); pos != std::string::npos;
       pos = type.find("tuple", pos + 1))
  {
    const size_t end = pos + 5;
    const bool starts = pos == 0 || type[pos - 1] == '[' ||
                        type[pos - 1] == ' ' || type[pos - 1] == ',';
    if (starts && (end == type.size() || type[end] == ']' || type[end] == ','))
      return true;
  }
  return false;
}

/// True when an argument type says too little to annotate a parameter with
/// (see collect_function_call_arg_types).
inline bool is_unresolved_arg_type(const std::string &type)
{
  return type.empty() || type == "NoneType" || type == "Any" ||
         has_bare_tuple(type);
}

/// list(x) copies an iterable into the list model, so the call has type
/// list[T] for an iterable of T. Empty when the iterable's element type is
/// unknown (GitHub #8358). tuple(x) of a list or range is modelled as the same
/// copy (GitHub #8777).
template <class Json>
std::string python_annotation<Json>::list_copy_type(
  const std::string &func_name,
  const Json &call)
{
  // reversed() gives the elements of a list in reverse order.
  const bool reverses = func_name == "reversed";
  if (
    (func_name != "list" && func_name != "tuple" && !reverses) ||
    !call.contains("args") || call["args"].size() != 1)
    return "";
  const Json &iterable = call["args"][0];
  const std::string source = get_argument_type(iterable);
  if (source == "range")
    return "list[int]";
  if (source.starts_with("list"))
    return source;
  return reverses ? "" : dict_view_list_type(iterable);
}

/// `list[K]` or `list[V]` for `d.keys()` or `d.values()` on a `dict[K, V]`,
/// or empty (GitHub #8358).
template <class Json>
std::string python_annotation<Json>::dict_view_list_type(const Json &call)
{
  if (
    call.value("_type", "") != "Call" || !call["args"].empty() ||
    call["func"].value("_type", "") != "Attribute")
    return "";
  const std::string dict_type = get_argument_type(call["func"]["value"]);
  if (!dict_type.starts_with("dict[") || dict_type.back() != ']')
    return "";
  const auto kv = json_utils::split_top_level_params(
    dict_type.substr(5, dict_type.size() - 6));
  if (kv.size() != 2)
    return "";
  const std::string method = call["func"].value("attr", "");
  if (method == "keys")
    return "list[" + kv[0] + "]";
  if (method == "values")
    return "list[" + kv[1] + "]";
  return "";
}

// Infer generic dict type from literal: {key: value, ...}
template <class Json>
std::string
python_annotation<Json>::get_dict_literal_type(const Json &dict_value)
{
  if (
    !dict_value.contains("keys") || !dict_value.contains("values") ||
    dict_value["keys"].empty() || dict_value["values"].empty())
    return "dict";

  // A `**` unpack (null key) contributes another dict's entries, so the
  // first entry does not stand for the rest.
  const Json &keys = dict_value["keys"];
  if (std::any_of(keys.begin(), keys.end(), [](const Json &key) {
        return key.is_null();
      }))
    return "dict";

  // Get types of first key and value
  std::string key_type = get_argument_type(dict_value["keys"][0]);
  std::string value_type = get_argument_type(dict_value["values"][0]);

  // Only infer generic dict type for non-nested types
  // Nested structures (such as list[dict]) are better handled
  // with plain 'dict' so the converter can use dynamic type info
  bool key_is_simple = key_type.find('[') == std::string::npos;
  bool value_is_simple = value_type.find('[') == std::string::npos;
  if (
    !key_type.empty() && !value_type.empty() && key_is_simple &&
    value_is_simple)
    return "dict[" + key_type + ", " + value_type + "]";
  return "dict";
}

// ---------- dispatchers ----------

/// @p type, or @p fallback when @p type is unknown.
inline std::string known_or(std::string type, std::string fallback)
{
  return type.empty() ? fallback : type;
}

// The type of the value a call such as abs(a - b), len(list) or A()
// returns, or "" when unknown.
template <class Json>
std::string python_annotation<Json>::get_call_type(const Json &arg)
{
  // A module-qualified nondet call, such as _sv_verifier.nondet_float(),
  // returns the type its name ends in, as the unqualified form does.
  const std::string attr = arg["func"].value("attr", "");
  if (arg["func"]["_type"] == "Attribute" && attr.starts_with("nondet_"))
    return attr.substr(attr.find_last_of('_') + 1);

  if (arg["func"]["_type"] == "Name")
  {
    const std::string &func_name = arg["func"]["id"];

    // Class constructor call: A() produces an instance of A
    // Resolve possible import aliases before checking if this is a class
    const std::string class_name =
      json_utils::get_object_alias(ast_, func_name);
    if (json_utils::is_class(class_name, ast_))
      return class_name;
    // A built-in exception is a class too, so ValueError("x") and 1 at two
    // call sites widen the parameter rather than typing it int (#8766).
    if (type_utils::is_python_exceptions(class_name))
      return class_name;

    // hash() returns bytes only for the consensus spec's own
    // hash(data: bytes); on any other argument it is the real builtin,
    // which returns int (see is_generic_hash_call in function_call/expr.cpp).
    if (
      func_name == "hash" && arg.contains("args") && !arg["args"].empty() &&
      get_argument_type(arg["args"][0]) != "bytes")
      return "int";

    const std::string copied = list_copy_type(func_name, arg);
    if (!copied.empty())
      return copied;

    if (builtin_functions().contains(func_name) && reaches_builtin(func_name))
      return get_builtin_call_type(arg);

    const std::string per_call = specialised_call_type(func_name, arg);
    if (!per_call.empty())
      return per_call;

    // For user-defined functions, try to get return type
    try
    {
      return get_function_return_type(func_name, ast_);
    }
    catch (std::runtime_error &)
    {
      // Function not found: complex(...) is then the builtin, so a dict
      // literal holding one is typed dict[K, complex] as for `1 + 2j`.
      return func_name == "complex" ? "complex" : "";
    }
  }

  return known_or(user_method_call_type(arg), module_call_type(arg));
}

/// Whether @p name, or a class it derives from, is @p base.
template <class Json>
static bool derives_from(
  const Json &body,
  const std::string &name,
  const std::string &base,
  std::set<std::string> &visited)
{
  if (name == base)
    return true;
  const Json cls = json_utils::find_class(body, name);
  if (cls.empty() || !visited.insert(name).second || !cls.contains("bases"))
    return false;
  for (const Json &b : cls["bases"])
    if (
      b.contains("id") &&
      derives_from(body, b["id"].template get<std::string>(), base, visited))
      return true;
  return false;
}

/// Whether a class derived from @p cls defines @p method itself, so an
/// instance typed @p cls may run another body.
template <class Json>
static bool overridden_below(
  const Json &body,
  const std::string &cls,
  const std::string &method)
{
  for (const Json &stmt : body)
  {
    if (stmt.value("_type", "") != "ClassDef" || stmt["name"] == cls)
      continue;
    std::set<std::string> visited;
    if (
      derives_from(
        body, stmt["name"].template get<std::string>(), cls, visited) &&
      !json_utils::try_find_function(stmt["body"], method).empty())
      return true;
  }
  return false;
}

/// The type `receiver.method(...)` returns when the receiver is an instance
/// of a class the program defines, such as `p.clone()`, or "" when unknown.
/// Without it a parameter fed the call stays `void *` (#10381). Only a
/// single-base chain is walked, and a method a subclass overrides is left
/// unknown, since the instance may be of that subclass.
template <class Json>
std::string python_annotation<Json>::user_method_call_type(const Json &call)
{
  const Json &func = call["func"];
  if (func["_type"] != "Attribute" || !func.contains("value"))
    return "";
  return user_method_type(
    get_argument_type(func["value"]),
    func["attr"].template get<std::string>());
}

/// The type @p method returns on an instance of @p receiver, a class the
/// program defines, or "" when unknown.
template <class Json>
std::string python_annotation<Json>::user_method_type(
  const std::string &receiver,
  const std::string &method)
{
  if (
    !json_utils::is_class(receiver, ast_) ||
    overridden_below(ast_["body"], receiver, method))
    return "";
  std::set<std::string> visited;
  for (std::string cls = receiver; visited.insert(cls).second;)
  {
    const Json node = json_utils::find_class(ast_["body"], cls);
    if (node.empty())
      return "";
    const Json def = json_utils::try_find_function(node["body"], method);
    if (!def.empty())
    {
      const std::string type = method_return_type(def, cls);
      return type == "Any" ? "" : type;
    }
    const Json &bases = node["bases"];
    if (bases.size() != 1 || !bases[0].contains("id"))
      return "";
    cls = bases[0]["id"].template get<std::string>();
  }
  return "";
}

/// The type @p call returns when @p func_name is copied per call type
/// because its calls pass an int to a parameter at one site and a float at
/// another: the return type with this call's argument types, or "".
/// Typing every call by one shared return type gave `f(g(1))` and
/// `f(g(0.5))` one argument type, so `f` kept a single int signature
/// (#10359).
template <class Json>
std::string python_annotation<Json>::specialised_call_type(
  const std::string &func_name,
  const Json &call)
{
  Json *func = nullptr;
  for (Json &node : ast_["body"])
    if (node.value("_type", "") == "FunctionDef" && node["name"] == func_name)
      func = &node;
  if (
    func == nullptr || !call.contains("args") ||
    !specialising_calls_.insert(func_name).second)
    return "";
  struct scopet
  {
    std::set<std::string> &set;
    const std::string &name;
    ~scopet()
    {
      set.erase(name);
    }
  } scope{specialising_calls_, func_name};

  Json &params = (*func)["args"]["args"];
  const std::vector<Json> calls = find_function_calls(func_name, ast_["body"]);
  bool specialised = false;
  for (size_t i = 0; i < params.size() && !specialised; ++i)
    specialised =
      params[i].value("annotation", Json()).is_null() &&
      are_specializable_types(collect_parameter_types_from_calls(i, calls));
  if (!specialised)
    return "";

  const Json saved_params = params;
  const Json saved_returns = (*func)["returns"];
  for (size_t i = 0; i < params.size() && i < call["args"].size(); ++i)
  {
    const std::string type = get_argument_type(call["args"][i]);
    if (params[i].value("annotation", Json()).is_null() && !type.empty())
      add_parameter_annotation(params[i], type);
  }
  if (
    saved_returns.is_object() &&
    saved_returns.value("_inferred_annotation", false))
    (*func)["returns"] = nullptr;
  std::string type;
  try
  {
    type = get_function_return_type(func_name, ast_);
  }
  catch (std::runtime_error &)
  {
  }
  // Element by element: a caller up the stack may be annotating one of these
  // parameters through a reference, which replacing the array would free.
  for (size_t i = 0; i < params.size(); ++i)
    params[i] = saved_params[i];
  (*func)["returns"] = saved_returns;
  return type;
}

/// The type a call of an imported module's function, such as
/// random.randint(a, b), returns, or "" when unknown. Without it a parameter
/// fed the call directly stays `void *` (#9816).
template <class Json>
std::string python_annotation<Json>::module_call_type(const Json &call)
{
  const Json &func = call["func"];
  if (
    func["_type"] != "Attribute" || func["value"].value("_type", "") != "Name")
    return "";
  // numpy calls build arrays, which the converter types on its own.
  const std::string module = func["value"]["id"].template get<std::string>();
  if (
    !is_imported_name(module) ||
    is_imported_numpy_module_alias(
      static_cast<const nlohmann::json &>(ast_), module))
    return "";
  try
  {
    const std::string type = get_type_from_method(call);
    return type == "Any" ? "" : type;
  }
  catch (std::runtime_error &)
  {
    return "";
  }
}

/// The type a subscripted annotation spells. get_annotation_type_name flattens
/// dict[K, V] to "dict", which leaves a bare `dict` parameter unrefined at a
/// call site that passes such a variable (#5444).
template <class Json>
std::string
python_annotation<Json>::subscript_annotation_type(const Json &annotation)
{
  const std::string full = json_utils::render_annotation_type(annotation);
  const auto &container = annotation["value"]["id"];
  if (
    (container == "dict" || container == "list" || container == "tuple") &&
    !full.empty())
    return full;
  return json_utils::get_annotation_type_name(annotation);
}

/// The full type of a literal bound to a variable annotated with the bare
/// container @p base_type, or "" when the literal does not refine it.
template <class Json>
std::string python_annotation<Json>::container_literal_type(
  const std::string &base_type,
  const Json &value)
{
  if (base_type == "list" && value["_type"] == "List")
    return get_list_type_from_literal(value);
  if (base_type == "dict" && value["_type"] == "Dict")
    return get_argument_type(value);
  return "";
}

/// The type every element of the list literal \p value has, or empty when
/// \p value is not a list literal or its elements differ or are untyped.
/// Unlike get_list_type_from_literal, it never falls back to int.
template <class Json>
std::string
python_annotation<Json>::common_literal_element_type(const Json &value)
{
  if (
    !value.is_object() || value.value("_type", "") != "List" ||
    !value.contains("elts") || value["elts"].empty())
    return "";
  std::string common;
  for (const Json &elt : value["elts"])
  {
    const std::string type = get_argument_type(elt);
    if (type.empty() || type == "Any" || (!common.empty() && type != common))
      return "";
    common = type;
  }
  return common;
}

template <class Json>
std::string python_annotation<Json>::get_argument_type(const Json &arg)
{
  // Name/Subscript/List arms resolve a name to its bound value and recurse,
  // and find_var_node_for_inference is flow-insensitive, so a self-referential
  // binding (`a = b[0]; b = [a]`) has no ordering that breaks the cycle.
  // Bound the depth rather than the shape: a legitimate annotation nests far
  // shallower than this.
  static constexpr unsigned max_depth = 32;
  if (arg_type_depth_ >= max_depth)
    return "";
  struct depth_guardt
  {
    unsigned &d;
    explicit depth_guardt(unsigned &depth) : d(depth)
    {
      ++d;
    }
    ~depth_guardt()
    {
      --d;
    }
  } guard(arg_type_depth_);

  // A `**` unpack inside a dict literal (e.g. {**m}) serialises its key as a
  // null entry — there is no AST node and hence no inferable type. Returning a
  // safe default keeps the annotation pass from dereferencing a null json.
  if (!arg.is_object())
    return "Any";

  if (arg["_type"] == "Constant")
    return get_type_from_constant(arg);
  else if (arg["_type"] == "Subscript")
  {
    // Handle subscripts like tokens[0] and slices like tokens[:1].
    const auto &val = arg["value"];
    if (val["_type"] == "Name")
    {
      std::string var_name = val["id"].template get<std::string>();

      // find_var_node_for_inference resolves to the first textual binding, so
      // on a rebound name every arm below would type the element from a dead
      // one. Decline instead -- no inference is what shipped before #7359.
      if (is_rebound_in_scope(var_name))
        return "";

      Json var_node = find_var_node_for_inference(var_name);
      const bool is_slice =
        arg.contains("slice") && arg["slice"].value("_type", "") == "Slice";

      if (has_annotation(var_node))
      {
        const auto &annot = var_node["annotation"];
        // list[T] -> return T
        if (
          annot.contains("_type") && annot["_type"] == "Subscript" &&
          annot.contains("value") && annot["value"].contains("id") &&
          annot["value"]["id"] == "list")
        {
          // Render the element type in full: a nested generic (list[list[int]],
          // list[tuple[int, int]]) has no "id" to read, and reporting "Any" for
          // it leaves the parameter unannotated, which the converter then
          // guesses is a list (GitHub #7359).
          const std::string elem =
            annot.contains("slice")
              ? json_utils::render_annotation_type(annot["slice"])
              : std::string();

          if (
            arg.contains("slice") && arg["slice"].contains("_type") &&
            arg["slice"]["_type"] == "Slice")
            return elem.empty() ? "list" : "list[" + elem + "]";

          // The for-loop lowering annotates an iterable whose element type it
          // cannot tell as list[Any]: recover it from a list literal value.
          if (elem.empty() || elem == "Any")
          {
            const std::string common =
              common_literal_element_type(var_node.value("value", Json()));
            if (!common.empty())
              return common;
          }
          return elem.empty() ? "Any" : elem;
        }
        // Simple name annotation (e.g., list without subtype)
        if (annot.contains("id") && annot["id"] == "list")
          return bare_list_subscript_type(var_node, var_name, is_slice);
        // A parameter has no bound value to read below: `d: str` types d[0].
        const std::string by_annotation = subscript_result_type(
          json_utils::render_annotation_type(annot), is_slice);
        if (!by_annotation.empty())
          return by_annotation;
      }

      // No annotation yet: this pass runs before plain assignments are
      // rewritten to annotated ones, so let the Name arm below recover the
      // type from the bound value, including the element type of an empty
      // list built by appends (GitHub #7359).
      if (
        !var_node.empty() && var_node.contains("value") &&
        !var_node["value"].is_null())
      {
        const std::string container = get_argument_type(val);
        if (!container.empty() || is_slice)
          return subscript_result_type(container, is_slice);
        return fixed_element_type(arg, var_node["value"], var_name);
      }
    }
    if (
      val["_type"] == "Attribute" && arg["slice"].value("_type", "") != "Slice")
      return attribute_element_class(
        ast_, val["attr"].template get<std::string>());
    return "";
  }
  else if (arg["_type"] == "Slice")
    return "slice";
  else if (arg["_type"] == "UnaryOp")
  {
    if (arg.contains("operand"))
      return unary_result_type(arg, get_argument_type(arg["operand"]));
  }
  else if (arg["_type"] == "Name")
  {
    const std::string &var_name = arg["id"];

    // Try to find the type of the variable in current scope
    Json var_node = find_var_node_for_inference(var_name);

    // Extract type from the found variable node
    if (has_annotation(var_node))
    {
      // Handle arg nodes (function parameters)
      if (var_node["_type"] == "arg")
      {
        const std::string type =
          json_utils::get_annotation_type_name(var_node["annotation"]);
        return rebinds_param_type(var_name, type) ? "" : type;
      }
      // Handle generic type annotations like list[int] (Subscript nodes)
      else if (
        var_node["annotation"].contains("_type") &&
        var_node["annotation"]["_type"] == "Subscript" &&
        var_node["annotation"].contains("value") &&
        var_node["annotation"]["value"].contains("id"))
      {
        return subscript_annotation_type(var_node["annotation"]);
      }
      // Handle simple type annotations like int, str (Name nodes)
      else if (var_node["annotation"].contains("id"))
      {
        std::string base_type =
          var_node["annotation"]["id"].template get<std::string>();
        // If annotation is just "list"/"dict"/"set" without element type, try
        // to infer from value
        if (
          (base_type == "list" || base_type == "dict" || base_type == "set") &&
          var_node.contains("value") && !var_node["value"].is_null())
        {
          const std::string full_type =
            container_literal_type(base_type, var_node["value"]);
          if (!full_type.empty())
            return full_type;
        }
        return refine_any_from_value(base_type, var_node);
      }
    }

    if (
      !var_node.empty() && var_node.contains("value") &&
      !var_node["value"].is_null())
    {
      // A name bound to an *empty* list literal loses its element type. This
      // is how list comprehensions lower (`tmp = []; tmp.append(elt)`), so
      // recover `list[T]` from the first append before falling back to the
      // bare `list` the empty literal would otherwise yield (issue #5022).
      if (is_empty_list_literal(var_node))
      {
        std::string recovered = recover_list_type_from_appends(var_name);
        if (!recovered.empty())
          return recovered;
      }

      std::string inferred_type = get_argument_type(var_node["value"]);
      if (!inferred_type.empty())
        return inferred_type;
    }
  }
  else if (arg["_type"] == "BinOp")
  {
    // For binary operations, try to infer from operands. Resolve them in the
    // enclosing function first, so a parameter is not typed by a module global
    // of the same name.
    Json dummy_stmt = {{"value", arg}};
    const Json func =
      json_utils::try_find_function(ast_["body"], get_current_func_name());
    return operator_result_type(
      arg,
      get_type_from_binary_expr(dummy_stmt, func.empty() ? ast_ : func));
  }
  else if (arg["_type"] == "List")
  {
    // Handle list literals like [-5, 1, 3, 5, 7, 10]
    return get_list_type_from_literal(arg);
  }
  else if (arg["_type"] == "Dict")
  {
    // Infer dict[K, V] from a literal so callers passing e.g. {"a": [3]}
    // give the parameter a fully parameterized annotation. Without the
    // value type, a nested value like list[int] cannot be resolved at the
    // subscript site and arithmetic on it crashes (#4830). Only upgrade to
    // the generic form when both key and value types are determined and
    // homogeneous; otherwise keep the bare "dict" fallback.
    // Dict unpacking ({**other}) yields a null entry in "keys"; such
    // entries are not inferable, so any of them forces the bare fallback.
    auto all_objects = [](const Json &arr) {
      for (const auto &e : arr)
        if (!e.is_object())
          return false;
      return true;
    };

    if (
      arg.contains("keys") && arg["keys"].is_array() && !arg["keys"].empty() &&
      arg.contains("values") && arg["values"].is_array() &&
      !arg["values"].empty() && all_objects(arg["keys"]) &&
      all_objects(arg["values"]))
    {
      std::string key_type = get_argument_type(arg["keys"][0]);
      std::string value_type = get_argument_type(arg["values"][0]);
      if (!key_type.empty() && !value_type.empty())
      {
        bool homogeneous = true;
        for (size_t i = 1; i < arg["keys"].size(); ++i)
          if (get_argument_type(arg["keys"][i]) != key_type)
          {
            homogeneous = false;
            break;
          }
        for (size_t i = 1; homogeneous && i < arg["values"].size(); ++i)
          if (get_argument_type(arg["values"][i]) != value_type)
          {
            homogeneous = false;
            break;
          }
        if (homogeneous)
          return "dict[" + key_type + ", " + value_type + "]";
      }
    }
    return "dict";
  }
  else if (arg["_type"] == "Set")
    return "set";
  else if (arg["_type"] == "Tuple")
  {
    // Spell out the element types when every one of them is known. A bare
    // "tuple" leaves a parameter that receives this value unannotated, and
    // the converter then guesses it is a list (GitHub #7359).
    if (arg.contains("elts") && arg["elts"].is_array() && !arg["elts"].empty())
    {
      std::string params;
      for (const auto &elt : arg["elts"])
      {
        const std::string elt_type = get_argument_type(elt);
        if (elt_type.empty() || elt_type == "Any")
        {
          params.clear();
          break;
        }
        if (!params.empty())
          params += ", ";
        params += elt_type;
      }
      if (!params.empty())
        return "tuple[" + params + "]";
    }
    return "tuple";
  }
  else if (arg["_type"] == "BoolOp")
  {
    if (arg.contains("values") && arg["values"].is_array())
    {
      // and/or evaluates to one of its operands, so operands of one type
      // give that type, and containers of one kind (list, list[int]) that
      // kind.
      std::set<std::string> operand_types;
      std::set<std::string> operand_bases;
      for (const auto &val : arg["values"])
      {
        const std::string t = get_argument_type(val);
        operand_types.insert(t);
        operand_bases.insert(t.substr(0, t.find('[')));
      }
      if (operand_types.size() == 1 && !operand_types.begin()->empty())
        return *operand_types.begin();
      // A str next to another type: the value is either operand, not a bool.
      if (operand_types.size() > 1 && operand_types.contains("str"))
        return "Any";
      static const std::set<std::string> containers = {
        "list", "dict", "set", "tuple"};
      if (operand_bases.size() == 1 && containers.contains(*operand_bases.begin()))
        return *operand_bases.begin();

      for (const auto &val : arg["values"])
      {
        if (
          val.contains("_type") && val["_type"] == "Call" &&
          val.contains("func") && val["func"].contains("_type") &&
          val["func"]["_type"] == "Name" && val["func"].contains("id"))
        {
          auto it = builtin_functions().find(val["func"]["id"]);
          if (it != builtin_functions().end())
            return it->second;
        }
      }
      // `x and y` and `x or y` give one of their operands, so lists give a
      // list, not a bool (#9742).
      std::string list_type;
      bool all_lists = true;
      for (const auto &val : arg["values"])
      {
        const std::string type = get_argument_type(val);
        // A list or None is held as a nullable list.
        if (type.empty() || type == "NoneType")
          continue;
        if (
          !type.starts_with("list") ||
          (!list_type.empty() && type != list_type))
          all_lists = false;
        else
          list_type = type;
      }
      if (all_lists && !list_type.empty())
        return list_type;
      // An Optional[T] next to T: an `or` ending in a T gives a T, and any
      // other may give the Optional operand itself.
      for (const char *scalar : {"int", "float", "bool", "str"})
        if (
          operand_types ==
          std::set<std::string>{scalar, "Optional[" + std::string(scalar) + "]"})
          return arg["op"].value("_type", "") == "Or" &&
                     get_argument_type(arg["values"].back()) == scalar
                   ? scalar
                   : "Optional[" + std::string(scalar) + "]";
      return python_annotation_utils::boolop_numeric_type(operand_types);
    }
    return "bool";
  }
  else if (arg["_type"] == "IfExp")
  {
    // Only literal arms: a name's inferred type can hide a run-time str.
    const std::function<bool(const Json &)> is_literal = [&](const Json &e) {
      const std::string kind = e.value("_type", "");
      return kind == "Constant" ||
             (kind == "IfExp" && is_literal(e["body"]) &&
              is_literal(e["orelse"]));
    };
    const std::string body_type = get_argument_type(arg["body"]);
    if (is_literal(arg) && body_type == get_argument_type(arg["orelse"]))
      return body_type;
  }
  else if (arg["_type"] == "Call")
    return get_call_type(arg);
  else if (arg["_type"] == "Attribute")
    return get_attribute_type(arg);

  return ""; // Cannot determine type
}

/// The declared type of `obj.attr`, where `obj` is a name bound to, or a call
/// returning, an instance of a class defined in the program, or empty. Without
/// it an unannotated parameter that receives `obj.attr` stays `void *` (#8672).
template <class Json>
std::string python_annotation<Json>::get_attribute_type(const Json &arg)
{
  const Json &obj = arg["value"];
  const std::string obj_kind = obj.value("_type", "");
  if (
    obj_kind != "Call" &&
    (obj_kind != "Name" ||
     is_rebound_in_scope(obj["id"].template get<std::string>())))
    return "";

  const bool is_self =
    obj_kind == "Name" && obj["id"] == "self" && !current_class_name_.empty();
  return class_attribute_type(
    is_self ? current_class_name_ : get_argument_type(obj),
    arg["attr"].template get<std::string>(),
    is_self);
}

/// The declared type of attribute `attr` on an instance of class `cls`, read
/// from `cls` and its bases, or empty.
template <class Json>
std::string python_annotation<Json>::class_attribute_type(
  const std::string &cls,
  const std::string &attr,
  bool constructed_only)
{
  for (const std::string &ancestor : get_class_ancestors(cls))
  {
    const Json class_node = json_utils::find_class(ast_["body"], ancestor);
    if (class_node.empty())
      return "";
    const Json annotation = json_utils::find_attr_annotation(class_node, attr);
    if (!annotation.empty())
      return constructed_only ? ""
                              : json_utils::render_annotation_type(annotation);
    // An unannotated `self.attr = C()` types it as C only when nothing else
    // in the program stores to `.attr` on an instance that could be this one.
    const std::string constructed =
      json_utils::constructed_attr_class(class_node, attr);
    if (
      constructed.empty() ||
      json_utils::find_class(ast_["body"], constructed).empty() ||
      json_utils::count_attr_stores(ast_, attr, true) != 0)
      continue;
    const auto cls_ancestors = get_class_ancestors(cls);
    std::size_t self_stores = 0;
    for (const Json &node : ast_["body"])
    {
      if (node.value("_type", "") != "ClassDef")
        continue;
      const std::string name = node["name"].template get<std::string>();
      const auto ancestors = get_class_ancestors(name);
      const bool is_base =
        std::find(cls_ancestors.begin(), cls_ancestors.end(), name) !=
        cls_ancestors.end();
      const bool is_derived =
        std::find(ancestors.begin(), ancestors.end(), cls) != ancestors.end();
      if (is_base || is_derived)
        self_stores += json_utils::count_attr_stores(node, attr, false);
    }
    if (self_stores == 1)
      return constructed;
  }
  return "";
}

/// Whether @p node stores to an attribute named @p attr on an instance of the
/// class being typed. A copy of the class (@p in_copy) stores into `self` only
/// on its own instances.
template <class Json>
static bool
stores_attribute(const Json &node, const std::string &attr, bool in_copy)
{
  if (
    node.value("_type", "") != "Attribute" || node.value("attr", "") != attr ||
    (node.contains("ctx") && node["ctx"].value("_type", "") == "Load"))
    return false;
  return !in_copy || !node["value"].is_object() ||
         node["value"].value("id", "") != "self";
}

/// Counts the nodes under @p node that may store to an attribute named
/// @p attr, a `setattr` call or a `__class__` read, and the uses of @p name
/// outside annotations.
template <class Json>
static void count_attr_writers(
  const Json &node,
  const std::string &attr,
  const std::string &name,
  size_t &stores,
  size_t &name_reads,
  const std::set<const Json *> &copies,
  bool in_copy = false)
{
  if (node.is_array())
  {
    for (const Json &child : node)
      count_attr_writers(
        child, attr, name, stores, name_reads, copies, in_copy);
    return;
  }
  if (!node.is_object())
    return;
  in_copy |= copies.count(&node) != 0;
  const std::string type = node.value("_type", "");
  if (
    stores_attribute(node, attr, in_copy) ||
    (type == "Attribute" && node.value("attr", "") == "__class__") ||
    (type == "Name" && node.value("id", "") == "setattr"))
    ++stores;
  if (type == "Name" && node.value("id", "") == name)
    ++name_reads;
  for (auto it = node.begin(); it != node.end(); ++it)
    if (it.key() != "annotation" && it.key() != "returns")
      count_attr_writers(
        it.value(), attr, name, stores, name_reads, copies, in_copy);
}

/// How many times the AST node @p node itself binds or declares @p name.
template <class Json>
static size_t own_bindings(const Json &node, const std::string &name)
{
  const std::string kind = node.value("_type", "");
  if (kind == "Global" || kind == "Nonlocal")
    return std::count(node["names"].begin(), node["names"].end(), name);
  if (kind == "alias")
    return (node["asname"].is_string() ? node["asname"] : node["name"]) == name;
  const bool is_def = kind == "FunctionDef" || kind == "AsyncFunctionDef" ||
                      kind == "ClassDef";
  const bool stored =
    kind == "Name" && node.contains("ctx") &&
    node["ctx"].value("_type", "") != "Load" && node.value("id", "") == name;
  return stored || (kind == "arg" && node.value("arg", "") == name) ||
         (is_def && node.value("name", "") == name);
}

/// How many places in @p node bind or declare @p name, in any scope.
template <class Json>
static size_t binding_count(const Json &node, const std::string &name)
{
  if (!node.is_structured())
    return 0;
  size_t count = node.is_object() ? own_bindings(node, name) : 0;
  for (const Json &child : node)
    count += binding_count(child, name);
  return count;
}

/// Whether @p arg, passed at a constructor call, holds a @p type wherever the
/// call is: a literal of that type, or a name bound once in the module, by a
/// top-level assignment whose value has that type.
template <class Json>
bool python_annotation<Json>::argument_has_type(
  const Json &arg,
  const std::string &type)
{
  if (arg.value("_type", "") == "Constant")
    return get_argument_type(arg) == type;
  if (
    arg.value("_type", "") != "Name" ||
    binding_count(ast_, arg["id"].template get<std::string>()) != 1)
    return false;
  for (const Json &stmt : ast_["body"])
  {
    const std::string kind = stmt.value("_type", "");
    const Json *target = kind == "Assign" && stmt["targets"].size() == 1
                           ? &stmt["targets"][0]
                         : kind == "AnnAssign" ? &stmt["target"]
                                               : nullptr;
    if (
      !target || target->value("_type", "") != "Name" ||
      (*target)["id"] != arg["id"] || stmt["value"].is_null())
      continue;
    const std::string saved = current_func_name_context_;
    current_func_name_context_.clear();
    const std::string value_type = get_argument_type(stmt["value"]);
    current_func_name_context_ = saved;
    return value_type == type;
  }
  return false;
}

/// The declared type of `self.attr` in a method of the class being annotated,
/// or empty. An unannotated attribute takes the type of its first
/// constructor call, so the type is given only when the attribute is stored
/// once, by `__init__` of a class used only in plain calls, from a literal of
/// that type or from a parameter that every call passes such a value.
template <class Json>
std::string python_annotation<Json>::self_attribute_type(const Json &node)
{
  if (
    node.value("_type", "") != "Attribute" ||
    node["value"].value("_type", "") != "Name" ||
    node["value"].value("id", "") != "self" || current_class_name_.empty() ||
    is_rebound_in_scope("self"))
    return "";
  const std::string attr = node["attr"].template get<std::string>();
  for (const std::string &cls : get_class_ancestors(current_class_name_))
  {
    const Json class_node = json_utils::find_class(ast_["body"], cls);
    if (class_node.empty())
      return "";
    const Json value = python_annotation_parser::find_self_attr_init_rhs(
      cls, attr, ast_["body"]);
    if (value.empty())
      continue;
    size_t stores = 0;
    size_t name_reads = 0;
    count_attr_writers(
      ast_["body"],
      attr,
      cls,
      stores,
      name_reads,
      json_utils::class_copies_of(ast_, cls));
    const Json annotation = json_utils::find_attr_annotation(class_node, attr);
    const std::vector<Json> calls = find_function_calls(cls, ast_["body"]);
    if (stores != 1 || annotation.empty() || calls.size() != name_reads)
      return "";
    const std::string type = json_utils::render_annotation_type(annotation);
    if (value.value("_type", "") == "Constant")
      return get_argument_type(value) == type ? type : "";
    if (value.value("_type", "") != "Name")
      return "";

    const Json init =
      json_utils::try_find_function(class_node["body"], "__init__");
    const Json &params = init["args"]["args"];
    size_t index = 0;
    while (index < params.size() && params[index]["arg"] != value["id"])
      ++index;
    if (index == 0 || index == params.size())
      return "";
    for (const Json &call : calls)
    {
      if (
        !call["keywords"].empty() || call["args"].size() < index ||
        !argument_has_type(call["args"][index - 1], type))
        return "";
      for (const Json &arg : call["args"])
        if (arg.value("_type", "") == "Starred")
          return "";
    }
    return type;
  }
  return "";
}

/// The type of a binary operand, with `self.attr` read from the class.
template <class Json>
std::string python_annotation<Json>::get_operand_type(const Json &node)
{
  const std::string type = get_argument_type(node);
  return type.empty() ? self_attribute_type(node) : type;
}

/// The argument @p item_arg picks from the first call under @p node for which
/// it picks one; empty when there is none.
template <class Json, class ItemArg>
static Json find_first_item_arg(const Json &node, const ItemArg &item_arg)
{
  if (node.is_object() && node.value("_type", std::string()) == "Call")
  {
    Json found = item_arg(node);
    if (!found.empty())
      return found;
  }
  if (node.is_object() || node.is_array())
    for (const auto &child : node)
    {
      Json found = find_first_item_arg(child, item_arg);
      if (!found.empty())
        return found;
    }
  return Json();
}

template <class Json>
static bool names(const Json &node, const std::string &name)
{
  return node.is_object() && node.value("_type", std::string()) == "Name" &&
         node.value("id", std::string()) == name;
}

/// The argument of @p call when it is `<name>.<method>(arg)`, else empty.
template <class Json>
static Json append_arg(
  const Json &call,
  const std::string &name,
  const std::string &method = "append")
{
  const Json &func = call["func"];
  if (
    func.value("_type", std::string()) == "Attribute" &&
    func.value("attr", std::string()) == method &&
    names(func["value"], name) && call["args"].size() == 1)
    return call["args"][0];
  return Json();
}

// Recursively search a statement subtree for the first
// ``<name>.append(arg)`` call and return its argument node. Returns an
// empty Json when no such append exists. Used to recover the element
// type of an empty list literal (issue #3239).
template <class Json>
static Json find_first_append_arg(const Json &node, const std::string &name)
{
  return find_first_item_arg(
    node, [&name](const Json &call) { return append_arg(call, name); });
}

template <class Json>
bool python_annotation<Json>::list_gains_other_type(
  const std::string &name,
  const std::string &element_type,
  const Json &body)
{
  const Json other = find_first_item_arg(body, [&](const Json &call) {
    const Json item = append_arg(call, name);
    if (item.empty())
      return Json();
    const std::string type = get_argument_type(item);
    return !type.empty() && type != element_type ? item : Json();
  });
  return !other.empty();
}

/// The item of the first `heappush(<name>, x)` under @p node, or empty.
template <class Json>
static Json find_first_heappush_arg(const Json &node, const std::string &name)
{
  return find_first_item_arg(node, [&name](const Json &call) {
    const Json &args = call["args"];
    if (
      names(call["func"], "heappush") && args.size() == 2 &&
      names(args[0], name))
      return args[1];
    return Json();
  });
}

// Method to get the full type of a list literal
template <class Json>
std::string
python_annotation<Json>::get_list_type_from_literal(const Json &list_arg)
{
  if (!list_arg.contains("elts") || list_arg["elts"].empty())
  {
    log_warning(
      "Empty or malformed list literal detected. Using 'list[int]' as "
      "default ({}:{})",
      python_filename_,
      current_line_);
    return "list"; // Default fallback
  }

  // Get the type of the first element
  std::string element_type = get_argument_type(list_arg["elts"][0]);

  // An inner list left untyped above leaves the outer one to its call sites
  if (element_type.empty() && list_arg["elts"][0].value("_type", "") == "List")
    return "";

  if (element_type.empty())
  {
    log_warning(
      "Could not determine list element type. Using 'list[int]' as fallback "
      "({}:{})",
      python_filename_,
      current_line_);
    return "list[int]"; // Fallback for numeric contexts
  }

  // Check if all elements have the same type, tracking numeric promotion.
  // In Python an int/float mix promotes to float (e.g. [4.0, 3] is
  // list[float]), so a single leading int must not truncate the float elements.
  auto is_numeric = [](const std::string &t) {
    return t == "int" || t == "float" || t == "bool";
  };
  bool all_numeric = is_numeric(element_type);
  bool saw_float = element_type == "float";
  bool mixed = false;

  for (size_t i = 1; i < list_arg["elts"].size(); ++i)
  {
    std::string current_type = get_argument_type(list_arg["elts"][i]);
    // An element of unknown type, such as a function, beside an inner list
    // need not be a list (#10691).
    if (current_type.empty() && element_type.starts_with("list"))
      return "";
    if (current_type.empty())
      continue;
    saw_float |= current_type == "float";
    all_numeric &= is_numeric(current_type);

    if (current_type != element_type)
    {
      mixed = true;
      // Tuples of differing shape have no common element type: unlike a list
      // element, a tuple parameter is a concrete struct, so neither widening
      // the spelling nor the int fallback below would match what the caller
      // passes. Report no inference instead (GitHub #7359).
      if (
        element_type.starts_with("tuple") ||
        current_type.starts_with("tuple"))
        return "";
      // Nor does a list element beside a scalar, or a str beside another
      // type: claiming list[int] reads the inner list or the str as an int
      // (#8472, #8670). The converter types such a parameter from its call
      // sites instead.
      if (
        element_type.starts_with("list") !=
          current_type.starts_with("list") ||
        (element_type == "str") != (current_type == "str"))
        return "";
      // An empty inner list is spelled a bare "list", which the list[T]
      // beside it refines; "list" is a prefix of it, so std::max picks it.
      if (element_type == "list" || current_type == "list")
      {
        element_type = std::max(element_type, current_type);
        continue;
      }
      // Other non-numeric heterogeneity (e.g. None vs int) has no common
      // element type we can represent, so keep the historical int fallback.
      if (!all_numeric)
      {
        log_warning(
          "Mixed types detected in list literal: {} vs {}. Using 'list[int]' "
          "as fallback ({}:{})",
          element_type,
          current_type,
          python_filename_,
          current_line_);
        return "list[int]";
      }
    }
  }

  // All elements numeric: promote an int/float mix to float (Python widens int
  // to float). Any other numeric mix (e.g. int/bool) keeps the int fallback.
  if (mixed && all_numeric)
    return saw_float ? "list[float]" : "list[int]";

  // Return the full generic type notation
  return "list[" + element_type + "]";
}

/// Element type of `name[...]` when `name` is annotated as a bare `list`.
/// A comprehension's result list is `[]` filled by appends, so the appends
/// name the element type (#8630).
template <class Json>
std::string python_annotation<Json>::bare_list_subscript_type(
  const Json &var_node,
  const std::string &var_name,
  bool is_slice)
{
  if (!is_empty_list_literal(var_node))
  {
    const std::string through_alias =
      comprehension_alias_subscript_type(var_node, var_name, is_slice);
    if (!through_alias.empty())
      return through_alias;
    return homogeneous_literal_subscript_type(var_node, var_name, is_slice);
  }
  const std::string elem =
    subscript_result_type(recover_list_type_from_appends(var_name), is_slice);
  return elem.empty() ? "Any" : elem;
}

/// Element type of `name[...]` when @p var_node is `name = tmp`, the result
/// list of a comprehension (#11144), and every use of `name` in the function
/// keeps that type. "" otherwise.
template <class Json>
std::string python_annotation<Json>::comprehension_alias_subscript_type(
  const Json &var_node,
  const std::string &var_name,
  bool is_slice)
{
  const Json &value = var_node.value("value", Json());
  if (
    current_func == nullptr || !value.is_object() ||
    value.value("_type", "") != "Name" ||
    value.value("id", "").rfind("ESBMC_listcomp_", 0) != 0)
    return "";
  const std::string tmp = value["id"].template get<std::string>();
  if (!is_empty_list_literal(find_var_node_for_inference(tmp)))
    return "";
  const std::string elem =
    subscript_result_type(recover_list_type_from_appends(tmp), false);
  if (
    elem.empty() || elem == "Any" ||
    !keeps_element_type((*current_func)["body"], var_name, elem))
    return "";
  return is_slice ? "list[" + elem + "]" : elem;
}

/// The type of @p value stored into an item of the list @p name, whose
/// elements are @p elem: for a method called on one of its elements, what the
/// method returns, provided no class deriving from @p elem overrides it.
template <class Json>
std::string python_annotation<Json>::stored_element_type(
  const Json &value,
  const std::string &name,
  const std::string &elem)
{
  const Json &func = value.value("func", Json());
  const Json &receiver =
    func.is_object() ? func.value("value", Json()) : Json();
  if (
    value.value("_type", "") != "Call" ||
    func.value("_type", "") != "Attribute" ||
    receiver.value("_type", "") != "Subscript" ||
    receiver["value"].value("_type", "") != "Name" ||
    receiver["value"].value("id", "") != name)
    return get_argument_type(value);

  const std::string method = func["attr"].template get<std::string>();
  for (const Json &stmt : ast_["body"])
  {
    if (stmt.value("_type", "") != "ClassDef" || stmt["name"] == elem)
      continue;
    const std::vector<std::string> bases =
      get_class_ancestors(stmt["name"].template get<std::string>());
    if (
      std::find(bases.begin(), bases.end(), elem) != bases.end() &&
      !json_utils::try_find_function(stmt["body"], method).empty())
      return "";
  }
  for (const std::string &cls : get_class_ancestors(elem))
  {
    const Json class_node = json_utils::find_class(ast_["body"], cls);
    if (class_node.empty())
      return "";
    const Json def = json_utils::try_find_function(class_node["body"], method);
    if (!def.empty())
      return method_return_type(def, cls);
  }
  return "";
}

/// Whether every use of the list @p name under @p node reads an item, binds
/// the name, or stores an item of type @p elem, so its elements stay @p elem.
template <class Json>
bool python_annotation<Json>::keeps_element_type(
  const Json &node,
  const std::string &name,
  const std::string &elem)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    const auto indexes = [&](const Json &n) {
      return n.value("_type", "") == "Subscript" &&
             n["value"].value("_type", "") == "Name" &&
             n["value"].value("id", "") == name;
    };
    if (
      kind == "AnnAssign" && node["target"].value("_type", "") == "Name" &&
      node["target"]["id"] == name)
      return keeps_element_type(node["value"], name, elem);
    if (kind == "Assign" && node["targets"].size() == 1)
    {
      const Json &target = node["targets"][0];
      if (target.value("_type", "") == "Name" && target["id"] == name)
        return keeps_element_type(node["value"], name, elem);
      if (indexes(target))
        return stored_element_type(node["value"], name, elem) == elem &&
               keeps_element_type(target["slice"], name, elem) &&
               keeps_element_type(node["value"], name, elem);
    }
    if (indexes(node) && node["ctx"].value("_type", "") == "Load")
      return keeps_element_type(node["slice"], name, elem);
    if (kind == "Name" && node.value("id", "") == name)
      return false;
  }
  for (const Json &child : node)
    if (child.is_structured() && !keeps_element_type(child, name, elem))
      return false;
  return true;
}

/// Whether every read of @p name under @p node indexes it (`name[i]`), so no
/// store, method call or alias can change the elements it holds.
template <class Json>
static bool name_only_indexed(const Json &node, const std::string &name)
{
  auto is_load = [](const Json &n) {
    return n.contains("ctx") && n["ctx"].value("_type", "") == "Load";
  };
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (kind == "Name" && node.value("id", "") == name)
      return !is_load(node);
    if (
      kind == "Subscript" && node["value"].value("_type", "") == "Name" &&
      node["value"].value("id", "") == name)
      return is_load(node) && name_only_indexed(node["slice"], name);
  }
  for (const Json &child : node)
    if (child.is_structured() && !name_only_indexed(child, name))
      return false;
  return true;
}

/// Element type of `var_name[...]` when @p var_node binds it to a list literal
/// of one immutable scalar type, or "Any". The name must be bound once in its
/// scope and only ever be indexed there, so no store, method call or alias can
/// change the elements. The scope is the current function when @p var_node is
/// its only binding of the name, so no `global` or `nonlocal` declares it, and
/// the module otherwise.
template <class Json>
std::string python_annotation<Json>::homogeneous_literal_subscript_type(
  const Json &var_node,
  const std::string &var_name,
  bool is_slice)
{
  static const std::set<std::string> scalars = {"bool", "int", "float", "str"};
  const Json value = var_node.value("value", Json());
  const Json &scope =
    current_func != nullptr &&
        json_utils::count_name_bindings(*current_func, var_name) == 1 &&
        json_utils::find_var_in_function(var_name, *current_func) == var_node
      ? *current_func
      : ast_;
  if (
    !value.is_object() || value.value("_type", "") != "List" ||
    json_utils::count_name_bindings(scope, var_name) != 1 ||
    !name_only_indexed(scope, var_name))
    return "Any";
  std::string elem;
  for (const Json &e : value["elts"])
  {
    const std::string t = get_argument_type(e);
    if (!scalars.contains(t) || (!elem.empty() && t != elem))
      return "Any";
    elem = t;
  }
  return is_slice ? "list[" + elem + "]" : elem;
}

/// The comprehension and loop lowering annotate an element whose type it
/// cannot see as `Any`; the bound value may still name it (#8630).
template <class Json>
std::string python_annotation<Json>::refine_any_from_value(
  const std::string &annotated,
  const Json &var_node)
{
  if (
    annotated != "Any" || !var_node.contains("value") ||
    var_node["value"].is_null())
    return annotated;
  const std::string value_type = get_argument_type(var_node["value"]);
  return value_type.empty() ? annotated : value_type;
}

/// Whether @p type is spelled from int, float, str, bool and tuple alone.
static bool is_builtin_scalar_or_tuple(const std::string &type)
{
  static const std::set<std::string> builtins = {
    "int", "float", "str", "bool", "tuple"};
  std::string word;
  for (const char c : type + ",")
  {
    if (c != '[' && c != ']' && c != ',' && c != ' ')
    {
      word += c;
      continue;
    }
    if (!word.empty() && !builtins.contains(word))
      return false;
    word.clear();
  }
  return !type.empty();
}

/// `list[T]` for an empty list @p var_name whose first item stored under
/// @p body is a `heappush` of a T, heapq's imported by name. The heapq model
/// appends in its own module, where the converter cannot record the caller's
/// element type, so the annotation is the only place it can come from. A T
/// naming a class is left out: the annotation would name it before its
/// definition. `heapq.heappush` is left out too: a heap of tuples it fills
/// can read back wrong elements even when annotated by hand. "" otherwise.
template <class Json>
std::string python_annotation<Json>::heap_list_type(
  const Json &body,
  const std::string &var_name)
{
  if (
    !json_utils::is_imported_from(ast_, "heapq", "heappush") ||
    !json_utils::try_find_function(ast_["body"], "heappush").empty() ||
    !find_first_append_arg(body, var_name).empty())
    return "";
  const Json item = find_first_heappush_arg(body, var_name);
  if (item.empty())
    return "";
  const std::string elem_type = get_argument_type(item);
  return is_builtin_scalar_or_tuple(elem_type) ? "list[" + elem_type + "]" : "";
}

/// `list[T]` for an empty list @p var_name that grows only by `extend` calls,
/// each passing a list[T]; "" otherwise.
template <class Json>
std::string python_annotation<Json>::extend_list_type(
  const Json &body,
  const std::string &var_name)
{
  std::string type;
  const Json other = find_first_item_arg(body, [&](const Json &call) {
    const Json item = append_arg(call, var_name, "extend");
    if (item.empty())
      return Json();
    const std::string item_type = get_argument_type(item);
    if (
      !item_type.starts_with("list[") || item_type == "list[Any]" ||
      (!type.empty() && item_type != type))
      return item;
    type = item_type;
    return Json();
  });
  return other.empty() ? type : "";
}

template <class Json>
std::string python_annotation<Json>::recover_list_type_from_appends(
  const std::string &var_name)
{
  // Look for `<var_name>.append(arg)` inside the enclosing function. The
  // comprehension lowering emits the empty-list init and its appends in the
  // same function body, so prefer that scope; fall back to the module body
  // for module-level comprehensions (where no current function name is set).
  const std::string &scope = get_current_func_name();
  const Json &module_body = ast_["body"];
  Json func =
    scope.empty() ? Json() : json_utils::try_find_function(module_body, scope);
  const Json &body =
    (!func.empty() && func.contains("body")) ? func["body"] : module_body;

  Json append_arg = find_first_append_arg(body, var_name);
  if (append_arg.empty())
  {
    const std::string extended = extend_list_type(body, var_name);
    return extended.empty() ? heap_list_type(body, var_name) : extended;
  }

  // Only commit to a parameterised list when the element type resolves to a
  // concrete type. An unresolved ("") or dynamic ("Any") element keeps the
  // permissive bare `list` so heterogeneous/object lists are unaffected
  // (mirrors the jpl_1 / #3239 guard in infer_type).
  std::string elem_type = get_argument_type(append_arg);
  if (elem_type.empty() || elem_type == "Any")
    return "";

  return "list[" + elem_type + "]";
}

template <class Json>
std::string python_annotation<Json>::arg_dependent_call_type(const Json &call)
{
  const std::string &func_name = call["func"]["id"];
  // hash() returns bytes only for the consensus spec's own hash(data: bytes)
  // (mirrors get_argument_type).
  if (
    func_name == "hash" && call.contains("args") && !call["args"].empty() &&
    get_argument_type(call["args"][0]) != "bytes")
    return "int";
  return func_name == "abs" ? get_builtin_call_type(call) : "";
}

template <class Json>
std::string python_annotation<Json>::get_builtin_call_type(const Json &call)
{
  const std::string &func_name = call["func"]["id"];
  // abs() of a float or a complex is a float; the table's int covers the rest.
  if (func_name == "abs" && call.contains("args") && call["args"].size() == 1)
  {
    const std::string arg_type = get_argument_type(call["args"][0]);
    if (arg_type == "float" || arg_type == "complex")
      return "float";
  }
  auto it = builtin_functions().find(func_name);
  return it != builtin_functions().end() ? it->second : func_name;
}

/// `[a] + [b]` keeps the element type both operands share, so a callee fed
/// the result is typed by it rather than by Any (#8770). The right operand may
/// also be a nondet_list builder, `_nondet_list_T(n)`, a list of T (#8843);
/// anything else is a bare list.
template <class Json>
std::string python_annotation<Json>::list_concat_type(const Json &binop)
{
  const Json &rhs = binop["right"];
  // Repeating a list keeps its element type (`[0] * n`).
  if (binop["op"]["_type"] == "Mult")
    return get_list_type_from_literal(binop["left"]);
  if (binop["op"]["_type"] != "Add")
    return "list";
  const std::string callee =
    rhs["_type"] == "Call" ? rhs["func"].value("id", "") : "";
  const std::string builder_elem =
    callee.starts_with("_nondet_list_") ? callee.substr(13) : "";
  std::string right = "list";
  if (rhs["_type"] == "List")
    right = get_list_type_from_literal(rhs);
  else if (
    builder_elem == "int" || builder_elem == "float" ||
    builder_elem == "bool" || builder_elem == "str")
    right = "list[" + builder_elem + "]";
  const std::string left = get_list_type_from_literal(binop["left"]);
  return left == right ? left : "list";
}

/// The annotation of the variable @p name as the function body sees it: a
/// local, a parameter, or a global. Empty if none.
template <class Json>
Json python_annotation<Json>::annotated_declaration(
  const std::string &name,
  const Json &body)
{
  Json decl = find_annotated_assign(name, body["body"]);
  if (decl.empty() && body.contains("args"))
    decl = find_annotated_assign(name, body["args"]["args"]);
  if (
    decl.empty() && current_func != nullptr && (*current_func).contains("args"))
    decl = find_annotated_assign(name, (*current_func)["args"]["args"]);
  if (decl.empty())
    decl = find_annotated_assign(name, ast_["body"]);
  return decl;
}

/// The type of an arithmetic expression with a list operand: `xs * n` and
/// `n * xs` repeat an annotated `xs: list[T]`, so they keep its element type.
/// Any other combination is a list of unknown elements.
template <class Json>
std::string python_annotation<Json>::array_operand_result_type(
  const Json &stmt,
  const Json &lhs,
  const Json &rhs,
  const Json &body)
{
  const Json &expr = stmt.contains("value") ? stmt["value"] : stmt;
  if (expr["op"].value("_type", "") != "Mult")
    return "list";
  for (const Json *operands : {&lhs, &rhs})
  {
    const Json &list_side = *operands;
    const Json &count = &list_side == &lhs ? rhs : lhs;
    if (
      list_side.value("_type", "") != "Name" ||
      get_argument_type(count) != "int")
      continue;
    const Json decl =
      annotated_declaration(list_side["id"].template get<std::string>(), body);
    if (decl.empty() || !decl.contains("annotation"))
      continue;
    const Json &annotation = decl["annotation"];
    const std::string spelled =
      annotation.contains("id") && annotation["id"].is_string()
        ? annotation["id"].template get<std::string>()
        : json_utils::render_annotation_type(annotation);
    if (spelled.starts_with("list["))
      return spelled;
  }
  return "list";
}

/// The type of @p binop when an operand shows that it concatenates or repeats a
/// sequence, whatever the other operand is; empty otherwise.
template <class Json>
std::string
python_annotation<Json>::sequence_operand_type(const Json &binop)
{
  const Json &lhs = binop["left"];
  const Json &rhs = binop["right"];
  const std::string op = binop["op"].value("_type", "");
  // Only a list concatenates or repeats with a list (`a + [x]`, `n * [x]`);
  // the caller keeps the element type of a list literal on the left.
  if (
    (op == "Add" || op == "Mult") && lhs["_type"] != "List" &&
    (rhs["_type"] == "List" || rhs["_type"] == "ListComp"))
    return op == "Mult" && rhs["_type"] == "List"
             ? get_list_type_from_literal(rhs)
             : "list";
  if (op != "Mult")
    return "";
  const std::string repeated = attribute_sequence_type(lhs);
  return repeated.empty() ? attribute_sequence_type(rhs) : repeated;
}

/// The type of the attribute that @p node reads when it holds a list or a
/// tuple, so that `self.xs * 2` is no number; empty otherwise.
template <class Json>
std::string
python_annotation<Json>::attribute_sequence_type(const Json &node)
{
  if (
    node.value("_type", "") != "Attribute" ||
    node["value"].value("_type", "") != "Name")
    return "";
  const std::string object = node["value"]["id"].template get<std::string>();
  if (is_rebound_in_scope(object))
    return "";
  const std::string type = class_attribute_type(
    object == "self" && !current_class_name_.empty()
      ? current_class_name_
      : get_argument_type(node["value"]),
    node["attr"].template get<std::string>());
  const std::string base = type.substr(0, type.find('['));
  if (base == "tuple" || base == "Tuple")
    return "tuple";
  return base == "list" || base == "List" ? type : "";
}

template <class Json>
std::string python_annotation<Json>::get_type_from_binary_expr(
  const Json &stmt,
  const Json &body)
{
  std::string type("");

  const Json &lhs =
    stmt.contains("value") ? stmt["value"]["left"] : stmt["left"];

  // True division (`/`) by a float literal yields float regardless of the
  // LHS arithmetic operands, covering the `a * h / 2.0` shape that
  // otherwise truncates the call-site return to long_long_int. Limited to
  // a numeric LHS (Name/BinOp/UnaryOp/int-Constant) so a complex-typed
  // dividend like `complex(6.0, 4.0) / 2.0` falls through to the LHS-type
  // path below, which correctly preserves "complex".
  if (
    stmt.contains("value") && stmt["value"].contains("op") &&
    stmt["value"]["op"].contains("_type") &&
    stmt["value"]["op"]["_type"] == "Div")
  {
    const auto &rhs = stmt["value"]["right"];
    bool rhs_is_float_literal =
      rhs.contains("_type") && rhs["_type"] == "Constant" &&
      rhs.contains("value") && rhs["value"].is_number_float();
    bool lhs_is_numeric_shape =
      lhs.contains("_type") &&
      (lhs["_type"] == "Name" || lhs["_type"] == "BinOp" ||
       lhs["_type"] == "UnaryOp" ||
       (lhs["_type"] == "Constant" && lhs.contains("value") &&
        (lhs["value"].is_number_integer() || lhs["value"].is_number_float())));
    if (
      rhs_is_float_literal && lhs_is_numeric_shape &&
      !is_array_operand(lhs, body))
      return "float";
  }

  // Python numeric-tower promotion: an arithmetic operation with a complex
  // operand yields complex (e.g. `3 + 4j`). The LHS-driven inference below only
  // detects a complex LHS (so `4j + 3` already works); a complex RHS would
  // otherwise be ignored and the result mis-typed as the LHS's int/float,
  // breaking later `.real`/`.imag` access on the assigned variable.
  {
    const Json &rhs =
      stmt.contains("value") ? stmt["value"]["right"] : stmt["right"];
    auto operand_is_complex = [&](const Json &n) -> bool {
      if (!n.is_object() || !n.contains("_type"))
        return false;
      if (n["_type"] == "Constant")
        return get_type_from_constant(n) == "complex";
      // complex(...) constructor call
      if (
        n["_type"] == "Call" && n.contains("func") && n["func"].is_object() &&
        n["func"].contains("_type") && n["func"]["_type"] == "Name" &&
        n["func"].contains("id") && n["func"]["id"] == "complex")
        return true;
      // A call into a module whose model returns complex, as cmath.exp(z)
      // in `m * cmath.exp(1j * g)` (#12386).
      return n["_type"] == "Call" && imported_call_type(n) == "complex";
    };
    if (operand_is_complex(lhs) || operand_is_complex(rhs))
      return "complex";
    // An array on either side (`2 * a`, `a / 2`) gives an array.
    if (is_array_operand(lhs, body) || is_array_operand(rhs, body))
      return array_operand_result_type(stmt, lhs, rhs, body);
    const std::string sequence =
      sequence_operand_type(stmt.contains("value") ? stmt["value"] : stmt);
    if (!sequence.empty())
      return sequence;
  }

  if (lhs["_type"] == "BinOp")
    type = get_type_from_binary_expr(lhs, body);
  else if (lhs["_type"] == "List")
    type = list_concat_type(stmt.contains("value") ? stmt["value"] : stmt);
  else if (lhs["_type"] == "Tuple")
    type = "tuple";
  // Floor division (//) operations always result in an integer value
  else if (
    stmt.contains("value") && stmt["value"]["op"]["_type"] == "FloorDiv" &&
    !is_array_operand(lhs, body))
    type = "int";
  else
  {
    // If the LHS of the binary operation is a variable, its type is retrieved
    if (lhs["_type"] == "Name")
      type = name_operand_type(lhs, body);
    else if (lhs["_type"] == "UnaryOp")
    {
      const auto &operand = lhs["operand"];
      if (operand["_type"] == "Constant")
        type = get_type_from_constant(operand);
    }
    else if (lhs["_type"] == "Subscript")
    {
      // Handle subscript operations like dp[i-1], prices[i], M[0][0], etc.
      // Delegate to the nested-aware resolver so multi-level subscripts
      // (e.g. M[0][0], whose value is itself a Subscript rather than a Name)
      // do not blindly dereference lhs["value"]["id"] (Fixes #5122).
      type = resolve_subscript_type(lhs, body);
    }
    else if (lhs["_type"] == "Call" && lhs["func"]["_type"] == "Name")
    {
      // Handle function calls in binary expressions like float("1.1") +
      // float("2.2")
      const std::optional<std::string> call_type = named_call_type(lhs, body);
      if (!call_type)
        return "";
      type = *call_type;
    }
    else if (lhs["_type"] == "Constant")
      type = get_type_from_constant(lhs);
    else if (lhs["_type"] == "Call" && lhs["func"]["_type"] == "Attribute")
      type = get_type_from_method(lhs);
    else if (lhs["_type"] == "Attribute")
    {
      // Construct full attribute name (e.g., "string.digits")
      if (lhs["value"]["_type"] == "Name" && lhs["value"].contains("id"))
      {
        std::string full_name = lhs["value"]["id"].template get<std::string>() +
                                "." + lhs["attr"].template get<std::string>();
        auto it = builtin_functions().find(full_name);
        if (it != builtin_functions().end())
          type = it->second;
      }
      // The result is typed from the left operand: only when the right one
      // is a literal or another such attribute, and a number for a number
      // (not a float that would be truncated), or an int or the same type
      // for a str or list. A negative exponent
      // gives a float, and arithmetic on a bool an int.
      const Json &value = stmt.contains("value") ? stmt["value"] : stmt;
      const std::string attr_type =
        type.empty() ? self_attribute_type(lhs) : std::string();
      const Json &rhs = value["right"];
      const std::string rhs_type = rhs.value("_type", "") == "Constant"
                                     ? get_argument_type(rhs)
                                     : self_attribute_type(rhs);
      const bool numeric = attr_type == "int" || attr_type == "float";
      const bool rhs_fits =
        numeric ? rhs_type == "int" || rhs_type == "float" || rhs_type == "bool"
                : rhs_type == "int" || rhs_type == attr_type;
      if (
        !attr_type.empty() && attr_type != "bool" && rhs_fits &&
        value["op"].value("_type", "") != "Pow")
        type = attr_type;
    }
  }

  // If still unknown, try RHS or fallback to Any for arithmetic ops
  if (type.empty())
  {
    const Json &rhs =
      stmt.contains("value") ? stmt["value"]["right"] : stmt["right"];

    if (rhs["_type"] == "Constant")
      type = get_type_from_constant(rhs);
    else if (rhs["_type"] == "Name")
      type = operand_annotation_type(find_annotated_assign(
        rhs["id"], body.contains("body") ? body["body"] : ast_["body"]));

    if (
      type.empty() && stmt.contains("value") && stmt["value"].contains("op") &&
      stmt["value"]["op"].contains("_type"))
    {
      type = "Any";
    }
  }

  if (is_str_operation(stmt, type, body))
    return "str";
  return arithmetic_result_type(stmt, type);
}

/// The type of binary operation @p binop whose left operand has type
/// @p left_type: an instance's operator calls its class's dunder, as `a + 1`
/// calls `A.__add__`, so the result has the type that method returns (#12781).
template <class Json>
std::string python_annotation<Json>::operator_result_type(
  const Json &binop,
  const std::string &left_type)
{
  if (!json_utils::is_class(left_type, ast_))
    return left_type;
  const std::string returned = user_method_type(
    left_type,
    python_converter::op_to_dunder(binop["op"].value("_type", "")));
  return returned.empty() ? left_type : returned;
}

/// Whether `+` on an untyped left operand, or `*` on an int count, has a str
/// right operand, making the result a str (#10535).
template <class Json>
bool python_annotation<Json>::is_str_operation(
  const Json &stmt,
  const std::string &left_type,
  const Json &body)
{
  const Json &expr = stmt.contains("value") ? stmt["value"] : stmt;
  if (!expr.contains("op") || !expr["op"].is_object())
    return false;
  const std::string op = expr["op"].value("_type", "");
  const bool unknown = left_type.empty() || left_type == "Any";
  const bool count = left_type == "int" || left_type == "bool";
  if (!(op == "Add" && unknown) && !(op == "Mult" && (unknown || count)))
    return false;
  const Json &rhs = expr["right"];
  const std::string rhs_kind = rhs.value("_type", "");
  if (rhs_kind == "Name")
    return name_operand_type(rhs, body) == "str";
  return rhs_kind == "Constant" && get_type_from_constant(rhs) == "str";
}

/// The type a call of a name returns, or nullopt when the name holds a
/// function whose return type is unknown, such as a decorator's parameter.
template <class Json>
std::optional<std::string>
python_annotation<Json>::named_call_type(const Json &call, const Json &body)
{
  const std::string &func_name = call["func"]["id"];
  if (type_utils::is_builtin_type(func_name) && reaches_builtin(func_name))
    return get_builtin_call_type(call);
  try
  {
    return get_function_return_type(func_name, body);
  }
  catch (std::runtime_error &)
  {
    const std::string type = function_value_return_type(call["func"], &call);
    if (!type.empty())
      return type;
    if (holds_callable_value(func_name))
      return std::nullopt;
    throw;
  }
}

/// The type of a name operand: its annotation as a local, a parameter or a
/// global, or else str when its only binding is a str. Arguments type an
/// unannotated parameter before the caller's assignments are annotated, so
/// without the last step `t1 + t2` of two str names is not a str (#10520).
template <class Json>
std::string
python_annotation<Json>::name_operand_type(const Json &name, const Json &body)
{
  const std::string id = name["id"];
  Json decl = find_annotated_assign(id, body["body"]);
  if (decl.empty() && body.contains("args"))
    decl = find_annotated_assign(id, body["args"]["args"]);
  if (
    decl.empty() && current_func != nullptr && (*current_func).contains("args"))
    decl = find_annotated_assign(id, (*current_func)["args"]["args"]);
  std::string type = operand_annotation_type(decl);
  if (type.empty())
    type = operand_annotation_type(find_annotated_assign(id, ast_["body"]));
  if (
    type.empty() && !is_rebound_in_scope(id) &&
    get_argument_type(name) == "str")
    type = "str";
  return type;
}

/// The type a declaration's annotation names, or empty. A `list[T]` or
/// `tuple[...]` gives its base: the result of `+` or `*` on one keeps the
/// container but not its element types.
template <class Json>
std::string python_annotation<Json>::operand_annotation_type(const Json &decl)
{
  if (decl.empty() || !decl.contains("annotation"))
    return "";
  const Json &annotation = decl["annotation"];
  if (annotation.contains("id") && annotation["id"].is_string())
    return annotation["id"];
  const std::string base = json_utils::get_annotation_type_name(annotation);
  const std::string base_name = base.substr(0, base.find('['));
  return base_name == "list" || base_name == "tuple" ? base_name : "";
}

template <class Json>
static std::size_t name_store_count(const Json &node, const std::string &name)
{
  if (!node.is_structured())
    return 0;
  std::size_t stores = node.is_object() &&
                       node.value("_type", std::string()) == "Name" &&
                       node.value("id", std::string()) == name &&
                       node.contains("ctx") &&
                       node["ctx"].value("_type", std::string()) != "Load";
  for (const Json &child : node)
    stores += name_store_count(child, name);
  return stores;
}

/// Whether `arg` is a result of the function `func`: a call of it, or a name
/// that `body` binds once, to such a call.
template <class Json>
static bool
is_own_result(const Json &arg, const std::string &func, const Json &body)
{
  const auto calls_func = [&func](const Json &e) {
    return e.is_object() && e.value("_type", std::string()) == "Call" &&
           e["func"].value("id", std::string()) == func;
  };
  if (calls_func(arg))
    return true;
  const std::string name = arg.value("id", std::string());
  if (
    arg.value("_type", std::string()) != "Name" ||
    name_store_count(body, name) != 1)
    return false;
  for (const Json &stmt : body)
  {
    const Json &target =
      stmt.contains("targets") ? stmt["targets"][0] : stmt.value("target", Json());
    if (
      target.is_object() && target.value("id", std::string()) == name &&
      stmt.contains("value"))
      return calls_func(stmt["value"]);
  }
  return false;
}

/// Whether `operand` is a NumPy array: a constructor or sized random call, or
/// a name annotated as the list such a call is.
template <class Json>
bool python_annotation<Json>::is_array_operand(
  const Json &operand,
  const Json &body)
{
  const std::string type = operand.value("_type", std::string());
  if (type == "Call")
    return is_numpy_array_ctor_call(operand) ||
           !numpy_random::list_annotation(
              static_cast<const nlohmann::json &>(operand),
              static_cast<const nlohmann::json &>(ast_))
              .empty();
  if (type != "Name")
    return false;
  const std::string name = operand["id"].template get<std::string>();
  Json decl = find_annotated_assign(
    name, body.contains("body") ? body["body"] : ast_["body"]);
  if (decl.empty())
    decl = find_annotated_assign(name, ast_["body"]);
  if (decl.empty() && body.contains("args"))
    decl = find_annotated_assign(name, body["args"]["args"]);
  // The annotation of a constructor's result names its element type. Another
  // binding of the name could give it another shape.
  if (
    decl.contains("value") && decl["value"].is_object() &&
    is_numpy_array_ctor_call(decl["value"]) && body.contains("body") &&
    name_store_count(body, name) == 1)
    return true;
  return operand_annotation_type(decl) == "list";
}

/// True division of an int or bool yields a float, and so does other
/// arithmetic with a float operand; other arithmetic on a bool yields an int.
/// But the type above is read from the left operand alone (`n / 2` or
/// `n * 0.5` with an int `n`, `b + b` with a bool `b`).
template <class Json>
std::string python_annotation<Json>::arithmetic_result_type(
  const Json &stmt,
  const std::string &type)
{
  static const std::set<std::string> arithmetic{
    "Add", "Sub", "Mult", "FloorDiv", "Mod", "Pow"};
  const Json &expr = stmt.contains("value") ? stmt["value"] : stmt;
  if (
    (type != "int" && type != "bool") || !expr.is_object() ||
    !expr.contains("op") || !expr["op"].is_object())
    return type;
  const std::string op = expr["op"].value("_type", "");
  if (op == "Div")
    return "float";
  if (!arithmetic.contains(op))
    return type;
  return get_operand_type(expr["right"]) == "float" ? "float" : "int";
}

template <class Json>
std::string
python_annotation<Json>::infer_lambda_return_type(const Json &lambda_elem) const
{
  const Json &lambda_body = lambda_elem["value"]["body"];
  if (lambda_body["_type"] == "BinOp")
    return "float"; // Match converter's default of double_type()
  else if (lambda_body["_type"] == "Compare")
    return "bool";
  else
    return "Any"; // Default for other lambda expressions
}

/// Whether a Union[...] slice lists None among its members.
template <class Json>
static bool union_has_none(const Json &slice)
{
  if (!slice.is_object() || !slice.contains("elts"))
    return false;
  for (const auto &elt : slice["elts"])
    if (elt.value("_type", "") == "Constant" && elt["value"].is_null())
      return true;
  return false;
}

/// The type the first top-level return of \p body gives, when it holds for
/// every return: an Any fallback says nothing, yet a caller returning this
/// call would be annotated Any and converted with an int return (#8358); a
/// None one misses a value a nested return yields (#9815).
inline std::string known_fallback_return_type(
  const std::string &fallback_type,
  const nlohmann::json &body)
{
  if (
    fallback_type == "Any" ||
    (fallback_type == "NoneType" && has_return_value(body)))
    return "";
  return fallback_type;
}

/// The type of a function with no top-level return: None, unless a nested
/// return yields a value whose type was not inferred (e.g. a function), which
/// None would mistype (#10231).
inline std::string no_top_level_return_type(const nlohmann::json &body)
{
  return has_return_value(body) ? "" : "NoneType";
}

/// Whether a function whose value returns infer \p inferred_type can take it
/// as its return annotation. With a None return too, only a list can: the
/// converter returns a list as a pointer, NULL for None, as for an
/// Optional[list] annotation. Any other type is left unannotated for the
/// converter to wrap in an Optional.
inline bool
inferred_return_holds_none(const std::string &inferred_type, bool returns_none)
{
  return !returns_none || inferred_type == "list" ||
         inferred_type.starts_with("list[");
}

template <class Json>
std::string python_annotation<Json>::get_function_return_type(
  const std::string &func_name,
  const Json &ast)
{
  // Guard against infinite recursion
  if (functions_in_analysis_.contains(func_name))
  {
    // Re-entering this branch means the self-reference is indirect, as in
    // `r = f(n - 1); return r`, where the returned name's binding calls f.
    // expr_calls_function only scans the return expression, so it does not
    // skip that return, and re-running inference here would not terminate.
    // The base-case returns supply the type.
    if (functions_reentered_.contains(func_name))
      return "";
    struct reentry_scope
    {
      std::set<std::string> &set;
      const std::string &name;
      ~reentry_scope()
      {
        set.erase(name);
      }
    } scope{functions_reentered_, func_name};
    functions_reentered_.insert(func_name);

    // Function is calling itself: try to infer from non-recursive return
    // statements
    for (const Json &elem : ast["body"])
    {
      if (elem["_type"] == "FunctionDef" && elem["name"] == func_name)
      {
        // When override flag is set, always infer instead of using annotation
        bool should_override =
          config.options.get_bool_option("override-return-annotation");

        // Check if function has explicit return type annotation
        if (
          !should_override && elem.contains("returns") &&
          !elem["returns"].is_null() && elem["returns"].contains("id"))
          return elem["returns"]["id"];

        // Try to infer from return statements (excluding recursive calls).
        // Resolve names in func_name's own scope (see the non-recursive path
        // below; GitHub #5104, #5105).
        std::string saved_rec_ctx = current_func_name_context_;
        current_func_name_context_ = func_name;
        std::string inferred =
          infer_from_return_statements(elem["body"], func_name);
        current_func_name_context_ = saved_rec_ctx;
        return inferred;
      }
    }
    return "";
  }

  // Add function to set before analysis
  functions_in_analysis_.insert(func_name);

  const std::string nondet_type = type_utils::nondet_call_type(func_name);
  if (!nondet_type.empty())
  {
    functions_in_analysis_.erase(func_name);
    return nondet_type;
  }

  // Check override flag
  bool should_override =
    config.options.get_bool_option("override-return-annotation");

  // Search for function (including nested functions) using recursive helper
  Json func_elem = find_function_recursive(func_name, ast_["body"]);

  // Also check current function scope for local nested functions
  if (func_elem.empty() && current_func != nullptr)
  {
    func_elem = find_function_recursive(func_name, (*current_func)["body"]);
  }

  // Process the found function (if any)
  if (!func_elem.empty())
  {
    // If override is set, skip annotation and go straight to inference
    if (!should_override)
    {
      // Check if function has a return type annotation first (before inferring)
      if (func_elem.contains("returns") && !func_elem["returns"].is_null())
      {
        const auto &returns = func_elem["returns"];

        // Handle different return type annotation structures
        if (returns.contains("_type"))
        {
          const std::string &return_type = returns["_type"];

          // Handle Subscript type (e.g., List[int], Dict[str, int])
          if (return_type == "Subscript")
          {
            functions_in_analysis_.erase(func_name);
            // Bare "Optional" cannot hold None; leave the target unannotated
            // so it takes the callee's resolved type (#8016). Union[T, None]
            // is the same type.
            if (
              returns.contains("value") && returns["value"].contains("id") &&
              (returns["value"]["id"] == "Optional" ||
               (returns["value"]["id"] == "Union" &&
                union_has_none(returns.value("slice", Json())))))
              return "";
            if (returns.contains("value") && returns["value"].contains("id"))
              return returns["value"]["id"];
            else
              return "Any"; // Default for complex subscript types
          }
          // Handle Constant type (e.g., None)
          else if (return_type == "Constant")
          {
            functions_in_analysis_.erase(func_name);
            if (returns.contains("value") && returns["value"].is_null())
              return "NoneType";
            else if (returns.contains("value") && returns["value"].is_string())
            {
              // Forward reference annotation: -> "float", -> "MyClass", etc.
              // Validate that the string looks like a Python identifier (or
              // dotted name) before returning it, to guard against arbitrary
              // string constants used as non-type annotations.
              std::string type_name =
                returns["value"].template get<std::string>();
              bool valid = !type_name.empty() &&
                           (std::isalpha((unsigned char)type_name[0]) ||
                            type_name[0] == '_');
              for (size_t i = 1; valid && i < type_name.size(); ++i)
                valid = std::isalnum((unsigned char)type_name[i]) ||
                        type_name[i] == '_' || type_name[i] == '.';
              if (valid)
                return type_name;
              // Not a valid identifier — treat as opaque
              return "Any";
            }
            else if (returns.contains("value"))
              return "Any"; // Other constant types
          }
          // Handle other annotation types
          else
          {
            // Try to extract id if it exists
            if (returns.contains("id"))
            {
              // If the body also has `return None` paths, the function
              // actually returns Optional[T] regardless of the annotation.
              // Return "" so the converter handles this as Optional.
              if (!inferred_return_holds_none(
                    returns["id"].template get<std::string>(),
                    has_return_none(func_elem["body"])))
              {
                functions_in_analysis_.erase(func_name);
                return "";
              }
              functions_in_analysis_.erase(func_name);
              return returns["id"];
            }
          }
        }
        // Handle case where returns exists but doesn't have expected structure
        else
        {
          log_warning(
            "Unrecognized return type annotation for function "
            "{}",
            func_name);
          functions_in_analysis_.erase(func_name);
          return "Any"; // Safe default
        }
      }
    }

    // Try to infer return type from actual return statements
    // Use recursive inference to find return types in all blocks.
    // Names in a return expression resolve in THIS function's scope, not the
    // caller's. Switch the inference context to func_name so a local variable
    // referenced by a return statement (e.g. `return v` where
    // `v = nondet_float()`) is found; otherwise the type cannot be inferred
    // and the parameter/return default to a pointer, crashing the FP backend
    // (GitHub #5104, #5105).
    std::string saved_return_ctx = current_func_name_context_;
    current_func_name_context_ = func_name;
    bool divergent = false;
    std::string inferred_type =
      infer_from_return_statements(func_elem["body"], func_name, &divergent);
    const std::string optional_return =
      returned_optional_scalar(func_elem, func_elem["body"]);
    current_func_name_context_ = saved_return_ctx;

    if (optional_return == "Optional[" + inferred_type + "]")
    {
      functions_in_analysis_.erase(func_name);
      return optional_return;
    }

    if (!inferred_type.empty() && inferred_type != "NoneType")
    {
      // Found a non-None return type; check for mixed value+None returns
      if (!inferred_return_holds_none(
            inferred_type,
            may_return_none(func_elem)))
      {
        // Mixed returns: leave unannotated so converter handles via Optional
        functions_in_analysis_.erase(func_name);
        return "";
      }
      functions_in_analysis_.erase(func_name);
      return inferred_type;
    }

    // Check top-level returns as fallback
    auto return_node = json_utils::find_return_node(func_elem["body"]);
    if (!return_node.empty())
    {
      // Branches returning incompatible types (e.g. int and str) have no
      // single type; narrowing to the first top-level return would mistype
      // the other path (#8890).
      if (divergent)
      {
        functions_in_analysis_.erase(func_name);
        return "";
      }

      std::string fallback_type;
      std::string saved_fallback_ctx = current_func_name_context_;
      current_func_name_context_ = func_name;
      try
      {
        infer_type(return_node, func_elem, fallback_type);
      }
      catch (std::runtime_error &)
      {
        // Return value type could not be inferred (e.g. call through a
        // function-pointer parameter); leave fallback_type empty.
      }
      current_func_name_context_ = saved_fallback_ctx;
      functions_in_analysis_.erase(func_name);
      return known_fallback_return_type(fallback_type, func_elem["body"]);
    }

    functions_in_analysis_.erase(func_name);
    return no_top_level_return_type(func_elem["body"]);
  }

  // Check for lambda assignments when regular function not found
  Json lambda_elem = find_lambda_in_body(func_name, ast["body"]);

  // Also check current function scope if not found globally
  if (lambda_elem.empty() && current_func != nullptr)
    lambda_elem = find_lambda_in_body(func_name, (*current_func)["body"]);

  if (!lambda_elem.empty())
  {
    functions_in_analysis_.erase(func_name);
    return infer_lambda_return_type(lambda_elem);
  }

  // Get type from imported functions
  try
  {
    if (module_manager_)
    {
      const auto &import_node =
        json_utils::find_imported_function(ast_, func_name);
      // Relative imports (`from . import helper`) carry a null module name;
      // fall through to the wildcard/builtin probes instead of feeding null
      // to get_module (which would raise an uncatchable nlohmann type_error).
      if (!import_node.contains("module") || import_node["module"].is_null())
        throw std::runtime_error("import has no resolvable module name");
      auto module = module_manager_->get_module(import_node["module"]);

      if (!module)
        throw std::runtime_error("module not found");

      // `from m import f as h` names f in m.
      const std::string name = json_utils::get_object_alias(ast_, func_name);
      // Try to get it as a function first
      try
      {
        auto func_info = module->get_function(name);

        // If return_type is empty or "NoneType", check if it's actually a class
        if (
          func_info.return_type_.empty() ||
          func_info.return_type_ == "NoneType")
        {
          // A class constructor (__init__ returns None) gives the class; a
          // function of unknown return type is no type at all (#8980).
          functions_in_analysis_.erase(func_name);
          return module->get_class(name).name_.empty()
                   ? func_info.return_type_
                   : name;
        }

        functions_in_analysis_.erase(func_name);
        return func_info.return_type_;
      }
      catch (std::runtime_error &)
      {
        // If get_function fails, it might be a class
        functions_in_analysis_.erase(func_name);
        return name;
      }
    }
  }
  catch (std::runtime_error &)
  {
  }

  // Probe wildcard imports (`from X import *`) for @p func_name when the
  // named-import lookup above missed. find_imported_function only matches
  // explicit aliases, so star-imported functions stay invisible to the
  // annotator's type inference without this fallback (GitHub #4564).
  if (std::string t = resolve_wildcard_import_func(func_name); !t.empty())
  {
    functions_in_analysis_.erase(func_name);
    return t;
  }

  // Check if the function is a built-in function
  auto it = builtin_functions().find(func_name);
  if (it != builtin_functions().end())
  {
    functions_in_analysis_.erase(func_name);
    return it->second;
  }

  // Check if the name is a class constructor
  // (e.g., A() returns an A instance)
  {
    const std::string resolved = json_utils::get_object_alias(ast_, func_name);
    if (json_utils::is_class(resolved, ast_))
    {
      functions_in_analysis_.erase(func_name);
      return resolved;
    }
  }

  // `Alias = bytes`-style constructor call (e.g. an unannotated
  // `x = Alias(3)`): resolve to the aliased builtin's name.
  {
    const Json &decl =
      json_utils::find_var_decl(func_name, get_current_func_name(), ast_);
    if (
      !decl.empty() && decl.contains("value") && decl["value"].is_object() &&
      decl["value"].value("_type", "") == "Name" &&
      decl["value"].contains("id"))
    {
      const std::string target =
        decl["value"]["id"].template get<std::string>();
      if (type_utils::is_builtin_type(target))
      {
        functions_in_analysis_.erase(func_name);
        return target;
      }
    }
  }

  functions_in_analysis_.erase(func_name);

  std::ostringstream oss;
  oss << "Function \"" << func_name << "\" not found (" << python_filename_
      << " line " << current_line_ << ")";

  throw std::runtime_error(oss.str());
}

/// Whether an `except ... as` clause under @p node binds @p name.
template <class Json>
static bool binds_handler_name(const Json &node, const std::string &name)
{
  if (
    node.is_object() && node.value("_type", "") == "ExceptHandler" &&
    node.contains("name") && node["name"] == name)
    return true;
  if (node.is_structured())
    for (const auto &child : node)
      if (binds_handler_name(child, name))
        return true;
  return false;
}

template <class Json>
std::string python_annotation<Json>::get_type_from_rhs_variable(
  const Json &element,
  const Json &body)
{
  const auto &value_type = element["value"]["_type"];

  // A str or bytes literal: the JSON value of either is a string.
  if (
    value_type == "Subscript" &&
    element["value"]["value"]["_type"] == "Constant" &&
    element["value"]["value"]["value"].is_string())
    return subscript_result_type(
      get_type_from_constant(element["value"]["value"]),
      element["value"]["slice"].value("_type", "") == "Slice");

  // Handle subscript operations (including nested ones)
  if (value_type == "Subscript")
    return resolve_subscript_type(element["value"], body);

  std::string rhs_var_name;

  if (value_type == "Name")
    rhs_var_name = element["value"]["id"];
  else if (value_type == "UnaryOp")
    rhs_var_name = element["value"]["operand"]["id"];
  else
    rhs_var_name = get_base_var_name(element["value"]["value"]);

  assert(!rhs_var_name.empty());

  auto extract_lhs_name = [](const Json &stmt) -> std::string {
    if (
      stmt.contains("_type") && stmt["_type"] == "Assign" &&
      stmt.contains("targets") && !stmt["targets"].empty() &&
      stmt["targets"][0].contains("_type") &&
      stmt["targets"][0]["_type"] == "Name" &&
      stmt["targets"][0].contains("id"))
      return stmt["targets"][0]["id"].template get<std::string>();

    if (
      stmt.contains("_type") && stmt["_type"] == "AnnAssign" &&
      stmt.contains("target") && stmt["target"].contains("_type") &&
      stmt["target"]["_type"] == "Name" && stmt["target"].contains("id"))
      return stmt["target"]["id"].template get<std::string>();

    return "";
  };

  const std::string lhs_name = extract_lhs_name(element);
  if (!lhs_name.empty() && lhs_name == rhs_var_name)
  {
    std::string lhs_type = get_type_from_lhs(lhs_name, body);
    if (!lhs_type.empty())
      return lhs_type;
    return "Any";
  }

  if (resolving_rhs_vars_.contains(rhs_var_name))
  {
    std::string lhs_type = get_type_from_lhs(rhs_var_name, body);
    if (!lhs_type.empty())
      return lhs_type;
    return "Any";
  }

  resolving_rhs_vars_.insert(rhs_var_name);
  struct erase_guardt
  {
    std::set<std::string> &vars;
    std::string key;
    ~erase_guardt()
    {
      vars.erase(key);
    }
  } erase_guard{resolving_rhs_vars_, rhs_var_name};

  // Find RHS variable declaration in the current scope (e.g.: while/if block)
  Json rhs_node = find_annotated_assign(rhs_var_name, body["body"]);

  // Try to infer variable from current scope
  if (rhs_node.empty())
  {
    auto var = json_utils::get_var_node(rhs_var_name, body);
    std::string type;
    if (infer_type(var, body, type) == InferResult::OK && !type.empty())
      return type;
  }

  // Find RHS variable declaration in the current function
  if (rhs_node.empty() && current_func)
    rhs_node = find_annotated_assign(rhs_var_name, (*current_func)["body"]);

  // Check current function scope for function parameters
  if (
    rhs_node.empty() && current_func != nullptr &&
    (*current_func).contains("args"))
  {
    rhs_node =
      find_annotated_assign(rhs_var_name, (*current_func)["args"]["args"]);
    // Also search keyword-only args
    if (rhs_node.empty() && (*current_func)["args"].contains("kwonlyargs"))
      rhs_node = find_annotated_assign(
        rhs_var_name, (*current_func)["args"]["kwonlyargs"]);
  }

  // Find RHS variable in the current function args
  if (rhs_node.empty() && body.contains("args"))
  {
    rhs_node = find_annotated_assign(rhs_var_name, body["args"]["args"]);
    // Also search keyword-only args
    if (rhs_node.empty() && body["args"].contains("kwonlyargs"))
      rhs_node =
        find_annotated_assign(rhs_var_name, body["args"]["kwonlyargs"]);
  }

  // Closure capture: fall back to the enclosing function before the
  // global scope. Matches the args-then-body order used in
  // find_var_node_for_inference.
  if (rhs_node.empty() && parent_func != nullptr)
  {
    if (
      (*parent_func).contains("args") &&
      (*parent_func)["args"].contains("args"))
    {
      rhs_node =
        find_annotated_assign(rhs_var_name, (*parent_func)["args"]["args"]);
      if (rhs_node.empty() && (*parent_func)["args"].contains("kwonlyargs"))
        rhs_node = find_annotated_assign(
          rhs_var_name, (*parent_func)["args"]["kwonlyargs"]);
    }

    if (rhs_node.empty())
      rhs_node = find_annotated_assign(rhs_var_name, (*parent_func)["body"]);
  }

  // Find RHS variable node in the global scope
  if (rhs_node.empty())
    rhs_node = find_annotated_assign(rhs_var_name, ast_["body"]);

  if (rhs_node.empty())
  {
    // Defensive fallback: when the RHS names a Python iterable-producing
    // builtin (e.g. `alias = range`), there is no AST declaration to find.
    // Return the builtin's mapped type so a bare RHS does not abort type
    // inference. Each entry below is safe because `builtin_functions`
    // maps it to its own name as the call-result type tag
    // ("range" -> "range", ...), which is also a workable placeholder for
    // the callable. Do NOT extend this set without verifying the same
    // property -- adding e.g. "iter" would return "iterator" as the type
    // of the callable itself, which is wrong. ("reversed" is intentionally
    // absent: it maps to "list" -- its call-result type, like "sorted" --
    // not to a self-named callable placeholder.)
    static const std::unordered_set<std::string> iterable_builtins = {
      "range", "enumerate", "zip"};
    if (iterable_builtins.contains(rhs_var_name))
      return builtin_functions().at(rhs_var_name);

    // A class or a builtin type name bound to a name is a class object; the
    // converter gives both the same representation (#7549). The module-level
    // pass recognises the builtin names on its own, but a class body and a
    // default argument reach inference only through here.
    if (
      json_utils::is_class(rhs_var_name, ast_) ||
      type_utils::is_type_identifier(rhs_var_name) ||
      type_utils::is_python_exceptions(rhs_var_name))
      return "type";

    // A name read from an import is left to the converter, which types it as
    // it does the name used directly (#8366).
    if (reads_import(rhs_var_name, element["value"]))
      return "";

    // An `except ... as` name is left to the converter, which types it as it
    // does in a function body, where handlers are not annotated (#11467).
    if (binds_handler_name(ast_["body"], rhs_var_name))
      return "";

    const auto &lineno = element["lineno"].template get<int>();

    std::ostringstream oss;
    oss << "Type inference failed at line " << lineno;
    oss << ". Variable " << rhs_var_name << " not found";

    throw std::runtime_error(oss.str());
  }

  if (value_type == "Subscript")
  {
    // Check if annotation exists and is not null before accessing
    if (
      rhs_node.contains("annotation") && !rhs_node["annotation"].is_null() &&
      rhs_node["annotation"].contains("id"))
    {
      // Get the type of the variable being subscripted
      const std::string &var_type = rhs_node["annotation"]["id"];

      // Handle string subscript: str[index] returns str
      if (var_type == "str")
        return "str";
      // Handle list subscript: use existing logic
      else if (var_type == "list")
      {
        if (!rhs_node["value"].is_null())
          return get_list_subtype(rhs_node["value"]);
        else
          return "Any"; // Default for unknown list element types
      }
      // Handle other subscript operations
      else
        return "Any"; // Default for unknown subscript types
    }
    else
      return "Any"; // Default for unknown subscript types when annotation is
                    // missing
  }

  if (
    rhs_node.contains("annotation") && !rhs_node["annotation"].is_null() &&
    rhs_node["annotation"].contains("id") &&
    !rhs_node["annotation"]["id"].is_null())
  {
    return rhs_node["annotation"]["id"];
  }

  // `list[int]` is a Subscript with no id, and still names a list.
  if (
    rhs_node.contains("annotation") && rhs_node["annotation"].is_object() &&
    rhs_node["annotation"].value("_type", "") == "Subscript" &&
    rhs_node["annotation"]["value"].value("id", "") == "list")
    return "list";

  // A dict[K, V] alias keeps the value type, or `o = d; o[k]` reads an Any.
  if (
    rhs_node.contains("annotation") && rhs_node["annotation"].is_object() &&
    rhs_node["annotation"].value("_type", "") == "Subscript" &&
    rhs_node["annotation"]["value"].value("id", "") == "dict")
    return subscript_annotation_type(rhs_node["annotation"]);

  return "Any"; // Default for cases where annotation is missing or null
}

template <class Json>
static bool binds_name_in(const Json *scope, const std::string &name)
{
  return scope != nullptr && json_utils::count_name_bindings(*scope, name) > 0;
}

/// Whether a statement in `stmts`, or in a module-level `if`, `try`, loop or
/// `with` block under them, assigns `name` (g = f). An assignment this pass
/// has already annotated as Any (g: Any = f) still counts.
static bool assigns_name_at_module_level(
  const nlohmann::json &stmts,
  const std::string &name)
{
  for (const auto &stmt : stmts)
  {
    const std::string stype = stmt.value("_type", "");
    if (stype == "Assign" && stmt.contains("targets"))
    {
      for (const auto &t : stmt["targets"])
        if (t.contains("id") && t["id"] == name)
          return true;
    }
    if (
      stype == "AnnAssign" && stmt.value("_inferred_annotation", false) &&
      stmt["annotation"].value("id", "") == "Any" &&
      stmt["target"].value("id", "") == name)
      return true;
    if (
      stype == "FunctionDef" || stype == "AsyncFunctionDef" ||
      stype == "ClassDef")
      continue;
    for (const char *field : {"body", "orelse", "finalbody"})
      if (
        stmt.contains(field) && stmt[field].is_array() &&
        assigns_name_at_module_level(stmt[field], name))
        return true;
    if (stmt.contains("handlers"))
      for (const auto &handler : stmt["handlers"])
        if (
          handler.contains("body") &&
          assigns_name_at_module_level(handler["body"], name))
          return true;
  }
  return false;
}

/// Whether `name` is a variable that may hold a function or a callable
/// instance, whose calls the converter types instead.
template <class Json>
bool python_annotation<Json>::holds_callable_value(
  const std::string &name) const
{
  const nlohmann::json &body =
    static_cast<const nlohmann::json &>(ast_["body"]);
  if (assigns_name_at_module_level(body, name))
    return true;
  for (const auto &stmt : body)
  {
    if (!stmt.contains("_type"))
      continue;
    const std::string &stype = stmt["_type"];
    // A callable instance: s = S() is already annotated as s: S
    if (
      stype == "AnnAssign" && stmt["target"].value("id", "") == name &&
      json_utils::class_defines_method(
        body, stmt["annotation"].value("id", ""), "__call__"))
      return true;
  }
  // A local such as a loop variable over callable instances (#8351), or a
  // parameter of the enclosing function that a nested one calls
  return binds_name_in(current_func, name) || binds_name_in(parent_func, name);
}

template <class Json>
std::string python_annotation<Json>::get_type_from_call(const Json &element)
{
  const Json &func = element["value"]["func"];

  // Handle regular function calls like func_name()
  if (func["_type"] == "Name")
  {
    const std::string &func_id = func["id"];

    const bool is_user_class = json_utils::is_class<Json>(func_id, ast_);
    const std::string copied =
      is_user_class ? "" : list_copy_type(func_id, element["value"]);
    if (!copied.empty())
      return copied;

    if (
      is_user_class ||
      (type_utils::is_builtin_type(func_id) && reaches_builtin(func_id)) ||
      type_utils::is_consensus_type(func_id) ||
      type_utils::is_python_exceptions(func_id))
      return func_id;

    if (type_utils::is_consensus_func(func_id))
      return type_utils::get_type_from_consensus_func(func_id);

    // Try to resolve overload before falling back to regular function
    if (!type_utils::is_python_model_func(func_id))
    {
      std::string overload_type =
        resolve_overload_return_type(func_id, element["value"]);
      if (!overload_type.empty())
        return overload_type;

      // func_id may be a function-pointer variable (not a defined function).
      // Catch the "not found" error only when func_id is actually defined in
      // this module's AST (as a top-level assignment or function parameter).
      // Otherwise re-throw so the caller can report "Function not found".
      try
      {
        return get_function_return_type(func_id, ast_);
      }
      catch (std::runtime_error &)
      {
        // Keep imported names intact here; the converter resolves them later.
        if (is_imported_name(func_id))
          return func_id;
        if (
          const std::string type =
            function_value_return_type(func, &element["value"]);
          !type.empty())
          return type;
        if (holds_callable_value(func_id))
          return "";
        throw; // func_id is not a known variable: propagate the error
      }
    }
  }

  // Handle class method calls like int.from_bytes(), str.join(), etc.
  else if (func["_type"] == "Attribute" && func["value"]["_type"] == "Name")
  {
    const std::string &class_name = func["value"]["id"];
    const std::string &method_name = func["attr"];

    // Handle built-in type class methods
    if (type_utils::is_builtin_type(class_name))
    {
      // Map specific class methods to their return types
      if (class_name == "int" && method_name == "from_bytes")
        return "int";
      else if (class_name == "int" && method_name == "to_bytes")
        return "bytes";
      else if (
        class_name == "str" &&
        (method_name == "join" || method_name == "format"))
        return "str";
      else if (
        class_name == "bytes" &&
        (method_name == "decode" || method_name == "hex"))
        return "str";
      else if (class_name == "bytes" && method_name == "fromhex")
        return "bytes";
      else if (class_name == "list" && method_name == "copy")
        return "list";
      else if (
        class_name == "dict" &&
        (method_name == "copy" || method_name == "fromkeys"))
        return "dict";
      else
        return class_name; // Default: method returns same type as class
    }

    if (module_manager_)
    {
      auto module = module_manager_->get_module(class_name);
      if (module)
      {
        auto overloads_funcs = module->overloads();
        std::vector<Json> overloads;

        for (const auto &elem : overloads_funcs)
        {
          if (elem["_type"] == "FunctionDef" && elem["name"] == method_name)
            overloads.push_back(elem);
        }

        return match_literal_argument(element["value"], overloads);
      }
    }
  }

  return "";
}

/// A function's parameters and return type, when it takes only positional
/// parameters and is not decorated.
template <class Json>
std::optional<std::pair<Json, std::string>>
python_annotation<Json>::function_signature(
  const function_values::candidate &function)
{
  const Json &def = *function.def;
  const Json &args = def["args"];
  if (
    !def["decorator_list"].empty() || !args["posonlyargs"].empty() ||
    !args["kwonlyargs"].empty() || !args["vararg"].is_null() ||
    !args["kwarg"].is_null())
    return std::nullopt;
  // Each parameter's annotation, null when it has none, and whether it has a
  // default, so candidates agree only on both.
  Json params = Json::array();
  const std::size_t first_default =
    args["args"].size() - args["defaults"].size();
  for (std::size_t i = 0; i < args["args"].size(); ++i)
    params.push_back(
      {{"annotation", args["args"][i]["annotation"]},
       {"default", i >= first_default}});

  const std::string name = def["name"];
  const Json &returns = def["returns"];
  std::string returned;
  if (function.module != &ast_)
    returned = returns.is_object() && returns.value("_type", "") == "Name"
                 ? returns["id"].template get<std::string>()
                 : "";
  else if (json_utils::count_name_bindings(ast_, name) == 1)
  {
    try
    {
      returned = get_function_return_type(name, ast_);
    }
    catch (std::runtime_error &)
    {
    }
  }
  if (returned.empty() || returned == "Any")
    return std::nullopt;
  return std::make_pair(params, returned);
}

/// The return type of every function `value` may evaluate to, when they all
/// share it and their parameters, else "". With `call`, its arguments must
/// bind those parameters by position.
template <class Json>
std::string python_annotation<Json>::function_value_return_type(
  const Json &value,
  const Json *call)
{
  function_values values(ast_, extra_subscript_inference_asts_);
  const auto functions = values.of(value);
  if (!functions)
    return "";
  std::optional<std::pair<Json, std::string>> agreed;
  for (const function_values::candidate &function : *functions)
  {
    // A recursive call through the value returns what the other candidates
    // return.
    if (
      function.module == &ast_ &&
      functions_in_analysis_.contains((*function.def)["name"]))
      continue;
    const auto signature = function_signature(function);
    if (
      !signature || (agreed && (signature->second != agreed->second ||
                                !json_utils::ast_equal_ignoring_location(
                                  signature->first, agreed->first))))
      return "";
    agreed = signature;
  }
  if (!agreed)
    return "";
  const auto is_starred = [](const Json &arg) {
    return arg.value("_type", "") == "Starred";
  };
  const auto required = std::count_if(
    agreed->first.begin(), agreed->first.end(), [](const Json &param) {
      return !param["default"].template get<bool>();
    });
  const std::size_t passed = call ? (*call)["args"].size() : 0;
  if (
    call &&
    (passed < static_cast<std::size_t>(required) ||
     passed > agreed->first.size() || !(*call)["keywords"].empty() ||
     std::any_of((*call)["args"].begin(), (*call)["args"].end(), is_starred)))
    return "";
  return agreed->second;
}

template <class Json>
std::string python_annotation<Json>::method_return_type(
  const Json &member,
  const std::string &class_name)
{
  if (member.contains("returns") && !member["returns"].is_null())
  {
    const Json &ret = member["returns"];
    if (ret.contains("id"))
      return ret["id"].template get<std::string>();
    if (
      ret.contains("_type") && ret["_type"] == "Subscript" &&
      ret.contains("value") && ret["value"].contains("id"))
      return ret["value"]["id"].template get<std::string>();
  }
  std::string inferred = infer_method_return_type(member, class_name);
  return inferred.empty() ? "Any" : inferred;
}

template <class Json>
std::string python_annotation<Json>::infer_method_return_type(
  const Json &member,
  const std::string &class_name)
{
  const std::string method_name = member["name"].template get<std::string>();
  const std::string saved_ctx = current_func_name_context_;
  current_func_name_context_ = class_name + "@C@" + method_name;
  std::string inferred =
    infer_from_return_statements(member["body"], method_name);
  current_func_name_context_ = saved_ctx;
  return inferred;
}

template <class Json>
std::optional<std::string>
python_annotation<Json>::get_type_from_literal_method(const Json &call)
{
  if (!call["func"].contains("value"))
    return std::nullopt;
  const Json &receiver = call["func"]["value"];
  // An f-string has no symbol name either; its methods are str methods.
  if (receiver["_type"] == "JoinedStr" && call["func"].contains("attr"))
    return get_string_method_return_type(call["func"]["attr"]);
  if (receiver["_type"] != "Constant")
    return std::nullopt;

  std::string obj_type = get_type_from_constant(receiver);

  // For string constants, determine return type based on method name
  if (obj_type == "str" && call["func"].contains("attr"))
  {
    const std::string &method = call["func"]["attr"];
    return get_string_method_return_type(method);
  }

  // bytes.hex() returns a str (hex digits), not bytes.
  if (
    obj_type == "bytes" && call["func"].contains("attr") &&
    call["func"]["attr"] == "hex")
    return "str";

  // (258).to_bytes(...) on an int literal returns bytes.
  if (
    obj_type == "int" && call["func"].contains("attr") &&
    call["func"]["attr"] == "to_bytes")
    return "bytes";

  // bytes.decode() returns a str.
  if (
    obj_type == "bytes" && call["func"].contains("attr") &&
    call["func"]["attr"] == "decode")
    return "str";

  return obj_type;
}

template <class Json>
std::string python_annotation<Json>::random_choice_type(const Json &call)
{
  if (!call.contains("args") || call["args"].size() != 1)
    return "Any";
  const std::string seq = get_argument_type(call["args"][0]);
  if (!seq.starts_with("list[") || seq.back() != ']')
    return "Any";
  const std::string elem = seq.substr(5, seq.size() - 6);
  return elem == "int" || elem == "float" || elem == "bool" || elem == "str"
           ? elem
           : "Any";
}

/// The return type that an imported module's model gives @p call, a call of
/// one of its functions such as cmath.exp(z), or "" for any other call.
template <class Json>
std::string python_annotation<Json>::imported_call_type(const Json &call)
{
  const Json &func = call["func"];
  if (
    !module_manager_ || func.value("_type", "") != "Attribute" ||
    !func.contains("value") || func["value"].value("_type", "") != "Name")
    return "";
  const std::string obj = func["value"]["id"].template get<std::string>();
  auto module = module_manager_->get_module(obj);
  if (!module)
    module =
      module_manager_->get_module(json_utils::get_object_alias(ast_, obj));
  return module ? module->get_function(func.value("attr", "")).return_type_
                : "";
}

/// "list" or "set" for a list or set display, else @p other.
template <class Json>
std::string
display_container_type(const Json &node, const std::string &other = "")
{
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  return kind == "List" ? "list" : kind == "Set" ? "set" : other;
}

template <class Json>
std::string python_annotation<Json>::temporary_receiver_type(const Json &call)
{
  // A temporary such as ({1, 2, 3} - {1}) or [1, 2] has no symbol name, so
  // object lookup fails.
  const Json receiver = call["func"].value("value", Json());
  if (receiver.is_object() && receiver.value("_type", "") == "BinOp")
  {
    const std::string type = get_type_from_binary_expr(receiver, ast_);
    return type.empty() ? "Any" : type;
  }
  const std::string display = display_container_type(receiver);
  const std::string method = call["func"].value("attr", "");
  if (display.empty())
    return "";
  if (method == "pop")
    return "Any";
  return method == "count" || method == "index" ? "int" : display;
}

template <class Json>
std::string python_annotation<Json>::get_type_from_method(const Json &call)
{
  std::string type("");

  // random.choice / random.sample resolve to the models/random.py variant
  // matching the argument's element type, so the base model's `-> int` is not
  // this call's return type. Defer to the argument, as min/max/sum do by being
  // "Any" in builtin_functions() (issue #7673). A choice from a list of one
  // scalar type is an element of that type (#10373).
  if (
    call["func"].contains("value") && call["func"]["value"].is_object() &&
    call["func"]["value"].value("_type", std::string()) == "Name" &&
    call["func"]["value"].value("id", std::string()) == "random" &&
    call["func"].contains("attr"))
  {
    const std::string &method = call["func"]["attr"];
    if (method == "choice")
      return random_choice_type(call);
    if (method == "sample")
      return "list";
  }

  // Handle method calls on literals: for " ".join(l) or f"{x}".upper() the
  // receiver has no symbol name, so looking it up in the AST would fail.
  if (const auto literal_type = get_type_from_literal_method(call))
    return *literal_type;

  // An f-string receiver is always a str: f"{x}".upper().
  if (
    call["func"].contains("value") &&
    call["func"]["value"]["_type"] == "JoinedStr" &&
    call["func"].contains("attr"))
    return get_string_method_return_type(call["func"]["attr"]);

  // Handle method calls on binary expressions like (s + ",end").split(",", 1)
  if (
    call["func"].contains("value") && call["func"]["value"]["_type"] == "BinOp")
  {
    std::string obj_type =
      get_type_from_binary_expr(call["func"]["value"], ast_);
    if (obj_type == "str" && call["func"].contains("attr"))
    {
      const std::string &method = call["func"]["attr"];
      return get_string_method_return_type(method);
    }
    if (!obj_type.empty())
      return obj_type;
  }

  // Inline dict-literal method calls, e.g. `{"a":1}.get("x", 3)`.
  // The receiver has no symbol name, so resolve the types we model here
  // (get/setdefault/pop/keys/values/items/copy)
  // and let anything else fall through to the regular resolution path below.
  if (call["func"].contains("value"))
  {
    const std::string &recv_kind =
      call["func"]["value"].value("_type", std::string());
    if (recv_kind == "Dict")
    {
      const std::string method =
        call["func"].contains("attr")
          ? call["func"]["attr"].template get<std::string>()
          : std::string();

      // get/setdefault/pop: return type comes from the default arg.
      if (method == "setdefault" || method == "get" || method == "pop")
      {
        std::string t = infer_type_from_default_arg_shape(call["args"]);
        if (!t.empty())
          return t;
      }

      // keys/values/items: views behave like lists for type inference.
      if (method == "keys" || method == "values" || method == "items")
        return "list";
      if (method == "copy")
        return "dict";
      if (method == "get" || method == "pop")
        return "Any";
    }
  }

  // Handle method calls on subscript expressions: e.g. nested[i].pop()
  // get_object_name() returns "" for Subscript nodes (no "id" field), which
  // would cause a spurious "Object not found" throw further below.
  if (
    call["func"].contains("value") &&
    call["func"]["value"]["_type"] == "Subscript")
  {
    std::string method = call["func"].contains("attr")
                           ? call["func"]["attr"].template get<std::string>()
                           : "";
    if (method == "pop")
    {
      // Try to infer the element type of the inner list from the base list.
      const auto &subscript = call["func"]["value"];
      if (
        subscript.contains("value") && subscript["value"]["_type"] == "Name" &&
        subscript["value"].contains("id"))
      {
        const std::string &base_name =
          subscript["value"]["id"].template get<std::string>();
        Json base_decl =
          json_utils::find_var_decl(base_name, get_current_func_name(), ast_);
        if (!base_decl.empty() && base_decl.contains("value"))
        {
          const Json &rhs = base_decl["value"];
          // List comprehension [[...] for _ in range(n)]: elt is the inner list
          if (rhs["_type"] == "ListComp" && rhs.contains("elt"))
          {
            std::string inner_type = get_argument_type(rhs["elt"]);
            // Strip "list[T]" → "T" (inner list element type is T)
            if (
              inner_type.size() > 5 && inner_type.starts_with("list[") &&
              inner_type.back() == ']')
            {
              return inner_type.substr(5, inner_type.size() - 6);
            }
          }
        }
      }
    }
    // Cannot infer type — signal unknown to caller
    return "";
  }

  const std::string &obj = get_object_name(call["func"], std::string());
  std::string attr_name = call["func"].contains("attr")
                            ? call["func"]["attr"].template get<std::string>()
                            : "";

  // Handle super().method() calls: look up the method in the parent class.
  // Only handles simple base class names; dotted names (e.g. module.Base)
  // and multiple-inheritance MRO traversal beyond the first base are not
  // supported — they fall back to "Any".
  if (obj == "super" && !attr_name.empty() && !current_class_name_.empty())
  {
    Json class_node = json_utils::find_class(ast_["body"], current_class_name_);
    if (
      !class_node.empty() && class_node.contains("bases") &&
      !class_node["bases"].empty() && class_node["bases"][0].contains("id"))
    {
      const std::string base_name =
        class_node["bases"][0]["id"].template get<std::string>();
      Json base_class = json_utils::find_class(ast_["body"], base_name);
      if (!base_class.empty())
      {
        for (const Json &member : base_class["body"])
        {
          if (member["_type"] != "FunctionDef" || member["name"] != attr_name)
            continue;
          return method_return_type(member, base_name);
        }
      }
    }
    return "Any";
  }

  // Handle self.method() calls: resolve the method in the current class (or,
  // failing that, along its base chain) and adopt its return type. Without
  // this the `self` receiver is unresolved, so an unannotated
  // `self.attr = self.method()` is left untyped and the attribute defaults to
  // its enclosing class — which later emits a call to a nonexistent method on
  // that attribute and aborts GOTO conversion (#6242).
  if (obj == "self" && !attr_name.empty() && !current_class_name_.empty())
  {
    // `visited` guards against cyclic base declarations (e.g. class A(B) /
    // class B(A)): these do not run in Python but ast.parse still accepts
    // them, so the walk must not loop forever.
    std::set<std::string> visited;
    for (std::string cls = current_class_name_;
         !cls.empty() && visited.insert(cls).second;)
    {
      Json class_node = json_utils::find_class(ast_["body"], cls);
      if (class_node.empty() || !class_node.contains("body"))
        break;
      for (const Json &member : class_node["body"])
      {
        if (member["_type"] != "FunctionDef" || member["name"] != attr_name)
          continue;
        return method_return_type(member, cls);
      }
      // Not defined in this class — continue up the first base, as super()
      // does.
      cls.clear();
      if (
        class_node.contains("bases") && !class_node["bases"].empty() &&
        class_node["bases"][0].contains("id"))
        cls = class_node["bases"][0]["id"].template get<std::string>();
    }
  }

  // Handle dict.keys() and dict.values()
  if (attr_name == "keys" || attr_name == "values")
  {
    Json obj_node =
      json_utils::find_var_decl(obj, get_current_func_name(), ast_);

    // Check function parameters if not found in body
    if (
      obj_node.empty() && current_func != nullptr &&
      (*current_func).contains("args") &&
      (*current_func)["args"].contains("args"))
    {
      obj_node = find_annotated_assign(obj, (*current_func)["args"]["args"]);
    }

    if (
      !obj_node.empty() && obj_node.contains("annotation") &&
      !obj_node["annotation"].is_null())
    {
      const Json &annotation = obj_node["annotation"];
      std::string base_type;

      // Handle simple dict annotation
      if (annotation.contains("id"))
        base_type = annotation["id"].template get<std::string>();
      // Handle generic dict[K,V] annotation (Subscript node)
      else if (
        annotation.contains("_type") && annotation["_type"] == "Subscript" &&
        annotation.contains("value") && annotation["value"].contains("id"))
        base_type = annotation["value"]["id"].template get<std::string>();

      // If it's a dict type, extract key/value types
      if (base_type == "dict")
      {
        // For dict[K,V], extract the K and V types
        if (
          annotation.contains("_type") && annotation["_type"] == "Subscript" &&
          annotation.contains("slice"))
        {
          const Json &slice = annotation["slice"];

          // dict[K,V] has slice as Tuple with 2 elements
          if (
            slice.contains("_type") && slice["_type"] == "Tuple" &&
            slice.contains("elts") && slice["elts"].size() >= 2)
          {
            std::string key_type;
            std::string value_type;

            // Extract key type (first element)
            if (slice["elts"][0].contains("id"))
              key_type = slice["elts"][0]["id"].template get<std::string>();

            // Extract value type (second element)
            if (slice["elts"][1].contains("id"))
              value_type = slice["elts"][1]["id"].template get<std::string>();

            // Return appropriate list type based on method
            if (attr_name == "keys" && !key_type.empty())
              return "list[" + key_type + "]";
            else if (attr_name == "values" && !value_type.empty())
              return "list[" + value_type + "]";
          }
        }
      }
    }
  }

  // Get type from imported module
  if (module_manager_)
  {
    // Try to get module using the object name directly
    auto module = module_manager_->get_module(obj);

    // If not found, try using get_object_alias to resolve import aliases
    if (!module && !obj.empty())
    {
      std::string resolved_obj = json_utils::get_object_alias(ast_, obj);
      if (resolved_obj != obj)
      {
        module = module_manager_->get_module(resolved_obj);
      }
    }

    if (module)
    {
      // First try as function
      function func = module->get_function(attr_name);
      if (!func.name_.empty())
      {
        return func.return_type_;
      }

      // If not a function, try as class
      class_definition cls = module->get_class(attr_name);
      if (!cls.name_.empty())
      {
        // Return the class name as the type for constructor calls
        return cls.name_;
      }

      // If module exists but attribute not found, don't continue to search
      // in AST (which would fail for imported modules)
      return "";
    }
  }

  Json obj_node = find_receiver_decl(obj);

  // Check current function parameters if not found
  if (
    obj_node.empty() && current_func != nullptr &&
    (*current_func).contains("args") &&
    (*current_func)["args"].contains("args"))
  {
    obj_node = find_annotated_assign(obj, (*current_func)["args"]["args"]);
  }

  // Handle nested attribute access (e.g., self.f.foo() or self.b.a.get_value())
  if (obj_node.empty() && call["func"]["value"]["_type"] == "Attribute")
  {
    // Recursively resolve nested attribute chain (e.g., self.b.a -> [self, b,
    // a])
    std::function<std::string(const Json &, std::vector<std::string> &)>
      extract_attr_chain =
        [&](const Json &node, std::vector<std::string> &chain) -> std::string {
      if (node["_type"] == "Attribute")
      {
        std::string attr = node["attr"].template get<std::string>();
        chain.push_back(attr);
        return extract_attr_chain(node["value"], chain);
      }
      else if (node["_type"] == "Name" && node.contains("id"))
      {
        return node["id"].template get<std::string>();
      }
      return "";
    };

    std::vector<std::string> attr_chain;
    std::string base_obj =
      extract_attr_chain(call["func"]["value"], attr_chain);

    // Reverse the chain because extract_attr_chain collects from outer to inner
    // For self.b.a, we get [a, b] but need [b, a] to process left to right
    std::reverse(attr_chain.begin(), attr_chain.end());

    // Determine the initial class type of the base object.
    // Handles both "self" (look up current class) and arbitrary variables
    // (look up variable type from annotation or constructor call).
    std::string initial_type;
    if (base_obj == "self" && current_func != nullptr)
    {
      for (const Json &elem : ast_["body"])
      {
        if (elem["_type"] == "ClassDef" && elem.contains("body"))
        {
          for (const Json &member : elem["body"])
          {
            if (
              member["_type"] == "FunctionDef" &&
              member["name"] == (*current_func)["name"])
            {
              initial_type = elem["name"].template get<std::string>();
              break;
            }
          }
          if (!initial_type.empty())
            break;
        }
      }
    }
    else if (!base_obj.empty())
    {
      Json var_node =
        json_utils::find_var_decl(base_obj, get_current_func_name(), ast_);
      if (!var_node.empty())
      {
        // AnnAssign: a: A = ...
        if (
          var_node.contains("annotation") &&
          !var_node["annotation"].is_null() &&
          var_node["annotation"].contains("id"))
          initial_type =
            var_node["annotation"]["id"].template get<std::string>();
        // Assign: a = A()
        else if (
          var_node.contains("value") && var_node["value"].contains("_type") &&
          var_node["value"]["_type"] == "Call" &&
          var_node["value"].contains("func") &&
          var_node["value"]["func"].contains("_type") &&
          var_node["value"]["func"]["_type"] == "Name" &&
          var_node["value"]["func"].contains("id"))
          initial_type =
            var_node["value"]["func"]["id"].template get<std::string>();
      }
      // Also check function parameters
      if (
        initial_type.empty() && current_func != nullptr &&
        (*current_func).contains("args") &&
        (*current_func)["args"].contains("args"))
      {
        Json param =
          find_annotated_assign(base_obj, (*current_func)["args"]["args"]);
        if (
          !param.empty() && param.contains("annotation") &&
          !param["annotation"].is_null() && param["annotation"].contains("id"))
          initial_type = param["annotation"]["id"].template get<std::string>();
      }
    }

    if (!initial_type.empty() && !attr_chain.empty())
    {
      std::string current_type = initial_type;
      for (size_t i = 0; i < attr_chain.size(); ++i)
      {
        const std::string &chain_attr = attr_chain[i];
        Json current_class = json_utils::find_class(ast_["body"], current_type);
        if (current_class.empty())
          break;

        bool found = false;
        for (const Json &member : current_class["body"])
        {
          if (member["_type"] != "FunctionDef" || member["name"] != "__init__")
            continue;
          for (const Json &stmt : member["body"])
          {
            // AnnAssign: self.attr: Type = value
            if (
              stmt.contains("_type") && stmt["_type"] == "AnnAssign" &&
              stmt.contains("target") && stmt["target"].is_object() &&
              stmt["target"].contains("_type") &&
              stmt["target"]["_type"] == "Attribute" &&
              stmt["target"].contains("value") &&
              stmt["target"]["value"].is_object() &&
              stmt["target"]["value"].contains("id") &&
              stmt["target"]["value"]["id"] == "self" &&
              stmt["target"]["attr"] == chain_attr &&
              stmt.contains("annotation") && !stmt["annotation"].is_null() &&
              stmt["annotation"].contains("id") &&
              !stmt["annotation"]["id"].is_null())
            {
              current_type =
                stmt["annotation"]["id"].template get<std::string>();
              found = true;
              break;
            }
            // Assign: self.attr = SomeClass()
            if (
              stmt.contains("_type") && stmt["_type"] == "Assign" &&
              stmt.contains("targets") && stmt["targets"].is_array() &&
              !stmt["targets"].empty() && stmt["targets"][0].is_object() &&
              stmt["targets"][0].contains("_type") &&
              stmt["targets"][0]["_type"] == "Attribute" &&
              stmt["targets"][0].contains("value") &&
              stmt["targets"][0]["value"].is_object() &&
              stmt["targets"][0]["value"].contains("id") &&
              stmt["targets"][0]["value"]["id"] == "self" &&
              stmt["targets"][0]["attr"] == chain_attr &&
              stmt.contains("value") && stmt["value"].contains("_type") &&
              stmt["value"]["_type"] == "Call" &&
              stmt["value"].contains("func") &&
              stmt["value"]["func"].contains("_type") &&
              stmt["value"]["func"]["_type"] == "Name" &&
              stmt["value"]["func"].contains("id"))
            {
              current_type =
                stmt["value"]["func"]["id"].template get<std::string>();
              found = true;
              break;
            }
          }
          if (found)
            break;
        }

        if (!found)
          break;

        if (i == attr_chain.size() - 1)
        {
          Json final_class = json_utils::find_class(ast_["body"], current_type);
          if (!final_class.empty())
          {
            const std::string method_name =
              call["func"]["attr"].template get<std::string>();
            for (const Json &method : final_class["body"])
            {
              if (
                method["_type"] == "FunctionDef" &&
                method["name"] == method_name)
                return method_return_type(method, current_type);
            }
          }
          // Chain resolved but method not in final class
          return "";
        }
      }
    }
    // Could not resolve chain - return empty rather than throwing
    return "";
  }

  if (obj_node.empty())
  {
    if (const std::string type = temporary_receiver_type(call); !type.empty())
      return type;

    // Check if obj is a class name
    Json class_node = json_utils::find_class(ast_["body"], obj);
    if (!class_node.empty())
    {
      const std::string &method_name = call["func"]["attr"];
      // Find the method in the class body
      for (const Json &member : class_node["body"])
      {
        if (member["_type"] == "FunctionDef" && member["name"] == method_name)
        {
          // Prefer the explicit return-type annotation when present.
          if (member.contains("returns") && !member["returns"].is_null())
          {
            const Json &ret = member["returns"];
            // Simple type: -> str, -> int, -> MyClass
            if (ret.contains("id"))
              return ret["id"].template get<std::string>();
            // Generic type: -> dict[str, bool], -> list[int], etc.
            if (
              ret.contains("_type") && ret["_type"] == "Subscript" &&
              ret.contains("value") && ret["value"].contains("id"))
              return ret["value"]["id"].template get<std::string>();
          }
          std::string inferred_type = infer_method_return_type(member, obj);
          // A static method returning its parameter has no type until the
          // converter sees the arguments (#9343).
          if (!inferred_type.empty() || json_utils::is_staticmethod_def(member))
            return inferred_type;
        }
      }
    }

    // Method call chained on another call's result, e.g.
    // ",".join([...]).split(",") or "a-b".replace("-", ".").split("."). The
    // inner receiver is a temporary with no symbol name and no class to
    // resolve, so report an unknown type instead of throwing.
    if (
      call["func"].contains("value") &&
      call["func"]["value"].contains("_type") &&
      call["func"]["value"]["_type"] == "Call")
      return "Any";

    // A from-imported receiver has no declaration in this module; leave the
    // type unknown so the converter resolves the call (#8375).
    if (is_imported_name(obj))
      return "";

    throw std::runtime_error("Object \"" + obj + "\" not found.");
  }

  std::string obj_type;
  // The class an unannotated receiver is constructed as, whose methods are
  // the ones that run, so an unannotated method's return type can be read
  // from its body.
  std::string constructed;
  if (
    obj_node.contains("annotation") && !obj_node["annotation"].is_null() &&
    obj_node["annotation"].contains("id") &&
    !obj_node["annotation"]["id"].is_null())
  {
    obj_type = obj_node["annotation"]["id"].template get<std::string>();
  }
  const Json &value = obj_node.value("value", Json());
  const std::string called =
    value.is_object() && value.value("_type", "") == "Call" &&
        value["func"].value("_type", "") == "Name"
      ? value["func"]["id"].template get<std::string>()
      : "";
  if (
    !json_utils::find_class(ast_["body"], called).empty() &&
    (obj_type.empty() || obj_type == called))
    constructed = called;
  if (obj_type.empty())
    obj_type =
      constructed.empty() ? display_container_type(value, "Any") : constructed;

  // Handle built-in types
  if (type_utils::is_builtin_type(obj_type))
  {
    if (
      obj_type == "str" && call["func"].contains("attr") &&
      (call["func"]["attr"] == "split" || call["func"]["attr"] == "rsplit"))
      return "list";
    // bytes.hex() returns a str (hex digits), not bytes.
    if (
      obj_type == "bytes" && call["func"].contains("attr") &&
      call["func"]["attr"] == "hex")
      return "str";
    // int.to_bytes() returns bytes. This is the instance form x.to_bytes(...)
    // on an int variable; the int.to_bytes(x, ...) class form is mapped in
    // get_type_from_call. Without this the receiver's "int" type propagates to
    // the assignment target, so the bytes result is mistyped as a scalar int
    // and subscript/len on it fail.
    if (
      obj_type == "int" && call["func"].contains("attr") &&
      call["func"]["attr"] == "to_bytes")
      return "bytes";
    // str.encode() returns bytes; bytes.decode() returns str.
    if (
      obj_type == "str" && call["func"].contains("attr") &&
      call["func"]["attr"] == "encode")
      return "bytes";
    if (
      obj_type == "bytes" && call["func"].contains("attr") &&
      call["func"]["attr"] == "decode")
      return "str";
    // These return an index or a count, never the receiver's type (#9054).
    if (
      (obj_type == "str" || obj_type == "list" || obj_type == "bytes") &&
      call["func"].contains("attr") &&
      (call["func"]["attr"] == "index" || call["func"]["attr"] == "rindex" ||
       call["func"]["attr"] == "count" || call["func"]["attr"] == "find" ||
       call["func"]["attr"] == "rfind"))
      return "int";
    // list.pop() and set.pop() return an element, never the container
    // (#4797).
    if (
      (obj_type == "list" || obj_type == "set") &&
      call["func"].contains("attr") && call["func"]["attr"] == "pop")
      return "Any";
    // setdefault/get/pop return the value, not the dict — recover its
    // container shape from the default arg when the dict is untyped.
    // When that fails (no default arg supplied, e.g. ``d.get(key)``),
    // fall back to "Any" rather than the receiver's "dict" type: the
    // returned value is an element, never the container itself, and
    // letting "dict" propagate up causes the assignment-LHS symbol to
    // be created as __python_dict__ — the dict-handler then emits a
    // d.keys/d.values access whose member type later trips a member2t
    // assertion at symex time (tracked in #4682).
    if (
      obj_type == "dict" && call["func"].contains("attr") &&
      (call["func"]["attr"] == "setdefault" || call["func"]["attr"] == "get" ||
       call["func"]["attr"] == "pop"))
    {
      std::string t = infer_type_from_default_arg_shape(call["args"]);
      if (!t.empty())
        return t;
      return "Any";
    }
    type = obj_type;
  }
  else
  {
    // Handle user-defined class methods
    Json class_node = json_utils::find_class(ast_["body"], obj_type);
    if (!class_node.empty())
    {
      const std::string &method_name = call["func"]["attr"];

      // Find the method in the class body
      for (const Json &member : class_node["body"])
      {
        if (member["_type"] == "FunctionDef" && member["name"] == method_name)
        {
          // Get return type from annotation
          if (
            member.contains("returns") && !member["returns"].is_null() &&
            member["returns"].contains("id"))
          {
            return member["returns"]["id"];
          }
          if (!constructed.empty())
            return infer_method_return_type(member, obj_type);
        }
      }
    }
  }

  return type;
}

/// Whether a conditional expression's arm may be a function, such as one a
/// star import binds.
template <class Json>
bool python_annotation<Json>::is_function_arm(const Json &arm)
{
  const std::string id = arm.value("id", "");
  return function_values(ast_, extra_subscript_inference_asts_).of(arm) ||
         (reads_import(id, arm) && !resolve_wildcard_import_func(id).empty());
}

// Method to infer type from conditional expressions (IfExp)
template <class Json>
InferResult python_annotation<Json>::infer_type_from_ifexp(
  const Json &ifexp_node,
  const Json &body,
  std::string &inferred_type)
{
  // For conditional expressions like "x + y if x > y else x * y"
  // We need to infer the type from both the body and orelse branches

  // Create temporary statement nodes for type inference
  Json body_stmt = {
    {"_type", "Assign"},
    {"value", ifexp_node["body"]},
    {"lineno", current_line_}};

  Json orelse_stmt = {
    {"_type", "Assign"},
    {"value", ifexp_node["orelse"]},
    {"lineno", current_line_}};

  std::string body_type;
  std::string orelse_type;

  // Infer type from the body (true branch)
  InferResult body_result = infer_type(body_stmt, body, body_type);

  // Infer type from the orelse (false branch)
  InferResult orelse_result = infer_type(orelse_stmt, body, orelse_type);

  // If both branches have the same type, return that type
  if (body_result == InferResult::OK && orelse_result == InferResult::OK)
  {
    // Two list arms give `list[T]` when both hold T, as a single list does,
    // and a bare list otherwise.
    if (body_type.starts_with("list") && orelse_type.starts_with("list"))
    {
      const std::string body_list = get_argument_type(ifexp_node["body"]);
      inferred_type = body_list.starts_with("list[") &&
                          body_list == get_argument_type(ifexp_node["orelse"])
                        ? body_list
                        : "list";
      return InferResult::OK;
    }
    if (body_type == orelse_type)
    {
      inferred_type = body_type;
      return InferResult::OK;
    }

    // Handle numeric type promotion: if one is int and other is float, result
    // is float
    if (
      (body_type == "int" && orelse_type == "float") ||
      (body_type == "float" && orelse_type == "int"))
    {
      inferred_type = "float";
      return InferResult::OK;
    }

    // A list is held by pointer, so a None arm is the null list, as for an
    // Optional[list[T]] annotation.
    if (
      (body_type == "NoneType" && orelse_type == "list") ||
      (body_type == "list" && orelse_type == "NoneType"))
    {
      const std::string list_type = get_argument_type(
        body_type == "list" ? ifexp_node["body"] : ifexp_node["orelse"]);
      inferred_type = list_type.starts_with("list[") ? list_type : "list";
      return InferResult::OK;
    }

    // For different types, use a safe fallback
    log_warning(
      "Conditional expression has different types in branches: {} vs {}. "
      "Using 'Any' as fallback ({}:{})",
      body_type,
      orelse_type,
      python_filename_,
      current_line_);
    inferred_type = "Any";
    return InferResult::OK;
  }

  // A function arm makes the value a function on one path, which no other
  // arm's type describes; leave the name to the converter (#10231).
  if (
    is_function_arm(ifexp_node["body"]) ||
    is_function_arm(ifexp_node["orelse"]))
    return InferResult::UNKNOWN;

  // If only one branch succeeded, use that type
  if (body_result == InferResult::OK)
  {
    inferred_type = body_type;
    return InferResult::OK;
  }
  if (orelse_result == InferResult::OK)
  {
    inferred_type = orelse_type;
    return InferResult::OK;
  }

  // Neither arm known (e.g. attributes of unannotated parameters): leave the
  // assignment to the converter, as for a bare attribute.
  return InferResult::UNKNOWN;
}

// A numpy.random call that returns an array is annotated as the list a
// numpy constructor is, so arithmetic on it is inferred as an array too.
template <class Json>
std::string
python_annotation<Json>::get_type_from_call_or_random(const Json &element)
{
  const std::string random = numpy_random::list_annotation(
    static_cast<const nlohmann::json &>(element["value"]),
    static_cast<const nlohmann::json &>(ast_));
  return random.empty() ? get_type_from_call(element) : random;
}

template <class Json>
bool python_annotation<Json>::is_numpy_array_ctor_call(
  const Json &call_value) const
{
  if (
    !call_value.is_object() ||
    call_value.value("_type", std::string()) != "Call" ||
    !call_value.contains("func") || !call_value["func"].is_object() ||
    call_value["func"].value("_type", std::string()) != "Attribute" ||
    !call_value["func"].contains("value") ||
    !call_value["func"]["value"].is_object() ||
    call_value["func"]["value"].value("_type", std::string()) != "Name")
    return false;

  static const std::set<std::string> numpy_array_ctors = {
    "array",
    "zeros",
    "ones",
    "full",
    "empty",
    "arange",
    "eye",
    "identity",
    "linspace"};
  const std::string method_name = call_value["func"].value("attr", "");
  const std::string module_alias = call_value["func"]["value"].value("id", "");
  return numpy_array_ctors.contains(method_name) &&
         is_imported_numpy_module_alias(
           static_cast<const nlohmann::json &>(ast_), module_alias);
}

template <class Json>
bool python_annotation<Json>::current_func_returns_name_directly(
  const std::string &name) const
{
  if (current_func == nullptr || !current_func->contains("body"))
    return false;

  const Json *block = &(*current_func)["body"];
  while (block->is_array() && !block->empty())
  {
    const Json &last = block->back();
    if (!last.is_object())
      return false;

    const std::string type = last.value("_type", std::string());
    if (type == "Return")
      return last.contains("value") && last["value"].is_object() &&
             last["value"].value("_type", std::string()) == "Name" &&
             last["value"].value("id", std::string()) == name;

    if (
      type != "If" || !last.contains("body") || !last["body"].is_array() ||
      !last.contains("orelse") || !last["orelse"].is_array() ||
      last["orelse"].empty())
      return false;

    // Only the trailing if/else's own two arms matter here -- reuse this
    // loop for the "then" arm and recurse once for the "else" arm, mirroring
    // the two-branch pattern get_function_definition's own check accepts.
    bool else_returns = false;
    {
      const Json *else_block = &last["orelse"];
      if (!else_block->is_array() || else_block->empty())
        return false;
      const Json &else_last = else_block->back();
      else_returns =
        else_last.is_object() &&
        else_last.value("_type", std::string()) == "Return" &&
        else_last.contains("value") && else_last["value"].is_object() &&
        else_last["value"].value("_type", std::string()) == "Name" &&
        else_last["value"].value("id", std::string()) == name;
    }
    if (!else_returns)
      return false;
    block = &last["body"];
  }
  return false;
}

template <class Json>
InferResult python_annotation<Json>::infer_type(
  const Json &stmt,
  const Json &body,
  std::string &inferred_type)
{
  if (stmt.empty())
    return InferResult::UNKNOWN;

  if (stmt["_type"] == "arg")
  {
    if (!stmt.contains("annotation") || stmt["annotation"].is_null())
      return InferResult::UNKNOWN;

    // A forward-reference (string) annotation `node: 'Foo'` is a Constant whose
    // value is the type-name string; a dotted annotation `node: mod.Robot` /
    // `node: a.b.Robot` is an Attribute whose last component (attr) is the type
    // name. Reading annotation["value"]["id"] blindly does operator[] on a JSON
    // string / a null and aborts with nlohmann type_error (#6284), so dispatch
    // on the node shape instead. The Attribute branch must precede the
    // value.id branch: for a single-dot annotation the Attribute's value is a
    // Name holding the module prefix (`mod`), so value.id would otherwise pick
    // the prefix rather than the type name (`Robot`).
    if (
      stmt["annotation"].contains("_type") &&
      stmt["annotation"]["_type"] == "Constant" &&
      stmt["annotation"].contains("value") &&
      stmt["annotation"]["value"].is_string())
      inferred_type = stmt["annotation"]["value"].template get<std::string>();
    else if (
      stmt["annotation"].contains("_type") &&
      stmt["annotation"]["_type"] == "Attribute" &&
      stmt["annotation"].contains("attr"))
      inferred_type = stmt["annotation"]["attr"].template get<std::string>();
    else if (
      stmt["annotation"].contains("value") &&
      stmt["annotation"]["value"].is_object() &&
      stmt["annotation"]["value"].contains("id"))
      inferred_type =
        stmt["annotation"]["value"]["id"].template get<std::string>();
    else if (stmt["annotation"].contains("id"))
      inferred_type = stmt["annotation"]["id"].template get<std::string>();
    else if (
      stmt["annotation"].contains("_type") &&
      stmt["annotation"]["_type"] == "BinOp")
    {
      // Handle union types such as str | None (PEP 604 syntax)
      const auto &left = stmt["annotation"]["left"];
      const auto &right = stmt["annotation"]["right"];

      // Check which side is None and extract the other type
      bool left_is_none =
        (left.contains("_type") && left["_type"] == "Constant" &&
         left.contains("value") && left["value"].is_null());
      bool right_is_none =
        (right.contains("_type") && right["_type"] == "Constant" &&
         right.contains("value") && right["value"].is_null());

      if (right_is_none && left.contains("id"))
        inferred_type = left["id"].template get<std::string>();
      else if (left_is_none && right.contains("id"))
        inferred_type = right["id"].template get<std::string>();
      else
        return InferResult::UNKNOWN;
    }
    else
      return InferResult::UNKNOWN;

    return InferResult::OK;
  }

  // Guard against bare return (value=null) or missing value key
  if (!stmt.contains("value") || stmt["value"].is_null())
    return InferResult::UNKNOWN;

  const auto &value_type = stmt["value"]["_type"];

  // Get type from RHS constant
  if (value_type == "Constant")
    inferred_type = get_type_from_constant(stmt["value"]);
  else if (value_type == "List")
  {
    // Non-empty literals stay as a bare ``list`` so the converter keeps its
    // permissive, per-element (possibly heterogeneous) handling.
    inferred_type = "list";

    // An *empty* literal leaves the element type unresolved, so a loop
    // variable bound from it (e.g. the ``for p in primes`` synthesised
    // from ``all(... for p in primes)``) gets an inconsistent bit-width
    // and trips assert_arith_2ops_consistency in integer arithmetic
    // (issue #3239). Recover the element type from the first
    // ``<target>.append(arg)`` in the same scope, but only commit to a
    // concrete ``list[int]`` when that argument actually resolves to an
    // int -- otherwise (object/float/str/unresolved) keep the permissive
    // bare ``list`` so object lists such as ``result = []; result.append(obj)``
    // are unaffected.
    const auto &elts = stmt["value"];
    if (
      (!elts.contains("elts") || elts["elts"].empty()) &&
      stmt.contains("targets") && stmt["targets"].is_array() &&
      !stmt["targets"].empty() && stmt["targets"][0].is_object() &&
      stmt["targets"][0].value("_type", std::string()) == "Name")
    {
      const std::string target_name =
        stmt["targets"][0].value("id", std::string());
      if (!target_name.empty())
      {
        // Only commit to list[int] when the first append argument resolves
        // to a *direct* integer scalar. An argument that borrows its
        // int-ness through an indirection -- e.g. ``result.append(actions[i])``
        // where ``actions`` is a heterogeneous object list mis-typed as
        // list[int] -- must keep the permissive bare ``list``, otherwise the
        // object elements collapse to ints and later attribute/method
        // resolution fails (jpl_1 regression).
        Json append_arg = find_first_append_arg(body, target_name);
        if (!append_arg.empty() && append_arg_is_plain_int(append_arg))
          inferred_type = "list[int]";
        else if (append_arg.empty())
        {
          const std::string heap_type = heap_list_type(body, target_name);
          if (!heap_type.empty())
            inferred_type = heap_type;
        }
      }
    }
  }
  else if (value_type == "Set")
    inferred_type = "set";
  else if (value_type == "Tuple")
    inferred_type = "tuple";
  else if (value_type == "Dict")
    inferred_type = get_dict_literal_type(stmt["value"]);
  else if (value_type == "Compare")
    inferred_type = "bool";
  else if (value_type == "UnaryOp") // Handle negative numbers
  {
    const auto &operand = stmt["value"]["operand"];
    const auto &operand_type = operand["_type"];
    if (operand_type == "Constant")
      inferred_type = get_type_from_constant(operand);
    else if (operand_type == "Name")
      inferred_type = get_type_from_rhs_variable(stmt, body);
    else if (operand_type == "BinOp")
    {
      // Handle unary operations on binary expressions like -a ** b
      Json temp_stmt = {{"value", operand}};
      inferred_type = get_type_from_binary_expr(temp_stmt, body);
    }
    else
    {
      // Any other operand, e.g. -c.speed in a sort key (#7745): infer the
      // operand (an unknown one leaves the assignment to the converter).
      const Json operand_stmt = {
        {"_type", "Assign"}, {"value", operand}, {"lineno", current_line_}};
      std::string operand_inferred;
      const InferResult operand_result =
        infer_type(operand_stmt, body, operand_inferred);
      if (operand_result != InferResult::OK)
        return operand_result;
      inferred_type = operand_inferred;
    }
    inferred_type = unary_result_type(stmt["value"], inferred_type);
  }

  // Get type from RHS variable
  else if (value_type == "Name" || value_type == "Subscript")
  {
    // If RHS is a function name (e.g. g = f), skip annotation so the
    // converter can infer the function-pointer type directly. The def may
    // also be nested in this function or the enclosing one.
    if (value_type == "Name" && stmt["value"].contains("id"))
    {
      const std::string id = stmt["value"]["id"].template get<std::string>();
      const auto defines = [&](const Json *scope) {
        return scope && (*scope).contains("body") &&
               !json_utils::try_find_function((*scope)["body"], id).empty();
      };
      const Json function =
        json_utils::try_find_function(ast_["body"], get_current_func_name());
      if (
        defines(&ast_) || defines(&function) || defines(current_func) ||
        defines(parent_func))
        return InferResult::UNKNOWN;
    }

    inferred_type = get_type_from_rhs_variable(stmt, body);
    if (inferred_type.empty() && value_type == "Name")
      return InferResult::UNKNOWN;
  }

  // Get type from RHS binary expression
  else if (value_type == "BinOp")
  {
    std::string got_type = operator_result_type(
      stmt["value"], get_type_from_binary_expr(stmt, body));
    if (!got_type.empty())
      inferred_type = got_type;
  }

  // Get type from conditional expressions (ternary operator)
  else if (value_type == "IfExp")
  {
    // A choice between functions is typed by the converter, as `g = f` is.
    if (!function_value_return_type(stmt["value"]).empty())
      return InferResult::UNKNOWN;
    return infer_type_from_ifexp(stmt["value"], body, inferred_type);
  }

  // Get type from top-level functions
  else if (
    value_type == "Call" && stmt["value"]["func"]["_type"] == "Name" &&
    !type_utils::is_python_model_func(stmt["value"]["func"]["id"]))
  {
    inferred_type = get_type_from_call(stmt);
    if (inferred_type.empty())
      return InferResult::UNKNOWN;
  }

  // Get type from methods and class methods
  else if (
    value_type == "Call" && stmt["value"]["func"]["_type"] == "Attribute")
  {
    // np.zeros/ones/full/array/... produce a concrete, fixed-shape array in
    // the converter, but the numpy operational model declares them as
    // returning the generic `list[float]` (numpy.py has no notion of the
    // converter's later concrete shape). That mismatch is harmless on its
    // own -- get_var_assign retypes the binding from the converted RHS
    // regardless of a stale list annotation -- except for exactly one
    // shape: a local variable the enclosing function then returns directly
    // (`a = np.zeros(3); return a`), where get_function_definition reads
    // this same generic list annotation from `function_node["returns"]`
    // *before* the body is converted and locks the function's own return
    // type to it (the array_return_local_* gap). Scope the decline to that
    // shape specifically -- ANY other numpy-constructor assignment (module
    // level, a parameter-feeding local, an unrelated local) keeps its usual
    // annotation, which other inference still depends on (e.g.
    // array_param_shape_metadata_success's module-level array passed into a
    // function that reads its shape).
    if (
      is_numpy_array_ctor_call(stmt["value"]) && stmt.contains("targets") &&
      stmt["targets"].is_array() && stmt["targets"].size() == 1 &&
      stmt["targets"][0].contains("id") &&
      current_func_returns_name_directly(
        stmt["targets"][0]["id"].template get<std::string>()))
      return InferResult::UNKNOWN;

    // Try get_type_from_call first (checks builtin_functions map)
    inferred_type = get_type_from_call_or_random(stmt);

    // If that didn't work, try get_type_from_method
    if (inferred_type.empty())
      inferred_type = get_type_from_method(stmt["value"]);

    // Handle module.Class() constructor calls (e.g., datetime.datetime(...))
    // Use the attribute name as the type if nothing else worked
    if (inferred_type.empty())
    {
      const auto &func = stmt["value"]["func"];
      if (
        func.contains("attr") && func.contains("value") &&
        func["value"]["_type"] == "Name" && func["value"].contains("id"))
      {
        std::string attr_name = func["attr"].template get<std::string>();

        // Only use attribute as type if it looks like a constructor call
        // (i.e., attribute name starts with uppercase)
        if (!attr_name.empty() && std::isupper(attr_name[0]))
          inferred_type = attr_name;
        // For method calls that couldn't be resolved, return UNKNOWN
        else
          return InferResult::UNKNOWN;
      }
      // Method call on subscript (e.g., nested[i].pop()): let converter infer
      else if (func.contains("value") && func["value"]["_type"] == "Subscript")
        return InferResult::UNKNOWN;
      // Method call on temporary instance (e.g., A().f()): let converter infer
      // if get_type_from_method couldn't resolve (class not in AST etc.)
      else if (func.contains("value") && func["value"]["_type"] == "Call")
        return InferResult::UNKNOWN;
      // Method call on nested attribute chain (e.g., a.b.c.f()): could not
      // resolve type - let converter infer
      else if (func.contains("value") && func["value"]["_type"] == "Attribute")
        return InferResult::UNKNOWN;
    }
  }
  else
    return infer_self_attribute_copy(stmt, inferred_type);

  return InferResult::OK;
}

/// `self.x = self.y`, with `self.x` stored nowhere else, takes the declared
/// type of `self.y`; otherwise `x` would be left as an untyped member (#9825).
template <class Json>
InferResult python_annotation<Json>::infer_self_attribute_copy(
  const Json &stmt,
  std::string &inferred_type)
{
  if (
    stmt.value("_type", "") != "Assign" || !stmt.contains("targets") ||
    stmt["targets"].size() != 1 ||
    stmt["targets"][0].value("_type", "") != "Attribute" ||
    stmt["targets"][0]["value"].value("id", "") != "self")
    return InferResult::UNKNOWN;
  size_t stores = 0;
  size_t name_reads = 0;
  count_attr_writers(
    ast_["body"],
    stmt["targets"][0]["attr"].template get<std::string>(),
    "",
    stores,
    name_reads,
    json_utils::class_copies_of(ast_, current_class_name_));
  if (stores != 1)
    return InferResult::UNKNOWN;
  inferred_type = self_attribute_type(stmt["value"]);
  return inferred_type.empty() ? InferResult::UNKNOWN : InferResult::OK;
}

// ---------- AST walkers and lookup ----------

/// Whether @p var_name is assigned more than once in the scopes
/// find_var_node_for_inference searches. That lookup returns the first
/// textual binding, so a rebound name must not be typed from it.
template <class Json>
bool python_annotation<Json>::is_rebound_in_scope(const std::string &var_name)
{
  // has_multiple_assignments_in_block takes the enclosing *node*, not its
  // body array -- it reads block["body"] itself.
  const Json func =
    json_utils::try_find_function(ast_["body"], get_current_func_name());
  if (
    !func.empty() &&
    json_utils::has_multiple_assignments_in_block(var_name, func))
    return true;

  return json_utils::has_multiple_assignments_in_block(var_name, ast_);
}

/// Whether the current function assigns parameter @p name a value whose type
/// is known and is not @p type, so the annotation no longer types every read.
template <class Json>
bool python_annotation<Json>::rebinds_param_type(
  const std::string &name,
  const std::string &type)
{
  // `axis = [axis]` reads the parameter while its rebinding is typed.
  if (!params_in_rebind_check_.insert(name).second)
    return false;
  const Json func = json_utils::find_function_by_path(
    ast_, json_utils::split_function_path(get_current_func_name()));
  std::vector<const Json *> values;
  if (func.contains("body"))
    json_utils::collect_plain_assigned_values(func["body"], name, values, true);
  const bool rebinds =
    std::any_of(values.begin(), values.end(), [&](const Json *value) {
      const std::string value_type = get_argument_type(*value);
      return !value_type.empty() && value_type != "Any" && value_type != type;
    });
  params_in_rebind_check_.erase(name);
  return rebinds;
}

template <class Json>
Json python_annotation<Json>::find_var_node_for_inference(
  const std::string &var_name)
{
  Json var_node =
    json_utils::find_var_decl(var_name, get_current_func_name(), ast_);

  // A name the current function binds only by unpacking, such as the target
  // of `for v, i, fp in rows:`, is typed by that unpacking (#12389).
  if (var_node.empty() && !get_current_func_name().empty())
  {
    const Json func = json_utils::find_function_by_path(
      ast_, json_utils::split_function_path(get_current_func_name()));
    if (func.contains("body"))
      var_node = find_annotated_assign(var_name, func["body"]);
  }

  if (
    !has_annotation(var_node) &&
    (var_node.empty() ||
     (var_node.contains("_type") && var_node["_type"] == "arg")) &&
    parent_func != nullptr)
  {
    if (
      (*parent_func).contains("args") &&
      (*parent_func)["args"].contains("args"))
    {
      var_node =
        find_annotated_assign(var_name, (*parent_func)["args"]["args"]);
      // Also search keyword-only args
      if (var_node.empty() && (*parent_func)["args"].contains("kwonlyargs"))
        var_node =
          find_annotated_assign(var_name, (*parent_func)["args"]["kwonlyargs"]);
    }

    if (!has_annotation(var_node) && (*parent_func).contains("body"))
      var_node = find_annotated_assign(var_name, (*parent_func)["body"]);
  }

  if (
    !has_annotation(var_node) &&
    (var_node.empty() ||
     (var_node.contains("_type") && var_node["_type"] == "arg")))
  {
    Json global_var_node = json_utils::find_var_decl(var_name, "", ast_);
    if (!global_var_node.empty())
      var_node = global_var_node;
  }

  if (!has_annotation(var_node) && var_node.empty())
    var_node = find_annotated_assign(var_name, ast_["body"]);

  return var_node;
}

template <class Json>
bool python_annotation<Json>::append_arg_is_plain_int(const Json &arg)
{
  const std::string type = arg.value("_type", std::string());

  if (type == "Constant")
    return get_type_from_constant(arg) == "int";

  if (type == "BinOp" || type == "UnaryOp")
    return get_argument_type(arg) == "int";

  if (type == "Name")
  {
    Json var_node = find_var_node_for_inference(arg.value("id", std::string()));
    // An int annotation (e.g. a ``for n in range(...)`` target the
    // annotation pass typed as ``n: int``) is trustworthy.
    if (has_annotation(var_node))
      return json_utils::get_annotation_type_name(var_node["annotation"]) ==
             "int";
    // Otherwise follow the binding's RHS; a name bound to a subscript,
    // attribute, or call lands on the default branch below and is rejected.
    if (var_node.contains("value") && var_node["value"].is_object())
      return append_arg_is_plain_int(var_node["value"]);
    return false;
  }

  // Subscript / Attribute / Call / ... -- indirection, do not trust.
  return false;
}

template <class Json>
bool python_annotation<Json>::expr_calls_function(
  const Json &node,
  const std::string &func_name)
{
  if (node.is_object())
  {
    auto type_it = node.find("_type");
    if (type_it != node.end() && *type_it == "Call")
    {
      auto func_it = node.find("func");
      if (func_it != node.end() && func_it->is_object())
      {
        auto ft = func_it->find("_type");
        auto fid = func_it->find("id");
        if (
          ft != func_it->end() && *ft == "Name" && fid != func_it->end() &&
          *fid == func_name)
          return true;
      }
    }
    for (auto it = node.begin(); it != node.end(); ++it)
      if (expr_calls_function(*it, func_name))
        return true;
  }
  else if (node.is_array())
  {
    for (const Json &child : node)
      if (expr_calls_function(child, func_name))
        return true;
  }
  return false;
}

template <class Json>
bool python_annotation<Json>::arithmetic_reads_attribute(const Json &node)
{
  const std::string type = node.value("_type", std::string());
  if (type == "Attribute")
    return true;
  if (type == "BinOp")
    return arithmetic_reads_attribute(node["left"]) ||
           arithmetic_reads_attribute(node["right"]);
  return type == "UnaryOp" && arithmetic_reads_attribute(node["operand"]);
}

/// Marks a `return <name>` whose type is unknown. Not a valid type name.
static const char *const untyped_name_return = "?";

/// Whether @p types is non-empty and holds only types whose values an
/// untyped (pointer-sized) return slot can carry; a float cannot.
static bool all_pointer_sized_scalars(const std::set<std::string> &types)
{
  static const std::set<std::string> scalars = {"bool", "int", "str"};
  return !types.empty() &&
         std::all_of(types.begin(), types.end(), [](const std::string &t) {
           return scalars.contains(t);
         });
}

// Whether `store` assigns the `self.<attr>` that `returned` reads.
template <class Json>
static bool stores_returned_attribute(const Json &store, const Json &returned)
{
  const auto is_self_attr = [](const Json &node) {
    return node.is_object() && node.value("_type", "") == "Attribute" &&
           node["value"].value("_type", "") == "Name" &&
           node["value"].value("id", "") == "self";
  };
  const std::string type = store.value("_type", "");
  const Json *target = nullptr;
  if (type == "AnnAssign")
    target = &store["target"];
  else if (type == "Assign" && store["targets"].size() == 1)
    target = &store["targets"][0];
  return target && is_self_attr(*target) && is_self_attr(returned) &&
         store.contains("value") && store["value"].is_object() &&
         (*target)["attr"] == returned["attr"];
}

template <class Json>
void python_annotation<Json>::collect_return_types(
  const Json &body,
  const std::string &func_name,
  std::set<std::string> &types)
{
  const Json *previous = nullptr;
  for (const Json &stmt : body)
  {
    const Json *before = previous;
    previous = &stmt;
    // A nested function or class owns its own `return` statements: Python
    // scopes them to the nested definition, so they must not leak into the
    // enclosing function's inferred return type. Without this guard, an
    // unannotated function whose body declares a nested helper that returns a
    // different type (e.g. a `check()` returning bool) would wrongly inherit
    // that type, mis-categorising the enclosing return and breaking downstream
    // type-dependent logic such as the cross-type `==` fold (GitHub #4807).
    const std::string &stmt_type = stmt["_type"];
    if (
      stmt_type == "FunctionDef" || stmt_type == "AsyncFunctionDef" ||
      stmt_type == "ClassDef")
      continue;

    // Found a return statement
    if (stmt["_type"] == "Return" && !stmt["value"].is_null())
    {
      // `self.x = v` then `return self.x` returns v, not what the attribute
      // was first bound to (#11153).
      const Json &return_val = before && stores_returned_attribute(
                                            *before, stmt["value"])
                                 ? (*before)["value"]
                                 : stmt["value"];

      // Skip self-recursive returns. A bare `return f(...)` or a compound
      // expression embedding a recursive call (e.g. `return f(n-1) + f(n-2)`)
      // would re-enter return-type inference for `f` while `f` is still under
      // analysis, recursing until the stack overflows. The base-case returns
      // supply the type; the recursive combination cannot add a new one.
      if (expr_calls_function(return_val, func_name))
        continue;

      // Handle function calls (including nested functions)
      if (
        return_val["_type"] == "Call" && return_val.contains("func") &&
        return_val["func"]["_type"] == "Name")
      {
        const std::string &called_func = return_val["func"]["id"];

        // get_function_return_type has no access to this call's arguments.
        const std::string arg_dependent = arg_dependent_call_type(return_val);
        if (!arg_dependent.empty())
        {
          types.insert(arg_dependent);
          continue;
        }

        // Try to get the return type of the called function
        try
        {
          std::string called_func_type =
            get_function_return_type(called_func, ast_);
          if (!called_func_type.empty() && called_func_type != "NoneType")
          {
            types.insert(called_func_type);
            continue;
          }
        }
        catch (std::runtime_error &)
        {
          // Not a function: a variable or parameter holding one (#8669).
          const std::string held =
            function_value_return_type(return_val["func"], &return_val);
          if (!held.empty())
          {
            types.insert(held);
            continue;
          }
        }
      }

      // Method calls that always return a list (e.g. `s.split()`). These have
      // an Attribute func, so the Name-call branch above misses them, and
      // get_argument_type cannot type the result when the receiver is an
      // unannotated parameter -- it returns "". Dropping the list branch lets a
      // sibling scalar return (e.g. `return len(s)`) annotate the whole
      // function as that scalar, which mistypes the list path and makes its
      // call result const-fold to a bogus size-1 list. Recording "list" here
      // means a mixed list+scalar body collects {list, scalar}, which
      // infer_from_return_statements leaves unannotated (distinct bases) so the
      // converter's per-RETURN inference types each path correctly.
      if (
        return_val["_type"] == "Call" && return_val.contains("func") &&
        return_val["func"]["_type"] == "Attribute" &&
        return_val["func"].contains("attr") &&
        get_string_method_return_type(return_val["func"]["attr"]) == "list")
      {
        types.insert("list");
        continue;
      }

      // Reuse get_argument_type to infer the return value type. "Any" for
      // arithmetic over an attribute read only means the attribute's type is
      // unknown here. The converter types the result from the class's member
      // types, whereas an "Any" return would make it a double (#8942).
      std::string inferred_type = get_argument_type(return_val);
      // "Any" for a name only means its value's type is unknown here (#9929).
      if (
        (inferred_type.empty() || inferred_type == "Any") &&
        return_val["_type"] == "Name")
        types.insert(untyped_name_return);
      else if (
        !inferred_type.empty() &&
        (inferred_type != "Any" || !arithmetic_reads_attribute(return_val)))
        types.insert(inferred_type);
    }

    // Recursively check nested blocks (if/while/for/try)
    if (stmt.contains("body") && stmt["body"].is_array())
      collect_return_types(stmt["body"], func_name, types);

    if (stmt.contains("orelse") && stmt["orelse"].is_array())
      collect_return_types(stmt["orelse"], func_name, types);
  }
}

template <class Json>
std::string python_annotation<Json>::infer_from_return_statements(
  const Json &body,
  const std::string &func_name,
  bool *divergent)
{
  std::set<std::string> types;
  collect_return_types(body, func_name, types);
  const bool returns_untyped_name = types.erase(untyped_name_return) != 0;

  // Drop non-informative markers when concrete return types are also present.
  //   - NoneType: a `return None` alongside value returns marks the function as
  //     Optional; that optionality is handled separately by the caller's
  //     has_return_none() check (mixed value+None -> Optional wrapping), so it
  //     must not suppress the value-type inference (e.g. `return 0` /
  //     `return None` must still infer `int`, GitHub #3563).
  //   - Any: an under-specified branch (e.g. `return arr` for a not-yet-typed
  //     parameter) carries no type information and must not veto a sibling
  //     branch that does (GitHub quixbugs mergesort).
  // Both are kept only when sole, so a function returning just None/Any is
  // still annotated.
  if (types.size() > 1)
  {
    types.erase("NoneType");
    types.erase("Any");
  }

  // A name of unknown type, e.g. an unannotated parameter no call site types
  // (#9069), may hold any value, so a sibling scalar return does not type it.
  if (returns_untyped_name && all_pointer_sized_scalars(types))
  {
    if (divergent)
      *divergent = true;
    return "";
  }

  // Exactly one inferred return type: narrow the function to it.
  if (types.size() == 1)
    return *types.begin();

  if (types.empty())
    return "";

  // Branches return different numeric-tower types (e.g. `int` on one path and
  // `float` on another). Python promotes within bool < int < float < complex,
  // so widen to the broadest present rather than leaving it unannotated. This
  // matches the int->float promotion the ternary (IfExp) inference already
  // applies and keeps numeric functions concretely typed.
  {
    static const std::map<std::string, int> numeric_rank = {
      {"bool", 0}, {"int", 1}, {"float", 2}, {"complex", 3}};
    std::string widest;
    int best = -1;
    for (const std::string &t : types)
    {
      auto it = numeric_rank.find(t);
      if (it == numeric_rank.end())
      {
        widest.clear();
        break;
      }
      if (it->second > best)
      {
        best = it->second;
        widest = t;
      }
    }
    if (!widest.empty())
      return widest;
  }

  // All remaining types share one collection base (e.g. `list` / `list[int]` /
  // `list[list]`, or `dict` / `dict[...]`): they are the same kind of container
  // and differ only in how precisely the element is known. Returning "" here
  // would strip the collection-ness and break callers that iterate the result
  // (quixbugs mergesort/subsequences). When exactly one element-typed
  // ("bracketed") form is present — e.g. {list, list[int]} from a bare list
  // literal alongside a typed one — return it so comprehensions and element
  // access still see the element type. When the branches disagree on the
  // element type itself (e.g. {list[int], list[str]}), fall back to the bare
  // base: still iterable, without asserting a false element type.
  {
    auto base_of = [](const std::string &t) {
      auto p = t.find('[');
      return p == std::string::npos ? t : t.substr(0, p);
    };
    const std::string base = base_of(*types.begin());
    std::string bracketed;
    bool same_base = true;
    bool conflicting_elements = false;
    for (const std::string &t : types)
    {
      if (base_of(t) != base)
      {
        same_base = false;
        break;
      }
      if (t != base) // an element-typed form, e.g. list[int]
      {
        if (!bracketed.empty() && bracketed != t)
          conflicting_elements = true;
        bracketed = t;
      }
    }
    if (same_base)
      return (bracketed.empty() || conflicting_elements) ? base : bracketed;
  }

  // Either no return value could be typed, or distinct branches return
  // incompatible types (e.g. a `return -1` sentinel alongside a `return
  // bin(...)` string, the common HumanEval shape). Leaving the function
  // unannotated keeps the converter from narrowing it to one branch's type,
  // which would otherwise make the cross-type `==`/`!=` fold collapse a valid
  // comparison against the other branch's type to a constant False
  // (GitHub #5157). Mirrors the mixed value+None -> Optional handling above.
  if (divergent)
    *divergent = true;
  return "";
}

template <class Json>
const Json python_annotation<Json>::find_annotated_assign(
  const std::string &node_name,
  const Json &body)
{
  for (const Json &elem : body)
  {
    // Check if this element is the variable we're looking for
    if (
      elem.contains("_type") &&
      ((elem["_type"] == "AnnAssign" && elem.contains("target") &&
        elem["target"].contains("id") &&
        elem["target"]["id"].template get<std::string>() == node_name) ||
       (elem["_type"] == "Assign" && elem.contains("targets") &&
        elem["targets"].is_array() && !elem["targets"].empty() &&
        elem["targets"][0].contains("_type") &&
        elem["targets"][0]["_type"] == "Name" &&
        elem["targets"][0].contains("id") &&
        elem["targets"][0]["id"].template get<std::string>() == node_name) ||
       (elem["_type"] == "arg" && elem["arg"] == node_name)))
    {
      return elem;
    }

    // Tuple/list unpacking assignment (`A, B = rhs`): synthesise an
    // AnnAssign so callers reading node["annotation"]["id"] resolve the
    // destructured element's type (GitHub #4532).
    if (
      Json synth = match_unpacking_assignment(elem, node_name); !synth.empty())
      return synth;

    // Recursively search inside nested blocks
    if (elem.contains("_type"))
    {
      const std::string &elem_type = elem["_type"];

      // Search inside If blocks (both if and else branches)
      if (elem_type == "If")
      {
        if (elem.contains("body") && !elem["body"].empty())
        {
          Json result = find_annotated_assign(node_name, elem["body"]);
          if (!result.empty())
            return result;
        }
        if (elem.contains("orelse") && !elem["orelse"].empty())
        {
          Json result = find_annotated_assign(node_name, elem["orelse"]);
          if (!result.empty())
            return result;
        }
      }
      // Search inside While blocks
      else if (elem_type == "While")
      {
        if (elem.contains("body") && !elem["body"].empty())
        {
          Json result = find_annotated_assign(node_name, elem["body"]);
          if (!result.empty())
            return result;
        }
      }
      // Search inside For blocks
      else if (elem_type == "For")
      {
        if (elem.contains("body") && !elem["body"].empty())
        {
          Json result = find_annotated_assign(node_name, elem["body"]);
          if (!result.empty())
            return result;
        }
      }
      // Search inside Try blocks
      else if (elem_type == "Try")
      {
        if (elem.contains("body") && !elem["body"].empty())
        {
          Json result = find_annotated_assign(node_name, elem["body"]);
          if (!result.empty())
            return result;
        }
        if (elem.contains("handlers") && !elem["handlers"].empty())
        {
          for (const Json &handler : elem["handlers"])
          {
            if (handler.contains("body") && !handler["body"].empty())
            {
              Json result = find_annotated_assign(node_name, handler["body"]);
              if (!result.empty())
                return result;
            }
          }
        }
      }
    }
  }
  return Json();
}

template <class Json>
Json python_annotation<Json>::find_receiver_decl(const std::string &obj)
{
  Json node = json_utils::find_var_decl(obj, get_current_func_name(), ast_);
  if (!node.empty())
    return node;
  // A name bound only by unpacking (`a, b = f()`) has no plain assignment.
  const Json &body =
    current_func != nullptr ? (*current_func)["body"] : ast_["body"];
  return find_annotated_assign(obj, body);
}

template <class Json>
Json python_annotation<Json>::match_unpacking_assignment(
  const Json &elem,
  const std::string &node_name)
{
  if (
    !elem.contains("_type") || elem["_type"] != "Assign" ||
    !elem.contains("targets") || !elem["targets"].is_array() ||
    elem["targets"].empty())
    return Json();
  const Json &target = elem["targets"][0];
  if (
    !target.is_object() || !target.contains("_type") ||
    (target["_type"] != "Tuple" && target["_type"] != "List") ||
    !target.contains("elts") || !target["elts"].is_array())
    return Json();

  const Json &elts = target["elts"];
  for (size_t i = 0; i < elts.size(); ++i)
  {
    if (
      !elts[i].is_object() || !elts[i].contains("_type") ||
      elts[i]["_type"] != "Name" || !elts[i].contains("id") ||
      elts[i]["id"] != node_name)
      continue;
    std::string elem_type = elem.contains("value")
                              ? infer_unpacked_element_type(elem["value"], i)
                              : "Any";
    return Json{
      {"_type", "AnnAssign"},
      {"target", Json{{"_type", "Name"}, {"id", node_name}}},
      {"annotation", Json{{"_type", "Name"}, {"id", elem_type}}},
      {"lineno", elem.value("lineno", 0)}};
  }
  return Json();
}

// ---------- per-class subscript-key tuple inference ----------

template <class Json>
std::vector<std::string>
python_annotation<Json>::infer_subscript_key_tuple_types(
  const std::string &class_name)
{
  // Unanimous-wins on per-position element types. The first qualifying
  // site fixes the expected type vector; any later site that disagrees on
  // arity or on a per-position type abandons synthesis so the existing
  // void* default keeps working for those call sites.
  bool any_reject = false;
  std::vector<std::string> expected;
  auto reducer = [&](const Json &elts, const Json *enclosing_func) {
    if (any_reject)
      return;
    std::vector<std::string> types =
      infer_tuple_element_types(elts, enclosing_func);
    if (types.empty())
    {
      any_reject = true;
      return;
    }
    if (expected.empty())
      expected = std::move(types);
    else if (expected != types)
      any_reject = true;
  };

  auto scan = [&](const Json &ast) {
    std::unordered_map<std::string, std::string> var_to_class;
    collect_class_instance_map(ast, var_to_class);
    visit_class_tuple_subscripts(ast, class_name, var_to_class, reducer);
  };

  scan(ast_);
  for (const Json *extra : extra_subscript_inference_asts_)
    scan(*extra);

  if (any_reject)
    return {};
  return expected;
}

template <class Json>
void python_annotation<Json>::collect_class_instance_map(
  const Json &ast,
  std::unordered_map<std::string, std::string> &out) const
{
  auto record = [&](const Json &target_id, const Json &annotation) {
    if (
      !target_id.is_string() || !annotation.is_object() ||
      !annotation.contains("_type") || annotation["_type"] != "Name" ||
      !annotation.contains("id") || !annotation["id"].is_string())
      return;
    out[target_id.template get<std::string>()] =
      annotation["id"].template get<std::string>();
  };

  std::function<void(const Json &)> walk = [&](const Json &node) {
    if (node.is_object())
    {
      if (
        node.contains("_type") && node["_type"] == "AnnAssign" &&
        node.contains("target") && node["target"].is_object() &&
        node["target"].contains("_type") && node["target"]["_type"] == "Name" &&
        node["target"].contains("id") && node.contains("annotation"))
        record(node["target"]["id"], node["annotation"]);
      else if (
        node.contains("_type") && node["_type"] == "arg" &&
        node.contains("arg") && node.contains("annotation"))
        record(node["arg"], node["annotation"]);
      for (auto it = node.begin(); it != node.end(); ++it)
        walk(it.value());
    }
    else if (node.is_array())
    {
      for (const auto &elem : node)
        walk(elem);
    }
  };

  if (ast.is_object() && ast.contains("body"))
    walk(ast["body"]);
}

template <class Json>
template <typename Visitor>
void python_annotation<Json>::visit_class_tuple_subscripts(
  const Json &node,
  const std::string &class_name,
  const std::unordered_map<std::string, std::string> &var_to_class,
  Visitor &&visit,
  const Json *enclosing_func)
{
  if (node.is_object())
  {
    const Json *next_enclosing = enclosing_func;
    if (
      node.contains("_type") &&
      (node["_type"] == "FunctionDef" || node["_type"] == "AsyncFunctionDef"))
      next_enclosing = &node;

    if (
      node.contains("_type") && node["_type"] == "Subscript" &&
      node.contains("value") && node["value"].is_object() &&
      node["value"].contains("_type") && node["value"]["_type"] == "Name" &&
      node["value"].contains("id") && node.contains("slice") &&
      node["slice"].is_object() && node["slice"].contains("_type") &&
      node["slice"]["_type"] == "Tuple" && node["slice"].contains("elts") &&
      node["slice"]["elts"].is_array() && !node["slice"]["elts"].empty())
    {
      auto it =
        var_to_class.find(node["value"]["id"].template get<std::string>());
      if (it != var_to_class.end() && it->second == class_name)
        visit(node["slice"]["elts"], next_enclosing);
    }
    for (auto it = node.begin(); it != node.end(); ++it)
      visit_class_tuple_subscripts(
        it.value(), class_name, var_to_class, visit, next_enclosing);
  }
  else if (node.is_array())
  {
    for (const auto &elem : node)
      visit_class_tuple_subscripts(
        elem, class_name, var_to_class, visit, enclosing_func);
  }
}

template <class Json>
std::string python_annotation<Json>::resolve_name_in_enclosing_func(
  const std::string &name,
  const Json &enclosing_func)
{
  auto lookup = [&](const Json &scope) -> std::string {
    Json node = find_annotated_assign(name, scope);
    if (has_annotation(node))
      return json_utils::get_annotation_type_name(node["annotation"]);
    return "";
  };

  if (enclosing_func.contains("args"))
  {
    const Json &arg_spec = enclosing_func["args"];
    for (const char *key : {"args", "kwonlyargs"})
      if (arg_spec.contains(key))
        if (std::string t = lookup(arg_spec[key]); !t.empty())
          return t;
  }
  if (enclosing_func.contains("body"))
    return lookup(enclosing_func["body"]);
  return "";
}

template <class Json>
std::string python_annotation<Json>::resolve_wildcard_import_func(
  const std::string &func_name)
{
  if (!module_manager_ || !ast_.contains("body"))
    return "";
  for (const auto &node : ast_["body"])
  {
    if (
      !node.contains("_type") || node["_type"] != "ImportFrom" ||
      !node.contains("names") || !node.contains("module") ||
      node["module"].is_null())
      continue;
    bool is_star = false;
    for (const auto &name : node["names"])
      if (name.contains("name") && name["name"] == "*")
      {
        is_star = true;
        break;
      }
    if (!is_star)
      continue;
    auto module = module_manager_->get_module(node["module"]);
    if (!module || !module->star_import_binds(func_name))
      continue;
    auto func_info = module->get_function(func_name);
    if (func_info.name_.empty())
      continue;
    if (func_info.return_type_.empty() || func_info.return_type_ == "NoneType")
      return func_name;
    return func_info.return_type_;
  }
  return "";
}

template <class Json>
bool python_annotation<Json>::reads_import(
  const std::string &name,
  const Json &use) const
{
  if (parent_func)
    return false;
  for (const auto &node : ast_["body"])
  {
    const Json names = node.value("names", Json::array());
    if (
      node.value("_type", "") != "ImportFrom" ||
      std::none_of(names.begin(), names.end(), [](const Json &alias) {
        return alias.value("name", "") == "*";
      }))
      continue;
    const Json from = node.value("module", Json());
    const auto module =
      module_manager_ && from.is_string()
        ? module_manager_->get_module(from.template get<std::string>())
        : nullptr;
    if (
      !module || !module->star_import_binds(name) ||
      module->get_function(name).name_.empty())
      return false;
  }
  try
  {
    return python_converter::binding_is_import(
             ast_,
             python_converter::module_scope_bindings(ast_, name),
             current_func,
             !current_class_name_.empty(),
             current_func == nullptr,
             name,
             use)
      .value_or(false);
  }
  catch (const std::runtime_error &)
  {
    return false;
  }
}

template <class Json>
std::string python_annotation<Json>::resolve_expr_in_enclosing_func(
  const Json &elt,
  const Json &enclosing_func)
{
  if (!elt.contains("_type"))
    return "";
  const std::string &t = elt["_type"];
  if (t == "Constant")
    return get_type_from_constant(elt);
  if (t == "Name" && elt.contains("id"))
    return resolve_name_in_enclosing_func(elt["id"], enclosing_func);
  if (t == "UnaryOp" && elt.contains("operand"))
    return unary_result_type(
      elt, resolve_expr_in_enclosing_func(elt["operand"], enclosing_func));
  if (t == "BinOp" && elt.contains("left") && elt.contains("right"))
  {
    std::string l = resolve_expr_in_enclosing_func(elt["left"], enclosing_func);
    std::string r =
      resolve_expr_in_enclosing_func(elt["right"], enclosing_func);
    if (l.empty() || r.empty())
      return "";
    if (l == "float" || r == "float")
      return "float";
    if (l == "int" && r == "int")
      return "int";
    return "";
  }
  return "";
}

template <class Json>
std::vector<std::string> python_annotation<Json>::infer_tuple_element_types(
  const Json &elts,
  const Json *enclosing_func)
{
  std::vector<std::string> types;
  types.reserve(elts.size());
  for (const Json &elt : elts)
  {
    if (!elt.contains("_type"))
      return {};
    const std::string &t = elt["_type"];
    if (t == "Slice")
    {
      types.emplace_back("slice");
      continue;
    }
    if (
      t == "Call" && elt.contains("func") && elt["func"].is_object() &&
      elt["func"].contains("_type") && elt["func"]["_type"] == "Name" &&
      elt["func"].contains("id") && elt["func"]["id"] == "slice")
    {
      types.emplace_back("slice");
      continue;
    }
    std::string resolved;
    if (enclosing_func != nullptr)
      resolved = resolve_expr_in_enclosing_func(elt, *enclosing_func);
    if (resolved.empty())
      resolved = get_argument_type(elt);
    if (resolved.empty() || resolved == "Any")
      return {};
    types.push_back(std::move(resolved));
  }
  return types;
}

// ---------- function-call collection and parameter inference ----------

template <class Json>
std::vector<Json> python_annotation<Json>::find_function_calls(
  const std::string &func_name,
  const Json &body)
{
  std::vector<Json> calls;
  find_function_calls_recursive(func_name, body, calls);
  return calls;
}

template <class Json>
void python_annotation<Json>::find_function_calls_recursive(
  const std::string &func_name,
  const Json &node,
  std::vector<Json> &calls)
{
  if (node.is_object())
  {
    // Check if this is a function call to our target function
    if (
      node.contains("_type") && node["_type"] == "Call" &&
      node.contains("func") && node["func"]["_type"] == "Name" &&
      node["func"]["id"] == func_name)
    {
      calls.push_back(node);
    }

    // Recursively search all fields
    for (auto it = node.begin(); it != node.end(); ++it)
      find_function_calls_recursive(func_name, it.value(), calls);
  }
  else if (node.is_array())
  {
    for (const auto &element : node)
      find_function_calls_recursive(func_name, element, calls);
  }
}

template <class Json>
std::vector<std::string>
python_annotation<Json>::collect_parameter_types_from_calls(
  size_t param_index,
  const std::vector<Json> &function_calls)
{
  std::vector<std::string> types;
  std::unordered_set<std::string> seen;

  for (const Json &call : function_calls)
  {
    if (!call.contains("args") || param_index >= call["args"].size())
      continue;

    std::string arg_type = get_argument_type(call["args"][param_index]);
    if (arg_type.empty())
      continue;

    if (seen.insert(arg_type).second)
      types.push_back(arg_type);
  }

  return types;
}

template <class Json>
std::vector<std::string>
python_annotation<Json>::infer_tuple_param_types_from_calls(
  size_t param_index,
  const std::vector<Json> &function_calls)
{
  std::vector<std::string> result;
  bool initialized = false;

  for (const Json &call : function_calls)
  {
    if (!call.contains("args") || param_index >= call["args"].size())
      continue;

    const Json &arg = call["args"][param_index];
    if (
      !arg.contains("_type") || arg["_type"] != "Tuple" ||
      !arg.contains("elts"))
      return {};

    std::vector<std::string> shape;
    shape.reserve(arg["elts"].size());
    for (const Json &elt : arg["elts"])
    {
      std::string t = get_argument_type(elt);
      // Empty result and bare container kinds without parameters all
      // resolve to incomplete/empty types downstream. Clamp them to "Any"
      // so the synthesised struct never carries an empty_typet() component.
      if (t.empty() || t == "tuple" || t == "list" || t == "dict")
        t = "Any";
      shape.push_back(std::move(t));
    }

    if (!initialized)
    {
      result = std::move(shape);
      initialized = true;
    }
    else
    {
      if (shape.size() != result.size())
        return {};
      for (size_t k = 0; k < result.size(); ++k)
        if (result[k] != shape[k])
          result[k] = "Any";
    }
  }

  return result;
}

/// Whether the function at @p ctx, or the enclosing one that binds @p name,
/// assigns @p name after binding it, so its declaration says nothing of the
/// value at a later call.
template <class Json>
static bool rebound_in_function(
  const std::string &name,
  const std::string &ctx,
  const Json &ast)
{
  const std::vector<std::string> path = json_utils::split_function_path(ctx);
  for (size_t depth = path.size(); depth > 0; --depth)
  {
    const Json func = json_utils::find_function_by_path(
      ast, std::vector<std::string>(path.begin(), path.begin() + depth));
    const Json decl = json_utils::find_var_in_function(name, func);
    if (decl.empty())
      continue;
    if (decl.value("_type", "") == "arg")
    {
      // get_var_node falls back to the parameter when nothing assigns it.
      const Json bound = json_utils::get_var_node(name, func);
      return bound.is_object() && bound.value("_type", "") != "arg";
    }
    return json_utils::has_multiple_assignments_in_block(name, func);
  }
  return false;
}

/// The type of call argument @p arg in the scope of the function at
/// @p scope, or "" if unknown there or if that function rebinds the name.
template <class Json>
std::string python_annotation<Json>::caller_arg_type(
  const Json &arg,
  const caller_scopet &scope)
{
  if (scope.in_lambda)
    return "";
  if (
    arg.value("_type", "") == "Name" &&
    rebound_in_function(arg["id"].template get<std::string>(), scope.ctx, ast_))
    return "";
  const std::string saved_ctx = current_func_name_context_;
  current_func_name_context_ = scope.ctx;
  const std::string type = get_argument_type(arg);
  current_func_name_context_ = saved_ctx;
  return type;
}

/// The scope of the nodes nested in @p node, which lies in @p scope.
template <class Json>
python_annotation<Json>::caller_scopet
python_annotation<Json>::inner_scope(
  const Json &node,
  const caller_scopet &scope)
{
  caller_scopet inner = scope;
  const std::string kind = node.value("_type", "");
  if (kind == "ClassDef" && scope.ctx.empty())
    inner.class_prefix = node.value("name", "") + "@C@";
  else if (kind == "FunctionDef" || kind == "AsyncFunctionDef")
  {
    const std::string name = node.value("name", "");
    inner.ctx =
      scope.ctx.empty() ? scope.class_prefix + name : scope.ctx + "@F@" + name;
    inner.class_prefix.clear();
  }
  else if (kind == "Lambda")
    inner.in_lambda = true;
  return inner;
}

/// Append to @p types the type of argument @p index at each call to
/// @p callee made in a function nested in @p node, resolved in that caller's
/// scope, or "" where it is unknown. The call-site inference resolves names
/// in the callee's scope, where a caller's local or parameter is not visible.
/// A recursive call with an unknown argument is left out: it passes on only
/// what the other calls supply.
template <class Json>
void python_annotation<Json>::collect_caller_arg_types(
  const std::string &callee,
  size_t index,
  const Json &node,
  const caller_scopet &scope,
  std::vector<std::string> &types)
{
  if (node.is_array())
  {
    for (const auto &elem : node)
      collect_caller_arg_types(callee, index, elem, scope, types);
    return;
  }
  if (!node.is_object())
    return;

  const caller_scopet inner = inner_scope(node, scope);
  if (
    node.value("_type", "") == "Call" && scope.ctx != scope.root &&
    node.contains("args") &&
    index < node["args"].size() && node["func"].value("_type", "") == "Name" &&
    node["func"].value("id", "") == callee)
  {
    const std::string type = caller_arg_type(node["args"][index], scope);
    const std::string callee_path =
      scope.root.empty() ? callee : scope.root + "@F@" + callee;
    if (!type.empty() || scope.ctx != callee_path)
      types.push_back(type);
  }

  for (auto it = node.begin(); it != node.end(); ++it)
    collect_caller_arg_types(callee, index, it.value(), inner, types);
}

/// The types of argument @p index at the calls to @p func_name that the
/// call-site inference cannot see, typed in their callers' scopes.
template <class Json>
std::vector<std::string> python_annotation<Json>::caller_arg_types(
  const std::string &func_name,
  size_t index,
  const Json &search_context,
  const std::string &root)
{
  caller_scopet scope;
  scope.root = root;
  scope.ctx = scope.root;
  std::vector<std::string> types;
  collect_caller_arg_types(func_name, index, search_context, scope, types);
  return types;
}

/// Whether two call-site types agree: equal, or the same container where one
/// spells only the bare kind (`[]` beside `list[int]`), as the call-site
/// inference already treats them.
static bool call_site_types_agree(const std::string &a, const std::string &b)
{
  if (a == b)
    return true;
  const size_t a_bracket = a.find('[');
  const size_t b_bracket = b.find('[');
  return (a_bracket == std::string::npos || b_bracket == std::string::npos) &&
         a.substr(0, a_bracket) == b.substr(0, b_bracket);
}

/// The call sites' type for parameter @p param_index of @p func_name, or ""
/// when a call made in another function passes a value of another or unknown
/// type (`f("s")` and, in `h`, `f(y)` with `y` an int typed `x` as str).
template <class Json>
std::string python_annotation<Json>::infer_parameter_type_at_call_sites(
  const std::string &func_name,
  size_t param_index,
  const std::vector<Json> &function_calls,
  const Json &search_context)
{
  std::string inferred =
    infer_parameter_type_from_calls(param_index, function_calls);
  const std::vector<std::string> callers =
    caller_arg_types(
      func_name, param_index, search_context, current_func_name_context_);
  // Every call is made in another function, whose scope alone can type its
  // argument (`find(pkt.ident)` with `pkt` a caller's local, #8672).
  if (
    inferred.empty() && !callers.empty() &&
    callers.size() == function_calls.size())
    inferred = callers.front();
  for (const std::string &type : callers)
    if (!call_site_types_agree(type, inferred))
      return "";
  return inferred;
}

/// Whether @p func_name can be specialized on @p call_types, the types its
/// call sites show, after adding those passed by calls made in another
/// function. Not if one of those passes a value of unknown type. One passing
/// Any is left to the original, which a list specialization keeps typed from
/// all its calls, such as the call in the original of a specialised caller.
template <class Json>
bool python_annotation<Json>::specializable_at_call_sites(
  const std::string &func_name,
  size_t param_index,
  std::vector<std::string> &call_types,
  const Json &search_context,
  const std::string &call_site_context)
{
  bool passes_any = false;
  for (const std::string &type : caller_arg_types(
         func_name, param_index, search_context, call_site_context))
  {
    if (type.empty())
      return false;
    passes_any |= type == "Any";
    if (
      type != "Any" &&
      std::find(call_types.begin(), call_types.end(), type) == call_types.end())
      call_types.push_back(type);
  }
  return (!passes_any || are_scalar_list_types(call_types)) &&
         are_specializable_types(call_types);
}

template <class Json>
std::string python_annotation<Json>::infer_parameter_type_from_calls(
  size_t param_index,
  const std::vector<Json> &function_calls)
{
  std::string inferred_type;

  for (const Json &call : function_calls)
  {
    if (call.contains("args") && param_index < call["args"].size())
    {
      const Json &arg = call["args"][param_index];
      std::string arg_type = get_argument_type(arg);

      if (!arg_type.empty())
      {
        if (inferred_type.empty())
          inferred_type = arg_type;
        else if (inferred_type != arg_type)
        {
          std::string common = find_common_ancestor(inferred_type, arg_type);
          // An empty literal (`[]`, `{}`) spells only the bare container,
          // which says nothing against the element type another call site
          // shows, so `list` and `list[int]` agree on `list[int]`. Without
          // this the parameter fell to "Any" and an `==` on it compared the
          // list pointers rather than the contents (#8302).
          const auto bare_of = [](const std::string &t) {
            const auto bracket = t.find('[');
            return bracket == std::string::npos ? t : t.substr(0, bracket);
          };
          const bool same_container =
            (inferred_type == "list" || inferred_type == "dict" ||
             inferred_type == "set" || arg_type == "list" ||
             arg_type == "dict" || arg_type == "set") &&
            bare_of(inferred_type) == bare_of(arg_type);
          if (same_container)
          {
            if (inferred_type.find('[') == std::string::npos)
              inferred_type = arg_type;
          }
          else if (!common.empty())
            inferred_type = common;
          // Tuples of differing shape have no common spelling, but "Any" is
          // the wrong retreat: it is exactly the type refine_any_param_to_list
          // retypes to the list model, which reports a spurious IndexError on
          // a tuple. The bare spelling keeps the parameter out of that path.
          else if (
            inferred_type.starts_with("tuple") &&
            arg_type.starts_with("tuple"))
            inferred_type = "tuple";
          else
            return "Any";
        }
      }
    }
  }

  return inferred_type;
}

/// True when `stmt` aliases `name` to a function defined in `body`.
template <class Json>
static bool
aliases_function(const Json &stmt, const std::string &name, const Json &body)
{
  if (stmt.value("_type", "") != "Assign" || !stmt.contains("targets"))
    return false;
  const auto &targets = stmt["targets"];
  if (targets.empty() || targets[0].value("id", "") != name)
    return false;
  if (!stmt.contains("value") || stmt["value"].value("_type", "") != "Name")
    return false;
  return !json_utils::try_find_function(body, stmt["value"].value("id", ""))
            .empty();
}

/// The type a parameter's default value implies, or empty. A container
/// literal names its own type; a function reference or alias is "Any". An
/// imported class has no local call site to infer from, so without this its
/// unannotated `xs=[]` parameter stays untyped and `len(obj.xs)` lowers to
/// strlen (quixbugs breadth_first_search).
template <class Json>
std::string python_annotation<Json>::infer_type_from_parameter_default(
  const Json &function_element,
  size_t param_index,
  size_t param_count)
{
  const auto &args_node = function_element["args"];
  if (!args_node.contains("defaults"))
    return "";

  const auto &defaults = args_node["defaults"];
  const size_t defaults_start = param_count - defaults.size();
  if (param_index < defaults_start)
    return "";

  const Json &def_node = defaults[param_index - defaults_start];
  const std::string def_type = def_node.value("_type", "");

  // Only a list literal is mapped: a bare `dict`/`set` annotation does not
  // reach the container model here (len() still lowers to strlen), and a
  // `tuple` one aborts the converter, so those stay untyped as before.
  if (def_type == "List")
    return "list";

  if (def_type != "Name" || !def_node.contains("id"))
    return "";

  const std::string def_name = def_node.value("id", "");
  const nlohmann::json &const_body = ast_["body"];
  if (!json_utils::try_find_function(const_body, def_name).empty())
    return "Any";

  for (const auto &stmt : ast_["body"])
    if (aliases_function(stmt, def_name, const_body))
      return "Any";
  return "";
}

/// The calls that type parameter @p index. A None passed to a None default is
/// left out, as the converter tracks that None itself (#9286), unless every
/// call passes it.
template <class Json>
static std::vector<Json> calls_typing_param(
  const Json &function_element,
  size_t index,
  const std::vector<Json> &calls)
{
  const Json &args = function_element["args"];
  if (!args.contains("defaults"))
    return calls;
  const size_t first_default = args["args"].size() - args["defaults"].size();
  if (
    index < first_default ||
    !json_utils::is_none_literal(args["defaults"][index - first_default]))
    return calls;
  std::vector<Json> typing;
  for (const Json &call : calls)
    if (
      !call.contains("args") || index >= call["args"].size() ||
      !json_utils::is_none_literal(call["args"][index]))
      typing.push_back(call);
  return typing.empty() ? calls : typing;
}

template <class Json>
void python_annotation<Json>::infer_parameter_types(Json &function_element)
{
  const std::string &func_name = function_element["name"];

  // Check if function has a meaningful body
  bool has_meaningful_body = false;
  if (function_element.contains("body") && !function_element["body"].empty())
  {
    for (const auto &stmt : function_element["body"])
    {
      if (stmt.contains("_type") && stmt["_type"] != "Pass")
      {
        has_meaningful_body = true;
        break;
      }
    }
  }

  // Determine where to search for function calls:
  // - For nested functions: search in parent function's body
  // - For top-level functions: search in global AST body
  const Json &search_context =
    (parent_func != nullptr)
      ? (*parent_func)["body"] // Search in parent function's body
      : ast_["body"];          // Search in global body

  // Find all calls to this function in the AST
  // A bare-name call never reaches a method, so a module function of the
  // same name must not type its parameters (#9623).
  const bool is_method =
    current_func_name_context_ == current_class_name_ + "@C@" + func_name;
  std::vector<Json> function_calls =
    is_method ? std::vector<Json>{}
              : find_function_calls(func_name, search_context);

  // Determine the call-site context for resolving argument names.
  // For top-level functions, use global scope (empty context).
  // For nested functions, use the parent function context.
  std::string call_site_context;
  if (parent_func != nullptr)
  {
    std::string cur = current_func_name_context_;
    size_t pos = cur.rfind("@F@");
    if (pos != std::string::npos)
      call_site_context = cur.substr(0, pos);
    else if (parent_func->contains("name"))
      call_site_context = (*parent_func)["name"].template get<std::string>();
  }

  // For each parameter, try to infer its type from the function calls
  if (
    function_element.contains("args") &&
    function_element["args"].contains("args"))
  {
    Json &params = function_element["args"]["args"];

    for (size_t i = 0; i < params.size(); ++i)
    {
      Json &param = params[i];

      // Check if parameter needs type inference or refinement
      bool needs_inference = false;
      bool has_partial_annotation = false;
      std::string current_type;

      if (param.contains("annotation") && !param["annotation"].is_null())
      {
        // Extract current annotation
        if (param["annotation"].contains("id"))
          current_type = param["annotation"]["id"];
        // A bare container, or a class a call site may pass a subclass of
        if (is_refinable_annotation(current_type))
        {
          has_partial_annotation = true;
          needs_inference = true; // Try to refine with element type
        }
        else if (current_type == "tuple")
        {
          // Bare `tuple` annotation: try to specialise to
          // `tuple[T0, T1, ...]` by inspecting call sites so the unpacker
          // can recover the struct shape (GitHub #4515).
          if (!function_calls.empty())
          {
            std::vector<std::string> elem_types =
              infer_tuple_param_types_from_calls(i, function_calls);
            if (!elem_types.empty())
            {
              int lineno = param.value("lineno", 0);
              int col_offset = param.value("col_offset", 0) +
                               param["arg"].template get<std::string>().size() +
                               1;
              param["annotation"] = create_tuple_subscript_annotation(
                elem_types, lineno, col_offset, lineno);
            }
          }
          continue;
        }
        else
          continue; // Fully annotated, skip
      }
      else
        needs_inference = true; // No annotation at all

      std::string inferred_type;
      const std::vector<Json> calls =
        calls_typing_param(function_element, i, function_calls);

      // Leave the parameter unannotated if a call site feeds it a variable
      // that's genuinely dynamically-typed (e.g. `x = 1`/`x = "a"` across an
      // if/else), so it falls through to register_function_argument's own
      // tagged-scalar detection instead of locking in a wrong concrete type.
      bool arg_is_dynamically_typed = false;
      if (needs_inference)
      {
        for (const Json &call : calls)
        {
          if (!call.contains("args") || i >= call["args"].size())
            continue;
          const Json &arg_node = call["args"][i];
          if (
            arg_node.contains("_type") && arg_node["_type"] == "Name" &&
            arg_node.contains("id") &&
            dynamic_type_detail::scope_assigns_divergent_literal_types(
              arg_node["id"].template get<std::string>(), search_context))
          {
            arg_is_dynamically_typed = true;
            break;
          }
        }
      }

      // Try to infer type from function calls if available
      if (
        needs_inference && !arg_is_dynamically_typed && !calls.empty())
      {
        std::vector<std::string> call_types =
          collect_parameter_types_from_calls(i, calls);

        // Merged with the types the calls made in other functions pass
        // first, which the callee's scope cannot see (#10372).
        if (
          parent_func == nullptr &&
          specializable_at_call_sites(
            func_name, i, call_types, search_context, call_site_context) &&
          call_types.size() > 1 &&
          (!are_scalar_list_types(call_types) ||
           function_values(ast_, extra_subscript_inference_asts_)
             .only_called(function_element, ast_)))
        {
          // A list specialization leaves the original typed from all its
          // calls; see apply_pending_specializations.
          const bool keep_original = are_scalar_list_types(call_types);
          if (!is_specialization_pending(func_name, i, call_types))
          {
            pending_specializations_.push_back(
              {func_name, i, std::move(call_types)});
          }

          if (!keep_original)
            continue;
        }

        std::string saved_ctx = current_func_name_context_;
        current_func_name_context_ = call_site_context;
        inferred_type = infer_parameter_type_at_call_sites(
          func_name, i, calls, search_context);
        current_func_name_context_ = saved_ctx;
      }

      // If still no type, try to infer from the parameter's default value.
      if (inferred_type.empty() && !has_partial_annotation)
        inferred_type =
          infer_type_from_parameter_default(function_element, i, params.size());

      // For __getitem__/__setitem__ key parameters, infer a
      // `tuple[slice, slice, ...]` annotation from multi-axis subscript
      // call sites on instances of the enclosing class (GitHub #4539).
      // The Subscript syntax t[i:j, k:l] never appears as an explicit
      // __getitem__ call in the AST, so the standard call-site inference
      // never sees it. Without this, `key` stays unannotated and `key[0]`
      // inside __getitem__ falls through to list indexing.
      if (
        inferred_type.empty() && !current_class_name_.empty() &&
        (func_name == "__getitem__" || func_name == "__setitem__") && i == 1)
      {
        std::vector<std::string> elem_types =
          infer_subscript_key_tuple_types(current_class_name_);
        if (!elem_types.empty())
        {
          int lineno = param.value("lineno", 0);
          int col_offset = param.value("col_offset", 0) +
                           param["arg"].template get<std::string>().size() + 1;
          param["annotation"] = create_tuple_subscript_annotation(
            elem_types, lineno, col_offset, lineno);
          continue;
        }
      }

      // Apply inference results
      if (has_partial_annotation)
      {
        // Refine partial annotation with inferred element type
        if (!inferred_type.empty() && inferred_type != current_type)
          add_parameter_annotation(param, inferred_type);
      }
      else
      {
        // Handle completely unannotated parameters
        if (inferred_type.empty() && !has_meaningful_body)
          inferred_type = "Any"; // Default fallback for stub functions

        if (!inferred_type.empty())
        {
          // Add annotation to parameter
          add_parameter_annotation(param, inferred_type);
        }
      }
    }
  }
}

// ---------- preprocessing and orchestration ----------

/// The `__init__` a call to module-level class @p class_name runs: its own,
/// else the first one found depth-first through its bases (#8888).
template <class Json>
Json *python_annotation<Json>::class_init(
  const std::string &class_name,
  unsigned depth,
  bool &inherited)
{
  if (depth > 32)
    return nullptr;
  for (Json &class_node : ast_["body"])
  {
    if (class_node["_type"] != "ClassDef" || class_node["name"] != class_name)
      continue;
    for (Json &member : class_node["body"])
      if (member["_type"] == "FunctionDef" && member["name"] == "__init__")
      {
        inherited = depth > 0;
        return &member;
      }
    if (class_node.contains("bases"))
      for (const Json &base : class_node["bases"])
        if (base.value("_type", "") == "Name")
          if (Json *init = class_init(base["id"], depth + 1, inherited))
            return init;
    return nullptr;
  }
  return nullptr;
}

/// A bare name that @p scope assigns incompatible literal kinds, which must
/// reach a method as a tagged value rather than as the first kind it takes.
template <class Json>
static bool is_dynamically_typed_name(const Json &arg, const Json &scope)
{
  return arg.value("_type", "") == "Name" &&
         dynamic_type_detail::scope_assigns_divergent_literal_types(
           arg["id"].template get<std::string>(), scope);
}

template <class Json>
bool python_annotation<Json>::preprocess_constructor_calls(Json &node)
{
  bool annotated = false;
  if (node.is_object())
  {
    // Check if this is a constructor call
    if (
      node.contains("_type") && node["_type"] == "Call" &&
      node.contains("func") && node["func"]["_type"] == "Name")
    {
      bool inherited = false;
      Json *init = class_init(node["func"]["id"], 0, inherited);
      if (init && init->contains("args") && (*init)["args"].contains("args"))
      {
        Json &params = (*init)["args"]["args"];
        const Json &call_args = node["args"];
        // Skip self (index 0), match remaining params with call args
        for (size_t i = 1; i < params.size() && (i - 1) < call_args.size(); ++i)
        {
          Json &param = params[i];
          // Only annotate if the parameter is not yet annotated;
          // do not overwrite explicit annotations (e.g.,
          // Optional["List"]) with a less-specific type inferred from a
          // call site (e.g., NoneType).
          const bool typed_here = constructor_typed_params_.contains(&param);
          if (
            param.contains("annotation") && !param["annotation"].is_null() &&
            !typed_here)
          {
            note_base_annotated_arg(param, call_args[i - 1]);
            continue;
          }
          const Json &arg = call_args[i - 1];
          const Json &scope =
            current_func != nullptr ? (*current_func)["body"] : ast_["body"];
          if (is_dynamically_typed_name(arg, scope))
            continue;
          std::string arg_type = get_argument_type(arg);
          // Subclasses calling one inherited __init__ with different types
          // leave the parameter to the runtime type (type_eq_erased_type).
          if (inherited)
            inherited_init_args_[&param].insert(arg_type);
          else if (!arg_type.empty())
          {
            constructor_arg_types_[&param].insert(arg_type);
            if (typed_here)
              continue;
            add_parameter_annotation(param, arg_type);
            constructor_typed_params_.insert(&param);
            annotated = true;
          }
        }
      }
    }
    // A method's parameters are what its constructor calls' arguments name.
    const bool is_function_def =
      node.contains("_type") && node["_type"] == "FunctionDef" &&
      node.contains("name") && node["name"].is_string();
    const bool is_class_def =
      node.contains("_type") && node["_type"] == "ClassDef" &&
      node.contains("name") && node["name"].is_string();
    Json *saved_current = current_func;
    Json *saved_parent = parent_func;
    const std::string saved_ctx = current_func_name_context_;
    const std::string saved_class = current_class_name_;
    if (is_class_def)
      current_class_name_ = node["name"].template get<std::string>();
    if (is_function_def)
    {
      const std::string name = node["name"].template get<std::string>();
      current_func_name_context_ =
        !saved_ctx.empty()             ? saved_ctx + "@F@" + name
        : !current_class_name_.empty() ? current_class_name_ + "@C@" + name
                                       : name;
      parent_func = saved_current;
      current_func = &node;
    }
    // Recursively search all object fields
    for (auto &kv : node.items())
      annotated |= preprocess_constructor_calls(kv.value());
    current_class_name_ = saved_class;
    if (is_function_def)
    {
      current_func_name_context_ = saved_ctx;
      current_func = saved_current;
      parent_func = saved_parent;
    }
  }
  else if (node.is_array())
  {
    // Search in arrays (such as list literals)
    for (auto &element : node)
      annotated |= preprocess_constructor_calls(element);
  }
  return annotated;
}

/// The index of the parameter that receives the first argument of a call to
/// @p method made on an instance, or on its class when @p on_class: past the
/// `self` or `cls` the call binds. None when the call binds no argument the
/// way the parameters read, as for a plain method called on its class.
template <class Json>
static std::optional<size_t>
first_passed_param(const Json &method, bool on_class)
{
  const Json &decorators = method["decorator_list"];
  if (json_utils::is_staticmethod_def(method) && decorators.size() == 1)
    return 0;
  if (
    decorators.size() == 1 && decorators[0].value("_type", "") == "Name" &&
    decorators[0].value("id", "") == "classmethod")
    return 1;
  if (decorators.empty() && !on_class)
    return 1;
  return std::nullopt;
}

template <class Json>
void python_annotation<Json>::preprocess_method_calls(
  const Json &node,
  bool in_class)
{
  if (preprocess_def_method_calls(node, in_class))
    return;
  if (node.is_object())
  {
    // Detect: A().method(args)
    // func._type == "Attribute", func.value._type == "Call" (the A() part),
    // func.value.func._type == "Name" (the class name A)
    if (
      node.contains("_type") && node["_type"] == "Call" &&
      node.contains("func") && node["func"]["_type"] == "Attribute" &&
      node["func"].contains("value") &&
      node["func"]["value"]["_type"] == "Call" &&
      node["func"]["value"].contains("func") &&
      node["func"]["value"]["func"]["_type"] == "Name" &&
      node["func"]["value"]["func"].contains("id") &&
      node["func"].contains("attr"))
    {
      const std::string &class_name =
        node["func"]["value"]["func"]["id"].template get<std::string>();
      const std::string &method_name =
        node["func"]["attr"].template get<std::string>();
      const Json &call_args =
        node.contains("args") ? node["args"] : Json::array();

      for (Json &class_node : ast_["body"])
      {
        if (
          class_node["_type"] == "ClassDef" && class_node["name"] == class_name)
        {
          for (Json &member : class_node["body"])
          {
            if (
              member["_type"] == "FunctionDef" &&
              member["name"] == method_name && member.contains("args") &&
              member["args"].contains("args"))
            {
              Json &params = member["args"]["args"];
              const size_t first =
                first_passed_param(member, false).value_or(params.size());
              for (size_t i = first;
                   i < params.size() && (i - first) < call_args.size();
                   ++i)
              {
                Json &param = params[i];
                // Only annotate if the parameter is not yet annotated
                if (
                  param.contains("annotation") &&
                  !param["annotation"].is_null())
                {
                  note_base_annotated_arg(param, call_args[i - first]);
                  continue;
                }
                const Json &arg = call_args[i - first];
                if (is_dynamically_typed_name(arg, ast_["body"]))
                  continue;
                std::string arg_type = get_argument_type(arg);
                if (!arg_type.empty())
                  add_parameter_annotation(param, arg_type);
              }
            }
          }
        }
      }
    }

    // Recursively search all object fields
    const bool class_body = in_class || node.value("_type", "") == "ClassDef";
    for (auto &kv : node.items())
      preprocess_method_calls(kv.value(), class_body);
  }
  else if (node.is_array())
  {
    for (const auto &element : node)
      preprocess_method_calls(element, in_class);
  }
}

/// Walks a def outside any class with its body in the def's scope, so that a
/// call `E().m(x)` there types m's parameter from a local such as `x = 0.8`
/// (otherwise looked up at module level, which leaves it untyped). Returns
/// whether @p node was such a def.
template <class Json>
bool python_annotation<Json>::preprocess_def_method_calls(
  const Json &node,
  bool in_class)
{
  if (in_class || !node.is_object() || node.value("_type", "") != "FunctionDef")
    return false;
  const std::string saved = current_func_name_context_;
  const std::string name = node["name"].template get<std::string>();
  const std::string inner = saved.empty() ? name : saved + "@F@" + name;
  for (auto &kv : node.items())
  {
    current_func_name_context_ = kv.key() == "body" ? inner : saved;
    preprocess_method_calls(kv.value(), false);
  }
  current_func_name_context_ = saved;
  return true;
}

/// The FunctionDef of @p method in module-level class @p cls, or null.
template <class Json>
Json *
python_annotation<Json>::class_method(const std::string &cls, const Json &method)
{
  for (Json &class_node : ast_["body"])
    if (class_node["_type"] == "ClassDef" && class_node["name"] == cls)
      for (Json &member : class_node["body"])
        if (member["_type"] == "FunctionDef" && member["name"] == method)
          return &member;
  return nullptr;
}

/// Whether @p func names neither a module class nor a module function, so a
/// call through it can only reach an instance's `__call__`.
template <class Json>
bool python_annotation<Json>::is_instance_call(const Json &func) const
{
  if (func.value("_type", "") != "Name")
    return false;
  const std::string &name = func["id"].template get<std::string>();
  return !json_utils::is_class<Json>(name, ast_) &&
         json_utils::try_find_function(ast_["body"], name).is_null();
}

/// Whether @p node calls a method of an instance, setting its @p receiver,
/// @p method and @p args: `obj.m(args)`, `obj(args)` calling
/// `obj.__call__(args)` (#9070), a read `obj[key]` calling
/// `obj.__getitem__(key)` or `obj[key] = value` calling
/// `obj.__setitem__(key, value)` (#10334).
template <class Json>
bool python_annotation<Json>::receiver_method_call(
  const Json &node,
  Json &receiver,
  std::string &method,
  Json &args) const
{
  const std::string kind = node.value("_type", "");
  if (kind == "Subscript")
  {
    if (!node.contains("ctx") || node["ctx"].value("_type", "") != "Load")
      return false;
    receiver = node["value"];
    method = "__getitem__";
    args = Json::array();
    args.push_back(node["slice"]);
    return true;
  }
  if (
    kind == "Assign" && node["targets"].size() == 1 &&
    node["targets"][0].value("_type", "") == "Subscript")
  {
    receiver = node["targets"][0]["value"];
    method = "__setitem__";
    args = Json::array();
    args.push_back(node["targets"][0]["slice"]);
    args.push_back(node["value"]);
    return true;
  }
  if (kind != "Call")
    return false;
  const Json &func = node["func"];
  if (is_instance_call(func))
  {
    receiver = func;
    method = "__call__";
  }
  else if (func.value("_type", "") == "Attribute")
  {
    receiver = func["value"];
    method = func["attr"].template get<std::string>();
  }
  else
    return false;
  args = node["args"];
  return true;
}

/// Types the unannotated parameters of a method from its `obj.m(args)` calls
/// at module level, where `obj` is a name bound once to an instance of a
/// module class, when every such call passes one type (#8923). With
/// @p inside_functions the calls in top-level defs count too, their receivers
/// resolved in the def's scope (#9661). Returns the (class, method) pairs it
/// typed.
template <class Json>
std::vector<std::pair<std::string, std::string>>
python_annotation<Json>::preprocess_receiver_method_calls(bool inside_functions)
{
  std::map<std::pair<Json *, size_t>, std::set<std::string>> seen;
  std::map<Json *, std::pair<std::string, std::string>> owner;
  call_sitest sites;
  std::function<void(Json &)> walk = [&](Json &node) {
    if (node.is_array())
    {
      for (Json &item : node)
        walk(item);
      return;
    }
    if (!node.is_object())
      return;
    const std::string kind = node.value("_type", "");
    if (kind == "ClassDef" || kind == "Lambda")
      return;
    if (kind == "FunctionDef")
    {
      if (!inside_functions || !current_class_name_.empty())
        return;
      const std::string saved_context = current_func_name_context_;
      Json *saved_current = current_func;
      Json *saved_parent = parent_func;
      const std::string name = node["name"].template get<std::string>();
      current_func_name_context_ =
        saved_context.empty() ? name : saved_context + "@F@" + name;
      parent_func = saved_current;
      current_func = &node;
      walk(node["body"]);
      current_func_name_context_ = saved_context;
      current_func = saved_current;
      parent_func = saved_parent;
      return;
    }
    Json receiver;
    Json args;
    std::string attr;
    if (
      receiver_method_call(node, receiver, attr, args) &&
      receiver.value("_type", "") == "Name" &&
      !is_rebound_in_scope(receiver["id"].template get<std::string>()))
    {
      const std::string name = receiver["id"].template get<std::string>();
      const bool on_class = !json_utils::find_class(ast_["body"], name).empty();
      for (const std::string &cls :
           get_class_ancestors(on_class ? name : get_argument_type(receiver)))
        if (Json *method = class_method(cls, attr))
        {
          const std::optional<size_t> first =
            first_passed_param(*method, on_class);
          if (!first)
            break;
          const Json &params = (*method)["args"]["args"];
          owner[method] = {cls, attr};
          for (size_t i = *first; i < params.size(); ++i)
          {
            const size_t a = i - *first;
            const std::string type =
              a < args.size() &&
                  !is_dynamically_typed_name(args[a], ast_["body"])
                ? get_argument_type(args[a])
                : std::string();
            seen[{method, i}].insert(is_unresolved_arg_type(type) ? "" : type);
            sites[{method, i}].emplace_back(&node, type);
          }
          break;
        }
    }
    for (auto &kv : node.items())
      if (kv.value().is_structured())
        walk(kv.value());
  };
  walk(ast_["body"]);

  std::vector<std::pair<std::string, std::string>> typed;
  for (const auto &[key, types] : seen)
  {
    Json &param = (*key.first)["args"]["args"][key.second];
    if (
      types.size() == 1 && !types.begin()->empty() &&
      param.value("annotation", Json()).is_null())
    {
      add_parameter_annotation(param, *types.begin());
      typed.push_back(owner[key.first]);
    }
    else if (retype_from_calls(param, "receiver", types))
      typed.push_back(owner[key.first]);
  }
  for (auto &copy : split_static_method_calls(seen, owner, sites))
    typed.push_back(std::move(copy));
  return typed;
}

/// Copies a static method once per type its parameter is passed, as a module
/// function is copied (#8627), and points each call in @p sites at the copy
/// for its argument's type. Only a method with one such parameter, called
/// only as `recv.m(args)`, is copied; a call this pass did not see keeps the
/// original. Returns the (class, copy) pairs it added.
template <class Json>
std::vector<std::pair<std::string, std::string>>
python_annotation<Json>::split_static_method_calls(
  const std::map<std::pair<Json *, size_t>, std::set<std::string>> &seen,
  const std::map<Json *, std::pair<std::string, std::string>> &owner,
  const call_sitest &sites)
{
  std::map<Json *, std::vector<size_t>> mixed;
  for (const auto &[key, types] : seen)
    if (types.size() > 1)
      mixed[key.first].push_back(
        !types.contains("") &&
            are_specializable_types({types.begin(), types.end()})
          ? key.second
          : SIZE_MAX);
  const auto plain_call = [](const auto &site) {
    const Json &call = *site.first;
    return call.value("_type", "") == "Call" &&
           call["func"].value("_type", "") == "Attribute" &&
           call.value("keywords", Json::array()).empty();
  };
  std::vector<std::tuple<std::string, Json, size_t, std::vector<site_typet>>>
    splits;
  for (const auto &[method, params] : mixed)
  {
    if (
      params.size() != 1 || params[0] == SIZE_MAX ||
      !json_utils::is_staticmethod_def(*method))
      continue;
    const auto &calls = sites.at({method, params[0]});
    if (std::all_of(calls.begin(), calls.end(), plain_call))
      splits.emplace_back(owner.at(method).first, *method, params[0], calls);
  }
  // Copies are added once every pointer into the class bodies is read.
  std::vector<std::pair<std::string, std::string>> added;
  for (auto &[cls, def, param, calls] : splits)
    for (auto &[call, type] : calls)
    {
      const std::string name = build_specialized_function_name(
        def["name"].template get<std::string>(), type);
      if (!class_method(cls, name))
      {
        Json copy = def;
        copy["name"] = name;
        add_parameter_annotation(copy["args"]["args"][param], type);
        for (Json &class_node : ast_["body"])
          if (class_node["_type"] == "ClassDef" && class_node["name"] == cls)
            class_node["body"].push_back(copy);
        added.emplace_back(cls, name);
      }
      (*call)["func"]["attr"] = name;
    }
  return added;
}

/// Runs preprocess_self_method_calls until it types no further parameter.
template <class Json>
void python_annotation<Json>::settle_self_method_calls()
{
  while (preprocess_self_method_calls())
    ;
}

/// Types the methods called on a receiver that only the specialised copies
/// of a def resolve, then infers again what depended on those parameters
/// (#9661).
template <class Json>
void python_annotation<Json>::retype_methods_called_on_receivers()
{
  if (preprocess_receiver_method_calls(true).empty())
    return;
  // A method those calls typed passes its parameters on through `self.m()`
  // (#10590).
  settle_self_method_calls();
  const auto forget_inferred_return = [](Json &def) {
    if (
      def["returns"].is_object() &&
      def["returns"].value("_inferred_annotation", false))
      def["returns"] = nullptr;
  };
  for (Json &element : ast_["body"])
  {
    if (element["_type"] == "ClassDef")
      for (Json &member : element["body"])
      {
        if (member["_type"] == "FunctionDef")
          forget_inferred_return(member);
      }
    else if (element["_type"] == "FunctionDef")
      forget_inferred_return(element);
  }
  for (Json &element : ast_["body"])
  {
    if (element["_type"] == "ClassDef")
      annotate_class(element);
    else if (element["_type"] == "FunctionDef")
      annotate_function(element);
  }
}

/// The type of call argument @p arg in method @p caller: that of a literal, of
/// a parameter the method never rebinds, or of a local whose one store is an
/// annotated assignment, else "".
template <class Json>
std::string
python_annotation<Json>::self_call_arg_type(const Json &arg, const Json &caller)
{
  if (arg.value("_type", "") == "Constant")
    return get_type_from_constant(arg);
  if (arg.value("_type", "") != "Name")
    return "";
  const std::string name = arg["id"].template get<std::string>();
  const std::size_t stores = name_store_count(caller["body"], name);
  if (stores == 1)
  {
    const Json decl = find_annotated_assign(name, caller["body"]);
    return decl.value("_type", "") == "AnnAssign"
             ? operand_annotation_type(decl)
             : "";
  }
  if (stores != 0)
    return "";
  for (const Json &param : caller["args"]["args"])
    if (param.value("arg", "") == name)
      return operand_annotation_type(param);
  return "";
}

/// Types the unannotated parameters of a method from the `self.m(args)` calls
/// the other methods of its class make, each argument resolved in its caller's
/// scope, when nothing else calls the method and every such call passes one
/// type. Run again as the callers' parameters get typed (#9637).
template <class Json>
bool python_annotation<Json>::preprocess_self_method_calls()
{
  const auto is_self_call = [](const Json &node) {
    const Json &func = node.value("func", Json());
    return node.value("_type", "") == "Call" &&
           func.value("_type", "") == "Attribute" &&
           func["value"].value("_type", "") == "Name" &&
           func["value"].value("id", "") == "self";
  };

  std::set<std::string> called_elsewhere;
  std::function<void(const Json &)> scan = [&](const Json &node) {
    if (node.is_array())
    {
      for (const Json &item : node)
        scan(item);
      return;
    }
    if (!node.is_object())
      return;
    if (node.value("_type", "") == "Call" && !is_self_call(node))
      if (node["func"].value("_type", "") == "Attribute")
        called_elsewhere.insert(
          node["func"]["attr"].template get<std::string>());
    for (const auto &kv : node.items())
      if (kv.value().is_structured())
        scan(kv.value());
  };
  scan(ast_["body"]);

  std::map<std::pair<Json *, size_t>, std::set<std::string>> seen;
  std::map<Json *, std::set<std::string>> base_seen;
  for (Json &cls : ast_["body"])
  {
    if (cls.value("_type", "") != "ClassDef")
      continue;
    const std::string cls_name = cls["name"].template get<std::string>();
    for (const Json &caller : cls["body"])
    {
      if (caller.value("_type", "") != "FunctionDef")
        continue;
      std::function<void(const Json &)> walk = [&](const Json &node) {
        if (node.is_array())
        {
          for (const Json &item : node)
            walk(item);
          return;
        }
        if (!node.is_object())
          return;
        const std::string kind = node.value("_type", "");
        if (kind == "FunctionDef" || kind == "ClassDef" || kind == "Lambda")
          return;
        if (has_base_annotated_params_ && is_self_call(node))
          note_self_call_base_args(cls_name, node, caller, base_seen);
        Json *method =
          is_self_call(node)
            ? class_method(
                cls_name, node["func"]["attr"].template get<std::string>())
            : nullptr;
        if (
          method != nullptr &&
          called_elsewhere.count(method->value("name", "")) == 0 &&
          (*method)["decorator_list"].empty())
        {
          const Json &params = (*method)["args"]["args"];
          for (size_t i = 1; i < params.size(); ++i)
          {
            const std::string type =
              i - 1 < node["args"].size() && node["keywords"].empty()
                ? self_call_arg_type(node["args"][i - 1], caller)
                : std::string();
            seen[{method, i}].insert(is_unresolved_arg_type(type) ? "" : type);
          }
        }
        for (const auto &kv : node.items())
          if (kv.value().is_structured())
            walk(kv.value());
      };
      walk(caller["body"]);
    }
  }

  bool annotated = false;
  for (const auto &[key, types] : seen)
  {
    Json &param = (*key.first)["args"]["args"][key.second];
    if (
      types.size() == 1 && !types.begin()->empty() &&
      param.value("annotation", Json()).is_null())
    {
      add_parameter_annotation(param, *types.begin());
      annotated = true;
    }
  }
  for (const auto &[param, types] : base_seen)
    annotated |= retype_from_calls(*param, "self", types);
  return annotated;
}

/// Infer unannotated parameter types of top-level functions from the
/// argument types at every plain `f(arg1, arg2)` call site (i.e.
/// `Call.func._type == "Name"`). Method calls on instances and class
/// constructors are out of scope — they are handled by
/// `preprocess_method_calls` and `preprocess_constructor_calls`.
///
/// Conflict policy: a parameter is annotated only when every call site
/// that yields a non-empty inferred type agrees on the same type. Calls
/// passing different concrete classes (e.g. polymorphic dispatch over a
/// shared base) leave the parameter unannotated, preserving the
/// pre-existing behaviour where the symex layer handles the dispatch.
/// Explicit annotations are always preserved.
///
/// Scope tracking: when descending into a `FunctionDef`, the current
/// function name context is updated so `get_argument_type` can resolve
/// `Name` arguments by looking them up in the enclosing function's
/// scope (parameters, local assignments). Without this, calls nested
/// inside `def main(): ... f(local_var)` would fail to type-infer
/// `local_var`, since `find_var_decl` searches by function name.
template <class Json>
bool python_annotation<Json>::preprocess_function_calls(Json &root)
{
  // First pass: gather inferred argument types for every top-level
  // function call. Recurse into FunctionDef bodies so scope-dependent
  // type inference resolves correctly. Self-recursive calls are
  // skipped so the function's own internal use of its parameter does
  // not poison the inference.
  std::set<std::string> top_level_funcs;
  for (const Json &top_node : ast_["body"])
  {
    if (
      top_node["_type"] == "FunctionDef" && top_node.contains("name") &&
      top_node["name"].is_string())
      top_level_funcs.insert(top_node["name"].template get<std::string>());
  }

  std::map<std::pair<std::string, size_t>, std::set<std::string>> param_types;
  std::set<std::pair<std::string, size_t>> dynamically_typed_params;
  collect_function_call_arg_types(
    root, param_types, top_level_funcs, dynamically_typed_params);

  // Second pass: for each top-level FunctionDef, if all observed call
  // sites agreed on a single type for a parameter, write the annotation.
  bool annotated = false;
  for (Json &top_node : ast_["body"])
  {
    if (
      top_node["_type"] != "FunctionDef" || !top_node.contains("args") ||
      !top_node["args"].contains("args"))
      continue;

    const std::string fname = top_node["name"].template get<std::string>();
    Json &params = top_node["args"]["args"];
    for (size_t i = 0; i < params.size(); ++i)
    {
      Json &param = params[i];
      if (param.contains("annotation") && !param["annotation"].is_null())
        continue;
      // Leave it unannotated even if another call site agrees on one
      // concrete type -- see the dynamically-typed check above.
      if (dynamically_typed_params.contains({fname, i}))
        continue;
      auto it = param_types.find({fname, i});
      if (it != param_types.end())
        annotated |= annotate_from_call_sites(
          root, param, {fname, i}, it->second, top_level_funcs);
    }
  }
  return annotated;
}

/// Annotates `param` when its call sites agree on one type. A site whose
/// argument is unresolved may depend on the function itself, as an element
/// of a list built from its own results does. Such a parameter is annotated
/// with the one type the other sites agree on only if, under that
/// annotation, every site resolves to it.
template <class Json>
bool python_annotation<Json>::annotate_from_call_sites(
  Json &root,
  Json &param,
  const std::pair<std::string, size_t> &key,
  std::set<std::string> types,
  const std::set<std::string> &top_level_funcs)
{
  const bool has_unresolved = types.erase(unresolved_arg_type()) != 0;
  const bool has_own_result = types.erase(own_result_arg_type()) != 0;
  if (types.size() != 1)
    return false;
  const Json unannotated = param;
  add_parameter_annotation(param, *types.begin());
  if (!has_unresolved && !has_own_result)
    return true;

  std::map<std::pair<std::string, size_t>, std::set<std::string>> rechecked;
  std::set<std::pair<std::string, size_t>> dynamically_typed;
  collect_function_call_arg_types(
    root, rechecked, top_level_funcs, dynamically_typed);
  // An own result is typed by the function's return, which is inferred only
  // once its parameters are annotated (#8918).
  rechecked[key].erase(own_result_arg_type());
  if (rechecked[key] == types)
    return true;
  param = unannotated;
  return false;
}

template <class Json>
void python_annotation<Json>::collect_function_call_arg_types(
  Json &node,
  std::map<std::pair<std::string, size_t>, std::set<std::string>> &param_types,
  const std::set<std::string> &top_level_funcs,
  std::set<std::pair<std::string, size_t>> &dynamically_typed_params)
{
  if (node.is_object())
  {
    if (
      node.contains("_type") && node["_type"] == "Call" &&
      node.contains("func") && node["func"].is_object() &&
      node["func"].contains("_type") && node["func"]["_type"] == "Name" &&
      node["func"].contains("id") && node["func"]["id"].is_string())
    {
      const std::string func_name =
        node["func"]["id"].template get<std::string>();
      // Only record calls targeting a top-level FunctionDef (the only
      // shape this pass annotates). Filtering up front also keeps
      // nested-def shadows from polluting the per-name type set. Skip
      // self-recursive calls so the function's own internal use of its
      // parameter does not poison inference.
      if (
        top_level_funcs.contains(func_name) &&
        func_name != current_func_name_context_)
      {
        const Json &call_args =
          node.contains("args") ? node["args"] : Json::array();
        const Json &enclosing_scope_body =
          current_func != nullptr ? (*current_func)["body"] : ast_["body"];
        for (size_t i = 0; i < call_args.size(); ++i)
        {
          const Json &arg_node = call_args[i];
          // Same dynamically-typed check as above, applied to this pass's
          // own call-site scan.
          if (
            arg_node.contains("_type") && arg_node["_type"] == "Name" &&
            arg_node.contains("id") &&
            dynamic_type_detail::scope_assigns_divergent_literal_types(
              arg_node["id"].template get<std::string>(), enclosing_scope_body))
          {
            dynamically_typed_params.insert({func_name, i});
            continue;
          }

          std::string arg_type = get_argument_type(arg_node);
          if (
            (arg_type.find("Any") != std::string::npos || arg_type == "list" ||
             arg_type == "dict" || arg_type == "set") &&
            is_own_result(arg_node, func_name, enclosing_scope_body))
          {
            param_types[{func_name, i}].insert(own_result_arg_type());
            continue;
          }
          // Ambiguous / under-specified types: NoneType is `bool*` in the
          // operational model (issue #3796) and Any leaves the type
          // uninformative; both would lock in a misleading annotation for
          // callers that pass a real value. Recorded rather than dropped so
          // a parameter is annotated only once *every* call site resolves —
          // an iterating pass must not commit to a type a later round
          // contradicts (GitHub #7254).
          if (is_unresolved_arg_type(arg_type))
            arg_type = unresolved_arg_type();
          param_types[{func_name, i}].insert(arg_type);
        }
      }
    }

    const bool is_function_def =
      node.contains("_type") && node["_type"] == "FunctionDef" &&
      node.contains("name") && node["name"].is_string();
    std::string saved_ctx = current_func_name_context_;
    Json *saved_current = current_func;
    Json *saved_parent = parent_func;
    if (is_function_def)
    {
      // Set up parent/current scope so get_argument_type's nested-scope
      // fallback (parent_func body lookup) can resolve closure variables
      // captured by nested function bodies.
      current_func_name_context_ = node["name"].template get<std::string>();
      parent_func = saved_current;
      current_func = &node;
    }

    for (auto &kv : node.items())
      collect_function_call_arg_types(
        kv.value(), param_types, top_level_funcs, dynamically_typed_params);

    if (is_function_def)
    {
      current_func_name_context_ = saved_ctx;
      current_func = saved_current;
      parent_func = saved_parent;
    }
  }
  else if (node.is_array())
  {
    for (auto &element : node)
      collect_function_call_arg_types(
        element, param_types, top_level_funcs, dynamically_typed_params);
  }
}

/// A constructor parameter typed from its first call keeps that type for
/// every call, so a str passed where a number was first, or the reverse, is
/// converted wrongly. A copy of the class per type would be needed (#10024).
template <class Json>
void python_annotation<Json>::refuse_mixed_constructor_args() const
{
  for (const auto &[param, types] : constructor_arg_types_)
  {
    const bool has_str = types.count("str") != 0;
    const bool has_number =
      types.contains("int") || types.contains("float") || types.contains("bool");
    if (has_str && has_number)
      throw std::runtime_error(
        "unsupported: constructor parameter '" +
        (*param)["arg"].template get<std::string>() +
        "' is passed a str and a number");
  }
}

/// A constructor parameter typed from its first call keeps that type for the
/// other calls', so a method call through it runs that class's method for an
/// instance of a class that overrides it, or that it overrides. Calls the
/// class copy pass gave their own class are not mixed here (#13679).
template <class Json>
void python_annotation<Json>::refuse_overriding_constructor_args()
{
  for (const auto &[param, types] : constructor_arg_types_)
    for (const std::string &derived : types)
    {
      const std::vector<std::string> ancestors = get_class_ancestors(derived);
      for (const std::string &base : types)
      {
        const std::string method =
          json_utils::overridden_method(ast_["body"], derived, base);
        if (
          !method.empty() &&
          std::find(ancestors.begin(), ancestors.end(), base) != ancestors.end())
          throw std::runtime_error(
            "unsupported: constructor parameter '" +
            (*param)["arg"].template get<std::string>() + "' is passed a '" +
            base + "' and a '" + derived + "', which overrides '" + method +
            "'; a method call through the parameter would run one class's "
            "method for both");
      }
    }
}

/// A constructor parameter typed from its first call keeps that type for the
/// other calls' arguments, so a value typed as a class passed there may hold
/// another type (#10326). None is modelled alongside the class. Marks those
/// classes for the converter.
template <class Json>
void python_annotation<Json>::mark_mixed_constructor_classes()
{
  for (const auto &[param, types] : constructor_arg_types_)
    for (Json &element : ast_["body"])
      if (
        types.size() - types.count("NoneType") > 1 &&
        element["_type"] == "ClassDef" &&
        types.contains(element["name"].template get<std::string>()))
        element["_mixed_constructor_arg"] = true;
}

template <class Json>
void python_annotation<Json>::add_type_annotation()
{
  python_annotation_utils::return_none_on_fall_off(ast_);
  mark_base_annotated_params();
  // Iterated so a constructor called with its caller's parameter sees the
  // type that parameter gets from a later call (GitHub #8963).
  while (preprocess_constructor_calls(ast_))
    ;
  refuse_mixed_constructor_args();
  for (const auto &[param, types] : inherited_init_args_)
    if (
      types.size() == 1 && !types.begin()->empty() &&
      param->value("annotation", Json()).is_null())
      add_parameter_annotation(*param, *types.begin());
  inherited_init_args_.clear();
  retype_noted_base_params("constructor");
  // Also preprocess method calls on temporary instances: A().method(args)
  preprocess_method_calls(ast_);
  retype_noted_base_params("temporary");
  preprocess_receiver_method_calls();
  // Preprocess top-level function calls f(arg) so unannotated parameters of
  // top-level functions inherit a type from their callers. Runs after the
  // constructor pass so `f(SharedResource())` resolves through the
  // inferred return type. Without this, attribute-chain lookups on
  // unannotated parameters (e.g. `resource.mutex.acquire()`) fail with a
  // cryptic "Variable mutex not found" — GitHub #4570.
  // Iterated: each round resolves the arguments the previous round annotated,
  // carrying types one call-graph edge further — a callee whose caller's own
  // parameters this pass types stays Any after a single round (GitHub #7254).
  // Terminates because a round returns true only after annotating a parameter
  // that had none, and annotated parameters are never revisited.
  while (preprocess_function_calls(ast_) | preprocess_constructor_calls(ast_) |
         preprocess_self_method_calls())
    ;

  // Second pass: add type annotations to global scope variables
  annotate_global_scope();
  current_line_ = 0;
  // A global typed only now, such as `n = random.randint(0, 9)`, types the
  // parameters it is passed to, and through them those of their callees,
  // which are annotated first (#9826).
  while (preprocess_function_calls(ast_))
    ;

  // Add type annotation to all functions and class methods
  for (Json &element : ast_["body"])
  {
    // Process top-level functions
    if (element["_type"] == "FunctionDef")
      annotate_function(element);
    // Process classes and their methods
    else if (element["_type"] == "ClassDef")
      annotate_class(element);
  }

  apply_pending_specializations();
  while (specialize_callees_of_copies())
    apply_pending_specializations();
  retype_methods_called_on_receivers();
  refuse_overriding_constructor_args();
  mark_mixed_constructor_classes();
  base_annotated_args_.clear();
  base_param_calls_.clear();
}

template <class Json>
void python_annotation<Json>::add_extra_subscript_inference_source(
  const Json &ast)
{
  extra_subscript_inference_asts_.push_back(&ast);
}

template <class Json>
void python_annotation<Json>::add_type_annotation(const std::string &func_name)
{
  python_annotation_utils::return_none_on_fall_off(ast_);
  // The functions the entry calls are converted from their definitions as
  // they are reached, so their parameters take the types the calls pass,
  // as they do without --function (#12388).
  while (preprocess_function_calls(ast_))
    ;
  current_line_ = 0;
  annotating_function_entry_point_ = true;

  for (Json &elem : ast_["body"])
  {
    if (elem["_type"] == "FunctionDef" && elem["name"] == func_name)
    {
      get_global_elements(elem["body"]);
      // Add type annotations to global scope variables
      if (!referenced_global_elements.empty())
        annotate_global_scope();
      filter_global_elements_ = false;

      // Add annotation to a specific function
      annotate_function(elem);
      // A function it calls with an int at one call and a float at another
      // gets a copy per type, as without --function (see
      // are_specializable_types); otherwise one of the calls misreads it.
      for (Json &callee : ast_["body"])
        if (
          callee["_type"] == "FunctionDef" && callee["name"] != func_name &&
          !find_function_calls(callee["name"], elem["body"]).empty())
          annotate_function(callee);
      apply_pending_specializations();
      return;
    }
  }
}

template <class Json>
void python_annotation<Json>::get_global_elements(const Json &node)
{
  // Checks if the current node is a variable identifier
  if (node.contains("_type") && node["_type"] == "Name" && node.contains("id"))
  {
    const std::string &var_name = node["id"];
    Json var_node = json_utils::find_var_decl(var_name, "", ast_);
    if (!var_node.empty())
    {
      gs_.add_variable(var_name);
      referenced_global_elements.push_back(var_node);
    }
  }

  if (
    node.contains("_type") && node["_type"] == "Call" &&
    node.contains("func") && node["func"]["_type"] == "Name")
  {
    const std::string &class_name = node["func"]["id"];
    // Checks if the current node is a constructor call
    Json class_node = json_utils::find_class(ast_["body"], class_name);
    if (!class_node.empty())
    {
      gs_.add_class(class_name);
      referenced_global_elements.push_back(class_node);
    }
    else
    {
      const auto &func_name = node["func"]["id"];
      if (!type_utils::is_builtin_type(func_name))
      {
        try
        {
          auto func_node =
            json_utils::find_function_or_throw(ast_["body"], func_name);
          get_global_elements(func_node);
        }
        catch (std::runtime_error &)
        {
        }
      }
    }
  }

  // Recursively iterates through all fields of the node if it is an object
  if (node.is_object())
  {
    for (auto it = node.begin(); it != node.end(); ++it)
      get_global_elements(it.value());
  }

  // Iterates over the elements if the current node is an array
  else if (node.is_array())
  {
    for (const auto &element : node)
      get_global_elements(element);
  }
  filter_global_elements_ = true;
}

template <class Json>
void python_annotation<Json>::annotate_global_scope()
{
  add_annotation(ast_);
}

template <class Json>
void python_annotation<Json>::annotate_function(Json &function_element)
{
  std::string saved_func_name_context = current_func_name_context_;
  Json *saved_parent_func = parent_func; // Save previous parent

  const std::string &func_name =
    function_element["name"].template get<std::string>();

  if (!saved_func_name_context.empty())
  {
    // Nested function, including one inside a method - accumulate context
    current_func_name_context_ = saved_func_name_context + "@F@" + func_name;
  }
  else if (!current_class_name_.empty())
  {
    // Method: scope it by its class so same-named methods stay distinct
    current_func_name_context_ = current_class_name_ + "@C@" + func_name;
  }
  else
  {
    // Top-level function
    current_func_name_context_ = func_name;
  }

  parent_func = current_func; // Current becomes parent
  current_func = &function_element;

  // Infer types for unannotated parameters based on function calls
  infer_parameter_types(function_element);

  // Add type annotations within the function
  add_annotation(function_element);

  // Skip return type inference for __init__ (constructors always return None)
  if (func_name == "__init__")
  {
    // Constructors return None by default - no need to infer
    if (function_element["returns"].is_null())
    {
      function_element["returns"] = {
        {"_type", "Constant"},
        {"value", nullptr}, // None
        {"lineno", function_element["lineno"]},
        {"col_offset", function_element["col_offset"]},
        {"end_lineno", function_element["lineno"]},
        {"end_col_offset",
         function_element["col_offset"].template get<int>() + 4}};
    }

    // Update the end column offset after adding annotations
    update_end_col_offset(function_element);
    current_func = nullptr;
    parent_func = saved_parent_func; // Restore previous parent
    current_func_name_context_ = saved_func_name_context;
    return; // Exit early for __init__
  }

  // Check if we should override the return annotation
  bool should_override =
    config.options.get_bool_option("override-return-annotation");
  bool has_no_annotation = function_element["returns"].is_null();

  if (has_no_annotation || should_override)
  {
    std::string inferred_type =
      infer_from_return_statements(function_element["body"], func_name);

    // Only add annotation if we successfully inferred a type from return
    // statements that also covers any None return
    if (!inferred_type.empty() && inferred_type != "NoneType")
    {
      if (
        inferred_return_holds_none(
          inferred_type, has_return_none(function_element["body"])))
      {
        // Update the function node to include the return type annotation.
        // Marked _inferred_annotation so a downstream converter check (e.g.
        // local numpy array returns) can tell this apart from an annotation
        // the user actually wrote -- should_override replaces an explicit
        // one only because the user opted into that via
        // override-return-annotation, so it is not authoritative either.
        function_element["returns"] = {
          {"_type", "Name"},
          {"id", inferred_type},
          {"ctx", {{"_type", "Load"}}},
          {"lineno", function_element["lineno"]},
          {"col_offset", function_element["col_offset"]},
          {"end_lineno", function_element["lineno"]},
          {"end_col_offset",
           function_element["col_offset"].template get<int>() +
             inferred_type.size()},
          {"_inferred_annotation", true}};
      }
    }
    else if (inferred_type == "NoneType")
    {
      // Function only returns None - annotate as None
      function_element["returns"] = {
        {"_type", "Constant"},
        {"value", nullptr},
        {"lineno", function_element["lineno"]},
        {"col_offset", function_element["col_offset"]},
        {"end_lineno", function_element["lineno"]},
        {"end_col_offset",
         function_element["col_offset"].template get<int>() + 4},
        {"_inferred_annotation", true}};
    }
    // If no return type could be inferred, leave returns as null
    // (function has no explicit return statement)
  }

  // Update the end column offset after adding annotations
  update_end_col_offset(function_element);

  current_func = nullptr;
  parent_func = saved_parent_func; // Restore previous parent
  current_func_name_context_ = saved_func_name_context;
}

template <class Json>
void python_annotation<Json>::annotate_class(Json &class_element)
{
  std::string saved_class_name = current_class_name_;
  std::string saved_context = current_func_name_context_;

  current_class_name_ = class_element["name"].template get<std::string>();
  current_func_name_context_.clear();

  for (Json &class_member : class_element["body"])
  {
    // Process methods in the class
    if (class_member["_type"] == "FunctionDef")
    {
      // Add type annotations within the class member function
      annotate_function(class_member);
    }
    // Process unannotated class attributes (e.g., species = "Homo sapiens");
    // unpacking is left to the converter, as at module scope, and so is a
    // store through an attribute such as `f.__doc__ = A.f.__doc__`, which
    // declares no attribute of this class (#12382)
    else if (
      class_member["_type"] == "Assign" &&
      class_member["targets"][0]["_type"] == "Name")
    {
      std::string inferred_type;

      // Infer type from the RHS value
      if (
        infer_type(class_member, class_element, inferred_type) ==
        InferResult::OK)
      {
        // Convert Assign to AnnAssign with the inferred type
        update_assignment_node(class_member, inferred_type);
      }
      else
      {
        // If type inference fails, throw error with helpful message
        std::string attr_name =
          class_member["targets"][0]["id"].template get<std::string>();
        throw std::runtime_error(
          "Cannot infer type for class attribute '" + attr_name +
          "' in class '" + class_element["name"].template get<std::string>() +
          "'. Please add explicit type annotation.");
      }
    }
  }

  current_class_name_ = saved_class_name;
  current_func_name_context_ = saved_context;
}

template <class Json>
void python_annotation<Json>::infer_loop_variable_types(
  Json &while_stmt,
  bool synthesized_only)
{
  if (!while_stmt.contains("body"))
    return;

  // The tuple the lowered loop variable holds, and its name. Shared by every
  // lowered loop in a function, so its unpacking reads are typed here rather
  // than through a function-wide declaration lookup.
  std::string loop_var;
  std::string loop_var_type;
  for (auto &stmt : while_stmt["body"])
  {
    // `a = loop_var[i]`, which the preprocessor emits to unpack a tuple target
    if (
      !loop_var.empty() && stmt["_type"] == "Assign" &&
      stmt["targets"].size() == 1 && stmt["targets"][0]["_type"] == "Name" &&
      stmt["value"]["_type"] == "Subscript" &&
      stmt["value"]["value"].value("id", "") == loop_var &&
      stmt["value"]["slice"].value("_type", "") == "Constant" &&
      stmt["value"]["slice"]["value"].is_number_unsigned())
    {
      const std::string type = unpacked_name_element_type(
        loop_var_type, stmt["value"]["slice"]["value"].template get<size_t>());
      if (type != "Any")
        update_assignment_node(stmt, type);
      continue;
    }

    // Look for pattern: loop_var: Any = iterable[ESBMC_index_N]
    // A bare annotation like `x: int` has value == null; nlohmann::json's
    // `contains("value")` returns true for present-but-null members, so an
    // explicit is_null() guard is required to avoid a type_error on the
    // subsequent subscript.
    if (
      stmt["_type"] == "AnnAssign" && stmt.contains("value") &&
      !stmt["value"].is_null() && stmt["value"]["_type"] == "Subscript")
    {
      if (
        !stmt["value"]["value"].contains("id") ||
        (synthesized_only && !stmt.value("esbmc_synthesized", false)))
        continue;

      std::string iter_var =
        stmt["value"]["value"]["id"].template get<std::string>();

      // Find the iterable's annotation
      Json iter_node;
      if (current_func != nullptr && (*current_func).contains("body"))
        iter_node = find_annotated_assign(iter_var, (*current_func)["body"]);
      if (
        iter_node.empty() && current_func != nullptr &&
        (*current_func).contains("args"))
        iter_node =
          find_annotated_assign(iter_var, (*current_func)["args"]["args"]);
      if (iter_node.empty())
        iter_node = find_annotated_assign(iter_var, ast_["body"]);

      if (iter_node.empty() || !iter_node.contains("annotation"))
        continue;

      auto &iter_annotation = iter_node["annotation"];

      // Extract element type from container annotation
      if (
        iter_annotation["_type"] == "Subscript" &&
        iter_annotation.contains("value") &&
        iter_annotation["value"].contains("id"))
      {
        std::string container_type =
          iter_annotation["value"]["id"].template get<std::string>();

        if (container_type == "list" || container_type == "List")
        {
          // Extract T from list[T]
          if (iter_annotation.contains("slice"))
            stmt["annotation"] = list_element_annotation(iter_node);
        }
        else if (container_type == "dict" || container_type == "Dict")
        {
          // For dict iteration, iterate over keys (first type parameter)
          if (
            iter_annotation.contains("slice") &&
            iter_annotation["slice"]["_type"] == "Tuple" &&
            iter_annotation["slice"].contains("elts") &&
            !iter_annotation["slice"]["elts"].empty())
          {
            stmt["annotation"] = iter_annotation["slice"]["elts"][0];
          }
        }
      }
      else if (iter_annotation["_type"] == "Name")
      {
        // For str iteration, element type is also str
        std::string type_name =
          iter_annotation["id"].template get<std::string>();
        if (type_name == "str")
          stmt["annotation"] = iter_annotation;
      }

      if (stmt.value("esbmc_synthesized", false))
      {
        loop_var = stmt["target"].value("id", "");
        loop_var_type = json_utils::render_annotation_type(stmt["annotation"]);
      }
    }
  }
}

/// T for an iterable annotated list[T]. The preprocessor annotates the
/// iterable `self.attr`, or a call of a module function, as list[Any], so take
/// T from the attribute's binding or the function's return type.
template <class Json>
Json python_annotation<Json>::list_element_annotation(const Json &iter_node)
{
  const Json &elem = iter_node["annotation"]["slice"];
  const Json &value = iter_node.value("value", Json());
  if (elem.value("id", "") != "Any" || !value.is_object())
    return elem;

  if (value.value("_type", "") == "Attribute")
  {
    const std::string attr = value["attr"].template get<std::string>();
    const Json attr_elem = value["value"].value("id", "") == "self"
                             ? self_attr_list_element(attr)
                             : Json();
    if (!attr_elem.is_null())
      return attr_elem;
    const std::string type = appended_attr_element_type(attr);
    const int line = iter_node.value("lineno", 0);
    return type.empty() ? elem
                        : create_annotation_from_type(
                            type, line, iter_node.value("col_offset", 0), line);
  }

  if (value.value("_type", "") == "Call")
  {
    const std::string type = returned_list_element_type(value);
    if (!type.empty())
    {
      const int line = iter_node.value("lineno", 0);
      return create_annotation_from_type(
        type, line, iter_node.value("col_offset", 0), line);
    }
  }
  return elem;
}

/// T when @p call names a module function whose return type is list[T], for
/// a T other than Any; empty otherwise.
template <class Json>
std::string
python_annotation<Json>::returned_list_element_type(const Json &call)
{
  const std::string func_name = call["func"].value("id", "");
  if (
    call["func"].value("_type", "") != "Name" ||
    json_utils::try_find_function(ast_["body"], func_name).empty())
    return "";
  std::string type;
  try
  {
    type = get_function_return_type(func_name, ast_);
  }
  catch (const std::runtime_error &)
  {
    return "";
  }
  const std::string prefix = "list[";
  if (!type.starts_with(prefix) || type.back() != ']')
    return "";
  const std::string element =
    type.substr(prefix.size(), type.size() - prefix.size() - 1);
  return element == "Any" ? "" : element;
}

/// T when the current class binds `self.<attr>` exactly once, in __init__, to
/// a list[T]: annotated so, or assigned a parameter annotated so. Null
/// otherwise, since another binding could hold a list of another type.
template <class Json>
Json python_annotation<Json>::self_attr_list_element(const std::string &attr)
{
  const Json cls = json_utils::find_class(ast_["body"], current_class_name_);
  if (cls.empty())
    return Json();

  auto is_self_attr = [&attr](const Json &node) {
    return node.is_object() && node.value("_type", "") == "Attribute" &&
           node.value("attr", "") == attr && node.contains("value") &&
           node["value"].value("id", "") == "self";
  };
  size_t stores = 0;
  std::function<void(const Json &)> count = [&](const Json &node) {
    if (
      is_self_attr(node) && node.contains("ctx") &&
      node["ctx"].value("_type", "") == "Store")
      ++stores;
    if (node.is_structured())
      for (const Json &child : node)
        count(child);
  };
  count(cls);
  if (stores != 1)
    return Json();

  const Json init = json_utils::try_find_function(cls["body"], "__init__");
  if (init.empty())
    return Json();

  auto list_slice = [](const Json &ann) {
    return ann.is_object() && ann.value("_type", "") == "Subscript" &&
               ann["value"].value("id", "") == "list"
             ? ann["slice"]
             : Json();
  };
  for (const Json &stmt : init["body"])
  {
    const bool binds =
      (stmt["_type"] == "AnnAssign" && is_self_attr(stmt["target"])) ||
      (stmt["_type"] == "Assign" && is_self_attr(stmt["targets"][0]));
    if (!binds)
      continue;
    // The annotator rewrites `self.a = p` to `self.a: list = p`, so a bare
    // list annotation still takes T from the parameter.
    const Json elem = list_slice(stmt.value("annotation", Json()));
    const Json &value = stmt["value"];
    if (
      !elem.is_null() || !value.is_object() ||
      value.value("_type", "") != "Name")
      return elem;
    const Json param = find_annotated_assign(
      value["id"].template get<std::string>(), init["args"]["args"]);
    return param.empty() ? Json() : list_slice(param["annotation"]);
  }
  return Json();
}

/// T when the program fills `<x>.<attr>` only by appending a T: the attribute
/// is bound once, nothing else stores into it, and it is read only by a method
/// that adds nothing, a subscript, len(), a for loop or the lowered loop's
/// iterator copy, so no alias can add another type (#8915). Empty otherwise.
template <class Json>
std::string
python_annotation<Json>::appended_attr_element_type(const std::string &attr)
{
  static const std::set<std::string> methods{
    "append", "count", "index", "copy", "pop", "remove", "clear", "reverse"};
  const auto is_attr = [&attr](const Json &node) {
    return node.is_object() && node.value("_type", std::string()) == "Attribute" &&
           node.value("attr", std::string()) == attr;
  };
  const auto is_iter_copy = [](const Json &target) {
    return target.is_object() &&
           target.value("id", std::string()).rfind("ESBMC_iter_", 0) == 0;
  };
  // Whether the attribute may stand as the child `key` of `parent`.
  const auto allowed = [&](const Json &parent, const std::string &key) {
    const std::string kind = parent.value("_type", std::string());
    if (kind == "Attribute" && key == "value")
      return methods.count(parent.value("attr", std::string())) != 0;
    if (kind == "Subscript" && key == "value")
      return parent["ctx"].value("_type", std::string()) == "Load";
    if (kind == "Assign" && key == "value")
      return parent["targets"].size() == 1 && is_iter_copy(parent["targets"][0]);
    if (kind == "AnnAssign" && key == "value")
      return is_iter_copy(parent["target"]);
    if (kind == "Call" && key == "args")
      return parent["func"].value("id", std::string()) == "len";
    return kind == "For" && key == "iter";
  };

  std::set<std::string> types;
  std::size_t stores = 0;
  bool escapes = false;
  std::function<void(Json &, bool)> walk = [&](Json &node, bool attr_ok) {
    if (node.is_array())
    {
      for (Json &child : node)
        walk(child, attr_ok);
      return;
    }
    if (!node.is_object())
      return;
    if (is_attr(node))
    {
      if (node["ctx"].value("_type", std::string()) != "Load")
        ++stores;
      else
        escapes |= !attr_ok;
    }
    const Json &func = node.value("func", Json());
    if (
      node.value("_type", std::string()) == "Call" &&
      func.value("attr", std::string()) == "append" &&
      is_attr(func.value("value", Json())) && node["args"].size() == 1)
      types.insert(get_argument_type(node["args"][0]));

    const bool is_function = node.value("_type", std::string()) == "FunctionDef";
    const bool is_class = node.value("_type", std::string()) == "ClassDef";
    const std::string saved_ctx = current_func_name_context_;
    const std::string saved_class = current_class_name_;
    Json *saved_current = current_func;
    Json *saved_parent = parent_func;
    if (is_function)
    {
      current_func_name_context_ = node["name"].template get<std::string>();
      parent_func = saved_current;
      current_func = &node;
    }
    if (is_class)
      current_class_name_ = node["name"].template get<std::string>();
    for (auto &kv : node.items())
      walk(kv.value(), allowed(node, kv.key()));
    current_func_name_context_ = saved_ctx;
    current_class_name_ = saved_class;
    current_func = saved_current;
    parent_func = saved_parent;
  };
  walk(ast_, false);

  if (stores != 1 || escapes || types.size() != 1)
    return "";
  const std::string type = *types.begin();
  return is_unresolved_arg_type(type) ? "" : type;
}

/// Annotates the else block of an if, and the else and finally blocks of a
/// try. Handler bodies are annotated at module scope only: inside a function,
/// an `except E as v` that rebinds a local of another type does not lower once
/// its body starts with a declaration.
template <class Json>
void python_annotation<Json>::annotate_branch_blocks(Json &element)
{
  for (const char *field : {"orelse", "finalbody"})
  {
    if (!element.contains(field) || element[field].empty())
      continue;
    Json block = {{"body", element[field]}};
    add_annotation(block);
    element[field] = block["body"];
  }
  if (current_func_name_context_.empty() && element.contains("handlers"))
    for (Json &handler : element["handlers"])
      add_annotation(handler);
}

template <class Json>
void python_annotation<Json>::add_annotation(Json &body)
{
  for (auto &element : body["body"])
  {
    auto itr = std::find(
      referenced_global_elements.begin(),
      referenced_global_elements.end(),
      element);

    if (filter_global_elements_ && itr == referenced_global_elements.end())
      continue;

    if (element.contains("lineno"))
      current_line_ = element["lineno"].template get<int>();

    auto &stmt_type = element["_type"];

    if (stmt_type == "If" || stmt_type == "While" || stmt_type == "Try")
    {
      // Type the loop variable first so the unpacking reads in the body see
      // its element type (#8928).
      if (stmt_type == "While")
        infer_loop_variable_types(element, true);

      add_annotation(element);

      // Infer loop variable types for preprocessor-transformed for loops
      if (stmt_type == "While")
        infer_loop_variable_types(element, false);

      if (stmt_type != "While")
        annotate_branch_blocks(element);

      continue;
    }

    if (stmt_type == "FunctionDef")
    {
      // Only annotate nested functions, not the current function itself
      if (current_func != nullptr && &element != current_func)
        annotate_function(element);

      continue;
    }

    // A class defined in a function: its constructor seeds only annotated
    // class attributes, so `x = 1` is typed as at module scope. Any other
    // value is left to the converter, which refuses it: a class body reads a
    // name from the globals, not the enclosing function (#10222).
    if (stmt_type == "ClassDef")
    {
      for (Json &member : element["body"])
        if (
          member["_type"] == "Assign" && member["targets"].size() == 1 &&
          member["targets"][0]["_type"] == "Name" &&
          member["value"]["_type"] == "Constant" &&
          !get_type_from_constant(member["value"]).empty())
          update_assignment_node(
            member, get_type_from_constant(member["value"]));
      continue;
    }

    if (annotating_function_entry_point_)
    {
      if (
        stmt_type == "Expr" && element.contains("value") &&
        element["value"]["_type"] == "Call" &&
        element["value"]["func"]["_type"] == "Name")
      {
        // Best-effort forward-reference scan: the callee named here need
        // not be a top-level FunctionDef in this same ast_ (it could be a
        // builtin or something resolved elsewhere).
        const Json &top_level_body = ast_["body"];
        Json func_node = json_utils::try_find_function(
          top_level_body, element["value"]["func"]["id"]);
        if (!func_node.empty())
          add_annotation(func_node);
      }
    }

    if (stmt_type != "Assign" || !element["type_comment"].is_null())
      continue;

    // Skip tuple/list unpacking assignments
    // The C++ converter will handle them directly with proper type inference
    if (
      element.contains("targets") && !element["targets"].empty() &&
      element["targets"][0].contains("_type") &&
      (element["targets"][0]["_type"] == "Tuple" ||
       element["targets"][0]["_type"] == "List"))
    {
      continue;
    }

    std::string inferred_type("");

    // Check if RHS is a type identifier
    if (element["value"]["_type"] == "Name")
    {
      const std::string &rhs_name = element["value"]["id"];
      if (type_utils::is_type_identifier(rhs_name))
      {
        // This is a type object assignment: x = int
        inferred_type = "type";
        update_assignment_node(element, inferred_type);
        if (itr != referenced_global_elements.end())
          *itr = element;
        continue;
      }
    }

    // Check if LHS was previously annotated
    if (element.contains("targets") && element["targets"][0]["_type"] == "Name")
    {
      inferred_type = get_type_from_lhs(element["targets"][0]["id"], body);
    }

    if (infer_type(element, body, inferred_type) == InferResult::UNKNOWN)
    {
      // The first store of an Optional name must declare it as one, even when
      // a method its receiver's class lacks (#9338) or a method result not yet
      // annotated (#11153) leaves that store untyped.
      if (element["value"].value("_type", "") == "Call")
      {
        const std::string optional = widen_to_optional_scalar(element, "");
        if (!optional.empty())
          update_assignment_node(element, optional);
      }
      continue;
    }

    const auto &rhs = element["value"];

    if (
      (rhs["_type"] == "Constant" && rhs["value"].is_null()) ||
      (rhs["_type"] == "NameConstant" && rhs["value"].is_null()) ||
      (rhs["_type"] == "Name" && rhs.contains("id") && rhs["id"] == "None"))
      inferred_type = "NoneType";

    // The classes of a parameter that is specialised are not known yet, so
    // the None store waits for the copy that knows them (#9338).
    if (
      inferred_type == "NoneType" && stores_call_on_unannotated_param(element))
    {
      deferred_none_functions_.insert(current_func_name_context_);
      continue;
    }

    if (inferred_type.empty())
    {
      std::ostringstream oss;
      oss << "Type inference failed for "
          << stmt_type.template get<std::string>() << " at line "
          << current_line_;

      throw std::runtime_error(oss.str());
    }

    update_assignment_node(
      element, widen_to_optional_scalar(element, inferred_type));
    if (itr != referenced_global_elements.end())
      *itr = element;
  }
}

/// A name stored both None and a scalar on different paths is an Optional of
/// that scalar, so an operation on it raises TypeError on the None path
/// instead of reading None as a number (#8248).
template <class Json>
std::string python_annotation<Json>::widen_to_optional_scalar(
  const Json &element,
  const std::string &inferred_type)
{
  const Json &target = element["targets"][0];
  if (target["_type"] != "Name")
    return inferred_type;
  const Json &scope = current_func != nullptr ? *current_func : ast_;
  const auto key =
    std::make_pair(&scope, target["id"].template get<std::string>());
  auto it = optional_scalar_names_.find(key);
  if (it == optional_scalar_names_.end())
    it =
      optional_scalar_names_.emplace(key, optional_scalar_of(key.second, scope))
        .first;
  return it->second.empty() ? inferred_type : it->second;
}

/// Whether `element`, a `name = None`, shares its name with a store that calls
/// a method on a parameter of the current function that has no annotation yet.
template <class Json>
bool python_annotation<Json>::stores_call_on_unannotated_param(
  const Json &element)
{
  const Json &target = element["targets"][0];
  if (current_func == nullptr || target["_type"] != "Name")
    return false;
  std::vector<const Json *> stores;
  collect_name_stores(
    target["id"].template get<std::string>(), (*current_func)["body"], stores);
  for (const Json *store : stores)
  {
    const Json &value = (*store)["value"];
    if (
      value.value("_type", "") != "Call" || !value.contains("func") ||
      value["func"].value("_type", "") != "Attribute" ||
      value["func"]["value"].value("_type", "") != "Name")
      continue;
    const std::string receiver =
      value["func"]["value"]["id"].template get<std::string>();
    for (const Json &param : (*current_func)["args"]["args"])
      if (param.value("arg", "") == receiver && !has_annotation(param))
        return true;
  }
  return false;
}

/// Whether `value` calls a method that the user class of its receiver does not
/// define, as `x.f()` does for a parameter that the call sites type as a class
/// without `f`. Such a call raises AttributeError and stores nothing.
template <class Json>
bool python_annotation<Json>::is_missing_method_call(const Json &value)
{
  if (
    value.value("_type", "") != "Call" || !value.contains("func") ||
    value["func"].value("_type", "") != "Attribute" ||
    value["func"]["value"].value("_type", "") != "Name")
    return false;
  const Json receiver = find_var_node_for_inference(
    value["func"]["value"]["id"].template get<std::string>());
  if (!has_annotation(receiver) || !receiver["annotation"].contains("id"))
    return false;
  const Json cls = json_utils::find_class(
    ast_["body"], receiver["annotation"]["id"].template get<std::string>());
  if (cls.empty() || !cls["bases"].empty())
    return false;
  const std::string method = value["func"]["attr"].template get<std::string>();
  for (const Json &member : cls["body"])
    if (member.value("name", "") == method)
      return false;
  return true;
}

/// "Optional[T]" when every binding of `name` in `scope` is a plain
/// `name = value` storing None or a value of one scalar type T, with at least
/// one of each; "" otherwise.
template <class Json>
std::string python_annotation<Json>::optional_scalar_of(
  const std::string &name,
  const Json &scope)
{
  auto stores_none = [](const Json *store) {
    const Json &value = (*store)["value"];
    return value.value("_type", "") == "Constant" && value["value"].is_null();
  };
  // A call can return None too (#10075); its type is inferred below.
  auto may_store_none = [&](const Json *store) {
    return stores_none(store) || (*store)["value"].value("_type", "") == "Call";
  };
  std::vector<const Json *> stores;
  collect_name_stores(name, scope["body"], stores);
  if (
    std::none_of(stores.begin(), stores.end(), may_store_none) ||
    json_utils::count_name_bindings(scope, name) != stores.size())
    return "";

  std::set<std::string> types;
  for (const Json *store : stores)
  {
    std::string type;
    if (stores_none(store))
      type = "NoneType";
    else if (!is_missing_method_call((*store)["value"]))
    {
      infer_type(*store, scope, type);
      // A method result has no annotation yet, but the values its class was
      // constructed with may give its kind (#11153).
      if (type.empty() && (*store)["value"].value("_type", "") == "Call")
      {
        const std::string kind =
          dynamic_type_detail::classify_literal_value_kind(
            (*store)["value"], ast_["body"]);
        type = kind == "num" ? "int" : kind;
      }
    }
    else
      continue;
    types.insert(type);
  }
  if (types.erase("NoneType") == 0 || types.size() != 1)
    return "";
  const std::string &scalar = *types.begin();
  return scalar == "int" || scalar == "float" || scalar == "bool" ||
             scalar == "str"
           ? "Optional[" + scalar + "]"
           : "";
}

/// The Optional[T] of a name `function` returns that is stored None and a
/// scalar T (#9055); "" when it returns no such name.
template <class Json>
std::string python_annotation<Json>::returned_optional_scalar(
  const Json &function,
  const Json &body)
{
  for (const Json &stmt : body)
  {
    const std::string kind = stmt.value("_type", "");
    if (kind == "FunctionDef" || kind == "ClassDef")
      continue;
    if (
      kind == "Return" && stmt["value"].is_object() &&
      stmt["value"].value("_type", "") == "Name")
    {
      std::string optional = optional_scalar_of(
        stmt["value"]["id"].template get<std::string>(), function);
      if (!optional.empty())
        return optional;
    }
    for (const char *key : {"body", "orelse", "finalbody", "handlers", "cases"})
      if (stmt.contains(key) && stmt[key].is_array())
        if (
          std::string optional = returned_optional_scalar(function, stmt[key]);
          !optional.empty())
          return optional;
  }
  return "";
}

/// Whether `function` returns None on some path: by a bare or `None` return,
/// or by returning a name stored None.
template <class Json>
bool python_annotation<Json>::may_return_none(const Json &function)
{
  return has_return_none(function["body"]) ||
         returns_name_stored_none(function, function["body"]);
}

/// Whether `function` returns a name that one of its paths stores None in,
/// so the result is None on that path whatever the other stores hold (#9055).
template <class Json>
bool python_annotation<Json>::returns_name_stored_none(
  const Json &function,
  const Json &body)
{
  for (const Json &stmt : body)
  {
    const std::string kind = stmt.value("_type", "");
    if (kind == "FunctionDef" || kind == "ClassDef")
      continue;
    if (
      kind == "Return" && stmt["value"].is_object() &&
      stmt["value"].value("_type", "") == "Name")
    {
      std::vector<const Json *> stores;
      collect_name_stores(
        stmt["value"]["id"].template get<std::string>(),
        function["body"],
        stores);
      if (std::any_of(stores.begin(), stores.end(), [](const Json *store) {
            const Json &value = (*store)["value"];
            return value.value("_type", "") == "Constant" &&
                   value["value"].is_null();
          }))
        return true;
    }
    for (const char *key : {"body", "orelse", "finalbody", "handlers", "cases"})
      if (
        stmt.contains(key) && stmt[key].is_array() &&
        returns_name_stored_none(function, stmt[key]))
        return true;
  }
  return false;
}

/// The plain `name = value` statements in `body` and its nested blocks,
/// excluding nested function and class scopes.
template <class Json>
void python_annotation<Json>::collect_name_stores(
  const std::string &name,
  const Json &body,
  std::vector<const Json *> &stores)
{
  for (const Json &stmt : body)
  {
    const std::string kind = stmt.value("_type", "");
    if (kind == "FunctionDef" || kind == "ClassDef")
      continue;
    if (
      kind == "Assign" && stmt["targets"].size() == 1 &&
      stmt["targets"][0].value("_type", "") == "Name" &&
      stmt["targets"][0].value("id", "") == name)
      stores.push_back(&stmt);
    for (const char *key : {"body", "orelse", "finalbody", "handlers", "cases"})
      if (stmt.contains(key) && stmt[key].is_array())
        collect_name_stores(name, stmt[key], stores);
  }
}
