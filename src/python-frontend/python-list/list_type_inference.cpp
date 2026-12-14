#include "python_list_internal.h"
#include <util/irep/migrate.h>

using namespace python_expr;

// A nil type migrates as the empty type, which fails every scalar test.
static type2tc scalar_probe_type(const typet &t)
{
  return t.is_nil() ? get_empty_type() : migrate_type(t);
}

// Default depth for list comparison if option not set
static const int DEFAULT_LIST_COMPARE_DEPTH = 4;

namespace python_list_detail
{
bool is_excluded_struct_tag_for_object_ref(const struct_typet &st)
{
  // Internal Python model aggregates (tuple, dict, Optional) are not user class
  // instances; the kind is read from the attribute stamped at type-creation
  // time. See util/python_types.h.
  return is_python_internal_aggregate(st);
}

bool is_empty_user_class_object_type(const typet &type, const namespacet &ns)
{
  typet resolved = type;
  if (resolved.id() == "symbol")
    resolved = ns.follow(resolved);

  if (!resolved.is_struct())
    return false;

  const std::string tag = to_struct_type(resolved).tag().as_string();
  if (tag.empty())
    return false;

  if (
    tag.find("__ESBMC_") != std::string::npos ||
    tag.rfind("tag-struct __ESBMC_", 0) == 0)
    return false;

  if (is_excluded_struct_tag_for_object_ref(to_struct_type(resolved)))
    return false;

  // Empty user-defined classes (no data fields) should be stored as object
  // references. Non-empty classes keep value-copy semantics in list storage.
  return to_struct_type(resolved).components().empty();
}

int get_list_compare_depth()
{
  std::string opt_value =
    config.options.get_option("python-list-compare-depth");
  if (!opt_value.empty())
  {
    try
    {
      int depth = std::stoi(opt_value);
      if (depth > 0)
        return depth;
    }
    catch (...)
    {
    }
  }
  return DEFAULT_LIST_COMPARE_DEPTH;
}

const nlohmann::json &unwrap_optional_annotation(const nlohmann::json &ann)
{
  if (
    ann.is_object() && ann.contains("value") && ann["value"].is_object() &&
    ann["value"].value("id", "") == "Optional" && ann.contains("slice"))
    return ann["slice"];
  return ann;
}

/// The name a nested container element resolves by: its base, or the whole
/// "Optional[T]", whose Optional<T> struct a bare "Optional" does not name
/// (#8016).
static std::string container_spelling(const nlohmann::json &slice)
{
  const std::string base = slice["value"]["id"].get<std::string>();
  if (base == "Optional" && slice["slice"].contains("id"))
    return base + "[" + slice["slice"]["id"].get<std::string>() + "]";
  return base;
}

nlohmann::json
subscript_annotation(const nlohmann::json &ann, const nlohmann::json &subscript)
{
  if (
    !ann.is_object() || ann.value("_type", "") != "Subscript" ||
    !ann.contains("slice"))
    return nlohmann::json();
  const nlohmann::json &slice = ann["slice"];
  const std::string base = ann["value"].value("id", "");
  if ((base != "tuple" && base != "Tuple") || !slice.contains("elts"))
    return slice;
  const nlohmann::json &elts = slice["elts"];
  // tuple[T, ...]
  if (
    elts.size() == 2 && elts[1].value("_type", "") == "Constant" &&
    elts[1].contains("value") && elts[1]["value"].is_null())
    return elts[0];
  const nlohmann::json &index = subscript.value("slice", nlohmann::json());
  if (
    index.value("_type", "") != "Constant" ||
    !index["value"].is_number_integer())
    return nlohmann::json();
  const long i = index["value"].get<long>();
  return i >= 0 && static_cast<size_t>(i) < elts.size() ? elts[i]
                                                        : nlohmann::json();
}

nlohmann::json
value_annotation(const nlohmann::json &value, python_converter &converter)
{
  std::vector<const nlohmann::json *> subscripts;
  const nlohmann::json *base = &value;
  while (base->value("_type", "") == "Subscript")
  {
    subscripts.push_back(base);
    base = &(*base)["value"];
  }
  if (!base->contains("id") || !(*base)["id"].is_string())
    return nlohmann::json();
  const nlohmann::json decl = json_utils::find_var_decl(
    (*base)["id"].get<std::string>(),
    converter.current_function_name(),
    converter.ast());
  if (decl.is_null() || !decl.contains("annotation"))
    return nlohmann::json();
  // Peel one layer per Subscript node, innermost first.
  nlohmann::json annotation = decl["annotation"];
  for (auto it = subscripts.rbegin();
       it != subscripts.rend() && !annotation.is_null();
       ++it)
    annotation = subscript_annotation(annotation, **it);
  return annotation;
}

// Extract element type from annotation
typet get_elem_type_from_annotation(
  const nlohmann::json &node,
  const type_handler &type_handler_)
{
  // Extract element type from a Subscript node such as list[T]
  auto extract_subscript_elem = [&](const nlohmann::json &ann) -> typet {
    if (!ann.contains("slice") || !ann["slice"].is_object())
      return typet();
    const auto &slice = ann["slice"];

    // Simple element: list[int], list[str], ...
    if (slice.contains("id") && slice["id"].is_string())
      return type_handler_.get_typet(slice["id"].get<std::string>());

    // Tuple element: list[Tuple[A, B]] / list[tuple[A, B]]. Build the concrete
    // tuple struct (not the opaque 0-member "Tuple") so subscript/unpack of a
    // W[i] read sees real components; see type_handler::get_typet(json) for why
    // the opaque form crashes the SMT cast-to-struct path.
    if (
      slice.contains("_type") && slice["_type"] == "Subscript" &&
      slice.contains("value") && slice["value"].is_object() &&
      slice["value"].contains("id") && slice["value"]["id"].is_string() &&
      (slice["value"]["id"] == "Tuple" || slice["value"]["id"] == "tuple"))
      return type_handler_.get_typet(slice);

    // Nested container element: list[list[T]], list[dict[K, V]], ...
    // Resolve to the container's own type (list[T] -> __ESBMC_PyListObj*),
    // so the caller treats W[i] as a list and re-routes W[i][j] through
    // __ESBMC_list_at.
    if (
      slice.contains("_type") && slice["_type"] == "Subscript" &&
      slice.contains("value") && slice["value"].is_object() &&
      slice["value"].contains("id") && slice["value"]["id"].is_string())
    {
      return type_handler_.get_typet(container_spelling(slice));
    }

    return typet();
  };

  if (!node.contains("annotation") || !node["annotation"].is_object())
    return typet();

  const auto &annotation = unwrap_optional_annotation(node["annotation"]);

  // Case 1: Direct subscript annotation like list[str]
  if (annotation.is_object() && annotation.contains("slice"))
  {
    typet elem_type = extract_subscript_elem(annotation);
    if (elem_type != typet())
      return elem_type;
  }

  // Case 2: Union type annotation such as list[str] | None
  if (
    annotation.is_object() && annotation.contains("_type") &&
    annotation["_type"] == "BinOp")
  {
    // Try left side first (e.g., handles list[str] | None)
    if (
      annotation.contains("left") && annotation["left"].is_object() &&
      annotation["left"].contains("_type") &&
      annotation["left"]["_type"] == "Subscript")
    {
      typet elem_type = extract_subscript_elem(annotation["left"]);
      if (elem_type != typet())
        return elem_type;
    }

    // Try right side (e.g., handles None | list[str])
    if (
      annotation.contains("right") && annotation["right"].is_object() &&
      annotation["right"].contains("_type") &&
      annotation["right"]["_type"] == "Subscript")
    {
      typet elem_type = extract_subscript_elem(annotation["right"]);
      if (elem_type != typet())
        return elem_type;
    }
  }

  // Case 3: Direct type annotation such as str, int
  if (annotation.contains("id") && annotation["id"].is_string())
  {
    std::string id = annotation["id"].get<std::string>();
    if (id == "list" || id == "dict" || id == "set" || id == "tuple")
      return typet();
    return type_handler_.get_typet(id);
  }

  // Return empty type if annotation structure is not recognized
  return typet();
}

typet get_elem_type_from_return_annotation(
  const nlohmann::json &function_node,
  const type_handler &type_handler_)
{
  if (
    !function_node.contains("returns") || !function_node["returns"].is_object())
    return typet();

  nlohmann::json annotation_node;
  annotation_node["annotation"] = function_node["returns"];
  return get_elem_type_from_annotation(annotation_node, type_handler_);
}

typet infer_elem_type_from_call_return(
  const nlohmann::json &call_node,
  python_converter &converter)
{
  if (
    !call_node.is_object() || call_node["_type"] != "Call" ||
    !call_node.contains("func") || !call_node["func"].is_object())
    return typet();

  const auto &func = call_node["func"];
  const auto &ast = converter.ast();
  const auto &type_handler_ = converter.get_type_handler();

  if (func["_type"] == "Name" && func.contains("id") && func["id"].is_string())
  {
    nlohmann::json function_node =
      json_utils::try_find_function(ast["body"], func["id"].get<std::string>());
    return get_elem_type_from_return_annotation(function_node, type_handler_);
  }

  if (
    func["_type"] == "Attribute" && func.contains("attr") &&
    func["attr"].is_string() && func.contains("value") &&
    func["value"].is_object() && func["value"]["_type"] == "Name" &&
    func["value"].contains("id") && func["value"]["id"].is_string())
  {
    const std::string recv_name = func["value"]["id"].get<std::string>();
    nlohmann::json recv_decl = json_utils::find_var_decl(
      recv_name, converter.current_function_name(), ast);

    if (
      recv_decl.contains("annotation") && recv_decl["annotation"].is_object() &&
      recv_decl["annotation"].contains("id") &&
      recv_decl["annotation"]["id"].is_string())
    {
      const std::string class_name =
        recv_decl["annotation"]["id"].get<std::string>();
      nlohmann::json class_node =
        json_utils::find_class(ast["body"], class_name);
      if (!class_node.is_null() && class_node.contains("body"))
      {
        nlohmann::json function_node = json_utils::try_find_function(
          class_node["body"], func["attr"].get<std::string>());
        return get_elem_type_from_return_annotation(
          function_node, type_handler_);
      }
    }
  }

  return typet();
}

} // namespace python_list_detail

/// The type a list stores the module function \p elem names as: its address,
/// as python_list::get stores it. \p fallback when \p elem names none.
static typet function_element_type(
  const python_converter &converter,
  const nlohmann::json &elem,
  const typet &fallback)
{
  if (!elem.is_object() || elem.value("_type", "") != "Name")
    return fallback;
  const symbolt *func = converter.find_symbol(
    symbol_id(converter.python_file(), "", elem.value("id", "")).to_string());
  if (!func || !is_code_type(migrate_symbol_type(*func)))
    return fallback;
  return pointer_typet(func->get_type());
}

// The element type of one literal element. A call to a user function has no
// name-derived type; it is left to the recorded element types and flagged.
static typet literal_element_type(
  const type_handler &th,
  const nlohmann::json &elem,
  bool &unresolved_call)
{
  if (const std::optional<typet> element = th.scalar_array_element_type(elem))
    return *element;
  try
  {
    return th.get_typet(elem);
  }
  catch (const std::runtime_error &)
  {
    if (elem.value("_type", "") != "Call")
      throw;
    unresolved_call = true;
    return typet();
  }
}

// A typed first element beside an unnamed call would read both at one type.
static void
reject_mixed_unresolved_call(bool unresolved_call, const typet &first)
{
  if (unresolved_call && first != typet())
    throw std::runtime_error("Invalid type");
}

typet python_list::literal_or_bound_element_type(
  const nlohmann::json &elem,
  bool &unresolved_call) const
{
  try
  {
    return literal_element_type(
      converter_.get_type_handler(), elem, unresolved_call);
  }
  catch (const std::runtime_error &)
  {
    const symbolt *bound =
      elem.value("_type", "") == "Name"
        ? converter_.find_symbol(
            converter_.resolve_name_symbol_id(elem.value("id", "")))
        : nullptr;
    if (!bound || is_code_type(migrate_symbol_type(*bound)))
      throw;
    return bound->get_type();
  }
}

typet python_list::infer_literal_element_type(
  const nlohmann::json &list_literal)
{
  nlohmann::json first_elem = json_utils::get_list_element(list_literal, 0);
  if (first_elem.is_null() || first_elem.empty())
    return typet();

  bool unresolved_call = false;
  // `a[i]` over a NumPy array or view has the array's element type.
  auto element_type = [&](const nlohmann::json &elem) {
    return literal_or_bound_element_type(elem, unresolved_call);
  };

  // A heterogeneous int/float literal is promoted to a homogeneous double list
  // at construction (python_list::get, promote_ints), so every element is a
  // double in __ESBMC_float_buf. Read it as a double regardless of which
  // element the index selects; the first element's int type misreads the bits.
  if (
    list_literal["_type"] == "List" && list_literal.contains("elts") &&
    list_literal["elts"].is_array())
  {
    bool has_int = false, has_float = false;
    for (const auto &e : list_literal["elts"])
    {
      const type2tc t = scalar_probe_type(element_type(e));
      if (is_floatbv_type(t))
        has_float = true;
      else if (is_signedbv_type(t) || is_unsignedbv_type(t) || is_bool_type(t))
        has_int = true;
    }
    if (has_int && has_float)
      return double_type();
  }

  const typet first_type = element_type(first_elem);
  reject_mixed_unresolved_call(unresolved_call, first_type);
  // A name with no variable binding may be a function
  if (first_type.is_empty())
    return function_element_type(converter_, first_elem, first_type);
  return first_type;
}
