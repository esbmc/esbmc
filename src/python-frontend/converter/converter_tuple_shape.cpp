#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <util/irep/migrate.h>
#include <util/irep/std_types.h>
#include <util/lang/c_types.h>
#include <algorithm>

// The struct of a tuple that is stored in an attribute has to be known when the
// class is built, before the methods that compute the tuple are converted.

/// The longest `(x, ...) * n` whose elements are spelled out.
static constexpr int max_repeated_shape = 64;

static std::string kind_of(const nlohmann::json &node)
{
  return node.is_object() ? node.value("_type", "") : "";
}

/// Adds to @p values what the function with the body @p node returns. A bare
/// `return` and a `yield` add a node that is no tuple.
static void add_returned_values(
  const nlohmann::json &node,
  std::vector<const nlohmann::json *> &values)
{
  const std::string kind = kind_of(node);
  if (kind == "FunctionDef" || kind == "ClassDef" || kind == "Lambda")
    return;
  if (kind == "Return")
    values.push_back(&node["value"]);
  if (kind == "Yield" || kind == "YieldFrom")
    values.push_back(&node);
  for (const nlohmann::json &child : node)
    if (child.is_structured())
      add_returned_values(child, values);
}

/// The int, float or bool type called @p name, or typet().
static typet number_type(const std::string &name)
{
  if (name == "int")
    return long_long_int_type();
  if (name == "float")
    return double_type();
  return name == "bool" ? bool_type() : typet();
}

/// The annotation of the variable @p name in the statements below @p node, or
/// null.
static nlohmann::json
local_annotation(const nlohmann::json &node, const std::string &name)
{
  if (kind_of(node) == "AnnAssign" && json_utils::is_name(node["target"], name))
    return node["annotation"];
  for (const nlohmann::json &child : node)
    if (child.is_structured())
      if (
        nlohmann::json found = local_annotation(child, name); !found.is_null())
        return found;
  return nlohmann::json();
}

static bool is_python_number(const typet &type)
{
  return type == long_long_int_type() || type == double_type() ||
         type == bool_type();
}

typet python_converter::common_element_type(
  const std::vector<const nlohmann::json *> &elts,
  const param_annotationst &params,
  const nlohmann::json &method)
{
  const typet first = tuple_element_type(*elts.front(), params, method);
  const bool same =
    std::all_of(elts.begin(), elts.end(), [&](const nlohmann::json *elt) {
      return tuple_element_type(*elt, params, method) == first;
    });
  return same && is_python_number(first) ? first : typet();
}

typet python_converter::unary_element_type(
  const nlohmann::json &elt,
  const param_annotationst &params,
  const nlohmann::json &method)
{
  const std::string op = kind_of(elt["op"]);
  if (op == "Not")
    return bool_type();
  const typet operand = tuple_element_type(elt["operand"], params, method);
  if (operand == long_long_int_type())
    return operand;
  return op != "Invert" && operand == double_type() ? operand : typet();
}

typet python_converter::called_element_type(
  const nlohmann::json &call,
  const param_annotationst &params,
  const nlohmann::json &method)
{
  if (!json_utils::is_named_call(call))
    return typet();
  const std::string name = call["func"]["id"].get<std::string>();
  const nlohmann::json &body = (*ast_json)["body"];
  const nlohmann::json function = json_utils::try_find_function(body, name);
  if (!function.empty())
  {
    const nlohmann::json returns = function.value("returns", nlohmann::json());
    return kind_of(returns) == "Name" ? number_type(returns["id"]) : typet();
  }
  if (json_utils::count_name_bindings(*ast_json, name) != 0)
    return typet();
  if (name == "abs" && call["args"].size() == 1)
  {
    const typet operand = tuple_element_type(call["args"][0], params, method);
    return operand == bool_type() || !is_python_number(operand) ? typet()
                                                                : operand;
  }
  if (name == "len" || name == "ord")
    return long_long_int_type();
  return name == "isinstance" ? bool_type() : number_type(name);
}

typet python_converter::local_element_type(
  const nlohmann::json &name,
  const param_annotationst &params,
  const nlohmann::json &method)
{
  if (!method.is_object() || !method.contains("body"))
    return typet();
  const std::string id = name["id"].get<std::string>();
  std::vector<const nlohmann::json *> values;
  json_utils::collect_plain_assigned_values(
    method["body"], id, values, /*stop_at_nested_scopes=*/true);
  // Only an earlier line, so that names bound to each other do not recurse.
  if (
    values.size() != 1 || json_utils::count_name_bindings(method, id) != 1 ||
    values[0]->value("lineno", 0) >= name.value("lineno", 0))
    return typet();
  const typet type = tuple_element_type(*values[0], params, method);
  if (!is_python_number(type))
    return typet();
  const nlohmann::json annotation = local_annotation(method["body"], id);
  if (annotation.is_null())
    return type;
  // `x: float = 5` declares a float, whatever type the literal has.
  const typet declared =
    kind_of(annotation) == "Name" ? number_type(annotation["id"]) : typet();
  const bool widens = declared == double_type() && type == long_long_int_type();
  return declared == type || widens ? declared : typet();
}

typet python_converter::self_element_type(const nlohmann::json &attribute)
{
  const std::string name = attribute["attr"].get<std::string>();
  const nlohmann::json cls =
    json_utils::find_class((*ast_json)["body"], current_class_name_);
  if (
    !json_utils::is_name(attribute["value"], "self") || cls.is_null() ||
    json_utils::count_attr_stores(*ast_json, name, false) != 1)
    return typet();
  const nlohmann::json annotation = json_utils::find_attr_annotation(cls, name);
  return kind_of(annotation) == "Name" ? number_type(annotation["id"])
                                       : typet();
}

typet python_converter::computed_element_type(
  const nlohmann::json &elt,
  const param_annotationst &params,
  const nlohmann::json &method)
{
  const std::string kind = kind_of(elt);
  if (kind == "UnaryOp")
    return unary_element_type(elt, params, method);
  if (kind == "Call")
    return called_element_type(elt, params, method);
  if (kind == "Attribute")
    return self_element_type(elt);
  if (kind == "Tuple")
    return infer_tuple_struct_from_value(elt, params, method);
  if (kind == "IfExp")
    return common_element_type({&elt["body"], &elt["orelse"]}, params, method);
  if (kind != "Compare" && kind != "BoolOp")
    return typet();

  std::vector<const nlohmann::json *> operands;
  if (kind == "Compare")
    operands.push_back(&elt["left"]);
  for (const auto &operand : elt[kind == "Compare" ? "comparators" : "values"])
    operands.push_back(&operand);
  // Objects may compare to anything.
  const typet operand = common_element_type(operands, params, method);
  return kind == "Compare" && is_python_number(operand) ? bool_type() : operand;
}

typet python_converter::common_tuple_shape(
  const std::vector<const nlohmann::json *> &values,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  typet common = empty_typet();
  for (const nlohmann::json *value : values)
  {
    const typet shape = tuple_value_shape(*value, method, params);
    if (!tuple_handler_->is_tuple_type(shape))
      return empty_typet();
    if (value != values.front() && shape != common)
      return empty_typet();
    common = shape;
  }
  return common;
}

typet python_converter::annotated_tuple_shape(
  const nlohmann::json &annotation,
  const nlohmann::json &node)
{
  // `tuple[int, ...]` has no fixed number of elements.
  const std::string kind = kind_of(annotation);
  if (
    (kind != "Subscript" && kind != "Name") ||
    annotation.dump().find("Ellipsis") != std::string::npos)
    return empty_typet();
  const typet type = get_type_from_annotation(annotation, node);
  return tuple_handler_->is_tuple_type(type) ? type : empty_typet();
}

typet python_converter::held_tuple_shape(
  const nlohmann::json &container,
  const param_annotationst &params)
{
  const auto param = params.find(
    kind_of(container) == "Name" ? container.value("id", "") : std::string());
  if (param == params.end() || kind_of(param->second) != "Subscript")
    return empty_typet();
  const std::string type = param->second["value"].value("id", "");
  const nlohmann::json &held = param->second["slice"];
  if (type == "list" || type == "List")
    return annotated_tuple_shape(held, container);
  const bool is_dict = type == "dict" || type == "Dict";
  return is_dict && held.contains("elts") && held["elts"].size() == 2
           ? annotated_tuple_shape(held["elts"][1], container)
           : empty_typet();
}

typet python_converter::returned_tuple_shape(const nlohmann::json &function)
{
  if (function.is_null())
    return empty_typet();
  const typet declared = annotated_tuple_shape(
    function.value("returns", nlohmann::json()), function);
  if (tuple_handler_->is_tuple_type(declared))
    return declared;

  param_annotationst params;
  for (const auto &arg : function["args"]["args"])
    if (!arg.value("annotation", nlohmann::json()).is_null())
      params[arg["arg"].get<std::string>()] = arg["annotation"];
  std::vector<const nlohmann::json *> values;
  add_returned_values(function["body"], values);
  typet common = empty_typet();
  for (const nlohmann::json *value : values)
  {
    const typet shape = infer_tuple_struct_from_value(*value, params);
    if (value != values.front() && shape != common)
      return empty_typet();
    common = shape;
  }
  return common;
}

typet python_converter::called_tuple_shape(
  const nlohmann::json &call,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  const nlohmann::json &func = call["func"];
  if (kind_of(func) == "Name")
    return returned_tuple_shape(
      json_utils::try_find_function(
        (*ast_json)["body"], func["id"].get<std::string>()));
  if (kind_of(func) != "Attribute")
    return empty_typet();

  const std::string name = func["attr"].get<std::string>();
  if (json_utils::is_name(func["value"], "self"))
  {
    const nlohmann::json cls =
      json_utils::find_class((*ast_json)["body"], current_class_name_);
    return cls.is_null() ? empty_typet()
                         : returned_tuple_shape(
                             json_utils::try_find_function(cls["body"], name));
  }
  if (name != "get")
    return empty_typet();
  const typet held = held_tuple_shape(func["value"], params);
  return tuple_handler_->is_tuple_type(held) || call["args"].size() != 2
           ? held
           : tuple_value_shape(call["args"][1], method, params);
}

typet python_converter::attribute_tuple_shape(
  const nlohmann::json &attribute,
  const param_annotationst &params)
{
  const auto param = params.find(attribute["value"].value("id", ""));
  const symbolt *cls =
    param == params.end()
      ? nullptr
      : symbol_table_.find_symbol("tag-" + param->second.value("id", ""));
  if (!cls || !cls->get_type().is_struct())
    return empty_typet();
  const struct_typet &type = to_struct_type(cls->get_type());
  const std::string name = attribute["attr"].get<std::string>();
  const typet held =
    type.has_component(name) ? type.get_component(name).type() : empty_typet();
  return tuple_handler_->is_tuple_type(held) ? held : empty_typet();
}

typet python_converter::computed_tuple_shape(
  const nlohmann::json &binop,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  const typet left = tuple_value_shape(binop["left"], method, params);
  if (!tuple_handler_->is_tuple_type(left))
    return empty_typet();
  std::vector<typet> elements;
  const auto append = [&elements](const typet &shape) {
    for (const auto &component : to_struct_type(shape).components())
      elements.push_back(component.type());
  };

  const nlohmann::json &right = binop["right"];
  if (kind_of(binop["op"]) == "Mult")
  {
    const nlohmann::json times = right.value("value", nlohmann::json());
    if (!times.is_number_integer() || times > max_repeated_shape)
      return empty_typet();
    for (long long i = 0; i < times.get<long long>(); ++i)
      append(left);
  }
  else
  {
    const typet shape = tuple_value_shape(right, method, params);
    if (kind_of(binop["op"]) != "Add" || !tuple_handler_->is_tuple_type(shape))
      return empty_typet();
    append(left);
    append(shape);
  }
  return tuple_handler_->create_tuple_struct_type(elements);
}

typet python_converter::sliced_tuple_shape(
  const nlohmann::json &subscript,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  const typet whole = tuple_value_shape(subscript["value"], method, params);
  if (!tuple_handler_->is_tuple_type(whole))
    return empty_typet();
  const auto &components = to_struct_type(whole).components();
  const nlohmann::json &slice = subscript["slice"];
  const long long size = components.size();
  const auto step = python_frontend::literal_slice_step(slice);
  if (!step)
    return empty_typet();
  const auto lower =
    python_frontend::literal_slice_bound(slice, "lower", size, *step);
  const auto upper =
    python_frontend::literal_slice_bound(slice, "upper", size, *step);
  if (!lower || !upper)
    return empty_typet();

  std::vector<typet> elements;
  for (long long i = *lower; *step > 0 ? i < *upper : i > *upper; i += *step)
    elements.push_back(components[i].type());
  return tuple_handler_->create_tuple_struct_type(elements);
}

typet python_converter::local_tuple_shape(
  const nlohmann::json &name,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  const std::string id = name["id"].get<std::string>();
  std::vector<const nlohmann::json *> values;
  json_utils::collect_plain_assigned_values(
    method["body"], id, values, /*stop_at_nested_scopes=*/true);
  // Only an earlier line, so that names bound to each other do not recurse.
  return values.size() == 1 &&
             json_utils::count_name_bindings(method, id) == 1 &&
             values[0]->value("lineno", 0) < name.value("lineno", 0)
           ? tuple_value_shape(*values[0], method, params)
           : empty_typet();
}

typet python_converter::stored_tuple_type(
  const nlohmann::json &value,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  const typet shape = shared_tuple_struct(value, method, params);
  return tuple_handler_->is_tuple_type(shape) ? shape : any_type();
}

typet python_converter::tuple_value_shape(
  const nlohmann::json &value,
  const nlohmann::json &method,
  const param_annotationst &params)
{
  const std::string kind = kind_of(value);
  if (kind == "IfExp")
    return common_tuple_shape(
      {&value["body"], &value["orelse"]}, method, params);
  if (kind == "BinOp")
    return computed_tuple_shape(value, method, params);
  if (kind == "Call")
    return called_tuple_shape(value, method, params);
  if (kind == "Attribute")
    return attribute_tuple_shape(value, params);
  if (kind == "Subscript")
    return kind_of(value["slice"]) == "Slice"
             ? sliced_tuple_shape(value, method, params)
             : held_tuple_shape(value["value"], params);
  if (kind != "Name")
    return infer_tuple_struct_from_value(value, params, method);

  const std::string name = value["id"].get<std::string>();
  // A parameter, as annotated or as the annotator writes from the call sites.
  const auto param = params.find(name);
  if (param != params.end())
    return annotated_tuple_shape(param->second, value);
  const typet local = local_tuple_shape(value, method, params);
  if (tuple_handler_->is_tuple_type(local))
    return local;
  // A module constant: no other scope binds the name either.
  const nlohmann::json *constant = json_utils::top_level_value(*ast_json, name);
  return constant && json_utils::count_name_bindings(*ast_json, name) == 1
           ? infer_tuple_struct_from_value(*constant, {})
           : empty_typet();
}
