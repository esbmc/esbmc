#include <python-frontend/function_call/expr.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>

#include <algorithm>
#include <cctype>
#include <functional>
#include <set>

/// \p expr as an addressable value: a call producing an optional is stored in a
/// temporary first.
exprt python_converter::materialize_optional(
  const exprt &expr,
  const nlohmann::json &element)
{
  // A member can only be taken of an addressable value. When the optional is
  // produced by a call used directly in a comparison -- e.g. f(...) == 2 --
  // the operand is the call itself (a code_function_callt statement, or a
  // side-effect call expression), and member_exprt(<call>, "value") is
  // malformed: it aborts during goto migration (member2t requires a
  // struct/union/complex source). Materialise the call result into a
  // temporary first, mirroring the already-working assigned path
  // (r = f(...); r.value == 2). See #4807.
  exprt base = expr;
  if (base.is_code() && base.is_function_call())
    base = to_value_expr(base, name_space());

  if (base.id() == "sideeffect")
  {
    symbolt &tmp =
      create_tmp_symbol(element, "$optional_tmp$", base.type(), exprt());
    code_declt decl(symbol_expr(tmp));
    decl.location() = base.location();
    add_instruction(decl);

    code_assignt assign(symbol_expr(tmp), base);
    assign.location() = base.location();
    add_instruction(assign);
    base = symbol_expr(tmp);
  }
  return base;
}

exprt python_converter::unwrap_optional_if_needed(
  const exprt &expr,
  const nlohmann::json &element)
{
  if (!type_utils::is_optional_struct(expr.type()))
    return expr;

  // Extract the value field. V.3: IREP2 member access (round-trip).
  expr2tc b2;
  migrate_expr(materialize_optional(expr, element), b2);
  // build_optional_type pads the payload; other tuples stay unpadded.
  return tuple_handler_->strip_padding(migrate_expr_back(member2tc(
    migrate_type(to_struct_type(expr.type()).get_component("value").type()),
    b2,
    "value")));
}

exprt python_converter::optional_tuple_payload(
  const exprt &value,
  const nlohmann::json &element,
  const std::string &message)
{
  if (!type_utils::is_optional_struct(value.type()))
    return value;
  const typet &payload =
    to_struct_type(value.type()).get_component("value").type();
  if (!tuple_handler_->is_tuple_type(ns.follow(payload)))
    return value;
  const exprt optional = materialize_optional(value, element);
  emit_guarded_raise(
    member_exprt(optional, "is_none", bool_type()),
    "TypeError",
    message,
    get_location_from_decl(element));
  return unwrap_optional_if_needed(optional, element);
}

exprt python_converter::wrap_in_optional(
  const exprt &value,
  const typet &optional_type)
{
  assert(optional_type.is_struct());
  const struct_typet &struct_type = to_struct_type(optional_type);
  // A `x if c else None` ternary is already an optional.
  if (
    value.type().is_struct() &&
    struct_name_of(value.type()) == struct_name_of(struct_type))
    return value;
  const bool is_none = type_utils::is_none_type(value.type());

  // V.3: build the optional value { is_none, value } in IREP2, back-migrating
  // once. Both members are already-built value exprs (a bool literal and either
  // the wrapped value or a zero of the field type), so a constant_struct2t over
  // the migrated operands round-trips exactly through migrate. Re-attach the
  // full struct type: the seam drops the components' `access`
  // (build_optional_type), which is part of the type's identity.
  std::vector<expr2tc> members;
  for (const auto &component : struct_type.components())
  {
    expr2tc member;
    if (component.get_name() == "is_none")
      member = is_none ? gen_true_expr() : gen_false_expr();
    else if (component.get_name() == "value" && !is_none)
      // A call converts as a statement, which goto conversion does not hoist
      // out of a struct: store the value it returns (#12776).
      migrate_expr(to_value_expr(value, ns), member);
    else
      // Follow a class payload's symbol type: gen_zero has no zero for the
      // symbol itself, and a nil payload crashes symex (#12356).
      migrate_expr(gen_zero(ns.follow(component.type())), member);
    members.push_back(std::move(member));
  }

  exprt optional_value =
    migrate_expr_back(constant_struct2tc(migrate_type(struct_type), members));
  optional_value.type() = struct_type;
  return optional_value;
}

exprt python_converter::wrap_stored_if_optional(
  const exprt &value,
  const typet &type)
{
  if (!type_utils::is_optional_struct(type) || value.is_code())
    return value;
  // None and a scalar read are wrapped too: retyping the variable to either
  // one drops the None flag on the other path (#8248).
  if (type_utils::is_none_type(value.type()))
    return wrap_in_optional(value, type);
  const typet &value_type = to_struct_type(type).get_component("value").type();
  // A dict stored into its Optional<dict> is wrapped as a scalar is (#9081).
  // migrate_type drops the layout "alignment" attribute that only one of the
  // two types may carry, so the comparison does not depend on it.
  if (
    migrate_type(ns.follow(value.type())) ==
    migrate_type(ns.follow(value_type)))
    return wrap_in_optional(value, type);
  if (!type_utils::is_optional_scalar(value.type()))
    return value;
  return wrap_in_optional(typecast_exprt(value, value_type), type);
}

// Extract non-None type from union
std::string
python_converter::extract_non_none_type(const nlohmann::json &annotation_node)
{
  std::function<std::string(const nlohmann::json &)> extract_type =
    [&](const nlohmann::json &node) -> std::string {
    if (
      node.contains("_type") && node["_type"] == "Constant" &&
      node.contains("value") && node["value"].is_null() &&
      !node.contains("_bigint"))
      return ""; // This is None (a tagged bignum is not None — issue #4642)

    if (node.contains("id"))
      return node["id"].get<std::string>();

    // Handle Subscript nodes (such as Literal["bar"] or Sequence[str])
    if (node.contains("_type") && node["_type"] == "Subscript")
    {
      if (node.contains("value") && node["value"].is_object())
      {
        const auto &value_node = node["value"];
        // Handle Name nodes (e.g., List[int], Literal["bar"])
        if (value_node.contains("id"))
        {
          std::string subscript_type = value_node["id"].get<std::string>();
          if (subscript_type == "Literal")
            return "__LITERAL__"; // Special marker for Literal types
          // For Sequence[str], List[int], etc., return "list" as the concrete
          // type
          if (subscript_type == "Sequence" || subscript_type == "List")
            return "list";
          // For other generic types, return the base type
          return subscript_type;
        }
        // Handle Attribute nodes (e.g., re.Match[str], typing.Optional[int])
        if (
          value_node.contains("_type") && value_node["_type"] == "Attribute" &&
          value_node.contains("attr"))
        {
          // Return special marker for external module types that should be
          // treated as opaque/any type (e.g., re.Match, typing.Pattern, etc.)
          return "__EXTERNAL_TYPE__";
        }
      }
      return ""; // Other subscript types
    }

    // Handle standalone Attribute nodes (e.g., module.Type without subscript)
    if (
      node.contains("_type") && node["_type"] == "Attribute" &&
      node.contains("attr"))
    {
      return "__EXTERNAL_TYPE__";
    }

    // Recursively handle nested BinOp (e.g., bool | str in bool | str | None)
    if (node.contains("_type") && node["_type"] == "BinOp")
    {
      if (node.contains("left"))
      {
        std::string left_type = extract_type(node["left"]);
        if (!left_type.empty())
          return left_type;
      }
      if (node.contains("right"))
        return extract_type(node["right"]);
    }

    return "";
  };

  // Guard: ensure annotation_node has left and right before accessing
  if (!annotation_node.contains("left") || !annotation_node.contains("right"))
    return "";

  const auto &left = annotation_node["left"];
  const auto &right = annotation_node["right"];

  // Extract the first non-None type
  std::string inner_type = extract_type(left);
  if (inner_type.empty())
    inner_type = extract_type(right);

  return inner_type;
}

/// `Callable[[A, B], R]` as `R (*)(A, B)`, which parses as
/// Subscript(slice=Tuple([List([A, B]), R])). Carrying the signature lets a
/// call through the value recover the return type; a bare `Callable`, or one
/// whose signature is not spelled, keeps the generic function pointer, whose
/// empty return type leaves every call through it nondet.
typet python_converter::get_callable_type(
  const nlohmann::json &annotation,
  const nlohmann::json &stmt)
{
  code_typet fn_type;
  const nlohmann::json &slice = annotation["slice"];
  if (
    slice.is_object() && slice.value("_type", "") == "Tuple" &&
    slice.contains("elts") && slice["elts"].size() == 2 &&
    slice["elts"][0].value("_type", "") == "List")
  {
    for (const auto &arg : slice["elts"][0]["elts"])
    {
      // A str parameter is a char pointer, as a def's own is (#12998).
      const typet type = get_type_from_annotation(arg, stmt);
      fn_type.arguments().emplace_back(
        type.is_array() ? gen_pointer_type(type.subtype()) : type);
    }
    fn_type.return_type() = get_type_from_annotation(slice["elts"][1], stmt);
  }

  return fn_type.return_type().is_nil()
           ? type_handler_.get_typet(std::string("Callable"))
           : gen_pointer_type(fn_type);
}

namespace
{
/// Whether a union names both a scalar and a container member. Such a union has
/// no single representative type here; a class or unrecognised member name
/// counts as neither, leaving those unions as they were.
bool mixes_scalar_and_container(const std::set<std::string> &names)
{
  static const std::set<std::string> scalars = {
    "int", "float", "bool", "str", "complex"};
  // Only containers whose arguments --strict-types can match by annotation.
  static const std::set<std::string> containers = {
    "list", "List", "dict", "Dict", "tuple", "Tuple"};

  bool has_scalar = false;
  bool has_container = false;
  for (const std::string &name : names)
  {
    has_scalar = has_scalar || scalars.contains(name);
    has_container = has_container || containers.contains(name);
  }
  return has_scalar && has_container;
}

bool is_literal_subscript(const nlohmann::json &node)
{
  return node.contains("_type") && node["_type"] == "Subscript" &&
         node.contains("value") && node["value"].is_object() &&
         node["value"].contains("id") && node["value"]["id"] == "Literal";
}

/// The name a single union member contributes, or "" when it names no type.
/// `re.Match[str]` contributes "Match" and `List[int]` contributes "List", so
/// members differing only in their parameters count once.
std::string union_member_name(const nlohmann::json &node)
{
  if (node.contains("id"))
    return node["id"].get<std::string>();

  const std::string node_type = node.value("_type", "");

  if (node_type == "Attribute" && node.contains("attr"))
    return node["attr"].get<std::string>();

  if (
    node_type == "Subscript" && node.contains("value") &&
    node["value"].is_object())
    return union_member_name(node["value"]);

  return "";
}

bool is_none_annotation(const nlohmann::json &node)
{
  return node.contains("_type") && node["_type"] == "Constant" &&
         node.contains("value") && node["value"].is_null();
}

/// Names every member of a (possibly chained) union. `|` is left-associative,
/// so `A | B | C` nests as BinOp(BinOp(A, B), C).
void collect_union_member_names(
  const nlohmann::json &node,
  std::set<std::string> &names,
  bool &contains_none)
{
  if (!node.is_object())
    return;

  if (is_none_annotation(node))
  {
    contains_none = true;
    return;
  }

  std::string name = union_member_name(node);
  if (!name.empty())
    names.insert(name);

  if (node.value("_type", "") == "BinOp")
  {
    if (node.contains("left"))
      collect_union_member_names(node["left"], names, contains_none);
    if (node.contains("right"))
      collect_union_member_names(node["right"], names, contains_none);
  }
}
} // namespace

/// The single member a union narrows to, once it is known that its members
/// share a representation. `T | None` over a primitive T is an Optional<T>;
/// everything else is a pointer, which is how None is spelled for it.
typet python_converter::narrow_union_to_member(const std::string &member_name)
{
  typet base_type = type_handler_.get_typet(member_name);

  if (type_utils::is_optional_scalar(base_type))
    return type_handler_.build_optional_type(base_type);

  // List types are already pointers.
  if (type_handler::is_list_type(base_type))
    return base_type;

  return gen_pointer_type(base_type);
}

/// A PEP 604 (`int | list[int]`) union annotation. This frontend is
/// monomorphic, so a union mixing a scalar with a container has no
/// representative type: narrowing `int | list[int]` to its leftmost member
/// typed the parameter `Optional[int]`, which no list matched (#7876).
typet python_converter::get_union_type_from_annotation(
  const nlohmann::json &annotation_node,
  const nlohmann::json &element)
{
  std::string inner_type = extract_non_none_type(annotation_node);

  if (inner_type == "__LITERAL__")
  {
    const auto &left = annotation_node["left"];
    const auto &right = annotation_node["right"];
    return get_type_from_annotation(
      is_literal_subscript(left) ? left : right, element);
  }

  // An external module type (e.g. re.Match[str] | None) stays opaque.
  if (inner_type == "__EXTERNAL_TYPE__" || inner_type.empty())
    return any_type();

  std::set<std::string> type_names;
  bool contains_none = false;
  collect_union_member_names(annotation_node, type_names, contains_none);

  // Several named types plus None: an untyped pointer, as before. It must not
  // become opaque, where a 0 or False argument would read as None.
  if (type_names.size() > 1 && contains_none)
    return gen_pointer_type(char_type());

  // A scalar alongside a list, dict or tuple has no common representation, so
  // neither the Optional wrapper nor the leftmost member describes the
  // parameter. Stay opaque instead (#7876).
  if (mixes_scalar_and_container(type_names))
    return any_type();

  return narrow_union_to_member(inner_type);
}

/// Optional[C[...]] for a subscripted container C: a list or set is already
/// a pointer, so NULL represents None; a tuple or dict is a struct value with
/// no NULL to spare, so it gets the Optional<T> struct a scalar does (#8017).
/// Empty for any other C.
typet python_converter::optional_container_type(const nlohmann::json &slice)
{
  if (slice.value("_type", "") != "Subscript")
    return typet();
  const std::string container = slice["value"].value("id", "");
  if (
    container == "List" || container == "list" || container == "Set" ||
    container == "set")
    return type_handler_.get_list_type();
  if (
    container == "Tuple" || container == "tuple" || container == "Dict" ||
    container == "dict")
    return type_handler_.build_optional_type(
      get_type_from_annotation(slice, slice));
  return typet();
}

typet python_converter::get_optional_type(const nlohmann::json &slice)
{
  std::string inner_type;

  // Optional[List]: slice is a Name node
  if (slice.contains("id"))
    inner_type = slice["id"].get<std::string>();
  // Optional["List"]: forward reference string; slice is a Constant node
  else if (
    slice.contains("_type") && slice["_type"] == "Constant" &&
    slice.contains("value") && slice["value"].is_string())
    inner_type = slice["value"].get<std::string>();

  if (!inner_type.empty())
  {
    // If inner_type is a user-defined class, return its struct symbol type
    // rather than a built-in type (e.g., avoid mapping "List" to PyListObj).
    const typet base_type = json_utils::is_class(inner_type, *ast_json)
                              ? typet(symbol_typet("tag-" + inner_type))
                              : type_handler_.get_typet(inner_type);
    // A number or bool has no NULL to spare for None: it gets the Optional<T>
    // struct `T | None` does, not a T* holding the value (#8016).
    if (type_utils::is_optional_scalar(base_type))
      return type_handler_.build_optional_type(base_type);
    // A list is already a reference, NULL for None, as in Optional[List[T]].
    if (type_handler::is_list_type(base_type))
      return base_type;
    return gen_pointer_type(base_type);
  }

  return optional_container_type(slice);
}

/// A set is held as a list, so set[T] and FrozenSet[T] take the list type.
static bool names_list_annotation(const std::string &name)
{
  static const std::set<std::string> names = {
    "list", "List", "Sequence", "set", "Set", "frozenset", "FrozenSet"};
  return names.contains(name);
}

/// The type an annotation spelling class \p name stands for. A class of a
/// module with no model has no type of its own, so the value is opaque.
typet python_converter::named_annotation_type(
  const nlohmann::json &annotation_node,
  const std::string &name,
  size_t type_size)
{
  if (annotation_node.value("unmodelled_class", false))
    return any_type();
  return type_handler_.get_typet(name, type_size);
}

typet python_converter::dict_annotation_value_type(
  const nlohmann::json &annotation)
{
  if (
    !annotation.is_object() || annotation.value("_type", "") != "Subscript" ||
    !annotation["slice"].contains("elts") ||
    annotation["slice"]["elts"].size() != 2)
    return typet();
  return get_type_from_annotation(annotation["slice"]["elts"][1], annotation);
}

typet python_converter::get_type_from_annotation(
  const nlohmann::json &annotation_node,
  const nlohmann::json &element)
{
  // Be defensive: not all annotation nodes are guaranteed to have the same
  // structure. In particular, forward references or tool-generated annotations
  // may appear as plain strings or objects without a "_type" field. On some
  // platforms (e.g., macOS debug builds) accessing a missing key via
  // operator[] triggers an assertion inside nlohmann::json, so we must guard
  // all such uses.
  if (!annotation_node.is_object())
  {
    // String-like forward reference, e.g. "CoordinateData | None"
    if (annotation_node.is_string())
    {
      std::string type_string = annotation_node.get<std::string>();
      type_string = type_utils::remove_quotes(type_string);
      return type_handler_.get_typet(type_string);
    }

    // Unknown/unsupported shape – fall back to empty type (no assertion
    // should be emitted for this annotation).
    return empty_typet();
  }

  if (!annotation_node.contains("_type"))
  {
    // Minimal object with direct "id" field, e.g. {"id": "int"}
    if (annotation_node.contains("id"))
    {
      std::string type_id = annotation_node["id"].get<std::string>();
      if (type_id == "NoneType")
        return any_type();

      // User-defined class named "dict"/"Dict" takes precedence over built-in
      if (
        (type_id == "dict" || type_id == "Dict") &&
        (!json_utils::is_class(type_id, *ast_json)))
        return dict_handler_->get_dict_struct_type();

      // User-defined class named "list"/"List" takes precedence over built-in
      if (
        (type_id == "list" || type_id == "List") &&
        (!json_utils::is_class(type_id, *ast_json)))
        return type_handler_.get_list_type();

      return type_handler_.get_typet(type_id);
    }

    // Nothing recognizable – treat as empty/unknown
    return empty_typet();
  }

  if (annotation_node["_type"] == "Subscript")
  {
    // Helper to safely get id from value node
    auto get_value_id = [&] -> std::string {
      if (
        annotation_node.contains("value") &&
        annotation_node["value"].is_object() &&
        annotation_node["value"].contains("id"))
      {
        return annotation_node["value"]["id"].get<std::string>();
      }
      return "";
    };

    std::string value_id = get_value_id();

    if (names_list_annotation(value_id))
      return type_handler_.get_list_type();

    if (value_id == "dict" || value_id == "Dict")
      return dict_handler_->get_dict_struct_type();

    if (value_id == "tuple" || value_id == "Tuple")
      return tuple_handler_->get_tuple_type_from_annotation(annotation_node);

    // Handle Literal[T]: extract the type from the literal value
    if (value_id == "Literal")
    {
      // Infer type from a literal constant value
      auto infer_literal_type = [](const nlohmann::json &value) -> typet {
        if (value.is_string())
          return gen_pointer_type(char_type());
        else if (value.is_number_integer())
          return long_long_int_type();
        else if (value.is_boolean())
          return bool_type();
        else if (value.is_number_float())
          return double_type();
        else if (value.is_null())
          return none_type();

        return empty_typet(); // Unsupported type
      };

      // Resolve a slice element to a constant value
      auto resolve_to_constant =
        [this](const nlohmann::json &elem) -> nlohmann::json {
        // Guard: ensure elem is an object with _type
        if (!elem.is_object() || !elem.contains("_type"))
          return nlohmann::json();

        // Direct constant
        if (elem["_type"] == "Constant" && elem.contains("value"))
          return elem["value"];
        // Variable reference: resolve it
        if (elem["_type"] == "Name" && elem.contains("id"))
        {
          std::string var_name = elem["id"].get<std::string>();
          nlohmann::json var_decl =
            json_utils::find_var_decl(var_name, "", *ast_json);
          if (
            !var_decl.empty() && var_decl.contains("value") &&
            var_decl["value"].is_object() &&
            var_decl["value"].contains("_type") &&
            var_decl["value"]["_type"] == "Constant" &&
            var_decl["value"].contains("value"))
          {
            return var_decl["value"]["value"];
          }
        }
        return nlohmann::json(); // Could not resolve
      };

      // Track type flags from a resolved type
      auto update_type_flags = [](
                                 const typet &type,
                                 TypeFlags &flags,
                                 bool &has_string,
                                 bool &has_none) {
        const type2tc kind = type_utils::scalar_kind(type);
        if (type == gen_pointer_type(char_type()))
          has_string = true;
        else if (kind == double_type2())
          flags.has_float = true;
        else if (kind == long_long_int_type2())
          flags.has_int = true;
        else if (is_bool_type(kind))
          flags.has_bool = true;
        else if (type_utils::is_none_type(type))
          has_none = true;
        else if (type == pointer_type())
        {
          // Mixed type: mark as having both string and numeric
          has_string = true;
          flags.has_int = true;
        }
      };

      if (annotation_node.contains("slice"))
      {
        const auto &slice = annotation_node["slice"];

        // Guard: ensure slice is an object with _type
        if (!slice.is_object() || !slice.contains("_type"))
          return empty_typet();

        // Helper to safely check if node is a Literal subscript
        auto is_literal_subscript_node =
          [](const nlohmann::json &node) -> bool {
          return node.is_object() && node.contains("_type") &&
                 node["_type"] == "Subscript" && node.contains("value") &&
                 node["value"].is_object() && node["value"].contains("id") &&
                 node["value"]["id"] == "Literal";
        };

        // Handle nested Literal (e.g., Literal[Literal["foo"]])
        if (is_literal_subscript_node(slice))
        {
          return get_type_from_annotation(slice, element);
        }
        // Handle Literal with single value (e.g., Literal["foo"] or
        // Literal[NAME])
        if (slice["_type"] == "Constant" && slice.contains("value"))
        {
          // Bignum literal annotation: tagged Constants carry a null value
          // (issue #4642). The literal is still an int — do not let
          // infer_literal_type misclassify it as None.
          if (slice.contains("_bigint"))
            return long_long_int_type();
          typet result = infer_literal_type(slice["value"]);
          if (!result.is_empty())
            return result;
        }
        else if (slice["_type"] == "Name")
        {
          nlohmann::json resolved_value = resolve_to_constant(slice);
          if (!resolved_value.is_null())
          {
            typet result = infer_literal_type(resolved_value);
            if (!result.is_empty())
              return result;
          }
          if (slice.contains("id"))
          {
            throw std::runtime_error(
              "Literal annotation references variable '" +
              slice["id"].get<std::string>() +
              "' which could not be resolved to a constant value.");
          }
          throw std::runtime_error(
            "Literal annotation references variable which could not be "
            "resolved to a constant value.");
        }
        // Handle Literal with multiple values
        else if (slice["_type"] == "Tuple" && slice.contains("elts"))
        {
          const auto &elts = slice["elts"];
          if (elts.empty())
            throw std::runtime_error("Empty Literal tuple is not supported.");

          TypeFlags type_flags;
          bool has_string = false;
          bool has_none = false;

          for (size_t i = 0; i < elts.size(); ++i)
          {
            const auto &elem = elts[i];
            // Handle nested Literal in tuple
            if (is_literal_subscript_node(elem))
            {
              typet nested_type = get_type_from_annotation(elem, element);
              update_type_flags(nested_type, type_flags, has_string, has_none);
              continue;
            }
            // Try to resolve element to constant
            nlohmann::json resolved_value = resolve_to_constant(elem);
            if (resolved_value.is_null())
            {
              std::string error_msg =
                "Literal tuple element at index " + std::to_string(i);
              if (
                elem.is_object() && elem.contains("_type") &&
                elem["_type"] == "Name" && elem.contains("id"))
                error_msg +=
                  " references variable '" + elem["id"].get<std::string>() +
                  "' which could not be resolved to a constant value.";
              else
                error_msg += " is not a constant value.";
              throw std::runtime_error(error_msg);
            }
            typet elem_type = infer_literal_type(resolved_value);
            if (elem_type.is_empty())
            {
              throw std::runtime_error(
                "Unsupported literal type at index " + std::to_string(i) +
                " in Literal tuple.");
            }
            update_type_flags(elem_type, type_flags, has_string, has_none);
          }
          // Determine the widest type: string > float > int > bool > None
          if (has_string)
          {
            if (
              type_flags.has_float || type_flags.has_int || type_flags.has_bool)
              return pointer_type(); // Mixed string and numeric
            return gen_pointer_type(char_type());
          }
          if (type_flags.has_float)
            return double_type();
          if (type_flags.has_int)
            return long_long_int_type();
          if (type_flags.has_bool)
            return bool_type();
          if (has_none)
            return none_type();
          throw std::runtime_error(
            "Could not determine type for Literal tuple.");
        }
      }
      throw std::runtime_error(
        "Unsupported (or malformed) Literal type annotation. "
        "We currently support constant values (string, int, bool, float, or "
        "None).");
    }

    // Handle Optional[T] - extract the inner type T
    if (
      (annotation_node.contains("value") &&
       annotation_node["value"].is_object() &&
       annotation_node["value"].contains("id") &&
       annotation_node["value"]["id"] == "Optional") &&
      (annotation_node.contains("slice") &&
       annotation_node["slice"].is_object()))

    {
      const typet optional_type = get_optional_type(annotation_node["slice"]);
      if (!optional_type.id().empty())
        return optional_type;
    }

    // Handle external module types in Subscript (e.g., re.Match[str])
    // Treat as opaque/any type
    if (
      annotation_node.contains("value") &&
      annotation_node["value"].is_object() &&
      annotation_node["value"].contains("_type") &&
      annotation_node["value"]["_type"] == "Attribute")
    {
      return any_type();
    }

    return type_handler_.get_list_type(element);
  }
  else if (annotation_node["_type"] == "BinOp")
    return get_union_type_from_annotation(annotation_node, element);
  else if (
    annotation_node["_type"] == "Constant" || annotation_node["_type"] == "Str")
  {
    // Handle None annotation: Constant with null value
    if (annotation_node["value"].is_null())
      return none_type();

    // Handle string annotations like "CoordinateData | None" (forward
    // references)
    std::string type_string = annotation_node["value"].get<std::string>();
    type_string = type_utils::remove_quotes(type_string);
    // Support PEP 604 unions inside string annotations: "T | None"
    if (type_string.contains('|'))
    {
      // Split by '|' and trim whitespace
      auto trim_ws = [](std::string s) -> std::string {
        const auto not_space = [](unsigned char ch) {
          return !std::isspace(ch);
        };
        s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
        s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
        return s;
      };
      std::vector<std::string> parts;
      std::string current;
      for (char c : type_string)
      {
        if (c == '|')
        {
          parts.push_back(trim_ws(current));
          current.clear();
        }
        else
        {
          current.push_back(c);
        }
      }
      parts.push_back(trim_ws(current));

      // Remove None/NoneType and keep track of non-none members
      std::string base_type_name;
      size_t non_none_count = 0;
      bool contains_none = false;
      for (const auto &p : parts)
      {
        if (p == "None" || p == "NoneType")
        {
          contains_none = true;
          continue;
        }
        if (base_type_name.empty())
          base_type_name = p;
        ++non_none_count;
      }

      if (base_type_name.empty())
        return any_type();

      // If there are multiple non-None members, fall back conservatively
      if (non_none_count > 1)
      {
        if (contains_none)
          return gen_pointer_type(char_type());
        return any_type();
      }

      typet base_type = type_handler_.get_typet(base_type_name);

      // Single type + None: use Optional wrapper for primitives only
      if (contains_none && type_utils::is_optional_scalar(base_type))
      {
        return type_handler_.build_optional_type(base_type);
      }

      if (type_handler::is_list_type(base_type))
        return base_type;

      if (contains_none)
        return gen_pointer_type(base_type);

      return base_type;
    }

    return type_handler_.get_typet(type_string);
  }
  else if (
    annotation_node["_type"] == "Attribute" && annotation_node.contains("attr"))
    return named_annotation_type(
      annotation_node, annotation_node["attr"].get<std::string>());
  else if (annotation_node.contains("id"))
  {
    std::string type_id = annotation_node["id"].get<std::string>();
    if (type_id == "NoneType")
      return any_type();

    // Special handling for dict type — but only if not shadowed by a user class
    if (
      (type_id == "dict" || type_id == "Dict") &&
      !json_utils::is_class(type_id, *ast_json))
      return dict_handler_->get_dict_struct_type();

    // Special handling for list type — but only if not shadowed by a user class
    if (
      (type_id == "list" || type_id == "List") &&
      !json_utils::is_class(type_id, *ast_json))
      return type_handler_.get_list_type();

    return type_handler_.get_typet(type_id);
  }
  else
  {
    throw std::runtime_error(
      "Unsupported annotation type: " +
      annotation_node["_type"].get<std::string>());
  }
}

typet python_converter::infer_tuple_struct_from_value(
  const nlohmann::json &value_node,
  const std::unordered_map<std::string, nlohmann::json> &param_annotations,
  const nlohmann::json &method)
{
  if (!value_node.is_object() || !value_node.contains("_type"))
    return empty_typet();

  if (value_node["_type"] != "Tuple" || !value_node.contains("elts"))
    return empty_typet();

  std::vector<typet> elem_types;
  elem_types.reserve(value_node["elts"].size());

  for (const auto &elt : value_node["elts"])
  {
    const typet elem_type = tuple_element_type(elt, param_annotations, method);
    elem_types.push_back(
      elem_type.is_nil() || elem_type.id().empty() ? any_type() : elem_type);
  }

  return tuple_handler_->create_tuple_struct_type(elem_types);
}

/// A str operand of any length decays to a char pointer, as in an IfExp.
static bool decay_str_operand(typet &type)
{
  if (!type.is_array() || !type_utils::is_string_type(type))
    return false;
  type = pointer_typet(type.subtype());
  return true;
}

/// The type of a tuple literal's element @p elt, or an empty typet when it is
/// not known from the literal and @p param_annotations alone.
typet python_converter::tuple_element_type(
  const nlohmann::json &elt,
  const std::unordered_map<std::string, nlohmann::json> &param_annotations,
  const nlohmann::json &method)
{
  const std::string kind = elt.value("_type", "");
  if (kind == "Constant" && elt.contains("value"))
  {
    const auto &v = elt["value"];
    if (v.is_boolean())
      return bool_type();
    if (v.is_number_integer())
      return long_long_int_type();
    if (v.is_number_float())
      return double_type();
    if (v.is_string())
      return gen_pointer_type(char_type());
    return typet();
  }
  if (kind == "Name")
  {
    auto it = param_annotations.find(elt.value("id", ""));
    if (it == param_annotations.end())
      return local_element_type(elt, param_annotations, method);
    // A str parameter has the type of a str literal: its annotation names an
    // array of no particular length.
    typet type = get_type_from_annotation(it->second, elt);
    decay_str_operand(type);
    return type;
  }
  return kind == "BinOp"
           ? tuple_binop_type(elt, param_annotations, method)
           : computed_element_type(elt, param_annotations, method);
}

/// `(a, a + 1)`: arithmetic on numbers has the type Python gives it. A slot
/// left Any instead stores the number through a pointer, which the solver
/// handles far more slowly (#8918's hexiom).
typet python_converter::tuple_binop_type(
  const nlohmann::json &binop,
  const std::unordered_map<std::string, nlohmann::json> &param_annotations,
  const nlohmann::json &method)
{
  const typet l = tuple_element_type(binop["left"], param_annotations, method);
  const typet r = tuple_element_type(binop["right"], param_annotations, method);
  const std::string op = binop["op"].value("_type", "");
  const type2tc l2 = python_expr::scalar_probe_type(l);
  const type2tc r2 = python_expr::scalar_probe_type(r);
  const auto is_number = [](const type2tc &t) {
    return is_signedbv_type(t) || is_floatbv_type(t);
  };
  if (!is_number(l2) || !is_number(r2) || op == "Pow" || op == "MatMult")
    return typet();
  if (op == "Div" || is_floatbv_type(l2) || is_floatbv_type(r2))
    return double_type();
  return l;
}

exprt python_converter::extract_type_from_boolean_op(const exprt &bool_op)
{
  // Only OR and AND are special
  if (!bool_op.is_and() && !bool_op.is_or())
    return gen_zero(bool_op.type());

  // Let's try to be smart and guess the type;
  // In the future this could be trivial with an Python Obj struct
  // 1. If there are no non-null constants, then guess any.
  // 2. If there is only one type of constant, then guess it.
  // 3. If there is more than one type of constant, then abort.

  typet found_type = empty_typet();
  assert(found_type.is_empty());

  bool has_bool = false;
  bool has_str = false;
  for (exprt e : bool_op.operands())
  {
    // First, try to solve the underlying type...
    if (!e.is_constant() && !e.is_symbol())
      e = extract_type_from_boolean_op(e);

    typet operand_type = e.type();
    const bool operand_is_bool =
      is_bool_type(python_expr::scalar_probe_type(operand_type));
    has_bool |= operand_is_bool;
    if (operand_type.is_empty() || operand_is_bool)
      continue;

    has_str |= decay_str_operand(operand_type) ||
               type_utils::is_string_type(operand_type);
    if (operand_type.is_array())
      return gen_zero(any_type());

    if (found_type.is_empty())
      found_type = operand_type;
    else if (found_type != operand_type)
    {
      log_warning(
        "Boolean expression with more than one constant type; "
        "falling back to Any");
      return gen_zero(any_type());
    }
  }

  // A bool operand can be the result, and a bool is not a char pointer.
  if (has_str && has_bool)
    return gen_zero(any_type());
  return found_type.is_empty() ? gen_zero(any_type()) : gen_zero(found_type);
}
