#include <python-frontend/type/python_typechecking.h>

#include <python-frontend/json_utils.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python-dict/python_dict_handler.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python_expr_builder.h>
#include <unordered_set>

using namespace python_expr;

python_typechecking::python_typechecking(python_converter &converter)
  : converter_(converter)
{
}

std::vector<typet> python_typechecking::collect_annotation_types(
  const nlohmann::json &annotation) const
{
  std::vector<typet> collected;
  if (annotation.is_null() || !annotation.contains("_type"))
    return collected;

  type_handler &type_handler = converter_.get_type_handler();
  python_dict_handler *dict_handler = converter_.get_dict_handler();

  std::function<void(const nlohmann::json &)> collect =
    [&](const nlohmann::json &node) {
      if (node.is_null() || !node.contains("_type"))
        return;

      const std::string node_type = node["_type"].get<std::string>();

      if (
        node_type == "BinOp" && node.contains("op") &&
        node["op"].contains("_type") && node["op"]["_type"] == "BitOr")
      {
        collect(node["left"]);
        collect(node["right"]);
        return;
      }

      if (
        node_type == "Subscript" && node.contains("value") &&
        node["value"].contains("id"))
      {
        const std::string base = node["value"]["id"].get<std::string>();
        if (base == "Union")
        {
          if (node.contains("slice"))
          {
            const auto &slice = node["slice"];
            if (slice.contains("elts"))
            {
              for (const auto &elt : slice["elts"])
                collect(elt);
            }
            else
              collect(slice);
          }
          return;
        }
        if (base == "Optional")
        {
          if (node.contains("slice"))
            collect(node["slice"]);
          collected.push_back(none_type());
          return;
        }
        if (base == "List" || base == "list")
        {
          collected.push_back(type_handler.get_list_type());
          return;
        }
        if (base == "Dict" || base == "dict")
        {
          collected.push_back(dict_handler->get_dict_struct_type());
          return;
        }
      }

      try
      {
        collected.push_back(converter_.get_type_from_annotation(node, node));
      }
      catch (const std::exception &)
      {
      }
    };

  collect(annotation);

  std::unordered_set<typet, irep_full_hash, irep_full_eq> seen_types;
  std::vector<typet> unique_types;
  unique_types.reserve(collected.size());
  for (const auto &type : collected)
  {
    if (seen_types.insert(type).second)
      unique_types.push_back(type);
  }
  return unique_types;
}

void python_typechecking::cache_annotation_types(
  symbolt &symbol,
  const nlohmann::json &annotation)
{
  if (annotation.is_null())
    return;
  auto key = symbol.id.as_string();
  if (annotation_type_cache_.find(key) != annotation_type_cache_.end())
  {
    if (symbol.python_annotation_types.empty())
      symbol.python_annotation_types = annotation_type_cache_.at(key);
    return;
  }

  auto types = collect_annotation_types(annotation);
  if (!types.empty())
  {
    annotation_type_cache_[key] = types;
    symbol.python_annotation_types = types;
  }
}

std::vector<typet>
python_typechecking::get_annotation_types(const std::string &symbol_id) const
{
  auto it = annotation_type_cache_.find(symbol_id);
  if (it != annotation_type_cache_.end())
    return it->second;
  return {};
}

exprt python_typechecking::build_isinstance_check(
  const exprt &value_expr,
  const typet &annotated_type) const
{
  if (should_skip_type_assertion(annotated_type))
    return nil_exprt();

  typet effective_type = annotated_type;

  const namespacet &ns = converter_.name_space();

  if (effective_type.id() == "pointer")
  {
    typet pointed_type = effective_type.subtype();

    if (pointed_type.is_symbol())
    {
      const symbolt *symbol = ns.lookup(pointed_type);
      if (symbol != nullptr)
        pointed_type = symbol->get_type();
    }

    if (pointed_type.is_struct())
      effective_type = pointed_type;
  }

  if (effective_type.id() == "empty")
    return nil_exprt();

  exprt type_operand;
  if (effective_type.is_symbol())
  {
    const symbolt *symbol = ns.lookup(effective_type);
    if (symbol == nullptr)
      return nil_exprt();
    type_operand = build_symbol(*symbol);
  }
  else
    type_operand = gen_zero(effective_type);

  // V.3: build the isinstance node in IREP2. isinstance2t is a 2-operand
  // custom kind with forward/back migrate arms (since #3289), so this is the
  // exact round-trip of the legacy node.
  expr2tc value2, type2;
  migrate_expr(value_expr, value2);
  migrate_expr(type_operand, type2);
  return migrate_expr_back(isinstance2tc(value2, type2));
}

static bool is_optional_struct(const typet &type)
{
  return type.is_struct() &&
         to_struct_type(type).tag().as_string().rfind("tag-Optional_", 0) == 0;
}

exprt python_typechecking::optional_struct(const exprt &value_expr) const
{
  const namespacet &ns = converter_.name_space();
  const typet resolved_type = ns.follow(value_expr.type());
  if (is_optional_struct(resolved_type))
    return value_expr;
  if (!resolved_type.is_pointer())
    return nil_exprt();
  const typet subtype = ns.follow(resolved_type.subtype());
  return is_optional_struct(subtype) ? build_dereference(value_expr, subtype)
                                     : nil_exprt();
}

exprt python_typechecking::build_none_check(const exprt &value_expr) const
{
  const namespacet &ns = converter_.name_space();
  const typet &original_type = value_expr.type();
  typet resolved_type = ns.follow(original_type);

  const exprt optional = optional_struct(value_expr);
  if (!optional.is_nil())
    return build_member(optional, "is_none", bool_type());

  if (resolved_type.is_pointer())
  {
    // V.3: build the `value == NULL` check in IREP2. Keep the legacy
    // gen_zero(original_type) so the null-pointer constant is preserved
    // exactly (round-tripped through migrate), then compare in IREP2.
    exprt null_expr = gen_zero(original_type);
    expr2tc ve2, null2;
    migrate_expr(value_expr, ve2);
    migrate_expr(null_expr, null2);
    return migrate_expr_back(equality2tc(ve2, null2));
  }

  if (resolved_type == none_type())
    return true_exprt();

  return nil_exprt();
}

bool python_typechecking::build_type_assertion(
  const exprt &value_expr,
  const typet &annotated_type,
  const std::vector<typet> &allowed_types,
  const std::string &context_name,
  const locationt &location,
  code_assertt &out_assert) const
{
  std::vector<typet> effective_types = allowed_types;
  if (effective_types.empty() && !should_skip_type_assertion(annotated_type))
    effective_types.push_back(annotated_type);

  // An Optional[T] holds its T in `value`; the struct itself is no T.
  const namespacet &ns = converter_.name_space();
  const exprt optional = optional_struct(value_expr);
  const exprt held = optional.is_nil()
                       ? value_expr
                       : build_member(
                           optional,
                           "value",
                           to_struct_type(ns.follow(optional.type()))
                             .get_component("value")
                             .type());

  std::vector<exprt> checks;
  bool allow_none = false;
  for (const auto &type : effective_types)
  {
    if (type == none_type())
    {
      allow_none = true;
      continue;
    }

    const typet followed = ns.follow(type);
    if (is_optional_struct(followed))
      allow_none = true;
    const typet &held_type =
      is_optional_struct(followed)
        ? to_struct_type(followed).get_component("value").type()
        : type;
    exprt isinstance_expr = build_isinstance_check(held, held_type);
    if (!isinstance_expr.is_nil())
      checks.push_back(isinstance_expr);
  }

  if (allow_none)
  {
    exprt none_check = build_none_check(value_expr);
    if (!none_check.is_nil())
      checks.push_back(none_check);
  }

  if (checks.empty())
    return false;

  // V.3: build the OR-fold of the type checks in IREP2, back-migrated once
  // at the legacy code_assertt seam. Each check is migrated forward and the
  // disjunction is composed with or2tc; operand order (assertion-so-far on
  // the left, next check on the right) is preserved from the legacy fold.
  expr2tc assertion2;
  migrate_expr(checks.front(), assertion2);
  for (size_t i = 1; i < checks.size(); ++i)
  {
    expr2tc check2;
    migrate_expr(checks[i], check2);
    assertion2 = or2tc(assertion2, check2);
  }

  out_assert = code_assertt(migrate_expr_back(assertion2));
  out_assert.location() = location;

  if (!context_name.empty())
  {
    type_handler &type_handler = converter_.get_type_handler();

    std::string type_label = type_handler.type_to_string(annotated_type);
    if (type_label.empty())
    {
      if (annotated_type.id() == "struct")
      {
        const auto &struct_type = to_struct_type(annotated_type);
        std::string tag = struct_type.tag().as_string();
        type_label = tag.rfind("tag-", 0) == 0 ? tag.substr(4) : tag;
      }
      else if (annotated_type.id() == "symbol")
      {
        type_label = annotated_type.identifier().as_string();
      }
    }

    if (!type_label.empty())
    {
      out_assert.location().comment(
        "Expected '" + context_name + "' to be of type '" + type_label + "'");
    }
    else
    {
      out_assert.location().comment(
        "Type annotation check for '" + context_name + "'");
    }
  }

  return true;
}

void python_typechecking::emit_type_annotation_assertion(
  const exprt &value_expr,
  const typet &annotated_type,
  const std::vector<typet> &allowed_types,
  const std::string &context_name,
  const locationt &location,
  codet &target_block)
{
  code_assertt type_assert;
  if (!build_type_assertion(
        value_expr,
        annotated_type,
        allowed_types,
        context_name,
        location,
        type_assert))
    return;

  target_block.copy_to_operands(type_assert);
}

void python_typechecking::inject_parameter_type_assertions(
  const nlohmann::json &function_node,
  const symbol_id &function_id,
  const code_typet &type,
  exprt &function_body)
{
  if (function_body.statement() != "block")
    return;

  if (!function_node.contains("args") || !function_node["args"].is_object())
    return;

  const auto &args_node = function_node["args"];
  if (
    !args_node.contains("args") && !args_node.contains("posonlyargs") &&
    !args_node.contains("kwonlyargs"))
    return;

  std::unordered_map<std::string, typet> param_types;
  for (const auto &arg : type.arguments())
  {
    const std::string base = arg.get_base_name().as_string();
    if (!base.empty())
      param_types.emplace(base, arg.type());
  }

  std::vector<code_assertt> assertions;
  auto try_append_assert = [&](const nlohmann::json &arg_json) {
    if (
      !arg_json.contains("annotation") || arg_json["annotation"].is_null() ||
      !arg_json.contains("arg"))
      return;

    std::string arg_name = arg_json["arg"].get<std::string>();
    if (arg_name.empty() || arg_name == "self" || arg_name == "cls")
      return;

    auto type_it = param_types.find(arg_name);
    if (type_it == param_types.end())
      return;

    std::string sid = function_id.to_string() + "@" + arg_name;
    symbol_exprt param_expr(sid, type_it->second);
    locationt loc = converter_.get_location_from_decl(arg_json);
    std::vector<typet> allowed_types = get_annotation_types(sid);

    code_assertt type_assert;
    if (
      build_type_assertion(
        param_expr, type_it->second, allowed_types, arg_name, loc, type_assert))
      assertions.push_back(type_assert);
  };

  auto process_arg_array = [&](const nlohmann::json &arr) {
    if (!arr.is_array())
      return;
    for (const auto &elem : arr)
      try_append_assert(elem);
  };

  if (args_node.contains("posonlyargs"))
    process_arg_array(args_node["posonlyargs"]);
  if (args_node.contains("args"))
    process_arg_array(args_node["args"]);
  if (args_node.contains("kwonlyargs"))
    process_arg_array(args_node["kwonlyargs"]);

  if (assertions.empty())
    return;

  code_blockt &block = static_cast<code_blockt &>(function_body);
  auto &ops = block.operands();
  ops.insert(ops.begin(), assertions.begin(), assertions.end());
}

std::string
python_typechecking::get_constructor_name(const nlohmann::json &func_node) const
{
  if (!func_node.contains("_type"))
    return {};

  if (func_node["_type"] == "Name" && func_node.contains("id"))
    return func_node["id"].get<std::string>();

  if (func_node["_type"] == "Attribute" && func_node.contains("attr"))
    return func_node["attr"].get<std::string>();

  return {};
}

bool python_typechecking::class_derives_from(
  const std::string &class_name,
  const std::string &expected_base) const
{
  return converter_.get_type_handler().class_derives_from(
    class_name, expected_base);
}
