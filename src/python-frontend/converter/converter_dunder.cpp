#include <python-frontend/python_converter.h>
#include <python-frontend/exception/python_exception_handler.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/type/type_handler.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/function_call/builder.h>
#include <python-frontend/function_call/expr.h>
#include <python-frontend/model_path.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <util/lang/python_types.h>
#include <irep2/irep2_utils.h>
#include <util/irep/migrate.h>

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>

using namespace python_expr;

std::string python_converter::op_to_dunder(const std::string &op)
{
  static const std::map<std::string, std::string> dunder_map = {
    {"Eq", "__eq__"},
    {"NotEq", "__ne__"},
    {"Lt", "__lt__"},
    {"LtE", "__le__"},
    {"Gt", "__gt__"},
    {"GtE", "__ge__"},
    {"Add", "__add__"},
    {"Sub", "__sub__"},
    {"Mult", "__mul__"},
    {"Div", "__truediv__"},
    {"FloorDiv", "__floordiv__"},
    {"Mod", "__mod__"},
    {"Pow", "__pow__"},
  };
  auto it = dunder_map.find(op);
  return it != dunder_map.end() ? it->second : "";
}

std::string python_converter::op_to_rdunder(const std::string &op)
{
  // A comparison's reflection is its mirrored comparison (Python data model,
  // "Rich comparison methods").
  static const std::map<std::string, std::string> rdunder_map = {
    {"Eq", "__eq__"},
    {"NotEq", "__ne__"},
    {"Lt", "__gt__"},
    {"LtE", "__ge__"},
    {"Gt", "__lt__"},
    {"GtE", "__le__"},
    {"Add", "__radd__"},
    {"Sub", "__rsub__"},
    {"Mult", "__rmul__"},
    {"Div", "__rtruediv__"},
    {"FloorDiv", "__rfloordiv__"},
    {"Mod", "__rmod__"},
    {"Pow", "__rpow__"},
  };
  auto it = rdunder_map.find(op);
  return it != rdunder_map.end() ? it->second : "";
}

symbolt *python_converter::find_dunder_method(
  const std::string &class_name,
  const std::string &dunder_name)
{
  std::string tag = "tag-" + class_name;
  const symbolt *type_sym = symbol_table_.find_symbol(tag);
  if (!type_sym)
    return nullptr;

  std::string file = type_sym->location.get_file().as_string();
  if (file.empty())
    return nullptr;

  symbol_id sid(file, class_name, dunder_name);
  if (symbolt *sym = find_symbol(sid.to_string()))
    return sym;

  return find_function_in_base_classes(
    class_name, sid.to_string(), dunder_name, false);
}

std::string python_converter::keyed_dunder_name(
  const std::string &class_name,
  const std::string &dunder,
  const nlohmann::json &key_node)
{
  const std::string kind = type_handler_.get_operand_type(key_node);
  if (kind != "str" && kind != "int")
    return dunder;
  const std::string variant =
    dunder.substr(0, dunder.size() - 2) + "_" + kind + "__";
  return is_model_dunder(class_name, variant) ? variant : dunder;
}

bool python_converter::is_model_dunder(
  const std::string &class_name,
  const std::string &name)
{
  const symbolt *method = find_dunder_method(class_name, name);
  return method &&
         model_path::in_models(
           model_path::normalised(method->location.get_file().as_string()));
}

std::optional<nlohmann::json> python_converter::model_slice_bounds(
  const std::string &class_name,
  const std::string &variant,
  const nlohmann::json &key_node)
{
  if (
    key_node.value("_type", "") != "Slice" ||
    (key_node.contains("step") && !key_node["step"].is_null()) ||
    !is_model_dunder(class_name, variant))
    return std::nullopt;
  auto bound = [&](const char *field, long long omitted) {
    if (key_node.contains(field) && !key_node[field].is_null())
      return key_node[field];
    nlohmann::json constant = {{"_type", "Constant"}, {"value", omitted}};
    copy_location_fields_from_decl(key_node, constant);
    return constant;
  };
  return nlohmann::json::array(
    {bound("lower", 0), bound("upper", std::numeric_limits<long long>::max())});
}

std::string
python_converter::instance_class_name(const nlohmann::json &value_node)
{
  std::string class_name = type_handler_.get_var_classname(value_node);

  // get_var_classname resolves Name nodes only, so a constructor temporary --
  // len(C()) rather than len(c) -- found no class and the dunder dispatch was
  // skipped: len then fell through to the builtin path, which measures the
  // struct rather than calling __len__. The call itself names the class.
  if (
    class_name.empty() && value_node.value("_type", "") == "Call" &&
    type_handler_.is_constructor_call(value_node))
  {
    const auto &func = value_node["func"];
    if (func.is_object() && func.value("_type", "") == "Name")
      class_name = func.value("id", "");
  }

  if (class_name.empty() && value_node.value("_type", "") == "Attribute")
    class_name = attribute_class_name(value_node);

  return class_name;
}

static bool contains_return(const nlohmann::json &node)
{
  if (node.is_object() && node.value("_type", "") == "Return")
    return true;
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), contains_return);
}

// Counts the nodes of @p node that store to or delete an attribute @p attr,
// or reach attributes by name (setattr, __dict__, ...).
static size_t
attribute_writes(const nlohmann::json &node, const std::string &attr)
{
  size_t n = 0;
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (
      kind == "Attribute" && node.value("attr", "") == attr &&
      node.value("ctx", nlohmann::json()).value("_type", "") != "Load")
      ++n;
    static const std::set<std::string> reflective = {
      "setattr",
      "delattr",
      "__dict__",
      "__setattr__",
      "__delattr__",
      "__class__",
      "__new__",
      "vars"};
    if (
      (kind == "Name" && reflective.contains(node.value("id", ""))) ||
      (kind == "Attribute" && reflective.contains(node.value("attr", ""))))
      ++n;
  }
  if (node.is_structured())
    for (const auto &child : node)
      n += attribute_writes(child, attr);
  return n;
}

// The value @p stmt stores when it is `self.attr = value` with @p self as
// `self`, else null.
static nlohmann::json stored_value(
  const nlohmann::json &stmt,
  const std::string &self,
  const std::string &attr)
{
  const std::string kind = stmt.value("_type", "");
  const nlohmann::json &target = kind == "Assign" && stmt["targets"].size() == 1
                                   ? stmt["targets"][0]
                                 : kind == "AnnAssign" ? stmt["target"]
                                                       : nlohmann::json();
  if (
    !target.is_object() || target.value("_type", "") != "Attribute" ||
    target.value("attr", "") != attr || target["value"].value("id", "") != self)
    return nullptr;
  return stmt.value("value", nlohmann::json());
}

// Whether @p node defines or stores to `__init__`.
static bool binds_init(const nlohmann::json &node)
{
  if (node.is_object())
  {
    const std::string kind = node.value("_type", "");
    if (
      (kind == "FunctionDef" || kind == "AsyncFunctionDef") &&
      node.value("name", "") == "__init__")
      return true;
    if (
      kind == "Name" && node.value("id", "") == "__init__" &&
      node.value("ctx", nlohmann::json()).value("_type", "") != "Load")
      return true;
    if (kind == "alias" && node.value("asname", "") == "__init__")
      return true;
  }
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), binds_init);
}

// The value the `__init__` @p class_def binds last stores to `self.attr` at
// its top level before any return, else null.
static nlohmann::json
init_stored_value(const nlohmann::json &class_def, const std::string &attr)
{
  const nlohmann::json *init = nullptr;
  for (const auto &stmt : class_def["body"])
    if (binds_init(stmt))
      init = &stmt;
  if (
    !init || init->value("_type", "") != "FunctionDef" ||
    !(*init)["decorator_list"].empty() || (*init)["args"]["args"].empty())
    return nullptr;

  const std::string self = (*init)["args"]["args"][0].value("arg", "");
  for (const auto &stmt : (*init)["body"])
  {
    const nlohmann::json value = stored_value(stmt, self, attr);
    if (!value.is_null() || contains_return(stmt))
      return value;
  }
  return nullptr;
}

/// The value `obj.attr` holds, when that is fixed: the only store to `attr`
/// in the module is an unconditional `self.attr = value` in the `__init__` of
/// obj's class, which has no subclass. Else null.
nlohmann::json
python_converter::fixed_attribute_value(const nlohmann::json &attribute)
{
  return fixed_attribute_value(
    attribute, instance_class_name(attribute["value"]));
}

/// As above, for an owner of class @p owner.
nlohmann::json python_converter::fixed_attribute_value(
  const nlohmann::json &attribute,
  const std::string &owner)
{
  if (python_file() != main_python_filename())
    return nullptr;
  const std::string attr = attribute.value("attr", "");
  const nlohmann::json owner_def =
    json_utils::find_class((*ast_json)["body"], owner);
  if (
    owner_def.empty() || json_utils::has_subclass(owner, *ast_json) ||
    attribute_writes(*ast_json, attr) != 1)
    return nullptr;
  return init_stored_value(owner_def, attr);
}

/// The class C of the instance `obj.attr` holds, when its fixed value is a
/// new C and C has no subclass. A component's type is that of the first value
/// stored, so it names the runtime class only then: None, a subclass
/// instance, or an attribute set on some paths would be dispatched as a C
/// instance.
std::string
python_converter::attribute_class_name(const nlohmann::json &attribute)
{
  const nlohmann::json value = fixed_attribute_value(attribute);
  if (
    !value.is_object() || value.value("_type", "") != "Call" ||
    value["func"].value("_type", "") != "Name")
    return "";
  const std::string cls = value["func"].value("id", "");
  if (
    json_utils::find_class((*ast_json)["body"], cls).empty() ||
    json_utils::has_subclass(cls, *ast_json))
    return "";
  return cls;
}

bool python_converter::has_dunder_method(
  const nlohmann::json &value_node,
  const std::string &dunder_name)
{
  const std::string class_name = instance_class_name(value_node);

  if (class_name.empty())
    return false;

  return find_dunder_method(class_name, dunder_name) != nullptr;
}

nlohmann::json python_converter::build_dunder_call(
  const nlohmann::json &object,
  const std::string &dunder_name,
  const nlohmann::json &args,
  const nlohmann::json &source_node) const
{
  nlohmann::json call_node;
  call_node["_type"] = "Call";
  call_node["func"] = {
    {"_type", "Attribute"}, {"value", object}, {"attr", dunder_name}};
  call_node["args"] = args;
  call_node["keywords"] = nlohmann::json::array();
  json_utils::copy_location(source_node, call_node);
  return call_node;
}

// Internal Python model aggregates (tuple, dict, Optional) must not be treated
// as user classes for dunder-operator dispatch. The kind is read from the
// attribute stamped at type-creation time; see util/python_types.h.
static bool is_excluded_struct_tag(const struct_typet &st)
{
  // tuple/dict/Optional model structs carry the python-aggregate kind stamped
  // at type-creation time; see util/python_types.h.
  if (is_python_internal_aggregate(st))
    return true;
  // list/object/slice model structs (`tag-struct __ESBMC_Py...`): under the
  // object-model migration these are pointer-to-struct like a class instance,
  // but they own their own operator paths and must not be routed through
  // user-dunder dispatch. They are not stamped with the aggregate kind, so
  // exclude them by tag here.
  return struct_name_of(st).as_string().contains("__ESBMC_Py");
}

static typet resolve_operand_type(
  const exprt &operand,
  const contextt &symbol_table,
  const namespacet &ns)
{
  typet t = operand.type();
  if (operand.is_symbol())
  {
    const symbolt *sym = symbol_table.find_symbol(operand.identifier());
    if (sym)
      t = sym->get_type();
  }
  if (t.id() == "symbol")
    t = ns.follow(t);
  // Object-model migration (#3067/#4773): a class instance is a `Class*`
  // pointer. Dispatch dunder operators on the pointee struct so user methods
  // (__eq__, __add__, ...) are still found; the call sites pass the pointer
  // itself as the (already-by-reference) self/other argument.
  if (t.is_pointer())
  {
    typet sub = t.subtype();
    if (sub.id() == "symbol")
      sub = ns.follow(sub);
    if (sub.is_struct())
      t = std::move(sub);
  }
  return t;
}

// self/other argument for a dunder call. A migrated instance is already a
// `Class*` pointer, which is exactly the by-reference argument the method
// expects; a by-value struct operand needs its address taken.
static exprt dunder_ref_arg(const exprt &operand)
{
  if (operand.type().is_pointer())
    return operand;
  return gen_address_of(operand);
}

// The other argument of a dunder call. A number goes by value to a number
// parameter, so `3 * V(2)` passes 3 to `__rmul__(self, k: int)`.
static exprt
dunder_other_arg(const exprt &operand, const code_typet &method_type)
{
  const auto &params = method_type.arguments();
  if (params.size() < 2 || !is_number(operand.type()))
    return dunder_ref_arg(operand);
  const typet &param_type = params[1].type();
  if (is_number(param_type))
    return typecast_exprt(operand, param_type);
  // An unannotated parameter is `Any`; a plain method call passes an int to it
  // by value too. A float would be truncated, so it is not passed this way.
  if (
    python_expr::is_void_pointer(param_type) &&
    is_bv_type(migrate_type(operand.type())))
    return typecast_exprt(operand, param_type);
  return dunder_ref_arg(operand);
}

// Check whether the argument type matches the "other" parameter type.
// In case the user annotates it with a concrete class type.
static bool is_other_param_compatible(
  const code_typet &method_type,
  const typet &operand_type,
  const namespacet &ns)
{
  const auto &params = method_type.arguments();
  if (params.size() < 2)
    return true;

  typet param_type = params[1].type();
  if (param_type.id() == "symbol")
    param_type = ns.follow(param_type);

  if (param_type.is_pointer())
  {
    typet subtype = param_type.subtype();
    if (subtype.id() == "symbol")
      subtype = ns.follow(subtype);

    if (subtype.is_struct() && operand_type.is_struct())
      return struct_name_of(subtype) == struct_name_of(operand_type);
  }
  return true;
}

std::string python_converter::class_name_of(const type2tc &t)
{
  // Read the class tag directly from a struct or an unresolved `tag-<Class>`
  // symbol reference — do not require the struct to be built yet (function
  // signatures are typed before some referenced classes are completed).
  if (is_symbol_type(t))
    return extract_class_name_from_tag(
      to_symbol_type(t).symbol_name.as_string());
  if (is_struct_type(t))
    return extract_class_name_from_tag(to_struct_type(t).name.as_string());
  return {};
}

std::string python_converter::class_name_of(const typet &t)
{
  if (t.is_struct())
    return class_name_of(migrate_struct_name(to_struct_type(t)));
  return t.is_symbol() ? class_name_of(migrate_type(t)) : std::string();
}

bool python_converter::is_user_class_struct_type(const typet &t)
{
  const std::string cls = class_name_of(t);
  return !cls.empty() && json_utils::is_class(cls, *ast_json);
}

bool python_converter::is_heap_migrated_class_type(const typet &t)
{
  return is_user_class_struct_type(t) &&
         !class_name_of(t).starts_with("__ESBMC");
}

bool python_converter::is_user_class_pointer(const typet &t)
{
  return t.is_pointer() && is_user_class_struct_type(t.subtype());
}

void python_converter::refuse_list_of_instance(const typet &t)
{
  const typet &cls = t.is_pointer() ? t.subtype() : t;
  if (is_user_class_struct_type(cls))
    throw std::runtime_error(
      "list() of an instance of class '" + class_name_of(cls) +
      "' is not supported here");
}

bool python_converter::refuse_skipped_dunder(
  const typet &t,
  const std::vector<std::string> &dunders,
  const std::string &operation,
  const locationt &loc)
{
  const typet &cls = t.is_pointer() ? t.subtype() : t;
  if (!is_user_class_struct_type(cls))
    return false;
  const std::string name = class_name_of(cls);
  const auto defined = std::find_if(
    dunders.begin(), dunders.end(), [&](const std::string &dunder) {
      const std::optional<std::string> owner =
        family_method_owner(name, dunder);
      return owner ? !(*owner).empty()
                   : imported_family_may_define(name, dunder);
    });
  if (defined == dunders.end())
    return false;
  const std::string message = "Unsupported: " + operation + " does not call " +
                              *defined + " of class '" + name + "'";
  if (!can_emit_runtime_guard())
    throw std::runtime_error(message);
  end_path_as_unsupported(message, loc);
  return true;
}

// Every base of @p class_name, followed within @p body, is a class @p body
// defines or `object`.
static bool bases_defined_in(
  const nlohmann::json &body,
  const std::string &class_name,
  std::set<std::string> &seen)
{
  if (!seen.insert(class_name).second)
    return true;
  const nlohmann::json cls = json_utils::find_class(body, class_name);
  if (cls.is_null())
    return false;
  for (const auto &base : cls.value("bases", nlohmann::json::array()))
  {
    const std::string id = base.value("id", std::string());
    if (id != "object" && (id.empty() || !bases_defined_in(body, id, seen)))
      return false;
  }
  return true;
}

// Classes imported from another module have no MRO here, so look in the
// module they come from (#10967).
bool python_converter::imported_family_may_define(
  const std::string &class_name,
  const std::string &m) const
{
  const nlohmann::json *module = find_imported_class_module(class_name).first;
  std::set<std::string> seen;
  if (!module || !bases_defined_in((*module)["body"], class_name, seen))
    return true;
  const std::set<std::string> family = subclasses(class_name);
  return std::any_of(family.begin(), family.end(), [&](const std::string &c) {
    return class_defines_method(c, m);
  });
}

bool python_converter::refuse_skipped_hash(
  const typet &t,
  const std::string &operation,
  const locationt &loc)
{
  // Defining __eq__ alone leaves a class unhashable, a TypeError.
  return refuse_skipped_dunder(t, {"__hash__", "__eq__"}, operation, loc);
}

// The unhashable built-in type @p node is sure to have, or "". A frozenset and
// some tuples are converted to the type a list is, so the source decides. A
// name tells by its annotation, given or inferred, if it is bound only once.
static std::string unhashable_type(
  const nlohmann::json &node,
  const std::string &function,
  const nlohmann::json &ast)
{
  static const std::map<std::string, std::string> types = {
    {"List", "list"},
    {"ListComp", "list"},
    {"list", "list"},
    {"Set", "set"},
    {"SetComp", "set"},
    {"set", "set"},
    {"Dict", "dict"},
    {"DictComp", "dict"},
    {"dict", "dict"}};
  const auto type_of = [](const std::string &name) {
    const auto it = types.find(name);
    return it == types.end() ? std::string() : it->second;
  };

  const std::string kind = node.value("_type", "");
  if (kind == "Tuple")
  {
    for (const auto &element : node["elts"])
      if (
        std::string type = unhashable_type(element, function, ast);
        !type.empty())
        return type;
    return {};
  }
  if (kind != "Name")
    return type_of(kind);

  const std::string name = node.value("id", "");
  if (json_utils::count_name_bindings(ast, name) != 1)
    return {};
  const nlohmann::json decl = json_utils::find_var_decl(name, function, ast);
  if (!decl.is_object() || !decl.contains("annotation"))
    return {};
  // The annotation inferred for a frozenset may be that of a set.
  const nlohmann::json value = decl.value("value", nlohmann::json());
  if (value.is_object() && value.value("_type", "") == "Call")
    return {};
  const nlohmann::json &annotation = decl["annotation"];
  const bool subscripted =
    annotation.is_object() && annotation.value("_type", "") == "Subscript";
  const nlohmann::json &base = subscripted ? annotation["value"] : annotation;
  return base.is_object() && !json_utils::is_class(base.value("id", ""), ast)
           ? type_of(base.value("id", ""))
           : std::string();
}

void python_converter::raise_if_unhashable(const nlohmann::json &key)
{
  const std::string type = unhashable_type(key, current_func_name_, *ast_json);
  if (type.empty())
    return;
  codet raise("expression");
  raise.copy_to_operands(
    get_exception_handler().gen_exception_raise(
      "TypeError", "unhashable type: '" + type + "'"));
  raise.location() = get_location_from_decl(key);
  add_instruction(raise);
}

bool python_converter::refuse_skipped_element_dunder(
  const std::string &container_id,
  const std::vector<std::string> &dunders,
  const std::string &operation,
  const locationt &loc)
{
  const auto *recorded = element_type_registry_.find(container_id);
  return recorded &&
         std::any_of(recorded->begin(), recorded->end(), [&](const auto &e) {
           return refuse_skipped_dunder(e.second, dunders, operation, loc);
         });
}

bool python_converter::is_class_instance(const nlohmann::json &value_node)
{
  const std::string node_type = value_node.value("_type", "");
  if (node_type == "Call")
    return type_handler_.is_constructor_call(value_node);

  return !bound_class_name(value_node).empty();
}

std::string python_converter::bound_class_name(const nlohmann::json &value_node)
{
  if (value_node.value("_type", "") != "Name")
    return {};

  // The bound type decides, not the annotation's name: `a: List[int]` resolves
  // to a class named List, but its struct is a model container that owns its
  // own operator and length paths (#7085).
  symbol_id sid(python_file(), current_classname(), current_function_name());
  sid.set_object(value_node.value("id", ""));

  symbolt *sym = find_symbol(sid.to_string());
  if (!sym)
    sym = find_symbol(sid.global_to_string());
  if (!sym)
    return {};

  const typet &t = sym->get_type();
  const typet &cls = t.is_pointer() ? t.subtype() : t;
  return is_user_class_struct_type(cls) ? class_name_of(cls) : std::string();
}

// move_symbol_to_context() only overwrites an existing symbol's type when
// completing a forward declaration, so a variable rebound to a new value keeps
// its stale type. Left alone, function_call_expr sizes the new instance from
// that type and the constructor's field writes overrun it (#6243).
//
// The widening set is an ALLOWLIST, not a denylist of unsafe types: any
// struct-shaped existing type (tuple, dict, a migrated class instance) is
// excluded even when its class differs, because an earlier statement may
// already have built an expression against that struct's layout (`x = t[0]`
// after `t = (1, 2)`) and retyping in place corrupts it. Denylisting only
// existing class pointers was tried first and missed that case.
void python_converter::retype_placeholder_to_class(
  symbolt &sym,
  const typet &new_type)
{
  const typet &existing = sym.get_type();
  const type2tc existing2 = python_expr::scalar_probe_type(existing);
  const bool existing_is_safe_placeholder =
    type_utils::is_none_type(existing) ||
    python_expr::is_void_pointer(existing) || is_signedbv_type(existing2) ||
    is_unsignedbv_type(existing2) || is_floatbv_type(existing2) ||
    is_bool_type(existing2);

  if (
    is_user_class_pointer(new_type) && existing_is_safe_placeholder &&
    existing != new_type)
    sym.set_type(migrate_type(new_type));
}

// A value typed as a class that a constructor parameter also takes another
// type for may hold that other type (#10326).
bool python_converter::holds_mixed_constructor_arg(const exprt &operand)
{
  const typet t = resolve_operand_type(operand, symbol_table_, ns);
  if (
    !t.is_struct() || is_excluded_struct_tag(to_struct_type(t)) ||
    !is_user_class_struct_type(t))
    return false;
  // A class of another module has no definition in this one.
  const nlohmann::json cls =
    json_utils::find_class((*ast_json)["body"], class_name_of(t));
  return cls.is_object() && cls.value("_mixed_constructor_arg", false);
}

// Arithmetic on such a value: neither the class's operator methods nor the
// other type's apply to every instance, and the value is stored at the class
// type. Report it as unsupported and end the path. Nil when it is not one.
// `str % value` formats rather than computes, so it is not refused.
exprt python_converter::refuse_mixed_constructor_arg(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs,
  const locationt &loc)
{
  static const std::set<std::string> unary = {"USub", "UAdd", "Invert"};
  if (
    (rhs.is_nil() ? !unary.contains(op) : type_utils::is_relational_op(op)) ||
    (op == "Mod" && type_utils::is_string_type(lhs.type())) ||
    !(holds_mixed_constructor_arg(lhs) || holds_mixed_constructor_arg(rhs)))
    return nil_exprt();
  const std::string message =
    "Unsupported: arithmetic on a value whose class differs between "
    "instances";
  if (!can_emit_runtime_guard())
    throw std::runtime_error(message);
  end_path_as_unsupported(message, loc);
  const typet &number =
    holds_mixed_constructor_arg(lhs) ? rhs.type() : lhs.type();
  const type2tc probe = python_expr::scalar_probe_type(number);
  return side_effect_expr_nondett(
    is_signedbv_type(probe) || is_floatbv_type(probe)
      ? number
      : type_handler::python_int_typet());
}

void python_converter::end_path_as_unsupported(
  const std::string &message,
  const locationt &loc)
{
  // Not the constant false, which CFG cleanup reads as the end of the
  // function and so drops the assume.
  const exprt never = not_exprt(true_exprt());
  code_assertt check(never);
  check.location() = loc;
  check.location().user_provided(true);
  check.location().comment(message);
  add_instruction(check);
  add_instruction(code_assumet(never));
}

// The class whose constructor call made the instance @p operand holds; empty
// when it is anything else, or of a class this file does not fully define.
std::string python_converter::new_instance_class(const exprt &operand) const
{
  if (
    !operand.is_symbol() ||
    !operand.identifier().as_string().contains("$ctor_self$"))
    return "";
  const std::string class_name = class_name_of(ns.follow(operand.type()));
  return class_mro(class_name) ? class_name : "";
}

exprt python_converter::compare_new_instances(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  const bool identity = op == "Is" || op == "IsNot";
  if (!identity && op != "Eq" && op != "NotEq")
    return nil_exprt();
  for (const exprt *operand : {&lhs, &rhs})
  {
    const std::string class_name = new_instance_class(*operand);
    if (
      class_name.empty() ||
      (!identity && (find_dunder_method(class_name, "__eq__") ||
                     find_dunder_method(class_name, "__ne__"))))
      return nil_exprt();
  }
  const bool same = lhs.identifier() == rhs.identifier();
  return gen_boolean(same == (op == "Eq" || op == "Is"));
}

// The TypeError of `lhs op rhs` when neither operand has a method for it.
exprt python_converter::operand_type_error(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  const std::string names =
    "'" + type_handler_.get_python_type_name(lhs.type()) + "' and '" +
    type_handler_.get_python_type_name(rhs.type()) + "'";
  static const std::map<std::string, std::string> symbols = {
    {"Add", "+"},
    {"Sub", "-"},
    {"Mult", "*"},
    {"Div", "/"},
    {"FloorDiv", "//"},
    {"Mod", "%"},
    {"Pow", "**"},
    {"Lt", "<"},
    {"LtE", "<="},
    {"Gt", ">"},
    {"GtE", ">="}};
  const std::string &symbol = symbols.at(op);
  return get_exception_handler().gen_exception_raise(
    "TypeError",
    type_utils::is_ordered_comparison(op)
      ? "'" + symbol + "' not supported between instances of " + names
      : "unsupported operand type(s) for " + symbol + ": " + names);
}

exprt python_converter::dispatch_dunder_operator(
  const std::string &op,
  exprt &lhs,
  exprt &rhs,
  const locationt &loc)
{
  typet lhs_type = resolve_operand_type(lhs, symbol_table_, ns);
  typet rhs_type = resolve_operand_type(rhs, symbol_table_, ns);
  if (
    exprt refused = refuse_mixed_constructor_arg(op, lhs, rhs, loc);
    refused.is_not_nil())
    return refused;
  bool lhs_defines_dunder = false;

  // Try lhs.__add__(rhs)
  if (lhs_type.is_struct())
  {
    const struct_typet &lhs_struct = to_struct_type(lhs_type);

    if (!is_excluded_struct_tag(lhs_struct))
    {
      std::string dunder = op_to_dunder(op);
      if (!dunder.empty())
      {
        std::string class_name = class_name_of(lhs_type);
        symbolt *method = find_dunder_method(class_name, dunder);
        if (method)
        {
          lhs_defines_dunder = true;
          const code_typet &method_type = to_code_type(method->get_type());
          if (is_other_param_compatible(method_type, rhs_type, ns))
          {
            exprt call = build_call_expr(
              *method,
              method_type.return_type(),
              {dunder_ref_arg(lhs), dunder_other_arg(rhs, method_type)});
            call.location() = loc;
            return call;
          }
        }
      }
    }
  }

  // fallback: try rhs.__radd__(lhs). An annotation mismatch does not stop
  // Python calling a comparison method the left operand defines.
  if (
    rhs_type.is_struct() &&
    !(lhs_defines_dunder && type_utils::is_relational_op(op)))
  {
    const struct_typet &rhs_struct = to_struct_type(rhs_type);

    if (!is_excluded_struct_tag(rhs_struct))
    {
      std::string rdunder = op_to_rdunder(op);
      if (!rdunder.empty())
      {
        std::string class_name = class_name_of(rhs_type);
        symbolt *method = find_dunder_method(class_name, rdunder);
        if (method)
        {
          const code_typet &method_type = to_code_type(method->get_type());
          if (is_other_param_compatible(method_type, lhs_type, ns))
          {
            exprt call = build_call_expr(
              *method,
              method_type.return_type(),
              {dunder_ref_arg(rhs), dunder_other_arg(lhs, method_type)});
            call.location() = loc;
            return call;
          }
        }
      }
    }
  }

  if (!lacks_binary_dunder(op, lhs, rhs))
    return compare_new_instances(op, lhs, rhs);
  return operand_type_error(op, lhs, rhs);
}

// A number goes by value to a number parameter, an int to an `Any` one.
static exprt item_dunder_arg(const exprt &arg, const typet &param_type)
{
  const bool to_number =
    is_number(param_type) || (python_expr::is_void_pointer(param_type) &&
                              is_bv_type(migrate_type(arg.type())));
  return is_number(arg.type()) && to_number ? typecast_exprt(arg, param_type)
                                            : arg;
}

// The class of the owner of the attribute @p attribute reads, from the AST
// or else from the type of the converted @p member, as for `hs[0].box`.
std::string python_converter::attribute_owner_class(
  const nlohmann::json &attribute,
  const exprt &member)
{
  const std::string named = instance_class_name(attribute["value"]);
  if (!named.empty() || !member.is_member())
    return named;
  const typet owner =
    resolve_operand_type(to_member_expr(member).struct_op(), symbol_table_, ns);
  return owner.is_struct() && is_user_class_struct_type(owner)
           ? class_name_of(owner)
           : std::string();
}

// Whether the attribute @p attribute reads, converted as @p member, holds
// the one value its class stores: on every path, or wherever a presence flag
// lets the read succeed (#10417).
bool python_converter::holds_fixed_value(
  const nlohmann::json &attribute,
  const exprt &member)
{
  const std::string owner = attribute_owner_class(attribute, member);
  if (!fixed_attribute_value(attribute, owner).is_null())
    return true;
  return python_file() == main_python_filename() &&
         presence_flag_of(member).is_not_nil() && !owner.empty() &&
         !json_utils::has_subclass(owner, *ast_json) &&
         attribute_writes(*ast_json, attribute.value("attr", "")) == 1;
}

// `boxes[1][i]` or `self.data[i] = v`: the AST names no class for the
// receiver, but its type does. A class instance must not be indexed as a list.
std::optional<exprt> python_converter::dispatch_item_dunder_by_type(
  const exprt &receiver,
  const nlohmann::json &receiver_node,
  const std::string &dunder,
  const nlohmann::json &args)
{
  const typet t = resolve_operand_type(receiver, symbol_table_, ns);
  if (
    !t.is_struct() || is_excluded_struct_tag(to_struct_type(t)) ||
    !is_user_class_struct_type(t))
    return std::nullopt;
  const std::string cls = class_name_of(t);
  const std::runtime_error unsupported(
    "subscripting an instance of class '" + cls + "' is not supported here");
  // The static type names the runtime class only when no subclass exists
  // and an attribute holds a value on every path, or raises AttributeError
  // where it holds none. An item of a list whose items are known to share
  // one class has that class.
  if (json_utils::has_subclass(cls, *ast_json))
  {
    if (receiver_node.value("_type", "") != "Subscript")
      return std::nullopt;
    std::string element_class;
    try
    {
      element_class = function_call_builder(*this, receiver_node)
                        .subscript_receiver_class(receiver_node);
    }
    catch (const std::runtime_error &)
    {
      throw unsupported;
    }
    if (element_class != cls)
      throw unsupported;
  }
  else if (
    receiver_node.value("_type", "") == "Attribute" &&
    !holds_fixed_value(receiver_node, receiver))
    return std::nullopt;

  const symbolt *method = find_dunder_method(cls, dunder);
  // Only the class body can give a plain class the method.
  if (!method && is_plain_user_class(cls))
    return get_exception_handler().gen_exception_raise(
      "TypeError",
      "'" + cls + "' object " +
        (dunder == "__getitem__" ? "is not subscriptable"
                                 : "does not support item assignment"));
  if (!method || args[0].value("_type", "") == "Slice")
    throw unsupported;
  const code_typet &method_type = to_code_type(method->get_type());
  const auto &params = method_type.arguments();
  if (params.size() != args.size() + 1)
    throw unsupported;

  std::vector<exprt> call_args = {dunder_ref_arg(receiver)};
  for (size_t k = 0; k < args.size(); ++k)
  {
    const typet &param_type = params[k + 1].type();
    const exprt arg = item_dunder_arg(get_expr(args[k]), param_type);
    if (ns.follow(arg.type()) != ns.follow(param_type))
      throw unsupported;
    call_args.push_back(arg);
  }
  exprt call = build_call_expr(*method, method_type.return_type(), call_args);
  call.location() = get_location_from_decl(receiver_node);
  return call;
}

static bool mentions_string(const nlohmann::json &node, const std::string &s)
{
  if (node.is_string())
    return node.get<std::string>() == s;
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), [&](const nlohmann::json &c) {
           return mentions_string(c, s);
         });
}

// A top-level class of the main module, defined once, with no decorator or
// metaclass, whose bases are all such classes: nothing but its own body can
// give it an operator method.
bool python_converter::is_plain_user_class(const std::string &class_name)
{
  const nlohmann::json &body = (*ast_json)["body"];
  const auto defs =
    std::count_if(body.begin(), body.end(), [&](const nlohmann::json &stmt) {
      return stmt.value("_type", "") == "ClassDef" &&
             stmt.value("name", "") == class_name;
    });
  if (defs != 1)
    return false;
  const nlohmann::json cls = json_utils::find_class(body, class_name);
  if (
    !cls.value("decorator_list", nlohmann::json::array()).empty() ||
    !cls.value("keywords", nlohmann::json::array()).empty())
    return false;
  for (const auto &base : cls.value("bases", nlohmann::json::array()))
  {
    const std::string id = base.value("id", "");
    if (
      base.value("_type", "") != "Name" || id == class_name ||
      !is_plain_user_class(id))
      return false;
  }
  return true;
}

// Whether one of @p methods may be bound to a class of the program: by a def,
// an assignment in a class body, a store to the class attribute, setattr,
// type() or exec. Any mention counts.
bool python_converter::may_bind_method(std::vector<std::string> methods) const
{
  methods.insert(
    methods.end(),
    {"setattr", "type", "exec", "eval", "__dict__", "__class__"});
  return std::any_of(
    methods.begin(), methods.end(), [this](const std::string &name) {
      return mentions_string(*ast_json, name);
    });
}

// Whether @p type, a struct, is that of an instance of a plain user class.
bool python_converter::is_plain_instance(const typet &type)
{
  return type.is_struct() && !is_excluded_struct_tag(to_struct_type(type)) &&
         is_user_class_struct_type(type) &&
         is_plain_user_class(class_name_of(type));
}

bool python_converter::is_unordered_instance(const typet &type)
{
  return is_plain_instance(
           ns.follow(type.is_pointer() ? type.subtype() : type)) &&
         !may_bind_method({"__lt__", "__gt__"});
}

// CPython raises TypeError for `x op y` when neither x.__op__ nor y.__rop__
// exists, except for == and !=. Only decided for a plain user class against
// another one or a number: a sequence operand can multiply by an instance's
// __index__, a NumPy array broadcasts over it, and a builtin base brings its
// own operators.
bool python_converter::lacks_binary_dunder(
  const std::string &op,
  const exprt &lhs,
  const exprt &rhs)
{
  const std::string dunder = op_to_dunder(op);
  if (dunder.empty() || op == "Eq" || op == "NotEq")
    return false;

  bool has_class = false;
  for (const exprt *operand : {&lhs, &rhs})
  {
    const typet t = resolve_operand_type(*operand, symbol_table_, ns);
    const type2tc t2 = python_expr::scalar_probe_type(t);
    if (
      is_signedbv_type(t2) || is_unsignedbv_type(t2) || is_floatbv_type(t2) ||
      is_bool_type(t2))
      continue;
    if (!is_plain_instance(t))
      return false;
    has_class = true;
  }
  return has_class && !may_bind_method({dunder, op_to_rdunder(op)});
}

static void
reject_unmodelled_numpy_unary(const std::string &op, const typet &type)
{
  const bool strings = type_utils::is_numpy_string_array(type);
  const bool complex_view =
    type.is_pointer() &&
    is_complex_type(type_utils::array_scalar_type(type.subtype()));
  if (
    strings || complex_view ||
    (type_utils::is_numpy_complex_array(type) && op != "USub" && op != "UAdd"))
    throw std::runtime_error(
      "TypeError: numpy unary '" + op + "' over a " +
      (strings ? "string" : "complex") + " array is not supported");
  if (
    op == "abs" && type.is_array() &&
    type_utils::is_numpy_scalar_type(type_utils::array_scalar_type(type)))
    throw std::runtime_error(
      "TypeError: numpy.abs() over a dtype narrower than 64 bits is not "
      "supported");
}

exprt python_converter::dispatch_unary_dunder_operator(
  const std::string &op,
  exprt &operand,
  const locationt &loc)
{
  reject_unmodelled_numpy_unary(op, operand.type());
  const exprt narrow = numpy_narrow_unary(op, operand);
  if (!narrow.is_nil())
    return narrow;

  // Resolve the operand to its (pointee) struct. Under the object-model
  // migration (#3067/#4773) a class instance is a `Class*` pointer, so follow
  // it to the struct exactly as the binary dispatch does — otherwise str(obj),
  // abs(obj), -obj, … would not find the user dunder on a pointer instance.
  typet operand_type = resolve_operand_type(operand, symbol_table_, ns);

  if (!operand_type.is_struct())
    return nil_exprt();

  const struct_typet &struct_type = to_struct_type(operand_type);

  if (is_excluded_struct_tag(struct_type))
    return nil_exprt();
  if (
    exprt refused = refuse_mixed_constructor_arg(op, operand, nil_exprt(), loc);
    refused.is_not_nil())
    return refused;

  static const std::map<std::string, std::string> unary_dunder_map = {
    {"USub", "__neg__"},
    {"UAdd", "__pos__"},
    {"abs", "__abs__"},
    {"bool", "__bool__"},
    {"complex", "__complex__"},
    {"float", "__float__"},
    {"int", "__int__"},
    {"index", "__index__"},
    {"len", "__len__"},
    {"str", "__str__"},
    {"repr", "__repr__"},
  };
  auto it = unary_dunder_map.find(op);
  if (it == unary_dunder_map.end())
    return nil_exprt();

  std::string class_name = class_name_of(operand_type);
  symbolt *method = op == "bool" ? truth_dunder(class_name)
                                 : find_dunder_method(class_name, it->second);
  if (!method)
    return nil_exprt();

  const code_typet &method_type = to_code_type(method->get_type());
  // A migrated instance is already a `Class*` self argument (pass through); a
  // by-value struct operand needs its address taken.
  exprt call = build_call_expr(
    *method, method_type.return_type(), {dunder_ref_arg(operand)});
  call.location() = loc;
  return op == "bool" ? dunder_result_truth(call, loc) : call;
}

/// The first of @p names that class @p cls of the main module has, when every
/// instance typed @p cls runs it: the class has no subclass and the method is
/// the program's own. Null otherwise.
symbolt *python_converter::own_text_method(
  const std::string &cls,
  std::initializer_list<const char *> names)
{
  if (
    json_utils::find_class((*ast_json)["body"], cls).empty() ||
    json_utils::has_subclass(cls, *ast_json))
    return nullptr;
  symbolt *method = nullptr;
  for (const char *name : names)
    if (!method)
      method = find_dunder_method(cls, name);
  // A model's __str__ (an exception's message, an enum member's name) is not
  // always what CPython prints.
  if (
    !method ||
    model_path::in_models(
      model_path::normalised(method->location.get_file().as_string())))
    return nullptr;
  // The __repr__ generated for a dataclass, at the line of its class, calls
  // repr(), which has no model.
  const std::string line = method->location.get_line().as_string();
  for (const nlohmann::json &stmt : (*ast_json)["body"])
    if (
      stmt["_type"] == "ClassDef" &&
      std::to_string(stmt["lineno"].get<int>()) == line)
      return nullptr;
  return method;
}

/// The call of the __str__, or else the __repr__, that str() of @p value runs,
/// when @p value is an instance of a class of the main module that has no
/// subclass, so that its type names its runtime class, and that method is
/// the program's own. Nil otherwise.
exprt python_converter::str_dunder_call(
  const exprt &value,
  const locationt &loc)
{
  const typet t = resolve_operand_type(value, symbol_table_, ns);
  if (
    !t.is_struct() || is_excluded_struct_tag(to_struct_type(t)) ||
    python_file() != main_python_filename())
    return nil_exprt();
  const symbolt *method =
    own_text_method(class_name_of(t), {"__str__", "__repr__"});
  if (!method)
    return nil_exprt();
  exprt call = build_call_expr(
    *method,
    to_code_type(method->get_type()).return_type(),
    {dunder_ref_arg(value)});
  call.location() = loc;
  return call;
}

/// The call of the getter that reads @p name off @p object, the value of
/// @p node, when @p name is a property of its class. Nil otherwise, and when
/// the class has a subclass, whose own getter the type of @p object would miss.
exprt python_converter::read_property(
  const exprt &object,
  const std::string &name,
  const nlohmann::json &node)
{
  const typet type = resolve_operand_type(object, symbol_table_, ns);
  if (is_converting_lhs || !type.is_struct())
    return nil_exprt();
  const std::string cls = class_name_of(type);
  if (
    !json_utils::is_property_method((*ast_json)["body"], cls, name) ||
    json_utils::has_subclass(cls, *ast_json))
    return nil_exprt();
  const symbolt *getter = find_dunder_method(cls, name);
  if (!getter)
    return nil_exprt();
  exprt call = build_call_expr(
    *getter,
    to_code_type(getter->get_type()).return_type(),
    {dunder_ref_arg(object)});
  call.location() = get_location_from_decl(node);
  return call;
}

/// The __repr__ of the instance that @p node, an element of a list display,
/// evaluates to, when the source fixes its class: a constructor call, or a name
/// bound once, to one. Null otherwise.
const symbolt *python_converter::exact_repr_method(const nlohmann::json &node)
{
  if (node["_type"] == "Name")
  {
    // The annotation pass writes each such assignment with an annotation.
    const nlohmann::json *binding =
      sole_binding(node["id"].get<std::string>(), "AnnAssign");
    return binding && (*binding)["target"]["_type"] == "Name" &&
               json_utils::is_named_call((*binding)["value"])
             ? exact_repr_method((*binding)["value"])
             : nullptr;
  }
  if (!json_utils::is_named_call(node))
    return nullptr;
  const std::string cls = node["func"]["id"].get<std::string>();
  if (
    !sole_binding(cls, "ClassDef") || !is_plain_user_class(cls) ||
    find_dunder_method(cls, "__new__") || rebinds_repr_attribute(*ast_json))
    return nullptr;
  const symbolt *method = own_text_method(cls, {"__repr__"});
  return method && to_code_type(method->get_type()).arguments().size() == 1
           ? method
           : nullptr;
}

/// Runs the __repr__ of each instance in @p list, converted from the list
/// display @p node, as the text of a list does (#13733). The ids stored in a
/// list do not tell classes apart, so unless the source fixes the class of
/// every element, none is run.
void python_converter::run_element_reprs(
  const exprt &list,
  const nlohmann::json &node)
{
  if (
    node.value("_type", "") != "List" || !list.is_symbol() ||
    !type_handler::is_list_type(list.type()) || !can_emit_operand_statement() ||
    python_file() != main_python_filename())
    return;

  std::vector<std::pair<size_t, const symbolt *>> methods;
  for (size_t i = 0; i < node["elts"].size(); ++i)
  {
    const nlohmann::json &element = node["elts"][i];
    if (element["_type"] == "Constant")
      continue;
    const symbolt *method = exact_repr_method(element);
    if (!method)
      return;
    methods.emplace_back(i, method);
  }

  const locationt loc = get_location_from_decl(node);
  const typet item_type =
    gen_pointer_type(type_handler_.get_list_element_type());
  for (const auto &[i, method] : methods)
  {
    exprt at_call = build_call_expr(
      *symbol_table_.find_symbol("c:@F@__ESBMC_list_at"),
      item_type,
      {list.type().is_pointer() ? list : build_address_of(list),
       from_integer(i, size_type())});
    at_call.location() = loc;
    const exprt item =
      string_handler_.bind_string_to_tmp(at_call, "$repr_item$", loc);
    const typet self_type =
      to_code_type(method->get_type()).arguments()[0].type();
    exprt call = build_call_expr(
      *method,
      to_code_type(method->get_type()).return_type(),
      {build_dereference(
        build_typecast(
          build_deref_member(item, "value", gen_pointer_type(empty_typet())),
          gen_pointer_type(self_type)),
        self_type)});
    call.location() = loc;
    add_instruction(convert_expression_to_code(call));
  }
}

/// The method Python reads an instance's truth from: its class's __bool__,
/// or else its __len__. Null when the class defines neither.
symbolt *python_converter::truth_dunder(const std::string &class_name)
{
  symbolt *method = find_dunder_method(class_name, "__bool__");
  return method ? method : find_dunder_method(class_name, "__len__");
}

/// The truth of @p result, what truth_dunder's method returned: a __bool__
/// result as it is, a __len__ result when it is not 0.
exprt python_converter::dunder_result_truth(
  const exprt &result,
  const locationt &location)
{
  if (is_bool_type(python_expr::scalar_probe_type(result.type())))
    return result;
  const exprt size =
    result.is_symbol() ? result : store_call_result(result, location, "len");
  return not_exprt(equality_exprt(size, gen_zero(size.type())));
}
