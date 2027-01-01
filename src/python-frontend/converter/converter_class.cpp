#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/json_utils.h>
#include <python-frontend/model_path.h>
#include <python-frontend/class/python_class_builder.h>
#include <python-frontend/dynamic_type/literal_divergence.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/string/string_builder.h>
#include <python-frontend/symbol_id.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/type/type_utils.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>
#include <util/irep/migrate.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>

#include <array>
#include <functional>
#include <set>
#include <unordered_map>
#include <unordered_set>

exprt python_converter::make_enum_member_struct_expr(
  const symbolt &int_sym,
  const std::string &class_name,
  const std::string &member_name)
{
  // Get the struct type for the enum class (e.g. tag-TrafficLight)
  const symbolt *type_sym = symbol_table_.find_symbol("tag-" + class_name);
  if (!type_sym || !is_struct_type(migrate_symbol_type(*type_sym)))
  {
    log_error("Enum class '{}' has no struct type in symbol table", class_name);
    abort();
  }

  const struct_typet &st = to_struct_type(type_sym->get_type());
  if (st.components().size() < 2)
  {
    log_error(
      "Enum class '{}' struct has fewer than 2 components (expected 'value' "
      "and 'name')",
      class_name);
    abort();
  }

  // Create (or reuse) a static char-array symbol for the member name string.
  // An alias names the member it is, so the two compare equal (#13045).
  const std::string name =
    python_frontend::enum_canonical_member(class_name, member_name, *ast_json);
  const std::string str_id =
    "py:" + current_python_file + "@C@" + class_name + "@_name_" + name;
  if (!symbol_table_.find_symbol(str_id))
  {
    exprt str_val = string_builder_->build_string_literal(name);
    symbolt str_sym;
    str_sym.id = str_id;
    str_sym.name = "_name_" + name;
    str_sym.set_value(migrate_expr(str_val));
    str_sym.set_type(str_sym.get_value2()->type);
    str_sym.static_lifetime = true;
    str_sym.is_extern = false;
    str_sym.file_local = true;
    symbol_table_.add(str_sym);
  }
  const symbolt *str_sym = symbol_table_.find_symbol(str_id);
  assert(str_sym);

  // name component: char* pointer to the first element of the name string,
  // &str_sym[0]. str_sym is a static char-array symbol, so the index source is
  // array-typed.
  const expr2tc name_ptr = address_of2tc(
    char_type2(),
    index2tc(char_type2(), symbol_expr2tc(*str_sym), gen_zero(index_type2())));

  // V.3: assemble the enum member struct { value, name } in IREP2 and
  // back-migrate once. Re-attach the struct type afterwards: migrate_type
  // does not carry the frontend struct's component attributes.
  std::vector<expr2tc> members{symbol_expr2tc(int_sym), name_ptr};
  exprt struct_val =
    migrate_expr_back(constant_struct2tc(migrate_type(st), members));
  struct_val.type() = st;
  return struct_val;
}

symbolt *python_converter::find_class_attribute_symbol(
  const std::string &class_name,
  const std::string &attr_name)
{
  auto lookup = [&](const std::string &cls) {
    symbol_id sid = create_symbol_id();
    sid.set_function("");
    sid.set_class(cls);
    sid.set_object(attr_name);
    symbolt *symbol =
      follow_retype_alias(symbol_table_.find_symbol(sid.to_string()));
    if (symbol)
      dynamic_type_handler_.resolve_read(symbol);
    return symbol;
  };

  if (symbolt *found = lookup(class_name))
    return found;

  // Not found in the direct class — walk base classes (Python MRO).
  auto class_node = json_utils::find_class((*ast_json)["body"], class_name);
  if (class_node.empty() || !class_node.contains("bases"))
    return nullptr;
  for (const auto &base_node : class_node["bases"])
  {
    if (!base_node.contains("id"))
      continue;
    if (symbolt *found = lookup(base_node["id"].get<std::string>()))
      return found;
  }
  return nullptr;
}

std::string
python_converter::extract_class_name_from_tag(const std::string &tag_name)
{
  if (tag_name.size() > 4 && tag_name.substr(0, 4) == "tag-")
    return tag_name.substr(4);
  return tag_name;
}

std::string
python_converter::create_normalized_self_key(const std::string &class_tag)
{
  std::string class_name = extract_class_name_from_tag(class_tag);
  return "self@" + class_name;
}

typet python_converter::clean_attribute_type(const typet &attr_type)
{
  typet clean_type = attr_type;
  type_utils::remove_member_name(clean_type);
  clean_type.remove("#location");
  clean_type.remove("#identifier");
  return clean_type;
}

std::string python_converter::attribute_list_id(
  const std::string &class_name,
  const std::string &attr) const
{
  if (const auto mro = class_mro(class_name))
    for (const std::string &cls : *mro)
      if (!json_utils::find_attr_annotation(*sole_binding(cls), attr).empty())
        return cls + "." + attr;
  return class_name + "." + attr;
}

exprt python_converter::attribute_member(
  const expr2tc &object,
  const typet &type,
  const std::string &attr) const
{
  exprt member = migrate_expr_back(member2tc(migrate_type(type), object, attr));
  if (type_handler::is_list_type(type))
    member.identifier(attribute_list_id(class_name_of(object->type), attr));
  return member;
}

exprt python_converter::create_member_expression(
  const symbolt &symbol,
  const std::string &attr_name,
  const typet &attr_type)
{
  typet clean_type = clean_attribute_type(attr_type);
  exprt source = symbol_exprt(symbol.id, symbol.get_type());

  // V.3: build the (optional) pointer dereference and the member access in
  // IREP2, back-migrated once at the legacy seam. Building dereference2tc
  // directly is byte-identical to migrating a staged legacy "dereference"
  // node, and avoids the extra round-trip.
  expr2tc s2;
  migrate_expr(source, s2);
  typet source_type = source.type();
  if (source_type.is_pointer())
  {
    source_type = source_type.subtype();
    s2 = dereference2tc(migrate_type(source_type), s2);
  }
  if (source_type.id() == "symbol")
    source_type = ns.follow(source_type);
  if (!source_type.is_struct() && !source_type.is_union())
    return gen_zero(clean_type);

  return attribute_member(s2, clean_type, attr_name);
}

// Register instance attribute in maps
void python_converter::register_instance_attribute(
  const std::string &symbol_id,
  const std::string &attr_name,
  const std::string &var_name,
  const std::string &class_tag)
{
  // Add to regular instance attribute map
  instance_attr_map[symbol_id].insert(attr_name);
  if (block_nesting_ == function_body_depth_ + 1)
    certain_instance_attrs_[symbol_id].insert(attr_name);

  // For 'self' parameters, also track with normalized key for cross-method
  // access
  if (var_name == "self")
  {
    std::string normalized_key = create_normalized_self_key(class_tag);
    instance_attr_map[normalized_key].insert(attr_name);
  }
}

bool python_converter::is_instance_attribute(
  const std::string &symbol_id,
  const std::string &attr_name,
  const std::string &var_name,
  const std::string &class_tag)
{
  // Check regular per-symbol lookup
  auto it = instance_attr_map.find(symbol_id);
  if (
    it != instance_attr_map.end() &&
    it->second.find(attr_name) != it->second.end())
    return true;

  // For 'self' parameters, check normalized key for cross-method access
  if (var_name == "self")
  {
    std::string normalized_key = create_normalized_self_key(class_tag);
    auto self_it = instance_attr_map.find(normalized_key);
    if (self_it != instance_attr_map.end())
      return self_it->second.find(attr_name) != self_it->second.end();
  }

  return false;
}

// `value`, or every value assigned to the local it names when plain
// assignments are all of that local's bindings in `method` (#9073).
static std::vector<const nlohmann::json *>
assigned_values(const nlohmann::json &value, const nlohmann::json &method)
{
  if (!value.is_object() || value.value("_type", "") != "Name")
    return {&value};
  const std::string name = value["id"].get<std::string>();
  std::vector<const nlohmann::json *> values;
  json_utils::collect_plain_assigned_values(
    method["body"], name, values, /*stop_at_nested_scopes=*/true);
  if (
    values.empty() ||
    values.size() != json_utils::count_name_bindings(method, name))
    return {&value};
  return values;
}

typet python_converter::shared_tuple_struct(
  const nlohmann::json &value,
  const nlohmann::json &method,
  const std::unordered_map<std::string, nlohmann::json> &param_annotations)
{
  const auto values = assigned_values(value, method);
  // `self.pos = pos` with `pos: tuple[int, int]`, as the annotator also
  // writes from the call sites, and never rebound: the parameter's shape.
  const auto param = value.is_object()
                       ? param_annotations.find(value.value("id", ""))
                       : param_annotations.end();
  if (values.front() == &value && param != param_annotations.end())
  {
    const typet type = get_type_from_annotation(param->second, value);
    return tuple_handler_->is_tuple_type(type) ? type : empty_typet();
  }
  const typet shape =
    infer_tuple_struct_from_value(*values.front(), param_annotations);
  for (auto it = std::next(values.begin()); it != values.end(); ++it)
    if (infer_tuple_struct_from_value(**it, param_annotations) != shape)
      return empty_typet();
  return shape;
}

// Whether gen_ctor builds this class's constructor, which seeds each class
// attribute into the instance: no __init__ of its own and no base class.
static bool seeds_class_attributes(const nlohmann::json &class_node)
{
  if (
    class_node.empty() ||
    !class_node.value("bases", nlohmann::json::array()).empty())
    return false;
  for (const auto &stmt : class_node["body"])
    if (
      stmt.value("_type", "") == "FunctionDef" &&
      stmt.value("name", "") == "__init__")
      return false;
  return true;
}

// Whether any statement under @p node assigns `class_name.attr_name`.
static bool rebinds_class_attribute(
  const nlohmann::json &node,
  const std::string &class_name,
  const std::string &attr_name)
{
  if (
    node.is_object() && node.value("_type", "") == "Attribute" &&
    node.value("attr", "") == attr_name && node.contains("value") &&
    node["value"].value("_type", "") == "Name" &&
    node["value"].value("id", "") == class_name && node.contains("ctx") &&
    node["ctx"].value("_type", "") != "Load")
    return true;
  for (const auto &child : node)
    if (
      child.is_structured() &&
      rebinds_class_attribute(child, class_name, attr_name))
      return true;
  return false;
}

// Whether some statement under @p node stores `x.attr` through a name other
// than `self` and @p class_name.
static bool stores_attribute_outside(
  const nlohmann::json &node,
  const std::string &class_name,
  const std::string &attr_name)
{
  if (
    node.is_object() && node.value("_type", "") == "Attribute" &&
    node.value("attr", "") == attr_name && node.contains("ctx") &&
    node["ctx"].value("_type", "") != "Load")
  {
    const std::string receiver = node["value"].value("id", "");
    if (receiver != "self" && receiver != class_name)
      return true;
  }
  for (const auto &child : node)
    if (
      child.is_structured() &&
      stores_attribute_outside(child, class_name, attr_name))
      return true;
  return false;
}

// The class attributes of @p class_node that code outside the class stores on
// an instance. An instance that skipped the store reads the class attribute as
// it is then, not as the constructor seeded it, so each needs a presence flag
// (#8267).
std::vector<std::string> python_converter::outside_stored_class_attrs(
  const nlohmann::json &class_node) const
{
  const std::string class_name = class_node.value("name", "");
  std::vector<std::string> attrs;
  for (const auto &stmt : class_node["body"])
  {
    const std::string attr = stmt.value("_type", "") == "AnnAssign"
                               ? stmt["target"].value("id", "")
                               : "";
    if (
      !attr.empty() &&
      (!seeds_class_attributes(class_node) ||
       rebinds_class_attribute(*ast_json, class_name, attr)) &&
      stores_attribute_outside(*ast_json, class_name, attr))
      attrs.push_back(attr);
  }
  return attrs;
}

void python_converter::reject_maybe_unset_instance_attr(
  bool instance_written,
  const symbolt &symbol,
  const std::string &var_name,
  const std::string &attr_name,
  const std::string &obj_type_name)
{
  // self and parameters are written in other functions, so this function's
  // spine says nothing about them.
  if (!instance_written || var_name == "self" || symbol.is_parameter)
    return;
  auto certain = certain_instance_attrs_.find(symbol.id.as_string());
  if (
    certain != certain_instance_attrs_.end() &&
    certain->second.count(attr_name))
    return;

  const std::string class_name = extract_class_name_from_tag(obj_type_name);
  symbol_id class_sid = create_symbol_id();
  class_sid.set_function("");
  class_sid.set_class(class_name);
  class_sid.set_object(attr_name);
  if (!symbol_table_.find_symbol(class_sid.to_string()))
    return;
  const symbolt *tag = symbol_table_.find_symbol(obj_type_name);
  if (
    tag && tag->get_type().is_struct() &&
    to_struct_type(tag->get_type()).has_component(attr_name + "$set"))
    return;

  // The generated constructor seeds the field with the class body's value,
  // which is right until something rebinds the class attribute.
  const nlohmann::json class_node =
    json_utils::find_class((*ast_json)["body"], class_name);
  if (
    seeds_class_attributes(class_node) &&
    !rebinds_class_attribute(*ast_json, class_name, attr_name))
    return;

  throw std::runtime_error(
    "Unsupported: '" + var_name + "." + attr_name +
    "' is read after an instance write that may not have run, and the class "
    "also has '" +
    attr_name + "'");
}

using json_utils::is_name;

static bool is_load(const nlohmann::json &node)
{
  return node.contains("ctx") && node["ctx"].value("_type", "") == "Load";
}

// Whether `name` is read under @p node other than as the object of `name.x`.
static bool
escapes_as_object(const nlohmann::json &node, const std::string &name)
{
  if (node.is_object())
  {
    if (node.value("_type", "") == "Attribute" && is_name(node["value"], name))
      return false;
    if (is_name(node, name) && is_load(node))
      return true;
  }
  for (const auto &child : node)
    if (child.is_structured() && escapes_as_object(child, name))
      return true;
  return false;
}

// Whether class `name` is read under @p node other than as a constructor
// callee, a base in a class definition or an annotation.
static bool
escapes_as_class(const nlohmann::json &node, const std::string &name)
{
  if (is_name(node, name) && is_load(node))
    return true;
  const std::string kind = node.is_object() ? node.value("_type", "") : "";
  for (const auto &[key, child] : node.items())
  {
    const bool skipped =
      (kind == "Call" && key == "func" && is_name(child, name)) ||
      (kind == "ClassDef" && key == "bases") || key == "annotation" ||
      key == "returns";
    if (!skipped && child.is_structured() && escapes_as_class(child, name))
      return true;
  }
  return false;
}

// Whether objects of @p class_node get attributes only from plain stores: no
// decorator, metaclass, attribute hook or custom __new__, and no method lets
// its first parameter escape.
static bool has_plain_attributes(const nlohmann::json &class_node)
{
  static const std::set<std::string> hooks = {
    "__getattr__", "__getattribute__", "__setattr__", "__new__"};
  if (!class_node["decorator_list"].empty() || !class_node["keywords"].empty())
    return false;
  for (const auto &stmt : class_node["body"])
  {
    if (stmt.value("_type", "") != "FunctionDef")
      continue;
    if (hooks.count(stmt["name"].get<std::string>()))
      return false;
    const auto &params = stmt["args"]["args"];
    if (
      !params.empty() &&
      escapes_as_object(stmt["body"], params[0]["arg"].get<std::string>()))
      return false;
  }
  return true;
}

// Appends @p class_name and its bases, all user classes of plain attributes;
// false when one is not.
static bool collect_plain_hierarchy(
  const nlohmann::json &module,
  const std::string &class_name,
  std::vector<nlohmann::json> &classes)
{
  if (class_name == "object")
    return true;
  const nlohmann::json class_node =
    json_utils::find_class(module["body"], class_name);
  if (
    class_node.empty() || classes.size() > 16 ||
    !has_plain_attributes(class_node))
    return false;
  classes.push_back(class_node);
  for (const auto &base : class_node["bases"])
    if (
      base.value("_type", "") != "Name" ||
      !collect_plain_hierarchy(module, base["id"], classes))
      return false;
  return true;
}

static std::size_t count_constructions(
  const nlohmann::json &node,
  const std::string &var,
  const std::string &class_name)
{
  std::size_t n = 0;
  const nlohmann::json *value = json_utils::plain_assigned_value(node, var);
  if (
    value && value->value("_type", "") == "Call" &&
    is_name((*value)["func"], class_name))
    ++n;
  for (const auto &child : node)
    if (child.is_structured())
      n += count_constructions(child, var, class_name);
  return n;
}

static void
collect_parameter_names(const nlohmann::json &node, std::set<std::string> &out)
{
  if (node.is_object() && node.value("_type", "") == "arg")
    out.insert(node["arg"].get<std::string>());
  for (const auto &child : node)
    if (child.is_structured())
      collect_parameter_names(child, out);
}

// Whether @p node stores, deletes or reflects on `attr` through anything but
// a name outside @p risky, or uses a builtin that can set attributes.
static bool may_set_attr(
  const nlohmann::json &node,
  const std::string &attr,
  const std::set<std::string> &risky)
{
  static const std::set<std::string> reflective_names = {
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "exec",
    "eval",
    "__import__"};
  static const std::set<std::string> reflective_attrs = {
    "__dict__", "__class__", "__setattr__"};
  if (node.is_object() && node.value("_type", "") == "Name")
    return reflective_names.count(node.value("id", "")) > 0;
  if (node.is_object() && node.value("_type", "") == "Attribute")
  {
    const std::string name = node.value("attr", "");
    if (reflective_attrs.count(name))
      return true;
    const nlohmann::json &object = node["value"];
    if (
      name == attr && !is_load(node) &&
      (object.value("_type", "") != "Name" ||
       risky.count(object["id"].get<std::string>())))
      return true;
  }
  for (const auto &child : node)
    if (child.is_structured() && may_set_attr(child, attr, risky))
      return true;
  return false;
}

// Whether no store can have given `attr_name` to the object that `var_name`,
// bound only to `class_name(...)` calls, names.
bool python_converter::attr_never_set_on(
  const std::string &var_name,
  const std::string &class_name,
  const std::string &attr_name)
{
  const nlohmann::json &module = *ast_json;
  std::vector<nlohmann::json> classes;
  if (!collect_plain_hierarchy(module, class_name, classes))
    return false;

  const std::size_t bindings =
    json_utils::count_name_bindings(module, var_name);
  if (
    bindings == 0 ||
    bindings != count_constructions(module, var_name, class_name) ||
    escapes_as_object(module, var_name))
    return false;

  std::set<std::string> risky = {var_name};
  collect_parameter_names(module, risky);
  for (const auto &class_node : classes)
  {
    const std::string name = class_node["name"].get<std::string>();
    if (
      json_utils::count_name_bindings(class_node["body"], attr_name) ||
      escapes_as_class(module, name))
      return false;
    risky.insert(name);
  }
  return !may_set_attr(module, attr_name, risky);
}

bool python_converter::instance_may_have_attr(
  const struct_typet &class_type,
  const symbolt &symbol,
  const std::string &var_name,
  const std::string &obj_type_name,
  const std::string &attr_name)
{
  if (!class_type.has_component(attr_name))
    return false;
  return var_name == "self" || symbol.is_parameter ||
         !attr_never_set_on(
           var_name, extract_class_name_from_tag(obj_type_name), attr_name);
}

void python_converter::copy_instance_attributes(
  const std::string &src_obj_id,
  const std::string &target_obj_id)
{
  auto src_attrs = instance_attr_map.find(src_obj_id);

  if (src_attrs != instance_attr_map.end())
  {
    std::set<std::string> &target_attrs = instance_attr_map[target_obj_id];
    target_attrs.insert(src_attrs->second.begin(), src_attrs->second.end());
  }

  auto certain = certain_instance_attrs_.find(src_obj_id);
  if (certain != certain_instance_attrs_.end())
    certain_instance_attrs_[target_obj_id].insert(
      certain->second.begin(), certain->second.end());
}

void python_converter::update_instance_from_self(
  const std::string &class_name,
  const std::string &func_name,
  const std::string &obj_symbol_id)
{
  symbol_id sid(current_python_file, class_name, func_name);
  sid.set_object("self");
  copy_instance_attributes(sid.to_string(), obj_symbol_id);
}

/// The struct a `self` argument or parameter of type \p t points to, or null.
static const struct_typet *self_struct(const typet &t, const namespacet &ns)
{
  if (!t.is_pointer())
    return nullptr;
  const typet &pointee = ns.follow(t.subtype());
  return pointee.is_struct() ? &to_struct_type(pointee) : nullptr;
}

static const code_function_callt *as_function_call(const exprt &e)
{
  return e.is_code() && to_code(e).get_statement() == "function_call"
           ? &to_code_function_call(to_code(e))
           : nullptr;
}

static const symbolt *
called_function(const code_function_callt &call, const contextt &symbols)
{
  const symbolt *callee = call.function().is_symbol()
                            ? symbols.find_symbol(call.function().identifier())
                            : nullptr;
  return callee && is_code_type(migrate_symbol_type(*callee)) ? callee
                                                              : nullptr;
}

/// The call's first argument with its casts stripped, or nil.
static exprt call_receiver(const code_function_callt &call)
{
  exprt arg = call.arguments().empty() ? exprt() : call.arguments().front();
  while (arg.id() == "typecast")
    arg = arg.op0();
  return arg;
}

static bool is_member_through(const exprt &e, const irep_idt &self)
{
  return e.id() == "member" && e.op0().id() == "dereference" &&
         e.op0().op0().is_symbol() && e.op0().op0().identifier() == self;
}

static void collect_self_members(
  const exprt &body,
  const irep_idt &self,
  const contextt &symbols,
  std::set<irep_idt> &visited,
  std::set<irep_idt> &names);

/// The attributes \p method reads or writes through its first parameter.
static void collect_method_self_members(
  const symbolt &method,
  const contextt &symbols,
  std::set<irep_idt> &visited,
  std::set<irep_idt> &names)
{
  const auto &params = to_code_type(method.get_type()).arguments();
  if (!params.empty())
    collect_self_members(
      method.get_value(),
      params.front().get_identifier(),
      symbols,
      visited,
      names);
}

/// The attributes \p body reads or writes through the pointer \p self,
/// including in the methods it passes \p self on to.
static void collect_self_members(
  const exprt &body,
  const irep_idt &self,
  const contextt &symbols,
  std::set<irep_idt> &visited,
  std::set<irep_idt> &names)
{
  if (is_member_through(body, self))
    names.insert(body.component_name());
  if (const code_function_callt *call = as_function_call(body))
  {
    const exprt arg = call_receiver(*call);
    const symbolt *callee = called_function(*call, symbols);
    if (
      arg.is_symbol() && arg.identifier() == self && callee &&
      visited.insert(callee->id).second)
      collect_method_self_members(*callee, symbols, visited, names);
  }
  for (const exprt &op : body.operands())
    collect_self_members(op, self, symbols, visited, names);
}

static std::optional<std::size_t>
component_index(const struct_typet &st, const irep_idt &name)
{
  const auto &comps = st.components();
  for (std::size_t i = 0; i < comps.size(); ++i)
    if (comps[i].get_name() == name)
      return i;
  return std::nullopt;
}

static bool same_slot(
  const struct_typet &own,
  const struct_typet &given,
  const irep_idt &name)
{
  const auto at = component_index(given, name);
  return at && at == component_index(own, name);
}

static std::runtime_error misaligned_call_error(
  const code_function_callt &call,
  const symbolt &callee,
  const struct_typet &own,
  const struct_typet &given,
  const irep_idt &name)
{
  const std::string cls = struct_name_of(own).as_string();
  const std::string method =
    callee.name == cls ? "__init__" : callee.name.as_string();
  return std::runtime_error(
    call.location().as_string() + ": calling " + cls + "." + method +
    " on an instance of " + struct_name_of(given).as_string() + ", whose '" +
    name.as_string() + "' is not where " + cls + " keeps it, is not supported");
}

void python_converter::refuse_misaligned_self_call(
  const code_function_callt &call,
  const namespacet &ns) const
{
  const symbolt *callee = called_function(call, symbol_table_);
  if (!callee)
    return;
  const code_typet::argumentst &params =
    to_code_type(callee->get_type()).arguments();
  if (params.empty() || params.front().get_base_name() != "self")
    return;
  const struct_typet *own = self_struct(params.front().type(), ns);
  const struct_typet *given = self_struct(call_receiver(call).type(), ns);
  if (!own || !given)
    return;
  const irep_idt own_name = struct_name_of(*own);
  const irep_idt given_name = struct_name_of(*given);
  if (own_name == given_name)
    return;
  const auto mro = class_mro(given_name.as_string());
  if (
    !mro ||
    std::find(mro->begin(), mro->end(), own_name.as_string()) == mro->end())
    return;

  std::set<irep_idt> visited{callee->id}, accessed;
  collect_method_self_members(*callee, symbol_table_, visited, accessed);
  for (const irep_idt &name : accessed)
    if (!same_slot(*own, *given, name))
      throw misaligned_call_error(call, *callee, *own, *given, name);
}

/// A method receives an instance of a subclass as a pointer to its own class,
/// so it reads and writes that instance at its own class's field offsets.
/// Under multiple inheritance only the first base's fields lead the subclass;
/// a method of a later base would touch another attribute's slot and prove a
/// wrong result, so refuse the call instead (#8408).
void python_converter::refuse_misaligned_self_calls() const
{
  const namespacet ns(symbol_table_);
  std::function<void(const exprt &)> visit = [&](const exprt &e) {
    for (const exprt &op : e.operands())
      visit(op);
    if (const code_function_callt *call = as_function_call(e))
      refuse_misaligned_self_call(*call, ns);
  };
  symbol_table_.foreach_operand_in_order([&](const symbolt &s) {
    if (is_code_type(migrate_symbol_type(s)))
      visit(s.get_value());
  });
}

// Record `owner` for each `class_name(...)` call under `node` whose argument
// `param_idx` is `self`. Nested scopes are skipped: `self` may name another
// object there.
static void collect_self_ctor_args(
  const nlohmann::json &node,
  const std::string &class_name,
  size_t param_idx,
  const std::string &owner,
  std::set<std::string> &classes)
{
  if (node.is_array())
  {
    for (const auto &child : node)
      collect_self_ctor_args(child, class_name, param_idx, owner, classes);
    return;
  }
  if (!node.is_object())
    return;
  const std::string kind = node.value("_type", "");
  if (kind == "FunctionDef" || kind == "Lambda" || kind == "ClassDef")
    return;
  if (
    kind == "Call" && node["func"].value("id", "") == class_name &&
    node.contains("args") && param_idx < node["args"].size() &&
    node["args"][param_idx].value("_type", "") == "Name" &&
    node["args"][param_idx].value("id", "") == "self")
    classes.insert(owner);
  for (const auto &child : node)
    collect_self_ctor_args(child, class_name, param_idx, owner, classes);
}

// The type `self` gives `class_name`'s constructor argument `param_idx` when
// a method of some class passes it, as in `Square(self, p)` inside a `Board`
// method (#8510): `tag-Owner*` for one such class, Any for several, unset for
// none.
static typet self_ctor_arg_type(
  const std::vector<const nlohmann::json *> &module_bodies,
  const std::string &class_name,
  int param_idx)
{
  std::set<std::string> classes;
  for (const auto *body : module_bodies)
    for (const auto &cls : *body)
    {
      if (cls.value("_type", "") != "ClassDef")
        continue;
      for (const auto &m : cls["body"])
        if (
          m.value("_type", "") == "FunctionDef" && !m["args"]["args"].empty() &&
          m["args"]["args"][0].value("arg", "") == "self")
          collect_self_ctor_args(
            m["body"],
            class_name,
            param_idx,
            cls["name"].get<std::string>(),
            classes);
    }
  if (classes.empty())
    return typet();
  if (classes.size() > 1)
    return any_type();
  return gen_pointer_type(symbol_typet("tag-" + *classes.begin()));
}

// The tagged type for an attribute set from a constructor parameter that
// call sites feed a dynamically-typed name, else what `self` passed as that
// argument gives it.
typet python_converter::ctor_param_attr_type(
  const std::vector<const nlohmann::json *> &module_bodies,
  const std::string &class_name,
  const std::string &param_name,
  int param_idx) const
{
  return try_infer_dynamic_param_type(
           class_name + ".__init__", param_name, param_idx + 1)
           ? type_handler_.get_tagged_object_type()
           : self_ctor_arg_type(module_bodies, class_name, param_idx);
}

typet python_converter::infer_attr_type_from_usage(
  const std::string &class_name,
  const std::string &attr_name)
{
  const auto &module_body = (*ast_json)["body"];

  // Predicate: a typet produced by the helpers below is "unset" if it was
  // default-constructed (empty id) or explicitly nil. Either form means
  // the caller had no type information to offer.
  auto unset = [](const typet &ty) {
    return ty.id().as_string().empty() || ty.is_nil();
  };

  // Build a variable-to-class map from module-level assignments. Covers:
  //   <Name> = <Cls>(...)    — direct instantiation
  //   <Name> = <other Name>  — single-hop alias to a known instance
  // On conflicting class for the same variable (shadowing / reassignment to a
  // different class), permanently tombstone the name so that later writes
  // never silently reattach a wrong class — erasure alone is not enough
  // because a third assignment could re-insert the variable.
  std::unordered_map<std::string, std::string> var_to_class;
  std::unordered_set<std::string> conflicted_vars;
  auto record_var = [&](const std::string &name, const std::string &cls) {
    if (conflicted_vars.count(name))
      return;
    auto it = var_to_class.find(name);
    if (it == var_to_class.end())
      var_to_class.emplace(name, cls);
    else if (it->second != cls)
    {
      var_to_class.erase(it);
      conflicted_vars.insert(name);
    }
  };
  // (Re)build var_to_class/conflicted_vars from the statements in `body`.
  // Used for the module body and, in the function-body fallback below, for
  // each top-level function body in turn (locals must not leak across scopes).
  auto populate_var_map = [&](const nlohmann::json &body) {
    var_to_class.clear();
    conflicted_vars.clear();
    for (const auto &stmt : body)
    {
      auto [t, v] = dynamic_type_detail::assign_target_value(stmt);
      if (
        !t || !v || !t->is_object() || t->value("_type", "") != "Name" ||
        !t->contains("id") || !v->is_object())
        continue;
      const std::string &vk = v->value("_type", "");
      const std::string var_name = (*t)["id"].get<std::string>();
      if (vk == "Call")
      {
        const auto &f = (*v)["func"];
        if (f.is_object() && f.value("_type", "") == "Name" && f.contains("id"))
          record_var(var_name, f["id"].get<std::string>());
      }
      else if (vk == "Name" && v->contains("id"))
      {
        auto alias_it = var_to_class.find(v->at("id").get<std::string>());
        if (alias_it != var_to_class.end())
          record_var(var_name, alias_it->second);
      }
    }
  };

  // Resolve a class name to a pointer-to-struct type. Uses symbol_typet so
  // the struct is resolved lazily via ns.follow() at use time — capturing
  // sym->type directly would snapshot a possibly incomplete struct layout.
  auto cls_ptr = [&](const std::string &cls) -> typet {
    if (!json_utils::is_class(cls, *ast_json))
      return typet();
    return gen_pointer_type(symbol_typet("tag-" + cls));
  };

  // Cheap static-type inference for an RHS JSON node.
  auto infer_rhs = [&](const nlohmann::json &rhs) -> typet {
    if (!rhs.is_object())
      return typet();
    const std::string k = rhs.value("_type", "");
    const typet array_type = numpy_call_type(rhs);
    if (!unset(array_type))
      return array_type;
    if (
      k == "Call" && rhs["func"].is_object() &&
      rhs["func"].value("_type", "") == "Name" && rhs["func"].contains("id"))
      return cls_ptr(rhs["func"]["id"].get<std::string>());
    if (k == "Name" && rhs.contains("id"))
    {
      auto it = var_to_class.find(rhs["id"].get<std::string>());
      if (it != var_to_class.end())
        return cls_ptr(it->second);
    }
    return typet();
  };

  // Scan `stmts` for `<base>.<attr_name> = <rhs>` where `base` satisfies
  // `base_ok` and `rhs` yields a concrete type. Walk every hit so that
  // mutually inconsistent assignments (e.g. `n1.next = node; n1.next = other`)
  // fall back to any_type() rather than silently adopting the first type.
  auto scan =
    [&](
      const nlohmann::json &stmts,
      const std::function<bool(const std::string &)> &base_ok) -> typet {
    typet first;
    for (const auto &stmt : stmts)
    {
      auto [t, v] = dynamic_type_detail::assign_target_value(stmt);
      if (
        !t || !v || !json_utils::is_attribute_named(*t, attr_name) ||
        !json_utils::is_name((*t)["value"]) ||
        !base_ok((*t)["value"]["id"].get<std::string>()))
        continue;
      typet r = infer_rhs(*v);
      if (unset(r))
        continue;
      if (unset(first))
        first = r;
      else if (first != r)
        return typet();
    }
    return first;
  };

  auto is_instance = [&](const std::string &name) {
    auto it = var_to_class.find(name);
    return it != var_to_class.end() && it->second == class_name;
  };

  // Preferred: module-level `<var>.<attr> = <rhs>` where <var> is a known
  // instance of class_name (handles `n1.next = n2` after `n1 = Node(1)`), in
  // this module, then in the entry module, which sets the attributes of an
  // imported class such as an operational model's (`clf.coef_ =
  // np.array(...)`). A store is probed in its own module, where its names
  // resolve.
  const std::array<const nlohmann::json *, 2> store_modules{
    ast_json, entry_ast_ != ast_json ? entry_ast_ : nullptr};
  for (const nlohmann::json *module : store_modules)
  {
    if (!module)
      continue;
    const typet t = with_ast(module, [&]() {
      populate_var_map((*module)["body"]);
      return scan((*module)["body"], is_instance);
    });
    if (!unset(t))
      return t;
  }
  populate_var_map(module_body);

  // Cross-module inference sources. A class and the code that constructs it can
  // live in different modules: e.g. `Node` is defined in node.py while the
  // calls `n2 = Node(2, n1)` are in the importing main.py. The struct type is
  // built while converting the *defining* module, where the call sites are not
  // the current module_body. Gather every reachable module body — the entry
  // module (entry_ast_), every imported module (module_ast_pool_), and the
  // current module — deduplicated by address, so both the class definition and
  // its constructor call sites are visible regardless of which module is
  // current. Without this, an imported class's __init__-parameter attributes
  // stay any_type() and nested reads inside functions abort ("Cannot resolve
  // nested attribute"), e.g. quixbugs detect_cycle's
  // `node.successor.successor`.
  const std::vector<const nlohmann::json *> module_bodies =
    reachable_module_bodies();

  // Locate the class definition across all reachable modules. Accept only an
  // unambiguous single definition; if two modules define the same class name,
  // don't guess (return null → attribute falls back to any_type()).
  auto resolve_class_def = [&]() -> nlohmann::json {
    nlohmann::json found;
    for (const auto *b : module_bodies)
    {
      nlohmann::json c = json_utils::find_class(*b, class_name);
      if (c.is_null())
        continue;
      if (!found.is_null() && found != c)
        return nlohmann::json(); // defined in 2+ modules — don't guess
      found = std::move(c);
    }
    return found;
  };

  // Fallback: `self.<attr> = <rhs>` inside the class's own methods. Unify
  // across all methods so that two methods assigning different classes to
  // the same attribute fall back to any_type() rather than returning
  // whichever is encountered first.
  const nlohmann::json cls_node = resolve_class_def();
  if (!cls_node.is_null() && cls_node.contains("body"))
  {
    typet unified;
    for (const auto &m : cls_node.at("body"))
    {
      if (
        !m.is_object() || m.value("_type", "") != "FunctionDef" ||
        !m.contains("body"))
        continue;
      typet r =
        scan(m["body"], [](const std::string &n) { return n == "self"; });
      if (unset(r))
        continue;
      if (unset(unified))
        unified = r;
      else if (unified != r)
        return typet();
    }
    if (!unset(unified))
      return unified;
  }

  // Last fallback: when ``self.<attr> = <param>`` appears inside __init__ and
  // no module-level reassignment to `<attr>` exists, the field's runtime
  // type is determined by what callers pass for that parameter.  Find the
  // parameter index in __init__'s signature, then unify the type of the
  // matching positional argument across all module-level constructor calls
  // ``Y = class_name(arg0, ..., argK, ...)``.  Handles linked-list /
  // tree patterns where successor pointers are set at construction time
  // (``n2 = Node(2, n1)``) rather than via post-init assignment.
  if (!cls_node.is_null() && cls_node.contains("body"))
  {
    // 1. Locate __init__ and its parameter list.
    const nlohmann::json *init_args = nullptr;
    const nlohmann::json *init_body = nullptr;
    for (const auto &m : cls_node.at("body"))
    {
      if (
        m.is_object() && m.value("_type", "") == "FunctionDef" &&
        m.value("name", "") == "__init__" && m.contains("args") &&
        m["args"].is_object() && m["args"].contains("args") &&
        m.contains("body"))
      {
        init_args = &m["args"]["args"];
        init_body = &m["body"];
        break;
      }
    }
    if (init_args && init_body)
    {
      // 2. Find the parameter name on the RHS of ``self.<attr> = <name>``.
      std::string param_name;
      for (const auto &stmt : *init_body)
      {
        auto [t, v] = dynamic_type_detail::assign_target_value(stmt);
        if (
          !t || !v || !json_utils::is_attribute_named(*t, attr_name) ||
          !json_utils::is_name((*t)["value"], "self"))
          continue;
        if (
          v->is_object() && v->value("_type", "") == "Name" &&
          v->contains("id"))
        {
          param_name = (*v)["id"].get<std::string>();
          break;
        }
      }
      // 3. Map the parameter name to its positional index (skipping self).
      int param_idx = -1;
      if (!param_name.empty())
      {
        int idx = 0;
        for (const auto &a : *init_args)
        {
          if (
            a.is_object() && a.contains("arg") &&
            a["arg"].get<std::string>() != "self")
          {
            if (a["arg"].get<std::string>() == param_name)
            {
              param_idx = idx;
              break;
            }
            ++idx;
          }
        }
      }
      // 4. Scan top-level constructor calls across every reachable module and
      // unify arg-K's type. A call's Name arguments (e.g. `n1` in
      // `Node(2, n1)`) resolve against the var-map of the module the call lives
      // in, so rebuild var_to_class per body before scanning it.
      if (param_idx >= 0)
      {
        typet ctor_unified = ctor_param_attr_type(
          module_bodies, class_name, param_name, param_idx);
        for (const auto *b : module_bodies)
        {
          populate_var_map(*b);
          for (const auto &stmt : *b)
          {
            auto [t, v] = dynamic_type_detail::assign_target_value(stmt);
            if (!v || !v->is_object() || v->value("_type", "") != "Call")
              continue;
            const auto &f = (*v)["func"];
            if (
              !f.is_object() || f.value("_type", "") != "Name" ||
              f.value("id", "") != class_name)
              continue;
            if (!v->contains("args") || !(*v)["args"].is_array())
              continue;
            const auto &call_args = (*v)["args"];
            if (param_idx >= static_cast<int>(call_args.size()))
              continue;
            typet arg_t = infer_rhs(call_args[param_idx]);
            if (unset(arg_t))
              continue;
            if (unset(ctor_unified))
              ctor_unified = arg_t;
            else if (ctor_unified != arg_t)
              return typet();
          }
        }
        if (!unset(ctor_unified))
          return ctor_unified;
      }
    }
  }
  // Note: var_to_class now reflects the last body scanned above. The only
  // remaining consumer (the function-local fallback) re-populates it per
  // function, so this leftover state is never observed.

  // Fallback: `<local>.<attr> = <rhs>` inside an ordinary top-level function,
  // where `<local>` is a function-local instance of class_name (e.g.
  // `def setup(): n1 = Node(1); n1.next = Node(2)`). The earlier scans only
  // cover module-level and `self.` assignments, so an attribute written only
  // via a local in a helper stayed any_type() — and a nested read of it
  // (`x.attr.field`) then aborted in converter_expr ("Cannot resolve nested
  // attribute"). Each function is scanned with
  // its own var-map (locals never leak across functions), and the result is
  // unified across all functions so conflicting assignments collapse to
  // any_type() — same soundness rule as the module/method scans. Runs last
  // because it rebuilds var_to_class, which the fallbacks above still rely on.
  // As for the module-level stores, the entry module's functions are scanned
  // too, in that module: they set an imported class's attributes.
  {
    typet fn_unified;
    for (const nlohmann::json *module : store_modules)
    {
      if (!module)
        continue;
      for (const auto &fn : (*module)["body"])
      {
        if (
          !fn.is_object() || fn.value("_type", "") != "FunctionDef" ||
          !fn.contains("body") || !fn["body"].is_array())
          continue;
        const typet r = with_ast(module, [&]() {
          populate_var_map(fn["body"]);
          return scan(fn["body"], is_instance);
        });
        if (unset(r))
          continue;
        if (unset(fn_unified))
          fn_unified = r;
        else if (fn_unified != r)
          return typet();
      }
    }
    if (!unset(fn_unified))
      return fn_unified;
  }

  return typet();
}

std::vector<const nlohmann::json *>
python_converter::reachable_module_bodies() const
{
  std::vector<const nlohmann::json *> module_bodies;
  auto add_body = [&](const nlohmann::json &mod) {
    if (!mod.is_object() || !mod.contains("body") || !mod["body"].is_array())
      return;
    const nlohmann::json *b = &mod["body"];
    for (const auto *seen : module_bodies)
      if (seen == b)
        return;
    module_bodies.push_back(b);
  };
  add_body(*ast_json);
  if (entry_ast_)
    add_body(*entry_ast_);
  for (const auto &kv : module_ast_pool_)
    add_body(kv.second);
  return module_bodies;
}

namespace
{
using json_utils::is_attribute_named;

/// The value `n` stores into an attribute named `attr_name`, if `n` is a
/// single-target assignment to one; nullptr otherwise.
const nlohmann::json *
attribute_store_value(const nlohmann::json &n, const std::string &attr_name)
{
  const std::string kind = n.value("_type", "");
  if (
    kind == "Assign" && n["targets"].size() == 1 &&
    is_attribute_named(n["targets"][0], attr_name))
    return &n["value"];
  if (
    kind == "AnnAssign" && is_attribute_named(n["target"], attr_name) &&
    !n["value"].is_null())
    return &n["value"];
  return nullptr;
}

/// "" for a None literal, the scalar type of a bool, int or float literal,
/// "?" for anything else.
std::string literal_scalar_kind(const nlohmann::json &value)
{
  if (value.value("_type", "") != "Constant")
    return "?";
  const nlohmann::json &literal = value["value"];
  if (literal.is_null())
    return "";
  if (literal.is_boolean())
    return "bool";
  if (literal.is_number_integer())
    return "int";
  return literal.is_number_float() ? "float" : "?";
}

struct attribute_writest
{
  std::size_t writes = 0;
  std::size_t stores = 0;
  bool unknown = false;
  bool setattr_call = false;
  std::string scalar;

  void store(const nlohmann::json &value, const std::string &annotated)
  {
    ++stores;
    std::string kind = literal_scalar_kind(value);
    // A value other than a literal, of the scalar type the annotation pass
    // inferred for it (#8589 typed only literals).
    if (
      kind == "?" &&
      (annotated == "int" || annotated == "float" || annotated == "bool"))
      kind = annotated;
    if (kind.empty())
      return;
    unknown |= kind == "?" || (!scalar.empty() && kind != scalar);
    scalar = kind;
  }

  void visit(const nlohmann::json &n, const std::string &attr_name)
  {
    writes += is_attribute_named(n, attr_name) &&
              (!n.contains("ctx") || n["ctx"].value("_type", "") != "Load");
    setattr_call |= n.value("_type", "") == "Call" && n.contains("func") &&
                    n["func"].is_object() &&
                    n["func"].value("id", "") == "setattr";
    if (const nlohmann::json *value = attribute_store_value(n, attr_name))
      store(
        *value,
        n.value("annotation", nlohmann::json()).is_object()
          ? n["annotation"].value("id", "")
          : "");
  }

  // The class copies of the class being typed (#10662). Their own `self`
  // stores reach only their own instances, so they do not type this class.
  std::set<const nlohmann::json *> copies;

  void walk(
    const nlohmann::json &n,
    const std::string &attr_name,
    bool in_copy = false)
  {
    if (n.is_object())
    {
      in_copy |= copies.count(&n) != 0;
      if (in_copy && is_self_store(n, attr_name))
        return;
      visit(n, attr_name);
    }
    for (const auto &child : n)
      if (child.is_structured())
        walk(child, attr_name, in_copy);
  }

  static bool is_self_store(const nlohmann::json &n, const std::string &attr)
  {
    if (!attribute_store_value(n, attr))
      return false;
    const nlohmann::json &target =
      n.value("_type", "") == "Assign" ? n["targets"][0] : n["target"];
    return target["value"].value("_type", "") == "Name" &&
           target["value"].value("id", "") == "self";
  }
};

bool stores_none_into(const nlohmann::json &n, const std::string &attr_name)
{
  if (n.is_object())
    if (const nlohmann::json *value = attribute_store_value(n, attr_name))
      if (literal_scalar_kind(*value).empty())
        return true;
  for (const auto &child : n)
    if (child.is_structured() && stores_none_into(child, attr_name))
      return true;
  return false;
}
} // namespace

/// An attribute only ever stored None, or None and one scalar type, is typed
/// so that arithmetic on it raises TypeError where it holds None (#8248).
typet python_converter::none_attribute_type(const std::string &attr_name) const
{
  attribute_writest found;
  found.copies = json_utils::class_copies_of(*ast_json, current_class_name_);
  for (const nlohmann::json *body : reachable_module_bodies())
    found.walk(*body, attr_name);
  if (found.setattr_call || found.writes != found.stores)
  {
    untyped_none_attributes_.insert(attr_name);
    return any_type();
  }
  if (found.unknown)
  {
    // Each store sets a companion flag, so arithmetic can raise TypeError
    // on the instance that holds None.
    none_flagged_attributes_.insert(attr_name);
    return any_type();
  }
  if (found.scalar.empty() && model_path::in_sklearn_model(current_python_file))
    throw std::runtime_error(
      "'" + current_class_name_ + "." + attr_name +
      "' is never set by the program: the scikit-learn models take a fitted "
      "estimator's parameters from the program");
  return found.scalar.empty() ? none_type()
                              : type_handler_.build_optional_type(
                                  type_handler_.get_typet(found.scalar));
}

/// A class instance is held in place unless the attribute is bound to an
/// existing instance or is stored None somewhere: both need a reference.
bool python_converter::held_by_reference(
  bool rhs_is_aliased_name,
  const std::string &attr_name,
  const typet &type,
  const std::string &annotated_type) const
{
  if (type.id() != "symbol" || !json_utils::is_class(annotated_type, *ast_json))
    return false;
  if (rhs_is_aliased_name)
    return true;
  for (const nlohmann::json *body : reachable_module_bodies())
    if (stores_none_into(*body, attr_name))
      return true;
  return false;
}

/// The flag that records whether `attr_name` holds None on an instance.
void python_converter::add_none_flag_component(
  struct_typet &clazz,
  const std::string &attr_name) const
{
  const std::string flag = attr_name + "$none";
  if (none_flagged_attributes_.count(attr_name) && !clazz.has_component(flag))
    clazz.components().push_back(
      python_frontend::build_component(current_class_name_, flag, bool_type()));
}

/// The type of `self.<attr_name>`, annotated `Any` by @p stmt: the instance
/// itself for `self.attr = self` (#8927), else the class every use agrees on,
/// else Any.
typet python_converter::any_attribute_type(
  const nlohmann::json &stmt,
  const std::string &attr_name)
{
  const nlohmann::json &value = stmt.value("value", nlohmann::json());
  if (
    value.is_object() && value.value("_type", "") == "Name" &&
    value.value("id", "") == "self")
    return gen_pointer_type(type_handler_.get_typet(current_class_name_));
  typet from_usage = infer_attr_type_from_usage(current_class_name_, attr_name);
  return (from_usage.id().as_string().empty() || from_usage.is_nil())
           ? type_handler_.get_typet(std::string("Any"))
           : from_usage;
}

/// The Optional[V] that @p value, a `d.get(k)` without a default, reads when
/// `d` is a parameter annotated `dict[K, V]` with a scalar V: the struct
/// handle_dict_get builds, so the attribute keeps its None flag (#10831).
/// @p fallback otherwise.
typet python_converter::dict_get_optional_type(
  const nlohmann::json &value,
  const std::unordered_map<std::string, nlohmann::json> &param_annotations,
  const typet &fallback) const
{
  if (
    !value.is_object() || value.value("_type", "") != "Call" ||
    value["func"].value("_type", "") != "Attribute" ||
    value["func"].value("attr", "") != "get" || value["args"].size() != 1 ||
    !value["keywords"].empty() ||
    value["func"]["value"].value("_type", "") != "Name")
    return fallback;
  const auto param =
    param_annotations.find(value["func"]["value"].value("id", ""));
  if (
    param == param_annotations.end() ||
    param->second.value("_type", "") != "Subscript" ||
    param->second["value"].value("id", "") != "dict")
    return fallback;
  const typet held =
    dict_handler_->get_dict_value_type_from_annotation(param->second);
  const type2tc held2 = migrate_type(held);
  if (
    !is_signedbv_type(held2) && !is_floatbv_type(held2) && !is_bool_type(held2))
    return fallback;
  return type_handler_.build_optional_type(held);
}

/// Whether @p value, stored by method @p func_node, is built only from
/// dynamically-typed operands: tagged attributes of @p clazz and unannotated
/// parameters that call sites tag.
bool python_converter::is_tagged_value_expr(
  const nlohmann::json &value,
  const nlohmann::json &func_node,
  const struct_typet &clazz) const
{
  if (!value.is_object())
    return false;
  const std::string kind = value.value("_type", "");
  if (kind == "BinOp")
    return is_tagged_value_expr(value["left"], func_node, clazz) &&
           is_tagged_value_expr(value["right"], func_node, clazz);
  if (kind == "Attribute")
    return type_handler_.is_tagged_scalar_type(
      self_attribute_type(value, clazz));
  if (kind != "Name" || !func_node.contains("args"))
    return false;
  const std::string name = value.value("id", "");
  const nlohmann::json &params = func_node["args"]["args"];
  for (size_t i = 0; i < params.size(); ++i)
    if (params[i].value("arg", "") == name && name != "self")
      return params[i].value("annotation", nlohmann::json()).is_null() &&
             try_infer_dynamic_param_type(
               current_class_name_ + "." + func_node.value("name", ""),
               name,
               i);
  return false;
}

/// The type of `self.a.b...` @p node reads, through the components of
/// @p clazz and of the classes they hold, else nil.
typet python_converter::self_attribute_type(
  const nlohmann::json &node,
  const struct_typet &clazz) const
{
  const nlohmann::json &base = node["value"];
  const struct_typet *owner = &clazz;
  typet held;
  if (base.value("_type", "") == "Attribute")
  {
    held = ns.follow(self_attribute_type(base, clazz));
    if (held.is_pointer())
      held = ns.follow(held.subtype());
    if (!held.is_struct())
      return typet();
    owner = &to_struct_type(held);
  }
  else if (base.value("_type", "") != "Name" || base.value("id", "") != "self")
    return typet();
  const irep_idt attr = node.value("attr", "");
  return owner->has_component(attr) ? owner->get_component(attr).type()
                                    : typet();
}

/// Retype each attribute of @p clazz that is stored None and values of unknown
/// type, carrying a None flag, to the tagged type when every value is built
/// only from tagged operands and only the methods of @p class_node store into
/// it. The flag records None, so the slot never holds one (#10350).
void python_converter::tag_none_flagged_attributes(
  const nlohmann::json &class_node,
  struct_typet &clazz) const
{
  for (auto &component : clazz.components())
  {
    const std::string attr = component.get_name().as_string();
    if (
      !none_flagged_attributes_.count(attr) ||
      !python_expr::is_void_pointer(component.type()))
      continue;
    attribute_writest all;
    for (const nlohmann::json *body : reachable_module_bodies())
      all.walk(*body, attr);
    self_store_count count;
    for (const auto &method : class_node["body"])
      if (method.value("_type", "") == "FunctionDef")
        count_self_stores(method, method["body"], attr, clazz, count);
    if (count.tagged > 0 && !count.untagged && count.stores == all.writes)
      component.type() = type_handler_.get_tagged_object_type();
  }
}

/// Counts the stores into `self.<attr>` in @p node, a part of @p method's
/// body, and whether each stores None, a value built only from tagged
/// operands, or anything else.
void python_converter::count_self_stores(
  const nlohmann::json &method,
  const nlohmann::json &node,
  const std::string &attr,
  const struct_typet &clazz,
  self_store_count &count) const
{
  if (node.is_object())
  {
    if (const nlohmann::json *value = attribute_store_value(node, attr))
    {
      const nlohmann::json &target = node.value("_type", "") == "Assign"
                                       ? node["targets"][0]
                                       : node["target"];
      ++count.stores;
      if (target["value"].value("id", "") != "self")
        count.untagged = true;
      else if (is_tagged_value_expr(*value, method, clazz))
        ++count.tagged;
      else if (!literal_scalar_kind(*value).empty())
        count.untagged = true;
    }
    // A nested function or class is a scope of its own.
    const std::string kind = node.value("_type", "");
    if (kind == "FunctionDef" || kind == "ClassDef" || kind == "Lambda")
      return;
  }
  for (const auto &child : node)
    if (child.is_structured())
      count_self_stores(method, child, attr, clazz, count);
}

/// The type of an attribute that @p fallback gives Any: tagged when the stored
/// @p value is built only from tagged operands, as its result is (#9799).
typet python_converter::unannotated_attribute_type(
  const nlohmann::json &value,
  const nlohmann::json &func_node,
  const struct_typet &clazz,
  const typet &fallback) const
{
  return python_expr::is_void_pointer(fallback) &&
             is_tagged_value_expr(value, func_node, clazz)
           ? type_handler_.get_tagged_object_type()
           : fallback;
}

/// The array type a NumPy call over literals yields, or nil. The annotation
/// pass types a NumPy array as a list, which cannot hold the array the call
/// builds. A call that reads a name is not probed: the class is built outside
/// the scope the name resolves in.
typet python_converter::numpy_call_type(const nlohmann::json &value)
{
  if (
    !is_numpy_module_call(value) ||
    json_utils::contains_name(value.value("args", nlohmann::json())) ||
    json_utils::contains_name(value.value("keywords", nlohmann::json())))
    return typet();
  const exprt probe = probe_expr(value);
  const bool is_array =
    !python_frontend::contains_cpp_throw(probe) && probe.type().is_array();
  return is_array ? probe.type() : typet();
}

/// The array type of `self.<attr> = np.<call>(...)`, setting @p attr; nil for
/// any other statement.
typet python_converter::numpy_self_store_type(
  const nlohmann::json &stmt,
  std::string &attr)
{
  const auto [target, value] = dynamic_type_detail::assign_target_value(stmt);
  if (
    !target || target->value("_type", "") != "Attribute" ||
    !json_utils::is_name((*target)["value"], "self"))
    return typet();
  attr = target->value("attr", "");
  return numpy_call_type(*value);
}

/// The member type of an attribute typed \p type. A bytes of unknown length,
/// as `self.v = v` stores from a bytes parameter, is a pointer to its
/// elements, as the parameter is; an empty array would hold none (#13016).
static typet attribute_member_type(const typet &type)
{
  if (type_utils::is_bytes_array(type) && to_array_type(type).size().is_zero())
    return gen_pointer_type(type.subtype());
  return type;
}

void python_converter::get_attributes_from_self(
  const nlohmann::json &func_node,
  struct_typet &clazz)
{
  const nlohmann::json &method_body =
    func_node.contains("body") ? func_node.at("body") : func_node;

  // Attributes assigned incompatible literal kinds get the tagged-object type.
  const std::unordered_set<std::string> dynamic_type_attrs =
    dynamic_type_handler_.detect_dynamic_type_attributes(current_class_name_);
  auto push_attr_component = [&](const std::string &attr_name, typet type) {
    if (clazz.has_component(attr_name))
      return;
    if (dynamic_type_attrs.count(attr_name))
      type = type_handler_.get_tagged_object_type();
    struct_typet::componentt comp =
      python_frontend::build_component(current_class_name_, attr_name, type);
    clazz.components().push_back(comp);
  };

  // Build a map of parameter name -> annotation from the function signature.
  // Used to recover the declared type when the body annotation is uninformative
  // (e.g., "NoneType" inferred from a None literal at a call site).
  std::unordered_map<std::string, nlohmann::json> param_annotations;
  if (
    func_node.contains("args") && func_node["args"].is_object() &&
    func_node["args"].contains("args"))
  {
    for (const auto &arg : func_node["args"]["args"])
    {
      if (
        arg.contains("arg") && arg.contains("annotation") &&
        !arg["annotation"].is_null())
        param_annotations[arg["arg"].get<std::string>()] = arg["annotation"];
    }
  }

  auto is_callable_annotation = [](const nlohmann::json &annotation) {
    return annotation.is_object() &&
           annotation.value("_type", "") == "Subscript" &&
           annotation.contains("value") && annotation["value"].is_object() &&
           annotation["value"].value("id", "") == "Callable";
  };

  for (const auto &stmt : method_body)
  {
    std::string numpy_attr;
    const typet array_type = numpy_self_store_type(stmt, numpy_attr);
    if (array_type != typet())
    {
      push_attr_component(numpy_attr, array_type);
      continue;
    }

    if (
      stmt.contains("_type") && stmt["_type"] == "AnnAssign" &&
      stmt.contains("target") && stmt["target"].is_object() &&
      stmt["target"].contains("_type") &&
      stmt["target"]["_type"] == "Attribute" &&
      stmt["target"].contains("value") && stmt["target"]["value"].is_object() &&
      stmt["target"]["value"].contains("id") &&
      stmt["target"]["value"]["id"] == "self")
    {
      const std::string &attr_name = stmt["target"]["attr"];

      // Handle both simple names (id) and module-qualified names (Attribute)
      std::string annotated_type;

      if (stmt["annotation"].contains("id"))
      {
        // Simple type annotation such as self._md: Bar
        annotated_type = stmt["annotation"]["id"].get<std::string>();
      }
      else if (
        stmt["annotation"].contains("_type") &&
        stmt["annotation"]["_type"] == "Attribute")
      {
        // Module-qualified type annotation like: self._md: md.Bar
        // Extract just the class name (the attribute part)
        annotated_type = stmt["annotation"]["attr"].get<std::string>();
      }
      else if (
        stmt["annotation"].contains("_type") &&
        (stmt["annotation"]["_type"] == "Subscript" ||
         stmt["annotation"]["_type"] == "BinOp"))
      {
        // Subscript annotation like dict[str, int], list[int], Optional[int]
        // or PEP 604 union BinOp like int | None (get_type_from_annotation
        // already maps `T | None` to gen_pointer_type(T), the same shape it
        // produces for Optional[T]).
        //
        // `Callable[...]` is mapped here rather than inside
        // get_type_from_annotation: as a *member* it has to be the function
        // pointer the bare `Callable` spelling yields, because struct layout
        // cannot compute the width of the bare code type it otherwise keeps,
        // and aborts with symbolic_type_excp (#4566). A *parameter* annotated
        // `Callable[...]` is resolved on a different path that the pointer
        // form breaks (regression/python/callable4), so the mapping stays
        // local to members.
        typet type = is_callable_annotation(stmt["annotation"])
                       ? get_callable_type(stmt["annotation"], stmt)
                       : get_type_from_annotation(stmt["annotation"], stmt);
        if (type.is_nil() || type.is_empty())
        {
          log_warning(
            "Skipping attribute '{}' with unsupported annotation type",
            attr_name);
          continue;
        }
        push_attr_component(attr_name, type);
        continue;
      }
      else
      {
        log_warning(
          "Skipping attribute '{}' with unsupported annotation type",
          attr_name);
        continue;
      }

      typet type;
      if (annotated_type == "str")
        type = gen_pointer_type(char_type());
      else if (annotated_type == "Optional")
      {
        // The body annotation may be bare "Optional" without the inner type.
        // Try to recover the full annotation (e.g., Optional["List"]) from
        // the function parameter declaration.
        typet resolved;
        if (
          stmt.contains("value") && stmt["value"].is_object() &&
          stmt["value"].contains("id"))
        {
          const std::string param_name = stmt["value"]["id"].get<std::string>();
          auto it = param_annotations.find(param_name);
          if (it != param_annotations.end())
            resolved = get_type_from_annotation(it->second, stmt);
        }
        if (!resolved.is_nil() && !resolved.is_empty())
          type = resolved;
        else
        {
          typet base_type = get_type_from_annotation(stmt["annotation"], stmt);
          type = gen_pointer_type(base_type);
        }
      }
      else if (annotated_type == "NoneType")
      {
        // The annotator inferred NoneType from a None literal at a call site.
        // Resolve the real type from (1) the declared parameter annotation
        // for `self.x = param`, else (2) non-None assignments to this
        // attribute elsewhere in the module — the latter handles linked-list
        // / tree patterns like `self.next = None` in __init__ plus
        // `n1.next = n2` at module scope.
        typet resolved;
        bool from_param_default_none = false;
        if (
          stmt.contains("value") && stmt["value"].is_object() &&
          stmt["value"].contains("id"))
        {
          const std::string param_name = stmt["value"]["id"].get<std::string>();
          auto it = param_annotations.find(param_name);
          if (it != param_annotations.end())
          {
            resolved = get_type_from_annotation(it->second, stmt);
            // When the param's own annotation is ``NoneType`` (the
            // annotator's recovery from a ``param=None`` default), this
            // resolves to a generic null pointer and discards the real
            // type that may be available from module-level uses of the
            // attribute (linked-list / tree patterns).  Mark so the
            // usage-based fallback below can override it.
            const auto &ann = it->second;
            if (
              ann.is_object() && ann.value("_type", "") == "Name" &&
              ann.value("id", "") == "NoneType")
              from_param_default_none = true;
          }
        }
        // Default-constructed typet has an empty id; explicit error paths
        // in get_type_from_annotation may return an id_nil one instead.
        // Treat both as "unset" before falling through.
        auto unset = [](const typet &ty) {
          return ty.id().as_string().empty() || ty.is_nil();
        };
        if (unset(resolved) || from_param_default_none)
        {
          typet from_usage =
            infer_attr_type_from_usage(current_class_name_, attr_name);
          if (!unset(from_usage))
            resolved = from_usage;
        }
        type = unset(resolved) ? none_attribute_type(attr_name) : resolved;
        add_none_flag_component(clazz, attr_name);
      }
      else if (annotated_type == "tuple" || annotated_type == "Tuple")
      {
        // Bare `tuple` annotation: recover element types from the assigned
        // value when it is a Tuple literal, or a local bound only to Tuples
        // of one shape, so later `obj.attr` reads carry the struct shape
        // needed for unpacking (GitHub #4515).
        if (stmt.contains("value"))
          type =
            shared_tuple_struct(stmt["value"], func_node, param_annotations);
        if (type.is_nil() || type.is_empty())
          type = type_handler_.get_typet(annotated_type);
      }
      else if (annotated_type == "Any")
      {
        // An `Any`-typed attribute carries no static shape, so a later nested
        // read (`obj.attr.field`) cannot resolve. The per-module annotator
        // assigns `Any` to a `self.x = <param-defaulting-to-None>` attribute of
        // an *imported* class (the entry module's annotator would have written
        // `NoneType` and gone through the usage-inference path below). Recover
        // the same way: if every construction/assignment of this attribute
        // across all reachable modules agrees on one class, adopt it; on any
        // conflict infer_attr_type_from_usage returns unset and we keep Any.
        type = unannotated_attribute_type(
          stmt.value("value", nlohmann::json()),
          func_node,
          clazz,
          any_attribute_type(stmt, attr_name));
      }
      else
      {
        type = attribute_member_type(
          named_annotation_type(stmt["annotation"], annotated_type));
        // Python class instances have reference semantics. When the
        // attribute holds an *aliased* class-instance reference — i.e. the
        // RHS is a Name referring to another variable (typically a method
        // parameter), as in `self.head = head` — store the field as a
        // pointer. Downstream reassignments to chained references
        // (q.head = curr; curr = curr.nxt) then remain type-consistent
        // with the address-of lift applied when reading struct-typed
        // members. Skip when the RHS is a fresh constructor call
        // (e.g. self.a: A = A()), since the existing pipeline initialises
        // it in place via FUNCTION_CALL: A(&self->a). See GitHub #4831.
        bool rhs_is_aliased_name = stmt.contains("value") &&
                                   stmt["value"].is_object() &&
                                   stmt["value"].value("_type", "") == "Name";
        if (
          held_by_reference(
            rhs_is_aliased_name, attr_name, type, annotated_type))
          type = gen_pointer_type(type);

        // A bare `Callable` is what the annotation pass infers for an
        // unannotated `self.fn = fn`; the signature is lost because the
        // inference carries a type *name*. Recover it from the parameter the
        // RHS names, so a call through the member resolves rather than being
        // reported as an AttributeError (esbmc/esbmc#6640).
        if (annotated_type == "Callable" && rhs_is_aliased_name)
        {
          auto param =
            param_annotations.find(stmt["value"].value("id", std::string()));
          if (
            param != param_annotations.end() &&
            is_callable_annotation(param->second))
            type = get_callable_type(param->second, stmt);
        }
      }

      push_attr_component(attr_name, type);
    }
    else if (
      stmt.contains("_type") && stmt["_type"] == "Assign" &&
      stmt.contains("targets") && stmt["targets"].is_array() &&
      !stmt["targets"].empty() && stmt["targets"][0].is_object() &&
      stmt["targets"][0].contains("_type") &&
      stmt["targets"][0]["_type"] == "Attribute" &&
      stmt["targets"][0].contains("value") &&
      stmt["targets"][0]["value"].is_object() &&
      stmt["targets"][0]["value"].contains("id") &&
      stmt["targets"][0]["value"]["id"] == "self")
    {
      // A member is initialized with something that might be not annotated
      const typet type = dict_get_optional_type(
        stmt["value"],
        param_annotations,
        unannotated_attribute_type(
          stmt["value"], func_node, clazz, any_type()));
      const std::string &attr_name = stmt["targets"][0]["attr"];

      push_attr_component(attr_name, type);
    }
  }

  // A store under a branch or loop otherwise takes its member type from the
  // first store converted, which cannot hold a tagged value (#11148).
  std::function<void(const nlohmann::json &)> tag_nested_stores =
    [&](const nlohmann::json &node) {
      const std::string kind = node.value("_type", "");
      if (kind == "FunctionDef" || kind == "ClassDef" || kind == "Lambda")
        return;
      const bool untyped_store =
        (kind == "Assign" && node["targets"].size() == 1) ||
        (kind == "AnnAssign" && node["annotation"].value("id", "") == "Any");
      if (untyped_store && node["value"].is_object())
      {
        const nlohmann::json &target =
          kind == "Assign" ? node["targets"][0] : node["target"];
        const std::string attr = target.value("attr", "");
        if (
          target.value("_type", "") == "Attribute" &&
          target["value"].value("id", "") == "self" &&
          type_handler_.is_tagged_scalar_type(unannotated_attribute_type(
            node["value"], func_node, clazz, any_type())))
          push_attr_component(attr, type_handler_.get_tagged_object_type());
      }
      for (const auto &child : node)
        if (child.is_object())
          tag_nested_stores(child);
        else if (child.is_array())
          for (const auto &item : child)
            if (item.is_object())
              tag_nested_stores(item);
    };
  for (const auto &stmt : method_body)
    tag_nested_stores(stmt);
}

// Process forward reference
void python_converter::process_forward_reference(
  const nlohmann::json &annotation,
  codet &target_block)
{
  if (annotation.is_null())
    return;

  // Optional[Bar] names Bar too (#12383).
  if (
    annotation["_type"] == "Subscript" &&
    annotation["value"].value("id", "") == "Optional")
  {
    process_forward_reference(annotation["slice"], target_block);
    return;
  }

  std::string referenced_class;

  // Process string form of forward reference: 'Bar'
  if (
    (annotation["_type"] == "Constant" || annotation["_type"] == "Str") &&
    annotation.contains("value") && !annotation["value"].is_null())
  {
    referenced_class =
      type_utils::remove_quotes(annotation["value"].get<std::string>());
  }
  // Process direct name reference: Bar
  else if (annotation["_type"] == "Name" && annotation.contains("id"))
  {
    referenced_class = annotation["id"].get<std::string>();

    if (
      type_utils::is_builtin_type(referenced_class) ||
      type_utils::is_consensus_type(referenced_class))
      return;
  }
  else
  {
    return;
  }

  // If class is already in symbol table, skip
  std::string class_id = "tag-" + referenced_class;
  if (symbol_table_.find_symbol(class_id))
    return;

  // Find and process referenced class definition
  const auto ref_class_node =
    json_utils::find_class((*ast_json)["body"], referenced_class);

  if (!ref_class_node.empty())
  {
    std::string saved_class = current_class_name_;
    std::string saved_func = current_func_name_;
    // find_class only searches the module body, so build the class in module
    // scope; otherwise its class attributes get the referencing function's id.
    current_class_name_.clear();
    current_func_name_.clear();
    get_class_definition(ref_class_node, target_block);
    current_class_name_ = saved_class;
    current_func_name_ = saved_func;
  }
}

void python_converter::build_forward_class(const typet &type)
{
  if (type.is_pointer())
  {
    build_forward_class(type.subtype());
    return;
  }
  const std::string tag = type.identifier().as_string();
  if (
    type.id() != "symbol" || tag.rfind("tag-", 0) != 0 ||
    symbol_table_.find_symbol(tag))
    return;

  nlohmann::json ref = {{"_type", "Name"}, {"id", tag.substr(4)}};
  code_blockt class_block;
  process_forward_reference(ref, class_block);
}

void python_converter::get_class_definition(
  const nlohmann::json &class_node,
  codet &target_block)
{
  // A class symbol is keyed by name alone, with no enclosing-scope component,
  // so definitions of a name at module, function or method scope share one
  // symbol: the later registrations are dropped and their constructors are
  // never run, proving the wrong value (#7541). #6765 already makes is_class
  // decline such a name; declining does not prevent the collision, so refuse
  // the program rather than answer it wrongly.
  const std::string &class_name = class_node["name"].get<std::string>();
  if (ast_json)
  {
    std::vector<int> lines;
    json_utils::collect_class_definition_lines(
      (*ast_json)["body"], class_name, lines);
    if (lines.size() > 1)
    {
      std::ostringstream oss;
      oss << "class '" << class_name << "' is defined " << lines.size()
          << " times (lines";
      for (int line : lines)
        oss << ' ' << line;
      oss << "); ESBMC keys a class symbol by name alone, so the definitions "
             "would share one symbol. Rename all but one.";
      throw std::runtime_error(oss.str());
    }
  }

  python_class_builder(*this, class_node).build(target_block);
}
