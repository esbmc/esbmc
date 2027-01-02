#include "python_dict_internal.h"
#include <python-frontend/model_path.h>
#include <map>
#include <set>

using namespace python_expr;

exprt python_dict_handler::get_key_expr(const nlohmann::json &slice_node)
{
  exprt key = intern_tuple_key(
    converter_.get_expr(slice_node),
    converter_.get_location_from_decl(slice_node));
  converter_.raise_if_unhashable(slice_node);
  return key;
}

exprt python_dict_handler::intern_tuple_key(
  const exprt &key,
  const locationt &location)
{
  if (!type_handler::is_list_type(key.type()))
    return key;
  // A list key is a tuple stored as a marked list: use the pooled one equal
  // to it, so keys of one value share one pointer.
  const symbolt *intern =
    symbol_table_.find_symbol("c:@F@__ESBMC_tuple_key_intern");
  assert(intern);
  symbolt &pooled =
    converter_.create_tmp_symbol(location, "$tuple_key$", key.type(), exprt());
  converter_.add_instruction(code_declt(build_symbol(pooled)));
  code_function_callt call;
  call.function() = build_symbol(*intern);
  call.lhs() = build_symbol(pooled);
  call.arguments() = {key};
  call.type() = key.type();
  call.location() = location;
  converter_.add_instruction(call);
  return build_symbol(pooled);
}

void python_dict_handler::check_value_type(
  bool enabled,
  const exprt &obj,
  const typet &type,
  const locationt &location)
{
  if (!enabled)
    return;
  code_assertt check(equality_exprt(
    build_member(obj, "type_id", size_type()),
    type_handler_.tagged_scalar_type_id(type)));
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(
    "Unsupported: a dict value whose type differs from the one inferred");
  converter_.add_instruction(check);
}

/// A key stored at its lost type (`void *`) hashes like no stored key, so its
/// lookup would raise KeyError on every path (#10241). A list element read at
/// that type carries its own type and is not one. Where the lookup runs,
/// report it as unsupported and end the path instead.
void python_dict_handler::refuse_untyped_key(
  const typet &key_type,
  const locationt &location)
{
  if (python_expr::is_void_pointer(key_type))
    refuse(
      "Unsupported: a dict lookup with a key whose type is not known",
      location);
}

// The callee of the call whose result the declaration of @p dict binds, or
// null.
static nlohmann::json
bound_callee(const python_converter &converter, const symbolt &dict)
{
  const nlohmann::json decl = json_utils::find_var_decl(
    dict.name.as_string(),
    converter.get_current_func_name(),
    converter.get_ast_json());
  const nlohmann::json value =
    decl.is_object() ? decl.value("value", nlohmann::json()) : nlohmann::json();
  return value.is_object() && value.value("_type", "") == "Call"
           ? value["func"]
           : nlohmann::json();
}

// The name of the function whose result @p dict is bound to, or "".
static std::string
returning_function(const python_converter &converter, const symbolt &dict)
{
  const auto &temps = converter.call_temp_callees();
  if (const auto it = temps.find(dict.id.as_string()); it != temps.end())
    return it->second;
  const nlohmann::json func = bound_callee(converter, dict);
  const std::string kind = func.is_object() ? func.value("_type", "") : "";
  return kind == "Name"        ? func["id"].get<std::string>()
         : kind == "Attribute" ? func["attr"].get<std::string>()
                               : "";
}

// Whether @p dict is bound to the result of `m.f()` or of `f()` after
// `from m import f`, where `m` is a module of the user's, not a model.
static bool
returned_by_user_module(const python_converter &converter, const symbolt &dict)
{
  const nlohmann::json func = bound_callee(converter, dict);
  if (!func.is_object())
    return false;
  const std::string callee = json_utils::resolve_import(
    converter.get_ast_json(), json_utils::dotted_name(func));
  const size_t dot = callee.rfind('.');
  const std::string path =
    dot == std::string::npos
      ? std::string()
      : converter.get_imported_module_path(callee.substr(0, dot));
  return !path.empty() && !model_path::in_models(path);
}

// Whether @p dict is bound to the result of a call to a function or a method
// this module or a module of the user's defines, which may hold a float or
// bool key no recorded key type shows.
static bool returned_by_module_function(
  const python_converter &converter,
  const symbolt &dict)
{
  const std::string function = returning_function(converter, dict);
  const nlohmann::json &body = converter.get_ast_json()["body"];
  return !function.empty() &&
         (!json_utils::try_find_function(body, function).empty() ||
          json_utils::any_class_defines_method(body, function) ||
          returned_by_user_module(converter, dict));
}

bool python_dict_handler::may_hold_other_number_key(
  const exprt &key,
  const exprt &keys) const
{
  const exprt &dict = keys.op0();
  if (!dict.is_symbol())
    return false;
  const nlohmann::json no_node;
  python_list list_handler(converter_, no_node);
  // A parameter's keys come from its caller's dict, recorded under the
  // caller's symbol.
  const symbolt *symbol = converter_.find_symbol(dict.identifier().as_string());
  if (symbol && symbol->is_parameter)
    return list_handler.may_equal_other_number_type(key, dict);
  const std::string &keys_id =
    get_internal_list_id(dict.identifier().as_string(), true);
  // A dict built elsewhere (a returned or nondet dict) records no key types.
  // An int lookup in it stays on the typed search unless a function of this
  // module returned it: the number search makes nondet dicts, built by the
  // models, too slow to verify.
  if (
    !converter_.get_element_type_registry().find(keys_id) &&
    key.type() == long_long_int_type() &&
    !(symbol && returned_by_module_function(converter_, *symbol)))
    return false;
  return list_handler.may_equal_other_number_type(
    key, symbol_exprt(keys_id, keys.type()));
}

codet python_dict_handler::key_lookup(
  const code_function_callt &find_call,
  const exprt &key,
  const nlohmann::json &node)
{
  const exprt &keys = find_call.arguments().front();
  if (!may_hold_other_number_key(key, keys))
    return find_call;
  python_list list_handler(converter_, node);
  code_assignt assign(
    find_call.lhs(),
    list_handler.find_number(
      key, keys, "dict key lookup", find_call.location()));
  assign.location() = find_call.location();
  return assign;
}

exprt python_dict_handler::contains_key(const exprt &key, const exprt &keys)
{
  const nlohmann::json no_node;
  python_list list_handler(converter_, no_node);
  if (type_handler::is_list_type(key.type()))
  {
    // An interned tuple key is stored as its pointer: find that pointer
    // rather than compare the tuples item by item.
    const list_elem_info info =
      list_handler.get_list_element_info(no_node, key);
    const symbolt *func =
      symbol_table_.find_symbol("c:@F@__ESBMC_list_contains");
    assert(func);
    symbolt &ret = converter_.create_tmp_symbol(
      key.location(), "contains_tmp", bool_type(), gen_zero(bool_type()));
    converter_.add_instruction(code_declt(build_symbol(ret)));
    code_function_callt call;
    call.function() = build_symbol(*func);
    call.lhs() = build_symbol(ret);
    call.arguments() = {
      keys,
      build_address_of(build_symbol(*info.elem_symbol)),
      build_symbol(*info.elem_type_sym),
      info.elem_size};
    call.type() = bool_type();
    call.location() = key.location();
    converter_.add_instruction(call);
    return build_symbol(ret);
  }
  return may_hold_other_number_key(key, keys)
           ? list_handler.contains(key, keys)
           : list_handler.contains_same_type(key, keys);
}

void python_dict_handler::refuse(
  const std::string &message,
  const locationt &location)
{
  if (!converter_.can_emit_runtime_guard())
    throw std::runtime_error(message);
  // Not the constant false, which CFG cleanup reads as the end of the
  // function and so drops the assume.
  const exprt never = not_exprt(true_exprt());
  code_assertt check(never);
  check.location() = location;
  check.location().user_provided(true);
  check.location().comment(message);
  converter_.add_instruction(check);
  converter_.add_instruction(code_assumet(never));
}

/// The float_type_id argument of a push or set: an element's own type id
/// routes a float into the real-sorted __ESBMC_float_buf (and records its
/// float_idx) so a typed read finds it there (#5501); 0 copies the bytes.
static exprt float_type_id_arg(const list_elem_info &info)
{
  if (is_floatbv_type(migrate_symbol_type(*info.elem_symbol)))
    return build_symbol(*info.elem_type_sym);
  return from_integer(BigInt(0), size_type());
}

exprt python_dict_handler::read_as_float(const exprt &obj) const
{
  const exprt value = build_member(obj, "value", pointer_typet(empty_typet()));
  const exprt type_id = build_member(obj, "type_id", size_type());
  const auto value_as = [&](const typet &type) {
    exprt number =
      build_dereference(build_typecast(value, pointer_typet(type)), type);
    number.type() = type;
    return number;
  };
  const auto holds = [&](const typet &type) {
    return equality_exprt(type_id, type_handler_.tagged_scalar_type_id(type));
  };
  // The list model reads an int cell as int64_t (list.c), whatever the width
  // of long is on the target.
  const typet stored_int = long_long_int_type();
  const typet stored_float = double_type();
  if_exprt widened(
    holds(bool_type()),
    build_typecast(value_as(bool_type()), stored_float),
    build_typecast(value_as(stored_int), stored_float));
  widened.type() = stored_float;
  if_exprt result(holds(stored_float), value_as(stored_float), widened);
  result.type() = stored_float;
  return result;
}

static char scalar_kind(const typet &t)
{
  if (type_utils::is_string_type(t))
    return 's';
  const type2tc t2 = scalar_probe_type(t);
  return is_signedbv_type(t2) || is_unsignedbv_type(t2) ||
             is_floatbv_type(t2) || is_bool_type(t2)
           ? 'n'
           : '\0';
}

/// 's' or 'n' when @p dict_expr is written `dict[K, V]` with a str or number
/// V, else '\0'. The preprocessor's guess from a literal's first value is no
/// annotation.
char python_dict_handler::annotated_value_kind(const exprt &dict_expr)
{
  const symbolt *sym = symbol_table_.find_symbol(dict_expr.identifier());
  assert(sym && "a dict with recorded values has a symbol");
  const nlohmann::json var_decl = json_utils::find_var_decl(
    sym->name.as_string(),
    converter_.get_current_func_name(),
    converter_.get_ast_json());
  if (
    var_decl.empty() || var_decl.value("_inferred_annotation", false) ||
    !var_decl.contains("annotation") ||
    !var_decl["annotation"].contains("slice"))
    return '\0';
  return scalar_kind(
    get_dict_value_type_from_annotation(var_decl["annotation"]));
}

/// Whether the values a read at @p key can see, those recorded at that key or
/// at a key not known statically (every value when @p key is not known), are
/// of more than one kind, or of one kind other than @p type's (#9790).
static bool reads_other_kind(
  const element_type_registry::entries &entries,
  const std::string &key,
  const typet &type)
{
  std::set<char> kinds;
  for (const element_type_registry::entry &e : entries)
    if (key.empty() || e.first.empty() || e.first == key)
      if (const char kind = scalar_kind(e.second))
        kinds.insert(kind);
  const char expected = scalar_kind(type);
  return kinds.size() > 1 ||
         (expected && kinds.size() == 1 && *kinds.begin() != expected);
}

/// Stop a read of @p dict_expr at @p slice_node of no known @p read_type when
/// a value it can see is neither a scalar nor a str: the char pointer it
/// defaults to would read that value as a str (#10432).
void python_dict_handler::refuse_untyped_aggregate_read(
  const exprt &dict_expr,
  const nlohmann::json &slice_node,
  const typet &read_type,
  const locationt &location)
{
  const bool untyped = read_type.is_nil() || read_type.is_empty();
  const std::string vals_id =
    untyped && dict_expr.is_symbol()
      ? get_internal_list_id(dict_expr.identifier().as_string(), false)
      : std::string();
  const element_type_registry::entries *entries =
    vals_id.empty() ? nullptr
                    : converter_.get_element_type_registry().find(
                        vals_id, type_slot::dict_value_types);
  if (!entries)
    return;
  const std::string key = dict_key_id(slice_node, converter_.get_ast_json());
  for (const element_type_registry::entry &e : *entries)
    if (
      (key.empty() || e.first.empty() || e.first == key) &&
      !scalar_kind(e.second) && !type_handler_.is_tagged_scalar_type(e.second))
    {
      refuse(
        "Unsupported: a dict read of a value whose type is not known",
        location);
      return;
    }
}

/// The classes of the instances stored in the dict @p dict_id under @p key,
/// or under any key when @p key is empty, as recorded where they were stored.
std::map<std::string, typet> python_dict_handler::stored_instance_classes(
  const std::string &dict_id,
  const std::string &key)
{
  const std::string vals_id =
    dict_id.empty() ? std::string() : get_internal_list_id(dict_id, false);
  const element_type_registry::entries *entries =
    vals_id.empty() ? nullptr
                    : converter_.get_element_type_registry().find(
                        vals_id, type_slot::dict_value_types);
  std::map<std::string, typet> classes;
  if (!entries)
    return classes;
  for (const element_type_registry::entry &e : *entries)
  {
    const typet &t = e.second.is_pointer() ? e.second.subtype() : e.second;
    if (
      (key.empty() || e.first.empty() || e.first == key) &&
      converter_.is_user_class_struct_type(t))
      classes.emplace(converter_.class_name_of(t), t);
  }
  return classes;
}

/// The type a read of @p dict_expr at @p slice_node resolved as @p read_type
/// yields: the class of the instances it can see, or @p read_type when it
/// sees none. A read that can see instances of two classes is refused: one C
/// type would read the one's object as the other's.
typet python_dict_handler::stored_instance_type(
  const exprt &dict_expr,
  const nlohmann::json &slice_node,
  const typet &read_type,
  const locationt &location)
{
  const std::map<std::string, typet> classes = stored_instance_classes(
    dict_expr.is_symbol() ? dict_expr.identifier().as_string() : std::string(),
    dict_key_id(slice_node, converter_.get_ast_json()));
  if (classes.size() > 1)
    refuse(
      "Unsupported: a dict read of a value that may be an instance of more "
      "than one class",
      location);
  return classes.empty() ? read_type : classes.begin()->second;
}

/// Whether @p node builds a dict from its own entries only, so that the types
/// recorded for them cannot be stale. An unpacked dict is typed by its name.
static bool builds_own_entries(const nlohmann::json &node)
{
  const std::string kind = node.value("_type", "");
  if (kind != "Dict")
    return kind == "DictComp";
  const auto &keys = node["keys"];
  return std::none_of(
    keys.begin(), keys.end(), [](const auto &key) { return key.is_null(); });
}

bool python_dict_handler::type_unnamed_dict_read(
  const exprt &dict_expr,
  const nlohmann::json &subscript,
  typet &type)
{
  const nlohmann::json *root = &subscript;
  while (root->value("_type", "") == "Subscript")
    root = &(*root)["value"];
  const std::string kind = root->value("_type", "");
  if (kind == "Name" || kind == "Attribute")
    return false;

  type = type_handler_.get_tagged_object_type();
  const element_type_registry &registry =
    converter_.get_element_type_registry();
  const std::string &vals_id =
    get_internal_list_id(dict_expr.identifier().as_string(), false);
  // Typed as an int, a read of such a dict yields a float (see
  // handle_dict_subscript).
  if (registry.has_mixed_numeric(vals_id, type_slot::dict_value_types))
    return true;

  const std::string key =
    dict_key_id(subscript["slice"], converter_.get_ast_json());
  std::set<typet> types;
  if (
    const element_type_registry::entries *entries =
      registry.find(vals_id, type_slot::dict_value_types))
    for (const element_type_registry::entry &e : *entries)
      if (key.empty() || e.first.empty() || e.first == key)
        types.insert(e.second);
  const typet literal = nested_literal_value_type(subscript);
  // The caller checks the stored type against one that has a name.
  if (
    types.size() == 1 &&
    (builds_own_entries(*root) ||
     !type_handler_.type_to_string(*types.begin()).empty()))
    type = *types.begin();
  else if (!literal.is_empty())
    type = literal;
  return true;
}

/// Whether a read of @p dict_expr at @p slice_node, whose recorded values are
/// @p entries, yields the stored item as a tagged scalar: every value is
/// tagged, the values it can see are not all of @p read_type's kind, or the
/// read's constant key was written a string where the written `dict[K, V]`
/// annotation has a number V, or the reverse. Such a value is read like an
/// element of a list mixing strings and numbers (#4797): its type_id, not V,
/// then answers isinstance.
bool python_dict_handler::reads_value_as_tagged(
  const exprt &dict_expr,
  const nlohmann::json &slice_node,
  const element_type_registry::entries &entries,
  const typet &read_type)
{
  if (
    std::all_of(
      entries.begin(),
      entries.end(),
      [this](const element_type_registry::entry &e) {
        return type_handler_.is_tagged_scalar_type(e.second);
      }))
    return true;
  const std::string key = dict_key_id(slice_node, converter_.get_ast_json());
  if (reads_other_kind(entries, key, read_type))
    return true;
  const char annotated = annotated_value_kind(dict_expr);
  return annotated && std::any_of(
                        entries.begin(),
                        entries.end(),
                        [&](const element_type_registry::entry &e) {
                          const char stored = scalar_kind(e.second);
                          return stored && stored != annotated &&
                                 !key.empty() && e.first == key;
                        });
}

exprt python_dict_handler::handle_dict_subscript(
  const exprt &dict_expr,
  const nlohmann::json &slice_node,
  const typet &expected_type,
  bool check_type)
{
  locationt location = converter_.get_location_from_decl(slice_node);
  typet list_type = type_handler_.get_list_type();

  // If expected_type is not provided, try to infer it from the dict's
  // annotation
  typet resolved_type = expected_type;
  if (resolved_type.is_nil() || resolved_type.is_empty())
    resolved_type = resolve_expected_type_for_dict_subscript(dict_expr);
  // An instance is read as the class it was stored as, not the first value's.
  // An int is read at the size of its cell, whatever it is compared with.
  resolved_type = type_handler::int_storage_type(
    stored_instance_type(dict_expr, slice_node, resolved_type, location));

  exprt key_expr = get_key_expr(slice_node);

  // Get dict.keys and dict.values
  exprt keys_member = build_member(dict_expr, "keys", list_type);
  exprt values_member = build_member(dict_expr, "values", list_type);

  // Use try_find_index so a missing key returns SIZE_MAX instead of asserting.
  // We then emit a cpp-throw KeyError for the not-found case, which allows
  // try/except KeyError blocks to catch it (Python semantics).
  const symbolt *find_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_try_find_index");
  if (!find_func)
    throw std::runtime_error(
      "__ESBMC_list_try_find_index not found - add it to list.c model");

  // Create temp for index result
  symbolt &index_var = converter_.create_tmp_symbol(
    slice_node, "$dict_idx$", size_type(), gen_zero(size_type()));

  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  converter_.add_instruction(index_decl);

  // Get element info for the key
  python_list list_handler(converter_, slice_node);
  list_elem_info key_info =
    list_handler.get_lookup_key_info(slice_node, key_expr);
  refuse_untyped_key(key_info.elem_symbol->get_type(), location);
  converter_.refuse_skipped_hash(
    key_expr.type(), "set or dict hashing", location);

  // Call try_find_index(keys, key, type_hash, size) — returns SIZE_MAX if
  // absent
  code_function_callt find_call;
  find_call.function() = build_symbol(*find_func);
  find_call.lhs() = build_symbol(index_var);
  find_call.arguments().push_back(keys_member);

  exprt key_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*key_info.elem_symbol);
    is_pointer_type(sym_type) &&
    to_pointer_type(sym_type).subtype == char_type2())
    key_arg = build_symbol(*key_info.elem_symbol);
  else
    key_arg = build_address_of(build_symbol(*key_info.elem_symbol));

  find_call.arguments().push_back(key_arg);
  find_call.arguments().push_back(build_symbol(*key_info.elem_type_sym));
  find_call.arguments().push_back(key_info.elem_size);
  find_call.type() = size_type();
  find_call.location() = location;
  converter_.add_instruction(key_lookup(find_call, key_expr, slice_node));

  // If index == SIZE_MAX the key was not found: throw KeyError so that
  // try/except KeyError handlers can catch it (instead of failing the
  // property).
  {
    // V.3: build the not-found check (index == SIZE_MAX) in IREP2.
    const BigInt size_max_val = power(2, bv_width(size_type())) - 1;
    exprt key_not_found = migrate_expr_back(equality2tc(
      symbol_expr2tc(index_var),
      constant_int2tc(
        size_type2(), size_max_val, integer2string(size_max_val))));

    std::string keyerror_msg = "KeyError: key not found in dictionary";
    std::string keyerror_type_str = "KeyError";
    typet keyerror_type = type_handler_.get_typet(keyerror_type_str);

    exprt msg_size_expr = constant_exprt(
      integer2binary(keyerror_msg.size() + 1, bv_width(size_type())),
      integer2string(keyerror_msg.size() + 1),
      size_type());
    typet str_arr_type = array_typet(char_type(), msg_size_expr);

    symbolt &err_msg_var = converter_.create_tmp_symbol(
      slice_node, "$keyerror_msg$", str_arr_type, exprt());
    code_declt err_msg_decl(build_symbol(err_msg_var));
    err_msg_decl.location() = location;

    exprt err_str =
      converter_.get_string_builder().build_string_literal(keyerror_msg);
    code_assignt err_msg_assign(build_symbol(err_msg_var), err_str);
    err_msg_assign.location() = location;

    exprt exc_struct("struct", keyerror_type);
    exc_struct.copy_to_operands(build_address_of(build_symbol(err_msg_var)));

    exprt raise_keyerror = side_effect_exprt("cpp-throw", keyerror_type);
    raise_keyerror.move_to_operands(exc_struct);
    raise_keyerror.location() = location;

    code_blockt throw_block;
    throw_block.copy_to_operands(err_msg_decl);
    throw_block.copy_to_operands(err_msg_assign);
    code_expressiont raise_code(raise_keyerror);
    raise_code.location() = location;
    throw_block.copy_to_operands(raise_code);

    code_ifthenelset key_check;
    key_check.cond() = std::move(key_not_found);
    key_check.then_case() = std::move(throw_block);
    key_check.location() = location;
    key_check.location().property("skipped");
    converter_.add_instruction(key_check);
  }

  // Get values[index] using list_at
  const symbolt *at_func = symbol_table_.find_symbol("c:@F@__ESBMC_list_at");
  if (!at_func)
    throw std::runtime_error("__ESBMC_list_at not found");

  // Create temp for the PyObject* result
  typet obj_ptr_type = pointer_typet(type_handler_.get_list_element_type());
  symbolt &obj_var = converter_.create_tmp_symbol(
    slice_node, "$dict_val_obj$", obj_ptr_type, exprt());

  code_declt obj_decl(build_symbol(obj_var));
  obj_decl.location() = location;
  converter_.add_instruction(obj_decl);

  // Call list_at(values, index)
  code_function_callt at_call;
  at_call.function() = build_symbol(*at_func);
  at_call.lhs() = build_symbol(obj_var);
  at_call.arguments().push_back(values_member);
  at_call.arguments().push_back(build_symbol(index_var));
  at_call.type() = std::move(obj_ptr_type);
  at_call.location() = location;
  converter_.add_instruction(at_call);

  // Extract obj->value (void* pointing to actual data)
  // Resolve symbol type to actual struct type before dereferencing
  typet element_type = type_handler_.get_list_element_type();
  if (element_type.is_symbol())
  {
    const symbol_typet &sym_type = to_symbol_type(element_type);
    const symbolt *elem_sym =
      symbol_table_.find_symbol(sym_type.get_identifier());
    if (elem_sym)
      element_type = elem_sym->get_type();
  }

  // Create dereference and explicitly set its type
  exprt deref_obj = build_dereference(build_symbol(obj_var), element_type);
  deref_obj.type() = std::move(element_type);
  exprt obj_value =
    build_member(deref_obj, "value", pointer_typet(empty_typet()));

  if (type_handler_.is_tagged_scalar_type(resolved_type))
  {
    return build_dereference(
      build_symbol(obj_var),
      type_handler_.get_tagged_object_type());
  }

  check_value_type(check_type, deref_obj, resolved_type, location);

  // A tagged value is already a PyObject header, unlike other values whose
  // item->value points at a nested payload. resolved_type can't be trusted
  // here: it comes from static inference, which misses dynamic typing.
  const element_type_registry::entries *entries =
    converter_.get_element_type_registry().find(
      get_internal_list_id(dict_expr.identifier().as_string(), false),
      type_slot::dict_value_types);
  // element_type was resolved to the struct above; is_tagged_scalar_type
  // matches on the symbol_typet identity instead.
  if (
    type_handler_.is_tagged_scalar_type(resolved_type) ||
    (entries &&
     reads_value_as_tagged(dict_expr, slice_node, *entries, resolved_type)))
    return build_dereference(
      build_symbol(obj_var), type_handler_.get_tagged_object_type());

  check_value_type(check_type, deref_obj, resolved_type, location);

  // Handle dict types
  if (!resolved_type.is_nil() && is_dict_type(resolved_type))
  {
    return retrieve_nested_dict_value(
      slice_node, obj_value, resolved_type, location);
  }

  // Handle list types
  if (type_handler::is_list_type(resolved_type))
  {
    exprt value_as_list_ptr_ptr =
      build_typecast(obj_value, pointer_typet(list_type));
    exprt list_ptr = build_dereference(value_as_list_ptr_ptr, list_type);
    list_ptr.type() = list_type;

    // Create a temporary symbol for this list to store in the type map
    symbolt &list_result = converter_.create_tmp_symbol(
      slice_node, "$dict_list_result$", list_type, exprt());

    code_declt list_decl(build_symbol(list_result));
    list_decl.location() = location;
    converter_.add_instruction(list_decl);

    code_assignt list_assign(build_symbol(list_result), list_ptr);
    list_assign.location() = std::move(location);
    converter_.add_instruction(list_assign);

    // Extract element type and record it for correct iteration
    if (dict_expr.is_symbol())
    {
      const symbolt *sym = symbol_table_.find_symbol(dict_expr.identifier());
      if (!sym)
      {
        log_warning(
          "Could not find symbol '{}' in symbol table for dict subscript type "
          "resolution",
          dict_expr.identifier());
      }
      else
      {
        std::string var_name = sym->name.as_string();
        nlohmann::json var_decl = json_utils::find_var_decl(
          var_name,
          converter_.get_current_func_name(),
          converter_.get_ast_json());

        if (
          !var_decl.empty() && var_decl.contains("value") &&
          var_decl["value"]["_type"] == "Call" &&
          var_decl["value"]["func"]["_type"] == "Name")
        {
          std::string func_name =
            var_decl["value"]["func"]["id"].get<std::string>();
          nlohmann::json func_def = json_utils::try_find_function(
            converter_.get_ast_json()["body"], func_name);

          if (
            !func_def.empty() && func_def.contains("returns") &&
            !func_def["returns"].is_null())
          {
            const auto &returns = func_def["returns"];
            if (
              returns.contains("slice") &&
              returns["slice"]["_type"] == "Tuple" &&
              returns["slice"]["elts"].size() >= 2)
            {
              const auto &value_type = returns["slice"]["elts"][1];
              if (
                value_type["_type"] == "Subscript" &&
                value_type.contains("slice") &&
                value_type["slice"].contains("id"))
              {
                std::string elem_type_str =
                  value_type["slice"]["id"].get<std::string>();
                typet elem_type = type_handler_.get_typet(elem_type_str);

                converter_.get_element_type_registry().record(
                  list_result.id.as_string(), "", elem_type);
              }
            }
          }
        }
      }
    }

    // Fallback: element type recorded at construction (literal dict whose
    // values are lists with a uniform element type).
    element_type_registry &registry = converter_.get_element_type_registry();
    if (registry.size(list_result.id.as_string()) == 0 && dict_expr.is_symbol())
    {
      const std::string &vals_id =
        get_internal_list_id(dict_expr.identifier().as_string(), false);
      if (!vals_id.empty())
      {
        const typet uniform = registry.uniform_element_type(
          vals_id, type_slot::dict_value_list_elems);
        if (uniform != typet())
          registry.record(list_result.id.as_string(), std::string(), uniform);
      }
    }

    return build_symbol(list_result);
  }

  // A heterogeneous int/float dict stores each value inline with its own
  // type_id and native bit pattern (the float path is disabled for mixed
  // dicts — see dict_construction.cpp — so there is no float_buf indirection).
  // {0: 1, 1: 2.5} resolves to int and would read 2.5's bits through the int
  // path; read as a float instead (int values widen; value equality still
  // holds), mirroring how .values()/dict_eq read a mixed dict. Only
  // literal-built dicts have a values-list in the map; a dict parameter returns
  // an empty id and falls through to the static paths below.
  const type2tc resolved2 =
    resolved_type.is_nil() ? get_empty_type() : migrate_type(resolved_type);
  if (is_signedbv_type(resolved2) || is_unsignedbv_type(resolved2))
  {
    const std::string dict_id = dict_expr.is_symbol()
                                  ? dict_expr.identifier().as_string()
                                  : std::string();
    const std::string vals_id =
      dict_id.empty() ? std::string() : get_internal_list_id(dict_id, false);
    if (
      !vals_id.empty() &&
      converter_.get_element_type_registry().has_mixed_numeric(
        vals_id, type_slot::dict_value_types))
      return read_as_float(deref_obj);
  }

  if (is_floatbv_type(resolved2))
    return read_as_float(deref_obj);

  // Handle integer types
  if (is_signedbv_type(resolved2) || is_unsignedbv_type(resolved2))
  {
    exprt value_as_int_ptr =
      build_typecast(obj_value, pointer_typet(resolved_type));
    exprt result = build_dereference(value_as_int_ptr, resolved_type);
    result.type() = std::move(resolved_type);
    return result;
  }

  // Handle boolean types
  if (is_bool_type(resolved2))
  {
    exprt value_as_bool_ptr =
      build_typecast(obj_value, pointer_typet(bool_type()));
    exprt result = build_dereference(value_as_bool_ptr, bool_type());
    result.type() = bool_type();
    return result;
  }

  // Handle non-char pointer types (e.g., Optional[T] stored as T*).
  // The value was stored by-reference (value_arg = address_of(T* var)), so
  // item->value points to a buffer holding the T* bytes.
  // Dereference as T** to recover the stored T* value.
  if (
    resolved_type.is_pointer() &&
    !type_utils::is_char_integer(resolved_type.subtype()) &&
    !resolved_type.is_nil())
  {
    exprt value_as_ptr_ptr =
      build_typecast(obj_value, pointer_typet(resolved_type));
    exprt result = build_dereference(value_as_ptr_ptr, resolved_type);
    result.type() = std::move(resolved_type);
    return result;
  }

  if (!is_dict_type(converter_.name_space().follow(resolved_type)))
  {
    exprt struct_value = read_struct_value(obj_value, resolved_type, true);
    if (!struct_value.is_nil())
      return struct_value;
  }

  refuse_untyped_aggregate_read(dict_expr, slice_node, resolved_type, location);

  // Default: cast void* to char* for string values
  exprt value_as_string =
    build_typecast(obj_value, gen_pointer_type(char_type()));
  return value_as_string;
}

exprt python_dict_handler::read_struct_value(
  const exprt &obj_value,
  const typet &type,
  bool as_reference)
{
  const typet underlying = converter_.name_space().follow(type);
  if (!underlying.is_struct())
    return nil_exprt();

  const pointer_typet ref_type(underlying);
  const bool by_reference = converter_.is_heap_migrated_class_type(underlying);
  exprt object =
    by_reference
      ? build_dereference(
          build_typecast(obj_value, gen_pointer_type(ref_type)), ref_type)
      : build_typecast(obj_value, ref_type);
  if (by_reference && as_reference)
    return object;
  exprt result = build_dereference(object, underlying);
  result.type() = underlying;
  return result;
}

void python_dict_handler::handle_dict_subscript_assign(
  const exprt &dict_expr,
  const exprt &key_expr,
  const exprt &assigned_value,
  const locationt &location,
  const nlohmann::json &node,
  codet &target_block)
{
  typet list_type = type_handler_.get_list_type();

  // A constructed instance arrives as a value struct; store a reference to a
  // heap copy, as a dict literal and a list do, so reads see one layout.
  const exprt value =
    converter_.is_heap_migrated_class_type(assigned_value.type())
      ? converter_.box_value_on_heap(
          assigned_value,
          location,
          *converter_.current_block,
          gen_pointer_type(assigned_value.type()))
      : assigned_value;

  exprt keys_member = build_member(dict_expr, "keys", list_type);
  exprt values_member = build_member(dict_expr, "values", list_type);

  // Check if key exists using membership test
  converter_.refuse_skipped_hash(
    key_expr.type(), "set or dict hashing", location);
  exprt key_exists = contains_key(key_expr, keys_member);

  // Create the "key exists" branch: update existing value
  code_blockt update_block;

  // Find __ESBMC_list_find_index function
  const symbolt *find_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_find_index");
  if (!find_func)
    throw std::runtime_error(
      "__ESBMC_list_find_index not found - add it to list.c model");

  // Find __ESBMC_list_set_at function
  const symbolt *set_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_set_at");
  if (!set_func)
    throw std::runtime_error(
      "__ESBMC_list_set_at not found - add it to list.c model");

  python_list list_handler(converter_, node);

  // Record the assigned value's type so a later subscript read can detect a
  // heterogeneous int/float dict: a value assigned via d[k]=v reaches the same
  // misread path as a mixed literal (see handle_dict_subscript). Only
  // literal-built dicts (including `{}` then assigned) have a values-list id.
  if (dict_expr.is_symbol())
  {
    const std::string vals_id =
      get_internal_list_id(dict_expr.identifier().as_string(), false);
    if (!vals_id.empty())
      converter_.get_element_type_registry().record(
        vals_id,
        dict_key_id(node, converter_.get_ast_json()),
        assigned_value.type(),
        type_slot::dict_value_types);
  }

  symbolt &index_var = converter_.create_tmp_symbol(
    node, "$dict_update_idx$", size_type(), gen_zero(size_type()));

  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  update_block.copy_to_operands(index_decl);

  // Get element info for the key
  list_elem_info key_info = list_handler.get_list_element_info(node, key_expr);

  // A loop over the dict reads its keys with the recorded type; without one
  // it reads each key as an untyped pointer (#9246).
  if (dict_expr.is_symbol())
  {
    const std::string keys_id =
      get_internal_list_id(dict_expr.identifier().as_string(), true);
    if (!keys_id.empty())
      converter_.get_element_type_registry().record(
        keys_id, key_info.elem_symbol->id.as_string(), key_expr.type());
  }

  // Call find_index(keys, key, type_hash, size) to get the index
  code_function_callt find_call;
  find_call.function() = build_symbol(*find_func);
  find_call.lhs() = build_symbol(index_var);
  find_call.arguments().push_back(keys_member);

  exprt key_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*key_info.elem_symbol);
    is_pointer_type(sym_type) &&
    to_pointer_type(sym_type).subtype == char_type2())
    key_arg = build_symbol(*key_info.elem_symbol);
  else
    key_arg = build_address_of(build_symbol(*key_info.elem_symbol));

  find_call.arguments().push_back(key_arg);
  find_call.arguments().push_back(build_symbol(*key_info.elem_type_sym));
  find_call.arguments().push_back(key_info.elem_size);
  find_call.type() = size_type();
  find_call.location() = location;
  update_block.copy_to_operands(key_lookup(find_call, key_expr, node));

  // Update value at index using list_set_at
  list_elem_info value_info = list_handler.get_list_element_info(node, value);

  code_function_callt set_value_call;
  set_value_call.function() = build_symbol(*set_func);
  set_value_call.arguments().push_back(values_member);
  set_value_call.arguments().push_back(build_symbol(index_var));

  exprt value_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*value_info.elem_symbol);
    is_pointer_type(sym_type) &&
    to_pointer_type(sym_type).subtype == char_type2())
    value_arg = build_symbol(*value_info.elem_symbol);
  else
    value_arg = build_address_of(build_symbol(*value_info.elem_symbol));

  const exprt value_float_type_id = float_type_id_arg(value_info);

  set_value_call.arguments().push_back(value_arg);
  set_value_call.arguments().push_back(build_symbol(*value_info.elem_type_sym));
  set_value_call.arguments().push_back(value_info.elem_size);
  set_value_call.arguments().push_back(value_float_type_id);
  set_value_call.arguments().push_back(
    converter_.get_type_handler().ptr_free_arg(
      value_arg, value_info.elem_symbol->get_type()));
  set_value_call.type() = bool_type();
  set_value_call.location() = location;

  // Create the "key doesn't exist" branch: push new key-value pair
  code_blockt insert_block;

  const symbolt *push_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_push");
  if (!push_func)
    throw std::runtime_error("__ESBMC_list_push not found");

  // Push key
  code_function_callt push_key_call;
  push_key_call.function() = build_symbol(*push_func);
  push_key_call.arguments().push_back(keys_member);
  push_key_call.arguments().push_back(key_arg);
  push_key_call.arguments().push_back(build_symbol(*key_info.elem_type_sym));
  push_key_call.arguments().push_back(key_info.elem_size);
  push_key_call.arguments().push_back(float_type_id_arg(key_info));
  push_key_call.arguments().push_back(
    converter_.get_type_handler().ptr_free_arg(
      key_arg, key_info.elem_symbol->get_type()));
  push_key_call.type() = bool_type();
  push_key_call.location() = location;
  insert_block.copy_to_operands(push_key_call);

  // Push value
  code_function_callt push_value_call;
  push_value_call.function() = build_symbol(*push_func);
  push_value_call.arguments().push_back(values_member);
  push_value_call.arguments().push_back(value_arg);
  push_value_call.arguments().push_back(
    build_symbol(*value_info.elem_type_sym));
  push_value_call.arguments().push_back(value_info.elem_size);
  push_value_call.arguments().push_back(value_float_type_id);
  push_value_call.arguments().push_back(
    converter_.get_type_handler().ptr_free_arg(
      value_arg, value_info.elem_symbol->get_type()));
  push_value_call.type() = bool_type();
  push_value_call.location() = location;

  if (holds_dict_lists(value.type()))
    store_dict_value_by_pointer(
      node,
      value,
      values_member,
      build_symbol(index_var),
      location,
      target_block,
      set_value_call,
      push_value_call);

  update_block.copy_to_operands(set_value_call);
  insert_block.copy_to_operands(push_value_call);

  // Create if-then-else: if (key_exists) { update } else { insert }
  code_ifthenelset if_stmt;
  if_stmt.cond() = std::move(key_exists);
  if_stmt.then_case() = std::move(update_block);
  if_stmt.else_case() = std::move(insert_block);
  if_stmt.location() = location;
  if_stmt.location().property("skipped");

  target_block.copy_to_operands(if_stmt);
}

exprt python_dict_handler::handle_dict_membership(
  const exprt &key_expr,
  const exprt &dict_expr,
  bool negated)
{
  typet list_type = type_handler_.get_list_type();
  exprt keys_member = build_member(dict_expr, "keys", list_type);
  const exprt key = intern_tuple_key(key_expr, key_expr.location());

  converter_.refuse_skipped_hash(
    key_expr.type(), "set or dict hashing", key_expr.location());
  exprt contains_result = contains_key(key, keys_member);

  return negated ? build_not(contains_result) : contains_result;
}

void python_dict_handler::handle_dict_delete(
  const exprt &dict_expr,
  const nlohmann::json &slice_node,
  codet &target_block)
{
  locationt location = converter_.get_location_from_decl(slice_node);
  typet list_type = type_handler_.get_list_type();

  exprt key_expr = get_key_expr(slice_node);

  // Get dict.keys and dict.values
  exprt keys_member = build_member(dict_expr, "keys", list_type);
  exprt values_member = build_member(dict_expr, "values", list_type);

  // First, check if key exists using membership test
  // This avoids calling __ESBMC_list_find_index on empty dict or missing key
  converter_.refuse_skipped_hash(
    key_expr.type(), "set or dict hashing", location);
  exprt key_exists = contains_key(key_expr, keys_member);

  // Create KeyError exception for when key doesn't exist
  std::string exc_type_str = "KeyError";
  typet keyerror_type = type_handler_.get_typet(exc_type_str);
  std::string error_msg = "KeyError: key not found in dictionary";

  // Build the error message as a string constant (+1 for null terminator,
  // matching the char[N+1] type produced by build_string_literal).
  exprt msg_size = constant_exprt(
    integer2binary(error_msg.size() + 1, bv_width(size_type())),
    integer2string(error_msg.size() + 1),
    size_type());
  typet str_type = array_typet(char_type(), msg_size);

  // Create a temporary variable to hold the error message string
  symbolt &error_msg_var = converter_.create_tmp_symbol(
    slice_node, "$keyerror_msg$", str_type, exprt());

  code_declt error_msg_decl(build_symbol(error_msg_var));
  error_msg_decl.location() = location;
  target_block.copy_to_operands(error_msg_decl);

  // Assign the string literal to the temp variable
  exprt error_string =
    converter_.get_string_builder().build_string_literal(error_msg);
  code_assignt error_msg_assign(build_symbol(error_msg_var), error_string);
  error_msg_assign.location() = location;
  target_block.copy_to_operands(error_msg_assign);

  // Construct exception struct with address of the temp variable
  exprt exception_struct("struct", keyerror_type);
  exception_struct.copy_to_operands(
    build_address_of(build_symbol(error_msg_var)));

  // Create the throw expression
  exprt raise_keyerror = side_effect_exprt("cpp-throw", keyerror_type);
  raise_keyerror.move_to_operands(exception_struct);
  raise_keyerror.location() = location;

  // Create the "then" branch: perform the actual deletion
  code_blockt delete_block;

  // Find __ESBMC_list_find_index function
  const symbolt *find_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_find_index");
  if (!find_func)
    throw std::runtime_error(
      "__ESBMC_list_find_index not found - add it to list.c model");

  // Find __ESBMC_list_remove_at function
  const symbolt *remove_func =
    symbol_table_.find_symbol("c:@F@__ESBMC_list_remove_at");
  if (!remove_func)
    throw std::runtime_error(
      "__ESBMC_list_remove_at not found - add it to list.c model");

  // Create temp for index result
  symbolt &index_var = converter_.create_tmp_symbol(
    slice_node, "$dict_del_idx$", size_type(), gen_zero(size_type()));

  code_declt index_decl(build_symbol(index_var));
  index_decl.location() = location;
  delete_block.copy_to_operands(index_decl);

  // Get element info for the key
  python_list list_handler(converter_, slice_node);
  list_elem_info key_info =
    list_handler.get_list_element_info(slice_node, key_expr);

  // Call find_index(keys, key, type_hash, size) to get the index of the key
  code_function_callt find_call;
  find_call.function() = build_symbol(*find_func);
  find_call.lhs() = build_symbol(index_var);
  find_call.arguments().push_back(keys_member);

  exprt key_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*key_info.elem_symbol);
    is_pointer_type(sym_type) &&
    to_pointer_type(sym_type).subtype == char_type2())
    key_arg = build_symbol(*key_info.elem_symbol);
  else
    key_arg = build_address_of(build_symbol(*key_info.elem_symbol));

  find_call.arguments().push_back(key_arg);
  find_call.arguments().push_back(build_symbol(*key_info.elem_type_sym));
  find_call.arguments().push_back(key_info.elem_size);
  find_call.type() = size_type();
  find_call.location() = location;
  delete_block.copy_to_operands(key_lookup(find_call, key_expr, slice_node));

  // Call list_remove_at(keys, index) to remove the key
  code_function_callt remove_key_call;
  remove_key_call.function() = build_symbol(*remove_func);
  remove_key_call.arguments().push_back(keys_member);
  remove_key_call.arguments().push_back(build_symbol(index_var));
  remove_key_call.type() = bool_type();
  remove_key_call.location() = location;
  delete_block.copy_to_operands(remove_key_call);

  // Call list_remove_at(values, index) to remove the corresponding value
  code_function_callt remove_value_call;
  remove_value_call.function() = build_symbol(*remove_func);
  remove_value_call.arguments().push_back(values_member);
  remove_value_call.arguments().push_back(build_symbol(index_var));
  remove_value_call.type() = bool_type();
  remove_value_call.location() = location;
  delete_block.copy_to_operands(remove_value_call);

  // Create the "else" branch: raise KeyError
  code_expressiont raise_code(raise_keyerror);
  raise_code.location() = location;

  // Create if-then-else: if (key_exists) { delete } else { raise KeyError }
  code_ifthenelset if_stmt;
  if_stmt.cond() = std::move(key_exists);
  if_stmt.then_case() = std::move(delete_block);
  if_stmt.else_case() = std::move(raise_code);
  if_stmt.location() = std::move(location);
  if_stmt.location().property("skipped");

  target_block.copy_to_operands(if_stmt);
}
