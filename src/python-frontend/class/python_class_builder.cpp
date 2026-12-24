#include <python_converter.h>
#include <symbol_id.h>
#include <json_utils.h>
#include <python-frontend/class/python_class_builder.h>
#include <python-frontend/converter/converter_internal.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/type/type_utils.h>
#include <util/irep/std_expr.h>
#include <util/expr/expr_util.h>
#include <util/irep/irep.h>
#include <util/lang/python_types.h>
#include <util/irep/std_code.h>
#include <util/symtab/symbol.h>

using namespace python_expr;

// Extracts the last identifier in a dotted name, e.g. "pkg.sub.Base" → "Base"
std::string python_class_builder::leaf(const std::string &dotted)
{
  auto p = dotted.rfind('.');
  return p == std::string::npos ? dotted : dotted.substr(p + 1);
}

/* Ensures a type symbol exists for a given class name.
 * Creates an incomplete struct type if the symbol is not yet defined. */
symbolt *python_class_builder::ensure_sym(const std::string &name)
{
  const std::string id = "tag-" + name;
  if (auto *s = conv_.symbol_table_.find_symbol(id))
    return s;

  locationt loc = conv_.get_location_from_decl(cls_);
  std::string mod = loc.get_file().as_string();

  struct_typet inc;
  inc.tag(name);
  inc.incomplete(true);
  symbolt sym = conv_.create_symbol(mod, name, id, loc, inc);
  sym.is_type = true;
  return conv_.symbol_table_.move_symbol_to_context(sym);
}

/* Handles inheritance: collects user-defined base classes and
 * merges their components (fields) into the derived struct type. */
/// Add the converted method \p sid to \p st's method table, reporting whether
/// it could be. get_function_definition does not always leave a symbol behind
/// -- a method whose body defines a class is not converted -- and
/// dereferencing that miss segfaulted, since the recovery here only ever
/// caught exceptions. Such a method stays callable directly; it is only absent
/// from the table, so dispatch through it may not resolve.
bool python_class_builder::register_method(
  struct_typet &st,
  const symbol_id &sid)
{
  const std::string id = sid.to_string();
  symbolt *method_symbol = conv_.symbol_table_.find_symbol(id);
  if (!method_symbol)
  {
    log_warning(
      "{}: no symbol after conversion, so it is missing from the class's "
      "method table; a class defined inside a method is not supported",
      id);
    return false;
  }

  try
  {
    exprt me = symbol_expr(*method_symbol);
    st.methods().emplace_back(me.name(), me.type());
  }
  catch (const std::exception &e)
  {
    log_error("Exception creating symbol_expr for {}: {}", id, e.what());
    return false;
  }

  return true;
}

/// Whether the parser marked \p base, as spelled, as a class of a module with
/// no model that CPython creates this class from (`unmodelled_class`).
bool python_class_builder::is_unmodelled_base(const std::string &base) const
{
  for (const auto &node : cls_["bases"])
    if (json_utils::dotted_name(node) == base)
      return node.value("unmodelled_class", false);
  return false;
}

bool python_class_builder::get_bases(struct_typet &st, codet &out)
{
  bool has_ud = false;
  auto &ids = st.add("bases").get_sub();

  for (const auto &bfull : pc_.bases())
  {
    // Resolve any import alias before further processing
    // e.g. "from enum import Enum as E" → leaf("E") → get_object_alias → "Enum"
    std::string base =
      leaf(json_utils::get_object_alias(conv_.ast(), leaf(bfull)));
    if (
      type_utils::is_builtin_type(base) ||
      type_utils::is_consensus_type(base) || type_utils::is_typeddict(base))
      continue;

    has_ud = true;
    auto *bsym = conv_.symbol_table_.find_symbol("tag-" + base);
    if (!bsym && !is_unmodelled_base(bfull))
    {
      // This class was reached before its base was built, through a type that
      // refers to it (#9634).
      conv_.process_forward_reference({{"_type", "Name"}, {"id", base}}, out);
      bsym = conv_.symbol_table_.find_symbol("tag-" + base);
    }
    if (!bsym && is_unmodelled_base(bfull))
    {
      conv_.unmodelled_base_classes_.emplace(pc_.name(), bfull);
      continue;
    }
    if (!bsym)
      throw std::runtime_error("Base class not found: " + base);

    const auto opaque = conv_.unmodelled_base_classes_.find(base);
    if (opaque != conv_.unmodelled_base_classes_.end())
      conv_.unmodelled_base_classes_.emplace(pc_.name(), opaque->second);

    ids.emplace_back(bsym->id);

    const auto &bty = static_cast<const struct_typet &>(bsym->get_type());
    // Bases sharing an ancestor (a diamond) each carry its attributes, which
    // name one slot of the instance.
    for (const auto &c : bty.components())
      if (!st.has_component(c.get_name()))
        st.components().push_back(c);
  }
  return has_ud;
}

/* Converts methods and annotated class-level attributes (AnnAssign)
 * into ESBMC symbols. Recursively processes referenced classes. */
/// Converting a method adds a component to the class symbol for each
/// `self.attr` store that add_self_attrs' straight-line scan misses, such as
/// one inside an `if`. Take them over so finalising the class with \p st does
/// not drop them and allocate an instance too small for its stores (#8503).
static void adopt_symbol_components(const symbolt &sym, struct_typet &st)
{
  const typet sym_type = sym.get_type();
  if (!sym_type.is_struct())
    return;
  for (const auto &c : to_struct_type(sym_type).components())
    if (!st.has_component(c.get_name()))
      st.components().push_back(c);
}

/// get_members converts only method definitions and annotated assignments; any
/// other class-body statement is dropped (a nested class is converted on its
/// own). Dropping is sound only for one that cannot raise or have a side effect
/// (#10222).
/// An unconverted `async def` evaluates its decorators, defaults and
/// annotations where it stands, so only one where those cannot raise is inert.
static bool is_inert_async_def(const nlohmann::json &def)
{
  const auto is_plain = [](const nlohmann::json &node, const char *key) {
    if (!node.contains(key) || node[key].is_null())
      return true;
    const std::string kind = node[key].value("_type", "");
    return kind == "Name" || kind == "Constant";
  };
  for (const auto &decorator : def["decorator_list"])
  {
    const std::string name = decorator.value("id", "");
    if (name != "staticmethod" && name != "classmethod")
      return false;
  }
  const nlohmann::json &args = def["args"];
  if (!args["defaults"].empty() || !is_plain(def, "returns"))
    return false;
  for (const auto &d : args["kw_defaults"])
    if (!d.is_null())
      return false;
  for (const char *group : {"posonlyargs", "args", "kwonlyargs"})
    for (const auto &arg : args.value(group, nlohmann::json::array()))
      if (!is_plain(arg, "annotation"))
        return false;
  return true;
}

static bool is_unpacking_assign(const nlohmann::json &stmt)
{
  if (stmt.value("_type", "") != "Assign")
    return false;
  const std::string kind = stmt["targets"][0].value("_type", "");
  return kind == "Tuple" || kind == "List";
}

static void collect_unpacked_names(
  const nlohmann::json &target,
  std::vector<std::string> &names)
{
  const std::string kind = target.value("_type", "");
  if (kind == "Name")
    names.push_back(target["id"].get<std::string>());
  else if (kind == "Starred")
    collect_unpacked_names(target["value"], names);
  else if (kind == "Tuple" || kind == "List")
    for (const auto &elt : target["elts"])
      collect_unpacked_names(elt, names);
}

static std::vector<std::string> ctor_seeded_names(const nlohmann::json &stmt)
{
  std::vector<std::string> names;
  if (is_unpacking_assign(stmt))
    collect_unpacked_names(stmt["targets"][0], names);
  else if (
    stmt.value("_type", "") == "AnnAssign" && stmt.contains("value") &&
    !stmt["value"].is_null() && stmt.contains("target") &&
    stmt["target"].contains("id"))
    names.push_back(stmt["target"]["id"].get<std::string>());
  return names;
}

/// Whether \p e is `a.b...` built from names alone, ending in `__doc__`.
static bool is_docstring_read(const nlohmann::json &e)
{
  if (!e.is_object() || e.value("_type", "") != "Attribute")
    return false;
  const nlohmann::json *base = &e["value"];
  while (base->value("_type", "") == "Attribute")
    base = &(*base)["value"];
  return e.value("attr", "") == "__doc__" && base->value("_type", "") == "Name";
}

static bool is_droppable_class_statement(const nlohmann::json &stmt)
{
  const auto is_constant = [](const nlohmann::json &e) {
    return e.is_object() && e.value("_type", "") == "Constant";
  };
  const std::string kind = stmt.value("_type", "");
  if (kind == "Pass" || kind == "ClassDef")
    return true;
  if (kind == "AsyncFunctionDef")
    return is_inert_async_def(stmt);
  if (kind == "Expr")
    return is_constant(stmt["value"]);
  if (kind != "Assign")
    return false;
  // Docstrings are not modelled, so `f.__doc__ = A.f.__doc__` (#12382)
  // changes nothing a program can observe.
  if (
    stmt["targets"].size() == 1 &&
    stmt["targets"][0].value("_type", "") == "Attribute" &&
    stmt["targets"][0].value("attr", "") == "__doc__" &&
    (is_constant(stmt["value"]) || is_docstring_read(stmt["value"])))
    return true;
  if (!is_constant(stmt["value"]))
    return false;
  for (const auto &target : stmt["targets"])
    if (target.value("_type", "") != "Name")
      return false;
  return true;
}

static void refuse_dropped_statements(
  const python_converter &conv,
  const nlohmann::json &class_node)
{
  for (const auto &n : class_node.at("body"))
  {
    const std::string kind = n.value("_type", "");
    if (
      kind != "FunctionDef" && kind != "AnnAssign" && !is_unpacking_assign(n) &&
      !is_droppable_class_statement(n))
      throw std::runtime_error(
        conv.get_location_from_decl(n).as_string() + ": the body of class '" +
        class_node.value("name", "") + "' has a statement of kind " + kind +
        ", which is not supported");
  }
}

void python_class_builder::get_members(
  struct_typet &st,
  codet &out,
  bool has_ud_base)
{
  symbolt *const class_sym = ensure_sym(pc_.name());
  std::string saved_class_name = conv_.current_class_name_;
  if (conv_.current_class_name_.empty())
  {
    // Extract class name from struct tag (e.g., "tag-int" -> "int")
    std::string class_name = st.tag().as_string();
    if (class_name.starts_with("tag-"))
      class_name = class_name.substr(4);
    conv_.current_class_name_ = class_name;
  }

  refuse_dropped_statements(conv_, cls_);
  for (const auto &n : cls_.at("body"))
  {
    const std::string kind = n.value("_type", "");
    if (kind == "FunctionDef")
    {
      std::string mname = n.value("name", "");
      if (mname == "__init__")
        mname = conv_.current_class_name_;

      // For class methods, we don't want the hierarchical path
      // Just the simple method name
      std::string saved_func_name = conv_.current_func_name_;
      conv_.current_func_name_ = "";

      conv_.get_function_definition(n);
      adopt_symbol_components(*class_sym, st);

      std::string saved_func_for_lookup = conv_.current_func_name_;
      conv_.current_func_name_ = mname;
      symbol_id method_sid = conv_.create_symbol_id();
      conv_.current_func_name_ = saved_func_for_lookup;

      if (!register_method(st, method_sid))
      {
        conv_.current_func_name_ = saved_func_name;
        continue;
      }

      conv_.current_func_name_ = saved_func_name;
    }
    else if (is_unpacking_assign(n))
      get_unpacked_attrs(n, st, out, has_ud_base);
    else if (kind == "AnnAssign")
    {
      // class-level annotated attribute, keyed by class alone as for a
      // module-level class, where attribute reads look it up
      const std::string saved_func_name = conv_.current_func_name_;
      conv_.current_func_name_.clear();
      build_annotation_class(n, out);
      conv_.get_var_assign(n, out);

      const std::string attr_name = n["target"]["id"].get<std::string>();
      symbol_id sid = conv_.create_symbol_id();
      conv_.current_func_name_ = saved_func_name;
      sid.set_object(attr_name);
      auto *sym = conv_.symbol_table_.find_symbol(sid.to_string());
      if (!sym)
        throw std::runtime_error("Class attribute not found");
      sym->static_lifetime = true;

      // Also expose the annotated class variable as a per-instance struct
      // component (Enum members stay class-level), so that reads and writes
      // through an instance — including a migrated `Class*` parameter — resolve
      // to the instance member rather than the shared class-level symbol.
      // Without the component, `obj.attr` on a pointer parameter dereferences
      // nothing (the read binds the class-level symbol) and `obj.attr += x`
      // aborts in the symex dereference layer on an empty pointee type.
      //
      // Add the component only when gen_ctor will default-initialise it from
      // the class variable's value — i.e. the exact condition under which it
      // emits a body: no user `__init__` (count is own-class only, hence also
      // exclude a user base, whose `__init__`/fields gen_ctor likewise skips)
      // and a simple constant/name default (a call-valued default cannot be
      // hoisted into the ctor body here). Otherwise the component would be left
      // nondet. Enum members stay class-level. Class variables also set as
      // `self.attr` in a method already get a component via add_self_attrs.
      const auto &val = n["value"];
      const bool simple_default =
        val.is_object() && (val.value("_type", "") == "Constant" ||
                            val.value("_type", "") == "Name");
      if (simple_default)
        add_class_var_component(st, attr_name, sym->get_type(), has_ud_base);
    }
  }
  conv_.current_class_name_ = saved_class_name;
}

void python_class_builder::build_annotation_class(
  const nlohmann::json &ann_assign,
  codet &out)
{
  // Check if annotation is a simple Name node with an "id" field
  // Complex types like Dict[str, Any] are Subscript nodes without direct
  // "id"
  if (
    !ann_assign.contains("annotation") ||
    !ann_assign["annotation"].contains("id") ||
    !ann_assign["annotation"]["id"].is_string())
    return;
  const std::string ann = ann_assign["annotation"]["id"].get<std::string>();
  if (conv_.symbol_table_.find_symbol("tag-" + ann))
    return;
  auto ref = json_utils::find_class((*conv_.ast_json)["body"], ann);
  if (!ref.empty())
  {
    auto save = conv_.current_class_name_;
    python_class_builder(conv_, ref).build(out); // recursive conversion
    conv_.current_class_name_ = save;
  }
}

void python_class_builder::add_class_var_component(
  struct_typet &st,
  const std::string &attr_name,
  const typet &attr_type,
  bool has_ud_base)
{
  if (
    st.has_component(attr_name) || has_ud_base ||
    pc_.methods().count("__init__") != 0 ||
    python_frontend::is_enum_class(conv_.current_class_name_, conv_.ast()))
    return;
  // A string default is a char array at the class-level symbol, but the
  // frontend represents string values as `char*` (a pointer to the
  // literal). Type the component as `char*` to match, so gen_ctor's
  // `self->attr = "..."` stores the pointer get_expr yields rather than
  // forcing a whole-array assignment through the instance pointer — which
  // a heap-migrated `Class*` instance cannot dereference (aborts with
  // "Can't construct rvalue reference to array type" — mopsa/
  // object_in_condition).
  const typet comp_type = type_utils::is_string_type(attr_type)
                            ? gen_pointer_type(char_type())
                            : attr_type;
  st.components().push_back(
    python_frontend::build_component(
      conv_.current_class_name_, attr_name, comp_type));
}

void python_class_builder::get_unpacked_attrs(
  const nlohmann::json &assign,
  struct_typet &st,
  codet &out,
  bool has_ud_base)
{
  conv_.get_var_assign(assign, out);
  std::vector<std::string> names;
  collect_unpacked_names(assign["targets"][0], names);
  for (const std::string &name : names)
  {
    symbol_id sid = conv_.create_symbol_id();
    sid.set_object(name);
    symbolt *sym = conv_.symbol_table_.find_symbol(sid.to_string());
    if (!sym)
      throw std::runtime_error("Class attribute not found");
    sym->static_lifetime = true;
    add_class_var_component(st, name, sym->get_type(), has_ud_base);
  }
}

/* Extracts instance attributes assigned to self (e.g., self.x = ...)
 * from within method bodies and adds them as struct fields. */
void python_class_builder::add_self_attrs(struct_typet &st)
{
  // Extract instance attributes (e.g., self.x = ...) from each method body
  for (const auto &n : cls_.at("body"))
    if (n.value("_type", "") == "FunctionDef")
      conv_.get_attributes_from_self(n, st);
  conv_.tag_none_flagged_attributes(cls_, st);
  conv_.add_presence_flags(cls_, st);
}

/* Generates a default constructor (__init__) when none is provided,
 * unless there is a user-defined base class or explicit __init__. */
void python_class_builder::gen_ctor(bool has_ud_base, struct_typet &st)
{
  const bool has_init = pc_.methods().count("__init__") > 0;
  if (has_init || has_ud_base)
    return;

  code_typet f;
  f.return_type() = none_type();

  locationt loc = conv_.get_location_from_decl(cls_);
  std::string mod = loc.get_file().as_string();

  symbol_id sid;
  sid.set_filename(mod);
  sid.set_class(conv_.current_class_name_);
  sid.set_function(conv_.current_class_name_);

  // Self parameter, with an explicit identifier so the body below can bind to
  // it (mirrors register_function_argument's `<func-id>@self` convention).
  const std::string self_id = sid.to_string() + "@self";
  code_typet::argumentt self;
  self.type() = gen_pointer_type(st);
  self.cmt_base_name("self");
  self.cmt_identifier(self_id);
  self.identifier(self_id);
  f.arguments().push_back(self);

  symbolt self_sym =
    conv_.create_symbol(mod, "self", self_id, loc, self.type());
  self_sym.lvalue = true;
  self_sym.is_parameter = true;
  self_sym.file_local = true;
  conv_.symbol_table_.add(self_sym);

  // Default-initialise each annotated class variable that carries a value, so a
  // freshly constructed instance observes the class default through its struct
  // component (e.g. `self->value = 0` for `class C: value: int = 0`). Without
  // this, a read of the component on a never-written instance — notably through
  // a `Class*` parameter — would observe an uninitialised (nondet) field.
  code_blockt body;
  const std::string saved_func = conv_.current_func_name_;
  conv_.current_func_name_ = conv_.current_class_name_;
  for (const auto &n : cls_.at("body"))
    for (const std::string &attr : ctor_seeded_names(n))
    {
      if (!st.has_component(attr))
        continue;

      const typet &comp_type = st.get_component(attr).type();
      // st is a resolved struct (the class type), so build *(self).attr in
      // IREP2 (V.3).
      exprt deref = build_dereference(symbol_expr(self_sym), st);
      exprt member = build_member(deref, attr, comp_type);

      // Seed from the class attribute, not the class body's value: a store
      // such as `C.attr = v`, e.g. from a class decorator, may have rebound
      // it, and the value may read a name only the class body binds. A str
      // attribute is a char array and its component a char*.
      symbol_id attr_sid;
      attr_sid.set_filename(mod);
      attr_sid.set_class(conv_.current_class_name_);
      attr_sid.set_object(attr);
      const symbolt *class_attr =
        conv_.symbol_table_.find_symbol(attr_sid.to_string());
      const bool by_address =
        class_attr && (is_unpacking_assign(n) ||
                       type_utils::is_string_type(class_attr->get_type()));
      exprt value = class_attr && class_attr->get_type() == comp_type
                      ? symbol_expr(*class_attr)
                    : by_address
                      ? conv_.get_string_handler().get_array_base_address(
                          symbol_expr(*class_attr))
                      : conv_.get_expr(n["value"]);
      if (value.type() != comp_type)
        value.make_typecast(comp_type);

      code_assignt assign(member, value);
      assign.location() = loc;
      body.copy_to_operands(assign);
    }
  conv_.current_func_name_ = saved_func;
  for (const exprt &clear :
       python_converter::presence_flag_clears(st, symbol_expr(self_sym)))
    body.copy_to_operands(clear);

  symbolt ctor = conv_.create_symbol(
    mod, conv_.current_class_name_, sid.to_string(), loc, f);
  ctor.set_value(migrate_expr(body));
  ctor.lvalue = true;

  conv_.symbol_table_.add(ctor);
  st.methods().emplace_back(ctor.name, ctor.get_type());
}

// Check if any base class is TypedDict
bool python_class_builder::is_typeddict_class() const
{
  for (const auto &bfull : pc_.bases())
  {
    std::string base = leaf(bfull);
    if (type_utils::is_typeddict(base))
      return true;
  }
  return false;
}

// Main entry point: converts a Python class node into an ESBMC struct type
// and populates the symbol table with all members and metadata.
void python_class_builder::build(codet &out)
{
  // Ensure an incomplete class symbol exists
  symbolt *sym = ensure_sym(pc_.name());
  assert(sym && sym->is_type);

  // Skip if already complete (prevents infinite recursion).
  // Exception: if the existing type is an empty struct (a model-file stub like
  // 'class List: pass' in models/typing.py), allow the user-defined class with
  // actual fields to override it.
  if (!sym->get_type().incomplete())
  {
    bool is_model_stub = is_struct_type(migrate_symbol_type(*sym)) &&
                         to_struct_type(sym->get_type()).components().empty();
    if (!is_model_stub)
    {
      // A class tag is keyed by name alone, so a same-named class in another
      // module never gets its own symbol: whichever was converted first wins
      // and this definition's methods and fields are never emitted, binding
      // every unqualified use to the other class and answering wrongly
      // (#7397). Refuse instead, as the function-scope collision does (#7541).
      const std::string here =
        conv_.get_location_from_decl(cls_).file().as_string();
      const std::string there = sym->module.as_string();
      // An always-loaded model's classes carry the program file as their
      // module, so they are exempted by the here == there test below rather
      // than by anything model-specific; only a class being built *from* a
      // model file needs excluding here.
      const bool models_involved = conv_.is_model_file(cls_);
      // Only when the file under verification is one of the two. Two imported
      // modules that each define the name are left alone: the unused one being
      // dropped is unobservable, and refusing would reject a program ESBMC
      // answers correctly today.
      const bool involves_program_file =
        conv_.is_program_file(here) || conv_.is_program_file(there);
      if (
        !models_involved && involves_program_file && !here.empty() &&
        !there.empty() && here != there)
        throw std::runtime_error(
          "class '" + pc_.name() + "' is defined in both '" + there +
          "' and '" + here +
          "'; ESBMC keys a class symbol by name alone, so the definitions "
          "would share one symbol. Rename one of them.");
      return;
    }
  }

  {
    typet t = sym->get_type();
    t.remove(irept::a_incomplete);
    sym->set_type(migrate_type(t));
  }

  // Handle TypedDict classes: they should be treated as dict types
  // TypedDict provides type hints for dictionaries but at runtime
  // they are just regular dicts
  if (is_typeddict_class())
  {
    // Create a dict type alias for this TypedDict class
    // The dict handler provides the canonical dict struct type
    typet dict_type = conv_.get_dict_handler()->get_dict_struct_type();
    sym->set_type(migrate_type(dict_type));
    conv_.current_class_name_.clear();
    return;
  }

  // Create struct type for this class
  struct_typet st;
  conv_.current_class_name_ = pc_.name();
  st.tag(conv_.current_class_name_);

  // Collect inheritance and instance attributes
  const bool has_ud_base = get_bases(st, out);
  add_self_attrs(st);

  // Partial commit allows nested lookups while building members
  sym->set_type(migrate_type(st));

  // Add methods, class attributes, and default constructor
  get_members(st, out, has_ud_base);
  gen_ctor(has_ud_base, st);

  // Finalize type and clear context. The seam drops the methods list and the
  // components' access, which no Python reader needs.
  sym->set_type(migrate_type(st));
  conv_.current_class_name_.clear();
}
