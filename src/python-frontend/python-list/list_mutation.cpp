#include "python_list_internal.h"

#include <util/expr/string_constant.h>
#include <util/lang/c_typecast.h>

using namespace python_expr;
using namespace python_list_detail;

// A tagged (PyObject-shaped) element already carries its own runtime
// value/type_id/size -- hashing its wrapper struct's static C type would bake
// in a single compile-time type_id, losing whichever branch actually ran.
// Forward its own fields instead, exactly like list elements already store
// their type_id alongside the value.
list_elem_info python_list::get_tagged_element_info(
  const nlohmann::json &op,
  const exprt &elem)
{
  const locationt location = converter_.get_location_from_decl(op);

  // type_id, value and size are three reads, so a call such as ops.pop() is
  // bound first or each read would run it again (#8913).
  exprt tagged;
  const exprt binding = converter_.bind_operand_read_twice(elem, op, tagged);
  if (binding.is_nil())
    throw std::runtime_error(
      "appending the result of a call to a list is not supported here");
  if (binding != tagged)
    converter_.add_instruction(code_expressiont(binding));

  symbolt &elem_type_sym =
    converter_.create_tmp_symbol(op, "$list_elem_type$", size_type(), exprt());
  code_assignt type_id_assign(
    build_symbol(elem_type_sym), build_member(tagged, "type_id", size_type()));
  type_id_assign.location() = location;
  converter_.add_instruction(type_id_assign);

  const typet char_ptr_type = pointer_typet(char_type());
  symbolt &elem_symbol = converter_.create_tmp_symbol(
    op, "$list_elem_value$", char_ptr_type, exprt());
  code_assignt value_assign(
    build_symbol(elem_symbol),
    build_typecast(
      build_member(tagged, "value", pointer_typet(empty_typet())),
      char_ptr_type));
  value_assign.location() = location;
  converter_.add_instruction(value_assign);

  list_elem_info tagged_info;
  tagged_info.elem_type_sym = &elem_type_sym;
  tagged_info.elem_symbol = &elem_symbol;
  tagged_info.elem_size = build_member(tagged, "size", size_type());
  tagged_info.location = location;
  return tagged_info;
}

// The width of a str held in a fixed char buffer, or 0 for any other type.
static size_t str_buffer_width(const type2tc &type)
{
  if (
    !is_array_type(type) ||
    !type_utils::is_char_storage(to_array_type(type).subtype))
    return 0;
  const expr2tc &size = to_array_type(type).array_size;
  return is_constant_int2t(size) ? to_constant_int2t(size).value.to_uint64()
                                 : 0;
}

// The pointer p in `(*p).type_id == ...`, the condition of the read that
// extract_pyobject_value builds for a list element of erased (any) type; nil
// when \p key has no such condition.
static exprt any_element_object(const exprt &key)
{
  if (
    !python_expr::is_void_pointer(key.type()) || key.id() != "if" ||
    key.op0().id() != "=")
    return nil_exprt();
  const exprt &type_id = key.op0().op0();
  if (
    type_id.id() != "member" || type_id.component_name() != "type_id" ||
    type_id.op0().id() != "dereference")
    return nil_exprt();
  return type_id.op0().op0();
}

exprt python_list::erased_element_object(const exprt &value)
{
  // The exact rebuild keeps a user conditional with a similar shape out.
  const exprt obj = any_element_object(value);
  return obj.is_not_nil() && value == extract_erased_element(obj) ? obj
                                                                  : nil_exprt();
}

exprt python_list::extract_erased_element(const exprt &obj)
{
  return extract_pyobject_value(obj, any_type(), false, /*string_safe=*/true);
}

list_elem_info
python_list::get_lookup_key_info(const nlohmann::json &op, const exprt &key)
{
  if (converter_.get_type_handler().is_tagged_scalar_type(key.type()))
    return get_tagged_element_info(op, key);
  return get_erased_key_info(op, key);
}

list_elem_info
python_list::get_erased_key_info(const nlohmann::json &op, const exprt &key)
{
  // Hashing the erased void* type would match no stored key (#8913); the
  // element carries its own type_id, value and size, as a stored key does.
  const exprt obj = erased_element_object(key);
  if (obj.is_not_nil())
    return get_tagged_element_info(
      op, build_dereference(obj, obj.type().subtype()));
  return get_list_element_info(op, key);
}

// The tag stamps a float payload with the hash of `double`, the same hash the
// non-tagged push path passes as float_type_id, so the model can route it
// through __ESBMC_float_buf.
exprt python_list::tagged_float_type_id(bool enable_float_path) const
{
  if (!enable_float_path)
    return from_integer(BigInt(0), size_type());
  return converter_.get_type_handler().tagged_scalar_type_id(double_type());
}

// Only build_push_list_call, build_insert_list_call and get_lookup_key_info
// handle a tagged element; they call get_tagged_element_info directly. Every
// other caller stamps the hash of the wrapper's static C type, which never
// matches the element's runtime type_id, so list.count() answered 0 and proved
// `count(x) == 0`.
// Refuse the way `operator In` already does rather than answer wrongly.
static void reject_tagged_element(const type_handler &th, const exprt &elem)
{
  if (th.is_tagged_scalar_type(elem.type()))
    throw std::runtime_error(
      "this list operation on a dynamically-typed element is not yet "
      "supported");
}

list_elem_info python_list::get_list_element_info(
  const nlohmann::json &op,
  const exprt &raw_elem)
{
  // A function is stored by its address; storing the code symbol itself
  // aborts with "got invalid code for function" (#6640, #8371). A call comes
  // back as a call statement, which the temp cannot hold (#4699, #8891).
  exprt elem =
    decay_function_to_pointer(to_value_expr(raw_elem, converter_.name_space()));
  // Indexing a str gives a char here, but in Python it is a one-character str.
  if (type_utils::is_char_integer(elem.type()))
    elem = converter_.get_string_handler().char_to_string(elem);
  const type_handler type_handler_ = converter_.get_type_handler();
  reject_tagged_element(type_handler_, elem);
  elem = cast_to(elem, type_handler::int_storage_type(elem.type()));
  locationt location = converter_.get_location_from_decl(op);

  const std::string elem_type_name =
    type_handler_.element_type_name(elem.type());
  converter_.note_stored_tuple(elem.type());

  // Create type name as null-terminated char array
  const typet type_name_type =
    type_handler_.build_array(char_type(), elem_type_name.size() + 1);
  std::vector<unsigned char> type_name_str(
    elem_type_name.begin(), elem_type_name.end());
  type_name_str.push_back('\0');
  exprt type_name_expr =
    converter_.make_char_array_expr(type_name_str, type_name_type);

  // Create and declare temporary symbol for element type
  symbolt &elem_type_sym = converter_.create_tmp_symbol(
    op, "$list_elem_type$", size_type(), type_name_expr);

  // TODO: Eventually we should build a reverse index of hash => type into the
  // context this will allow better verification counter-examples.
  constant_exprt hash_value(size_type());
  hash_value.set_value(integer2binary(
    std::hash<std::string>{}(elem_type_name), config.ansi_c.address_width));
  code_assignt hash_assignment(build_symbol(elem_type_sym), hash_value);
  hash_assignment.location() = location;
  converter_.add_instruction(hash_assignment);

  // Create and declare temporary symbol for list element
  symbolt &elem_symbol =
    converter_.create_tmp_symbol(op, "$list_elem$", elem.type(), elem);
  code_declt elem_decl(build_symbol(elem_symbol));
  elem_decl.copy_to_operands(elem);
  elem_decl.location() = location;
  converter_.add_instruction(elem_decl);

  // Calculate element size in bytes
  exprt elem_size;

  // None type: store pointer directly without copying
  // Set size to 0 so memcpy is skipped and NULL is preserved
  if (
    const type2tc sym_type = migrate_symbol_type(elem_symbol);
    is_pointer_type(sym_type) &&
    to_pointer_type(sym_type).subtype == get_bool_type())
  {
    elem_size = from_integer(BigInt(0), size_type());
  }
  // Handle struct types (such as dictionaries and user-defined classes).
  // The element type may be a symbol_typet reference (e.g. "tag-A") rather
  // than a plain struct_typet, so follow the type before checking is_struct().
  else if (
    is_struct_type(
      converter_.name_space().follow(migrate_symbol_type(elem_symbol))))
  {
    const type2tc resolved =
      converter_.name_space().follow(migrate_symbol_type(elem_symbol));

    // Measure the struct by its true byte size via the canonical computation.
    // A hand-rolled component sum mistakes array- and struct-typed components
    // (e.g. a tuple key of strings, whose elements are char[N]) for pointers,
    // over-reporting the size and tripping an out-of-bounds copy in
    // __ESBMC_copy_value. A struct member that is a dynamically- or
    // infinitely-sized array has no static size; type_byte_size throws there,
    // so fall back to pointer width as the legacy summation did.
    BigInt total_size;
    try
    {
      total_size = type_byte_size(resolved, &converter_.name_space());
    }
    catch (const array_type2t::array_size_excp &)
    {
      total_size = config.ansi_c.pointer_width() / 8;
    }
    // The empty tuple has no bytes; copying a pointer's width out of it reads
    // past its end.
    if (
      total_size == 0 &&
      !converter_.get_tuple_handler().is_tuple_type(elem_symbol.get_type()))
      total_size = config.ansi_c.pointer_width() / 8;

    elem_size = from_integer(total_size, size_type());
  }
  // For non-char, non-bool pointer types (e.g., a list held as PyListObj*, or
  // Optional[T] stored as T*):
  // pointer_typet has no width() attribute, so we must use pointer_width here
  // rather than falling to the generic else branch which calls width().
  else if (
    const type2tc sym_type = migrate_symbol_type(elem_symbol);
    is_pointer_type(sym_type) &&
    !type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
  {
    const size_t pointer_size_bytes = config.ansi_c.pointer_width() / 8;
    elem_size = from_integer(BigInt(pointer_size_bytes), size_type());
  }
  // For string pointers (char*), calculate length at runtime using strlen
  else if (
    const type2tc sym_type = migrate_symbol_type(elem_symbol);
    is_pointer_type(sym_type) &&
    type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
  {
    // Call strlen to get actual string length
    const symbolt *strlen_symbol =
      converter_.symbol_table().find_symbol("c:@F@strlen");
    if (!strlen_symbol)
    {
      throw std::runtime_error("strlen function not found in symbol table");
    }

    // Create temp variable to store strlen result
    symbolt &strlen_result = converter_.create_tmp_symbol(
      op, "$strlen_result$", size_type(), gen_zero(size_type()));
    code_declt strlen_decl(build_symbol(strlen_result));
    strlen_decl.location() = location;
    converter_.add_instruction(strlen_decl);

    // Call strlen(elem_symbol)
    code_function_callt strlen_call;
    strlen_call.function() = build_symbol(*strlen_symbol);
    strlen_call.lhs() = build_symbol(strlen_result);
    strlen_call.arguments().push_back(build_symbol(elem_symbol));
    strlen_call.type() = size_type();
    strlen_call.location() = location;
    converter_.add_instruction(strlen_call);

    // Add 1 for null terminator: size = strlen(s) + 1. strlen_result is a
    // synthetic size_type symbol, so build the addition in IREP2 (V.3).
    elem_size = build_add(
      build_symbol(strlen_result),
      from_integer(1, strlen_result.get_type()),
      strlen_result.get_type());
  }
  // A char array may be NUL-padded: a str unpacked from a tuple (#5571) or
  // read by input() (#10376). Its identity for membership and dict-key
  // comparisons is the content, not the storage width. Store and probe with
  // content-length + 1 bytes so a padded 'B' and a tight 'B' literal agree on
  // size. The length is a loop-free ITE chain over the fixed width
  // — a strlen() call here would hide the size behind a loop and return
  // garbage under --no-unwinding-assertions with a small --unwind (the
  // github_3560_2_fail false-SUCCESSFUL). Content without a NUL (e.g. a
  // fully symbolic buffer) keeps the full width, the pre-#5571 behaviour.
  else if (
    const size_t width = str_buffer_width(migrate_symbol_type(elem_symbol)))
  {
    exprt sz = from_integer(BigInt(width), size_type());
    for (size_t i = width; i-- > 0;)
    {
      exprt ch =
        build_index(build_symbol(elem_symbol), from_integer(i, index_type()));
      exprt is_nul = equality_exprt(ch, gen_zero(char_type()));
      sz = if_exprt(is_nul, from_integer(i + 1, size_type()), sz);
    }
    elem_size = std::move(sz);
  }
  else
  {
    // Handle arrays and other types
    constexpr size_t BITS_PER_BYTE = 8;
    constexpr size_t DEFAULT_SIZE = 1;

    size_t elem_size_bytes = DEFAULT_SIZE;
    try
    {
      if (is_array_type(migrate_symbol_type(elem_symbol)))
      {
        const size_t subtype_size_bits =
          std::stoull(elem.type().subtype().width().as_string(), nullptr, 10);

        const array_typet &array_type =
          static_cast<const array_typet &>(elem_symbol.get_type());

        const size_t array_length =
          std::stoull(array_type.size().value().as_string(), nullptr, 2);

        elem_size_bytes = (array_length * subtype_size_bits) / BITS_PER_BYTE;
      }
      else
      {
        const size_t type_width_bits =
          std::stoull(elem_symbol.get_type().width().as_string(), nullptr, 10);

        elem_size_bytes = type_width_bits / BITS_PER_BYTE;
      }
    }
    catch (std::invalid_argument &)
    {
      elem_size_bytes = DEFAULT_SIZE;
    }

    // A char array with statically-unknown length -- e.g. a string component
    // recovered from a bare tuple[str, ...] annotation with no literal to
    // size it from (#5444) -- is declared with 0 bytes of storage. Reading a
    // real string out of it (e.g. via a runtime strlen) is not just
    // unsizeable, it is a genuine out-of-bounds access on a 0-byte object:
    // ESBMC's pointer-safety model has no bytes to dereference there, so a
    // "recovered" size would report a spurious CWE-125 violation on
    // perfectly valid Python instead of the real property. Refuse cleanly
    // rather than fabricate an unsound size (issue #5444, deferred item 1).
    if (elem_size_bytes == 0)
    {
      throw std::runtime_error("Element size cannot be zero");
    }

    elem_size = from_integer(BigInt(elem_size_bytes), size_type());
  }

  // A bool element is stored via its address and compared byte-wise by the
  // OM, so it must be widened to a long (8 bytes). Doing this only in the push
  // path left every lookup query at bool's native 1-byte size while the stored
  // element was 8 bytes, so __ESBMC_values_equal's size check never matched —
  // bool dict keys, set elements, and list membership/count/dict.get all
  // failed. Normalizing here, the single point every storage and lookup path
  // funnels through, keeps the two sides consistent. The type hash stays the
  // bool hash computed above, so only the stored representation/size widens.
  if (is_bool_type(type_utils::scalar_kind(elem.type())))
  {
    symbolt &bool_as_long = converter_.create_tmp_symbol(
      op,
      "$bool_as_long$",
      signedbv_typet(config.ansi_c.long_int_width),
      exprt());
    code_declt bool_long_decl(build_symbol(bool_as_long));
    bool_long_decl.copy_to_operands(build_typecast(
      build_symbol(elem_symbol), signedbv_typet(config.ansi_c.long_int_width)));
    bool_long_decl.location() = location;
    converter_.add_instruction(bool_long_decl);

    list_elem_info bool_info;
    bool_info.elem_type_sym = &elem_type_sym;
    bool_info.elem_symbol = &bool_as_long;
    bool_info.elem_size =
      from_integer(BigInt(config.ansi_c.long_int_width / 8), size_type());
    bool_info.location = std::move(location);
    return bool_info;
  }

  // Build and return the push function call
  list_elem_info elem_info;
  elem_info.elem_type_sym = &elem_type_sym;
  elem_info.elem_symbol = &elem_symbol;
  elem_info.elem_size = std::move(elem_size);
  elem_info.location = std::move(location);
  return elem_info;
}

namespace
{
/// The PyObject pointer `item` of a list subscript target `*(T *)item->value`,
/// or nullptr when @p lhs has another shape.
const exprt *list_item_of_store_target(const exprt &lhs)
{
  if (lhs.id() != "dereference" || lhs.op0().id() != "typecast")
    return nullptr;
  const exprt &value = lhs.op0().op0();
  if (
    value.id() != "member" || value.get("component_name") != "value" ||
    value.op0().id() != "dereference")
    return nullptr;
  return &value.op0().op0();
}

/// The non-negative literal index of a subscript, or SIZE_MAX when the index
/// is not known statically.
size_t literal_subscript_index(const nlohmann::json &subscript)
{
  const nlohmann::json &slice = subscript["slice"];
  if (
    slice.value("_type", "") == "Constant" && slice.contains("value") &&
    slice["value"].is_number_unsigned())
    return slice["value"].get<size_t>();
  return SIZE_MAX;
}
} // namespace

bool python_list::is_element_store_target(const exprt &lhs)
{
  return list_item_of_store_target(lhs) != nullptr;
}

void python_list::record_element_store(
  const nlohmann::json &subscript,
  const std::string &elem_id,
  const typet &elem_type)
{
  const nlohmann::json &container = subscript["value"];
  if (container.value("_type", "") != "Name")
    return;
  const exprt list = converter_.get_expr(container);
  if (list.is_symbol())
    elem_types().replace(
      list.identifier().as_string(),
      literal_subscript_index(subscript),
      elem_id,
      elem_type);
}

/// Whether a list slot holding @p type may share its payload with a copy of
/// the list: list copies keep the PyObject record of a non-scalar element
/// verbatim (#5102), so a store must not write through it.
bool python_list::has_shared_payload(const typet &type) const
{
  if (converter_.get_type_handler().is_tagged_scalar_type(type))
    return false;
  if (type.is_pointer())
    return !type_utils::is_char_storage(type.subtype()) &&
           !type.subtype().is_code();
  return type.is_struct() || type.id() == "symbol";
}

void python_list::retype_element_store(exprt &lhs, exprt &rhs)
{
  const tuple_handler &tuples = converter_.get_tuple_handler();
  const bool retypes_tuple =
    lhs.type() != rhs.type() &&
    (tuples.is_tuple_type(lhs.type()) || tuples.is_tuple_type(rhs.type()));
  const bool rebinds_shared =
    lhs.type() == rhs.type() && has_shared_payload(lhs.type());
  if (!retypes_tuple && !rebinds_shared)
    return;

  const typet obj_type = converter_.get_type_handler().get_list_element_type();
  const exprt *item = list_item_of_store_target(lhs);
  if (!item || item->type() != pointer_typet(obj_type))
    return;

  // A named element lets compare()'s fast path read the slot's new type.
  symbolt &stored = converter_.create_tmp_symbol(
    list_value_, "$list_store$", rhs.type(), exprt());
  code_declt stored_decl(build_symbol(stored));
  stored_decl.copy_to_operands(rhs);
  stored_decl.location() = converter_.get_location_from_decl(list_value_);
  converter_.add_instruction(stored_decl);
  const exprt holder = build_list_from_exprs({build_symbol(stored)});
  const exprt fresh = build_list_at_call(
    holder, from_integer(BigInt(0), size_type()), list_value_);

  if (retypes_tuple)
    record_element_store(list_value_, stored.id.as_string(), rhs.type());

  lhs = build_dereference(*item, obj_type);
  rhs = build_dereference(fresh, obj_type);
}

exprt python_list::allocate_constructed_object(const exprt &lhs)
{
  const symbolt *new_obj_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_new_object");
  assert(new_obj_sym && "__ESBMC_new_object model required");

  // Allocating straight into a list slot would write through a payload a copy
  // of the list may share, so allocate into a temporary and rebind the slot.
  const bool into_slot =
    list_item_of_store_target(lhs) && has_shared_payload(lhs.type());
  exprt self = lhs;
  if (into_slot)
  {
    symbolt &tmp = converter_.create_tmp_symbol(
      list_value_, "$ctor_obj$", lhs.type(), exprt());
    self = build_symbol(tmp);
    code_declt decl(self);
    decl.location() = converter_.get_location_from_decl(list_value_);
    converter_.add_instruction(decl);
  }

  code_function_callt alloc_call;
  alloc_call.lhs() = self;
  alloc_call.function() = symbol_expr(*new_obj_sym);
  converter_.add_instruction(alloc_call);

  if (into_slot)
  {
    exprt slot = lhs;
    exprt value = self;
    retype_element_store(slot, value);
    code_assignt rebind(slot, value);
    rebind.location() = converter_.get_location_from_decl(list_value_);
    converter_.add_instruction(rebind);
  }
  return self;
}

/// A constructed instance reaches a list literal as a *value* struct
/// (function_call_expr's no-LHS constructor path), but every element read emits
/// `*(Cls **)item->value`. Storing the struct's bytes therefore made
/// `[Car(120)][0].speed` read the speed field back as a pointer (#7685). Box it
/// onto a non-expiring object and store that, the same model `return
/// ClassName(...)` already uses -- the address of the caller's stack temp would
/// dangle as soon as the literal sits inside a function. Dict values share
/// this layout.
exprt python_list::as_object_reference(
  const nlohmann::json &op,
  const exprt &elem)
{
  if (!converter_.is_heap_migrated_class_type(elem.type()))
    return elem;

  return converter_.box_value_on_heap(
    elem,
    converter_.get_location_from_decl(op),
    *converter_.current_block,
    gen_pointer_type(elem.type()));
}

/// The element to forward as a tagged object: @p elem itself when it is one,
/// or the object a pop() read an element of erased type from. Erased, the
/// element would be read as a pointer and overrun a short str payload (#8913).
static exprt tagged_element_source(const type_handler &th, const exprt &elem)
{
  if (th.is_tagged_scalar_type(elem.type()))
    return elem;
  if (!python_expr::is_void_pointer(elem.type()) || elem.id() != "dereference")
    return nil_exprt();
  const exprt &cast = elem.op0();
  if (cast.id() != "typecast" || cast.op0().id() != "member")
    return nil_exprt();
  const exprt &value = cast.op0();
  if (value.component_name() != "value" || value.op0().id() != "dereference")
    return nil_exprt();
  const exprt &object = value.op0().op0();
  return build_dereference(object, object.type().subtype());
}

exprt python_list::build_push_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &elem_in,
  bool enable_float_path)
{
  const exprt elem = as_object_reference(op, elem_in);

  const exprt tagged =
    tagged_element_source(converter_.get_type_handler(), elem);
  if (tagged.is_not_nil())
  {
    const list_elem_info elem_info = get_tagged_element_info(op, tagged);
    const symbolt *push_tagged_sym =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_push_tagged");
    if (!push_tagged_sym)
      throw std::runtime_error("Push (tagged) function symbol not found");

    code_function_callt push_tagged_call;
    push_tagged_call.function() = build_symbol(*push_tagged_sym);
    push_tagged_call.arguments().push_back(build_symbol(list));
    push_tagged_call.arguments().push_back(
      build_symbol(*elem_info.elem_symbol));
    push_tagged_call.arguments().push_back(
      build_symbol(*elem_info.elem_type_sym));
    push_tagged_call.arguments().push_back(elem_info.elem_size);
    push_tagged_call.arguments().push_back(
      tagged_float_type_id(enable_float_path));
    push_tagged_call.type() = bool_type();
    push_tagged_call.location() = elem_info.location;
    return push_tagged_call;
  }

  list_elem_info elem_info = get_list_element_info(op, elem);

  const symbolt *push_func_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_push");

  if (!push_func_sym)
  {
    throw std::runtime_error("Push function symbol not found");
  }

  code_function_callt push_func_call;
  push_func_call.function() = build_symbol(*push_func_sym);
  push_func_call.arguments().push_back(build_symbol(list)); // list

  // For string types (pointer to char), we must pass the pointer value directly
  // For other types (including other pointers such None/bool*), we must pass
  // the address
  exprt element_arg;
  if (
    is_empty_user_class_object_type(
      elem_info.elem_symbol->get_type(), converter_.name_space()))
  {
    // Python list stores object references. For class objects, store a pointer
    // to the object (not a byte copy of the struct payload).
    typet obj_ptr_type = pointer_typet(elem_info.elem_symbol->get_type());
    symbolt &obj_ptr_sym =
      converter_.create_tmp_symbol(op, "$list_obj_ref$", obj_ptr_type, exprt());

    code_declt obj_ptr_decl(build_symbol(obj_ptr_sym));
    obj_ptr_decl.location() = elem_info.location;
    converter_.add_instruction(obj_ptr_decl);

    code_assignt obj_ptr_assign(
      build_symbol(obj_ptr_sym),
      build_address_of(build_symbol(*elem_info.elem_symbol)));
    obj_ptr_assign.location() = elem_info.location;
    converter_.add_instruction(obj_ptr_assign);

    element_arg = build_address_of(build_symbol(obj_ptr_sym));
    const size_t pointer_size_bytes = config.ansi_c.pointer_width() / 8;
    elem_info.elem_size = from_integer(BigInt(pointer_size_bytes), size_type());
  }
  else if (
    const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
    is_pointer_type(sym_type) &&
    type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
  {
    // For string type (char*), we must pass the pointer value itself
    element_arg = build_symbol(*elem_info.elem_symbol);
  }
  else if (
    const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
    is_pointer_type(sym_type) &&
    to_pointer_type(sym_type).subtype == get_bool_type())
  {
    // For None type (_Bool*), pass the pointer value itself
    // This allows direct NULL checks without dereferencing
    element_arg = build_symbol(*elem_info.elem_symbol);
  }
  else if (is_struct_type(migrate_symbol_type(*elem_info.elem_symbol)))
  {
    // For structs (dictionaries), pass address of the struct directly
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));
  }
  else
  {
    // For all other types, pass the address of the value. A bool element is
    // already widened to a long by get_list_element_info (so storage and every
    // lookup path agree on its 8-byte size), so no bool special-case is needed
    // here.
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));
  }

  push_func_call.arguments().push_back(element_arg); // element or &element
  push_func_call.arguments().push_back(
    build_symbol(*elem_info.elem_type_sym));                 // type hash
  push_func_call.arguments().push_back(elem_info.elem_size); // element size

  // float_type_id: when element is float, its type hash == float_type_id so
  // __ESBMC_copy_value uses *(double*) copy in --ir mode (real sort).
  // enable_float_path=false skips this for dict values which use void*
  // comparison.
  exprt float_type_id_arg =
    (enable_float_path &&
     is_floatbv_type(migrate_symbol_type(*elem_info.elem_symbol)))
      ? static_cast<exprt>(build_symbol(*elem_info.elem_type_sym))
      : from_integer(BigInt(0), size_type());
  push_func_call.arguments().push_back(float_type_id_arg); // float_type_id

  push_func_call.arguments().push_back(
    converter_.get_type_handler().ptr_free_arg(
      element_arg, elem_info.elem_symbol->get_type()));

  push_func_call.type() = bool_type();
  push_func_call.location() = elem_info.location;

  return push_func_call;
}

exprt python_list::build_insert_list_call(
  const symbolt &list,
  const exprt &index,
  const nlohmann::json &op,
  const exprt &elem)
{
  const exprt tagged =
    tagged_element_source(converter_.get_type_handler(), elem);
  if (tagged.is_not_nil())
  {
    const list_elem_info elem_info = get_tagged_element_info(op, tagged);
    const symbolt *insert_tagged_sym =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_insert_tagged");
    if (!insert_tagged_sym)
      throw std::runtime_error("Insert (tagged) function symbol not found");

    code_function_callt insert_tagged_call;
    insert_tagged_call.function() = build_symbol(*insert_tagged_sym);
    insert_tagged_call.arguments().push_back(build_symbol(list));
    insert_tagged_call.arguments().push_back(index);
    insert_tagged_call.arguments().push_back(
      build_symbol(*elem_info.elem_symbol));
    insert_tagged_call.arguments().push_back(
      build_symbol(*elem_info.elem_type_sym));
    insert_tagged_call.arguments().push_back(elem_info.elem_size);
    insert_tagged_call.arguments().push_back(tagged_float_type_id(true));
    insert_tagged_call.type() = bool_type();
    insert_tagged_call.location() = elem_info.location;
    return converter_.convert_expression_to_code(insert_tagged_call);
  }

  const list_elem_info elem_info = get_list_element_info(op, elem);

  const symbolt *insert_func_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_insert");
  if (!insert_func_sym)
    throw std::runtime_error("Insert function symbol not found");

  exprt float_type_id_arg =
    is_floatbv_type(migrate_symbol_type(*elem_info.elem_symbol))
      ? static_cast<exprt>(build_symbol(*elem_info.elem_type_sym))
      : from_integer(BigInt(0), size_type());

  code_function_callt insert_func_call;
  insert_func_call.function() = build_symbol(*insert_func_sym);
  insert_func_call.arguments().push_back(build_symbol(list));
  insert_func_call.arguments().push_back(index);
  insert_func_call.arguments().push_back(
    build_address_of(build_symbol(*elem_info.elem_symbol)));
  insert_func_call.arguments().push_back(
    build_symbol(*elem_info.elem_type_sym));
  insert_func_call.arguments().push_back(elem_info.elem_size);
  insert_func_call.arguments().push_back(float_type_id_arg);
  insert_func_call.arguments().push_back(
    converter_.get_type_handler().ptr_free_arg(
      insert_func_call.arguments()[2], elem_info.elem_symbol->get_type()));
  insert_func_call.type() = bool_type();
  insert_func_call.location() = elem_info.location;

  return converter_.convert_expression_to_code(insert_func_call);
}

namespace
{
enum class store_kind
{
  other,
  none,
  boolean,
  integer,
  floating,
  string,
  tuple,
  function,
  list
};

store_kind kind_of(const typet &type, python_converter &converter)
{
  // A None slot holds no storage for a value (`xs = [None] * n; xs[0] = 3`).
  if (type_utils::is_none_type(type))
    return store_kind::none;
  const type2tc type2 = scalar_probe_type(type);
  if (is_bool_type(type2))
    return store_kind::boolean;
  if (is_signedbv_type(type2) || is_unsignedbv_type(type2))
    return store_kind::integer;
  if (is_floatbv_type(type2))
    return store_kind::floating;
  if (
    (type.is_array() || type.is_pointer()) &&
    type_utils::is_char_storage(type.subtype()))
    return store_kind::string;
  if (converter.get_tuple_handler().is_tuple_type(type))
    return store_kind::tuple;
  if (type.is_code() || (type.is_pointer() && type.subtype().is_code()))
    return store_kind::function;
  if (type_handler::is_list_type(type))
    return store_kind::list;
  return store_kind::other;
}

/// Whether a value of @p new_kind can be written into the cell of an element of
/// @p old_kind.
bool fits_cell(store_kind old_kind, store_kind new_kind)
{
  // A cell holds the length of its str, and it must not follow the variable the
  // str came from.
  if (old_kind == store_kind::string && new_kind == store_kind::string)
    return false;
  // retype_element_store() replaces a tuple over an int or another tuple, and
  // an int over a tuple (#8133).
  const auto int_or_tuple = [](store_kind kind) {
    return kind == store_kind::integer || kind == store_kind::tuple;
  };
  // An int stored into a float slot keeps its value as a float.
  return old_kind == store_kind::other || new_kind == store_kind::other ||
         old_kind == new_kind ||
         (int_or_tuple(old_kind) && int_or_tuple(new_kind)) ||
         (old_kind == store_kind::floating && new_kind == store_kind::integer);
}

/// Whether a store of a @p new_type into an element of @p old_type puts a str
/// in the place of another.
bool swaps_strs(
  const typet &old_type,
  const typet &new_type,
  python_converter &converter)
{
  return kind_of(old_type, converter) == store_kind::string &&
         kind_of(new_type, converter) == store_kind::string;
}

exprt list_model_function(const std::string &name, python_converter &converter)
{
  const symbolt *function =
    converter.symbol_table().find_symbol("c:@F@" + name);
  if (!function)
    throw std::runtime_error(name + " not found in the list model");
  return build_symbol(*function);
}

/// The target of an Assign or AugAssign @p op.
const nlohmann::json &assignment_target(const nlohmann::json &op)
{
  return op.contains("targets") ? op["targets"][0] : op["target"];
}

const side_effect_expr_function_callt *find_list_at_call(const exprt &expr)
{
  if (expr.id() == "sideeffect" && expr.statement() == "function_call")
  {
    const auto &call = to_side_effect_expr_function_call(expr);
    if (
      call.function().is_symbol() &&
      call.function().identifier() == "c:@F@__ESBMC_list_at")
      return &call;
  }
  for (const exprt &op : expr.operands())
    if (const side_effect_expr_function_callt *call = find_list_at_call(op))
      return call;
  return nullptr;
}
} // namespace

// Writing through the slot reinterprets `rhs` as the old element's type, so a
// store that changes the element's type replaces the element instead (#8131).
bool python_list::store_replaces_element(
  const typet &old_type,
  const typet &new_type) const
{
  // A list or instance reference may sit in a cell a shallow copy of the list
  // shares, so a store of one replaces the cell rather than writing into it.
  const auto is_shared_reference = [this](const typet &type) {
    return type_handler::is_list_type(type) ||
           converter_.is_user_class_pointer(type);
  };
  const bool old_is_reference = is_shared_reference(old_type);
  const bool new_is_reference = is_shared_reference(new_type);
  if (old_is_reference && new_is_reference)
    return true;

  const store_kind old_kind = kind_of(old_type, converter_);
  const store_kind new_kind = kind_of(new_type, converter_);
  // A scalar written through a reference slot, or a reference through a
  // scalar slot, would be reinterpreted as the other type (#9214).
  if (
    (old_is_reference && new_kind != store_kind::other) ||
    (new_is_reference && old_kind != store_kind::other))
    return true;
  return !fits_cell(old_kind, new_kind);
}

// The element of a mixed list may not have the type recorded for it.
bool python_list::store_replaces_mixed_element(
  const exprt &list,
  const typet &new_type) const
{
  return list.is_symbol() &&
         elem_types().is_mixed(list.identifier().as_string()) &&
         kind_of(new_type, converter_) != store_kind::other;
}

std::optional<exprt> python_list::build_element_replacement(
  const exprt &lhs,
  const exprt &value,
  const nlohmann::json &op)
{
  // An instance built apart for a None slot is a stack value; the slot keeps
  // a reference to it, so it lives on the heap as a list literal's does.
  const exprt rhs = type_utils::is_none_type(lhs.type())
                      ? as_object_reference(op, value)
                      : value;
  const side_effect_expr_function_callt *list_at = find_list_at_call(lhs);
  if (!list_at || list_at->arguments().size() != 2)
    return std::nullopt;

  // An element whose type is only known at run time is read through a
  // conditional, which is no storage: a store into it would be lost.
  if (
    lhs.id() != "if" &&
    !store_replaces_mixed_element(list_at->arguments()[0], rhs.type()) &&
    !store_replaces_element(lhs.type(), rhs.type()))
    return std::nullopt;

  const list_elem_info info = get_list_element_info(op, rhs);
  const typet &value_type = info.elem_symbol->get_type();
  const exprt value_arg =
    value_type.is_pointer() && type_utils::is_char_storage(value_type.subtype())
      ? build_symbol(*info.elem_symbol)
      : build_address_of(build_symbol(*info.elem_symbol));
  const exprt float_type_id =
    is_floatbv_type(scalar_probe_type(value_type))
      ? static_cast<exprt>(build_symbol(*info.elem_type_sym))
      : from_integer(BigInt(0), size_type());

  code_function_callt set_at;
  set_at.arguments() = {
    list_at->arguments()[0],
    list_at->arguments()[1],
    value_arg,
    build_symbol(*info.elem_type_sym),
    info.elem_size};
  // The storage of an array is that of a variable, which may be bound again.
  if (rhs.type().is_pointer() && swaps_strs(lhs.type(), rhs.type(), converter_))
    set_at.function() = list_model_function("__ESBMC_list_set_str", converter_);
  else
  {
    set_at.function() = list_model_function("__ESBMC_list_set_at", converter_);
    set_at.arguments().push_back(float_type_id);
    set_at.arguments().push_back(
      converter_.get_type_handler().ptr_free_arg(value_arg, value_type));
  }
  set_at.type() = bool_type();
  set_at.location() = info.location;

  // A later constant-index read takes the slot's type from the registry. A
  // reference of the slot's own type leaves the slot types as they were.
  const nlohmann::json &target = assignment_target(op);
  // A bool is stored widened to a long, but its slot still reads as a bool.
  if (lhs.type() != rhs.type() || literal_subscript_index(target) != SIZE_MAX)
    record_element_store(
      target,
      info.elem_symbol->id.as_string(),
      is_bool_type(python_expr::scalar_probe_type(rhs.type())) ? rhs.type()
                                                               : value_type);
  return set_at;
}

void python_list::emit_list_copy(
  const exprt &src,
  const symbolt &dst,
  const nlohmann::json &element)
{
  const locationt loc = converter_.get_location_from_decl(element);

  // Helpers we’ll call from the C model
  const symbolt *size_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_size");
  const symbolt *at_sym =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_at");
  // Shallow per-element append: preserves element value pointers so nested
  // lists are shared (Python shallow-copy semantics) rather than corrupted by
  // a pointee byte-copy (esbmc/esbmc#5102).
  const shallow_push_call shallow_push =
    select_shallow_push(src, from_integer(uniform_elem_size(src), size_type()));
  const symbolt *push_obj_sym = shallow_push.func;
  assert(size_sym && at_sym && push_obj_sym);

  // list_size / list_at take `const List*`
  // so pass the address of values.
  auto as_list_ptr = [](const exprt &e) {
    return e.type().is_pointer() ? e : static_cast<exprt>(build_address_of(e));
  };

  // size_t n = list_size(src_list);
  symbolt &n_sym = converter_.create_tmp_symbol(
    element, "$n$", size_type(), gen_zero(size_type()));
  converter_.add_instruction(code_declt(build_symbol(n_sym)));

  code_function_callt get_size;
  get_size.function() = build_symbol(*size_sym);
  get_size.arguments().push_back(as_list_ptr(src));
  get_size.lhs() = build_symbol(n_sym);
  get_size.type() = size_type();
  get_size.location() = loc;
  converter_.add_instruction(get_size);

  // for (size_t i = 0; i < n; ++i) { push_object(dst, list_at(src, i)); }
  symbolt &i_sym = converter_.create_tmp_symbol(
    element, "$i$", size_type(), gen_zero(size_type()));
  converter_.add_instruction(code_declt(build_symbol(i_sym)));

  // i = 0
  converter_.add_instruction(
    code_assignt(build_symbol(i_sym), gen_zero(size_type())));

  // condition: i < n (both $i$/$n$ are size_type — same width)
  exprt cond = build_less_than(build_symbol(i_sym), build_symbol(n_sym));

  // body
  code_blockt body;

  // tmp_obj = list_at(src, i)
  exprt at_call = build_call_expr(
    *at_sym,
    pointer_typet(converter_.get_type_handler().get_list_element_type()),
    {as_list_ptr(src), build_symbol(i_sym)});
  at_call.location() = loc;

  symbolt &tmp_obj = converter_.create_tmp_symbol(
    element,
    "tmp_list_at",
    pointer_typet(converter_.get_type_handler().get_list_element_type()),
    exprt());
  code_declt tmp_obj_decl(build_symbol(tmp_obj));
  tmp_obj_decl.copy_to_operands(at_call);
  body.copy_to_operands(tmp_obj_decl);

  // list_push_shallow(dst_list, tmp_obj, list_type_id): nested-list elements
  // (type_id == list_type_id) keep their inner pointer; scalars are byte-copied
  // independently, so they are not corrupted by a pointee byte-copy (#5102).
  constant_exprt list_type_id_arg(size_type());
  list_type_id_arg.set_value(integer2binary(
    std::hash<std::string>{}(converter_.get_type_handler().type_to_string(
      converter_.get_type_handler().get_list_type())),
    config.ansi_c.address_width));
  exprt push_call = build_call_expr(
    *push_obj_sym,
    bool_type(),
    {build_symbol(dst),
     build_symbol(tmp_obj),
     list_type_id_arg,
     shallow_push.last_arg});
  push_call.location() = loc;
  body.copy_to_operands(converter_.convert_expression_to_code(push_call));

  // i = i + 1 (V.3: synthetic size_type increment, built in IREP2)
  exprt i_inc =
    build_add(build_symbol(i_sym), gen_one(size_type()), size_type());
  body.copy_to_operands(code_assignt(build_symbol(i_sym), i_inc));

  // while (i < n) { ... }
  codet loop;
  loop.set_statement("while");
  loop.copy_to_operands(cond, body);
  converter_.add_instruction(loop);
}

exprt python_list::build_add_list_call(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  const symbolt *target = in_place_target(lhs, element);
  if (!target)
    return build_concat_list_call(lhs, rhs, element);
  converter_.add_instruction(build_extend_list_call(*target, element, rhs));
  return lhs;
}

exprt python_list::build_repeat_list_call(
  const nlohmann::json &left_node,
  const nlohmann::json &right_node,
  const exprt &lhs,
  const exprt &rhs)
{
  const symbolt *target = type_handler::is_list_type(lhs.type())
                            ? in_place_target(lhs, list_value_)
                            : nullptr;
  const exprt repeated = list_repetition(left_node, right_node, lhs, rhs);
  if (!target)
    return repeated;
  // tuple(xs) is held as a list too, and a tuple has no in-place *=: the name
  // is bound to the repeated tuple, as in `t = t * n`.
  symbolt &is_tuple = converter_.create_tmp_symbol(
    list_value_, "$is_tuple$", bool_type(), exprt());
  code_declt decl(build_symbol(is_tuple));
  decl.copy_to_operands(build_is_tuple_call(build_symbol(*target)));
  converter_.add_instruction(decl);
  code_blockt in_place;
  code_blockt *const outer = converter_.current_block;
  converter_.current_block = &in_place;
  replace_items(*target, repeated, list_value_);
  converter_.current_block = outer;
  code_ifthenelset guard;
  guard.cond() = not_exprt(build_symbol(is_tuple));
  guard.then_case() = std::move(in_place);
  guard.location() = converter_.get_location_from_decl(list_value_);
  converter_.add_instruction(guard);
  return if_exprt(build_symbol(is_tuple), repeated, lhs);
}

const symbolt *
python_list::in_place_target(const exprt &lhs, const nlohmann::json &element)
{
  if (element.value("_type", "") != "AugAssign")
    return nullptr;
  if (lhs.is_symbol())
    return converter_.symbol_table().find_symbol(lhs.identifier());
  if (lhs.id() != "member")
    return nullptr;
  // An attribute target is held in a temp that points at the same list, as a
  // method called on it is.
  const symbolt &target =
    converter_.create_tmp_symbol(element, "$attr_list$", lhs.type(), lhs);
  code_declt decl(build_symbol(target));
  decl.copy_to_operands(lhs);
  decl.location() = converter_.get_location_from_decl(element);
  converter_.add_instruction(decl);
  return &target;
}

void python_list::replace_items(
  const symbolt &target,
  const exprt &result,
  const nlohmann::json &element)
{
  const symbolt *clear_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_clear");
  assert(clear_func);
  code_function_callt clear_call;
  clear_call.function() = build_symbol(*clear_func);
  clear_call.arguments().push_back(build_symbol(target));
  clear_call.type() = empty_typet();
  clear_call.location() = converter_.get_location_from_decl(element);
  converter_.add_instruction(clear_call);
  converter_.add_instruction(build_extend_list_call(target, element, result));
  // The extend appended result's records to the old ones; target now holds
  // result's items only.
  if (result.is_symbol())
    elem_types().assign_from(
      result.identifier().as_string(), target.id.as_string());
}

exprt python_list::build_concat_list_call(
  const exprt &lhs,
  const exprt &rhs,
  const nlohmann::json &element)
{
  symbolt &dst_list = create_list();
  // Copy lhs then rhs
  emit_list_copy(lhs, dst_list, element);
  emit_list_copy(rhs, dst_list, element);

  // Update list type mapping
  const std::string dst_id = dst_list.id.as_string();

  // Copy type info from source list if it's a symbol
  auto copy_type_info_from_expr = [&](const exprt &src_list) {
    if (!src_list.is_symbol())
      return;
    elem_types().append_from(src_list.identifier().as_string(), dst_id);
  };

  copy_type_info_from_expr(lhs);
  copy_type_info_from_expr(rhs);

  return build_symbol(dst_list);
}

/// The declaring literal's elements for a list held in a variable, or empty
/// when the literal cannot be used -- it does not exist, or the list has been
/// mutated since and the literal no longer describes it.
std::vector<exprt> python_list::literal_elems_for_variable_list(
  const nlohmann::json *source_node,
  const exprt &source_list)
{
  std::string var_name;
  if (
    source_node->contains("_type") && (*source_node)["_type"] == "Name" &&
    source_node->contains("id") && (*source_node)["id"].is_string())
    var_name = (*source_node)["id"].get<std::string>();
  else
    var_name = json_utils::extract_var_name_from_symbol_id(
      source_list.identifier().as_string());

  const nlohmann::json var_decl = json_utils::find_var_decl(
    var_name, converter_.current_function_name(), converter_.ast());

  std::vector<exprt> elems;
  if (
    var_decl.is_null() || !var_decl.contains("value") ||
    !var_decl["value"].is_object() || !var_decl["value"].contains("_type") ||
    var_decl["value"]["_type"] != "List" ||
    !var_decl["value"].contains("elts") ||
    !var_decl["value"]["elts"].is_array())
    return elems;

  if (!literal_still_describes_list(
        source_list, var_decl["value"]["elts"].size()))
    return elems;

  for (const auto &elt : var_decl["value"]["elts"])
    elems.push_back(converter_.get_expr(elt));
  return elems;
}

/// The display was converted into the list operand already, so its elements
/// are read back from the list's records: converting them again would read a
/// name after a later element's walrus, or run a call twice (#13124). They are
/// converted again only when no record matches the display.
std::vector<exprt> python_list::display_elems(
  const nlohmann::json &node,
  const exprt &list_operand)
{
  std::vector<exprt> elems;
  const auto *recorded =
    list_operand.is_symbol()
      ? elem_types().find(list_operand.identifier().as_string())
      : nullptr;
  if (recorded && recorded->size() == node["elts"].size())
    for (const auto &entry : *recorded)
    {
      const symbolt *sym =
        entry.first.empty() ? nullptr : converter_.find_symbol(entry.first);
      if (!sym)
      {
        elems.clear();
        break;
      }
      elems.push_back(build_symbol(*sym));
    }
  if (elems.empty())
    for (const auto &elt : node["elts"])
      elems.push_back(converter_.get_expr(elt));
  return elems;
}

exprt python_list::first_display_elem(
  const nlohmann::json &node,
  const exprt &list_operand)
{
  const std::vector<exprt> elems = display_elems(node, list_operand);
  return elems.empty() ? converter_.get_expr(node["elts"][0]) : elems.front();
}

/// True when the declaring literal still describes the list's contents.
///
/// `xs * n` expands the literal's elements at convert time, which is wrong
/// once the list has been mutated: after `xs = [1, 2, 3]; xs += [4]` the
/// literal still has three elements, and the repetition silently produced a
/// six-element result where Python gives eight. The recorded element types
/// track every push, so a length mismatch means the literal is stale and the
/// caller must build from those records instead.
bool python_list::literal_still_describes_list(
  const exprt &source_list,
  size_t literal_elem_count)
{
  if (!source_list.is_symbol())
    return true;

  const size_t recorded =
    elem_types().size(source_list.identifier().as_string());
  // No records at all means nothing was tracked for this list, so the literal
  // is the only description available; keep using it.
  return recorded == 0 || recorded == literal_elem_count;
}

/// A variable list repeated by a count that is not a constant, or whose
/// elements are not recorded, has its elements known only at run time: copy it
/// once per repetition (#9536). Empty when the operands are another shape.
std::optional<exprt> python_list::repeat_variable_list(
  const nlohmann::json &left_node,
  const nlohmann::json &right_node,
  const exprt &lhs,
  const exprt &rhs)
{
  const bool count_on_left = !type_handler::is_list_type(lhs.type());
  if (count_on_left != type_handler::is_list_type(rhs.type()))
    return std::nullopt;
  const exprt &source = count_on_left ? rhs : lhs;
  const exprt &count = count_on_left ? lhs : rhs;
  const nlohmann::json &list_node = count_on_left ? right_node : left_node;
  if (list_node.contains("elts") || !source.is_symbol())
    return std::nullopt;
  const std::string id = source.identifier().as_string();
  const typet recorded = elem_types().element_type(id, 0);
  const bool known = !elem_types().element_id(id, 0).empty() ||
                     (!recorded.is_nil() && !recorded.is_empty());
  bool constant_count = count.is_constant();
  if (!constant_count && count.is_symbol())
  {
    const symbolt *bound =
      converter_.find_symbol(count.identifier().as_string());
    constant_count = bound && bound->get_value().is_constant();
  }
  if (constant_count && known)
    return std::nullopt;
  return repeat_at_runtime(source, count);
}

exprt python_list::repeat_at_runtime(const exprt &source, const exprt &count)
{
  const locationt location = converter_.get_location_from_decl(list_value_);
  symbolt &result = create_list();
  const typet count_type = long_long_int_type();
  symbolt &bound = converter_.create_tmp_symbol(
    list_value_, "$list_rep_count$", count_type, exprt());
  converter_.add_instruction(code_declt(build_symbol(bound)));
  converter_.add_instruction(code_assignt(
    build_symbol(bound),
    count.type() == count_type ? count : build_typecast(count, count_type)));
  symbolt &counter = converter_.create_tmp_symbol(
    list_value_, "counter", count_type, gen_zero(count_type));
  converter_.add_instruction(
    code_assignt(build_symbol(counter), gen_zero(count_type)));

  code_blockt body;
  code_blockt *const outer = converter_.current_block;
  converter_.current_block = &body;
  emit_list_copy(source, result, list_value_);
  converter_.current_block = outer;
  body.copy_to_operands(code_assignt(
    build_symbol(counter),
    build_add(build_symbol(counter), gen_one(count_type), count_type)));

  codet loop;
  loop.set_statement("while");
  loop.copy_to_operands(
    build_less_than(build_symbol(counter), build_symbol(bound)), body);
  loop.location() = location;
  converter_.add_instruction(loop);

  elem_types().assign_from(
    source.identifier().as_string(), result.id.as_string());
  return build_symbol(result);
}

exprt python_list::list_repetition(
  const nlohmann::json &left_node,
  const nlohmann::json &right_node,
  const exprt &lhs,
  const exprt &rhs)
{
  BigInt list_size;
  exprt list_elem;
  symbolt *list_symbol = nullptr;
  exprt source_list;
  exprt repeat_expr;
  const nlohmann::json *source_node = nullptr;
  // True when the list operand is a variable (not a literal).
  bool is_variable_list = false;

  [[maybe_unused]] auto is_integer_type = [](const typet &type) {
    return is_bv_type(scalar_probe_type(type));
  };

  auto parse_size_from_symbol = [&](symbolt *size_var, BigInt &out) -> bool {
    if (
      size_var->get_value().is_code() || size_var->get_value().is_nil() ||
      !size_var->get_value().is_constant())
    {
      return false;
    }

    assert(is_integer_type(size_var->get_value().type()));
    out = binary2integer(size_var->get_value().value().c_str(), true);
    return true;
  };

  auto parse_repeat_expr = [&](const exprt &expr, BigInt &out) -> bool {
    if (expr.is_constant())
    {
      assert(is_integer_type(expr.type()));
      out = binary2integer(expr.value().c_str(), true);
      return true;
    }

    if (!expr.is_symbol())
      return false;

    symbolt *size_var =
      converter_.find_symbol(to_symbol_expr(expr).get_identifier().as_string());
    if (!size_var)
      return false;

    return parse_size_from_symbol(size_var, out);
  };

  if (
    const auto runtime = repeat_variable_list(left_node, right_node, lhs, rhs))
    return *runtime;

  if (
    type_handler::is_list_type(lhs.type()) &&
    !type_handler::is_list_type(rhs.type()))
  {
    source_list = lhs;
    repeat_expr = rhs;
    source_node = &left_node;
  }
  else if (
    type_handler::is_list_type(rhs.type()) &&
    !type_handler::is_list_type(lhs.type()))
  {
    source_list = rhs;
    repeat_expr = lhs;
    source_node = &right_node;
  }

  // Constant repetition of an existing list should preserve all elements
  // (e.g., [4, 5] * 2 -> [4, 5, 4, 5]) via concrete frontend lowering.
  if (
    source_node && source_list.is_symbol() &&
    parse_repeat_expr(repeat_expr, list_size))
  {
    const int64_t repeat_count = list_size.to_int64();
    if (repeat_count <= 0)
      return build_symbol(create_list());

    std::vector<exprt> source_elems;
    if (source_node->contains("elts") && (*source_node)["elts"].is_array())
      source_elems = display_elems(*source_node, source_list);
    else
      source_elems = literal_elems_for_variable_list(source_node, source_list);

    if (!source_elems.empty())
    {
      symbolt &result = create_list();
      const std::string result_id = result.id.as_string();
      locationt location = converter_.get_location_from_decl(list_value_);

      auto materialize_list_elem = [&](const exprt &elem) -> exprt {
        if (elem.is_symbol())
          return elem;

        symbolt &tmp = converter_.create_tmp_symbol(
          list_value_, "$list_rep_elem$", elem.type(), elem);
        code_declt decl(build_symbol(tmp));
        decl.location() = location;
        converter_.add_instruction(decl);

        code_assignt assign(build_symbol(tmp), elem);
        assign.location() = location;
        converter_.add_instruction(assign);
        return build_symbol(tmp);
      };

      for (int64_t i = 0; i < repeat_count; ++i)
      {
        for (const auto &elem : source_elems)
        {
          exprt map_elem = materialize_list_elem(elem);
          converter_.add_instruction(
            build_push_list_call(result, list_value_, map_elem));
          elem_types().record(
            result_id, map_elem.identifier().as_string(), map_elem.type());
        }
      }
      return build_symbol(result);
    }
  }

  // Get element expression from the registry for a variable list.
  auto elem_from_type_map = [&](const std::string &src_id) -> exprt {
    const std::string elem_id = elem_types().element_id(src_id, 0);
    if (elem_id.empty())
    {
      const typet fallback_type = elem_types().element_type(src_id, 0);
      if (!fallback_type.is_nil() && !fallback_type.is_empty())
        return gen_zero(fallback_type);
      return exprt();
    }
    symbolt *elem_sym = converter_.find_symbol(elem_id);
    if (!elem_sym)
      return exprt();

    return build_symbol(*elem_sym);
  };

  // Get all element expressions from the registry for a variable list.
  auto elems_from_type_map =
    [&](const std::string &src_id) -> std::vector<exprt> {
    std::vector<exprt> elems;
    const auto *recorded = elem_types().find(src_id);
    if (!recorded)
      return elems;
    for (const auto &entry : *recorded)
    {
      if (entry.first.empty())
        return {};
      symbolt *elem_sym = converter_.find_symbol(entry.first);
      if (!elem_sym)
        return {};
      elems.push_back(build_symbol(*elem_sym));
    }
    return elems;
  };

  // Collect source elements for the VLA path: literal `elts`,
  // or the variable list's type map, falling back to a single `fallback`
  // element if neither yields anything.
  auto collect_vla_elems = [&](
                             const nlohmann::json &node,
                             const exprt &list_operand,
                             const exprt &fallback) -> std::vector<exprt> {
    std::vector<exprt> elems;
    if (node.contains("elts") && node["elts"].is_array())
      elems = display_elems(node, list_operand);
    else
      elems = elems_from_type_map(list_operand.identifier().as_string());
    if (elems.empty())
      elems.push_back(fallback);
    return elems;
  };

  // Count on the lhs (e.g.: 3 * [1] or n * lst). The list operand is the rhs.
  if (!type_handler::is_list_type(lhs.type()))
  {
    // For literal `elts`, defer the elts[0] extraction to the constant-count
    // branch the VLA path re-extracts every element via collect_vla_elems.
    const bool from_elts = right_node.contains("elts");
    if (!from_elts)
    {
      // rhs is a variable list — get element from the registry
      list_elem = elem_from_type_map(rhs.identifier().as_string());
      is_variable_list = true;
    }

    if (lhs.is_constant())
    {
      if (from_elts)
        list_elem = first_display_elem(right_node, rhs);
      assert(is_integer_type(lhs.type()));
      list_size = binary2integer(lhs.value().c_str(), true);
    }
    else
    {
      // Non-constant count (symbol `n` or compound `m + 1`): repeat at runtime.
      return create_vla(
        list_value_, lhs, collect_vla_elems(right_node, rhs, list_elem));
    }
  }

  // Count on the rhs (e.g.: [1] * 3 or lst * n). The list operand is the lhs.
  if (!type_handler::is_list_type(rhs.type()))
  {
    const bool from_elts = left_node.contains("elts");
    if (!from_elts)
    {
      // lhs is a variable list — get element from the registry
      list_elem = elem_from_type_map(lhs.identifier().as_string());
      is_variable_list = true;
    }

    if (rhs.is_constant())
    {
      if (from_elts)
        list_elem = first_display_elem(left_node, lhs);
      assert(is_integer_type(rhs.type()));
      list_size = binary2integer(rhs.value().c_str(), true);
    }
    else
    {
      // Non-constant count (symbol `n` or compound `m + 1`): repeat at runtime.
      return create_vla(
        list_value_, rhs, collect_vla_elems(left_node, lhs, list_elem));
    }
  }

  // For variable lists, allocate a fresh result list so the source is not
  // mutated.  For literal lists the temp symbol created by get() is reused.
  if (is_variable_list)
  {
    symbolt &result = create_list();
    list_symbol = &result;
  }
  else if (!list_symbol)
  {
    if (type_handler::is_list_type(lhs.type()) && lhs.is_symbol())
      list_symbol = converter_.find_symbol(lhs.identifier().as_string());
    else if (type_handler::is_list_type(rhs.type()) && rhs.is_symbol())
      list_symbol = converter_.find_symbol(rhs.identifier().as_string());
  }
  assert(list_symbol);

  if (!list_elem.is_symbol() && !list_elem.is_nil())
  {
    locationt location = converter_.get_location_from_decl(list_value_);
    symbolt &tmp = converter_.create_tmp_symbol(
      list_value_, "$list_rep_elem$", list_elem.type(), list_elem);
    code_declt decl(build_symbol(tmp));
    decl.location() = location;
    converter_.add_instruction(decl);
    code_assignt assign(build_symbol(tmp), list_elem);
    assign.location() = location;
    converter_.add_instruction(assign);
    list_elem = build_symbol(tmp);
  }

  std::string list_id;
  if (converter_.current_lhs && converter_.current_lhs->is_symbol())
    list_id = converter_.current_lhs->identifier().as_string();
  else
    list_id = list_symbol->id.as_string();

  // Variable list: emit `list_size` runtime copies of the source
  // to preserve every element value (symbol && literal).
  if (is_variable_list)
  {
    const exprt &src = type_handler::is_list_type(lhs.type()) ? lhs : rhs;
    const int64_t repeat_count = list_size.to_int64();

    for (int64_t i = 0; i < repeat_count; ++i)
      emit_list_copy(src, *list_symbol, list_value_);

    // Mirror the type-map entries.
    // Make sure later element-type lookups see correct types.
    if (src.is_symbol() && repeat_count > 0)
      elem_types().append_from(
        src.identifier().as_string(),
        list_id,
        static_cast<size_t>(repeat_count));

    return build_symbol(*list_symbol);
  }

  // Literal list: first element is already in list_symbol, just push the rest.
  const int64_t push_count = list_size.to_int64() - 1;

  for (int64_t i = 0; i < push_count; ++i)
  {
    converter_.add_instruction(
      build_push_list_call(*list_symbol, list_value_, list_elem));

    elem_types().record(
      list_id, list_elem.identifier().as_string(), list_elem.type());
  }

  return build_symbol(*list_symbol);
}

BigInt python_list::uniform_elem_size(const std::string &list_id) const
{
  // The entries of a mixed list are a guess: a pop() on a path not taken has
  // dropped one.
  const element_type_registry::entries *entries = elem_types().find(list_id);
  if (!entries || elem_types().is_mixed(list_id))
    return 0;

  BigInt width = 0;
  bool seen = false;
  for (const auto &entry : *entries)
  {
    // A tuple is stored inline, so its byte width is as static as a scalar's;
    // a nested list, a dict or an instance is stored by pointer, where a byte
    // width says nothing about the value and the models must keep their
    // identity paths.
    if (converter_.is_heap_migrated_class_type(entry.second))
      return 0;
    const typet &elem_type = converter_.ns.follow(entry.second);
    const type2tc elem_type2 =
      elem_type.is_nil() ? get_empty_type() : migrate_type(elem_type);
    if (!(is_signedbv_type(elem_type2) || is_unsignedbv_type(elem_type2) ||
          is_floatbv_type(elem_type2) || is_bool_type(elem_type2) ||
          is_struct_type(elem_type2)))
      return 0;

    BigInt entry_width;
    try
    {
      entry_width = type_byte_size(elem_type2, &converter_.name_space());
    }
    catch (const array_type2t::array_size_excp &)
    {
      return 0; // a member with no static size leaves the element unmeasured
    }
    if (seen && entry_width != width)
      return 0;
    width = entry_width;
    seen = true;
  }
  return width;
}

bool python_list::has_tagged_elements(const exprt &list) const
{
  if (!list.is_symbol())
    return false;
  const element_type_registry::entries *entries =
    elem_types().find(list.identifier().as_string());
  if (!entries)
    return false;
  const type_handler &th = converter_.get_type_handler();
  for (const auto &entry : *entries)
    if (th.is_tagged_scalar_type(entry.second))
      return true;
  return false;
}

// Same split as select_shallow_push, for list.extend().
python_list::shallow_push_call python_list::select_list_extend(
  const exprt &src,
  const exprt &untagged_elem_size) const
{
  const bool tagged = has_tagged_elements(src);
  const symbolt *func = converter_.symbol_table().find_symbol(
    tagged ? "c:@F@__ESBMC_list_extend_tagged" : "c:@F@__ESBMC_list_extend");
  return {func, tagged ? tagged_float_type_id(true) : untagged_elem_size};
}

python_list::shallow_push_call python_list::select_shallow_push(
  const exprt &src,
  const exprt &untagged_last_arg) const
{
  const bool tagged = has_tagged_elements(src);
  const symbolt *func = converter_.symbol_table().find_symbol(
    tagged ? "c:@F@__ESBMC_list_push_shallow_tagged"
           : "c:@F@__ESBMC_list_push_shallow");
  return {func, tagged ? tagged_float_type_id(true) : untagged_last_arg};
}

BigInt python_list::uniform_elem_size(const exprt &list) const
{
  if (!list.is_symbol())
    return 0;
  return uniform_elem_size(list.identifier().as_string());
}

exprt python_list::build_extend_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &other_list)
{
  locationt location = converter_.get_location_from_decl(op);

  exprt actual_list = python_list(converter_, op).split_non_ascii(other_list);

  if (actual_list.is_code() && actual_list.is_function_call())
  {
    const code_function_callt &call_expr =
      to_code_function_call(to_code(actual_list));

    const typet list_type = converter_.get_type_handler().get_list_type();

    symbolt &tmp_list =
      converter_.create_tmp_symbol(op, "$extend_list$", list_type, exprt());
    code_declt tmp_decl(build_symbol(tmp_list));
    tmp_decl.location() = location;
    converter_.add_instruction(tmp_decl);

    code_function_callt func_call;
    func_call.function() = call_expr.function();
    func_call.arguments() = call_expr.arguments();
    func_call.lhs() = build_symbol(tmp_list);
    func_call.type() = list_type;
    func_call.location() = location;
    converter_.add_instruction(func_call);

    actual_list = build_symbol(tmp_list);
  }

  // Check if other_list is a string (array or pointer to char)
  const type2tc other_type = migrate_type(actual_list.type());
  if (
    (is_array_type(other_type) &&
     type_utils::is_char_storage(to_array_type(other_type).subtype)) ||
    (is_pointer_type(other_type) &&
     type_utils::is_char_storage(to_pointer_type(other_type).subtype)))
  {
    // Convert string to list of single-character strings
    symbolt &temp_list = create_list();

    // Get string length
    exprt str_len;
    if (is_array_type(other_type))
    {
      const array_typet &arr_type = to_array_type(other_list.type());
      // Subtract 1 for null terminator. V.3: build the (size - 1) subtraction
      // in IREP2 with the result type set explicitly to the array-size type
      // (what the legacy 2-arg minus_exprt's downstream inference yields).
      const exprt &arr_size = arr_type.size();
      str_len = build_sub(arr_size, gen_one(size_type()), arr_size.type());
    }
    else // pointer type - use strlen
    {
      const symbolt *strlen_symbol =
        converter_.symbol_table().find_symbol("c:@F@strlen");
      if (!strlen_symbol)
        throw std::runtime_error("strlen function not found in symbol table");

      symbolt &strlen_result = converter_.create_tmp_symbol(
        op, "$strlen_result$", size_type(), gen_zero(size_type()));
      code_declt strlen_decl(build_symbol(strlen_result));
      strlen_decl.location() = location;
      converter_.add_instruction(strlen_decl);

      code_function_callt strlen_call;
      strlen_call.function() = build_symbol(*strlen_symbol);
      strlen_call.lhs() = build_symbol(strlen_result);
      strlen_call.arguments().push_back(other_list);
      strlen_call.type() = size_type();
      strlen_call.location() = location;
      converter_.add_instruction(strlen_call);

      str_len = build_symbol(strlen_result);
    }

    // Create char array
    array_typet char_arr_type(
      char_type(), from_integer(BigInt(2), size_type()));
    symbolt &char_elem =
      converter_.create_tmp_symbol(op, "$char_elem$", char_arr_type, exprt());
    code_declt char_elem_decl(build_symbol(char_elem));
    char_elem_decl.location() = location;
    converter_.add_instruction(char_elem_decl);

    // Get type hash for char array
    const type_handler type_handler_ = converter_.get_type_handler();
    const std::string elem_type_name =
      type_handler_.type_to_string(char_arr_type);
    constant_exprt type_hash(size_type());
    type_hash.set_value(integer2binary(
      std::hash<std::string>{}(elem_type_name), config.ansi_c.address_width));

    // Create loop index
    symbolt &idx = converter_.create_tmp_symbol(
      op, "$str_idx$", size_type(), gen_zero(size_type()));
    code_assignt idx_init(build_symbol(idx), gen_zero(size_type()));
    converter_.add_instruction(idx_init);

    // Loop condition: idx < str_len, built in IREP2 (V.1k keystone, W). idx
    // (size_type) and str_len can have mismatched widths (str_len may be
    // arr_size.type()-typed), so reconcile with the same
    // c_implicit_typecast_arithmetic clang_cpp_adjust's adjust_expr_rel applies
    // before building lessthan2t.
    exprt idx_op = build_symbol(idx);
    exprt len_op = str_len;
    namespacet ns(converter_.symbol_table());
    c_implicit_typecast_arithmetic(idx_op, len_op, ns);
    exprt loop_cond = build_less_than(idx_op, len_op);

    code_blockt loop_body;

    // Get character at index: str[idx]
    exprt char_at = build_index(other_list, build_symbol(idx), char_type());

    // Update char_elem[0] = str[idx]
    exprt elem_0 =
      build_index(build_symbol(char_elem), gen_zero(size_type()), char_type());
    code_assignt assign_char(elem_0, char_at);
    assign_char.location() = location;
    loop_body.copy_to_operands(assign_char);

    // Update char_elem[1] = '\0'
    exprt elem_1 =
      build_index(build_symbol(char_elem), gen_one(size_type()), char_type());
    code_assignt assign_null(elem_1, gen_zero(char_type()));
    assign_null.location() = location;
    loop_body.copy_to_operands(assign_null);

    // Manually construct list_push call to avoid intermediate copy
    const symbolt *push_func_sym =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_push");
    if (!push_func_sym)
      throw std::runtime_error("Push function symbol not found");

    code_function_callt push_call;
    push_call.function() = build_symbol(*push_func_sym);
    push_call.arguments().push_back(build_symbol(temp_list)); // list
    push_call.arguments().push_back(
      build_address_of(build_symbol(char_elem))); // &char_elem
    push_call.arguments().push_back(type_hash);   // type hash
    push_call.arguments().push_back(
      from_integer(BigInt(2), size_type())); // size = 2
    push_call.arguments().push_back(
      from_integer(BigInt(0), size_type())); // float_type_id (not float)
    push_call.arguments().push_back(
      from_integer(BigInt(1), int_type())); // ptr_free: char element
    push_call.type() = bool_type();
    push_call.location() = location;
    loop_body.copy_to_operands(push_call);

    // Increment index: idx++ (V.3: synthetic size_type increment in IREP2)
    exprt idx_inc =
      build_add(build_symbol(idx), gen_one(size_type()), size_type());
    code_assignt idx_update(build_symbol(idx), idx_inc);
    loop_body.copy_to_operands(idx_update);

    // Create while loop
    codet while_loop;
    while_loop.set_statement("while");
    while_loop.copy_to_operands(loop_cond, loop_body);
    converter_.add_instruction(while_loop);

    // Update type map for the elements we just added
    elem_types().record(
      temp_list.id.as_string(), char_elem.id.as_string(), char_arr_type);

    actual_list = build_symbol(temp_list);
  }

  // A tuple operand: Python's extend() accepts any iterable. Materialise the
  // tuple's components into a fresh list so the list model sees a
  // PyListObject* rather than the tuple struct, which __ESBMC_list_extend
  // would otherwise dereference out of bounds.
  if (converter_.get_tuple_handler().is_tuple_type(actual_list.type()))
  {
    const typet &other_type = converter_.ns.follow(actual_list.type());
    symbolt &temp_list = create_list();
    const std::string &temp_id = temp_list.id.as_string();
    for (const auto &comp : to_struct_type(other_type).components())
    {
      exprt elem = build_member(actual_list, comp.get_name(), comp.type());
      exprt push = build_push_list_call(temp_list, op, elem);
      converter_.add_instruction(push);
      elem_types().record(temp_id, std::string(), comp.type());
    }
    actual_list = build_symbol(temp_list);
  }

  // Append actual_list's recorded entries onto list's
  const std::string &list_name = list.id.as_string();
  const std::string &other_list_name = actual_list.identifier().as_string();

  // Copy all type entries from actual_list to the end of list
  elem_types().append_from(other_list_name, list_name);

  // The constant copy length for the model. Unlike build_shallow_copy_call,
  // which reads only the last type-map entry, this requires *every* recorded
  // element to be the same scalar width: extend applies one length to all of
  // them, so a mixed-width list must keep the model's symbolic elem->size
  // fallback (0).
  const shallow_push_call extend_target = select_list_extend(
    actual_list, from_integer(uniform_elem_size(actual_list), size_type()));

  code_function_callt extend_func_call;
  extend_func_call.function() = build_symbol(*extend_target.func);
  extend_func_call.arguments().push_back(build_symbol(list));
  extend_func_call.arguments().push_back(actual_list);
  extend_func_call.arguments().push_back(extend_target.last_arg);
  extend_func_call.type() = empty_typet();
  extend_func_call.location() = std::move(location);

  return extend_func_call;
}

exprt python_list::guard_pop_index(
  const symbolt &list,
  const exprt &index,
  const nlohmann::json &element,
  const locationt &location)
{
  if (!converter_.can_emit_catchable_guard())
    return index;

  // The guard and the call both read the index, so one with a side effect,
  // such as len(l), is evaluated once into a temporary.
  exprt index_value = index;
  if (has_side_effect(index))
  {
    if (index.type().is_empty())
      return index;
    symbolt &tmp = converter_.create_tmp_symbol(
      element, "$pop_index$", index.type(), exprt());
    code_declt decl(build_symbol(tmp));
    decl.location() = location;
    converter_.add_instruction(decl);
    code_assignt assign(build_symbol(tmp), index);
    assign.location() = location;
    converter_.add_instruction(assign);
    index_value = build_symbol(tmp);
  }

  const type2tc ll_type = get_int64_type();
  const expr2tc list2 = symbol_expr2tc(list);
  const expr2tc size = typecast2tc(
    ll_type, build_deref_member2(build_symbol(list), "size", size_type2()));
  const expr2tc not_null = notequal2tc(list2, gen_zero(list2->type));
  const expr2tc zero = gen_zero(ll_type);
  converter_.emit_guarded_raise(
    and2tc(not_null, equality2tc(size, zero)),
    "IndexError",
    "pop from empty list",
    location);

  const expr2tc idx = build_typecast2(index_value, ll_type);
  const expr2tc out_of_range = if2tc(
    get_bool_type(),
    lessthan2tc(idx, zero),
    lessthan2tc(add2tc(ll_type, size, idx), zero),
    greaterthanequal2tc(idx, size));
  converter_.emit_guarded_raise(
    and2tc(not_null, out_of_range),
    "IndexError",
    "pop index out of range",
    location);
  return index_value;
}

// The entry pop(index) takes from @p size recorded ones: the one a constant
// index names, counting from the end when it is negative, else the last.
static size_t pop_position(const exprt &index, size_t size)
{
  // A negative literal such as -2 is a unary minus over a constant.
  const bool negated = index.id() == "unary-" && index.operands().size() == 1;
  const exprt &value = negated ? index.op0() : index;
  BigInt k;
  if (!value.is_constant() || to_integer(value, k))
    return size - 1;
  if (negated)
    k.negate();
  if (k < 0)
    k += size;
  return k >= 0 && k < size ? k.to_uint64() : size - 1;
}

element_type_registry::entry python_list::take_popped_entry(
  const std::string &list_id,
  const exprt &index,
  const locationt &location)
{
  // One syntactic pop() consumes one recorded entry, but the assignment path
  // converts its RHS more than once; replay the first answer rather than
  // consuming a second entry (#4780).
  const std::string site = list_id + ":" + location.get_line().as_string() +
                           ":" + location.get_column().as_string();
  element_type_registry::entry popped = elem_types().memoized_pop(site);
  const auto *entries = elem_types().find(list_id);
  if (popped.second != typet() || !entries || entries->empty())
    return popped;

  // Take the recorded entry the index names and drop it, keeping the recorded
  // sequence aligned with the runtime list.
  const size_t pos = pop_position(index, entries->size());
  popped = entries->at(pos);
  elem_types().erase_at(list_id, pos);
  elem_types().memoize_pop(site, popped);
  return popped;
}

exprt python_list::hold_popped_list(
  const exprt &value,
  const std::string &list_id,
  const std::string &elem_id,
  const typet &inner_type)
{
  // An index or a slice of an inner list reads it more than once.
  if (
    !type_handler::is_list_type(value.type()) ||
    !converter_.can_emit_operand_statement())
    return value;
  return hold_inner_list(value, list_id, elem_id, inner_type);
}

exprt python_list::build_pop_list_call(
  const symbolt &list,
  const exprt &index,
  const nlohmann::json &element)
{
  const locationt location = converter_.get_location_from_decl(element);

  // Find the list_pop C function
  const symbolt *pop_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_pop");
  assert(pop_func && "list_pop function not found in symbol table");

  // Create side-effect function call
  const typet pyobject_ptr_type =
    pointer_typet(converter_.get_type_handler().get_list_element_type());

  const exprt idx = guard_pop_index(list, index, element, location);
  exprt pop_call =
    build_call_expr(*pop_func, pyobject_ptr_type, {build_symbol(list), idx});
  pop_call.location() = location;

  // Determine the element type from the list's type map
  const std::string &list_id = list.id.as_string();

  const element_type_registry::entry popped =
    take_popped_entry(list_id, index, location);
  typet elem_type = popped.second;
  const typet inner_type =
    popped.first.empty() ? declared_inner_elem_type(list) : typet();
  if (elem_type == typet() && inner_type != typet())
    elem_type = converter_.get_type_handler().get_list_type();

  // If type map lookup failed, try to infer from list declaration
  if (elem_type == typet())
  {
    std::string list_name = list.name.as_string();
    nlohmann::json list_node = json_utils::find_var_decl(
      list_name, converter_.current_function_name(), converter_.ast());

    if (
      !list_node.is_null() && list_node.contains("value") &&
      list_node["value"].contains("elts") &&
      list_node["value"]["elts"].is_array() &&
      !list_node["value"]["elts"].empty())
    {
      // Get type from last element (default for pop)
      const auto &elts = list_node["value"]["elts"];
      elem_type = converter_.get_expr(elts[elts.size() - 1]).type();
    }
    // Try to get type from annotation (e.g., l: list[int] = [])
    else if (!list_node.is_null() && list_node.contains("annotation"))
    {
      elem_type =
        get_elem_type_from_annotation(list_node, converter_.get_type_handler());
    }
  }

  if (elem_type == typet())
  {
    const typet guess = attribute_elem_type_guess(list.get_value());
    if (guess != typet())
      return guessed_element(pop_call, guess);

    // If all type inference failed, use a generic fallback type
    // The runtime assertion in __ESBMC_list_pop will catch actual errors
    // Use any_type() for cases such as empty lists with no annotation
    elem_type = any_type();
  }

  // Extract and dereference PyObject value
  const exprt value = extract_pyobject_value(
    check_mixed_element(build_symbol(list), pop_call, elem_type), elem_type);
  return hold_popped_list(value, list_id, popped.first, inner_type);
}

static const symbolt &
list_model_function(python_converter &converter, const std::string &name)
{
  const symbolt *fn = converter.symbol_table().find_symbol("c:@F@" + name);
  if (!fn)
    throw std::runtime_error(name + " not found in symbol table");
  return *fn;
}

exprt python_list::build_tuple_copy_call(
  const exprt &src_list,
  const nlohmann::json &element)
{
  // Marked in place, so the copy keeps its symbol and recorded element types
  const exprt copy = build_shallow_copy_call(src_list, element);
  build_mark_tuple_call(copy);
  return copy;
}

static void add_mark_call(
  python_converter &converter,
  const char *model,
  const std::vector<exprt> &arguments,
  const nlohmann::json &element)
{
  code_function_callt mark;
  mark.function() = build_symbol(list_model_function(converter, model));
  mark.arguments() = arguments;
  mark.location() = converter.get_location_from_decl(element);
  converter.add_instruction(mark);
}

void python_list::build_mark_tuple_call(const exprt &list)
{
  add_mark_call(converter_, "__ESBMC_list_mark_tuple", {list}, list_value_);
}

void python_list::build_mark_set_call(const exprt &list)
{
  add_mark_call(converter_, "__ESBMC_list_mark_set", {list}, list_value_);
}

void python_list::build_mark_like_call(const exprt &copy, const exprt &source)
{
  add_mark_call(
    converter_, "__ESBMC_list_mark_like", {copy, source}, list_value_);
}

expr2tc python_list::build_is_tuple_call2(const exprt &list)
{
  return build_call_expr2(
    list_model_function(converter_, "__ESBMC_list_is_tuple"),
    get_bool_type(),
    {list});
}

exprt python_list::build_is_tuple_call(const exprt &list)
{
  return build_call_expr(
    list_model_function(converter_, "__ESBMC_list_is_tuple"),
    bool_type(),
    {list});
}

exprt python_list::build_is_set_call(const exprt &list)
{
  return build_call_expr(
    list_model_function(converter_, "__ESBMC_list_is_set"),
    bool_type(),
    {list});
}

bool python_list::may_be_str(const exprt &seq)
{
  return type_utils::is_string_type(seq.type()) ||
         (seq.id() == "if" && (may_be_str(seq.op1()) || may_be_str(seq.op2())));
}

exprt python_list::build_char_list_call(const exprt &value, bool reversed)
{
  const locationt location = converter_.get_location_from_decl(list_value_);
  const type_handler &th = converter_.get_type_handler();
  symbolt &chars = converter_.create_tmp_symbol(
    list_value_, "$str_chars$", th.get_list_type(), exprt());
  code_declt decl(build_symbol(chars));
  decl.location() = location;

  // `xs or 's'`: each arm has its own model.
  if (value.id() == "if")
  {
    decl.copy_to_operands(if_exprt(
      value.op0(),
      build_char_list_call(value.op1(), reversed),
      build_char_list_call(value.op2(), reversed)));
    converter_.add_instruction(decl);
    return build_symbol(chars);
  }
  if (!type_utils::is_string_type(value.type()))
    return reversed ? build_shallow_copy_call(
                        value, list_value_, "__ESBMC_list_reversed")
                    : build_shallow_copy_call(value, list_value_);

  converter_.add_instruction(decl);
  const symbolt *func = converter_.symbol_table().find_symbol(
    reversed ? "c:@F@__ESBMC_list_reversed_str" : "c:@F@__ESBMC_list_of_str");
  assert(func);
  // Each item is a one-character str, stored as a literal's char[2] is, unless
  // a character can have more bytes.
  const typet char_str = converter_.has_non_ascii_str_literal()
                           ? gen_pointer_type(char_type())
                           : th.build_array(char_type(), 2);
  code_function_callt call;
  call.function() = build_symbol(*func);
  call.lhs() = build_symbol(chars);
  call.arguments() = {
    value.type().is_array()
      ? converter_.get_string_handler().get_array_base_address(value)
      : value,
    th.tagged_scalar_type_id(char_str)};
  call.type() = th.get_list_type();
  call.location() = location;
  converter_.add_instruction(call);
  elem_types().record(chars.id.as_string(), "", char_str);
  return build_symbol(chars);
}

exprt python_list::split_non_ascii(const exprt &value)
{
  if (!may_be_str(value) || !converter_.has_non_ascii_str_literal())
    return value;
  if (value.id() == "string-constant")
    return converter_.get_expr(
      json_utils::build_char_sequence_node(
        "List", id2string(to_string_constant(value).mb_value()), list_value_));
  return build_char_list_call(value);
}

exprt python_list::build_shallow_copy_call(
  const exprt &src_list,
  const nlohmann::json &element,
  const std::string &model)
{
  // list(l) or l.copy() of a typed list, whose result the gate left untyped.
  if (reads_typed(element))
    return typed_copy(src_list);

  const locationt location = converter_.get_location_from_decl(element);
  const typet list_type = converter_.get_type_handler().get_list_type();

  const symbolt *copy_func =
    converter_.symbol_table().find_symbol("c:@F@" + model);
  if (!copy_func)
    throw std::runtime_error(model + " not found in symbol table");

  // Materialize a list-returning call into a temporary so it can be passed
  // to the model by value (same pattern as handle_slice_assignment's RHS).
  // A tuple is a struct, so the model reads it through a list copy.
  exprt src = converter_.get_tuple_handler().is_tuple_type(src_list.type())
                ? build_list_from_tuple(converter_, src_list, element)
                : src_list;
  if (src.is_function_call())
  {
    code_function_callt &fcall = static_cast<code_function_callt &>(src);
    if (!fcall.function().type().is_code())
      throw std::runtime_error(
        "build_shallow_copy_call: unsupported callable source");
    const typet ret_type = to_code_type(fcall.function().type()).return_type();
    symbolt &tmp =
      converter_.create_tmp_symbol(element, "$tuple_src$", ret_type, exprt());
    code_declt decl(build_symbol(tmp));
    decl.location() = location;
    converter_.add_instruction(decl);
    fcall.lhs() = build_symbol(tmp);
    converter_.add_instruction(fcall);
    src = build_symbol(tmp);
  }
  else if (src.id() == "sideeffect")
  {
    symbolt &tmp =
      converter_.create_tmp_symbol(element, "$tuple_src$", src.type(), exprt());
    code_declt decl(build_symbol(tmp));
    decl.copy_to_operands(src);
    decl.location() = location;
    converter_.add_instruction(decl);
    src = build_symbol(tmp);
  }

  symbolt &copied =
    converter_.create_tmp_symbol(element, "$tuple_copy$", list_type, exprt());
  code_declt copied_decl(build_symbol(copied));
  copied_decl.location() = location;
  converter_.add_instruction(copied_decl);

  // Same nested-list type id as the other shallow-sharing paths (#5102).
  constant_exprt list_type_id(size_type());
  list_type_id.set_value(integer2binary(
    std::hash<std::string>{}(
      converter_.get_type_handler().type_to_string(list_type)),
    config.ansi_c.address_width));

  BigInt elem_size_bytes = 0;
  size_t float_type_id = 0;
  if (src.is_symbol())
  {
    const std::string &src_id = src.identifier().as_string();
    if (elem_types().find(src_id))
    {
      // Copy (not `const typet &`): last_element_type() returns by value, and
      // ns.follow() may return a reference to that same temporary argument,
      // which would otherwise dangle past this statement.
      const typet elem_type =
        converter_.ns.follow(elem_types().last_element_type(src_id));
      const type2tc elem_type2 =
        elem_type.is_nil() ? get_empty_type() : migrate_type(elem_type);
      if (
        is_signedbv_type(elem_type2) || is_unsignedbv_type(elem_type2) ||
        is_floatbv_type(elem_type2) || is_bool_type(elem_type2))
      {
        elem_size_bytes = type_byte_size(elem_type2, &converter_.name_space());
      }
    }
    int type_flag = 0;
    elem_types().type_flags(
      src.identifier().as_string(),
      converter_.get_type_handler(),
      type_flag,
      float_type_id);
  }
  constant_exprt elem_size(size_type());
  elem_size.set_value(
    integer2binary(elem_size_bytes, config.ansi_c.address_width));

  code_function_callt copy_call;
  copy_call.function() = build_symbol(*copy_func);
  copy_call.arguments().push_back(src);
  copy_call.arguments().push_back(list_type_id);
  copy_call.arguments().push_back(elem_size);
  copy_call.arguments().push_back(from_integer(float_type_id, size_type()));
  copy_call.lhs() = build_symbol(copied);
  copy_call.type() = list_type;
  copy_call.location() = location;
  converter_.add_instruction(copy_call);

  if (src.is_symbol())
    elem_types().append_from(
      src.identifier().as_string(), copied.id.as_string());
  else
    copy_dict_view_elem_types(src, copied.id.as_string());

  return build_symbol(copied);
}

exprt python_list::build_remove_list_call(
  const symbolt &list,
  const nlohmann::json &op,
  const exprt &elem)
{
  exprt raise = list.is_set
                  ? converter_.get_exception_handler().gen_exception_raise(
                      "KeyError", "set.remove(x): x not in set")
                  : converter_.get_exception_handler().gen_exception_raise(
                      "ValueError", "list.remove(x): x not in list");
  codet throw_code("expression");
  throw_code.operands().push_back(raise);

  // Removes the element at a found index, or raises when it is absent.
  auto remove_found = [&](const exprt &index, const locationt &loc) {
    const symbolt *remove_at =
      converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_remove_at");
    assert(remove_at);
    code_function_callt remove_call;
    remove_call.function() = build_symbol(*remove_at);
    remove_call.arguments() = {build_symbol(list), index};
    remove_call.type() = bool_type();
    remove_call.location() = loc;

    code_ifthenelset guard;
    guard.cond() = is_absent(index);
    guard.then_case() = throw_code;
    guard.else_case() = std::move(remove_call);
    guard.location() = loc;
    guard.location().property("skipped");
    return guard;
  };

  if (may_equal_other_number_type(elem, build_symbol(list)))
  {
    const locationt loc = converter_.get_location_from_decl(op);
    return remove_found(
      find_number(elem, build_symbol(list), "list.remove()", loc), loc);
  }

  list_elem_info elem_info = get_list_element_info(op, elem);
  refuse_skipped_eq(
    build_symbol(list), elem, "list.remove()", elem_info.location);
  if (
    const exprt needle =
      list_needle(elem, *elem_info.elem_symbol, build_symbol(list));
    !needle.is_nil())
    return remove_found(
      call_list_model(
        "c:@F@__ESBMC_list_find_list",
        size_type(),
        needle,
        build_symbol(list),
        op),
      elem_info.location);

  const symbolt *remove_func =
    converter_.symbol_table().find_symbol("c:@F@__ESBMC_list_remove");

  if (!remove_func)
    throw std::runtime_error(
      "__ESBMC_list_remove function not found in symbol table");

  exprt element_arg;
  if (
    const type2tc sym_type = migrate_symbol_type(*elem_info.elem_symbol);
    is_pointer_type(sym_type) &&
    type_utils::is_char_storage(to_pointer_type(sym_type).subtype))
    element_arg = build_symbol(*elem_info.elem_symbol);
  else if (is_struct_type(migrate_symbol_type(*elem_info.elem_symbol)))
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));
  else
    element_arg = build_address_of(build_symbol(*elem_info.elem_symbol));

  // Raise ValueError from the frontend so Python try/except can catch it.
  symbolt &remove_ret = converter_.create_tmp_symbol(
    op, "remove_ret", bool_type(), migrate_expr_back(gen_false_expr())); // V.3
  code_declt remove_ret_decl(build_symbol(remove_ret));
  converter_.add_instruction(remove_ret_decl);

  code_function_callt remove_call;
  remove_call.function() = build_symbol(*remove_func);
  remove_call.lhs() = build_symbol(remove_ret);
  remove_call.arguments().push_back(build_symbol(list)); // list
  remove_call.arguments().push_back(element_arg);        // &value or ptr
  remove_call.arguments().push_back(
    build_symbol(*elem_info.elem_type_sym));              // type_id
  remove_call.arguments().push_back(elem_info.elem_size); // size
  remove_call.type() = bool_type();
  remove_call.location() = elem_info.location;
  converter_.add_instruction(remove_call);

  code_ifthenelset guard;
  // V.3: build the "not removed" guard (x not in list) in IREP2.
  guard.cond() = migrate_expr_back(not2tc(symbol_expr2tc(remove_ret)));
  guard.then_case() = std::move(throw_code);
  guard.location() = elem_info.location;
  guard.location().property("skipped");
  return guard;
}
