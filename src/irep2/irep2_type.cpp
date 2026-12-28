#include <cstdint>
#include <limits>
#include <memory>
#include <util/arith/fixedbv.h>
#include <util/base/i2string.h>
#include <util/arith/ieee_float.h>
#include <irep2/irep2_type.h>
#include <irep2/irep2_expr.h>
#include <irep2/irep2_utils.h>
#include <irep2/irep2_dispatch.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/irep/migrate.h>

/*************************** Base type2t definitions **************************/

// Pretty names indexed by type2t::type_ids. Driven by type_kinds.inc;
// adding a new type kind there automatically populates this table.
// The static_assert guards against the array drifting out of sync
// with the enum (which is also generated from the same .inc).
static const char *type_names[] = {
#define IREP2_TYPE(kind, pretty) pretty,
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
};
static_assert(
  sizeof(type_names) == (type2t::end_type_id * sizeof(char *)),
  "type_names[] disagrees with type2t::type_ids — somebody edited "
  "the manifest without going through type_kinds.inc");

// For CRCing to actually be accurate, type ids mustn't overflow out of a
// byte. If this happens then a) there are too many types, and b) the
// type crcing code has to change.
static_assert(type2t::end_type_id <= 256, "Type id overflow");

std::string get_type_id(const type2t &type)
{
  return std::string(type_names[type.type_id]);
}

void irep2_bad_type_cast(unsigned actual, unsigned expected, const char *target)
{
  const char *actual_name =
    (actual < type2t::end_type_id) ? type_names[actual] : "<out-of-range>";
  const char *expected_name =
    (expected < type2t::end_type_id) ? type_names[expected] : "<out-of-range>";
  throw irep2_cast_error(
    fmt::format(
      "irep2: to_{}_type() called on type whose type_id is {} (target {})",
      expected_name,
      actual_name,
      target));
}

// Family accessors (struct_union_member_names, array_or_vector_subtype, ...)
// reject types outside the family they serve. Every caller passes a
// `type2t::type_id`, so format with the type-name table — defined here in
// irep2_type.cpp so `type_names[]` is in scope. (Previously this lived in
// irep2_expr.cpp and printed via expr_names[], so a rejected `symbol` type
// (type_id 2) was mislabelled as "constant_floatbv" (expr_id 2).)
void irep2_bad_family_cast(unsigned actual, const char *accessor)
{
  const char *actual_name =
    (actual < type2t::end_type_id) ? type_names[actual] : "<out-of-range>";
  throw irep2_cast_error(
    fmt::format(
      "irep2: {}() called on incompatible type (type_id = {})",
      accessor,
      actual_name));
}

type2t::type2t(type_ids id) : type_id(id), crc_val(0)
{
}

type2t::type2t(const type2t &ref) : irep2t(), type_id(ref.type_id)
{
  // Snapshot the cached CRC under the single-writer contract; see
  // irep2.h header note. The fresh atomic starts with whatever value
  // ref had at this moment, or 0 if ref had not been crc-ed yet.
  crc_val.store(
    ref.crc_val.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

bool type2t::operator==(const type2t &ref) const
{
  return cmp(ref);
}

bool type2t::operator!=(const type2t &ref) const
{
  return !cmp(ref);
}

bool type2t::operator<(const type2t &ref) const
{
  return lt(ref) < 0;
}

std::string type2t::pretty(unsigned int indent) const
{
  list_of_memberst memb = tostring(indent + 2);
  std::string indentstr = indent_str_irep2(indent);
  std::string ret = type_names[type_id];
  for (auto const &m : memb)
    ret += "\n" + indentstr + "* " + m.first + " : " + m.second;
  return ret;
}

void type2t::dump() const
{
  log_status("{}", pretty(0));
}

unsigned int bool_type2t::get_width() const
{
  // For the purpose of the byte representing memory model
  return 8;
}

unsigned int unsignedbv_type2t::get_width() const
{
  return width;
}

unsigned int signedbv_type2t::get_width() const
{
  return width;
}

unsigned int array_type2t::get_width() const
{
  // Two edge cases: the array can have infinite size, or it can have a dynamic
  // size that's determined by the solver.
  if (size_is_infinite)
    throw inf_sized_array_excp();

  if (array_size->expr_id != expr2t::constant_int_id)
    throw dyn_sized_array_excp(array_size);

  // Otherwise, we can multiply the size of the subtype by the number of
  // elements.
  unsigned int sub_width = subtype->get_width();

  const expr2t *elem_size = array_size.get();
  const constant_int2t *const_elem_size =
    dynamic_cast<const constant_int2t *>(elem_size);
  assert(const_elem_size != nullptr);
  unsigned long num_elems = const_elem_size->as_ulong();

  // R1: reject a product that truncates on the narrowing to unsigned int.
  // Division form so the multiply cannot itself overflow.
  assert(
    sub_width == 0 ||
    num_elems <= std::numeric_limits<unsigned int>::max() / sub_width);
  return static_cast<unsigned int>(num_elems * sub_width);
}

unsigned int vector_type2t::get_width() const
{
  // A non-constant size fails the dynamic_cast below; the guarding assert is
  // compiled out under NDEBUG, so guard here as array_type2t::get_width does.
  if (array_size->expr_id != expr2t::constant_int_id)
    throw array_type2t::dyn_sized_array_excp(array_size);

  unsigned int sub_width = subtype->get_width();

  const expr2t *elem_size = array_size.get();
  const constant_int2t *const_elem_size =
    dynamic_cast<const constant_int2t *>(elem_size);
  assert(const_elem_size != nullptr);
  unsigned long num_elems = const_elem_size->as_ulong();

  // R1: see array_type2t::get_width.
  assert(
    sub_width == 0 ||
    num_elems <= std::numeric_limits<unsigned int>::max() / sub_width);
  return static_cast<unsigned int>(num_elems * sub_width);
}

unsigned int pointer_type2t::get_width() const
{
  /* CHERI-TODO: take into account whether we can-carry-provenance. */
  return config.ansi_c.pointer_width();
}

unsigned int empty_type2t::get_width() const
{
  throw symbolic_type_excp();
}

unsigned int symbol_type2t::get_width() const
{
  throw symbolic_type_excp();
}

unsigned int cpp_name_type2t::get_width() const
{
  throw symbolic_type_excp();
}

unsigned int struct_type2t::get_width() const
{
  // R1: accumulate in 64 bits and reject a total that truncates.
  std::vector<type2tc>::const_iterator it;
  uint64_t width = 0;
  for (it = members.begin(); it != members.end(); ++it)
    width += (*it)->get_width();

  assert(width <= std::numeric_limits<unsigned int>::max());
  return static_cast<unsigned int>(width);
}

unsigned int union_type2t::get_width() const
{
  // Iterate over members accumulating width.
  std::vector<type2tc>::const_iterator it;
  unsigned int width = 0;
  for (it = members.begin(); it != members.end(); ++it)
    width = std::max(width, (*it)->get_width());

  return width;
}

unsigned int fixedbv_type2t::get_width() const
{
  return width;
}

unsigned int floatbv_type2t::get_width() const
{
  return fraction + exponent + 1;
}

unsigned int complex_type2t::get_width() const
{
  // C `_Complex T` is a pair (real, imag) of T values.
  return 2 * subtype->get_width();
}

unsigned int code_type2t::get_width() const
{
  throw symbolic_type_excp();
}

/*********************** Switch-on-type_id dispatchers ************************/
// `end_type_id` is a sentinel never used as a live id; including it as a
// switch case (with -Wswitch enabled) makes the compiler enforce per-kind
// exhaustiveness via the X-macro — adding a new kind without wiring it into
// type_kinds.inc fails to compile here.

bool type2t::cmp(const type2t &o) const
{
  if (type_id != o.type_id)
    return false;
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    return esbmct::generic_cmp_type(                                           \
      static_cast<const kind##_type2t &>(*this), o);
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

int type2t::lt(const type2t &o) const
{
  if (type_id != o.type_id)
    return type_id < o.type_id ? -1 : 1;
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    return esbmct::generic_lt_type(                                            \
      static_cast<const kind##_type2t &>(*this), o);
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

type2tc type2t::clone() const
{
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    return make_irep<kind##_type2t>(static_cast<const kind##_type2t &>(*this));
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

list_of_memberst type2t::tostring(unsigned int indent) const
{
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    return esbmct::generic_tostring_type(                                      \
      static_cast<const kind##_type2t &>(*this), indent);
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

void type2t::foreach_subtype_impl_const(const_subtype_delegate &f) const
{
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    esbmct::generic_foreach_subtype_const(                                     \
      static_cast<const kind##_type2t &>(*this), f);                           \
    return;
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

void type2t::foreach_subtype_impl(subtype_delegate &f)
{
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    esbmct::generic_foreach_subtype(static_cast<kind##_type2t &>(*this), f);   \
    return;
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

unsigned int type2t::get_width() const
{
  switch (type_id)
  {
#define IREP2_TYPE(kind, _)                                                    \
  case kind##_id:                                                              \
    return static_cast<const kind##_type2t &>(*this).get_width();
#include <irep2/type_kinds.inc>
#undef IREP2_TYPE
  case end_type_id:
    break;
  }
  std::unreachable();
}

// Field-name tables consumed by generic_tostring_type. Indexed by the
// order in each type kind's `fields` tuple.
std::string bool_type2t::field_names[esbmct::num_type_fields] =
  {"", "", "", "", ""};
std::string empty_type2t::field_names[esbmct::num_type_fields] =
  {"", "", "", "", ""};
std::string symbol_type2t::field_names[esbmct::num_type_fields] =
  {"symbol_name", "", "", "", ""};
std::string struct_type2t::field_names[esbmct::num_type_fields] =
  {"members", "member_names", "member_pretty_names", "typename", "packed", ""};
std::string union_type2t::field_names[esbmct::num_type_fields] =
  {"members", "member_names", "member_pretty_names", "typename", "packed", ""};
std::string unsignedbv_type2t::field_names[esbmct::num_type_fields] =
  {"width", "", "", "", ""};
std::string signedbv_type2t::field_names[esbmct::num_type_fields] =
  {"width", "", "", "", ""};
std::string code_type2t::field_names[esbmct::num_type_fields] =
  {"arguments", "ret_type", "argument_names", "ellipsis", ""};
std::string array_type2t::field_names[esbmct::num_type_fields] =
  {"subtype", "array_size", "size_is_infinite", "", ""};
std::string vector_type2t::field_names[esbmct::num_type_fields] =
  {"subtype", "array_size", "size_is_infinite", "", ""};
std::string pointer_type2t::field_names[esbmct::num_type_fields] =
  {"subtype", "provenance", "ref_kind", "", ""};
std::string fixedbv_type2t::field_names[esbmct::num_type_fields] =
  {"width", "integer_bits", "", "", ""};
std::string floatbv_type2t::field_names[esbmct::num_type_fields] =
  {"fraction", "exponent", "", "", ""};
std::string complex_type2t::field_names[esbmct::num_type_fields] =
  {"subtype", "", "", "", ""};
std::string cpp_name_type2t::field_names[esbmct::num_type_fields] =
  {"name", "template args", "", "", ""};

std::vector<type2tc> struct_union_members(const type2tc &t)
{
  switch (t->type_id)
  {
  case type2t::struct_id:
    return to_struct_type(t).members;
  case type2t::union_id:
    return to_union_type(t).members;
  case type2t::complex_id:
  {
    const type2tc &sub = to_complex_type(t).subtype;
    return {sub, sub};
  }
  default:
    irep2_bad_family_cast(t->type_id, "struct_union_members");
  }
}

std::vector<type2tc> &struct_union_members(type2tc &t)
{
  switch (t->type_id)
  {
  case type2t::struct_id:
    return to_struct_type(t).members;
  case type2t::union_id:
    return to_union_type(t).members;
  default:
    irep2_bad_family_cast(t->type_id, "struct_union_members(mutating)");
  }
}

static const std::vector<irep_idt> &member_names_of(const type2tc &t)
{
  static const std::vector<irep_idt> complex_names{"real", "imag"};
  switch (t->type_id)
  {
  case type2t::struct_id:
    return to_struct_type(t).member_names;
  case type2t::union_id:
    return to_union_type(t).member_names;
  case type2t::complex_id:
    return complex_names;
  default:
    irep2_bad_family_cast(t->type_id, "struct_union_member_names");
  }
}

std::vector<irep_idt> struct_union_member_names(const type2tc &t)
{
  return member_names_of(t);
}

irep_idt struct_union_name(const type2tc &t)
{
  static const irep_idt complex_id("complex");
  switch (t->type_id)
  {
  case type2t::struct_id:
    return to_struct_type(t).name;
  case type2t::union_id:
    return to_union_type(t).name;
  case type2t::complex_id:
    return complex_id;
  default:
    irep2_bad_family_cast(t->type_id, "struct_union_name");
  }
}

bool struct_union_packed(const type2tc &t)
{
  switch (t->type_id)
  {
  case type2t::struct_id:
    return to_struct_type(t).packed;
  case type2t::union_id:
    return to_union_type(t).packed;
  case type2t::complex_id:
    return false;
  default:
    irep2_bad_family_cast(t->type_id, "struct_union_packed");
  }
}

type2tc struct_layout(const type2tc &t)
{
  if (is_struct_type(t))
    return t;
  assert(is_complex_type(t));
  const std::vector<irep_idt> &names = member_names_of(t);
  return struct_type2tc(
    struct_union_members(t), names, names, struct_union_name(t));
}

std::optional<unsigned int>
struct_union_get_component_number(const type2tc &t, const irep_idt &comp)
{
  const std::vector<irep_idt> &names = member_names_of(t);
  unsigned int i = 0, count = 0, pos = 0;
  for (const irep_idt &it : names)
  {
    if (it == comp)
    {
      pos = i;
      ++count;
    }
    i++;
  }

  if (count == 1)
    return pos;
  return std::nullopt;
}
