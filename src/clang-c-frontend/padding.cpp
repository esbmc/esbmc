/// \file
/// Struct/union padding and alignment computation

#include "padding.h"

#include <algorithm>

#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/irep/std_expr.h>
#include <util/expr/type_byte_size.h>
#include <util/irep/pad_names.h>

static struct_typet::componentst::iterator pad_bit_field(
  struct_typet::componentst &components,
  struct_typet::componentst::iterator where,
  std::size_t pad_bits,
  const irep_idt &suffix)
{
  const unsignedbv_typet padding_type(pad_bits);

  std::string name = std::string(pad_bit_field_prefix) + suffix.as_string();
  struct_typet::componentt component(name, name, padding_type);

  component.type().set("#bitfield", true);
  component.set_is_padding(true);
  return std::next(components.insert(where, component));
}

static struct_typet::componentst::iterator pad_ext_int_after(
  struct_typet::componentst &components,
  struct_typet::componentst::iterator where,
  std::size_t pad_bits)
{
  where = std::next(where);
  const unsignedbv_typet padding_type(pad_bits);

  std::string index = std::to_string(where - components.begin());
  std::string name = std::string(pad_ext_int_prefix) + index;
  struct_typet::componentt component(name, name, padding_type);

  component.type().set("#extint", true);
  component.set_is_padding(true);
  return components.insert(where, component);
}

static struct_typet::componentst::iterator pad(
  struct_typet::componentst &components,
  struct_typet::componentst::iterator where,
  std::size_t pad_bits)
{
  const unsignedbv_typet padding_type(pad_bits);

  std::string index = std::to_string(where - components.begin());
  std::string name = std::string(pad_prefix) + index;
  struct_typet::componentt component(name, name, padding_type);

  component.set_is_padding(true);
  return std::next(components.insert(where, component));
}

/* add_padding() must be idempotent: clang_c_adjust::adjust_type() re-runs it
 * over types that the frontend has already laid out, and re-inserting the
 * _ExtInt pad would grow the struct on every call. */
static bool follows_ext_int_padding(
  struct_typet::componentst::const_iterator where,
  const struct_typet::componentst &components)
{
  struct_typet::componentst::const_iterator next = std::next(where);
  return next != components.end() && next->get_is_padding() &&
         next->type().get_bool("#extint");
}

/* A member's alignment demand as the record's attributes leave it: `packed`
 * drops it to 1, `#pragma pack(n)` caps it at n bytes (recorded by the frontend
 * as "max_field_alignment"; absent means uncapped). The record's own alignment
 * is then the max over its members, which is why capping an aggregate is the
 * same as capping each of its members. */
static BigInt
capped_alignment(const typet &member, const typet &record, const namespacet &ns)
{
  if (record.get_bool("packed"))
    return 1;

  const BigInt a = alignment(member, ns);
  const std::string &cap = record.get_string("max_field_alignment");
  if (cap.empty())
    return a;
  return std::min(a, string2integer(cap));
}

static void raise_record_alignment(
  BigInt &max_alignment,
  const struct_typet::componentt &member,
  const BigInt &a)
{
  if (raises_record_alignment(member) && max_alignment < a)
    max_alignment = a;
}

/* Read the constant's value, not its `#cformat` text. constant_exprt stores the
 * value in `value` and a decimal rendering in `#cformat`; the latter is a
 * presentation attribute that a node built any other way need not carry, and
 * reading it made an explicit alignment depend on one. */
static void
raise_to_explicit_alignment(BigInt &max_alignment, const exprt &alignment)
{
  BigInt value = 0;
  if (to_integer(alignment, value))
    return;
  if (value > max_alignment)
    max_alignment = std::move(value);
}

/* A C++ data member of empty class type has no components, yet occupies one
 * byte ([intro.object]/8). Insert that byte after `member` unless it is there
 * already; return the iterator to `member` so the caller's loop visits the
 * byte next and counts it. */
static struct_typet::componentst::iterator reserve_empty_class_member_byte(
  struct_typet::componentst &components,
  struct_typet::componentst::iterator member,
  const BigInt &member_size)
{
  if (!member->get_bool("#empty_class_member") || member_size != 0)
    return member;

  const std::string name = std::string(pad_prefix) + member->get_name().c_str();
  const auto next = std::next(member);
  if (next != components.end() && next->get_name() == name)
    return member;

  struct_typet::componentt byte(
    name, name, unsignedbv_typet(config.ansi_c.char_width));
  byte.set_is_padding(true);
  return std::prev(components.insert(next, byte));
}

/* C11 6.7.2.1/11 leaves it to the ABI whether a bit-field may cross a boundary
 * of its declared type. The System V ABIs do not allow it: such a bit-field
 * starts at the boundary. `packed` and `#pragma pack(n)` lift the rule. */
static void move_straddling_bit_fields(struct_typet &type, const namespacet &ns)
{
  if (
    type.get_bool("packed") || !type.get_string("max_field_alignment").empty())
    return;

  struct_typet::componentst &components = type.components();
  BigInt offset = 0; // in bits
  for (auto it = components.begin(); it != components.end(); ++it)
  {
    const typet t = it->type();
    BigInt size = type_byte_size_bits(migrate_type(t), &ns);
    if (it->get_is_padding())
    {
      offset += size;
      continue;
    }

    const BigInt unit = alignment(t, ns) * config.ansi_c.char_width;
    const BigInt gap = (unit - offset % unit) % unit;
    if (!t.get_bool("#bitfield") || size == 0)
      offset += gap;
    else if (
      gap != 0 && offset % unit + size >
                    type_byte_size_bits(migrate_type(t.subtype()), &ns))
    {
      it = pad_bit_field(components, it, gap.to_uint64(), it->get_name());
      offset += gap;
    }

    // An _ExtInt is padded to its representation, a multiple of its alignment.
    if (t.get_bool("#extint") && !t.get_bool("#bitfield"))
      size += (unit - size % unit) % unit;
    it = reserve_empty_class_member_byte(components, it, size);
    offset += size;
  }
}

static void add_padding(struct_typet &type, const namespacet &ns)
{
  /* components only exist for complete types */
  assert(!type.incomplete());

  struct_typet::componentst &components = type.components();

  // First let's pad all components
  for (struct_typet::componentt &c : components)
    add_padding(c.type(), ns);

  move_straddling_bit_fields(type, ns);

  // Next make bit-fields appear on byte boundaries
  {
    std::size_t bit_field_bits = 0;

    for (struct_typet::componentst::iterator it = components.begin();
         it != components.end();
         ++it)
    {
      bool is_bitfield = it->type().get_bool("#bitfield");
      bool is_extint = it->type().get_bool("#extint");
      irep_idt width = it->type().width();

      /* Bitfields and _ExtInt need their width set. */
      assert(!(is_bitfield || is_extint) || !width.empty());

      size_t w = string2integer(width.as_string()).to_uint64();

      if (is_bitfield && w != 0)
      {
        // count the bits
        bit_field_bits += w;
      }
      else if (bit_field_bits != 0)
      {
        // not on a byte-boundary?
        if ((bit_field_bits % config.ansi_c.char_width) != 0)
        {
          const std::size_t pad = config.ansi_c.char_width -
                                  (bit_field_bits % config.ansi_c.char_width);
          it = pad_bit_field(
            components, it, pad, std::to_string(it - components.begin()));
        }

        bit_field_bits = 0;
      }

      // Pad out extints that aren't in bitfields
      if (
        is_extint && !is_bitfield && !it->get_is_padding() &&
        !follows_ext_int_padding(it, components))
      {
        assert(bit_field_bits == 0);

        // Pad to nearest multiple of representation width
        const std::size_t repr_bytes = ext_int_representation_bytes(it->type());
        const std::size_t repr_bits = repr_bytes * config.ansi_c.char_width;

        const std::size_t unaligned_bits = w % repr_bits;
        const std::size_t pad = unaligned_bits ? repr_bits - unaligned_bits : 0;
        it = pad_ext_int_after(components, it, pad);
      }
    }

    // Add padding at the end?
    if ((bit_field_bits % config.ansi_c.char_width) != 0)
    {
      const std::size_t pad =
        config.ansi_c.char_width - (bit_field_bits % config.ansi_c.char_width);
      pad_bit_field(
        components, components.end(), pad, std::to_string(components.size()));
    }
  }

  // Is the struct packed, without any alignment specification?
  if (type.get_bool("packed") && type.find("alignment").is_nil())
    return; // done

  BigInt offset = 0;
  BigInt max_alignment = 0;
  std::size_t bit_field_bits = 0;

  for (struct_typet::componentst::iterator it = components.begin();
       it != components.end();
       ++it)
  {
    const typet it_type = it->type();
    BigInt a = 1;

    if (it_type.get_bool("#bitfield"))
    {
      // A zero-width bit-field causes alignment to the base-type. Neither
      // `packed` nor `#pragma pack(n)` relaxes that demand.
      if (string2integer(it_type.width().as_string()) == 0)
      {
        a = alignment(it_type, ns);
      }
      else
      {
        // Otherwise, ANSI-C says that bit-fields do not get padded!
        // We consider the type for max_alignment, however.
        a = capped_alignment(it_type, type, ns);
        raise_record_alignment(max_alignment, *it, a);

        std::size_t w = string2integer(it_type.width().as_string()).to_uint64();
        bit_field_bits += w;
        const std::size_t bytes = bit_field_bits / config.ansi_c.char_width;
        bit_field_bits %= config.ansi_c.char_width;
        offset += bytes;
        continue;
      }
    }
    else if (it->get_is_padding() && it_type.get_bool("#extint"))
    {
      // The alignment offset of ExtInt padding (that is not part of a bit
      // field) is accounted for by the main ExtInt field, so not done here
      assert(bit_field_bits == 0);
      continue;
    }
    else if (it->get_is_padding())
    {
      /* Can't pad padding "members", they're not officially members of C
       * structures. If we're here, most likely this structure has already been
       * padded.
       *
       * TODO: We should record this fact as a flag on the type, similar (but
       *       not equivalent) to "packed". It's not equivalent because for
       *       non-packed but padded structs we still have the alignment
       *       guarantees for all the non-padding members.
       */
      a = 1;
    }
    else
      a = capped_alignment(it_type, type, ns);

    assert(bit_field_bits == 0);
    assert(a > 0);

    raise_record_alignment(max_alignment, *it, a);

    if (a != 1)
    {
      // we may need to align it
      const BigInt displacement = offset % a;

      if (displacement != 0)
      {
        const BigInt pad_bytes = a - displacement;
        const std::size_t pad_bits =
          (pad_bytes * config.ansi_c.char_width).to_uint64();
        it = pad(components, it, pad_bits);
        offset += pad_bytes;
      }
    }

    if (it_type.get_bool("#extint"))
    {
      assert(!it->get_is_padding());
      std::size_t w = string2integer(it_type.width().as_string()).to_uint64();

      // If the next field is padding for this one, add its width to the offset
      // too
      const auto pad_field = std::next(it);
      if (
        pad_field != components.end() && pad_field->get_is_padding() &&
        pad_field->type().get_bool("#extint"))
      {
        w += string2integer(pad_field->type().width().as_string()).to_uint64();
      }

      assert(w % (a.to_uint64() * config.ansi_c.char_width) == 0);
      offset += w / config.ansi_c.char_width;
      continue;
    }

    type2tc thetype = migrate_type(it_type);
    const BigInt size = type_byte_size(thetype, &ns);
    offset += size;
    it = reserve_empty_class_member_byte(components, it, size);
  }

  // any explicit alignment for the struct?
  const exprt &alignment = static_cast<const exprt &>(type.find("alignment"));
  if (alignment.is_not_nil())
    raise_to_explicit_alignment(max_alignment, alignment);
  // Is the struct packed, without any alignment specification?
  else if (type.get_bool("packed"))
    return; // done

  // There may be a need for 'end of struct' padding.
  // We use 'max_alignment'.
  if (max_alignment > 1)
  {
    // An over-aligned empty struct (e.g. `struct alignas(16) {}`) has no
    // members, so offset is 0 and the multiple-of-alignment rule below adds
    // nothing -- leaving a zero-byte layout while sizeof reports `alignment`.
    // Pad it up to its alignment so byte-wise access (memcmp, aligned storage)
    // stays in bounds. Plain empty structs have no explicit alignment, so
    // max_alignment is 0 here and they are left unchanged (their C++ single
    // byte, if any, is added elsewhere in the frontend).
    if (offset == 0)
    {
      std::size_t pad_bits =
        (max_alignment * config.ansi_c.char_width).to_uint64();
      pad(components, components.end(), pad_bits);
    }
    else
    {
      // we may need to align it
      BigInt displacement = offset % max_alignment;
      if (displacement != 0)
      {
        BigInt pad_bytes = max_alignment - displacement;
        std::size_t pad_bits =
          (pad_bytes * config.ansi_c.char_width).to_uint64();
        pad(components, components.end(), pad_bits);
      }
    }
  }

  // Record the struct's effective alignment so the solver can constrain the
  // base address of objects of this type: an object's address is always a
  // multiple of its type's alignment ([basic.align], C11 6.2.8). Only types
  // carrying an "alignment" attribute are constrained in smt_memspace, and so
  // far that attribute was set only for an explicit struct-level `alignas`.
  // Aggregates that are merely naturally aligned (e.g. through an over-aligned
  // member) had no attribute, so `(uintptr_t)&obj % alignof(T) == 0` produced
  // a spurious counterexample. Packed structs are excluded on purpose (their
  // alignment is not checked, see the `packed-3` regression test).
  if (
    max_alignment > 1 && !type.get_bool("packed") &&
    type.find("alignment").is_nil())
    type.set("alignment", constant_exprt(max_alignment, size_type()));
}

static void add_padding(union_typet &type, const namespacet &ns)
{
  /* components only exist for complete types */
  assert(!type.incomplete());

  // Packed without an explicit alignment, this is 1.
  const BigInt union_alignment = type.get_bool("packed")
                                   ? alignment(type, ns)
                                   : capped_alignment(type, type, ns);
  const BigInt max_alignment_bits = union_alignment * config.ansi_c.char_width;
  BigInt size_bits = 0;

  // check per component, and ignore those without fixed size
  for (const auto &c : type.components())
  {
    type2tc thetype = migrate_type(c.type());
    size_bits = std::max(size_bits, type_byte_size_bits(thetype, &ns));
  }

  // The size must be a multiple of the alignment, or
  // we add a padding member to the union.

  if (size_bits % max_alignment_bits != 0)
  {
    BigInt padding_bits = max_alignment_bits - (size_bits % max_alignment_bits);
    unsignedbv_typet padding_type((size_bits + padding_bits).to_uint64());

    struct_typet::componentt component;
    component.type() = std::move(padding_type);
    component.set_name(std::string(pad_union_name));
    component.set_is_padding(true);

    type.components().push_back(component);
  }

  // Record the union's effective alignment for base-address constraints, as
  // for structs above (see the comment there).
  if (
    (!type.get_bool("packed") && type.find("alignment").is_nil()) &&
    (union_alignment > 1))

    type.set("alignment", constant_exprt(union_alignment, size_type()));
}

void add_padding(typet &type, const namespacet &ns)
{
  if (type.is_symbol())
  {
    add_padding(const_cast<typet &>(ns.lookup(type)->get_type()), ns);
    return;
  }

  /* Only structs and unions get padded, all other types are fine */
  if (type.is_struct())
    add_padding(to_struct_type(type), ns);
  else if (type.is_union())
    add_padding(to_union_type(type), ns);
}
