// The descriptor-to-field-path inverse of member_offset_bits and of the index
// arm of value_sett::get_reference_set_rec.
//
// Every rule the two directions must agree on -- padding counted as explicit
// members, unions overlaid at zero, bits for members and bytes for elements,
// ns.follow before measuring -- was held in step by a comment while the inverse
// lived in value_set.cpp as a file-static, so the only evidence for it was an
// end-to-end MPOR race (docs/roadmap/goto-symex-verification-plan.md, R31/R32).
// Two of the defects that produced it were that disagreement made concrete: the
// inverse not existing at all, and the forward walk resolving symbol types
// where the inverse did not.

#define CATCH_CONFIG_RUNNER
#include <catch2/catch.hpp>

#include <util/expr/type_byte_size.h>
#include <util/config/config.h>
#include <util/lang/c_types.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>
#include <util/symtab/symbol.h>
#include <irep2/irep2_utils.h>
#include <util/arith/arith_tools.h>
#include <util/irep/migrate.h>
#include <util/irep/std_types.h>

#include <algorithm>

// type_byte_size measures against config.ansi_c, which is zero-initialised bar
// int_128_width. Pin a model in main(): `config` lives in another translation
// unit, so a static initialiser here would race its constructor.
int main(int argc, char *argv[])
{
  config.ansi_c.set_data_model(configt::LP64);
  return Catch::Session().run(argc, argv);
}

namespace
{
type2tc int_ptr()
{
  return pointer_type2tc(get_int32_type());
}

type2tc struct_of(
  std::vector<type2tc> members,
  std::vector<irep_idt> names,
  const std::string &tag)
{
  return struct_type2tc(members, names, names, tag, false);
}

type2tc union_of(
  std::vector<type2tc> members,
  std::vector<irep_idt> names,
  const std::string &tag)
{
  return union_type2tc(members, names, names, tag, false);
}

// Register `tag-<name>` = @p type so ns.follow resolves a symbol_type2t to it.
type2tc
add_type_symbol(contextt &ctx, const std::string &name, const type2tc &type)
{
  symbolt sym;
  sym.id = "tag-" + name;
  sym.name = "tag-" + name;
  sym.mode = "C";
  sym.is_type = true;
  sym.set_type(type);
  ctx.add(sym);
  return symbol_type2tc("tag-" + name);
}

bool has(const std::vector<std::string> &paths, const std::string &p)
{
  return std::find(paths.begin(), paths.end(), p) != paths.end();
}
} // namespace

TEST_CASE(
  "member_paths_at_offset inverts member_offset on every member",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // `struct { char c1; int *p; char c2; }` as the frontend hands it over:
  // member_offset_bits sums the widths of the preceding members and makes no
  // alignment adjustment of its own, so the padding an LP64 layout needs is
  // present as explicit members. The inverse counts them the same way.
  const std::vector<type2tc> members{
    signedbv_type2tc(8),
    unsignedbv_type2tc(56),
    int_ptr(),
    signedbv_type2tc(8),
    unsignedbv_type2tc(56)};
  const std::vector<irep_idt> names{
    "c1", "anon_pad$0", "p", "c2", "anon_pad$1"};
  const type2tc s = struct_of(members, names, "S");

  for (size_t i = 0; i < members.size(); i++)
  {
    const BigInt offset = member_offset(s, names[i], &ns);
    const std::vector<std::string> paths =
      member_paths_at_offset(s, offset, members[i], ns);
    INFO("member " << names[i].as_string() << " at byte " << offset);
    REQUIRE(has(paths, "." + names[i].as_string()));
  }

  // The forward direction is the one that decides those offsets, so pin them:
  // an inverse that agrees with a wrong forward walk proves nothing.
  REQUIRE(member_offset(s, "p", &ns) == 8);
  REQUIRE(member_offset(s, "c2", &ns) == 16);
  REQUIRE(type_byte_size(s, &ns) == 24);

  // Anti-vacuity: the match is on the target type exactly, so asking for a
  // pointer at the offset of a char finds nothing.
  REQUIRE(member_paths_at_offset(s, 0, int_ptr(), ns).empty());
}

TEST_CASE(
  "member_paths_at_offset descends nested aggregates",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc inner =
    struct_of({get_int64_type(), int_ptr()}, {"pad", "p"}, "Inner");
  const type2tc outer =
    struct_of({get_int64_type(), inner}, {"pad", "in"}, "S");

  REQUIRE(has(member_paths_at_offset(outer, 16, int_ptr(), ns), ".in.p"));
  REQUIRE(member_paths_at_offset(outer, 8, int_ptr(), ns).empty());
}

TEST_CASE(
  "member_paths_at_offset composes a member offset with an element offset",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // R33: `struct S { long pad; int *v[2]; }` reached at byte 16 is element 1 of
  // a member based at 8. Each half worked alone and only the composition
  // failed, which is what the two arms disagreeing looks like from the forward
  // side. Both elements map back to the same "[]" suffix, since a value-set
  // path does not distinguish them.
  const type2tc arr = array_type2tc(int_ptr(), gen_ulong(2), false);
  const type2tc s = struct_of({get_int64_type(), arr}, {"pad", "v"}, "S");

  REQUIRE(has(member_paths_at_offset(s, 8, int_ptr(), ns), ".v[]"));
  REQUIRE(has(member_paths_at_offset(s, 16, int_ptr(), ns), ".v[]"));
  // Byte 4 is inside `pad`, not a pointer.
  REQUIRE(member_paths_at_offset(s, 4, int_ptr(), ns).empty());
  // Byte 12 is the interior of element 0's pointer. This is what makes the
  // walk an inverse of member_offset_bits rather than a "holds a target
  // somewhere below" query, which is the distinction R31/R32 turn on.
  REQUIRE(member_paths_at_offset(s, 12, int_ptr(), ns).empty());

  // One past the end of `v` is the start of the member after it, not element 0
  // reached by wrapping: the member bound is exclusive, and `offset % esize`
  // would otherwise hand back a path the object does not have. Only reachable
  // with the array somewhere other than last.
  const type2tc s6 = struct_of({arr, int_ptr()}, {"v", "b"}, "S6");
  const std::vector<std::string> past_end =
    member_paths_at_offset(s6, 16, int_ptr(), ns);
  REQUIRE(past_end.size() == 1);
  REQUIRE(has(past_end, ".b"));
}

TEST_CASE(
  "member_paths_at_offset does not divide by a zero element size",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // An empty aggregate measures 0, and `offset % esize` on it is a BigInt
  // modulo by zero -- an abort, not a wrong answer. A zero-sized *member* has
  // an empty offset range and so never reaches the array arm, which is why the
  // array type has to be passed directly to exercise the guard.
  const type2tc empty = struct_of({}, {}, "Empty");
  REQUIRE(type_byte_size(empty, &ns) == 0);

  const type2tc zarr = array_type2tc(empty, gen_ulong(4), false);
  REQUIRE(member_paths_at_offset(zarr, 8, int_ptr(), ns).empty());
}

TEST_CASE(
  "member_paths_at_offset overlays every union member at the same offset",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // An offset alone cannot say which union member is live, so both candidates
  // of the right type are returned -- the same over-approximation the member2t
  // arm of get_value_set_rec makes.
  const type2tc u = union_of({int_ptr(), int_ptr()}, {"p", "q"}, "U");
  const std::vector<std::string> paths =
    member_paths_at_offset(u, 0, int_ptr(), ns);
  REQUIRE(paths.size() == 2);
  REQUIRE(has(paths, ".p"));
  REQUIRE(has(paths, ".q"));

  // Union members start at zero rather than accumulating: a second member is
  // still reachable at offset 0 when the first is wider than it.
  const type2tc mixed =
    union_of({get_int64_type(), int_ptr()}, {"l", "p"}, "U2");
  REQUIRE(has(member_paths_at_offset(mixed, 0, int_ptr(), ns), ".p"));
}

TEST_CASE(
  "member_paths_at_offset follows symbol types before measuring",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc inner =
    struct_of({get_int64_type(), int_ptr()}, {"pad", "p"}, "Inner");
  const type2tc inner_sym = add_type_symbol(ctx, "Inner", inner);
  const type2tc outer =
    struct_of({get_int64_type(), inner_sym}, {"pad", "in"}, "S");

  // size_bits follows before measuring, so an unfollowed inverse would both
  // mismeasure the member and fail to descend into it.
  REQUIRE(has(member_paths_at_offset(outer, 16, int_ptr(), ns), ".in.p"));
  REQUIRE(has(member_paths_at_offset(inner_sym, 8, int_ptr(), ns), ".p"));
  // The typed walk resolves them too. It measures nothing, so its reason is
  // only the descent -- but an unfollowed member is just as opaque to it.
  REQUIRE(has(member_paths_of_type(outer, int_ptr(), ns), ".in.p"));
}

TEST_CASE(
  "member_paths_of_type takes every path a descriptor without an offset leaves "
  "possible",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc s = struct_of({int_ptr(), int_ptr()}, {"p", "q"}, "S");

  // R32: an offset selects one member; no offset selects both.
  const std::vector<std::string> at_q =
    member_paths_at_offset(s, member_offset(s, "q", &ns), int_ptr(), ns);
  REQUIRE(at_q.size() == 1);
  REQUIRE(has(at_q, ".q"));

  const std::vector<std::string> any = member_paths_of_type(s, int_ptr(), ns);
  REQUIRE(any.size() == 2);
  REQUIRE(has(any, ".p"));
  REQUIRE(has(any, ".q"));
}

TEST_CASE(
  "member_paths_of_type reaches into an element of no constant size",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // A member the offset walk cannot measure ends its descent, keeping what it
  // already found. The typed walk consults no size at all, so it keeps going --
  // the one direction in which it is the more precise of the two.
  const type2tc vla =
    array_type2tc(int_ptr(), symbol2tc(get_uint64_type(), "n"), false);
  const type2tc s = struct_of({int_ptr(), vla}, {"p", "v"}, "S");

  const std::vector<std::string> bounded =
    member_paths_at_offset(s, 0, int_ptr(), ns);
  REQUIRE(bounded.size() == 1);
  REQUIRE(has(bounded, ".p"));

  const std::vector<std::string> any = member_paths_of_type(s, int_ptr(), ns);
  REQUIRE(has(any, ".p"));
  REQUIRE(has(any, ".v[]"));

  // It ends the descent rather than skipping the member: every later member is
  // at an offset the walk can no longer place, so continuing would attribute
  // this offset to the wrong field. Only observable with the unmeasurable
  // member somewhere other than last, which C does not allow -- see the
  // last-member argument in type_byte_size.cpp.
  const type2tc mid =
    struct_of({int_ptr(), vla, int_ptr()}, {"p", "v", "q"}, "S4");
  REQUIRE(member_paths_at_offset(mid, 8, int_ptr(), ns).empty());

  // The array arm has its own catch, reached only when the *element* is what
  // cannot be measured. Wrapped in a struct the throw lands on the member loop
  // instead, so the array type has to be passed directly.
  const type2tc vla_arr = array_type2tc(vla, gen_ulong(2), false);
  REQUIRE(member_paths_at_offset(vla_arr, 8, int_ptr(), ns).empty());
  REQUIRE(has(member_paths_of_type(vla_arr, int_ptr(), ns), "[][]"));
}

TEST_CASE(
  "both walks yield the empty path when the type is the target",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // value_sett::offset_paths relies on this to recognise a descriptor that
  // already names the object being dereferenced, which its unrefined lookup
  // covers; returning the empty path would have the caller repeat that lookup.
  REQUIRE(
    member_paths_at_offset(int_ptr(), 0, int_ptr(), ns) ==
    std::vector<std::string>{""});
  REQUIRE(
    member_paths_of_type(int_ptr(), int_ptr(), ns) ==
    std::vector<std::string>{""});
}

namespace
{
struct_typet::componentt component(const std::string &name, const typet &type)
{
  struct_typet::componentt c;
  c.set_name(name);
  c.type() = type;
  return c;
}

symbolt object_of(const typet &type)
{
  symbolt object;
  object.set_type(type);
  return object;
}

// `struct { char c; uint64_t u; }` as a legacy type.
struct_typet char_u64_struct()
{
  struct_typet st;
  st.components().push_back(
    component("c", migrate_type_back(signedbv_type2tc(8))));
  st.components().push_back(
    component("u", migrate_type_back(unsignedbv_type2tc(64))));
  return st;
}
} // namespace

TEST_CASE(
  "object_base_alignment bumps a plain object to the size it admits",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const struct_typet st = char_u64_struct();
  REQUIRE(alignment(st, ns) == 8);

  // The bump #6951 introduced: the address-space model gives every object the
  // largest power-of-two alignment its size admits, capped at max_align_t, so
  // dereferencet::check_alignment() may read an access as aligned from its
  // offset alone.
  REQUIRE(object_base_alignment(object_of(st), gen_ulong(16), ns) == 16);

  // ... capped by the object's size, so a one-byte object stays 1-aligned.
  struct_typet one_byte;
  one_byte.components().push_back(
    component("c", migrate_type_back(signedbv_type2tc(8))));
  REQUIRE(object_base_alignment(object_of(one_byte), gen_ulong(1), ns) == 1);

  // A symbolic size (VLA, dynamic object) admits any access, so assume the cap.
  REQUIRE(
    object_base_alignment(object_of(st), symbol2tc(size_type2(), "n"), ns) ==
    config.ansi_c.max_alignment());
}

TEST_CASE(
  "object_base_alignment leaves a type that declines alignment unbumped",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // #7707: a packed object really can sit at an odd address, so the bump must
  // not apply -- otherwise the deref check reads a laundered pointer into it
  // as aligned and the false negative the issue reports survives.
  struct_typet packed = char_u64_struct();
  packed.set("packed", true);
  REQUIRE(object_base_alignment(object_of(packed), gen_ulong(9), ns) == 1);

  // `#pragma pack(n)` arrives as max_field_alignment; padding.cpp has already
  // capped the members, so alignment() is the honest base and the bump is what
  // has to be suppressed.
  struct_typet pack2;
  typet u32 = migrate_type_back(unsignedbv_type2tc(32));
  u32.set("alignment", from_integer(2, size_type()));
  pack2.components().push_back(component("u", u32));
  pack2.set("max_field_alignment", 2);
  pack2.set("alignment", from_integer(2, size_type()));
  REQUIRE(object_base_alignment(object_of(pack2), gen_ulong(4), ns) == 2);

  // The opt-out is reached through an array's subtype, mirroring alignment().
  const array_typet arr(packed, from_integer(4, size_type()));
  REQUIRE(object_base_alignment(object_of(arr), gen_ulong(36), ns) == 1);

  // #13032: Rust aligns a [u8; 16] to its element, not to its size.
  array_typet bytes(
    migrate_type_back(unsignedbv_type2tc(8)), from_integer(16, size_type()));
  REQUIRE(object_base_alignment(object_of(bytes), gen_ulong(16), ns) == 16);
  bytes.set("#exact_alignment", true);
  REQUIRE(object_base_alignment(object_of(bytes), gen_ulong(16), ns) == 1);

  // An explicit alignas on a packed struct still constrains the base, so the
  // check must consult alignment() rather than assume "packed is unaligned".
  struct_typet overaligned = char_u64_struct();
  overaligned.set("packed", true);
  overaligned.set("alignment", from_integer(8, size_type()));
  REQUIRE(object_base_alignment(object_of(overaligned), gen_ulong(9), ns) == 8);

  // `packed` packs the members only: aligned(n) holds above their alignment.
  overaligned.set("alignment", from_integer(32, size_type()));
  REQUIRE(alignment(overaligned, ns) == 32);
}

TEST_CASE(
  "alignment of an IREP2 type matches its legacy form",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const auto check = [&ns](const type2tc &type, const BigInt &expected) {
    CAPTURE(*type);
    REQUIRE(alignment(type, ns) == expected);
    REQUIRE(alignment(migrate_type_back(type), ns) == expected);
  };

  check(get_bool_type(), 1);
  check(get_int8_type(), 1);
  check(get_int64_type(), 8);
  check(double_type2(), 8);
  check(fixedbv_type2tc(32, 16), 4);
  check(int_ptr(), 8);
  check(get_empty_type(), 1);
  check(complex_type2tc(float_type2()), 4);
  check(array_type2tc(get_int16_type(), gen_ulong(3), false), 2);
  // Only the frontend knows a vector's alignment.
  check(vector_type2tc(get_int32_type(), gen_ulong(4)), 1);

  const std::vector<type2tc> members = {get_int8_type(), get_int32_type()};
  const std::vector<irep_idt> names = {"c", "i"};
  const type2tc s = struct_of(members, names, "S");
  check(s, 4);
  check(union_of(members, names, "U"), 4);
  check(add_type_symbol(ctx, "S", s), 4);
  check(array_type2tc(s, gen_ulong(2), false), 4);
  // Padding has no alignment of its own.
  check(
    struct_of({get_int8_type(), get_uint32_type()}, {"c", "anon_pad#1"}, "P"),
    1);

  check(struct_type2tc(members, names, names, "S", true), 1);
  check(union_type2tc(members, names, names, "U", true), 1);
  for (const bool packed : {false, true})
  {
    check(
      struct_type2tc(
        members, names, names, "S", packed, std::vector<irep_idt>(), 16),
      16);
    check(union_type2tc(members, names, names, "U", packed, 16), 16);
  }
}

TEST_CASE(
  "alignment of an IREP2 scalar follows the target's ABI",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  // i386 aligns these at 4 (#8694).
  const configt::ansi_ct saved = config.ansi_c;
  config.ansi_c.long_long_align = 4;
  config.ansi_c.double_align = 4;
  const BigInt int64 = alignment(get_int64_type(), ns);
  const BigInt dbl = alignment(double_type2(), ns);
  const BigInt int32 = alignment(get_int32_type(), ns);
  const BigInt legacy = alignment(migrate_type_back(get_int64_type()), ns);
  config.ansi_c = saved;

  REQUIRE(int64 == 4);
  REQUIRE(dbl == 4);
  REQUIRE(int32 == 4);
  REQUIRE(legacy == 4);
}

TEST_CASE(
  "an unnamed bit-field raises an IREP2 record's alignment if the target says "
  "so",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const std::vector<irep_idt> names = {"c", "__anon_field_1"};
  const type2tc bits =
    struct_of({get_int8_type(), signedbv_type2tc(20)}, names, "B");
  const type2tc record = struct_of(
    {get_int8_type(), struct_of({get_int32_type()}, {"i"}, "I")}, names, "R");

  const bool saved = config.ansi_c.unnamed_bitfield_aligns;
  config.ansi_c.unnamed_bitfield_aligns = false;
  const BigInt ignored = alignment(bits, ns);
  const BigInt anonymous_struct = alignment(record, ns);
  config.ansi_c.unnamed_bitfield_aligns = true;
  const BigInt counted = alignment(bits, ns);
  config.ansi_c.unnamed_bitfield_aligns = saved;

  REQUIRE(ignored == 1);
  REQUIRE(anonymous_struct == 4);
  REQUIRE(counted == 4);
}

TEST_CASE(
  "object_base_alignment of an IREP2 type matches its legacy form",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const auto check =
    [&ns](const type2tc &type, const expr2tc &size, const BigInt &expected) {
      CAPTURE(*type);
      REQUIRE(object_base_alignment(type, size, ns) == expected);
      REQUIRE(
        object_base_alignment(object_of(migrate_type_back(type)), size, ns) ==
        expected);
    };

  const std::vector<type2tc> members = {get_int8_type(), get_int64_type()};
  const std::vector<irep_idt> names = {"c", "u"};
  const type2tc plain = struct_of(members, names, "S");
  check(plain, gen_ulong(16), 16);
  check(plain, symbol2tc(size_type2(), "n"), config.ansi_c.max_alignment());
  check(union_of(members, names, "U"), gen_ulong(8), 8);
  check(get_int8_type(), gen_ulong(1), 1);
  check(
    array_type2tc(get_uint8_type(), gen_ulong(16), false), gen_ulong(16), 16);

  // A packed record, also inside an array or behind a symbol type.
  const type2tc packed = struct_type2tc(members, names, names, "P", true);
  check(packed, gen_ulong(9), 1);
  check(add_type_symbol(ctx, "P", packed), gen_ulong(9), 1);
  check(array_type2tc(packed, gen_ulong(4), false), gen_ulong(36), 1);
  check(union_type2tc(members, names, names, "U", true), gen_ulong(8), 1);

  // #pragma pack(2): add_padding records the capped alignment.
  check(
    struct_type2tc(
      members,
      names,
      names,
      "S",
      false,
      std::vector<irep_idt>(),
      2,
      irep_idt(),
      false,
      std::vector<irep_idt>(),
      2),
    gen_ulong(10),
    2);
  check(
    union_type2tc(members, names, names, "U", false, 2, 2), gen_ulong(8), 2);
}

TEST_CASE(
  "raise_to_allocated_alignment raises only a type that declines alignment",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  typet plain = char_u64_struct();
  const typet original = plain;
  raise_to_allocated_alignment(plain, migrate_type(plain), ns);
  REQUIRE(plain == original);

  // char + uint64_t without padding are 9 bytes
  typet packed = original;
  packed.set("packed", true);
  raise_to_allocated_alignment(packed, migrate_type(packed), ns);
  REQUIRE(alignment(packed, ns) == 8);

  typet overaligned = original;
  overaligned.set("packed", true);
  overaligned.set("alignment", from_integer(32, size_type()));
  raise_to_allocated_alignment(overaligned, migrate_type(overaligned), ns);
  REQUIRE(alignment(overaligned, ns) == 32);
}

TEST_CASE(
  "is_power_of_two admits only positive powers of two",
  "[core][util][type_byte_size]")
{
  REQUIRE(is_power_of_two(1));
  REQUIRE(is_power_of_two(2));
  REQUIRE(is_power_of_two(8));
  REQUIRE(is_power_of_two(BigInt(1) << 40));

  REQUIRE_FALSE(is_power_of_two(3));
  REQUIRE_FALSE(is_power_of_two(12));

  // check_alignment() gates the base-address arm on this, so a width that is
  // not an alignment must answer false rather than fall through to a mask no
  // address can satisfy. Zero and negatives are widths no access has.
  REQUIRE_FALSE(is_power_of_two(0));
  REQUIRE_FALSE(is_power_of_two(-8));
}

TEST_CASE(
  "a record holding a symbol type is sized against each namespace",
  "[core][util][type_byte_size]")
{
  contextt narrow_ctx;
  namespacet narrow(narrow_ctx);
  const type2tc member = add_type_symbol(narrow_ctx, "T", get_int32_type());

  contextt wide_ctx;
  namespacet wide(wide_ctx);
  add_type_symbol(wide_ctx, "T", get_int64_type());

  const type2tc s = struct_of({member}, {"m"}, "S");
  const type2tc u = union_of({member}, {"m"}, "U");

  // Record sizes are memoized; one reached through ns.follow must not be.
  for (const type2tc &record : {s, u})
  {
    REQUIRE(type_byte_size(record, &narrow) == 4);
    REQUIRE(type_byte_size(record, &wide) == 8);
    REQUIRE(type_byte_size_expr(record, &narrow) == gen_ulong(4));
    REQUIRE(type_byte_size_expr(record, &wide) == gen_ulong(8));
  }
}

TEST_CASE(
  "member_offset_bits answers repeated and out-of-order lookups alike",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc s = struct_of(
    {get_int8_type(), get_int32_type(), get_int64_type(), get_int16_type()},
    {"a", "b", "c", "d"},
    "S");

  for (int round = 0; round < 2; round++)
  {
    REQUIRE(member_offset_bits(s, "c", &ns) == 40);
    REQUIRE(member_offset_bits(s, "a", &ns) == 0);
    REQUIRE(member_offset_bits(s, "d", &ns) == 104);
    REQUIRE(member_offset_bits(s, "b", &ns) == 8);
  }
  // A name that is not a member gives the size of the whole struct.
  REQUIRE(member_offset_bits(s, "missing", &ns) == 120);
}

TEST_CASE(
  "member_offset_bits of a repeated name is its first occurrence",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc s = struct_of(
    {get_int8_type(), get_int32_type(), get_int64_type()},
    {"x", "x", "y"},
    "Dup");

  REQUIRE(member_offset_bits(s, "y", &ns) == 40);
  REQUIRE(member_offset_bits(s, "x", &ns) == 0);
}

TEST_CASE(
  "member_offset_bits follows a symbol-typed member through the namespace",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc inner = add_type_symbol(
    ctx,
    "Inner",
    struct_of({get_int32_type(), get_int32_type()}, {"p", "q"}, "Inner"));
  const type2tc s =
    struct_of({inner, get_int8_type()}, {"in", "tail"}, "Outer");

  REQUIRE(member_offset_bits(s, "tail", &ns) == 64);
  REQUIRE(member_offset_bits(s, "tail", &ns) == 64);
}

TEST_CASE(
  "is_flat_integer_struct accepts whole-byte integers and pointers",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const type2tc flat = struct_of(
    {get_int32_type(), unsignedbv_type2tc(8), int_ptr(), get_int64_type()},
    {"a", "b", "p", "c"},
    "Flat");
  REQUIRE(is_flat_integer_struct(flat, ns));

  const type2tc sym = add_type_symbol(ctx, "Flat", flat);
  REQUIRE(is_flat_integer_struct(sym, ns));

  const type2tc sym_member = struct_of(
    {add_type_symbol(ctx, "Word", get_int32_type()), int_ptr()},
    {"w", "p"},
    "Wrapped");
  REQUIRE(is_flat_integer_struct(sym_member, ns));
}

TEST_CASE(
  "is_flat_integer_struct rejects every other member kind",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  const auto with_member = [](const type2tc &m) {
    return struct_of({get_int32_type(), m}, {"a", "m"}, "S");
  };

  REQUIRE(is_flat_integer_struct(with_member(get_int8_type()), ns));

  // A bit-field member is narrower than a byte or not a whole number of them.
  REQUIRE_FALSE(is_flat_integer_struct(with_member(unsignedbv_type2tc(3)), ns));
  REQUIRE_FALSE(
    is_flat_integer_struct(with_member(unsignedbv_type2tc(12)), ns));
  REQUIRE_FALSE(is_flat_integer_struct(with_member(get_bool_type()), ns));

  REQUIRE_FALSE(is_flat_integer_struct(with_member(float_type2()), ns));
  REQUIRE_FALSE(is_flat_integer_struct(with_member(double_type2()), ns));

  const type2tc arr = array_type2tc(
    get_int32_type(), constant_int2tc(get_uint32_type(), BigInt(4)), false);
  REQUIRE_FALSE(is_flat_integer_struct(with_member(arr), ns));

  const type2tc inner = struct_of({get_int32_type()}, {"x"}, "Inner");
  REQUIRE_FALSE(is_flat_integer_struct(with_member(inner), ns));
  REQUIRE_FALSE(is_flat_integer_struct(
    with_member(union_of({get_int32_type()}, {"x"}, "U")), ns));
}

TEST_CASE(
  "is_flat_integer_struct requires a non-empty struct",
  "[core][util][type_byte_size]")
{
  contextt ctx;
  namespacet ns(ctx);

  REQUIRE_FALSE(is_flat_integer_struct(struct_of({}, {}, "Empty"), ns));
  REQUIRE_FALSE(is_flat_integer_struct(get_int32_type(), ns));
  REQUIRE_FALSE(is_flat_integer_struct(int_ptr(), ns));
  REQUIRE_FALSE(is_flat_integer_struct(
    union_of({get_int32_type(), get_int64_type()}, {"a", "b"}, "U"), ns));
}
