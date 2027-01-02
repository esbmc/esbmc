#include <rust-frontend/rust_mir.h>

#include <irep2/irep2_utils.h>
#include <util/arith/ieee_float.h>
#include <util/arith/mp_arith.h>
#include <util/expr/type_byte_size.h>
#include <util/irep/pad_names.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

#include <rust-frontend/rust_ffi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
[[noreturn]] void invalid(const std::string &message)
{
  throw std::runtime_error("invalid Rust MIR: " + message);
}

template <typename T>
void validate_slice(const rust_slicet<T> &slice)
{
  if (slice.size && !slice.data)
    invalid("null slice");
}

std::string text(const rust_textt &value)
{
  validate_slice(value);
  return value.size ? std::string(value.data, value.size) : std::string();
}

size_t index(size_t value, size_t bound)
{
  if (value >= bound)
    invalid("index out of range");
  return value;
}

std::string
local_id(const std::string &function, size_t local, const std::string &name)
{
  return function + "::" + std::to_string(local) + "@" + name;
}

// An alignment as a usize: one already, or core's `Alignment`, a struct around
// an enum with usize tags.
expr2tc alignment_value(expr2tc align)
{
  while (is_struct_type(align->type))
  {
    const struct_type2t &object = to_struct_type(align->type);
    if (object.members.empty())
      invalid("alignment");
    align = member2tc(object.members[0], align, object.member_names[0]);
  }
  if (align->type != size_type2())
    invalid("alignment");
  return align;
}

// The pointer in a wide pointer; any other value is returned unchanged.
expr2tc thin_pointer(const expr2tc &value)
{
  if (!is_struct_type(value))
    return value;
  return member2tc(to_struct_type(value->type).members[0], value, "data");
}

// Natural alignment in bytes of a lowered type, as alignment() in
// type_byte_size.cpp gives it for the same types.
BigInt alignment_of(const type2tc &type)
{
  BigInt result = 1;
  switch (type->type_id)
  {
  case type2t::array_id:
    return alignment_of(to_array_type(type).subtype);
  case type2t::union_id:
    for (const type2tc &member : to_union_type(type).members)
      result = std::max(result, alignment_of(member));
    return result;
  case type2t::struct_id:
  {
    const struct_type2t &object = to_struct_type(type);
    if (object.packed)
      return result;
    for (size_t i = 0; i < object.members.size(); ++i)
      if (!is_padding_name(object.member_names[i].as_string()))
        result = std::max(result, alignment_of(object.members[i]));
    return result;
  }
  default:
    return is_scalar_type(type) ? access_alignment(type_byte_size(type))
                                : result;
  }
}

// The offset of each field, then the size, as the C frontend pads a struct:
// each field at a multiple of its alignment and the size a multiple of the
// struct's.
std::vector<uint64_t> natural_offsets(const std::vector<type2tc> &fields)
{
  std::vector<uint64_t> offsets;
  uint64_t end = 0;
  uint64_t struct_alignment = 1;
  const auto align_to = [&](uint64_t alignment) {
    end += (alignment - end % alignment) % alignment;
    offsets.push_back(end);
  };
  for (const type2tc &field : fields)
  {
    const uint64_t alignment = alignment_of(field).to_uint64();
    struct_alignment = std::max(struct_alignment, alignment);
    align_to(alignment);
    end += type_byte_size(field).to_uint64();
  }
  align_to(struct_alignment);
  return offsets;
}

// The indices of the fields in the order of their offsets; a zero-sized field
// precedes the one it shares its offset with.
std::vector<size_t> memory_order(
  const std::vector<uint64_t> &offsets,
  const std::vector<type2tc> &fields)
{
  std::vector<size_t> order(fields.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, {}, [&](size_t i) {
    return std::pair(offsets[i], !type_byte_size(fields[i]).is_zero());
  });
  return order;
}

// A struct with its fields at the given offsets, which the size follows.
// type_byte_size() sums member sizes, so a gap is an explicit padding member,
// as in the C frontend; without it an array element or a field sits at an
// offset that the alignment check of a pointer to it rejects (esbmc#12227).
type2tc placed_struct(
  const std::vector<uint64_t> &offsets,
  const std::vector<type2tc> &fields,
  const std::vector<irep_idt> &field_names,
  const std::string &tag,
  bool packed = false)
{
  std::vector<type2tc> members;
  std::vector<irep_idt> names;
  uint64_t end = 0;
  const auto pad_to = [&](uint64_t offset) {
    if (offset < end)
      invalid("overlapping fields");
    if (offset == end)
      return;
    members.push_back(array_type2tc(
      unsignedbv_type2tc(8),
      constant_int2tc(size_type2(), BigInt(offset - end)),
      false));
    names.emplace_back(std::string(pad_prefix) + std::to_string(names.size()));
    end = offset;
  };
  for (const size_t i : memory_order(offsets, fields))
  {
    const uint64_t size = type_byte_size(fields[i]).to_uint64();
    // A zero-sized field of an enum may lie inside another variant's payload.
    if (size || offsets[i] > end)
      pad_to(offsets[i]);
    members.push_back(fields[i]);
    names.push_back(field_names[i]);
    end += size;
  }
  pad_to(offsets.back());
  return struct_type2tc(members, names, names, tag, packed);
}

type2tc padded_struct(
  const std::vector<type2tc> &fields,
  const std::vector<irep_idt> &field_names,
  const std::string &tag)
{
  return placed_struct(natural_offsets(fields), fields, field_names, tag);
}

bool is_signed(rust_typet kind)
{
  switch (kind)
  {
  case rust_typet::i8:
  case rust_typet::i16:
  case rust_typet::i32:
  case rust_typet::i64:
  case rust_typet::i128:
    return true;
  default:
    return false;
  }
}

bool is_aggregate(rust_typet kind)
{
  return kind == rust_typet::tuple || kind == rust_typet::struct_ ||
         kind == rust_typet::union_ || kind == rust_typet::dyn_;
}

// A reference to `[T]` or `dyn Trait` is the place itself: a struct of the
// address and the length or vtable tag.
bool is_unsized(rust_typet kind)
{
  return kind == rust_typet::slice || kind == rust_typet::dyn_ ||
         kind == rust_typet::tail_struct;
}

// rustc permits only comparisons and `as` casts on a char, which act on it as
// on a u32.
bool is_integer(rust_typet kind)
{
  switch (kind)
  {
  case rust_typet::char_:
  case rust_typet::u8:
  case rust_typet::u16:
  case rust_typet::u32:
  case rust_typet::u64:
  case rust_typet::u128:
    return true;
  default:
    return is_signed(kind);
  }
}

bool is_float(rust_typet kind)
{
  return kind == rust_typet::f32 || kind == rust_typet::f64;
}

bool is_scalar(rust_typet kind)
{
  return kind == rust_typet::boolean || is_integer(kind) || is_float(kind);
}

// Rust rounds every float operation to nearest, ties to even, and offers no
// rounding-mode control; only rounding to an integer (floor, ceil, trunc,
// round) names another mode.
expr2tc rounding(ieee_floatt::rounding_modet mode)
{
  return constant_int2tc(get_int32_type(), BigInt(mode));
}

expr2tc float_constant(const type2tc &t, const BigInt &value)
{
  ieee_floatt number{ieee_float_spect(to_floatbv_type(t))};
  number.from_integer(value.is_negative() ? -value : value);
  number.set_sign(value.is_negative());
  return constant_floatbv2tc(number);
}

// A Unicode scalar value, the validity invariant of char.
expr2tc valid_char(const expr2tc &value)
{
  const auto bound = [&](uint64_t v) {
    return constant_int2tc(value->type, BigInt(v));
  };
  return and2tc(
    lessthanequal2tc(value, bound(0x10FFFF)),
    or2tc(
      lessthan2tc(value, bound(0xD800)), greaterthan2tc(value, bound(0xDFFF))));
}

// A NaN's bit pattern: the unsigned integer of a float's width, ignoring the
// sign bit, exceeds the infinity's.
expr2tc nan_pattern(const expr2tc &bits)
{
  const unsigned width = bits->type->get_width();
  const BigInt sign = BigInt::power2(width - 1);
  const BigInt infinity =
    width == 32 ? BigInt(0x7F800000) : BigInt(0x7FF) * BigInt::power2(52);
  return greaterthan2tc(
    bitand2tc(bits->type, bits, constant_int2tc(bits->type, sign - BigInt(1))),
    constant_int2tc(bits->type, infinity));
}

// The leading zero bits of an integer's bit pattern as a u32: w - 1 - i for
// the highest set bit i, w for zero.
expr2tc leading_zeros(const expr2tc &operand, rust_typet kind)
{
  if (!is_integer(kind))
    invalid("leading zeros of a non-integer");
  const unsigned width = operand->type->get_width();
  const expr2tc value =
    is_signed(kind) ? typecast2tc(unsignedbv_type2tc(width), operand) : operand;
  const type2tc u32 = unsignedbv_type2tc(32);
  expr2tc result = constant_int2tc(u32, BigInt(width));
  for (unsigned i = 0; i < width; ++i)
    result = if2tc(
      u32,
      greaterthanequal2tc(
        value, constant_int2tc(value->type, BigInt::power2(i))),
      constant_int2tc(u32, BigInt(width - 1 - i)),
      result);
  return result;
}

// The trailing zero bits of an integer's bit pattern as a u32: the lowest set
// bit i, w for zero.
expr2tc trailing_zeros(const expr2tc &operand, rust_typet kind)
{
  if (!is_integer(kind))
    invalid("trailing zeros of a non-integer");
  const unsigned width = operand->type->get_width();
  const type2tc u32 = unsignedbv_type2tc(32);
  expr2tc result = constant_int2tc(u32, BigInt(width));
  for (unsigned i = width; i-- > 0;)
    result = if2tc(
      u32,
      notequal2tc(
        bitand2tc(
          operand->type,
          operand,
          constant_int2tc(operand->type, BigInt::power2(i))),
        gen_zero(operand->type)),
      constant_int2tc(u32, BigInt(i)),
      result);
  return result;
}

// The set bits of an integer's bit pattern as a u32.
expr2tc population_count(const expr2tc &operand, rust_typet kind)
{
  if (!is_integer(kind))
    invalid("population count of a non-integer");
  const unsigned width = operand->type->get_width();
  const expr2tc value =
    is_signed(kind) ? typecast2tc(unsignedbv_type2tc(width), operand) : operand;
  const type2tc u32 = unsignedbv_type2tc(32);
  expr2tc result = constant_int2tc(u32, BigInt(0));
  for (unsigned i = 0; i < width; ++i)
    result = add2tc(
      u32,
      result,
      if2tc(
        u32,
        notequal2tc(
          bitand2tc(
            value->type,
            value,
            constant_int2tc(value->type, BigInt::power2(i))),
          gen_zero(value->type)),
        constant_int2tc(u32, BigInt(1)),
        constant_int2tc(u32, BigInt(0))));
  return result;
}

// An integer or float becomes a float rounded to nearest, ties to even. A
// float becomes an integer truncated toward zero and saturated: NaN is 0 and
// values beyond the range are MIN or MAX. A raw slice pointer becomes the
// address of its data.
expr2tc cast(const type2tc &to, const expr2tc &from)
{
  if (is_bool_type(from) && is_bool_type(to))
    return from;
  if (is_floatbv_type(to))
    return typecast2tc(to, from, rounding(ieee_floatt::ROUND_TO_EVEN));
  if (is_struct_type(from) && is_struct_type(to))
  {
    // A raw slice pointer as one of another element type, or a dyn pointer as
    // one with other auto traits: same address and length or tag.
    const auto &source = to_struct_type(from->type);
    return constant_struct2tc(
      to,
      std::vector<expr2tc>{
        typecast2tc(
          to_struct_type(to).members[0],
          member2tc(source.members[0], from, "data")),
        member2tc(source.members[1], from, source.member_names[1])});
  }
  if (is_struct_type(from))
    return typecast2tc(
      to, member2tc(to_struct_type(from->type).members.front(), from, "data"));
  if (!is_floatbv_type(from))
    return typecast2tc(to, from);
  const unsigned width = to->get_width();
  const bool sign = is_signedbv_type(to);
  // Powers of two, exact in f32 and f64.
  const BigInt min = sign ? -BigInt::power2(width - 1) : BigInt(0);
  const BigInt limit = BigInt::power2(sign ? width - 1 : width);
  return if2tc(
    to,
    isnan2tc(from),
    gen_zero(to),
    if2tc(
      to,
      lessthanequal2tc(from, float_constant(from->type, min)),
      constant_int2tc(to, min),
      if2tc(
        to,
        greaterthanequal2tc(from, float_constant(from->type, limit)),
        constant_int2tc(to, limit - 1),
        typecast2tc(to, from, rounding(ieee_floatt::ROUND_TO_ZERO)))));
}

// Whether a float truncates to a value of the integer type `to`. NaN and the
// infinities fail the ordered comparisons. The bounds are the open interval
// (MIN - 1, 2^(w-1)) or (-1, 2^w), whose ends are exact floats except
// MIN - 1 of a type wider than the significand; there the closed bound MIN is
// the same set, as the next float below MIN is at least 2 below it.
expr2tc float_fits(const expr2tc &from, const type2tc &to)
{
  const unsigned width = to->get_width();
  const bool sign = is_signedbv_type(to);
  const unsigned significand = to_floatbv_type(from->type).fraction + 1;
  const BigInt min = sign ? -BigInt::power2(width - 1) : BigInt(0);
  const BigInt limit = BigInt::power2(sign ? width - 1 : width);
  const expr2tc below_limit =
    lessthan2tc(from, float_constant(from->type, limit));
  const bool exact = width <= significand || !sign;
  return and2tc(
    below_limit,
    exact ? greaterthan2tc(from, float_constant(from->type, min - BigInt(1)))
          : greaterthanequal2tc(from, float_constant(from->type, min)));
}

// MIR shifts by the amount modulo the width of the left operand; overflow
// checks are separate Assert terminators.
expr2tc
shift(rust_opt op, const expr2tc &value, const expr2tc &amount, bool arithmetic)
{
  const type2tc &t = value->type;
  const type2tc bits = unsignedbv_type2tc(amount->type->get_width());
  const expr2tc masked = typecast2tc(
    t,
    bitand2tc(
      bits,
      typecast2tc(bits, amount),
      constant_int2tc(bits, BigInt(t->get_width() - 1))));
  if (op == rust_opt::shl)
    return shl2tc(t, value, masked);
  if (arithmetic)
    return ashr2tc(t, value, masked);
  return lshr2tc(t, value, masked);
}

// An integer as an unsigned value of the same width.
expr2tc bit_pattern(const expr2tc &operand, rust_typet kind)
{
  if (!is_integer(kind))
    invalid("bit operation on a non-integer");
  return is_signed(kind)
           ? typecast2tc(
               unsignedbv_type2tc(operand->type->get_width()), operand)
           : operand;
}

// The bits of value from position from, as many as mask holds, in place at
// position to.
expr2tc
bit_field(const expr2tc &value, unsigned from, unsigned to, const BigInt &mask)
{
  const type2tc &t = value->type;
  return shl2tc(
    t,
    bitand2tc(
      t,
      lshr2tc(t, value, constant_int2tc(t, BigInt(from))),
      constant_int2tc(t, mask)),
    constant_int2tc(t, BigInt(to)));
}

// An integer with its units of unit bits (a byte or a bit) in reverse order.
expr2tc reverse_units(const expr2tc &operand, rust_typet kind, unsigned unit)
{
  const expr2tc value = bit_pattern(operand, kind);
  const unsigned width = value->type->get_width();
  expr2tc result = constant_int2tc(value->type, BigInt(0));
  for (unsigned i = 0; i < width; i += unit)
    result = bitor2tc(
      value->type,
      result,
      bit_field(value, i, width - unit - i, BigInt::power2(unit) - 1));
  return typecast2tc(operand->type, result);
}

// Rotation by amount modulo the width, which is a power of two; the second
// shift is by width - amount, whose reduction makes amount 0 a no-op.
expr2tc rotate(
  rust_opt op,
  const expr2tc &operand,
  rust_typet kind,
  const expr2tc &amount)
{
  const expr2tc value = bit_pattern(operand, kind);
  const expr2tc complement = sub2tc(
    amount->type,
    constant_int2tc(amount->type, BigInt(value->type->get_width())),
    amount);
  const bool left = op == rust_opt::rotate_left;
  return typecast2tc(
    operand->type,
    bitor2tc(
      value->type,
      shift(left ? rust_opt::shl : rust_opt::shr, value, amount, false),
      shift(left ? rust_opt::shr : rust_opt::shl, value, complement, false)));
}

// Whether `pointer` points into a heap object.
expr2tc in_heap(const expr2tc &pointer)
{
  return index2tc(
    get_bool_type(),
    symbol2tc(
      array_type2tc(get_bool_type(), expr2tc(), true), "c:@__ESBMC_is_dynamic"),
    pointer_object2tc(pointer_type2(), pointer));
}

// Reading memory that was never written is undefined behaviour ("Behavior
// considered undefined", Rust reference). One arbitrary byte of the heap or of
// a `MaybeUninit` stands for all: `uninit` says that it was not written since
// it was made, and `object` and `offset` say where it is.
const char *const uninit_id = "c:@__ESBMC_rust_uninit";
const char *const tracked_object_id = "c:@__ESBMC_rust_tracked_object";
const char *const tracked_offset_id = "c:@__ESBMC_rust_tracked_offset";
// The tracked byte is in this object between a call and the entry of the
// callee, or a return and the assignment of the result, if it is passed by
// value: arguments one after the other, or the result, at offset 0.
const char *const passed_id = "c:@__ESBMC_rust_passed";

// The size of the floats that the current memcpy or memmove copies, else 0.
expr2tc copied_float_size()
{
  return symbol2tc(size_type2(), "c:@__ESBMC_rust_copied_float_size");
}

expr2tc uninit()
{
  return symbol2tc(get_bool_type(), uninit_id);
}

expr2tc tracked_offset()
{
  return symbol2tc(size_type2(), tracked_offset_id);
}

expr2tc offset_of(const expr2tc &pointer)
{
  return typecast2tc(
    size_type2(), pointer_offset2tc(signed_size_type2(), pointer));
}

// The distance of the tracked byte from `pointer`, if both are in one object.
expr2tc tracked_distance(const expr2tc &pointer)
{
  return sub2tc(size_type2(), tracked_offset(), offset_of(pointer));
}

// Whether the tracked byte is uninitialised and one of the `size` bytes at
// `pointer`.
expr2tc tracked_within(const expr2tc &pointer, const expr2tc &size)
{
  const expr2tc same_object = equality2tc(
    symbol2tc(pointer_type2(), tracked_object_id),
    pointer_object2tc(pointer_type2(), pointer));
  return and2tc(
    uninit(),
    and2tc(same_object, lessthan2tc(tracked_distance(pointer), size)));
}

// Nothing may write an immutable variable that a closure captured by value
// while the closure runs ("Behavior considered undefined": mutating immutable
// bytes), wherever its environment is. The bytes of one arbitrary such variable
// of the running closures stand for all; with a size of 0, no variable does.
const char *const frozen_id = "c:@__ESBMC_rust_frozen";
const char *const frozen_size_id = "c:@__ESBMC_rust_frozen_size";

expr2tc frozen_size()
{
  return symbol2tc(size_type2(), frozen_size_id);
}

// What holds_data() asks of a byte.
enum class data_uset
{
  // A read needs it to be initialised.
  read,
  // A write of the value counts as writing it.
  write,
  // The value has it, so it is no padding.
  value
};

// The state of valid_value()'s walk through a value.
struct validity_walkt
{
  // An arbitrary number, whose bits from `used` on choose array elements.
  expr2tc index;
  unsigned used = 0;
  // Inside a `MaybeDangling`.
  bool may_dangle = false;
  // Inside the pointer of a `Box`.
  bool owner = false;
  // Behind a raw pointer, of which only the vtable must be valid.
  bool raw = false;
};

// What running a function gives, as an expression: its result, if `returns`
// holds, that is, if it does not panic.
struct outcomet
{
  expr2tc returns;
  expr2tc result;
};

// The values of the locals of a function that is evaluated to an expression, by
// the names of their symbols.
using valuest = std::map<irep_idt, expr2tc>;

// type indexes rust_mirt::types.
struct localt
{
  size_t type;
  expr2tc symbol;
  // Its reads and writes by name are followed: a pointer to it may exist, or it
  // may hold uninitialised data.
  bool followed;
};

class convertert
{
public:
  convertert(const rust_mirt &input, const std::string &file, contextt &symbols)
    : mir(input), source(file), context(symbols)
  {
  }

  void convert();

private:
  const rust_mirt &mir;
  const std::string &source;
  contextt &context;
  std::vector<std::string> ids;
  std::vector<type2tc> signatures;
  std::string function_id;
  std::vector<type2tc> types;
  // Whether a value of each type may hold uninitialised bytes that are not
  // padding: whether a `MaybeUninit` or a union is in it.
  std::vector<bool> maybe_uninit;
  // The recursive types: those a pointer or slice entry precedes.
  std::set<size_t> recursive;
  // The declared indices of a struct's fields in memory order, by its tag.
  std::map<std::string, std::vector<size_t>> field_order;
  std::vector<localt> locals;
  size_t block_count = 0;
  // The block being lowered and, for each loop head with several back edges,
  // the blocks that jump back to it: see find_latches.
  size_t block = 0;
  // The blocks that the evaluation of contract clauses may still visit.
  size_t clause_budget = 0;
  // The line of the current function's contract, if it has one that is used.
  std::optional<size_t> contract_line;
  std::map<size_t, std::set<size_t>> latches;
  // Some statement compares pointers for identity.
  bool identity = false;
  // Some statement casts a fn pointer to a raw pointer or an address.
  bool fn_to_pointer = false;
  // Some statement offsets a pointer without staying inside its object.
  bool wrapping_offset = false;
  // The crate has `unsafe` code and may allocate memory without writing it, or
  // make an uninitialised `MaybeUninit` or a union with a field that is smaller
  // than it or has padding.
  bool track_uninit = false;
  // Whether a write of each type leaves padding that the crate's `unsafe` code
  // may read, through a union field or a pointer cast.
  std::vector<bool> leaves_padding;
  // Some function has places that nothing may write while it runs.
  bool track_frozen = false;
  // Whether each such place of the current function was chosen as the one that
  // stands for all.
  std::vector<expr2tc> chosen;
  // The factor by which allocations are enlarged, see heap_size().
  BigInt heap_scale = 1;
  // The least alignment of an allocation, see find_heap_scale().
  BigInt heap_align = 1;
  // The functions whose address is taken, each with its fn pointer type.
  std::set<std::pair<size_t, size_t>> addressed;
  // Some union has a float field.
  bool float_union = false;
  std::vector<expr2tc> body;

  type2tc type(rust_typet kind) const;
  void declare_types();
  type2tc struct_type(
    const rust_type_infot &info,
    std::vector<type2tc> fields,
    std::vector<irep_idt> field_names);
  expr2tc field(const expr2tc &value, size_t type, size_t number) const;
  expr2tc
  padded_value(const type2tc &type, const std::vector<expr2tc> &fields) const;
  type2tc declare_pointer(size_t pointee);
  typet object_type(size_t type) const;
  void declare_recursive_types();
  irep_idt type_id(size_t type) const;
  type2tc subtype(size_t type) const;
  type2tc pointer_to(size_t type) const;
  type2tc pointee_of(const type2tc &pointer) const;
  size_t type_index(size_t value) const;
  rust_typet kind(size_t type) const;
  std::pair<expr2tc, size_t> place(const rust_operandt &value) const;
  expr2tc subslice(
    const expr2tc &base,
    size_t type,
    const rust_projectiont &element) const;
  expr2tc aggregate(
    const rust_statementt &value,
    size_t type,
    const expr2tc &tag = expr2tc()) const;
  expr2tc slice_pointer(const rust_statementt &value, size_t type) const;
  expr2tc variant(const rust_statementt &value, size_t type) const;
  std::pair<expr2tc, size_t> niche_tag(const expr2tc &value, size_t type) const;
  expr2tc niche_value(
    size_t type,
    size_t depth,
    const rust_type_infot &tagged,
    size_t v) const;
  expr2tc
  discriminant(const expr2tc &value, size_t type, const type2tc &result) const;
  expr2tc repeat(const rust_statementt &value, size_t type) const;
  void bytes_of(const expr2tc &value, std::vector<expr2tc> &bytes) const;
  expr2tc from_bytes(
    size_t type,
    const std::vector<expr2tc> &bytes,
    size_t &next) const;
  expr2tc transmute(const rust_statementt &value, size_t type) const;
  expr2tc maybe_uninit_array(const rust_statementt &value, size_t type) const;
  expr2tc enum_bits(const rust_statementt &value) const;
  expr2tc compare(const rust_statementt &value, size_t type) const;
  expr2tc constant(rust_typet kind, uint64_t value, uint64_t high = 0) const;
  std::pair<expr2tc, rust_typet> operand(const rust_operandt &value) const;
  expr2tc unsize(const rust_statementt &value, size_t type) const;
  expr2tc unsize_tail_struct(const rust_statementt &value, size_t type) const;
  expr2tc dyn_upcast(const rust_statementt &value, size_t type) const;
  void declare_tail_struct(const rust_type_infot &info, size_t i);
  type2tc with_tail(size_t type, uint64_t align) const;
  uint64_t tail_offset(size_t type, uint64_t align) const;
  expr2tc
  tail_metadata(size_t from, size_t to, const rust_operandt &value) const;
  expr2tc
  tail_struct_field(const expr2tc &base, size_t type, size_t field) const;
  size_t tail(size_t type) const;
  rust_typet tail_kind(size_t type) const;
  expr2tc tail_start(size_t type, const expr2tc &metadata) const;
  bool is_tail_fixed(size_t type, uint64_t align) const;
  expr2tc length(const rust_operandt &value) const;
  expr2tc function_address(size_t function, size_t type) const;
  std::pair<expr2tc, rust_typet>
  float_intrinsic(const rust_statementt &value) const;
  std::pair<expr2tc, rust_typet>
  expression(const rust_statementt &value, size_t destination) const;
  locationt location(size_t line) const;
  void branch(size_t destination, const expr2tc &guard, size_t line);
  void statement(const rust_statementt &object);
  void lower_statement(const rust_statementt &object);
  expr2tc
  clamp_or_select(const rust_statementt &object, const expr2tc &value) const;
  void terminator(const rust_terminatort &object);
  void call(const rust_terminatort &object);
  void loop_invariant(const rust_terminatort &object);
  expr2tc evaluate(const expr2tc &value, const valuest &values) const;
  expr2tc evaluate(const rust_statementt &object, valuest &values) const;
  outcomet evaluate(size_t which, const std::vector<expr2tc> &args);
  outcomet evaluate_block(const rust_functiont &input, size_t b, valuest);
  outcomet evaluate_switch(
    const rust_functiont &input,
    const rust_terminatort &object,
    const valuest &values);
  void check_contract_function(size_t which, size_t line) const;
  std::vector<rust_terminatort> contract_clauses(size_t which) const;
  expr2tc clause_condition(
    const rust_terminatort &clause,
    const valuest &values,
    const expr2tc &result);
  void contract(size_t which);
  void slice_equality(const rust_terminatort &object);
  void zero_fill(const rust_operandt &object, size_t line);
  void slice_index_failure(const rust_terminatort &object);
  void declare(const rust_functiont &input);
  void function(size_t which);
  void end_loops(
    const rust_functiont &input,
    std::map<size_t, std::set<size_t>> &pending);
  void add_function_symbol(
    const std::string &id,
    const type2tc &type,
    const expr2tc &value);
  std::vector<expr2tc> add_symex_globals();
  expr2tc malloc_function();
  expr2tc allocation_function(const std::string &name);
  expr2tc library_function(const std::string &name, const type2tc &type);
  expr2tc memset_function();
  expr2tc copy_function(bool overlapping);
  expr2tc
  declare_local(const std::string &id, const type2tc &type, bool is_parameter);
  void read_range_ends(
    const expr2tc &data,
    const expr2tc &len,
    const locationt &loc);
  void copy_loop(
    expr2tc target,
    expr2tc source,
    const expr2tc &count,
    const expr2tc &index,
    const std::string &label,
    bool overlapping,
    const locationt &loc);
  void unmodelled(const rust_statementt &object, const char *what);
  void require_in_bounds(
    const expr2tc &when,
    const expr2tc &a,
    const expr2tc &b,
    const locationt &loc);
  void check_offset_bounds(
    bool in_bounds,
    const expr2tc &start,
    const expr2tc &result,
    const expr2tc &count,
    const locationt &loc);
  void distance_precondition(const rust_statementt &object);
  void storage(const rust_statementt &object);
  void mark_read_only(
    typet &type,
    const rust_slicet<rust_localt> &all,
    const rust_localt &local) const;
  void box_new(const rust_terminatort &object);
  void allocation(const rust_terminatort &object);
  void find_heap_scale();
  expr2tc heap_size(const expr2tc &size) const;
  expr2tc object_entry(const std::string &id, const expr2tc &pointer) const;
  expr2tc allocated_alignment(const expr2tc &pointer) const;
  expr2tc allocated_size(const expr2tc &pointer) const;
  expr2tc allocation_start(const expr2tc &pointer, const expr2tc &size) const;
  expr2tc extent(const expr2tc &pointer) const;
  expr2tc within_extent(const expr2tc &pointer) const;
  void record_extent(
    const expr2tc &pointer,
    const expr2tc &size,
    const locationt &loc);
  void scan_unions();
  bool has_padding(size_t type) const;
  std::set<size_t> parts(size_t type, bool pointees) const;
  // The two pointees of a pointer cast, or nothing for one that is an address.
  using castt = std::pair<std::optional<size_t>, std::optional<size_t>>;
  size_t content(size_t type) const;
  std::set<size_t> exposed_by(const castt &cast) const;
  void find_exposed_padding(const std::set<castt> &casts);
  std::optional<size_t> pointee(const rust_operandt &pointer) const;
  void scan_statements();
  expr2tc into_function(const expr2tc &pointer) const;
  expr2tc address(const expr2tc &pointer) const;
  expr2tc cast_address(const expr2tc &from, const expr2tc &value) const;
  expr2tc same_address(const rust_statementt &value) const;
  void pointer_to_fn(const rust_statementt &object);
  void record_layout(
    const expr2tc &pointer,
    const expr2tc &size,
    const expr2tc &align,
    const locationt &loc);
  expr2tc dangling(const expr2tc &align, const type2tc &pointer);
  void deallocation(const rust_terminatort &object);
  expr2tc assertion(
    const expr2tc &condition,
    const std::string &message,
    locationt loc);
  void check_layout(
    const expr2tc &pointer,
    const expr2tc &size,
    const expr2tc &align,
    const locationt &loc);
  void write_bytes(const rust_statementt &object);
  void compare_bytes(const rust_statementt &object);
  void float_bits(const rust_statementt &object);
  void store(const expr2tc &dst, const expr2tc &value, const locationt &loc);
  void float_enclosure(const rust_statementt &object);
  void unaligned_access(const rust_statementt &object);
  void check_aligned(
    const expr2tc &pointer,
    size_t align,
    const char *message,
    const locationt &loc);
  void copy_checked(const rust_statementt &object, bool overlapping);
  void union_aggregate(
    const rust_statementt &object,
    const expr2tc &dst,
    size_t type);
  void swap_nonoverlapping(const rust_statementt &object, bool overlap_ok);
  void valid_range(const rust_statementt &object);
  void initialised_slice(const rust_statementt &object);
  void has_tag(const rust_statementt &object);
  bool is_single_variant(const rust_type_infot &info) const;
  expr2tc has_variant(const expr2tc &value, size_t type, size_t variant) const;
  expr2tc valid_tag(const expr2tc &value, size_t type) const;
  void check_payload(const rust_operandt &value, const locationt &loc);
  expr2tc valid_enum(
    const expr2tc &value,
    size_t type,
    const validity_walkt &walk) const;
  expr2tc valid_array(
    const expr2tc &value,
    size_t type,
    const validity_walkt &walk) const;
  expr2tc valid_reference(
    const expr2tc &value,
    size_t type,
    const validity_walkt &walk) const;
  expr2tc valid_pointee(
    const expr2tc &value,
    size_t type,
    const validity_walkt &walk) const;
  expr2tc valid_pointee_of(
    const expr2tc &value,
    size_t pointee,
    bool slice,
    const validity_walkt &walk) const;
  expr2tc valid_fields(
    const expr2tc &value,
    size_t type,
    const validity_walkt &walk) const;
  expr2tc valid_value(
    const expr2tc &value,
    size_t type,
    const validity_walkt &walk) const;
  void check_validity(const rust_statementt &object);
  void track(
    const expr2tc &when,
    const expr2tc &pointer,
    const expr2tc &offset,
    const locationt &loc);
  void initialise(const expr2tc &where, const locationt &loc);
  expr2tc union_data(size_t type, const expr2tc &offset) const;
  std::pair<expr2tc, BigInt> tag_data(size_t type, const expr2tc &offset) const;
  expr2tc enum_data(
    size_t type,
    const expr2tc &offset,
    data_uset use,
    const expr2tc &value) const;
  expr2tc holds_data(
    size_t type,
    const expr2tc &offset,
    data_uset use,
    const expr2tc &value = expr2tc()) const;
  expr2tc tracked_data(const rust_operandt &object, data_uset use) const;
  expr2tc
  tracked_data(const expr2tc &pointer, size_t type, data_uset use) const;
  expr2tc arbitrary(const type2tc &type, const locationt &loc);
  void allocate_tracked(
    const expr2tc &pointer,
    const expr2tc &start,
    const locationt &loc);
  void deinitialise(
    const rust_operandt &object,
    const locationt &loc,
    const BigInt &start = 0);
  void deinitialise(
    const expr2tc &pointer,
    const expr2tc &offset,
    const expr2tc &where,
    const locationt &loc);
  void deinitialise_padding(
    const expr2tc &pointer,
    const expr2tc &value,
    size_t type,
    const locationt &loc);
  void copy_tracked(
    const expr2tc &source,
    const expr2tc &target,
    const expr2tc &size,
    const locationt &loc,
    bool moves = false);
  void copy_value(
    const rust_operandt &source,
    const expr2tc &target,
    size_t type,
    const locationt &loc);
  void copy_values(const rust_statementt &object);
  void find_maybe_uninit();
  std::vector<bool> followed_locals(const rust_functiont &input) const;
  expr2tc followed_address(const expr2tc &value, bool followed) const;
  expr2tc followed_address(const rust_operandt &object) const;
  expr2tc size_of(size_t type) const;
  expr2tc passed(const expr2tc &offset) const;
  void pass_arguments(const rust_terminatort &object);
  void pass_result(const locationt &loc);
  void receive_result(const rust_terminatort &object);
  void receive_parameters(const rust_functiont &input);
  void swap_tracked(
    const expr2tc &x,
    const expr2tc &y,
    const expr2tc &size,
    const locationt &loc);
  void check_initialised(const expr2tc &where, const locationt &loc);
  void check_initialised(const rust_operandt &object, size_t line);
  void check_initialised(const rust_statementt &object);
  void check_initialised(const rust_terminatort &object);
  void check_element(const expr2tc &element, const locationt &loc);
  void written(const rust_operandt &dst, size_t line);
  void freeze(const rust_functiont &input);
  void unfreeze(const locationt &loc);
  void check_frozen(
    const expr2tc &pointer,
    const expr2tc &size,
    const locationt &loc);
  void check_frozen(const rust_operandt &dst, size_t line);
  void distinct_indices(const rust_statementt &object);
  void nul_terminated(const rust_statementt &object);
  void memrchr(const rust_statementt &object);
  void count_chars(const rust_statementt &object);
  void rc_raw(const rust_statementt &object);
  void rc_strong(const rust_statementt &object);
  void box_raw(const rust_statementt &object);
  void vec_raw(const rust_statementt &object);
  void unchecked_precondition(const rust_statementt &object);
  void fill(
    const expr2tc &pointer,
    const expr2tc &pattern,
    const expr2tc &count,
    const expr2tc &index,
    size_t label,
    size_t line);
};

type2tc convertert::type(rust_typet kind) const
{
  switch (kind)
  {
  case rust_typet::boolean:
    // `unsafe` code can write a bool's byte, of which IREP2's bool keeps a bit.
    return mir.is_unsafe ? get_uint8_type() : get_bool_type();
  case rust_typet::unit:
    return struct_type2tc(
      std::vector<type2tc>(),
      std::vector<irep_idt>(),
      std::vector<irep_idt>(),
      "tag-()");
  case rust_typet::u8:
    return unsignedbv_type2tc(8);
  case rust_typet::u16:
    return unsignedbv_type2tc(16);
  case rust_typet::u32:
  case rust_typet::char_:
    return unsignedbv_type2tc(32);
  case rust_typet::u64:
    return unsignedbv_type2tc(64);
  case rust_typet::u128:
    return unsignedbv_type2tc(128);
  case rust_typet::i8:
    return signedbv_type2tc(8);
  case rust_typet::i16:
    return signedbv_type2tc(16);
  case rust_typet::i32:
    return signedbv_type2tc(32);
  case rust_typet::i64:
    return signedbv_type2tc(64);
  case rust_typet::i128:
    return signedbv_type2tc(128);
  case rust_typet::f32:
    return ieee_float_spect::single_precision().get_type();
  case rust_typet::f64:
    return ieee_float_spect::double_precision().get_type();
  case rust_typet::reference:
  case rust_typet::tuple:
  case rust_typet::struct_:
  case rust_typet::array:
  case rust_typet::opaque:
    return pointer_type2tc(get_empty_type());
  case rust_typet::enum_:
  case rust_typet::union_:
  case rust_typet::slice:
  case rust_typet::fn_pointer:
  case rust_typet::dyn_:
  case rust_typet::tail_struct:
    break;
  }
  invalid("unknown scalar type");
}

// The slice or `dyn` the unsized type `type` ends in.
size_t convertert::tail(size_t type) const
{
  while (kind(type) == rust_typet::tail_struct)
  {
    const auto &fields = mir.types.data[type].fields;
    validate_slice(fields);
    if (!fields.size)
      invalid("malformed struct with an unsized tail");
    type = index(fields.data[fields.size - 1], type);
  }
  return type;
}

rust_typet convertert::tail_kind(size_t type) const
{
  return kind(tail(type));
}

// A struct ending in a slice or a `dyn` is, like the tail itself, the address
// of the object, whose sized fields are read as the struct `data` points to,
// and the metadata from tail_metadata().
void convertert::declare_tail_struct(const rust_type_infot &info, size_t i)
{
  validate_slice(info.fields);
  validate_slice(info.field_names);
  if (!is_unsized(tail_kind(i)))
    invalid("malformed struct with an unsized tail");
  if (info.fields.size != info.field_names.size)
    invalid("field name count mismatch");
  std::vector<type2tc> members;
  std::vector<irep_idt> names;
  for (size_t j = 0; j + 1 < info.fields.size; ++j)
  {
    members.push_back(types[index(info.fields.data[j], i)]);
    names.push_back(text(info.field_names.data[j]));
  }
  const std::string tag = "tag-" + text(info.name);
  const std::vector<irep_idt> wide{
    "data", tail_kind(i) == rust_typet::dyn_ ? "vtable" : "len"};
  types.push_back(struct_type2tc(
    std::vector<type2tc>{
      pointer_type2tc(padded_struct(members, names, tag + "::sized")),
      size_type2()},
    wide,
    wide,
    tag));
}

irep_idt convertert::type_id(size_t type) const
{
  const auto name = text(mir.types.data[type].name);
  return "tag-" + (name.empty() ? "#" + std::to_string(type) : name);
}

// A recursive type is finite only if a pointer names its pointee, as in the C
// frontend's `struct node *`.
type2tc convertert::subtype(size_t type) const
{
  return recursive.count(type) ? symbol_type2tc(type_id(type)) : types[type];
}

type2tc convertert::pointer_to(size_t type) const
{
  return pointer_type2tc(subtype(type));
}

// Every entry that points ahead to a type precedes every entry that points back
// to it, so all pointers to one type agree.
type2tc convertert::declare_pointer(size_t pointee)
{
  if (index(pointee, mir.types.size) >= types.size())
    recursive.insert(pointee);
  return pointer_to(pointee);
}

type2tc convertert::pointee_of(const type2tc &pointer) const
{
  return namespacet(context).follow(to_pointer_type(pointer).subtype);
}

void convertert::declare_recursive_types()
{
  for (const size_t i : recursive)
  {
    symbolt symbol;
    symbol.id = type_id(i);
    symbol.name = symbol.id;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.is_type = true;
    symbol.set_type(types[i]);
    if (context.move(symbol))
      invalid("duplicate type symbol");
  }
}

// Whether a value of the type holds a bool, whose other bits are lost.
bool holds_bool(const type2tc &type)
{
  if (is_array_type(type))
    return holds_bool(to_array_type(type).subtype);
  return is_bool_type(type) ||
         (is_structure_type(type) &&
          std::ranges::any_of(struct_union_members(type), holds_bool));
}

// The payloads of an enum's variants that hold data overlap: those of several
// become the members of a union, the enum's last member `payload`. A read of
// the enum from bytes goes through the union's first member of its size, so
// bytes come before a bool.
void overlap_payloads(
  const std::string &tag,
  std::vector<type2tc> &fields,
  std::vector<irep_idt> &names,
  std::vector<uint64_t> &offsets)
{
  std::vector<type2tc> payloads;
  std::vector<irep_idt> payload_names;
  std::vector<type2tc> others;
  std::vector<irep_idt> other_names;
  uint64_t start = 0;
  for (size_t i = 0; i < fields.size(); ++i)
  {
    const bool payload = i && type_byte_size(fields[i]) != 0;
    (payload ? payloads : others).push_back(fields[i]);
    (payload ? payload_names : other_names).push_back(names[i]);
    start = std::max(start, payload * offsets[i]);
  }
  if (payloads.size() < 2)
    return;
  const uint64_t size = offsets.back();
  if (std::ranges::any_of(payloads, holds_bool))
  {
    payloads.insert(
      payloads.begin(),
      array_type2tc(
        get_uint8_type(),
        constant_int2tc(size_type2(), BigInt(size - start)),
        false));
    payload_names.emplace(payload_names.begin(), "#bytes");
  }
  offsets.assign(others.size(), 0);
  offsets.insert(offsets.end(), {start, size});
  others.push_back(
    union_type2tc(payloads, payload_names, payload_names, tag + "::payload"));
  other_names.emplace_back("payload");
  fields = others;
  names = other_names;
}

// The union overlap_payloads() put in an enum's type.
const type2tc &overlap_type(const type2tc &type)
{
  const auto number = struct_union_get_component_number(type, "payload");
  if (!number)
    invalid("unknown field");
  return to_struct_type(type).members[*number];
}

// The type of an object, with the alignment that `repr(align)` raises above the
// natural one of its lowered fields. Rust promises no more than that, whatever
// the object's size.
typet convertert::object_type(size_t type) const
{
  typet result = migrate_type_back(types[type]);
  result.set("#exact_alignment", true);
  const uint64_t align = mir.types.data[type].align;
  if (BigInt(align) > alignment_of(types[type]))
    result.set("alignment", constant_exprt(align, size_type()));
  return result;
}

// A tuple, struct or enum with its fields at rustc's offsets, which need not
// follow the declaration order, or at their natural ones if the driver gives
// none.
type2tc convertert::struct_type(
  const rust_type_infot &info,
  std::vector<type2tc> fields,
  std::vector<irep_idt> field_names)
{
  const std::string tag = "tag-" + text(info.name);
  validate_slice(info.offsets);
  validate_slice(info.niche_values);
  validate_slice(info.absent);
  validate_slice(info.uninhabited);
  validate_slice(info.niche_path);
  if (info.fields.size > 1)
    index(info.untagged + 1, fields.size());
  std::vector<uint64_t> offsets = natural_offsets(fields);
  if (info.offsets.size)
  {
    if (info.offsets.size != fields.size())
      invalid("field offset count mismatch");
    offsets.assign(info.offsets.data, info.offsets.data + info.offsets.size);
    offsets.push_back(info.length);
    if (info.kind == rust_typet::enum_)
      overlap_payloads(tag, fields, field_names, offsets);
  }
  if (info.niche_path.size)
  {
    if (info.niche_values.size != info.discriminants.size)
      invalid("malformed niche");
    fields.erase(fields.begin());
    field_names.erase(field_names.begin());
    if (info.offsets.size)
      offsets.erase(offsets.begin());
    else
      offsets = natural_offsets(fields);
  }
  field_order[tag] = memory_order(offsets, fields);
  // Only `repr(packed)` aligns a struct of rustc's layout less than its fields.
  const bool packed = info.offsets.size && info.align &&
                      std::ranges::any_of(fields, [&](const type2tc &f) {
                        return alignment_of(f) > info.align;
                      });
  return placed_struct(offsets, fields, field_names, tag, packed);
}

// A field of an aggregate; the payload of a variant may be in the enum's union.
// Nil if `value` is.
expr2tc
convertert::field(const expr2tc &value, size_t type, size_t number) const
{
  if (!value)
    return value;
  const auto &info = mir.types.data[type];
  const type2tc &result = types[info.fields.data[number]];
  const irep_idt name = text(info.field_names.data[number]);
  if (struct_union_get_component_number(types[type], name))
    return member2tc(result, value, name);
  return member2tc(
    result, member2tc(overlap_type(types[type]), value, "payload"), name);
}

// A value of a struct type from struct_type(), given the fields' values in
// declaration order; an enum's `payload` comes last.
expr2tc convertert::padded_value(
  const type2tc &type,
  const std::vector<expr2tc> &fields) const
{
  const struct_type2t &object = to_struct_type(type);
  const auto order = field_order.find(object.name.as_string());
  std::vector<expr2tc> members;
  size_t next = 0;
  for (size_t i = 0; i < object.members.size(); ++i)
  {
    if (is_padding_name(object.member_names[i].as_string()))
      members.push_back(gen_zero(object.members[i]));
    else if (next < fields.size())
    {
      members.push_back(
        fields[order == field_order.end() ? next : order->second[next]]);
      ++next;
    }
  }
  if (next != fields.size())
    invalid("struct value does not match the type");
  return constant_struct2tc(type, members);
}

// Rust tuples, structs and enums become IREP2 structs; tuple fields are named
// by position. An enum holds its tag, unless a payload does, and the variants'
// payloads, which overlap only if the driver gives rustc's layout; Rust reads a
// payload only after matching its discriminant.
void convertert::declare_types()
{
  validate_slice(mir.types);
  for (size_t i = 0; i < mir.types.size; ++i)
  {
    const auto &info = mir.types.data[i];
    switch (info.kind)
    {
    // `[T]` is unsized: a reference to it is the address of its first element
    // and its length, and the slice place shares that representation.
    case rust_typet::slice:
    {
      const std::vector<irep_idt> names{"data", "len"};
      types.push_back(struct_type2tc(
        std::vector<type2tc>{declare_pointer(info.pointee), size_type2()},
        names,
        names,
        "tag-" + text(info.name)));
      continue;
    }
    // A struct ending in `[T]` or `dyn` is unsized like its tail: a reference
    // to it and the place share one value, a pointer and metadata.
    case rust_typet::tail_struct:
      declare_tail_struct(info, i);
      continue;
    case rust_typet::reference:
    {
      const size_t pointee = index(info.pointee, mir.types.size);
      types.push_back(
        is_unsized(kind(pointee)) ? types[index(pointee, i)]
                                  : declare_pointer(pointee));
      continue;
    }
    // Calls through the pointer bind no parameter names, so they are empty.
    case rust_typet::fn_pointer:
    {
      validate_slice(info.fields);
      std::vector<type2tc> parameters;
      for (size_t j = 0; j < info.fields.size; ++j)
        parameters.push_back(types[index(info.fields.data[j], i)]);
      const size_t result = index(info.pointee, i);
      types.push_back(pointer_type2tc(code_type2tc(
        parameters,
        kind(result) == rust_typet::unit ? get_empty_type() : types[result],
        std::vector<irep_idt>(parameters.size()),
        false)));
      continue;
    }
    case rust_typet::array:
      types.push_back(array_type2tc(
        types[index(info.pointee, i)],
        constant_int2tc(size_type2(), BigInt(info.length)),
        false));
      continue;
    default:
      break;
    }
    const bool enumeration = info.kind == rust_typet::enum_;
    if (!is_aggregate(info.kind) && !enumeration)
    {
      types.push_back(type(info.kind));
      continue;
    }
    validate_slice(info.fields);
    validate_slice(info.field_names);
    validate_slice(info.discriminants);
    if (info.fields.size != info.field_names.size)
      invalid("field name count mismatch");
    if (
      enumeration &&
      (info.fields.size < 1 ||
       info.discriminants.size != 2 * (info.fields.size - 1) ||
       (kind(index(info.fields.data[0], i)) != rust_typet::unit &&
        !is_integer(kind(info.fields.data[0])))))
      invalid("malformed enum");
    std::vector<type2tc> members;
    std::vector<irep_idt> names;
    for (size_t j = 0; j < info.fields.size; ++j)
    {
      members.push_back(types[index(info.fields.data[j], i)]);
      names.push_back(text(info.field_names.data[j]));
    }
    types.push_back(
      info.kind == rust_typet::union_
        ? type2tc(
            union_type2tc(members, names, names, "tag-" + text(info.name)))
        : struct_type(info, members, names));
  }
  declare_recursive_types();
}

size_t convertert::type_index(size_t value) const
{
  return index(value, types.size());
}

rust_typet convertert::kind(size_t type) const
{
  return mir.types.data[type].kind;
}

// Whether only the variant `untagged` of the enum has values, so that it has
// no tag.
bool convertert::is_single_variant(const rust_type_infot &info) const
{
  return info.discriminants.size &&
         kind(info.fields.data[0]) == rust_typet::unit;
}

// The driver reads and writes a fieldless enum's discriminant (an
// `Alignment`) as field 0 of the enum.
bool has_field(const rust_type_infot &info, bool downcast, uint32_t field)
{
  if (downcast)
    return info.kind == rust_typet::enum_;
  return is_aggregate(info.kind) || info.kind == rust_typet::tail_struct ||
         (info.kind == rust_typet::enum_ && field == 0);
}

// Applies the projection of a local operand: a dereference, a field or an
// array or slice element. rustc asserts that a dynamic index is in bounds
// before the access, and checks a slice's length before a slice pattern reads
// a constant index.
std::pair<expr2tc, size_t> convertert::place(const rust_operandt &value) const
{
  if (value.is_local != 1)
    invalid("place must be a local");
  const auto &local = locals[index(value.value, locals.size())];
  validate_slice(value.projection);
  expr2tc result = local.symbol;
  size_t type = local.type;
  for (size_t i = 0; i < value.projection.size; ++i)
  {
    const auto &info = mir.types.data[type];
    const auto &element = value.projection.data[i];
    expr2tc offset;
    switch (element.kind)
    {
    case rust_projection_kindt::deref:
      if (info.kind != rust_typet::reference)
        invalid("dereference of a non-reference");
      type = info.pointee;
      if (!is_unsized(kind(type)))
        result = dereference2tc(types[type], result);
      continue;
    case rust_projection_kindt::field:
    case rust_projection_kindt::downcast:
    {
      const bool downcast = element.kind == rust_projection_kindt::downcast;
      if (!has_field(info, downcast, element.value))
        invalid("field of a non-aggregate");
      const size_t field =
        index(size_t(element.value) + downcast, info.fields.size);
      const size_t object = std::exchange(type, info.fields.data[field]);
      if (info.kind == rust_typet::tail_struct)
      {
        result = tail_struct_field(result, object, field);
        continue;
      }
      result = this->field(result, object, field);
      continue;
    }
    case rust_projection_kindt::index:
    {
      const auto &local = locals[index(element.value, locals.size())];
      if (kind(local.type) != rust_typet::u64)
        invalid("array index must be usize");
      offset = local.symbol;
      break;
    }
    case rust_projection_kindt::constant_index:
      offset = constant_int2tc(
        size_type2(),
        BigInt(
          info.kind == rust_typet::slice ? element.value
                                         : index(element.value, info.length)));
      break;
    case rust_projection_kindt::constant_index_from_end:
      if (!element.value)
        invalid("index from the end must be positive");
      offset =
        info.kind == rust_typet::slice
          ? sub2tc(
              size_type2(),
              member2tc(size_type2(), result, "len"),
              constant_int2tc(size_type2(), BigInt(element.value)))
          : constant_int2tc(
              size_type2(),
              BigInt(info.length - index(element.value, info.length + 1)));
      break;
    case rust_projection_kindt::subslice:
      result = subslice(result, type, element);
      type = element.type;
      continue;
    default:
      invalid("unknown projection");
    }
    type = info.pointee;
    if (info.kind == rust_typet::slice)
    {
      const expr2tc data = member2tc(pointer_to(type), result, "data");
      result = dereference2tc(types[type], add2tc(data->type, data, offset));
      continue;
    }
    if (info.kind != rust_typet::array)
      invalid("index of a non-array");
    result = index2tc(types[type], result, offset);
  }
  return {result, type};
}

// A subarray is the array of its length at the address of its first element;
// a subslice is a slice of the same data. rustc checks a slice's length
// before a pattern takes a subslice of it.
expr2tc convertert::subslice(
  const expr2tc &base,
  size_t type,
  const rust_projectiont &element) const
{
  const auto &info = mir.types.data[type];
  const size_t result = type_index(element.type);
  const auto &result_info = mir.types.data[result];
  const expr2tc from = constant_int2tc(size_type2(), BigInt(element.value));
  if (info.kind == rust_typet::slice && result == type)
  {
    const type2tc &data_type = to_struct_type(types[type]).members[0];
    return constant_struct2tc(
      types[type],
      std::vector<expr2tc>{
        add2tc(data_type, member2tc(data_type, base, "data"), from),
        sub2tc(
          size_type2(),
          member2tc(size_type2(), base, "len"),
          constant_int2tc(
            size_type2(), BigInt(element.value) + BigInt(element.to)))});
  }
  if (
    info.kind != rust_typet::array || result_info.kind != rust_typet::array ||
    result_info.pointee != info.pointee || element.value > element.to ||
    element.to > info.length ||
    result_info.length != element.to - element.value)
    invalid("malformed subslice");
  const type2tc &element_type = types[info.pointee];
  return dereference2tc(
    types[result],
    typecast2tc(
      pointer_to(result),
      address_of2tc(
        subtype(info.pointee), index2tc(element_type, base, from))));
}

// A value from its fields. `tag` is the last field of a variant that holds its
// enum's tag beside its data, and nil in any other aggregate.
expr2tc convertert::aggregate(
  const rust_statementt &value,
  size_t type,
  const expr2tc &tag) const
{
  const auto &info = mir.types.data[type];
  validate_slice(value.operands);
  switch (info.kind)
  {
  case rust_typet::enum_:
    return variant(value, type);
  case rust_typet::reference:
    return slice_pointer(value, type);
  case rust_typet::union_:
    invalid("union value outside a union aggregate");
  default:
    break;
  }
  const bool array = info.kind == rust_typet::array;
  if (
    !(array || is_aggregate(info.kind)) ||
    value.operands.size + !is_nil_expr(tag) !=
      (array ? info.length : info.fields.size))
    invalid("aggregate does not match the type");
  std::vector<expr2tc> members;
  for (size_t i = 0; i < value.operands.size; ++i)
  {
    const auto [member, member_kind] = operand(value.operands.data[i]);
    const size_t field = array ? info.pointee : info.fields.data[i];
    if (member_kind != kind(field) || member->type != types[field])
      invalid("aggregate field type mismatch");
    members.push_back(member);
  }
  if (array)
    return constant_array2tc(types[type], members);
  if (!is_nil_expr(tag))
    members.push_back(tag);
  return padded_value(types[type], members);
}

// `intrinsics::aggregate_raw_ptr`: a pointer to a slice, or to a struct that
// ends in one, from its data pointer and its length; a pointer to a `dyn` from
// its data pointer and its vtable tag; a thin pointer is its data
// pointer retyped (the metadata is `()`). The data pointer may have any thin
// pointee: rustc's GVN drops a cast of it, as in `Vec::spare_capacity_mut`
// (esbmc#12779).
expr2tc
convertert::slice_pointer(const rust_statementt &value, size_t type) const
{
  const auto &info = mir.types.data[type];
  if (is_pointer_type(types[type]))
  {
    if (value.operands.size != 2)
      invalid("raw pointer aggregate of a thin pointer");
    const auto [thin, thin_kind] = operand(value.operands.data[0]);
    if (!is_pointer_type(thin->type))
      invalid("raw pointer aggregate type mismatch");
    return cast(types[type], thin);
  }
  const bool dyn = kind(info.pointee) == rust_typet::dyn_;
  if (
    (!dyn && tail_kind(info.pointee) != rust_typet::slice) ||
    value.operands.size != 2)
    invalid("raw pointer aggregate of an unsupported pointee");
  const auto [data, data_kind] = operand(value.operands.data[0]);
  const auto [len, len_kind] = operand(value.operands.data[1]);
  const type2tc &data_type = to_struct_type(types[type]).members[0];
  if (!is_pointer_type(data->type) || len_kind != rust_typet::u64)
    invalid("raw pointer aggregate type mismatch");
  return constant_struct2tc(
    types[type], std::vector<expr2tc>{cast(data_type, data), len});
}

// Whether the payload of a variant ends in a flag that building it sets.
bool has_built_flag(const rust_type_infot &payload)
{
  return payload.field_names.size &&
         text(payload.field_names.data[payload.field_names.size - 1]) ==
           "#built";
}

// The inactive payloads are zero; they are never read.
expr2tc convertert::variant(const rust_statementt &value, size_t type) const
{
  const auto &info = mir.types.data[type];
  const size_t active = index(value.variant + 1, info.fields.size);
  const bool niche = info.niche_path.size;
  std::vector<expr2tc> members;
  if (!niche)
    members.push_back(constant(
      kind(info.fields.data[0]),
      info.discriminants.data[2 * (active - 1)],
      info.discriminants.data[2 * (active - 1) + 1]));
  expr2tc tag;
  const auto &built = mir.types.data[info.fields.data[active]];
  const auto &fields = built.fields;
  if (has_built_flag(built))
    tag = constant(rust_typet::boolean, 1);
  else if (
    niche && active != info.untagged + 1 &&
    struct_union_get_component_number(types[type], "payload"))
    tag = constant(
      kind(fields.data[index(fields.size - 1, fields.size)]),
      info.niche_values.data[2 * (active - 1)],
      info.niche_values.data[2 * (active - 1) + 1]);
  expr2tc overlap;
  for (size_t i = 1; i < info.fields.size; ++i)
  {
    const size_t field = info.fields.data[i];
    const irep_idt name = text(info.field_names.data[i]);
    const expr2tc payload = i == active ? aggregate(value, field, tag)
                            : niche && i == info.untagged + 1
                              ? niche_value(field, 0, info, active - 1)
                              : gen_zero(types[field]);
    if (struct_union_get_component_number(types[type], name))
      members.push_back(payload);
    else if (i == active || !overlap)
      overlap = constant_union2tc(
        overlap_type(types[type]), name, std::vector<expr2tc>{payload});
  }
  if (overlap)
    members.push_back(overlap);
  return padded_value(types[type], members);
}

// The integer a niche in a value of this kind is read and written as, since the
// tag it holds is not a valid char or bool.
rust_typet niche_kind(rust_typet kind)
{
  switch (kind)
  {
  case rust_typet::char_:
    return rust_typet::u32;
  case rust_typet::boolean:
    return rust_typet::u8;
  default:
    return kind;
  }
}

// The zero value of a type on the niche path of the enum `tagged`, `depth`
// steps along it, except that the niche holds the tag of variant v. The driver
// admits a pointer there only for the tag null.
expr2tc convertert::niche_value(
  size_t type,
  size_t depth,
  const rust_type_infot &tagged,
  size_t v) const
{
  if (depth == tagged.niche_path.size)
  {
    const rust_typet number = niche_kind(kind(type));
    if (!is_integer(number))
      return gen_zero(types[type]);
    return constant(
      number,
      tagged.niche_values.data[2 * v],
      tagged.niche_values.data[2 * v + 1]);
  }
  const auto &info = mir.types.data[type];
  const size_t number = index(tagged.niche_path.data[depth], info.fields.size);
  const irep_idt name = text(info.field_names.data[number]);
  auto position = struct_union_get_component_number(types[type], name);
  const bool shared = !position;
  if (shared)
    position = struct_union_get_component_number(types[type], "payload");
  if (!is_struct_type(types[type]) || !position)
    invalid("niche of a missing field");
  std::vector<expr2tc> members =
    to_constant_struct2t(gen_zero(types[type])).datatype_members;
  const expr2tc held =
    niche_value(info.fields.data[number], depth + 1, tagged, v);
  members[*position] =
    shared ? constant_union2tc(
               members[*position]->type, name, std::vector<expr2tc>{held})
           : held;
  return constant_struct2tc(types[type], members);
}

// The niche that holds the tag of an enum without a tag of its own, and its
// type.
std::pair<expr2tc, size_t>
convertert::niche_tag(const expr2tc &value, size_t type) const
{
  const auto &info = mir.types.data[type];
  size_t at = info.fields.data[info.untagged + 1];
  expr2tc tag = field(value, type, info.untagged + 1);
  for (size_t i = 0; i < info.niche_path.size; ++i)
  {
    const auto &step = mir.types.data[at];
    const size_t number = index(info.niche_path.data[i], step.fields.size);
    tag = field(tag, at, number);
    at = step.fields.data[number];
  }
  return {tag, at};
}

// The discriminant of an enum value. A niche that holds no other variant's tag
// means the untagged variant.
expr2tc convertert::discriminant(
  const expr2tc &value,
  size_t type,
  const type2tc &result) const
{
  const auto &info = mir.types.data[type];
  if (!info.discriminants.size)
    return gen_zero(result);
  if (is_single_variant(info))
    invalid("discriminant of an enum without a tag");
  if (!info.niche_path.size)
    return cast(result, field(value, type, 0));
  const auto [niche, at] = niche_tag(value, type);
  const expr2tc tag = thin_pointer(niche);
  const auto number = [&](size_t v) {
    return cast(
      result,
      constant(
        kind(info.fields.data[0]),
        info.discriminants.data[2 * v],
        info.discriminants.data[2 * v + 1]));
  };
  const std::span<const size_t> absent(info.absent.data, info.absent.size);
  expr2tc active = number(info.untagged);
  for (size_t v = 0; v + 1 < info.fields.size; ++v)
  {
    if (v == info.untagged || std::ranges::count(absent, v))
      continue;
    const expr2tc held = is_pointer_type(tag)
                           ? gen_zero(tag->type)
                           : niche_value(at, info.niche_path.size, info, v);
    active = if2tc(result, equality2tc(tag, held), number(v), active);
  }
  return active;
}

// MIR's three-way comparison yields core::cmp::Ordering, whose variants are
// Less, Equal and Greater in that order.
expr2tc convertert::compare(const rust_statementt &value, size_t type) const
{
  const auto [lhs, lhs_kind] = operand(value.lhs);
  const auto [rhs, rhs_kind] = operand(value.rhs);
  if (lhs_kind != rhs_kind || !is_integer(lhs_kind))
    invalid("operand type mismatch");
  static const std::array<std::string, 4> names{
    "discriminant", "Less", "Equal", "Greater"};
  const auto &info = mir.types.data[type];
  if (info.kind != rust_typet::enum_ || info.fields.size != names.size())
    invalid("three-way comparison into a non-Ordering type");
  std::vector<expr2tc> members;
  for (size_t i = 0; i < names.size(); ++i)
  {
    if (text(info.field_names.data[i]) != names[i])
      invalid("three-way comparison into a non-Ordering type");
    members.push_back(gen_zero(types[info.fields.data[i]]));
  }
  const auto tag = [&](size_t variant) {
    return constant(
      kind(info.fields.data[0]),
      info.discriminants.data[2 * variant],
      info.discriminants.data[2 * variant + 1]);
  };
  const type2tc &t = members[0]->type;
  members[0] = if2tc(
    t,
    lessthan2tc(lhs, rhs),
    tag(0),
    if2tc(t, equality2tc(lhs, rhs), tag(1), tag(2)));
  return padded_value(types[type], members);
}

// The bytes of plain integer data in memory order, nil for those of padding.
// The host is little-endian.
void convertert::bytes_of(const expr2tc &value, std::vector<expr2tc> &bytes)
  const
{
  const type2tc &t = value->type;
  if (is_array_type(t))
  {
    const array_type2t &array = to_array_type(t);
    if (!is_constant_int2t(array.array_size))
      invalid("transmute of an array of unknown length");
    const uint64_t length = to_constant_int2t(array.array_size).as_ulong();
    for (uint64_t i = 0; i < length; ++i)
      bytes_of(
        index2tc(
          array.subtype, value, constant_int2tc(size_type2(), BigInt(i))),
        bytes);
    return;
  }
  if (is_struct_type(t))
  {
    const struct_type2t &object = to_struct_type(t);
    for (size_t i = 0; i < object.members.size(); ++i)
      if (is_padding_name(object.member_names[i].as_string()))
        bytes.resize(
          bytes.size() + type_byte_size(object.members[i]).to_uint64());
      else
        bytes_of(
          member2tc(object.members[i], value, object.member_names[i]), bytes);
    return;
  }
  if (!is_bv_type(t) || t->get_width() % 8 != 0)
    invalid("transmute of data that is not plain integers");
  const expr2tc bits =
    is_signedbv_type(t) ? typecast2tc(unsignedbv_type2tc(t->get_width()), value)
                        : value;
  for (unsigned i = 0; i < bits->type->get_width(); i += 8)
    bytes.push_back(typecast2tc(
      unsignedbv_type2tc(8),
      lshr2tc(bits->type, bits, constant_int2tc(bits->type, BigInt(i)))));
}

// The value of a plain integer type built from the bytes from next on.
expr2tc convertert::from_bytes(
  size_t type,
  const std::vector<expr2tc> &bytes,
  size_t &next) const
{
  const auto &info = mir.types.data[type];
  if (info.kind == rust_typet::array)
  {
    std::vector<expr2tc> elements(info.length);
    for (expr2tc &element : elements)
      element = from_bytes(info.pointee, bytes, next);
    return constant_array2tc(types[type], elements);
  }
  // The variants of an enum without fields take no bytes.
  if (is_aggregate(info.kind) || info.kind == rust_typet::enum_)
  {
    const struct_type2t &object = to_struct_type(types[type]);
    const auto order = field_order.find("tag-" + text(info.name));
    std::vector<expr2tc> fields(info.fields.size);
    size_t field = 0;
    for (size_t i = 0; i < object.members.size(); ++i)
    {
      if (is_padding_name(object.member_names[i].as_string()))
      {
        next += type_byte_size(object.members[i]).to_uint64();
        continue;
      }
      const size_t at = index(
        order == field_order.end() ? field : order->second[field],
        fields.size());
      fields[at] = from_bytes(info.fields.data[at], bytes, next);
      ++field;
    }
    return padded_value(types[type], fields);
  }
  if (!is_integer(info.kind) && info.kind != rust_typet::boolean)
    invalid("transmute of data that is not plain integers");
  const unsigned width = types[type]->get_width();
  const type2tc bits = unsignedbv_type2tc(width);
  expr2tc result = constant_int2tc(bits, BigInt(0));
  for (unsigned i = 0; i < width; i += 8)
  {
    if (next >= bytes.size())
      invalid("transmute between types of different sizes");
    if (!bytes[next])
      invalid("transmute of padding to data");
    result = bitor2tc(
      bits,
      result,
      shl2tc(
        bits,
        typecast2tc(bits, bytes[next++]),
        constant_int2tc(bits, BigInt(i))));
  }
  return typecast2tc(types[type], result);
}

expr2tc convertert::transmute(const rust_statementt &value, size_t type) const
{
  std::vector<expr2tc> bytes;
  bytes_of(operand(value.lhs).first, bytes);
  size_t next = 0;
  const expr2tc result = from_bytes(type, bytes, next);
  if (next != bytes.size())
    invalid("transmute between types of different sizes");
  return result;
}

// `[T; N]` as `[MaybeUninit<T>; N]` (variant 0) or back (variant 1). A
// `MaybeUninit<T>` is a chain of one-member structs (`MaybeUninit`,
// `ManuallyDrop`, `MaybeDangling`) around its `value`, so each element is
// wrapped in the chain or read out of it, and an uninitialised element reads
// as an arbitrary one.
expr2tc
convertert::maybe_uninit_array(const rust_statementt &value, size_t type) const
{
  const expr2tc source = operand(value.lhs).first;
  if (!is_array_type(source->type) || !is_array_type(types[type]))
    invalid("MaybeUninit array transmute of a non-array");
  const array_type2t &from = to_array_type(source->type);
  const array_type2t &to = to_array_type(types[type]);
  if (!is_constant_int2t(from.array_size))
    invalid("MaybeUninit array transmute of an array of unknown length");
  const bool unwrap = value.variant == 1;
  const type2tc &plain = unwrap ? to.subtype : from.subtype;
  std::vector<type2tc> chain;
  for (type2tc t = unwrap ? from.subtype : to.subtype; t != plain;)
  {
    if (!is_struct_type(t) || to_struct_type(t).members.size() != 1)
      invalid("MaybeUninit is not a chain of one-member structs");
    chain.push_back(t);
    t = to_struct_type(t).members[0];
  }
  std::vector<expr2tc> elements;
  const uint64_t length = to_constant_int2t(from.array_size).as_ulong();
  for (uint64_t i = 0; i < length; ++i)
  {
    expr2tc element =
      index2tc(from.subtype, source, constant_int2tc(size_type2(), BigInt(i)));
    for (size_t k = 0; k < chain.size(); ++k)
    {
      const struct_type2t &object = to_struct_type(chain[k]);
      element =
        unwrap ? member2tc(object.members[0], element, object.member_names[0])
               : padded_value(chain[chain.size() - 1 - k], {element});
    }
    elements.push_back(element);
  }
  return constant_array2tc(types[type], elements);
}

// A niche-tagged enum read as its byte: the untagged variant's payload when it
// is active, otherwise the base plus the active variant's index.
expr2tc convertert::enum_bits(const rust_statementt &value) const
{
  const auto [source, source_type] = place(value.lhs);
  const auto &info = mir.types.data[source_type];
  const auto [base, base_kind] = operand(value.rhs);
  if (info.kind != rust_typet::enum_ || base_kind != rust_typet::u8)
    invalid("enum bits of a non-enum");
  if (info.niche_path.size)
    return cast(unsignedbv_type2tc(8), niche_tag(source, source_type).first);
  const size_t untagged = index(value.variant + 1, info.fields.size);
  const type2tc byte = unsignedbv_type2tc(8);
  const expr2tc tag = member2tc(
    types[info.fields.data[0]], source, text(info.field_names.data[0]));
  expr2tc result;
  for (size_t i = 1; i < info.fields.size; ++i)
  {
    const auto &payload = mir.types.data[info.fields.data[i]];
    expr2tc bits;
    if (i == untagged)
    {
      if (payload.fields.size == 0)
        invalid("niche payload is missing");
      const auto *field = std::find_if(
        payload.fields.data,
        payload.fields.data + payload.fields.size,
        [&](size_t f) { return is_scalar(kind(f)) && !is_float(kind(f)); });
      if (field == payload.fields.data + payload.fields.size)
        invalid("niche payload is not a scalar");
      const size_t at = field - payload.fields.data;
      bits = typecast2tc(
        byte,
        member2tc(
          types[*field],
          member2tc(
            types[info.fields.data[i]], source, text(info.field_names.data[i])),
          text(payload.field_names.data[at])));
    }
    else
      bits = add2tc(
        byte,
        base,
        constant_int2tc(byte, BigInt(static_cast<uint64_t>(i - 1))));
    result = result ? if2tc(
                        byte,
                        equality2tc(
                          tag,
                          constant(
                            kind(info.fields.data[0]),
                            info.discriminants.data[2 * (i - 1)],
                            info.discriminants.data[2 * (i - 1) + 1])),
                        bits,
                        result)
                    : bits;
  }
  return result;
}

expr2tc convertert::repeat(const rust_statementt &value, size_t type) const
{
  const auto &info = mir.types.data[type];
  const auto [element, element_kind] = operand(value.lhs);
  if (
    info.kind != rust_typet::array || element_kind != kind(info.pointee) ||
    element->type != types[info.pointee])
    invalid("repeat does not match the type");
  return constant_array_of2tc(types[type], element);
}

// Borrows an array `&[T; N]` as a slice `&[T]`, or an object `&T` as
// `&dyn Trait`: its address and the tag that selects T's methods in each dyn
// call. A dyn call's dispatcher reads the address back as the `&T` its
// method takes.
expr2tc convertert::unsize(const rust_statementt &value, size_t type) const
{
  const auto [source, source_type] = place(value.lhs);
  const auto &from = mir.types.data[source_type];
  const auto &to = mir.types.data[type];
  if (
    from.kind == rust_typet::opaque && to.kind == rust_typet::reference &&
    !is_unsized(kind(to.pointee)))
    return typecast2tc(types[type], source);
  if (
    from.kind == rust_typet::reference && !is_unsized(kind(from.pointee)) &&
    to.kind == rust_typet::reference && kind(to.pointee) == rust_typet::dyn_)
  {
    const auto [tag, tag_kind] = operand(value.rhs);
    if (value.rhs.is_local || tag_kind != rust_typet::u64)
      invalid("dyn tag must be a u64 constant");
    const auto &object = mir.types.data[to.pointee];
    return constant_struct2tc(
      types[type],
      std::vector<expr2tc>{
        typecast2tc(types[object.fields.data[0]], source), tag});
  }
  if (
    from.kind != rust_typet::reference ||
    kind(from.pointee) != rust_typet::array ||
    to.kind != rust_typet::reference || kind(to.pointee) != rust_typet::slice)
    invalid("unsize of a non-array reference");
  const auto &array = mir.types.data[from.pointee];
  const type2tc &element = types[mir.types.data[to.pointee].pointee];
  if (types[array.pointee] != element)
    invalid("unsize element type mismatch");
  const expr2tc first = index2tc(
    element,
    dereference2tc(types[from.pointee], source),
    gen_zero(size_type2()));
  return constant_struct2tc(
    types[type],
    std::vector<expr2tc>{
      address_of2tc(subtype(array.pointee), first),
      constant_int2tc(size_type2(), BigInt(array.length))});
}

// `&S<[T; N]>` as `&S<[T]>`, or `&S<T>` as `&S<dyn Trait>`: the address of the
// object and its metadata.
expr2tc
convertert::unsize_tail_struct(const rust_statementt &value, size_t type) const
{
  const auto [source, source_type] = place(value.lhs);
  const auto &from = mir.types.data[source_type];
  const auto &to = mir.types.data[type];
  if (
    from.kind != rust_typet::reference ||
    kind(from.pointee) != rust_typet::struct_ ||
    to.kind != rust_typet::reference ||
    kind(to.pointee) != rust_typet::tail_struct)
    invalid("unsize of a non-struct reference");
  return constant_struct2tc(
    types[to.pointee],
    std::vector<expr2tc>{
      typecast2tc(to_struct_type(types[to.pointee]).members[0], source),
      tail_metadata(from.pointee, to.pointee, value.rhs)});
}

// The fields of a tail_struct before its unsized last field, followed by a
// stand-in for that field with alignment `align`.
type2tc convertert::with_tail(size_t type, uint64_t align) const
{
  const auto &info = mir.types.data[type];
  std::vector<type2tc> members;
  std::vector<irep_idt> names;
  for (size_t i = 0; i + 1 < info.fields.size; ++i)
  {
    members.push_back(types[info.fields.data[i]]);
    names.push_back(text(info.field_names.data[i]));
  }
  const size_t last = info.fields.data[info.fields.size - 1];
  if (kind(last) == rust_typet::tail_struct)
    align = std::max(align, alignment_of(with_tail(last, align)).to_uint64());
  members.push_back(unsignedbv_type2tc(8 * align));
  names.emplace_back("#tail");
  return padded_struct(members, names, "tag-#tail");
}

uint64_t convertert::tail_offset(size_t type, uint64_t align) const
{
  return member_offset(with_tail(type, align), "#tail").to_uint64();
}

// The second word of a pointer to a tail_struct `to`, made from a pointer to
// the struct `from`. For a slice tail, it is the length `value` of the array
// `from` ends in. For a `dyn`, it is the concrete type's tag `value` in bits
// 0 to 31 and the logarithm of its alignment, which fixes where the tail
// starts, above. A pointer to the `dyn` itself holds only the tag.
constexpr unsigned dyn_align_shift = 32;
constexpr unsigned max_dyn_align_log2 = 4;

uint64_t dyn_metadata(uint64_t tag, const type2tc &concrete)
{
  return tag | uint64_t(alignment_of(concrete).floorPow2()) << dyn_align_shift;
}

expr2tc convertert::tail_metadata(
  size_t from,
  size_t to,
  const rust_operandt &value) const
{
  const bool dyn = tail_kind(to) == rust_typet::dyn_;
  if (value.is_local || value.type != rust_typet::u64)
    invalid("tail metadata must be a constant");
  while (kind(to) == rust_typet::tail_struct)
  {
    const auto &object = mir.types.data[from];
    const auto &tail = mir.types.data[to];
    validate_slice(object.fields);
    if (
      object.kind != rust_typet::struct_ ||
      object.fields.size != tail.fields.size)
      invalid("unsize of structs with different fields");
    const size_t last = tail.fields.size - 1;
    const uint64_t align =
      alignment_of(types[object.fields.data[last]]).to_uint64();
    const type2tc view = with_tail(to, align);
    for (size_t i = 0; i < last; ++i)
    {
      const std::string name = text(tail.field_names.data[i]);
      if (
        text(object.field_names.data[i]) != name ||
        types[object.fields.data[i]] != types[tail.fields.data[i]] ||
        member_offset(types[from], name) != member_offset(view, name))
        invalid("unsize of structs with different fields");
    }
    if (
      member_offset(types[from], text(object.field_names.data[last])) !=
      tail_offset(to, align))
      invalid("offset of an unsized tail");
    from = object.fields.data[last];
    to = tail.fields.data[last];
  }
  if (!dyn)
  {
    if (
      type_byte_size(types[from]) !=
      type_byte_size(types[mir.types.data[to].pointee]) * BigInt(value.value))
      invalid("unsize of a tail that is not an array of the slice's elements");
    return constant_int2tc(size_type2(), BigInt(value.value));
  }
  const uint64_t log2 = alignment_of(types[from]).floorPow2();
  if (value.value >> dyn_align_shift || log2 > max_dyn_align_log2)
    invalid("tag or alignment of a dyn value");
  return constant_int2tc(
    size_type2(), BigInt(dyn_metadata(value.value, types[from])));
}

// A pointer to a `dyn`, or to a struct that ends in one, as a pointer to a
// `dyn` of a supertrait, where each concrete type has another tag. A tag that
// is invalid for the source, such as that of an unrelated trait, stays invalid.
expr2tc convertert::dyn_upcast(const rust_statementt &value, size_t type) const
{
  const auto [source, source_type] = place(value.lhs);
  const size_t from = mir.types.data[source_type].pointee;
  const size_t to = mir.types.data[type].pointee;
  if (
    kind(source_type) != rust_typet::reference ||
    kind(type) != rust_typet::reference || kind(from) != kind(to) ||
    tail_kind(from) != rust_typet::dyn_ || tail_kind(to) != rust_typet::dyn_)
    invalid("upcast of a non-dyn reference");
  const auto &coerced = mir.types.data[tail(from)].discriminants;
  const auto &upcast = mir.types.data[tail(to)].discriminants;
  const auto constant = [](uint64_t tag) {
    return constant_int2tc(size_type2(), BigInt(tag));
  };
  const uint64_t mask = (1ull << dyn_align_shift) - 1;
  const expr2tc metadata = member2tc(size_type2(), source, "vtable");
  const bool has_align = kind(to) == rust_typet::tail_struct;
  const expr2tc tag =
    has_align ? bitand2tc(size_type2(), metadata, constant(mask)) : metadata;
  const expr2tc align = bitand2tc(size_type2(), metadata, constant(~mask));

  bool same_vtables = true;
  expr2tc result = constant(mask);
  for (size_t i = 0; i + 1 < coerced.size; i += 2)
  {
    size_t j = 0;
    while (j + 1 < upcast.size && upcast.data[j + 1] != coerced.data[i + 1])
      j += 2;
    if (j + 1 >= upcast.size)
      invalid("upcast to a dyn without the vtable of a type");
    same_vtables &= upcast.data[j] == coerced.data[i];
    const expr2tc target = constant(upcast.data[j]);
    result = if2tc(
      size_type2(),
      equality2tc(tag, constant(coerced.data[i])),
      has_align ? bitor2tc(size_type2(), align, target) : target,
      result);
  }
  return constant_struct2tc(
    types[type],
    std::vector<expr2tc>{
      typecast2tc(
        to_struct_type(types[type]).members[0],
        member2tc(to_struct_type(source->type).members[0], source, "data")),
      same_vtables ? metadata : result});
}

// Where the tail of the tail_struct `type` starts, given its metadata: a slice
// starts at one offset, a `dyn` at one for each alignment.
expr2tc convertert::tail_start(size_t type, const expr2tc &metadata) const
{
  const auto constant = [](uint64_t value) {
    return constant_int2tc(size_type2(), BigInt(value));
  };
  if (tail_kind(type) == rust_typet::slice)
    return constant(tail_offset(
      type,
      alignment_of(types[mir.types.data[tail(type)].pointee]).to_uint64()));
  uint64_t last = tail_offset(type, 1 << max_dyn_align_log2);
  expr2tc offset = constant(last);
  for (unsigned log2 = max_dyn_align_log2; log2-- > 0;)
  {
    const uint64_t value = tail_offset(type, 1 << log2);
    if (value == last)
      continue;
    const expr2tc align =
      lshr2tc(size_type2(), metadata, constant(dyn_align_shift));
    offset = if2tc(
      size_type2(),
      lessthanequal2tc(align, constant(log2)),
      constant(value),
      offset);
    last = value;
  }
  return offset;
}

// Whether the `dyn` that ends `type` starts where a tail of alignment 1 does if
// its alignment is `align`.
bool convertert::is_tail_fixed(size_t type, uint64_t align) const
{
  while (kind(type) == rust_typet::tail_struct)
  {
    if (tail_offset(type, align) != tail_offset(type, 1))
      return false;
    const auto &fields = mir.types.data[type].fields;
    type = fields.data[fields.size - 1];
  }
  return true;
}

// Field `field` of the tail_struct `base`. A sized field is read through the
// object's address. The tail is an unsized place of its own.
expr2tc convertert::tail_struct_field(
  const expr2tc &base,
  size_t type,
  size_t field) const
{
  const auto &info = mir.types.data[type];
  const size_t field_type = info.fields.data[field];
  const struct_type2t &object = to_struct_type(types[type]);
  const expr2tc data = member2tc(object.members[0], base, "data");
  if (field + 1 != info.fields.size)
    return member2tc(
      types[field_type],
      dereference2tc(to_pointer_type(object.members[0]).subtype, data),
      text(info.field_names.data[field]));

  expr2tc metadata = member2tc(size_type2(), base, object.member_names[1]);
  const type2tc bytes = pointer_type2tc(unsignedbv_type2tc(8));
  const expr2tc address =
    add2tc(bytes, typecast2tc(bytes, data), tail_start(type, metadata));
  if (kind(field_type) == rust_typet::dyn_)
    metadata = bitand2tc(
      size_type2(),
      metadata,
      constant_int2tc(size_type2(), BigInt((1ull << dyn_align_shift) - 1)));
  return constant_struct2tc(
    types[field_type],
    std::vector<expr2tc>{
      typecast2tc(to_struct_type(types[field_type]).members[0], address),
      metadata});
}

expr2tc convertert::length(const rust_operandt &value) const
{
  const auto [slice, type] = place(value);
  const auto &info = mir.types.data[type];
  if (info.kind == rust_typet::reference)
  {
    if (tail_kind(info.pointee) == rust_typet::slice)
      return member2tc(size_type2(), slice, "len");
    if (kind(info.pointee) == rust_typet::dyn_)
      return member2tc(size_type2(), slice, "vtable");
  }
  invalid("metadata of a thin pointer");
}

// The pointer type drops the parameter names of the function's signature.
expr2tc convertert::function_address(size_t function, size_t type) const
{
  const size_t which = index(function, mir.functions.size);
  const auto &target = to_code_type(signatures[which]);
  if (kind(type) != rust_typet::fn_pointer)
    invalid("function address of a non-fn-pointer");
  const auto &pointer = to_code_type(to_pointer_type(types[type]).subtype);
  if (
    target.arguments != pointer.arguments ||
    target.ret_type != pointer.ret_type)
    invalid("function address type mismatch");
  return typecast2tc(
    types[type],
    address_of2tc(signatures[which], symbol2tc(signatures[which], ids[which])));
}

// MIR passes integer constants as their two's-complement bits and floats as
// their IEEE 754 encoding.
expr2tc
convertert::constant(rust_typet kind, uint64_t value, uint64_t high) const
{
  const type2tc t = type(kind);
  if (kind == rust_typet::unit)
  {
    if (value || high)
      invalid("invalid unit constant");
    return gen_zero(t);
  }
  if (kind == rust_typet::boolean)
  {
    if (value > 1)
      invalid("invalid boolean constant");
    return is_bool_type(t) ? constant_bool2tc(value)
                           : constant_int2tc(t, BigInt(value));
  }
  const unsigned width = t->get_width();
  BigInt number = BigInt(high) * BigInt::power2(64) + BigInt(value);
  if (number >= BigInt::power2(width))
    invalid("integer constant out of range");
  if (is_float(kind))
  {
    ieee_floatt bits{ieee_float_spect(to_floatbv_type(t))};
    bits.unpack(number);
    return constant_floatbv2tc(bits);
  }
  if (is_signed(kind) && number >= BigInt::power2(width - 1))
    number -= BigInt::power2(width);
  const expr2tc result = constant_int2tc(t, number);
  if (kind == rust_typet::char_)
  {
    expr2tc valid = valid_char(result);
    simplify(valid);
    if (!is_true(valid))
      invalid("invalid char constant");
  }
  return result;
}

std::pair<expr2tc, rust_typet>
convertert::operand(const rust_operandt &value) const
{
  if (value.is_local > 1)
    invalid("invalid operand tag");
  if (value.is_local)
  {
    const auto [result, type] = place(value);
    return {result, kind(type)};
  }
  if (value.projection.size)
    invalid("projection of a constant");
  return {constant(value.type, value.value, value.high), value.type};
}

// The condition a bool, which may be stored as its byte, stands for.
expr2tc truth(const expr2tc &value)
{
  return is_bool_type(value) ? value : cast(get_bool_type(), value);
}

// An arbitrary value of a type of kind `kind`; a bool stored as its byte is
// still 0 or 1.
expr2tc arbitrary_value(const type2tc &type, rust_typet kind)
{
  return kind == rust_typet::boolean ? cast(type, gen_nondet(get_bool_type()))
                                     : gen_nondet(type);
}

std::pair<expr2tc, rust_typet>
unary(rust_opt op, const expr2tc &value, rust_typet kind)
{
  if (op == rust_opt::not_ && kind == rust_typet::boolean)
    return {not2tc(truth(value)), kind};
  if (op == rust_opt::not_ && is_integer(kind))
    return {bitnot2tc(value->type, value), kind};
  if (op == rust_opt::neg && (is_signed(kind) || is_float(kind)))
    return {neg2tc(value->type, value), kind};
  invalid("unsupported unary operand");
}

expr2tc logical(rust_opt op, const expr2tc &lhs, const expr2tc &rhs)
{
  switch (op)
  {
  case rust_opt::bitand_:
    return and2tc(lhs, rhs);
  case rust_opt::bitor_:
    return or2tc(lhs, rhs);
  case rust_opt::bitxor_:
    return xor2tc(lhs, rhs);
  case rust_opt::eq:
    return equality2tc(lhs, rhs);
  case rust_opt::ne:
    return notequal2tc(lhs, rhs);
  // false < true
  case rust_opt::lt:
    return and2tc(not2tc(lhs), rhs);
  case rust_opt::le:
    return or2tc(not2tc(lhs), rhs);
  case rust_opt::gt:
    return and2tc(lhs, not2tc(rhs));
  case rust_opt::ge:
    return or2tc(lhs, not2tc(rhs));
  default:
    invalid("unsupported boolean operation");
  }
}

// Both operands have the same integer type.
std::pair<expr2tc, rust_typet>
arithmetic(rust_opt op, const expr2tc &lhs, const expr2tc &rhs, rust_typet kind)
{
  const type2tc &t = lhs->type;
  const auto boolean = rust_typet::boolean;
  switch (op)
  {
  case rust_opt::add:
    return {add2tc(t, lhs, rhs), kind};
  case rust_opt::sub:
    return {sub2tc(t, lhs, rhs), kind};
  case rust_opt::mul:
    return {mul2tc(t, lhs, rhs), kind};
  case rust_opt::div:
    return {div2tc(t, lhs, rhs), kind};
  case rust_opt::rem:
    return {modulus2tc(t, lhs, rhs), kind};
  case rust_opt::bitand_:
    return {bitand2tc(t, lhs, rhs), kind};
  case rust_opt::bitor_:
    return {bitor2tc(t, lhs, rhs), kind};
  case rust_opt::bitxor_:
    return {bitxor2tc(t, lhs, rhs), kind};
  case rust_opt::eq:
    return {equality2tc(lhs, rhs), boolean};
  case rust_opt::ne:
    return {notequal2tc(lhs, rhs), boolean};
  case rust_opt::lt:
    return {lessthan2tc(lhs, rhs), boolean};
  case rust_opt::le:
    return {lessthanequal2tc(lhs, rhs), boolean};
  case rust_opt::gt:
    return {greaterthan2tc(lhs, rhs), boolean};
  case rust_opt::ge:
    return {greaterthanequal2tc(lhs, rhs), boolean};
  default:
    invalid("unsupported integer operation");
  }
}

std::pair<expr2tc, rust_typet>
floating(rust_opt op, const expr2tc &lhs, const expr2tc &rhs, rust_typet kind)
{
  const type2tc &t = lhs->type;
  const expr2tc rm = rounding(ieee_floatt::ROUND_TO_EVEN);
  switch (op)
  {
  case rust_opt::add:
    return {ieee_add2tc(t, lhs, rhs, rm), kind};
  case rust_opt::sub:
    return {ieee_sub2tc(t, lhs, rhs, rm), kind};
  case rust_opt::mul:
    return {ieee_mul2tc(t, lhs, rhs, rm), kind};
  case rust_opt::div:
    return {ieee_div2tc(t, lhs, rhs, rm), kind};
  case rust_opt::rem:
  {
    // Rust's % is fmod (the sign of the dividend), IEEE remainder rounds the
    // quotient to nearest. Where the two signs differ, the fmod result is
    // the remainder moved by |rhs| toward the dividend's sign, which is
    // exact because fmod is.
    const expr2tc zero = float_constant(t, 0);
    const expr2tc r = ieee_rem2tc(t, lhs, rhs, rm);
    const expr2tc abs_rhs =
      if2tc(t, lessthan2tc(rhs, zero), ieee_sub2tc(t, zero, rhs, rm), rhs);
    const expr2tc up = and2tc(greaterthan2tc(lhs, zero), lessthan2tc(r, zero));
    const expr2tc down =
      and2tc(lessthan2tc(lhs, zero), greaterthan2tc(r, zero));
    return {
      if2tc(
        t,
        up,
        ieee_add2tc(t, r, abs_rhs, rm),
        if2tc(t, down, ieee_sub2tc(t, r, abs_rhs, rm), r)),
      kind};
  }
  case rust_opt::float_min:
  case rust_opt::float_max:
  {
    const expr2tc strict =
      op == rust_opt::float_min ? lessthan2tc(lhs, rhs) : lessthan2tc(rhs, lhs);
    // Rust leaves open which of two equal operands is returned.
    const expr2tc either =
      and2tc(equality2tc(lhs, rhs), gen_nondet(get_bool_type()));
    return {
      if2tc(t, or2tc(isnan2tc(rhs), or2tc(strict, either)), lhs, rhs), kind};
  }
  case rust_opt::bitand_:
  case rust_opt::bitor_:
  case rust_opt::bitxor_:
    invalid("unsupported floating-point operation");
  default:
    // IREP2 compares floats as IEEE 754 does: NaN is unordered and -0 == +0.
    return arithmetic(op, lhs, rhs, kind);
  }
}

// The IEEE 754 operations core's float intrinsics compute, each rounding its
// exact result once. The SMT encoding leaves a NaN's sign bit free
// (esbmc/esbmc#7021), which only widens what copysign may return for a NaN
// sign.
std::pair<expr2tc, rust_typet>
convertert::float_intrinsic(const rust_statementt &value) const
{
  std::vector<rust_operandt> inputs{value.lhs};
  if (value.op == rust_opt::copysign)
    inputs.push_back(value.rhs);
  if (value.op == rust_opt::mul_add)
  {
    validate_slice(value.operands);
    if (value.operands.size != 3)
      invalid("malformed float intrinsic");
    inputs.assign(
      value.operands.data, value.operands.data + value.operands.size);
  }
  std::vector<expr2tc> args;
  const rust_typet kind = operand(inputs.front()).second;
  for (const auto &input : inputs)
  {
    const auto [arg, arg_kind] = operand(input);
    if (!is_float(kind) || arg_kind != kind)
      invalid("float intrinsic operand type mismatch");
    args.push_back(arg);
  }
  const type2tc &t = args[0]->type;
  const expr2tc nearest = rounding(ieee_floatt::ROUND_TO_EVEN);
  switch (value.op)
  {
  case rust_opt::float_abs:
    return {abs2tc(t, args[0]), kind};
  case rust_opt::sqrt:
    return {ieee_sqrt2tc(t, args[0], nearest), kind};
  case rust_opt::mul_add:
    return {ieee_fma2tc(t, args[0], args[1], args[2], nearest), kind};
  case rust_opt::round_to_integral:
    if (value.variant > ieee_floatt::ROUND_TO_ZERO)
      break;
    return {
      nearbyint2tc(
        t,
        args[0],
        rounding(static_cast<ieee_floatt::rounding_modet>(value.variant))),
      kind};
  case rust_opt::copysign:
  {
    const expr2tc magnitude = abs2tc(t, args[0]);
    return {
      if2tc(
        t,
        typecast2tc(get_bool_type(), signbit2tc(args[1])),
        neg2tc(t, magnitude),
        magnitude),
      kind};
  }
  default:
    break;
  }
  invalid("malformed float intrinsic");
}

expr2tc same_object_or_null(const expr2tc &a, const expr2tc &b)
{
  return or2tc(
    same_object2tc(a, b),
    or2tc(
      equality2tc(a, gen_zero(a->type)), equality2tc(b, gen_zero(b->type))));
}

// `==` or `!=` of raw pointers that satisfy distance_precondition: the
// addresses of two live objects differ. Symex folds this if it knows the
// objects, which it does not for the addresses alone.
expr2tc convertert::same_address(const rust_statementt &value) const
{
  const expr2tc a = operand(value.lhs).first, b = operand(value.rhs).first;
  if (!is_pointer_type(a) || !is_pointer_type(b))
    invalid("comparison of non-pointers");
  const auto address_of = [this](const expr2tc &pointer) {
    return cast_address(pointer, typecast2tc(size_type2(), pointer));
  };
  const expr2tc same = and2tc(
    same_object_or_null(a, b), equality2tc(address_of(a), address_of(b)));
  return value.variant ? not2tc(same) : same;
}

std::pair<expr2tc, rust_typet>
convertert::expression(const rust_statementt &value, size_t destination) const
{
  const auto [lhs, kind] = operand(value.lhs);
  const auto [rhs, rhs_kind] = operand(value.rhs);
  const auto boolean = rust_typet::boolean;
  const auto reference = rust_typet::reference;
  switch (value.op)
  {
  case rust_opt::use:
    return {lhs, kind};
  case rust_opt::aggregate:
    return {aggregate(value, destination), this->kind(destination)};
  case rust_opt::repeat:
    return {repeat(value, destination), this->kind(destination)};
  case rust_opt::transmute:
    return {transmute(value, destination), this->kind(destination)};
  case rust_opt::maybe_uninit_array:
    return {maybe_uninit_array(value, destination), this->kind(destination)};
  case rust_opt::enum_bits:
    return {enum_bits(value), rust_typet::u8};
  case rust_opt::unsize:
    return {unsize(value, destination), reference};
  case rust_opt::dyn_upcast:
    return {dyn_upcast(value, destination), reference};
  case rust_opt::unsize_tail_struct:
    return {unsize_tail_struct(value, destination), reference};
  case rust_opt::length:
    return {length(value.lhs), rust_typet::u64};
  case rust_opt::function_address:
    return {
      function_address(value.variant, destination), rust_typet::fn_pointer};
  case rust_opt::fn_to_pointer:
    return {cast(types[destination], lhs), this->kind(destination)};
  case rust_opt::null_pointer:
    return {gen_zero(types[destination]), reference};
  case rust_opt::ref:
    if (!value.lhs.is_local)
      invalid("borrow of a constant");
    // A reborrow of a slice or dyn copies its address and length or tag.
    if (is_unsized(kind))
      return {lhs, reference};
    return {address_of2tc(subtype(place(value.lhs).second), lhs), reference};
  case rust_opt::discriminant:
  {
    const auto [value_place, value_type] = place(value.lhs);
    const auto &info = mir.types.data[value_type];
    if (info.kind != rust_typet::enum_)
      invalid("discriminant of a non-enum");
    // The tag may be narrower than the discriminant.
    const rust_typet to = this->kind(destination);
    return {discriminant(value_place, value_type, type(to)), to};
  }
  case rust_opt::cast:
  {
    const rust_typet to = this->kind(destination);
    // The driver casts a thin raw pointer only to another or to its address,
    // and a raw slice pointer only to the thin pointer to its data.
    if (kind == reference)
      return {cast(types[destination], lhs), to};
    if (!is_scalar(kind) || !(is_integer(to) || is_float(to)))
      invalid("unsupported cast");
    return {cast(type(to), lhs), to};
  }
  case rust_opt::shl:
  case rust_opt::shr:
    if (!is_integer(kind) || !is_integer(rhs_kind))
      break;
    return {shift(value.op, lhs, rhs, is_signed(kind)), kind};
  case rust_opt::neg:
  case rust_opt::not_:
    return unary(value.op, lhs, kind);
  case rust_opt::cmp:
    return {compare(value, destination), rust_typet::enum_};
  // Pointer arithmetic scales by the pointee's size; symex checks the bounds
  // of the address when it is dereferenced.
  case rust_opt::offset:
    return {add2tc(lhs->type, lhs, rhs), reference};
  // Elements from rhs to lhs; the statement asserts they share an object.
  // The driver also emits it before a raw pointer comparison (the other
  // variants: a null operand is accepted).
  case rust_opt::offset_from:
    return {
      cast(types[destination], sub2tc(signed_size_type2(), lhs, rhs)),
      this->kind(destination)};
  case rust_opt::same_address:
    return {same_address(value), boolean};
  case rust_opt::same_object:
    return {
      same_object2tc(operand(value.lhs).first, operand(value.rhs).first),
      boolean};
  case rust_opt::int_to_ptr:
    return {typecast2tc(types[destination], lhs), this->kind(destination)};
  case rust_opt::ctlz:
  case rust_opt::ctlz_nonzero:
    return {leading_zeros(lhs, kind), rust_typet::u32};
  case rust_opt::cttz:
  case rust_opt::cttz_nonzero:
    return {trailing_zeros(lhs, kind), rust_typet::u32};
  case rust_opt::ctpop:
    return {population_count(lhs, kind), rust_typet::u32};
  case rust_opt::bswap:
    return {reverse_units(lhs, kind, 8), kind};
  case rust_opt::bitreverse:
    return {reverse_units(lhs, kind, 1), kind};
  case rust_opt::rotate_left:
  case rust_opt::rotate_right:
    return {rotate(value.op, lhs, kind, rhs), kind};
  case rust_opt::float_abs:
  case rust_opt::sqrt:
  case rust_opt::mul_add:
  case rust_opt::round_to_integral:
  case rust_opt::copysign:
    return float_intrinsic(value);
  default:
    if (kind != rhs_kind)
      break;
    if (kind == boolean)
      return {logical(value.op, truth(lhs), truth(rhs)), boolean};
    if (is_integer(kind))
      return arithmetic(value.op, lhs, rhs, kind);
    if (is_float(kind))
      return floating(value.op, lhs, rhs, kind);
  }
  invalid("operand type mismatch");
}

locationt convertert::location(size_t line) const
{
  if (line > std::numeric_limits<unsigned>::max())
    invalid("line out of range");
  locationt loc;
  loc.set_file(source);
  loc.set_function(function_id);
  loc.set_line(static_cast<unsigned>(line));
  return loc;
}

void convertert::branch(size_t destination, const expr2tc &guard, size_t line)
{
  index(destination, block_count);
  const auto loc = location(line);
  const auto latch = latches.find(destination);
  const bool shared = latch != latches.end() && latch->second.count(block);
  expr2tc jump =
    code_goto2tc((shared ? "latch" : "bb") + std::to_string(destination), loc);
  body.push_back(
    is_true(guard) ? jump : code_ifthenelse2tc(guard, jump, expr2tc(), loc));
}

// The wrapping operation underlying a checked, unchecked or saturating one;
// a select or nondet statement starts from its lhs.
rust_opt wrapping(rust_opt op)
{
  switch (op)
  {
  case rust_opt::select:
  case rust_opt::nondet:
    return rust_opt::use;
  case rust_opt::checked_add:
  case rust_opt::unchecked_add:
  case rust_opt::saturating_add:
    return rust_opt::add;
  case rust_opt::checked_sub:
  case rust_opt::unchecked_sub:
  case rust_opt::saturating_sub:
    return rust_opt::sub;
  case rust_opt::checked_mul:
  case rust_opt::unchecked_mul:
    return rust_opt::mul;
  case rust_opt::exact_div:
  case rust_opt::unchecked_div:
    return rust_opt::div;
  case rust_opt::unchecked_rem:
    return rust_opt::rem;
  case rust_opt::float_to_int_unchecked:
    return rust_opt::cast;
  case rust_opt::unchecked_shl:
    return rust_opt::shl;
  case rust_opt::unchecked_shr:
    return rust_opt::shr;
  default:
    return op;
  }
}

// The bound an overflowing saturating add or sub of rhs clamps to: a signed
// add overflows downwards only for a negative rhs, a signed sub only for a
// positive one.
expr2tc saturation(rust_opt op, const expr2tc &rhs, bool is_signed)
{
  const type2tc &t = rhs->type;
  const unsigned width = t->get_width();
  const bool add = op == rust_opt::saturating_add;
  const expr2tc max = constant_int2tc(
    t, BigInt::power2(is_signed ? width - 1 : width) - BigInt(1));
  const expr2tc min =
    constant_int2tc(t, is_signed ? -BigInt::power2(width - 1) : BigInt(0));
  if (!is_signed)
    return add ? max : min;
  const expr2tc negative = lessthan2tc(rhs, gen_zero(t));
  return add ? if2tc(t, negative, min, max) : if2tc(t, negative, max, min);
}

void convertert::statement(const rust_statementt &object)
{
  // `drop_in_place` needs no initialised pointee.
  const bool only_access = object.op == rust_opt::use && object.variant;
  if (only_access || object.op == rust_opt::live || object.op == rust_opt::dead)
  {
    lower_statement(object);
    return;
  }
  check_initialised(object);
  check_frozen(object.dst, object.line);
  lower_statement(object);
  written(object.dst, object.line);
  if (!track_uninit)
    return;
  copy_values(object);
  if (const expr2tc pointer = followed_address(object.dst))
  {
    auto [value, type] = place(object.dst);
    // Variant 0 of a `MaybeUninit`, a struct with one field, has no value.
    const bool is_union = kind(type) == rust_typet::union_;
    if (object.op == rust_opt::union_aggregate && (is_union || object.variant))
    {
      const size_t member = is_union ? object.variant : 0;
      value = field(value, type, member);
      type = mir.types.data[type].fields.data[member];
    }
    deinitialise_padding(pointer, value, type, location(object.line));
  }
}

void convertert::lower_statement(const rust_statementt &object)
{
  switch (object.op)
  {
  // `intrinsics::assume`: a false condition is undefined behaviour.
  case rust_opt::assume:
  {
    const auto [condition, condition_kind] = operand(object.lhs);
    if (condition_kind != rust_typet::boolean)
      invalid("condition must be bool");
    auto check = location(object.line);
    check.comment("assumption of intrinsics::assume violated");
    body.push_back(code_assert2tc(truth(condition), check));
    body.push_back(code_assume2tc(truth(condition), location(object.line)));
    return;
  }
  case rust_opt::write_bytes:
    write_bytes(object);
    return;
  case rust_opt::compare_bytes:
    compare_bytes(object);
    return;
  case rust_opt::float_bits:
    float_bits(object);
    return;
  case rust_opt::float_enclosure:
    float_enclosure(object);
    return;
  case rust_opt::read_unaligned:
  case rust_opt::write_unaligned:
    unaligned_access(object);
    return;
  case rust_opt::zero:
    zero_fill(object.dst, object.line);
    return;
  case rust_opt::union_aggregate:
  {
    const auto [union_value, union_type] = place(object.dst);
    union_aggregate(object, union_value, union_type);
    return;
  }
  case rust_opt::deref_check:
  {
    const auto [referent, referent_kind] = operand(object.lhs);
    body.push_back(code_expression2tc(referent, location(object.line)));
    return;
  }
  case rust_opt::dangling:
  {
    const expr2tc pointer = place(object.dst).first;
    body.push_back(code_assign2tc(
      pointer,
      dangling(alignment_value(operand(object.lhs).first), pointer->type),
      location(object.line)));
    return;
  }
  case rust_opt::non_null:
  {
    const auto [pointer, pointer_kind] = operand(object.lhs);
    auto check = location(object.line);
    constexpr std::array what = {
      "null reference or box", "swap of a null pointer"};
    check.comment(what.at(object.variant));
    body.push_back(code_assert2tc(
      notequal2tc(address(pointer), gen_zero(size_type2())), check));
    return;
  }
  case rust_opt::aligned:
    check_aligned(
      operand(object.lhs).first,
      object.variant,
      "zero-sized access through a misaligned pointer",
      location(object.line));
    return;
  case rust_opt::pointer_to_fn:
    pointer_to_fn(object);
    return;
  case rust_opt::valid_value:
    check_validity(object);
    return;
  case rust_opt::copy_nonoverlapping:
    unmodelled(object, "copy_nonoverlapping");
    return;
  case rust_opt::copy_checked:
    copy_checked(object, false);
    return;
  case rust_opt::swap_nonoverlapping:
    swap_nonoverlapping(object, false);
    return;
  case rust_opt::swap_overlapping:
    swap_nonoverlapping(object, true);
    return;
  case rust_opt::copy_overlapping:
    copy_checked(object, true);
    return;
  case rust_opt::valid_range:
    valid_range(object);
    return;
  case rust_opt::initialised_slice:
    initialised_slice(object);
    return;
  case rust_opt::has_tag:
    has_tag(object);
    return;
  case rust_opt::distinct_indices:
    distinct_indices(object);
    return;
  case rust_opt::nul_terminated:
    nul_terminated(object);
    return;
  case rust_opt::memrchr:
    memrchr(object);
    return;
  case rust_opt::count_chars:
    count_chars(object);
    return;
  case rust_opt::rc_raw:
    rc_raw(object);
    return;
  case rust_opt::rc_strong:
    rc_strong(object);
    return;
  case rust_opt::extent:
  {
    const expr2tc object_place = place(object.lhs).first;
    record_extent(
      address_of2tc(object_place->type, object_place),
      constant_int2tc(size_type2(), BigInt(object.variant)),
      location(object.line));
    return;
  }
  case rust_opt::box_raw:
    box_raw(object);
    return;
  case rust_opt::vec_raw:
    vec_raw(object);
    return;
  case rust_opt::live:
  case rust_opt::dead:
    storage(object);
    return;
  default:
    break;
  }
  const auto [dst, dst_type] = place(object.dst);
  const rust_typet dst_kind = kind(dst_type);
  const auto loc = location(object.line);
  rust_statementt value = object;
  value.op = wrapping(object.op);
  auto [rhs, rhs_kind] = expression(value, dst_type);
  if (rhs_kind == rust_typet::boolean)
    rhs = cast(type(rhs_kind), rhs);
  if (rhs_kind != dst_kind || rhs->type != dst->type)
    invalid("assignment type mismatch");
  switch (object.op)
  {
  case rust_opt::discriminant:
    check_payload(object.lhs, loc);
    break;
  case rust_opt::checked_add:
  case rust_opt::checked_sub:
  case rust_opt::checked_mul:
  {
    const auto &overflow = locals[index(object.overflow, locals.size())];
    if (kind(overflow.type) != rust_typet::boolean)
      invalid("assignment type mismatch");
    body.push_back(code_assign2tc(
      overflow.symbol, cast(overflow.symbol->type, overflow2tc(rhs)), loc));
    break;
  }
  case rust_opt::unchecked_add:
  case rust_opt::unchecked_sub:
  case rust_opt::unchecked_mul:
  {
    auto check = loc;
    check.comment("arithmetic overflow in an unchecked operation");
    const expr2tc no_overflow = not2tc(overflow2tc(rhs));
    body.push_back(code_assert2tc(no_overflow, check));
    body.push_back(code_assume2tc(no_overflow, loc));
    break;
  }
  case rust_opt::exact_div:
  case rust_opt::unchecked_div:
  case rust_opt::unchecked_rem:
  case rust_opt::unchecked_shl:
  case rust_opt::unchecked_shr:
    unchecked_precondition(object);
    break;
  case rust_opt::float_to_int_unchecked:
  {
    const expr2tc fits = float_fits(operand(object.lhs).first, dst->type);
    auto check = loc;
    check.comment("float_to_int_unchecked: NaN, infinity or out of range");
    body.push_back(code_assert2tc(fits, check));
    body.push_back(code_assume2tc(fits, loc));
    break;
  }
  // Only a u8 casts to char with `as`; core transmutes a u32 to char once it
  // has checked it, and an invalid char is undefined behaviour.
  case rust_opt::cast:
    if (
      dst_kind == rust_typet::char_ &&
      operand(object.lhs).second != rust_typet::u8)
    {
      auto check = loc;
      check.comment("transmute to an invalid char");
      body.push_back(code_assert2tc(valid_char(rhs), check));
      body.push_back(code_assume2tc(valid_char(rhs), loc));
    }
    [[fallthrough]];
  case rust_opt::fn_to_pointer:
    rhs = cast_address(operand(object.lhs).first, rhs);
    break;
  case rust_opt::ctlz_nonzero:
  case rust_opt::cttz_nonzero:
  {
    const expr2tc nonzero = notequal2tc(
      operand(object.lhs).first, gen_zero(operand(object.lhs).first->type));
    auto check = loc;
    check.comment("ctlz_nonzero or cttz_nonzero of zero");
    body.push_back(code_assert2tc(nonzero, check));
    body.push_back(code_assume2tc(nonzero, loc));
    break;
  }
  case rust_opt::offset_from:
    distance_precondition(object);
    break;
  case rust_opt::offset:
    if (!is_pointer_type(rhs->type) || !is_bv_type(operand(object.rhs).first))
      invalid("offset of a non-pointer or by a non-integer");
    check_offset_bounds(
      object.variant == 1,
      operand(object.lhs).first,
      rhs,
      operand(object.rhs).first,
      loc);
    break;
  // A spurious failure of a weak compare-exchange; lhs is a bool.
  case rust_opt::nondet:
    rhs = arbitrary_value(rhs->type, rhs_kind);
    break;
  default:
    rhs = clamp_or_select(object, rhs);
    break;
  }
  store(dst, rhs, loc);
}

// The value of a select or a saturating operation, from that of the operation
// it wraps; any other value is returned unchanged.
expr2tc convertert::clamp_or_select(
  const rust_statementt &object,
  const expr2tc &value) const
{
  switch (object.op)
  {
  case rust_opt::select:
  {
    validate_slice(object.operands);
    const expr2tc otherwise = operand(object.rhs).first;
    if (object.operands.size != 1 || otherwise->type != value->type)
      invalid("malformed select");
    const auto [condition, condition_kind] = operand(object.operands.data[0]);
    if (condition_kind != rust_typet::boolean)
      invalid("condition must be bool");
    return if2tc(value->type, truth(condition), value, otherwise);
  }
  case rust_opt::saturating_add:
  case rust_opt::saturating_sub:
  {
    const auto [rhs, kind] = operand(object.rhs);
    return if2tc(
      value->type,
      overflow2tc(value),
      saturation(object.op, rhs, is_signed(kind)),
      value);
  }
  default:
    return value;
  }
}

// StorageLive declares the local anew and StorageDead ends its lifetime, so
// a pointer to it fails the dereference check afterwards. The driver sends
// them only for plain locals. Without `unsafe` (variant 0) only a comparison of
// pointers can observe that a lifetime ended.
void convertert::storage(const rust_statementt &object)
{
  if (!object.variant && !identity)
    return;
  const expr2tc local = place(object.dst).first;
  const irep_idt name = to_symbol2t(local).get_symbol_name();
  auto loc = location(object.line);
  // MIR blocks are not nested scopes: a jump between them neither starts nor
  // ends a lifetime, and one StorageDead may serve several loop exits.
  loc.set("#unscoped", true);
  body.push_back(
    object.op == rust_opt::live
      ? code_decl2tc(local->type, name, expr2tc(), loc)
      : code_dead2tc(local->type, name, loc));
}

void convertert::zero_fill(const rust_operandt &object, size_t line)
{
  const auto dst = place(object).first;
  body.push_back(
    code_assign2tc(dst, gen_zero(dst->type, true), location(line)));
}

// A union value holds the bytes of the one field written; the others are
// unspecified, so the union starts as nondeterministic bytes. A `()` field
// writes none.
void convertert::union_aggregate(
  const rust_statementt &object,
  const expr2tc &dst,
  size_t type)
{
  const auto &info = mir.types.data[type];
  validate_slice(object.operands);
  // `MaybeUninit<T>` is a struct holding only `value` (rustc's field 1);
  // its `uninit` field (0) is a `()` that leaves the value unspecified.
  const bool maybe_uninit = info.kind == rust_typet::struct_;
  const size_t field =
    maybe_uninit ? 0 : index(object.variant, info.fields.size);
  if (object.operands.size != 1 || (maybe_uninit && object.variant > 1))
    invalid("union aggregate must write one field");
  const auto loc = location(object.line);
  const auto [member, member_kind] = operand(object.operands.data[0]);
  if (maybe_uninit && object.variant == 0)
  {
    if (member_kind != rust_typet::unit)
      invalid("aggregate field type mismatch");
    body.push_back(code_assign2tc(dst, gen_nondet(dst->type), loc));
    return;
  }
  const size_t member_type = info.fields.data[field];
  if (member_kind != kind(member_type) || member->type != types[member_type])
    invalid("aggregate field type mismatch");
  body.push_back(code_assign2tc(dst, gen_nondet(dst->type), loc));
  if (member_kind != rust_typet::unit)
    store(
      member2tc(member->type, dst, text(info.field_names.data[field])),
      member,
      loc);
}

void convertert::terminator(const rust_terminatort &object)
{
  const auto op = object.op;
  check_initialised(object);
  check_frozen(object.dst, object.line);
  switch (op)
  {
  case rust_opt::return_:
  {
    const auto &result = locals.front();
    pass_result(location(object.line));
    unfreeze(location(object.line));
    body.push_back(code_return2tc(
      kind(result.type) == rust_typet::unit ? expr2tc() : result.symbol,
      location(object.line)));
    return;
  }
  case rust_opt::unreachable:
  case rust_opt::panic:
  {
    auto loc = location(object.line);
    loc.user_provided(op == rust_opt::panic);
    loc.comment(
      op == rust_opt::panic ? text(object.message)
                            : "unreachable MIR block reached");
    body.push_back(code_assert2tc(gen_false_expr(), loc));
    body.push_back(code_assume2tc(gen_false_expr(), loc));
    return;
  }
  case rust_opt::slice_index_fail:
    slice_index_failure(object);
    return;
  case rust_opt::switch_:
  {
    const auto arg = operand(object.arg);
    if (arg.second != rust_typet::boolean && !is_integer(arg.second))
      invalid("switch on a non-integer");
    validate_slice(object.targets);
    for (size_t i = 0; i < object.targets.size; ++i)
    {
      const auto &target = object.targets.data[i];
      branch(
        target.target,
        equality2tc(arg.first, constant(arg.second, target.value, target.high)),
        object.line);
    }
    branch(object.otherwise, gen_true_expr(), object.line);
    return;
  }
  case rust_opt::goto_:
    break;
  case rust_opt::nondet:
  {
    const auto [dst, type] = place(object.dst);
    if (!is_scalar(kind(type)))
      invalid("nondet of a non-scalar");
    const auto loc = location(object.line);
    body.push_back(
      code_assign2tc(dst, arbitrary_value(dst->type, kind(type)), loc));
    if (kind(type) == rust_typet::char_)
      body.push_back(code_assume2tc(valid_char(dst), loc));
    break;
  }
  case rust_opt::zero:
    zero_fill(object.dst, object.line);
    break;
  case rust_opt::assert_:
  case rust_opt::assume:
  {
    const auto arg = operand(object.arg);
    if (arg.second != rust_typet::boolean)
      invalid("condition must be bool");
    expr2tc condition = truth(arg.first);
    if (op == rust_opt::assert_)
    {
      if (object.expected > 1)
        invalid("assert expected must be bool");
      if (!object.expected)
        condition = not2tc(condition);
      auto loc = location(object.line);
      loc.comment(text(object.message));
      body.push_back(code_assert2tc(condition, loc));
    }
    body.push_back(code_assume2tc(condition, location(object.line)));
    break;
  }
  case rust_opt::call:
  case rust_opt::call_indirect:
    call(object);
    break;
  case rust_opt::loop_invariant:
    loop_invariant(object);
    break;
  // See contract().
  case rust_opt::requires_:
  case rust_opt::ensures:
    break;
  case rust_opt::slice_eq:
    slice_equality(object);
    break;
  case rust_opt::box_new:
    box_new(object);
    break;
  case rust_opt::alloc:
  case rust_opt::alloc_zeroed:
  case rust_opt::realloc:
    allocation(object);
    break;
  case rust_opt::free_:
    deallocation(object);
    break;
  case rust_opt::length:
  {
    rust_statementt value{};
    value.op = op;
    value.line = object.line;
    value.dst = object.dst;
    value.lhs = object.arg;
    statement(value);
    break;
  }
  default:
    invalid("unknown terminator");
  }
  written(object.dst, object.line);
  receive_result(object);
  if (object.target == SIZE_MAX)
  {
    body.push_back(code_assume2tc(gen_false_expr(), location(object.line)));
    return;
  }
  branch(object.target, gen_true_expr(), object.line);
}

expr2tc convertert::assertion(
  const expr2tc &condition,
  const std::string &message,
  locationt loc)
{
  loc.user_provided(true);
  loc.comment(message);
  return code_assert2tc(condition, loc);
}

// The entry of the object `pointer` points into in the global array `id`.
expr2tc
convertert::object_entry(const std::string &id, const expr2tc &pointer) const
{
  return index2tc(
    size_type2(),
    symbol2tc(array_type2tc(size_type2(), expr2tc(), true), id),
    pointer_object2tc(pointer_type2(), pointer));
}

// The alignment in the layout that allocated the object `pointer` points into.
// Symex records an object's size but not this.
expr2tc convertert::allocated_alignment(const expr2tc &pointer) const
{
  return object_entry("c:@__ESBMC_alloc_align", pointer);
}

// The size in that layout, which is rustc's. The object can be larger, as the
// type it holds can be larger here.
expr2tc convertert::allocated_size(const expr2tc &pointer) const
{
  return object_entry("c:@__ESBMC_rust_layout_size", pointer);
}

// Whether `pointer` is the start of a live heap object allocated with `size`
// bytes.
expr2tc
convertert::allocation_start(const expr2tc &pointer, const expr2tc &size) const
{
  return and2tc(
    in_heap(pointer),
    and2tc(
      valid_object2tc(pointer),
      and2tc(
        equality2tc(allocated_size(pointer), size),
        equality2tc(
          typecast2tc(
            size_type2(), pointer_offset2tc(signed_size_type2(), pointer)),
          gen_zero(size_type2())))));
}

// `GlobalAlloc::dealloc` and `realloc`: "layout is the same layout that was
// used to allocate that block of memory".
void convertert::check_layout(
  const expr2tc &pointer,
  const expr2tc &size,
  const expr2tc &align,
  const locationt &loc)
{
  body.push_back(assertion(
    equality2tc(allocated_size(pointer), size),
    "the layout's size differs from the allocation's",
    loc));
  body.push_back(assertion(
    equality2tc(allocated_alignment(pointer), align),
    "the layout's alignment differs from the allocation's",
    loc));
}

// The bytes from the start of the object `pointer` points into that no other
// live object shares; 0 if unknown.
expr2tc convertert::extent(const expr2tc &pointer) const
{
  return object_entry("c:@__ESBMC_rust_extent", pointer);
}

expr2tc convertert::within_extent(const expr2tc &pointer) const
{
  const expr2tc offset =
    typecast2tc(size_type2(), pointer_offset2tc(signed_size_type2(), pointer));
  return and2tc(valid_object2tc(pointer), lessthan2tc(offset, extent(pointer)));
}

void convertert::record_extent(
  const expr2tc &pointer,
  const expr2tc &size,
  const locationt &loc)
{
  if (identity)
    body.push_back(code_assign2tc(extent(pointer), size, loc));
}

// Whether a union can hold bytes that a write of one of its fields leaves
// uninitialised: those after a smaller field, and the field's padding.
void convertert::scan_unions()
{
  for (size_t i = 0; i < mir.types.size; ++i)
  {
    const auto &fields = mir.types.data[i].fields;
    if (kind(i) != rust_typet::union_)
      continue;
    for (size_t j = 0; j < fields.size; ++j)
    {
      const size_t field = fields.data[j];
      track_uninit |= type_byte_size(types[field]) < type_byte_size(types[i]);
    }
  }
}

// Whether some value of the type has padding.
bool convertert::has_padding(size_t type) const
{
  return !is_unsized(kind(type)) && !type_byte_size(types[type]).is_zero() &&
         holds_data(
           type,
           gen_zero(size_type2()),
           data_uset::value,
           symbol2tc(types[type], "value"));
}

// The types of the values in a value of the type, itself included, and with
// `pointees` those that can be reached from it through pointers.
std::set<size_t> convertert::parts(size_t type, bool pointees) const
{
  std::set<size_t> result;
  std::vector<size_t> next{type};
  while (!next.empty())
  {
    const size_t part = next.back();
    next.pop_back();
    if (!result.insert(part).second)
      continue;
    const auto &info = mir.types.data[part];
    if (
      info.kind == rust_typet::array || info.kind == rust_typet::slice ||
      (pointees && info.kind == rust_typet::reference))
      next.push_back(info.pointee);
    else if (info.kind != rust_typet::fn_pointer)
      next.insert(
        next.end(), info.fields.data, info.fields.data + info.fields.size);
  }
  return result;
}

// The type of what a value of the type consists of: the elements of an array,
// or the only field of a wrapper such as `UnsafeCell`.
size_t convertert::content(size_t type) const
{
  const auto &info = mir.types.data[type];
  if (info.kind == rust_typet::array || info.kind == rust_typet::slice)
    return content(info.pointee);
  const std::span<const size_t> fields(info.fields.data, info.fields.size);
  const auto fills = [&](size_t field) {
    return type_byte_size(types[field]) == type_byte_size(types[type]);
  };
  const auto field = std::ranges::find_if(fields, fills);
  return info.kind == rust_typet::struct_ && field != fields.end()
           ? content(*field)
           : type;
}

// The types of the values that can be read or written through a cast of a
// pointer from one pointee to another: those there and, if the cast may change
// the type of a pointer there, those behind that pointer. rustc's null check of
// each raw pointer that is dereferenced is a cast too.
std::set<size_t> convertert::exposed_by(const castt &cast) const
{
  const auto &[from, to] = cast;
  if (from && to && content(*from) == content(*to))
    return {};
  const auto holds_pointer = [this](const std::optional<size_t> &type) {
    return type && std::ranges::any_of(parts(*type, false), [this](size_t t) {
             return kind(t) == rust_typet::reference;
           });
  };
  const bool inner = holds_pointer(from) && holds_pointer(to);
  std::set<size_t> result;
  for (const auto &type : {from, to})
    if (type)
      result.merge(parts(*type, inner));
  return result;
}

void convertert::find_exposed_padding(const std::set<castt> &casts)
{
  leaves_padding.assign(types.size(), false);
  if (!mir.is_unsafe)
    return;
  std::set<size_t> exposed;
  for (size_t i = 0; i < types.size(); ++i)
    if (kind(i) == rust_typet::union_)
      exposed.merge(parts(i, false));
  for (const castt &cast : casts)
    exposed.merge(exposed_by(cast));
  std::erase_if(exposed, [this](size_t t) { return !has_padding(t); });
  for (size_t i = 0; i < types.size(); ++i)
    leaves_padding[i] = std::ranges::any_of(
      parts(i, false), [&](size_t t) { return exposed.contains(t); });
  track_uninit |= !exposed.empty();
}

std::optional<size_t> convertert::pointee(const rust_operandt &pointer) const
{
  if (pointer.is_local != 1)
    return std::nullopt;
  const auto &info = mir.types.data[place(pointer).second];
  if (info.kind != rust_typet::reference)
    return std::nullopt;
  return info.pointee;
}

// Collects what the lowering of a statement needs to know of all the others.
void convertert::scan_statements()
{
  std::set<castt> casts;
  for (size_t i = 0; i < mir.functions.size; ++i)
  {
    const auto &function = mir.functions.data[i];
    track_frozen |= function.frozen.size != 0;
    locals.clear();
    for (size_t j = 0; j < function.locals.size; ++j)
    {
      const size_t type = type_index(function.locals.data[j].type);
      locals.push_back({type, symbol2tc(types[type], ""), false});
    }
    const auto &blocks = function.blocks;
    for (size_t j = 0; j < blocks.size; ++j)
    {
      const auto &statements = blocks.data[j].statements;
      const rust_opt end = blocks.data[j].terminator.op;
      track_uninit |=
        mir.is_unsafe &&
        (end == rust_opt::alloc || end == rust_opt::realloc ||
         (end == rust_opt::box_new && blocks.data[j].terminator.expected));
      std::for_each(
        statements.data,
        statements.data + statements.size,
        [this, &casts](const rust_statementt &s) {
          track_uninit |=
            mir.is_unsafe && s.op == rust_opt::union_aggregate && !s.variant;
          if (s.op == rust_opt::cast)
            casts.emplace(pointee(s.lhs), pointee(s.dst));
          identity |= s.op == rust_opt::offset_from && s.variant == 2;
          fn_to_pointer |= s.op == rust_opt::fn_to_pointer;
          wrapping_offset |= s.op == rust_opt::offset && !s.variant;
          if (s.op == rust_opt::function_address)
            addressed.emplace(s.variant, index(s.overflow, types.size()));
        });
    }
  }
  find_exposed_padding(casts);
}

// Whether `pointer` points into a function. Only a cast of a fn pointer makes
// one of any other type.
expr2tc convertert::into_function(const expr2tc &pointer) const
{
  expr2tc result = gen_false_expr();
  for (const auto &[function, type] : addressed)
    result =
      or2tc(result, same_object2tc(pointer, function_address(function, type)));
  return result;
}

// The address of `pointer`. The solver layer asserts that a cast of a pointer
// into an object is not 0, which makes a path on which a wrapping offset
// reached address 0 infeasible, so then only the start of the object is cast.
expr2tc convertert::address(const expr2tc &pointer) const
{
  const type2tc size = size_type2();
  if (!wrapping_offset)
    return typecast2tc(size, pointer);
  const type2tc byte_pointer = pointer_type2tc(get_uint8_type());
  const expr2tc offset = pointer_offset2tc(signed_size_type2(), pointer);
  const expr2tc start =
    sub2tc(byte_pointer, typecast2tc(byte_pointer, pointer), offset);
  return add2tc(size, typecast2tc(size, start), typecast2tc(size, offset));
}

// `value`, the cast of `from`, unless that is the address of a function, which
// Rust leaves open: two casts of one function may differ and two functions may
// share an address. It is not null, and lies in the lower half of the address
// space on the supported targets.
expr2tc
convertert::cast_address(const expr2tc &from, const expr2tc &value) const
{
  if (!is_pointer_type(from) || !is_bv_type(value))
    return value;
  const expr2tc plain = wrapping_offset ? address(from) : value;
  if (!fn_to_pointer)
    return plain;
  const type2tc &t = value->type;
  const expr2tc one = gen_one(t);
  const expr2tc nonzero = add2tc(t, one, lshr2tc(t, gen_nondet(t), one));
  const expr2tc at_start = equality2tc(
    pointer_offset2tc(signed_size_type2(), from),
    gen_zero(signed_size_type2()));
  return if2tc(
    t, into_function(from), if2tc(t, at_start, nonzero, gen_nondet(t)), plain);
}

// A fn pointer that is not a function's address, or is called with another
// signature, is undefined behaviour. The types are compared as Rust's.
void convertert::pointer_to_fn(const rust_statementt &object)
{
  const auto [dst, dst_type] = place(object.dst);
  const auto [pointer, pointer_kind] = operand(object.lhs);
  if (!is_pointer_type(pointer) || kind(dst_type) != rust_typet::fn_pointer)
    invalid("malformed fn pointer transmute");
  expr2tc valid = gen_false_expr();
  for (const auto &[function, type] : addressed)
    if (type == dst_type)
      valid = or2tc(
        valid,
        equality2tc(
          pointer, cast(pointer->type, function_address(function, type))));
  const auto loc = location(object.line);
  auto check = loc;
  check.comment("transmute to a fn pointer of no function of its type");
  body.push_back(code_assert2tc(valid, check));
  body.push_back(code_assume2tc(valid, loc));
  body.push_back(code_assign2tc(dst, cast(dst->type, pointer), loc));
}

// Records the size and alignment of the layout `pointer` was allocated with.
void convertert::record_layout(
  const expr2tc &pointer,
  const expr2tc &size,
  const expr2tc &align,
  const locationt &loc)
{
  body.push_back(code_assign2tc(allocated_size(pointer), size, loc));
  body.push_back(code_assign2tc(allocated_alignment(pointer), align, loc));
}

// The address of an empty static with the alignment `align` holds. There is one
// static per alignment: a single one would give every pointer the largest
// alignment any of them asks for. Above rustc's largest `repr(align)`, 2^29,
// the address has no known alignment.
expr2tc convertert::dangling(const expr2tc &align, const type2tc &pointer)
{
  if (!is_pointer_type(pointer))
    invalid("dangling non-pointer");
  const type2tc empty =
    array_type2tc(get_uint8_type(), gen_zero(size_type2()), false);
  expr2tc result;
  for (unsigned log2 = 0; log2 < 30; ++log2)
  {
    const BigInt bytes = BigInt::power2(log2);
    symbolt symbol;
    symbol.id = "rust::dangling::" + integer2string(bytes);
    symbol.name = symbol.id;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.lvalue = true;
    symbol.static_lifetime = true;
    typet type = migrate_type_back(empty);
    type.set("alignment", constant_exprt(bytes, size_type()));
    symbol.set_type(type);
    const expr2tc object = symbol2tc(empty, symbol.id);
    context.move(symbol);
    const expr2tc address = typecast2tc(pointer, address_of2tc(empty, object));
    result = is_nil_expr(result)
               ? address
               : if2tc(
                   pointer,
                   equality2tc(align, constant_int2tc(size_type2(), bytes)),
                   address,
                   result);
  }
  return result;
}

// The larger of `align` and `least`.
expr2tc at_least(const expr2tc &align, const BigInt &least)
{
  const expr2tc bound = constant_int2tc(align->type, least);
  return least <= 1
           ? align
           : if2tc(align->type, lessthan2tc(align, bound), bound, align);
}

// Box::new aborts when allocation fails, so its pointer is never null.
void convertert::box_new(const rust_terminatort &object)
{
  const auto [pointer, pointer_type] = place(object.dst);
  const type2tc content = pointee_of(pointer->type);
  const expr2tc value = object.expected ? expr2tc() : operand(object.arg).first;
  if (value && content != value->type)
    invalid("box of a mismatched type");
  validate_slice(object.args);
  if (object.args.size != 2)
    invalid("box without a size and an alignment");
  const expr2tc align = operand(object.args.data[1]).first;
  const auto loc = location(object.line);
  // As for a local, the lowered fields may need more than rustc's alignment.
  const expr2tc placed = at_least(align, alignment_of(content));
  // GOTO conversion turns a call of `malloc` into an allocation of the
  // type its sizeof measures, as it does for C.
  const expr2tc size = sizeof2tc(
    size_type2(),
    constant_int2tc(size_type2(), type_byte_size(content)),
    content);
  body.push_back(code_function_call2tc(
    pointer, malloc_function(), std::vector<expr2tc>{size, placed}, loc));
  body.push_back(code_assume2tc(
    notequal2tc(pointer, symbol2tc(pointer->type, "NULL")), loc));
  record_layout(pointer, operand(object.args.data[0]).first, align, loc);
  record_extent(
    pointer, constant_int2tc(size_type2(), BigInt(object.otherwise)), loc);
  if (value)
  {
    const expr2tc pointee_place = dereference2tc(content, pointer);
    body.push_back(code_assign2tc(pointee_place, value, loc));
    const size_t type = mir.types.data[pointer_type].pointee;
    copy_value(object.arg, pointer, type, loc);
    deinitialise_padding(
      followed_address(pointee_place, false), pointee_place, type, loc);
  }
  else if (track_uninit)
    allocate_tracked(pointer, gen_zero(size_type2()), loc);
}

// The most that the element type of a `RawVec` is larger than in rustc's layout
// (esbmc#12851): its buffer needs as much more than the bytes Rust asks for.
// Without `unsafe` code only the library sees an allocation's size; with it, an
// access past the end of a larger one would be missed. The same holds for the
// alignment of that type, which is then at least its lowered one.
void convertert::find_heap_scale()
{
  if (mir.is_unsafe)
    return;
  for (size_t i = 0; i < mir.types.size; ++i)
  {
    const auto &info = mir.types.data[i];
    if (info.kind != rust_typet::struct_ || !info.discriminants.size)
      continue;
    const size_t element = type_index(info.discriminants.data[0]);
    const BigInt natural = alignment_of(types[element]);
    if (natural > BigInt(mir.types.data[element].align))
      heap_align = std::max(heap_align, natural);
    const BigInt size = mir.types.data[element].size;
    if (!size.is_zero())
      heap_scale = std::max(
        heap_scale, (type_byte_size(types[element]) + size - BigInt(1)) / size);
  }
}

expr2tc convertert::heap_size(const expr2tc &size) const
{
  return heap_scale == 1
           ? size
           : mul2tc(size->type, size, constant_int2tc(size->type, heap_scale));
}

// Allocation by the global allocator never fails here, as for a box.
void convertert::allocation(const rust_terminatort &object)
{
  validate_slice(object.args);
  if (!object.args.size)
    invalid("allocation without an alignment");
  const expr2tc pointer = place(object.dst).first;
  if (!is_pointer_type(pointer->type))
    invalid("allocation into a non-pointer");
  const auto loc = location(object.line);
  const expr2tc size = operand(object.arg).first;
  const expr2tc align =
    alignment_value(operand(object.args.data[object.args.size - 1]).first);
  std::vector<expr2tc> arguments;
  // The size in the new layout.
  expr2tc requested = size;
  // Whether a reallocation keeps the tracked byte.
  expr2tc moved;
  std::string name = "malloc";
  // The global allocator's contract: a layout of size zero is undefined
  // behaviour, and a reallocation names the layout of the allocation.
  if (object.op == rust_opt::realloc)
  {
    if (object.args.size != 3)
      invalid("realloc takes a pointer, two sizes and an alignment");
    name = "realloc";
    requested = operand(object.args.data[0]).first;
    body.push_back(assertion(
      notequal2tc(requested, gen_zero(requested->type)),
      "realloc to a zero size",
      loc));
    check_layout(size, operand(object.args.data[1]).first, align, loc);
    arguments.push_back(size);
    arguments.push_back(heap_size(requested));
    if (track_uninit)
    {
      moved = arbitrary(get_bool_type(), loc);
      body.push_back(
        code_assign2tc(moved, tracked_within(size, requested), loc));
    }
  }
  else
  {
    body.push_back(assertion(
      notequal2tc(size, gen_zero(size->type)), "alloc of a zero size", loc));
    arguments.push_back(heap_size(size));
  }
  const expr2tc bytes = arguments.back();
  if (bytes->type != size_type2())
    invalid("allocation size");
  arguments.push_back(at_least(align, heap_align));
  body.push_back(
    code_function_call2tc(pointer, allocation_function(name), arguments, loc));
  body.push_back(code_assume2tc(
    notequal2tc(pointer, symbol2tc(pointer->type, "NULL")), loc));
  record_layout(pointer, requested, align, loc);
  record_extent(pointer, bytes, loc);
  if (track_uninit && object.op != rust_opt::alloc_zeroed)
  {
    if (moved)
      track(moved, pointer, tracked_offset(), loc);
    allocate_tracked(
      pointer,
      moved ? operand(object.args.data[1]).first : gen_zero(size_type2()),
      loc);
  }
  if (object.op != rust_opt::alloc_zeroed)
    return;
  // The size given to `malloc`, by which symex knows that the fill covers the
  // object and needs no loop.
  body.push_back(code_function_call2tc(
    expr2tc(),
    memset_function(),
    std::vector<expr2tc>{
      typecast2tc(pointer_type2tc(get_empty_type()), pointer),
      gen_zero(int_type2()),
      bytes},
    loc));
}

// The driver frees only the pointer a box holds; a box of a slice holds the
// slice struct, whose data pointer addresses the allocation. The arguments are
// the size and alignment of the layout given to the global allocator's
// `dealloc`, by the caller or by the drop of a box.
void convertert::deallocation(const rust_terminatort &object)
{
  expr2tc pointer = operand(object.arg).first;
  if (is_struct_type(pointer->type))
    pointer =
      member2tc(to_struct_type(pointer->type).members[0], pointer, "data");
  const auto loc = location(object.line);
  validate_slice(object.args);
  if (object.args.size == 2)
    check_layout(
      pointer,
      operand(object.args.data[0]).first,
      alignment_value(operand(object.args.data[1]).first),
      loc);
  else if (object.args.size)
    invalid("dealloc takes a pointer, a size and an alignment");
  body.push_back(code_free2tc(pointer, loc));
}

// core's slice_index_fail(start, end, len) panics with the message of the
// first of these conditions that holds, and otherwise with the last one
// (an inclusive range ending at len).
void convertert::slice_index_failure(const rust_terminatort &object)
{
  validate_slice(object.args);
  if (object.args.size != 2)
    invalid("slice_index_fail takes a start, an end and a length");
  const auto [start, start_kind] = operand(object.arg);
  const auto [end, end_kind] = operand(object.args.data[0]);
  const auto [len, len_kind] = operand(object.args.data[1]);
  if (
    start_kind != rust_typet::u64 || end_kind != rust_typet::u64 ||
    len_kind != rust_typet::u64)
    invalid("slice_index_fail bounds must be usize");
  const std::string end_message =
    "range end index {} out of range for slice of length {}";
  const std::array<std::pair<expr2tc, std::string>, 4> failures{
    {{greaterthan2tc(start, len),
      "range start index {} out of range for slice of length {}"},
     {greaterthan2tc(end, len), end_message},
     {greaterthan2tc(start, end), "slice index starts at {} but ends at {}"},
     {gen_true_expr(), end_message}}};
  for (const auto &[condition, message] : failures)
  {
    auto loc = location(object.line);
    loc.user_provided(true);
    loc.comment(message);
    body.push_back(code_assert2tc(not2tc(condition), loc));
    body.push_back(code_assume2tc(not2tc(condition), loc));
  }
}

// Two slices are equal when their lengths are and every pair of elements is;
// the loop stops at the first difference, as core's does.
void convertert::slice_equality(const rust_terminatort &object)
{
  validate_slice(object.args);
  if (object.args.size != 2)
    invalid("slice equality takes two slices and an index");
  const auto [result, result_type] = place(object.dst);
  const auto [index, index_type] = place(object.args.data[1]);
  const expr2tc lhs = operand(object.arg).first;
  const expr2tc rhs = operand(object.args.data[0]).first;
  if (
    kind(result_type) != rust_typet::boolean ||
    kind(index_type) != rust_typet::u64 || lhs->type != rhs->type ||
    !is_struct_type(lhs->type))
    invalid("slice equality type mismatch");
  const auto &members = to_struct_type(lhs->type).members;
  if (members.size() != 2 || !is_pointer_type(members[0]))
    invalid("slice equality of a non-slice");
  const type2tc element = pointee_of(members[0]);
  const auto len = [](const expr2tc &slice) {
    return member2tc(size_type2(), slice, "len");
  };
  const auto at = [&](const expr2tc &slice) {
    const expr2tc data = member2tc(members[0], slice, "data");
    return dereference2tc(element, add2tc(members[0], data, index));
  };
  const auto loc = location(object.line);
  const std::string label =
    "slice_eq" + std::to_string(object.args.data[1].value);
  body.push_back(code_assign2tc(
    result, cast(result->type, equality2tc(len(lhs), len(rhs))), loc));
  // core compares slices of equal length by `compare_bytes`, which reads all
  // their bytes, except those of floats.
  const bool bytewise = !is_floatbv_type(element);
  const expr2tc bytes = mul2tc(
    size_type2(),
    len(lhs),
    constant_int2tc(size_type2(), type_byte_size(element)));
  if (bytewise)
    for (const expr2tc &slice : {lhs, rhs})
      check_initialised(
        and2tc(
          truth(result),
          tracked_within(member2tc(members[0], slice, "data"), bytes)),
        loc);
  body.push_back(code_assign2tc(index, gen_zero(size_type2()), loc));
  body.push_back(
    code_label2tc(label, code_block2tc(std::vector<expr2tc>{}), loc));
  body.push_back(code_ifthenelse2tc(
    or2tc(not2tc(truth(result)), greaterthanequal2tc(index, len(lhs))),
    code_goto2tc(label + "_end", loc),
    expr2tc(),
    loc));
  if (!bytewise)
    for (const expr2tc &slice : {lhs, rhs})
      check_element(at(slice), loc);
  body.push_back(code_assign2tc(
    result, cast(result->type, equality2tc(at(lhs), at(rhs))), loc));
  body.push_back(code_assign2tc(
    index, add2tc(size_type2(), index, gen_one(size_type2())), loc));
  body.push_back(code_goto2tc(label, loc));
  body.push_back(
    code_label2tc(label + "_end", code_block2tc(std::vector<expr2tc>{}), loc));
}

// A direct call names the callee's symbol; a call through a fn pointer
// dereferences it, and symbolic execution calls each function it may hold.
void convertert::call(const rust_terminatort &object)
{
  std::vector<size_t> parameters;
  size_t result;
  expr2tc function;
  if (object.op != rust_opt::call_indirect)
  {
    const size_t callee = index(object.callee, mir.functions.size);
    const auto &input = mir.functions.data[callee];
    for (size_t i = 1; i <= input.arg_count; ++i)
      parameters.push_back(type_index(input.locals.data[i].type));
    result = type_index(input.locals.data[0].type);
    function = symbol2tc(signatures[callee], ids[callee]);
  }
  else
  {
    const auto [pointer, pointer_type] = place(object.arg);
    const auto &info = mir.types.data[pointer_type];
    if (info.kind != rust_typet::fn_pointer)
      invalid("call through a non-fn-pointer");
    parameters.assign(info.fields.data, info.fields.data + info.fields.size);
    result = info.pointee;
    function = dereference2tc(to_pointer_type(pointer->type).subtype, pointer);
  }
  validate_slice(object.args);
  if (object.args.size != parameters.size())
    invalid("argument count mismatch");
  std::vector<expr2tc> args;
  for (size_t i = 0; i < object.args.size; ++i)
  {
    const auto [arg, arg_kind] = operand(object.args.data[i]);
    if (arg_kind != kind(parameters[i]) || arg->type != types[parameters[i]])
      invalid("argument type mismatch");
    args.push_back(arg);
  }
  const auto [dst, dst_type] = place(object.dst);
  if (kind(dst_type) != kind(result) || dst->type != types[result])
    invalid("call result type mismatch");
  pass_arguments(object);
  body.push_back(code_function_call2tc(
    kind(dst_type) == rust_typet::unit ? expr2tc() : dst,
    function,
    args,
    location(object.line)));
}

// `function` and what it calls, directly or not. With `addressed`, also the
// functions whose address one of them takes, which it may call indirectly.
std::set<size_t>
reachable(const rust_mirt &mir, size_t function, bool addressed)
{
  std::set<size_t> visited;
  std::vector<size_t> work{function};
  while (!work.empty())
  {
    const size_t which = work.back();
    work.pop_back();
    if (which >= mir.functions.size || !visited.insert(which).second)
      continue;
    const auto &blocks = mir.functions.data[which].blocks;
    for (const auto &block : std::span(blocks.data, blocks.size))
    {
      if (block.terminator.op == rust_opt::call)
        work.push_back(block.terminator.callee);
      for (const auto &s :
           std::span(block.statements.data, block.statements.size))
        if (addressed && s.op == rust_opt::function_address)
          work.push_back(s.variant);
    }
  }
  return visited;
}

// Whether a statement of `body` satisfies `property`.
template <typename Property>
bool any_statement(const rust_functiont &body, const Property &property)
{
  return std::ranges::any_of(
    std::span(body.blocks.data, body.blocks.size), [&](const auto &block) {
      return std::ranges::any_of(
        std::span(block.statements.data, block.statements.size), property);
    });
}

// Whether running `function` may change memory other than its own locals or its
// callees'. A write through a pointer counts, wherever it points.
bool may_write_memory(const rust_mirt &mir, size_t function)
{
  const auto effect = [](rust_opt op) {
    switch (op)
    {
    case rust_opt::call_indirect:
    case rust_opt::box_new:
    case rust_opt::free_:
    case rust_opt::alloc:
    case rust_opt::realloc:
    case rust_opt::alloc_zeroed:
    case rust_opt::write_bytes:
    case rust_opt::copy_nonoverlapping:
    case rust_opt::copy_checked:
    case rust_opt::copy_overlapping:
    case rust_opt::write_unaligned:
    case rust_opt::swap_nonoverlapping:
    case rust_opt::swap_overlapping:
      return true;
    default:
      return false;
    }
  };
  for (const size_t which : reachable(mir, function, false))
  {
    const auto &body = mir.functions.data[which];
    const auto writes = [&](const auto &object) {
      const auto &dst = object.dst;
      const std::span path(dst.projection.data, dst.projection.size);
      return effect(object.op) ||
             (dst.is_local && dst.value < body.locals.size &&
              body.locals.data[dst.value].is_static == 2) ||
             std::ranges::any_of(path, [](const rust_projectiont &step) {
               return step.kind == rust_projection_kindt::deref;
             });
    };
    if (
      any_statement(body, writes) ||
      std::ranges::any_of(
        std::span(body.blocks.data, body.blocks.size),
        [&](const auto &block) { return writes(block.terminator); }))
      return true;
  }
  return false;
}

// GOTO conversion turns the call into a LOOP_INVARIANT instruction. The pass
// that reads it moves the closure's call along with each check of the result,
// so it must directly precede this one.
void convertert::loop_invariant(const rust_terminatort &object)
{
  if (may_write_memory(mir, index(object.callee, mir.functions.size)))
    throw std::runtime_error(
      "unsupported Rust loop invariant that may write memory at line " +
      std::to_string(object.line));
  if (!config.options.loop_invariants_used())
    return;
  call(object);
  const auto [holds, type] = place(object.dst);
  if (kind(type) != rust_typet::boolean)
    invalid("condition must be bool");
  const type2tc signature = code_type2tc(
    std::vector<type2tc>{get_bool_type()},
    get_empty_type(),
    std::vector<irep_idt>{"invariant"},
    false);
  body.push_back(code_function_call2tc(
    expr2tc(),
    library_function("__ESBMC_loop_invariant", signature),
    std::vector<expr2tc>{truth(holds)},
    location(object.line)));
}

[[noreturn]] void unsupported_clause(const std::string &what, size_t line)
{
  throw std::runtime_error(
    "unsupported Rust contract clause " + what + " at line " +
    std::to_string(line));
}

// A value with the locals in it replaced by what they hold. A reference to a
// local is the address of its value, as nothing evaluated here writes through
// one. Nothing is simplified: that could change the operation whose overflow an
// overflow2t asks for.
expr2tc convertert::evaluate(const expr2tc &value, const valuest &values) const
{
  if (is_nil_expr(value))
    return value;
  if (is_symbol2t(value))
  {
    const auto held = values.find(to_symbol2t(value).thename);
    return held == values.end() ? value : held->second;
  }
  expr2tc result = value->clone();
  result->Foreach_operand(
    [&](expr2tc &operand) { operand = evaluate(operand, values); });
  if (is_dereference2t(result))
  {
    const expr2tc &pointer = to_dereference2t(result).value;
    if (
      is_address_of2t(pointer) &&
      to_address_of2t(pointer).ptr_obj->type == result->type)
      return to_address_of2t(pointer).ptr_obj;
  }
  if (is_member2t(result))
  {
    const member2t &member = to_member2t(result);
    const auto number = struct_union_get_component_number(
      member.source_value->type, member.member);
    if (is_constant_struct2t(member.source_value) && number)
      return to_constant_struct2t(member.source_value)
        .datatype_members[*number];
  }
  return result;
}

using sizest = std::map<const expr2t *, uint64_t>;

// The nodes of a value written out as a tree, as the passes after this one walk
// it, or more than `limit`.
uint64_t tree_size(const expr2tc &value, uint64_t limit, sizest &sizes)
{
  if (is_nil_expr(value))
    return 0;
  const auto known = sizes.find(value.get());
  if (known != sizes.end())
    return known->second;
  uint64_t size = 1;
  value->foreach_operand([&](const expr2tc &operand) {
    if (size <= limit)
      size += tree_size(operand, limit, sizes);
  });
  return sizes[value.get()] = size;
}

void check_size(const expr2tc &value, size_t line)
{
  constexpr uint64_t limit = 10000;
  sizest sizes;
  if (tree_size(value, limit, sizes) > limit)
    unsupported_clause("that is too large", line);
}

// Whether a statement only assigns to a local a value that expression() and
// clamp_or_select() give, without a check.
bool is_pure(const rust_statementt &object)
{
  switch (object.op)
  {
  case rust_opt::use:
  case rust_opt::cast:
  case rust_opt::add:
  case rust_opt::sub:
  case rust_opt::mul:
  case rust_opt::div:
  case rust_opt::rem:
  case rust_opt::eq:
  case rust_opt::ne:
  case rust_opt::lt:
  case rust_opt::le:
  case rust_opt::gt:
  case rust_opt::ge:
  case rust_opt::checked_add:
  case rust_opt::checked_sub:
  case rust_opt::checked_mul:
  case rust_opt::saturating_add:
  case rust_opt::saturating_sub:
  case rust_opt::shl:
  case rust_opt::shr:
  case rust_opt::bitand_:
  case rust_opt::bitor_:
  case rust_opt::bitxor_:
  case rust_opt::neg:
  case rust_opt::not_:
  case rust_opt::ref:
  case rust_opt::aggregate:
  case rust_opt::discriminant:
  case rust_opt::cmp:
  case rust_opt::select:
  case rust_opt::ctlz:
  case rust_opt::cttz:
  case rust_opt::ctpop:
  case rust_opt::bswap:
  case rust_opt::bitreverse:
  case rust_opt::rotate_left:
  case rust_opt::rotate_right:
  case rust_opt::float_abs:
  case rust_opt::sqrt:
  case rust_opt::mul_add:
  case rust_opt::round_to_integral:
  case rust_opt::copysign:
    return object.dst.is_local == 1 && !object.dst.projection.size;
  default:
    return false;
  }
}

// Whether a statement only says something of the storage of a local.
bool is_bookkeeping(const rust_statementt &object)
{
  return object.op == rust_opt::live || object.op == rust_opt::dead ||
         object.op == rust_opt::extent;
}

// Whether a value of a scalar type, which may hold any bits, is valid.
expr2tc valid_scalar(const expr2tc &value, rust_typet kind)
{
  if (kind == rust_typet::char_)
    return valid_char(value);
  if (kind == rust_typet::boolean && !is_bool_type(value))
    return lessthanequal2tc(value, gen_one(value->type));
  return gen_true_expr();
}

// Runs a statement on `values`. Returns whether what it checks holds.
expr2tc
convertert::evaluate(const rust_statementt &object, valuest &values) const
{
  if (is_bookkeeping(object))
    return gen_true_expr();
  if (object.op == rust_opt::valid_value && !object.variant)
  {
    const auto [value, kind] = operand(object.lhs);
    if (is_scalar(kind))
      return evaluate(valid_scalar(value, kind), values);
    // A reference made here, such as a capture, refers to a live value.
    if (is_address_of2t(evaluate(value, values)))
      return gen_true_expr();
  }
  if (!is_pure(object))
    unsupported_clause("that is not a pure expression", object.line);
  const auto [dst, type] = place(object.dst);
  // Of what evaluates here, only a raw pointer may be read after its pointee
  // was assigned again. Only its type has no niche.
  const auto &info = mir.types.data[type];
  if (info.kind == rust_typet::reference && !info.validity.size)
    unsupported_clause("with a raw pointer", object.line);
  rust_statementt operation = object;
  operation.op = wrapping(object.op);
  expr2tc result = expression(operation, type).first;
  if (kind(type) == rust_typet::boolean)
    result = cast(types[type], result);
  if (result->type != dst->type)
    invalid("assignment type mismatch");
  const expr2tc value = evaluate(clamp_or_select(object, result), values);
  switch (object.op)
  {
  case rust_opt::cast:
    // lower_statement() checks such a cast.
    if (
      kind(type) == rust_typet::char_ &&
      operand(object.lhs).second != rust_typet::u8)
      unsupported_clause("with a conversion to char", object.line);
    break;
  case rust_opt::checked_add:
  case rust_opt::checked_sub:
  case rust_opt::checked_mul:
  {
    const expr2tc &flag = locals[index(object.overflow, locals.size())].symbol;
    values[to_symbol2t(flag).thename] =
      evaluate(cast(flag->type, overflow2tc(result)), values);
    break;
  }
  default:
    break;
  }
  values[to_symbol2t(dst).thename] = value;
  return gen_true_expr();
}

outcomet either(const expr2tc &guard, const outcomet &yes, const outcomet &no)
{
  const expr2tc returns =
    if2tc(get_bool_type(), guard, yes.returns, no.returns);
  // A path that panics, or that returns `()`, has no result.
  if (is_nil_expr(no.result))
    return {returns, yes.result};
  if (is_nil_expr(yes.result))
    return {returns, no.result};
  return {returns, if2tc(yes.result->type, guard, yes.result, no.result)};
}

outcomet convertert::evaluate_switch(
  const rust_functiont &input,
  const rust_terminatort &object,
  const valuest &values)
{
  const auto [arg, arg_kind] = operand(object.arg);
  const expr2tc value = evaluate(arg, values);
  check_size(value, object.line);
  validate_slice(object.targets);
  std::vector<std::pair<expr2tc, size_t>> cases;
  size_t last = object.otherwise;
  for (const auto &target : std::span(object.targets.data, object.targets.size))
  {
    expr2tc guard =
      equality2tc(value, constant(arg_kind, target.value, target.high));
    simplify(guard);
    if (is_false(guard))
      continue;
    if (is_true(guard))
    {
      last = target.target;
      break;
    }
    cases.emplace_back(guard, target.target);
  }
  outcomet result = evaluate_block(input, last, values);
  for (const auto &[guard, target] : std::views::reverse(cases))
    result = either(guard, evaluate_block(input, target, values), result);
  return result;
}

// Runs a function from a block on. Each path is followed to its end; the budget
// bounds their number and the iterations of a loop.
outcomet convertert::evaluate_block(
  const rust_functiont &input,
  size_t b,
  valuest values)
{
  const auto &lowered = input.blocks.data[index(b, input.blocks.size)];
  const auto &end = lowered.terminator;
  if (!clause_budget)
    unsupported_clause("that loops or has too many paths", end.line);
  --clause_budget;
  validate_slice(lowered.statements);
  expr2tc returns = gen_true_expr();
  for (size_t i = 0; i < lowered.statements.size; ++i)
    returns = and2tc(returns, evaluate(lowered.statements.data[i], values));
  switch (end.op)
  {
  case rust_opt::return_:
  {
    const auto result = values.find(to_symbol2t(locals[0].symbol).thename);
    return {returns, result == values.end() ? expr2tc() : result->second};
  }
  case rust_opt::panic:
    return {gen_false_expr(), expr2tc()};
  case rust_opt::switch_:
  {
    outcomet rest = evaluate_switch(input, end, values);
    rest.returns = and2tc(returns, rest.returns);
    return rest;
  }
  case rust_opt::goto_:
    break;
  case rust_opt::assert_:
  {
    const expr2tc condition = truth(evaluate(operand(end.arg).first, values));
    returns = and2tc(returns, end.expected ? condition : not2tc(condition));
    break;
  }
  case rust_opt::call:
  {
    validate_slice(end.args);
    std::vector<expr2tc> args;
    args.reserve(end.args.size);
    for (size_t i = 0; i < end.args.size; ++i)
      args.push_back(evaluate(operand(end.args.data[i]).first, values));
    const outcomet call = evaluate(end.callee, args);
    if (end.target == SIZE_MAX || end.dst.projection.size)
      unsupported_clause("with an unsupported call", end.line);
    returns = and2tc(returns, call.returns);
    if (!is_nil_expr(call.result))
      values[to_symbol2t(place(end.dst).first).thename] = call.result;
    break;
  }
  default:
    unsupported_clause("that is not a pure expression", end.line);
  }
  outcomet rest = evaluate_block(input, end.target, std::move(values));
  rest.returns = and2tc(returns, rest.returns);
  return rest;
}

outcomet convertert::evaluate(size_t which, const std::vector<expr2tc> &args)
{
  const auto &input = mir.functions.data[index(which, mir.functions.size)];
  if (args.size() != input.arg_count)
    invalid("argument count mismatch");
  std::vector<localt> callee;
  for (size_t i = 0; i < input.locals.size; ++i)
  {
    const auto &local = input.locals.data[i];
    const size_t type = type_index(local.type);
    callee.push_back(
      {type,
       symbol2tc(types[type], local_id(ids[which], i, text(local.name))),
       false});
  }
  valuest values;
  for (size_t i = 0; i < args.size(); ++i)
    values[to_symbol2t(callee[i + 1].symbol).thename] = args[i];
  locals.swap(callee);
  const outcomet result = evaluate_block(input, 0, std::move(values));
  locals.swap(callee);
  return result;
}

// Whether a condition is a function of the symbols in `inputs`.
bool is_function_of(const expr2tc &value, const std::set<irep_idt> &inputs)
{
  if (is_nil_expr(value))
    return true;
  if (
    is_sideeffect2t(value) || is_dereference2t(value) ||
    is_address_of2t(value) ||
    (is_symbol2t(value) && !inputs.contains(to_symbol2t(value).thename)))
    return false;
  bool result = true;
  value->foreach_operand([&](const expr2tc &operand) {
    result = result && is_function_of(operand, inputs);
  });
  return result;
}

// A replaced call gets an arbitrary result and, as it stands for no write, must
// have none that its caller can see: the function gets no pointer and uses no
// static that can change, and so do its callees. As `unsafe` code can make a
// pointer from the bytes of a number, a crate with any may write through none.
void convertert::check_contract_function(size_t which, size_t line) const
{
  const auto &input = mir.functions.data[which];
  const auto fail = [&](const std::string &what) {
    throw std::runtime_error(
      "unsupported Rust contract of a function " + what + " at line " +
      std::to_string(line));
  };
  const auto type_of = [&](size_t local) {
    return type_index(input.locals.data[local].type);
  };
  const rust_typet result = kind(type_of(0));
  if (!is_scalar(result) && result != rust_typet::unit)
    fail("whose result is not a scalar");
  const auto is_pointer = [this](size_t part) {
    return kind(part) == rust_typet::reference || is_unsized(kind(part)) ||
           kind(part) == rust_typet::fn_pointer;
  };
  for (size_t i = 1; i <= input.arg_count; ++i)
    if (std::ranges::any_of(parts(type_of(i), false), is_pointer))
      fail("with a pointer in a parameter");
  if (mir.is_unsafe && may_write_memory(mir, which))
    fail("that may write memory in a crate with unsafe code");
  for (const size_t callee : reachable(mir, which, true))
  {
    const auto &body = mir.functions.data[callee];
    if (
      std::ranges::any_of(
        std::span(body.locals.data, body.locals.size),
        [](const rust_localt &local) {
          return local.is_static == 2 && !local.read_only;
        }))
      fail("that uses a static");
  }
}

bool is_clause(const rust_terminatort &object)
{
  return object.op == rust_opt::requires_ || object.op == rust_opt::ensures;
}

std::vector<rust_terminatort> convertert::contract_clauses(size_t which) const
{
  const auto &blocks = mir.functions.data[which].blocks;
  std::vector<rust_terminatort> clauses;
  for (const auto &block : std::span(blocks.data, blocks.size))
    if (is_clause(block.terminator))
      clauses.push_back(block.terminator);
  return clauses;
}

// A clause that panics does not hold.
expr2tc convertert::clause_condition(
  const rust_terminatort &clause,
  const valuest &values,
  const expr2tc &result)
{
  validate_slice(clause.args);
  if (clause.args.size != 1)
    invalid("malformed contract clause");
  std::vector<expr2tc> args{
    evaluate(operand(clause.args.data[0]).first, values)};
  if (clause.op == rust_opt::ensures)
    args.push_back(address_of2tc(result->type, result));
  clause_budget = 4096;
  const outcomet outcome = evaluate(clause.callee, args);
  if (is_nil_expr(outcome.result))
    return gen_false_expr();
  const expr2tc condition = and2tc(outcome.returns, truth(outcome.result));
  check_size(condition, clause.line);
  return condition;
}

// Passes the clauses at the start of a function to the shared contract pass,
// each as one condition over the parameters and `__ESBMC_return_value`.
void convertert::contract(size_t which)
{
  contract_line.reset();
  if (!config.options.contracts_enabled())
    return;
  const auto clauses = contract_clauses(which);
  if (clauses.empty())
    return;
  check_contract_function(which, clauses.front().line);
  const auto &input = mir.functions.data[which];
  const expr2tc result =
    symbol2tc(types[locals[0].type], "__ESBMC_return_value");
  // Nothing assigns the rounding mode, which a cast names.
  std::set<irep_idt> inputs{"__ESBMC_return_value", "c:@__ESBMC_rounding_mode"};
  for (size_t i = 1; i <= input.arg_count; ++i)
    inputs.insert(to_symbol2t(locals[i].symbol).thename);

  const type2tc signature = code_type2tc(
    std::vector<type2tc>{get_bool_type()},
    get_empty_type(),
    std::vector<irep_idt>{"condition"},
    false);
  const auto emit = [&](bool ensures, const expr2tc &condition, size_t line) {
    // The pass takes a cast of the result in a comparison for one that C's
    // implicit `int` added, and drops it. It does not look below a negation.
    body.push_back(code_function_call2tc(
      expr2tc(),
      library_function(
        ensures ? "__ESBMC_ensures" : "__ESBMC_requires", signature),
      std::vector<expr2tc>{not2tc(not2tc(condition))},
      location(line)));
  };

  // A clause is found only if what precedes it is a pure setup of closures.
  valuest values;
  size_t found = 0;
  std::set<size_t> visited;
  for (size_t b = 0; found < clauses.size();)
  {
    const auto &lowered = input.blocks.data[index(b, input.blocks.size)];
    const auto &end = lowered.terminator;
    const std::span statements(
      lowered.statements.data, lowered.statements.size);
    if (
      !visited.insert(b).second ||
      (!is_clause(end) && end.op != rust_opt::goto_) ||
      !std::ranges::all_of(statements, [](const rust_statementt &s) {
        return is_bookkeeping(s) || is_pure(s);
      }))
      unsupported_clause(
        "that is not at the start of its function", clauses[found].line);
    for (const auto &object : statements)
      evaluate(object, values);
    b = end.target;
    if (!is_clause(end))
      continue;
    const expr2tc condition = clause_condition(end, values, result);
    if (!is_function_of(condition, inputs))
      unsupported_clause("that is not a pure expression", end.line);
    emit(end.op == rust_opt::ensures, condition, end.line);
    ++found;
  }
  // A replaced call returns an arbitrary bit pattern.
  const size_t line = clauses.front().line;
  const expr2tc valid = valid_scalar(result, kind(locals[0].type));
  if (!is_true(valid))
    emit(true, valid, line);
  // The pass reports its checks at the location of the function.
  contract_line = line;
}

void convertert::add_function_symbol(
  const std::string &id,
  const type2tc &function_type,
  const expr2tc &value)
{
  symbolt symbol;
  symbol.id = id;
  symbol.name = id;
  symbol.mode = "C";
  symbol.module = "rust";
  symbol.set_type(function_type);
  symbol.set_value(value);
  if (context.move(symbol))
    invalid("duplicate function symbol " + id);
}

// Declared without a body on first use: GOTO conversion lowers its calls.
expr2tc convertert::malloc_function()
{
  return allocation_function("malloc");
}

// If `when` holds, each pointer lies in a live allocation or one past its end.
// Reading the byte before a pointer, or the byte itself at the start of its
// object, makes the dereference checks state that.
void convertert::require_in_bounds(
  const expr2tc &when,
  const expr2tc &a,
  const expr2tc &b,
  const locationt &loc)
{
  const type2tc byte = get_uint8_type();
  const type2tc byte_pointer = pointer_type2tc(byte);
  std::vector<expr2tc> reads;
  for (const expr2tc &pointer : {a, b})
  {
    const expr2tc bytes = typecast2tc(byte_pointer, pointer);
    const expr2tc last = if2tc(
      byte_pointer,
      equality2tc(
        pointer_offset2tc(signed_size_type2(), pointer),
        gen_zero(signed_size_type2())),
      bytes,
      sub2tc(byte_pointer, bytes, constant_int2tc(size_type2(), 1)));
    reads.push_back(code_expression2tc(dereference2tc(byte, last), loc));
  }
  body.push_back(
    code_ifthenelse2tc(when, code_block2tc(reads), expr2tc(), loc));
}

// `intrinsics::offset` (`in_bounds`; `arith_offset` wraps): a nonzero offset
// needs the start and the result in bounds of one allocation. A zero count or
// a zero-sized pointee has no requirement.
void convertert::check_offset_bounds(
  bool in_bounds,
  const expr2tc &start,
  const expr2tc &result,
  const expr2tc &count,
  const locationt &loc)
{
  const type2tc pointee = pointee_of(start->type);
  if (!in_bounds || is_empty_type(pointee) || type_byte_size(pointee).is_zero())
    return;
  require_in_bounds(
    notequal2tc(count, gen_zero(count->type)), start, result, loc);
}

// Both pointers lie in one object and, for `offset_from` ("Safety"), are in
// bounds of it unless they are equal, at a distance in bytes that is an exact
// multiple of the element's size. A comparison (the other variants) has no such
// rules, and with null is defined for any pointer.
void convertert::distance_precondition(const rust_statementt &object)
{
  const expr2tc a = operand(object.lhs).first, b = operand(object.rhs).first;
  const auto loc = location(object.line);
  const auto require = [&](const expr2tc &condition, const char *what) {
    auto check = loc;
    check.comment(what);
    body.push_back(code_assert2tc(condition, check));
    body.push_back(code_assume2tc(condition, loc));
  };
  if (fn_to_pointer)
    require(
      not2tc(and2tc(into_function(a), into_function(b))),
      "distance or comparison of function addresses");
  const bool comparison = object.variant != 0;
  // `==` and `!=`: bytes of two live objects have different addresses.
  const auto live_byte = [&](const expr2tc &pointer) {
    if (object.variant == 2)
      return within_extent(pointer);
    const type2tc offset = signed_size_type2();
    return and2tc(
      valid_object2tc(pointer),
      equality2tc(pointer_offset2tc(offset, pointer), gen_zero(offset)));
  };
  expr2tc defined =
    comparison ? same_object_or_null(a, b) : same_object2tc(a, b);
  if (object.variant >= 2)
    defined = or2tc(defined, and2tc(live_byte(a), live_byte(b)));
  require(defined, "distance or comparison of pointers to different objects");
  if (comparison)
    return;
  const type2tc bytes = signed_size_type2();
  const expr2tc distance =
    sub2tc(bytes, pointer_offset2tc(bytes, a), pointer_offset2tc(bytes, b));
  require_in_bounds(notequal2tc(distance, gen_zero(bytes)), a, b, loc);
  const BigInt size = type_byte_size(pointee_of(a->type));
  if (size <= 1)
    return;
  require(
    equality2tc(
      modulus2tc(bytes, distance, constant_int2tc(bytes, size)),
      gen_zero(bytes)),
    "offset_from: distance is not a multiple of the element size");
}

// `copy_nonoverlapping` in core and `write_bytes` of a non-integer type have no
// model here: the C library's memset and memcpy are not linked. They sit only
// in core and alloc paths a `Vec` rarely takes (a growth that changes the
// alignment), so reaching one fails instead of being skipped.
void convertert::unmodelled(const rust_statementt &object, const char *what)
{
  auto check = location(object.line);
  check.comment(std::string(what) + " is not modelled");
  body.push_back(code_assert2tc(gen_false_expr(), check));
  body.push_back(code_assume2tc(gen_false_expr(), location(object.line)));
}

// pointer[0..count] = pattern, each element written through its own
// dereference, which symex checks.
void convertert::fill(
  const expr2tc &pointer,
  const expr2tc &pattern,
  const expr2tc &count,
  const expr2tc &index,
  size_t label_id,
  size_t line)
{
  const auto loc = location(line);
  const std::string label = "fill" + std::to_string(label_id);
  body.push_back(code_assign2tc(index, gen_zero(size_type2()), loc));
  body.push_back(
    code_label2tc(label, code_block2tc(std::vector<expr2tc>{}), loc));
  body.push_back(code_ifthenelse2tc(
    greaterthanequal2tc(index, count),
    code_goto2tc(label + "_end", loc),
    expr2tc(),
    loc));
  body.push_back(code_assign2tc(
    dereference2tc(pattern->type, add2tc(pointer->type, pointer, index)),
    pattern,
    loc));
  body.push_back(code_assign2tc(
    index, add2tc(size_type2(), index, gen_one(size_type2())), loc));
  body.push_back(code_goto2tc(label, loc));
  body.push_back(
    code_label2tc(label + "_end", code_block2tc(std::vector<expr2tc>{}), loc));
}

// `ptr::read_unaligned` and `ptr::write_unaligned` of an integer: the pointer
// must be valid for size_of::<T>() bytes but need not be aligned. Each byte is
// accessed through its own u8 dereference, which symex checks for null,
// dangling and out-of-bounds pointers; the bytes are in little-endian order.
void convertert::unaligned_access(const rust_statementt &object)
{
  const bool read = object.op == rust_opt::read_unaligned;
  const auto [pointer, pointer_kind] = operand(object.lhs);
  if (!is_pointer_type(pointer->type))
    invalid("unaligned access operand");
  const type2tc element = pointee_of(pointer->type);
  if (!is_bv_type(element))
  {
    unmodelled(object, read ? "read_unaligned" : "write_unaligned");
    return;
  }
  const auto loc = location(object.line);
  const unsigned width = element->get_width();
  const type2tc bits = unsignedbv_type2tc(width);
  const type2tc byte = get_uint8_type();
  const expr2tc bytes = typecast2tc(pointer_type2tc(byte), pointer);
  const auto at = [&](unsigned i) {
    return dereference2tc(
      byte, add2tc(bytes->type, bytes, constant_int2tc(size_type2(), i)));
  };
  const expr2tc size = constant_int2tc(size_type2(), BigInt(width / 8));
  if (read)
  {
    check_initialised(tracked_within(pointer, size), loc);
    expr2tc value = gen_zero(bits);
    for (unsigned i = 0; i < width / 8; i++)
      value = bitor2tc(
        bits,
        value,
        shl2tc(
          bits,
          typecast2tc(bits, at(i)),
          constant_int2tc(bits, BigInt(8 * i))));
    body.push_back(code_assign2tc(
      place(object.dst).first, typecast2tc(element, value), loc));
    return;
  }
  const auto [value, value_kind] = operand(object.rhs);
  const expr2tc unsigned_value = typecast2tc(bits, value);
  check_frozen(pointer, size, loc);
  for (unsigned i = 0; i < width / 8; i++)
    body.push_back(code_assign2tc(
      at(i),
      typecast2tc(
        byte,
        lshr2tc(bits, unsigned_value, constant_int2tc(bits, BigInt(8 * i)))),
      loc));
  initialise(tracked_within(pointer, size), loc);
}

// The values a libm function of x may return: `value` where `special` holds,
// otherwise any value in [low, high] that is at least `pivot` if `above`
// holds and at most `pivot` if not.
struct float_enclosuret
{
  expr2tc special, value, low, high, above, pivot;
};

expr2tc real_constant(const type2tc &t, double value)
{
  ieee_floatt number;
  number.from_double(value);
  number.change_spec(ieee_float_spect(to_floatbv_type(t)));
  return constant_floatbv2tc(number);
}

// The bounds of exp and log are computed as 16.16 fixed-point numbers, which
// keeps their formulas small: intercept + slope / 1024 * x, x in [0, 1].
constexpr unsigned fixed_bits = 16;

expr2tc fixed_line(const expr2tc &x, double intercept, int slope)
{
  const type2tc &t = x->type;
  const auto number = [&](int64_t n) { return constant_int2tc(t, BigInt(n)); };
  return add2tc(
    t,
    number(std::llround(std::ldexp(intercept, fixed_bits))),
    ashr2tc(t, mul2tc(t, x, number(slope)), number(10)));
}

expr2tc smaller(const expr2tc &a, const expr2tc &b)
{
  return if2tc(a->type, lessthan2tc(a, b), a, b);
}

expr2tc larger(const expr2tc &a, const expr2tc &b)
{
  return if2tc(a->type, lessthan2tc(a, b), b, a);
}

// e^x (log2_base is log2(e)) or 2^x (1). With x * log2_base = i + f, i the
// floor, the result is 2^i * 2^f, and the convex 2^f lies between three lines
// below it and two chords above it on [0, 1]. The slack of 1/1024 is far above
// the error of any libm (a few units in the last place) plus that of the
// arithmetic here. Outside the normal range of exponents only the nearer end
// of that range bounds the result.
float_enclosuret exp_enclosure(const expr2tc &x, double log2_base)
{
  const type2tc &t = x->type;
  const ieee_float_spect spec(to_floatbv_type(t));
  const type2tc fixed = get_int32_type();
  const type2tc bits = unsignedbv_type2tc(spec.width());
  const BigInt bias = spec.bias();
  const BigInt unit = BigInt::power2(fixed_bits);
  const auto number = [&](const BigInt &n) {
    return constant_int2tc(fixed, n);
  };
  const expr2tc zero = float_constant(t, BigInt(0));
  const expr2tc one = float_constant(t, BigInt(1));
  const expr2tc infinity =
    constant_floatbv2tc(ieee_floatt::plus_infinity(spec));
  // 2^i * (1 + f) for n = i + f, i the floor.
  const auto from_fixed = [&](const expr2tc &n) {
    return bitcast2tc(
      t,
      shl2tc(
        bits,
        typecast2tc(bits, add2tc(fixed, n, number(bias * unit))),
        constant_int2tc(bits, BigInt(spec.f - fixed_bits))));
  };
  const expr2tc exponent = ieee_mul2tc(
    t,
    x,
    real_constant(t, std::ldexp(log2_base, fixed_bits)),
    rounding(ieee_floatt::ROUND_TO_EVEN));
  const expr2tc overflows =
    lessthanequal2tc(float_constant(t, (bias + 1) * unit), exponent);
  const expr2tc underflows =
    lessthan2tc(exponent, float_constant(t, (BigInt(1) - bias) * unit));
  // Outside this range the conversion would give an arbitrary integer.
  const expr2tc n = typecast2tc(
    fixed,
    if2tc(t, or2tc(overflows, underflows), zero, exponent),
    rounding(ieee_floatt::ROUND_TO_ZERO));
  const expr2tc f = bitand2tc(fixed, n, number(unit - 1));
  const expr2tc i = sub2tc(fixed, n, f);
  const expr2tc slack = number(unit / 1024);
  // Less 1. The float below 2^i has half the spacing of the one above.
  const expr2tc below = sub2tc(
    fixed,
    larger(
      fixed_line(f, 0, 704),
      larger(fixed_line(f, -0.0861, 1024), fixed_line(f, -0.2601, 1280))),
    slack);
  const expr2tc low = add2tc(
    fixed,
    i,
    if2tc(
      fixed,
      lessthan2tc(below, number(0)),
      add2tc(fixed, below, below),
      below));
  const expr2tc high = add2tc(
    fixed,
    add2tc(fixed, i, slack),
    larger(fixed_line(f, 0, 852), fixed_line(f, -0.1716, 1200)));
  const expr2tc positive = lessthan2tc(zero, x);
  return {
    or2tc(or2tc(isnan2tc(x), isinf2tc(x)), equality2tc(x, zero)),
    if2tc(
      t,
      isnan2tc(x),
      x,
      if2tc(t, equality2tc(x, zero), one, if2tc(t, positive, infinity, zero))),
    if2tc(
      t,
      underflows,
      zero,
      from_fixed(if2tc(fixed, overflows, number(bias * unit), low))),
    if2tc(
      t,
      or2tc(overflows, lessthanequal2tc(number((bias + 1) * unit), high)),
      infinity,
      from_fixed(
        if2tc(fixed, underflows, number((BigInt(2) - bias) * unit), high))),
    positive,
    one};
}

// log2(x) * log_2: ln (log_2 is ln 2), log2 (1) or log10 (log10 2). With
// x = 2^e * (1 + g), log2(x) is e + log2(1 + g), and the concave log2(1 + g)
// lies between two chords below it and three lines above it on [0, 1). The
// slack is that of exp_enclosure. A subnormal x is only bounded by the ends of
// the subnormal range.
float_enclosuret log_enclosure(const expr2tc &x, double log_2)
{
  const type2tc &t = x->type;
  const ieee_float_spect spec(to_floatbv_type(t));
  const type2tc fixed = get_int32_type();
  const type2tc bits = unsignedbv_type2tc(spec.width());
  const BigInt bias = spec.bias();
  const BigInt unit = BigInt::power2(fixed_bits);
  const auto number = [&](const BigInt &n) {
    return constant_int2tc(fixed, n);
  };
  const expr2tc zero = float_constant(t, BigInt(0));
  const expr2tc one = float_constant(t, BigInt(1));
  // The biased exponent and the leading fraction bits: e + bias + g.
  const expr2tc biased = typecast2tc(
    fixed,
    lshr2tc(
      bits,
      bitcast2tc(bits, x),
      constant_int2tc(bits, BigInt(spec.f - fixed_bits))));
  const expr2tc g = bitand2tc(fixed, biased, number(unit - 1));
  const expr2tc e =
    sub2tc(fixed, sub2tc(fixed, biased, g), number(bias * unit));
  const expr2tc slack = number(unit / 1024);
  const expr2tc subnormal = lessthan2tc(biased, number(unit));
  const auto scaled = [&](const expr2tc &bound) {
    const expr2tc rm = rounding(ieee_floatt::ROUND_TO_EVEN);
    return ieee_mul2tc(
      t,
      typecast2tc(t, bound, rm),
      real_constant(t, std::ldexp(log_2, -static_cast<int>(fixed_bits))),
      rm);
  };
  const expr2tc below =
    smaller(fixed_line(g, 0, 1197), fixed_line(g, 0.1708, 848));
  const expr2tc above = smaller(
    fixed_line(g, 0.00165, 1408),
    smaller(fixed_line(g, 0.0861, 1024), fixed_line(g, 0.2512, 768)));
  const expr2tc at_zero = equality2tc(x, zero);
  const expr2tc negative = lessthan2tc(x, zero);
  const expr2tc infinite = isinf2tc(x);
  return {
    or2tc(
      or2tc(isnan2tc(x), or2tc(negative, at_zero)),
      or2tc(infinite, equality2tc(x, one))),
    if2tc(
      t,
      or2tc(isnan2tc(x), negative),
      constant_floatbv2tc(ieee_floatt::NaN(spec)),
      if2tc(
        t,
        at_zero,
        constant_floatbv2tc(ieee_floatt::minus_infinity(spec)),
        if2tc(t, infinite, x, zero))),
    scaled(sub2tc(
      fixed,
      if2tc(
        fixed,
        subnormal,
        number((BigInt(1) - bias - BigInt(spec.f)) * unit),
        add2tc(fixed, e, below)),
      slack)),
    scaled(add2tc(
      fixed,
      if2tc(
        fixed,
        subnormal,
        number((BigInt(1) - bias) * unit),
        add2tc(fixed, e, above)),
      slack)),
    lessthan2tc(one, x),
    zero};
}

// `ptr::write_bytes(pointer, byte, count)` of an integer type: each element
// is the byte repeated across its width.
// A NaN's bits are not fixed by the SMT float sort, so to_bits of a NaN is a
// nondet value constrained to a NaN pattern. Any other float is bitcast, and
// from_bits is a bitcast.
// sin and cos have no exactly specified result: Rust leaves the precision to
// the platform's libm. The result is any value libm may return for the
// argument: NaN for a NaN or an infinity, the exact value at a zero (sin keeps
// its sign, cos is 1), and otherwise any value in [-1, 1].
// powi(x, n) is 1 for n = 0, NaN for a NaN x, and otherwise any non-NaN value
// whose sign bit is x's for an odd n and clear for an even n.
// powf(x, y) is 1 for y = 0 or x = 1 and NaN for a NaN operand, except that a
// NaN with y = 0 or x = 1 may give either (a signalling NaN gives NaN).
// If x has a clear sign bit, so has the result, which is at least 1 if x > 1
// and y > 0 agree and at most 1 if not. Nothing is claimed for an x with its
// sign bit set. For exp, exp2, ln, log2 and log10 see exp_enclosure and
// log_enclosure.
void convertert::float_enclosure(const rust_statementt &object)
{
  const auto [dst, dst_type] = place(object.dst);
  const auto [x, kind] = operand(object.lhs);
  const auto loc = location(object.line);
  if (!is_float(kind) || dst->type != x->type || object.variant > 8)
    invalid("malformed float enclosure");
  const type2tc &t = x->type;
  if (object.variant == 2)
  {
    const auto [n, n_kind] = operand(object.rhs);
    if (!is_signedbv_type(n->type) || n->type->get_width() != 32)
      invalid("malformed float enclosure");
    const expr2tc is_zero = equality2tc(n, constant_int2tc(n->type, BigInt(0)));
    const expr2tc odd = notequal2tc(
      bitand2tc(n->type, n, constant_int2tc(n->type, BigInt(1))),
      constant_int2tc(n->type, BigInt(0)));
    const expr2tc x_negative = typecast2tc(get_bool_type(), signbit2tc(x));
    const expr2tc dst_negative = typecast2tc(get_bool_type(), signbit2tc(dst));
    body.push_back(code_assign2tc(
      dst,
      if2tc(
        t,
        is_zero,
        float_constant(t, BigInt(1)),
        if2tc(
          t,
          isnan2tc(x),
          constant_floatbv2tc(
            ieee_floatt::NaN(ieee_float_spect(to_floatbv_type(t)))),
          gen_nondet(t))),
      loc));
    const expr2tc sign_ok = if2tc(
      get_bool_type(),
      odd,
      equality2tc(dst_negative, x_negative),
      not2tc(dst_negative));
    body.push_back(code_assume2tc(
      or2tc(
        or2tc(is_zero, isnan2tc(x)), and2tc(not2tc(isnan2tc(dst)), sign_ok)),
      loc));
    return;
  }
  const expr2tc one = float_constant(t, BigInt(1));
  const expr2tc zero = float_constant(t, BigInt(0));
  const expr2tc nan =
    constant_floatbv2tc(ieee_floatt::NaN(ieee_float_spect(to_floatbv_type(t))));
  const auto one_sided = [&](const expr2tc &above, const expr2tc &pivot) {
    return if2tc(
      get_bool_type(),
      above,
      lessthanequal2tc(pivot, dst),
      lessthanequal2tc(dst, pivot));
  };
  if (object.variant == 8)
  {
    const expr2tc y = operand(object.rhs).first;
    if (y->type != t)
      invalid("malformed float enclosure");
    const expr2tc is_nan = or2tc(isnan2tc(x), isnan2tc(y));
    const expr2tc is_one = or2tc(equality2tc(y, zero), equality2tc(x, one));
    body.push_back(code_assign2tc(
      dst, if2tc(t, and2tc(is_one, not2tc(is_nan)), one, gen_nondet(t)), loc));
    const expr2tc grows =
      equality2tc(lessthan2tc(one, x), lessthan2tc(zero, y));
    body.push_back(code_assume2tc(
      if2tc(
        get_bool_type(),
        is_nan,
        or2tc(isnan2tc(dst), and2tc(is_one, equality2tc(dst, one))),
        or2tc(
          typecast2tc(get_bool_type(), signbit2tc(x)),
          and2tc(
            not2tc(typecast2tc(get_bool_type(), signbit2tc(dst))),
            one_sided(grows, one)))),
      loc));
    return;
  }
  if (object.variant > 2)
  {
    float_enclosuret r;
    switch (object.variant)
    {
    case 3:
      r = exp_enclosure(x, std::numbers::log2e);
      break;
    case 4:
      r = exp_enclosure(x, 1);
      break;
    case 5:
      r = log_enclosure(x, std::numbers::ln2);
      break;
    case 6:
      r = log_enclosure(x, 1);
      break;
    default:
      r = log_enclosure(x, std::numbers::ln2 / std::numbers::ln10);
      break;
    }
    body.push_back(
      code_assign2tc(dst, if2tc(t, r.special, r.value, gen_nondet(t)), loc));
    expr2tc bounded = and2tc(
      and2tc(lessthanequal2tc(r.low, dst), lessthanequal2tc(dst, r.high)),
      one_sided(r.above, r.pivot));
    // The bounds of an exponential admit -0.
    if (object.variant < 5)
      bounded =
        and2tc(bounded, not2tc(typecast2tc(get_bool_type(), signbit2tc(dst))));
    body.push_back(code_assume2tc(or2tc(r.special, bounded), loc));
    return;
  }
  const expr2tc finite = not2tc(or2tc(isnan2tc(x), isinf2tc(x)));
  const expr2tc at_zero = equality2tc(x, zero);
  const expr2tc exact = object.variant == 1 ? one : x;
  body.push_back(code_assign2tc(
    dst, if2tc(t, finite, if2tc(t, at_zero, exact, gen_nondet(t)), nan), loc));
  const expr2tc bounded =
    and2tc(lessthanequal2tc(neg2tc(t, one), dst), lessthanequal2tc(dst, one));
  body.push_back(code_assume2tc(
    or2tc(not2tc(and2tc(finite, not2tc(at_zero))), bounded), loc));
}

void convertert::float_bits(const rust_statementt &object)
{
  const auto [dst, dst_type] = place(object.dst);
  const auto [source, source_kind] = operand(object.lhs);
  const auto loc = location(object.line);
  if (
    !is_scalar(source_kind) ||
    dst->type->get_width() != source->type->get_width())
    invalid("malformed float bits");
  if (is_floatbv_type(source->type) && is_unsignedbv_type(dst->type))
  {
    const expr2tc nan = isnan2tc(source);
    body.push_back(code_assign2tc(
      dst,
      if2tc(
        dst->type, nan, gen_nondet(dst->type), bitcast2tc(dst->type, source)),
      loc));
    body.push_back(code_assume2tc(or2tc(not2tc(nan), nan_pattern(dst)), loc));
  }
  else if (is_unsignedbv_type(source->type) && is_floatbv_type(dst->type))
    body.push_back(code_assign2tc(dst, bitcast2tc(dst->type, source), loc));
  else
    invalid("malformed float bits");
}

// Assigns `value` to `dst`. Rust leaves a NaN's bits open, but the solver may
// give every NaN the same ones, which a union's other fields would read back.
// So a NaN written to a place that may be in a union gets any NaN's bits; the
// solver keeps the bits a float was cast from, but not those of an array's
// elements, which are stored again one by one.
void convertert::store(
  const expr2tc &dst,
  const expr2tc &value,
  const locationt &loc)
{
  const type2tc &type = dst->type;
  const bool open = float_union && !is_symbol2t(dst);
  if (!open || !is_floatbv_type(type))
    body.push_back(code_assign2tc(dst, value, loc));
  if (!open)
    return;
  if (is_array_type(type) && is_floatbv_type(get_base_array_subtype(type)))
  {
    const array_type2t &array = to_array_type(type);
    const BigInt &length = to_constant_int2t(array.array_size).value;
    for (BigInt i = 0; i < length; ++i)
    {
      const expr2tc element =
        index2tc(array.subtype, dst, constant_int2tc(size_type2(), i));
      store(element, element, loc);
    }
  }
  if (!is_floatbv_type(type))
    return;
  const type2tc bits = unsignedbv_type2tc(type->get_width());
  const std::string id = function_id + "@nan" + std::to_string(body.size());
  const expr2tc nan = declare_local(id, bits, false);
  auto unscoped = loc;
  unscoped.set("#unscoped", true);
  body.push_back(code_decl2tc(bits, id, expr2tc(), unscoped));
  body.push_back(code_assume2tc(nan_pattern(nan), loc));
  body.push_back(code_assign2tc(
    dst,
    bitcast2tc(
      type, if2tc(bits, isnan2tc(value), nan, bitcast2tc(bits, value))),
    loc));
}

// `compare_bytes(left, right, count)`: memcmp. The result is the sign of the
// first differing pair of bytes, compared as unsigned (-1, 0 or 1); each byte
// is read through its own dereference, which symex checks, and none is when
// the count is zero. Core only compares the result with zero or takes its sign.
void convertert::compare_bytes(const rust_statementt &object)
{
  validate_slice(object.operands);
  if (object.operands.size != 2)
    invalid("compare_bytes takes a count and an index");
  const auto [left, left_kind] = operand(object.lhs);
  const auto [right, right_kind] = operand(object.rhs);
  const auto [count, count_kind] = operand(object.operands.data[0]);
  const auto [result, result_type] = place(object.dst);
  const expr2tc index = place(object.operands.data[1]).first;
  if (
    !is_pointer_type(left->type) || !is_pointer_type(right->type) ||
    count_kind != rust_typet::u64 || kind(result_type) != rust_typet::i32)
    invalid("compare_bytes operands");
  const auto loc = location(object.line);
  const type2tc byte = get_uint8_type();
  const type2tc status = get_int32_type();
  const auto at = [&](const expr2tc &pointer) {
    return dereference2tc(
      byte,
      add2tc(
        pointer_type2tc(byte),
        typecast2tc(pointer_type2tc(byte), pointer),
        index));
  };
  // "The whole range, not just until the first byte that differs."
  for (const expr2tc &pointer : {left, right})
    check_initialised(tracked_within(pointer, count), loc);
  const std::string label =
    "compare" + std::to_string(object.operands.data[1].value);
  body.push_back(code_assign2tc(result, gen_zero(status), loc));
  body.push_back(code_assign2tc(index, gen_zero(size_type2()), loc));
  body.push_back(
    code_label2tc(label, code_block2tc(std::vector<expr2tc>{}), loc));
  body.push_back(code_ifthenelse2tc(
    greaterthanequal2tc(index, count),
    code_goto2tc(label + "_end", loc),
    expr2tc(),
    loc));
  body.push_back(code_ifthenelse2tc(
    notequal2tc(at(left), at(right)),
    code_block2tc(
      std::vector<expr2tc>{
        code_assign2tc(
          result,
          if2tc(
            status,
            lessthan2tc(at(left), at(right)),
            constant_int2tc(status, BigInt(-1)),
            gen_one(status)),
          loc),
        code_goto2tc(label + "_end", loc)}),
    expr2tc(),
    loc));
  body.push_back(code_assign2tc(
    index, add2tc(size_type2(), index, gen_one(size_type2())), loc));
  body.push_back(code_goto2tc(label, loc));
  body.push_back(
    code_label2tc(label + "_end", code_block2tc(std::vector<expr2tc>{}), loc));
}

void convertert::write_bytes(const rust_statementt &object)
{
  validate_slice(object.operands);
  if (object.operands.size != 2)
    invalid("write_bytes takes a count and an index");
  const auto [pointer, pointer_kind] = operand(object.lhs);
  const auto [value, value_kind] = operand(object.rhs);
  const auto [count, count_kind] = operand(object.operands.data[0]);
  if (
    !is_pointer_type(pointer->type) || value_kind != rust_typet::u8 ||
    count_kind != rust_typet::u64)
    invalid("write_bytes operands");
  const type2tc element = pointee_of(pointer->type);
  // core's precondition checks the alignment.
  if (!is_empty_type(element) && type_byte_size(element).is_zero())
    return;
  if (!is_bv_type(element))
  {
    unmodelled(object, "write_bytes");
    return;
  }
  // Every byte of an element holds `value`: value * 0x0101..01 of its width.
  const unsigned width = element->get_width();
  const type2tc bits = unsignedbv_type2tc(width);
  const expr2tc pattern = typecast2tc(
    element,
    mul2tc(
      bits,
      typecast2tc(bits, value),
      constant_int2tc(bits, (BigInt::power2(width) - 1) / 255)));
  const auto loc = location(object.line);
  const expr2tc bytes = mul2tc(
    size_type2(),
    count,
    constant_int2tc(size_type2(), type_byte_size(element)));
  check_frozen(pointer, bytes, loc);
  body.push_back(code_function_call2tc(
    expr2tc(),
    memset_function(),
    std::vector<expr2tc>{
      typecast2tc(pointer_type2tc(get_empty_type()), pointer),
      typecast2tc(int_type2(), value),
      bytes},
    loc));
  initialise(tracked_within(pointer, bytes), loc);
}

// Whether an address is a multiple of `align`, a power of two.
expr2tc is_aligned(const expr2tc &address, uint64_t align)
{
  return equality2tc(
    bitand2tc(
      address->type,
      address,
      constant_int2tc(address->type, BigInt(align - 1))),
    gen_zero(address->type));
}

// Asserts that `pointer` is a multiple of `align`, a power of two.
void convertert::check_aligned(
  const expr2tc &pointer,
  size_t align,
  const char *message,
  const locationt &loc)
{
  if (align <= 1)
    return;
  body.push_back(assertion(is_aligned(address(pointer), align), message, loc));
}

// Whether a value of the type is integers and padding only, so that a copy of
// its bytes is a copy of the value.
bool is_plain_integers(const type2tc &type)
{
  if (is_array_type(type))
    return is_plain_integers(to_array_type(type).subtype);
  if (is_struct_type(type))
    return std::ranges::all_of(to_struct_type(type).members, is_plain_integers);
  return is_bv_type(type);
}

// `ptr::copy_nonoverlapping(src, dst, count)` and `ptr::copy` in the crate's
// unsafe code: undefined behaviour unless both ranges are valid for `count`
// elements of `T`; `copy_nonoverlapping` also requires that they do not
// overlap, and both need aligned pointers even if `count` is 0 ("Safety").
// The ranges are compared as addresses, and each element is copied
// through its own dereferences, which symex checks for null, dangling,
// out-of-bounds and misaligned pointers. An overlapping `copy` is a memmove:
// backward when the destination lies above the source in one object.
void convertert::copy_checked(const rust_statementt &object, bool overlapping)
{
  validate_slice(object.operands);
  if (object.operands.size != 2)
    invalid("copy takes a count and an index");
  const auto [source, source_kind] = operand(object.lhs);
  const auto [target, target_kind] = operand(object.rhs);
  const auto [count, count_kind] = operand(object.operands.data[0]);
  if (
    !is_pointer_type(source->type) || !is_pointer_type(target->type) ||
    count_kind != rust_typet::u64)
    invalid("copy operands");
  const auto loc = location(object.line);
  const type2tc element = pointee_of(target->type);
  const expr2tc bytes = mul2tc(
    size_type2(),
    count,
    constant_int2tc(size_type2(), type_byte_size(element)));
  for (const expr2tc &pointer : {source, target})
    check_aligned(pointer, object.variant, "copy of a misaligned pointer", loc);
  const BigInt size = type_byte_size(element);
  // `bytes` must not wrap: no object is larger than isize::MAX bytes.
  if (!size.is_zero())
    body.push_back(assertion(
      lessthanequal2tc(
        count, constant_int2tc(size_type2(), (BigInt::power2(63) - 1) / size)),
      "copy of more than isize::MAX bytes",
      loc));
  if (!overlapping)
  {
    const expr2tc from = offset_of(source);
    const expr2tc to = offset_of(target);
    auto check = loc;
    check.comment("copy_nonoverlapping ranges overlap");
    body.push_back(code_assert2tc(
      or2tc(
        not2tc(same_object2tc(source, target)),
        or2tc(
          lessthanequal2tc(add2tc(size_type2(), from, bytes), to),
          lessthanequal2tc(add2tc(size_type2(), to, bytes), from))),
      check));
  }
  copy_tracked(source, target, bytes, loc);
  check_frozen(target, bytes, loc);
  // symex copies the range in one assignment, whatever the count
  const auto copy_bytes =
    [&](const expr2tc &from, const expr2tc &to, const expr2tc &length) {
      read_range_ends(from, length, loc);
      read_range_ends(to, length, loc);
      // Set before each call: a loop may havoc what an earlier one left.
      const BigInt float_size = is_floatbv_type(element) ? size : BigInt(0);
      body.push_back(code_assign2tc(
        copied_float_size(), constant_int2tc(size_type2(), float_size), loc));
      const type2tc untyped = pointer_type2tc(get_empty_type());
      body.push_back(code_function_call2tc(
        expr2tc(),
        copy_function(overlapping),
        std::vector<expr2tc>{
          typecast2tc(untyped, to), typecast2tc(untyped, from), bytes},
        loc));
    };
  if (is_floatbv_type(element) || (is_bv_type(element) && !size.is_zero()))
  {
    copy_bytes(source, target, count);
    return;
  }
  const std::string label =
    "copy" + std::to_string(object.operands.data[1].value);
  // symex reads a struct through `source + i` only where one starts in the
  // object, but the range may start inside an element (esbmc#13242).
  const bool by_bytes = size > 1 && is_plain_integers(element);
  if (by_bytes)
  {
    const auto inside = [&](const expr2tc &pointer) {
      return notequal2tc(
        modulus2tc(
          size_type2(),
          offset_of(pointer),
          constant_int2tc(size_type2(), size)),
        gen_zero(size_type2()));
    };
    body.push_back(code_ifthenelse2tc(
      or2tc(inside(source), inside(target)),
      code_goto2tc(label + "_bytes", loc),
      expr2tc(),
      loc));
  }
  copy_loop(
    target,
    source,
    count,
    place(object.operands.data[1]).first,
    label,
    overlapping,
    loc);
  if (!by_bytes)
    return;
  const auto empty = [] { return code_block2tc(std::vector<expr2tc>{}); };
  const type2tc byte_pointer = pointer_type2tc(get_uint8_type());
  body.push_back(code_goto2tc(label + "_done", loc));
  body.push_back(code_label2tc(label + "_bytes", empty(), loc));
  copy_bytes(
    typecast2tc(byte_pointer, source),
    typecast2tc(byte_pointer, target),
    bytes);
  body.push_back(code_label2tc(label + "_done", empty(), loc));
}

// Copies `count` elements one at a time, each through its own dereferences. An
// overlapping copy is a memmove: backward when the destination lies above the
// source in one object.
void convertert::copy_loop(
  expr2tc target,
  expr2tc source,
  const expr2tc &count,
  const expr2tc &index,
  const std::string &label,
  bool overlapping,
  const locationt &loc)
{
  type2tc element = pointee_of(target->type);
  // symex cannot read an object that holds one-bit bools through a pointer to a
  // struct around them (`MaybeUninit<bool>`): the value inside is copied.
  if (holds_bool(element))
  {
    while (is_struct_type(element) &&
           to_struct_type(element).members.size() == 1)
      element = type2tc(to_struct_type(element).members.front());
    target = typecast2tc(pointer_type2tc(element), target);
    source = typecast2tc(pointer_type2tc(element), source);
  }
  const auto empty = [] { return code_block2tc(std::vector<expr2tc>{}); };
  // An element without bytes is not written: the target may be immutable.
  const bool empty_element = type_byte_size(element).is_zero();
  const auto copy_element = [&](const expr2tc &i) {
    const expr2tc to = dereference2tc(element, add2tc(target->type, target, i));
    const expr2tc from =
      dereference2tc(element, add2tc(source->type, source, i));
    if (!empty_element)
    {
      store(to, from, loc);
      return;
    }
    body.push_back(code_expression2tc(from, loc));
    body.push_back(code_expression2tc(to, loc));
  };
  if (overlapping)
    body.push_back(code_ifthenelse2tc(
      and2tc(
        same_object2tc(source, target),
        greaterthan2tc(
          typecast2tc(
            size_type2(), pointer_offset2tc(signed_size_type2(), target)),
          typecast2tc(
            size_type2(), pointer_offset2tc(signed_size_type2(), source)))),
      code_goto2tc(label + "_back", loc),
      expr2tc(),
      loc));
  body.push_back(code_assign2tc(index, gen_zero(size_type2()), loc));
  body.push_back(code_label2tc(label, empty(), loc));
  body.push_back(code_ifthenelse2tc(
    greaterthanequal2tc(index, count),
    code_goto2tc(label + "_end", loc),
    expr2tc(),
    loc));
  copy_element(index);
  body.push_back(code_assign2tc(
    index, add2tc(size_type2(), index, gen_one(size_type2())), loc));
  body.push_back(code_goto2tc(label, loc));
  if (overlapping)
  {
    body.push_back(code_label2tc(label + "_back", empty(), loc));
    body.push_back(code_assign2tc(index, count, loc));
    body.push_back(code_label2tc(label + "_back_loop", empty(), loc));
    body.push_back(code_ifthenelse2tc(
      equality2tc(index, gen_zero(size_type2())),
      code_goto2tc(label + "_end", loc),
      expr2tc(),
      loc));
    body.push_back(code_assign2tc(
      index, sub2tc(size_type2(), index, gen_one(size_type2())), loc));
    copy_element(index);
    body.push_back(code_goto2tc(label + "_back_loop", loc));
  }
  body.push_back(code_label2tc(label + "_end", empty(), loc));
}

// `typed_swap_nonoverlapping(x, y)`: the pointees must not overlap, then each
// is read and written through its own dereference, which symex checks for null,
// dangling, out-of-bounds and misaligned pointers. `ptr::swap` allows overlap.
void convertert::swap_nonoverlapping(
  const rust_statementt &object,
  bool overlap_ok)
{
  validate_slice(object.operands);
  if (object.operands.size != 1)
    invalid("swap takes a scratch local");
  const auto [x, x_kind] = operand(object.lhs);
  const auto [y, y_kind] = operand(object.rhs);
  const expr2tc scratch = place(object.operands.data[0]).first;
  if (!is_pointer_type(x->type) || x->type != y->type)
    invalid("swap operands");
  const type2tc element = pointee_of(x->type);
  if (is_empty_type(element) || type_byte_size(element).is_zero())
    return;
  if (scratch->type != element)
    invalid("swap scratch type");
  const auto loc = location(object.line);
  const expr2tc bytes = constant_int2tc(size_type2(), type_byte_size(element));
  const expr2tc from = offset_of(x);
  const expr2tc to = offset_of(y);
  auto check = loc;
  check.comment("typed_swap_nonoverlapping pointees overlap");
  if (!overlap_ok)
  {
    const size_t type = place(object.operands.data[0]).second;
    for (const expr2tc &pointer : {x, y})
      check_initialised(tracked_data(pointer, type, data_uset::read), loc);
    body.push_back(code_assert2tc(
      or2tc(
        not2tc(same_object2tc(x, y)),
        or2tc(
          lessthanequal2tc(add2tc(size_type2(), from, bytes), to),
          lessthanequal2tc(add2tc(size_type2(), to, bytes), from))),
      check));
  }
  swap_tracked(x, y, bytes, loc);
  for (const expr2tc &pointer : {x, y})
    check_frozen(pointer, bytes, loc);
  body.push_back(code_assign2tc(scratch, dereference2tc(element, x), loc));
  store(dereference2tc(element, x), dereference2tc(element, y), loc);
  store(dereference2tc(element, y), scratch, loc);
  // `ptr::swap` copies the padding.
  if (!overlap_ok)
    for (const expr2tc &pointer : {x, y})
      deinitialise_padding(
        pointer,
        dereference2tc(element, pointer),
        place(object.operands.data[0]).second,
        loc);
}

// The undefined behaviour of the unchecked intrinsics: a zero divisor, a signed
// MIN / -1, a nonzero remainder for exact_div, and a shift by at least the
// width of the operand. Undefined behaviour is asserted, then assumed away.
void convertert::unchecked_precondition(const rust_statementt &object)
{
  const auto [x, x_kind] = operand(object.lhs);
  const auto [y, y_kind] = operand(object.rhs);
  expr2tc defined;
  if (
    object.op == rust_opt::unchecked_shl ||
    object.op == rust_opt::unchecked_shr)
  {
    const expr2tc amount = bit_pattern(y, y_kind);
    defined = lessthan2tc(
      amount, constant_int2tc(amount->type, BigInt(x->type->get_width())));
  }
  else
  {
    defined = notequal2tc(y, gen_zero(y->type));
    if (object.op == rust_opt::exact_div)
      defined = and2tc(
        defined, equality2tc(modulus2tc(x->type, x, y), gen_zero(x->type)));
    if (is_signed(x_kind))
    {
      const expr2tc min =
        constant_int2tc(x->type, -BigInt::power2(x->type->get_width() - 1));
      defined = and2tc(
        defined,
        not2tc(and2tc(
          equality2tc(x, min),
          equality2tc(y, constant_int2tc(y->type, BigInt(-1))))));
    }
  }
  auto check = location(object.line);
  check.comment(
    "undefined behaviour in an unchecked division, remainder or shift");
  body.push_back(code_assert2tc(defined, check));
  body.push_back(code_assume2tc(defined, location(object.line)));
}

// A nonempty range of `len` elements at `data` is valid when its first and
// last element can be dereferenced: symex checks null, dangling, out-of-bounds
// and misaligned pointers.
void convertert::read_range_ends(
  const expr2tc &data,
  const expr2tc &len,
  const locationt &loc)
{
  const type2tc element = pointee_of(data->type);
  const expr2tc last =
    add2tc(data->type, data, sub2tc(size_type2(), len, gen_one(size_type2())));
  body.push_back(code_ifthenelse2tc(
    notequal2tc(len, gen_zero(size_type2())),
    code_block2tc(
      std::vector<expr2tc>{
        code_expression2tc(dereference2tc(element, data), loc),
        code_expression2tc(dereference2tc(element, last), loc)}),
    expr2tc(),
    loc));
}

// `slice::from_raw_parts(data, len)` in the crate's unsafe code: undefined
// behaviour unless `data` is valid for reads of `len` elements, which core's
// precondition does not check. Dereferencing the first and the last element
// has symex check null, dangling and out-of-bounds pointers.
void convertert::valid_range(const rust_statementt &object)
{
  auto [data, data_kind] = operand(object.lhs);
  auto [len, len_kind] = operand(object.rhs);
  // A raw slice pointer passes itself as both operands.
  if (is_struct_type(data->type))
  {
    data = member2tc(to_struct_type(data->type).members[0], data, "data");
    len = member2tc(size_type2(), len, "len");
    len_kind = rust_typet::u64;
  }
  if (!is_pointer_type(data->type) || len_kind != rust_typet::u64)
    invalid("valid_range operands");
  const type2tc element = pointee_of(data->type);
  if (is_empty_type(element) || type_byte_size(element).is_zero())
    return;
  read_range_ends(data, len, location(object.line));
}

// The conjunction of two conditions, either of which may be nil for true.
expr2tc conjoin(const expr2tc &a, const expr2tc &b)
{
  return is_nil_expr(a) ? b : is_nil_expr(b) ? a : expr2tc(and2tc(a, b));
}

// No element's data may be the tracked byte while that is uninitialised. The
// padding of an element holds no data.
void convertert::initialised_slice(const rust_statementt &object)
{
  const std::optional<size_t> target = pointee(object.lhs);
  if (!target || kind(*target) != rust_typet::slice)
    invalid("initialised_slice of a non-slice");
  const auto &element = mir.types.data[mir.types.data[*target].pointee];
  if (element.kind != rust_typet::struct_ || element.fields.size != 1)
    invalid("initialised_slice element");
  const size_t type = element.fields.data[0];
  const expr2tc size = size_of(type);
  const expr2tc slice = place(object.lhs).first;
  const expr2tc data =
    member2tc(to_struct_type(slice->type).members[0], slice, "data");
  const expr2tc length = member2tc(size_type2(), slice, "len");
  check_initialised(
    conjoin(
      tracked_within(data, mul2tc(size_type2(), length, size)),
      holds_data(
        type,
        modulus2tc(size_type2(), tracked_distance(data), size),
        data_uset::read)),
    location(object.line));
}

// `dyn Any::downcast_unchecked_ref` and its siblings: "The contained value must
// be of type `T`". The tag of a `dyn` names the type of the value.
void convertert::has_tag(const rust_statementt &object)
{
  const std::optional<size_t> target = pointee(object.lhs);
  if (!target || kind(*target) != rust_typet::dyn_)
    invalid("has_tag of a non-dyn");
  body.push_back(assertion(
    equality2tc(
      member2tc(size_type2(), place(object.lhs).first, "vtable"),
      typecast2tc(size_type2(), operand(object.rhs).first)),
    "downcast_unchecked to a type the value does not have",
    location(object.line)));
}

// Whether unsigned bits lie in the range of a rustc pattern type.
expr2tc in_range(const expr2tc &bits, const rust_validityt &valid)
{
  const auto bound = [&](uint64_t low, uint64_t high) {
    return constant_int2tc(
      bits->type, BigInt(high) * BigInt::power2(64) + BigInt(low));
  };
  const expr2tc start = bound(valid.start, valid.start_high);
  const expr2tc end = bound(valid.end, valid.end_high);
  const expr2tc above = greaterthanequal2tc(bits, start);
  const expr2tc below = lessthanequal2tc(bits, end);
  const bool wraps = std::tie(valid.start_high, valid.start) >
                     std::tie(valid.end_high, valid.end);
  return wraps ? expr2tc(or2tc(above, below)) : expr2tc(and2tc(above, below));
}

// Whether the enum `value` is of the inhabited variant `variant`, or nil if it
// always is.
expr2tc
convertert::has_variant(const expr2tc &value, size_t type, size_t variant) const
{
  const auto &info = mir.types.data[type];
  if (is_single_variant(info))
    return expr2tc();
  const size_t tag = info.fields.data[0];
  return equality2tc(
    discriminant(value, type, types[tag]),
    constant(
      kind(tag),
      info.discriminants.data[2 * variant],
      info.discriminants.data[2 * variant + 1]));
}

bool is_uninhabited(const rust_type_infot &info, size_t variant)
{
  const std::span<const size_t> variants(
    info.uninhabited.data, info.uninhabited.size);
  return std::ranges::count(variants, variant);
}

// Whether the tag of the enum `value` may be read, or nil if it always may. A
// tag of its own must be that of an inhabited variant. A niche must be in the
// range of rustc's layout, which can hold bits that are no value of the
// payload, and not make an uninhabited variant active.
expr2tc convertert::valid_tag(const expr2tc &value, size_t type) const
{
  const auto &info = mir.types.data[type];
  if (info.niche_path.size)
  {
    validate_slice(info.validity);
    expr2tc valid;
    if (info.validity.size)
    {
      const auto [tag, at] = niche_tag(value, type);
      valid =
        in_range(bit_pattern(tag, niche_kind(kind(at))), info.validity.data[0]);
    }
    for (size_t i = 0; i < info.uninhabited.size; ++i)
      valid = conjoin(
        valid, not2tc(has_variant(value, type, info.uninhabited.data[i])));
    return valid;
  }
  std::vector<expr2tc> variants;
  for (size_t v = 0; v + 1 < info.fields.size; ++v)
    if (!is_uninhabited(info, v))
      variants.push_back(has_variant(value, type, v));
  return variants.empty() ? gen_false_expr() : disjunction(variants);
}

// Asserts that the payload of the active variant was built, if the payloads
// each have a place of their own. In Rust they overlap, so a write to the niche
// of one that makes another active leaves bytes in it that are not there here.
void convertert::check_payload(
  const rust_operandt &object,
  const locationt &loc)
{
  const auto [value, type] = place(object);
  const auto &info = mir.types.data[type];
  for (size_t v = 0; v + 1 < info.fields.size; ++v)
  {
    const size_t payload = info.fields.data[v + 1];
    const auto &variant = mir.types.data[payload];
    if (!has_built_flag(variant) || is_uninhabited(info, v))
      continue;
    auto check = loc;
    check.comment(
      "write to a niche activates a variant that holds data (unsupported)");
    const expr2tc built =
      field(field(value, type, v + 1), payload, variant.fields.size - 1);
    body.push_back(code_assert2tc(
      or2tc(not2tc(has_variant(value, type, v)), truth(built)), check));
  }
}

// An enum holds the tag of an inhabited variant and a valid payload of it. A
// niche that holds no other variant's tag belongs to the untagged payload.
expr2tc convertert::valid_enum(
  const expr2tc &value,
  size_t type,
  const validity_walkt &walk) const
{
  const auto &info = mir.types.data[type];
  std::vector<expr2tc> variants;
  for (size_t v = 0; v + 1 < info.fields.size; ++v)
  {
    if (is_uninhabited(info, v))
      continue;
    const expr2tc payload =
      valid_value(field(value, type, v + 1), info.fields.data[v + 1], walk);
    if (
      (info.niche_path.size ? !info.uninhabited.size && v == info.untagged
                            : is_single_variant(info)) &&
      is_nil_expr(payload))
      return expr2tc();
    variants.push_back(conjoin(has_variant(value, type, v), payload));
  }
  return variants.empty() ? gen_false_expr() : disjunction(variants);
}

// An array is valid if its element at a nondeterministic position is. Each
// nested array takes its position from bits of `walk.index` of its own.
expr2tc convertert::valid_array(
  const expr2tc &value,
  size_t type,
  const validity_walkt &walk) const
{
  const auto &info = mir.types.data[type];
  const unsigned bits = std::bit_width(info.length);
  const type2tc &index = walk.index->type;
  if (walk.used + bits > index->get_width())
    invalid("array too large to check its elements");
  const expr2tc position =
    bit_field(walk.index, walk.used, 0, BigInt::power2(bits) - BigInt(1));
  const expr2tc valid = valid_value(
    index2tc(types[info.pointee], value, position),
    info.pointee,
    {walk.index, walk.used + bits, walk.may_dangle});
  if (is_nil_expr(valid))
    return valid;
  return or2tc(
    greaterthanequal2tc(position, constant_int2tc(index, BigInt(info.length))),
    valid);
}

// Whether the byte `offset` after `pointer` can be read. Symex asserts that of
// the dereference; the comparison itself always holds.
expr2tc readable(const expr2tc &pointer, const expr2tc &offset)
{
  const type2tc byte = get_uint8_type();
  const type2tc bytes = pointer_type2tc(byte);
  return lessthanequal2tc(
    dereference2tc(byte, add2tc(bytes, typecast2tc(bytes, pointer), offset)),
    constant_int2tc(byte, BigInt(255)));
}

// A reference is not null, is aligned for its pointee and does not dangle. A
// raw pointer, whose entry has no validity, needs only a valid vtable.
expr2tc convertert::valid_reference(
  const expr2tc &value,
  size_t type,
  const validity_walkt &walk) const
{
  const auto &info = mir.types.data[type];
  validate_slice(info.validity);
  if (!info.validity.size)
  {
    validity_walkt raw = walk;
    raw.raw = true;
    return valid_pointee(value, type, raw);
  }
  if (info.validity.data[0].kind == rust_validity_kindt::none)
    return gen_false_expr();
  return conjoin(
    in_range(address(thin_pointer(value)), info.validity.data[0]),
    valid_pointee(value, type, walk));
}

// Whether the pointer `value`, not null, is aligned for its pointee, does not
// dangle and has a valid vtable. Nil if it always does. Of a struct with a
// `dyn` or slice tail neither the alignment nor the allocation is checked.
expr2tc convertert::valid_pointee(
  const expr2tc &value,
  size_t type,
  const validity_walkt &walk) const
{
  const size_t pointee = mir.types.data[type].pointee;
  const auto &info = mir.types.data[pointee];
  if (info.kind == rust_typet::slice)
    return valid_pointee_of(value, info.pointee, true, walk);
  if (tail_kind(pointee) != rust_typet::dyn_)
    return valid_pointee_of(value, pointee, false, walk);
  // The vtable names one of the concrete types coerced to the `dyn`. A pointer
  // to a struct such as `ManuallyDrop<dyn Trait>` may be read from one to the
  // `dyn`, which has no alignment; that is accepted if the tail is found
  // without it.
  const type2tc number = get_uint64_type();
  const expr2tc vtable = member2tc(number, value, "vtable");
  const bool has_align = info.kind == rust_typet::tail_struct;
  const auto &coerced = mir.types.data[tail(pointee)].discriminants;
  expr2tc valid = gen_false_expr();
  for (size_t i = 0; i + 1 < coerced.size; i += 2)
  {
    const uint64_t tag = coerced.data[i];
    const size_t concrete = type_index(coerced.data[i + 1]);
    expr2tc named = equality2tc(vtable, constant_int2tc(number, BigInt(tag)));
    if (has_align)
    {
      const uint64_t align = alignment_of(types[concrete]).to_uint64();
      const expr2tc aligned = equality2tc(
        vtable,
        constant_int2tc(number, BigInt(dyn_metadata(tag, types[concrete]))));
      named = align > 1 && is_tail_fixed(pointee, align)
                ? expr2tc(or2tc(named, aligned))
                : aligned;
    }
    valid = or2tc(
      valid,
      conjoin(
        named,
        has_align ? expr2tc()
                  : valid_pointee_of(value, concrete, false, walk)));
  }
  return valid;
}

// valid_pointee() for a pointee, or for the elements of a slice, of the type
// `pointee`: its first and last bytes can be read. An alignment that
// `repr(align)` raises is not required: a field of such a type may be placed at
// less (see object_type).
expr2tc convertert::valid_pointee_of(
  const expr2tc &value,
  size_t pointee,
  bool slice,
  const validity_walkt &walk) const
{
  if (walk.raw)
    return expr2tc();
  const expr2tc pointer = thin_pointer(value);
  expr2tc valid;
  const auto &[align, size] =
    std::tie(mir.types.data[pointee].align, mir.types.data[pointee].size);
  if (align > 1)
  {
    const uint64_t placed = alignment_of(types[pointee]).to_uint64();
    valid = is_aligned(address(pointer), std::min(align, placed));
  }
  if (walk.may_dangle || !size)
    return valid;
  // An object takes the lowered size, which may differ from rustc's.
  const type2tc number = size_type2();
  const BigInt lowered = type_byte_size(types[pointee]);
  const expr2tc end =
    constant_int2tc(number, std::min(BigInt(size), lowered) - BigInt(1));
  const expr2tc first = readable(pointer, gen_zero(number));
  if (!slice)
    return conjoin(valid, and2tc(first, readable(pointer, end)));
  const expr2tc length = member2tc(number, value, "len");
  const expr2tc last = mul2tc(
    number,
    sub2tc(number, length, gen_one(number)),
    constant_int2tc(number, lowered));
  // "The total size of the slice must be no larger than isize::MAX."
  const BigInt most = (BigInt::power2(63) - BigInt(1)) / BigInt(size);
  const expr2tc in_memory = and2tc(
    lessthanequal2tc(length, constant_int2tc(number, most)),
    and2tc(first, readable(pointer, add2tc(number, last, end))));
  return conjoin(
    valid, or2tc(equality2tc(length, gen_zero(number)), in_memory));
}

expr2tc convertert::valid_fields(
  const expr2tc &value,
  size_t type,
  const validity_walkt &walk) const
{
  const auto &info = mir.types.data[type];
  validate_slice(info.validity);
  if (info.validity.size && info.validity.size != info.fields.size)
    invalid("field validity count mismatch");
  expr2tc valid;
  for (size_t i = 0; i < info.fields.size; ++i)
  {
    const auto rule = info.validity.size ? info.validity.data[i].kind
                                         : rust_validity_kindt::by_type;
    if (rule == rust_validity_kindt::any)
      continue;
    if (rule == rust_validity_kindt::none)
      return gen_false_expr();
    const size_t member_type = info.fields.data[i];
    const expr2tc member = field(value, type, i);
    validity_walkt inner = walk;
    inner.may_dangle |= rule == rust_validity_kindt::may_dangle;
    inner.owner |= rule == rust_validity_kindt::owner;
    const rust_typet k = kind(member_type);
    const bool owned = rule == rust_validity_kindt::range && inner.owner &&
                       k == rust_typet::reference;
    if (!owned)
      valid = conjoin(valid, valid_value(member, member_type, inner));
    if (rule == rust_validity_kindt::range)
    {
      const expr2tc bits = k == rust_typet::reference
                             ? address(thin_pointer(member))
                             : bit_pattern(member, k);
      valid = conjoin(valid, in_range(bits, info.validity.data[i]));
      if (owned)
        valid = conjoin(valid, valid_pointee(member, member_type, inner));
    }
  }
  return valid;
}

// Whether the place `value` holds a valid value of its type, or nil if every
// bit pattern is one.
expr2tc convertert::valid_value(
  const expr2tc &value,
  size_t type,
  const validity_walkt &walk) const
{
  switch (kind(type))
  {
  case rust_typet::boolean:
    return lessthanequal2tc(value, gen_one(value->type));
  case rust_typet::char_:
    return valid_char(value);
  case rust_typet::enum_:
    return valid_enum(value, type, walk);
  case rust_typet::array:
    return valid_array(value, type, walk);
  case rust_typet::tuple:
  case rust_typet::struct_:
    return valid_fields(value, type, walk);
  case rust_typet::reference:
    return valid_reference(value, type, walk);
  case rust_typet::fn_pointer:
    return notequal2tc(value, gen_zero(value->type));
  default:
    return expr2tc();
  }
}

// `index` is never assigned, so it holds an arbitrary value; a nondet would be
// listed as an input of the program in a generated test case.
void convertert::check_validity(const rust_statementt &object)
{
  const auto [value, type] = place(object.lhs);
  const expr2tc index = place(object.rhs).first;
  const expr2tc valid =
    object.variant ? valid_tag(value, type) : valid_value(value, type, {index});
  if (is_nil_expr(valid))
    return;
  auto check = location(object.line);
  check.comment("read of an invalid value");
  body.push_back(code_assert2tc(valid, check));
}

// A local that is never assigned holds an arbitrary value; a nondet would be
// listed as an input of the program. The `$` hides it in a counterexample.
expr2tc convertert::arbitrary(const type2tc &type, const locationt &loc)
{
  const std::string id =
    function_id + "@arbitrary$" + std::to_string(body.size());
  const expr2tc result = declare_local(id, type, false);
  auto unscoped = loc;
  unscoped.set("#unscoped", true);
  body.push_back(code_decl2tc(type, id, expr2tc(), unscoped));
  return result;
}

// If `when` holds, the tracked byte is now the one at `offset` in the object
// `pointer` points into.
void convertert::track(
  const expr2tc &when,
  const expr2tc &pointer,
  const expr2tc &offset,
  const locationt &loc)
{
  const expr2tc object = symbol2tc(pointer_type2(), tracked_object_id);
  body.push_back(code_assign2tc(
    tracked_offset(),
    if2tc(size_type2(), when, offset, tracked_offset()),
    loc));
  body.push_back(code_assign2tc(
    object,
    if2tc(object->type, when, pointer_object2tc(object->type, pointer), object),
    loc));
}

void convertert::initialise(const expr2tc &where, const locationt &loc)
{
  if (!track_uninit)
    return;
  body.push_back(
    code_assign2tc(uninit(), and2tc(uninit(), not2tc(where)), loc));
}

// The bytes of a new allocation from `start` on are uninitialised. An offset
// beyond its end is none that a valid access has.
void convertert::allocate_tracked(
  const expr2tc &pointer,
  const expr2tc &start,
  const locationt &loc)
{
  const expr2tc offset = arbitrary(size_type2(), loc);
  const expr2tc chosen = arbitrary(get_bool_type(), loc);
  const expr2tc when = and2tc(chosen, greaterthanequal2tc(offset, start));
  track(when, pointer, offset, loc);
  body.push_back(code_assign2tc(uninit(), or2tc(uninit(), when), loc));
}

// The bytes from `start` on of the place `object` are given no value, as all
// those of a `MaybeUninit::uninit()` are.
void convertert::deinitialise(
  const rust_operandt &object,
  const locationt &loc,
  const BigInt &start)
{
  const expr2tc pointer = followed_address(object);
  if (!pointer)
    return;
  const expr2tc offset = arbitrary(size_type2(), loc);
  const expr2tc distance = sub2tc(size_type2(), offset, offset_of(pointer));
  const expr2tc in_object =
    lessthan2tc(distance, size_of(place(object).second));
  const expr2tc after_start =
    greaterthanequal2tc(distance, constant_int2tc(size_type2(), start));
  deinitialise(pointer, offset, and2tc(after_start, in_object), loc);
}

// If `where` holds, the byte at `offset` in the object `pointer` points into
// has no value, and may be the tracked one.
void convertert::deinitialise(
  const expr2tc &pointer,
  const expr2tc &offset,
  const expr2tc &where,
  const locationt &loc)
{
  const expr2tc when = arbitrary(get_bool_type(), loc);
  body.push_back(code_assign2tc(when, and2tc(when, where), loc));
  track(when, pointer, offset, loc);
  body.push_back(code_assign2tc(uninit(), or2tc(uninit(), when), loc));
}

// The padding of `value`, which was written to `pointer`, has no value.
void convertert::deinitialise_padding(
  const expr2tc &pointer,
  const expr2tc &value,
  size_t type,
  const locationt &loc)
{
  if (
    !leaves_padding[type] || !pointer || type_byte_size(types[type]).is_zero())
    return;
  const expr2tc offset = arbitrary(size_type2(), loc);
  const expr2tc distance = sub2tc(size_type2(), offset, offset_of(pointer));
  const expr2tc data = holds_data(type, distance, data_uset::value, value);
  if (data)
    deinitialise(
      pointer,
      offset,
      and2tc(lessthan2tc(distance, size_of(type)), not2tc(data)),
      loc);
}

// A copy of `size` untyped bytes also copies that they are uninitialised: the
// tracked byte may follow the copy, and does if the source is not used again.
// If it does not, the target's bytes count as initialised.
void convertert::copy_tracked(
  const expr2tc &source,
  const expr2tc &target,
  const expr2tc &size,
  const locationt &loc,
  bool moves)
{
  if (!track_uninit || !source || !target)
    return;
  const expr2tc follow = arbitrary(get_bool_type(), loc);
  const expr2tc within = tracked_within(source, size);
  body.push_back(code_assign2tc(
    follow, moves ? within : expr2tc(and2tc(follow, within)), loc));
  body.push_back(code_assign2tc(
    uninit(),
    and2tc(uninit(), or2tc(follow, not2tc(tracked_within(target, size)))),
    loc));
  track(
    follow,
    target,
    add2tc(size_type2(), tracked_distance(source), offset_of(target)),
    loc);
}

// A swap exchanges the bytes at `x` and `y`. Where the two overlap, `y`
// receives what `x` held.
void convertert::swap_tracked(
  const expr2tc &x,
  const expr2tc &y,
  const expr2tc &size,
  const locationt &loc)
{
  if (!track_uninit)
    return;
  const type2tc &number = size->type;
  const expr2tc from_x = arbitrary(get_bool_type(), loc);
  const expr2tc from_y = arbitrary(get_bool_type(), loc);
  body.push_back(code_assign2tc(from_x, tracked_within(x, size), loc));
  body.push_back(code_assign2tc(
    from_y, and2tc(not2tc(from_x), tracked_within(y, size)), loc));
  const expr2tc to_x = add2tc(number, tracked_distance(y), offset_of(x));
  const expr2tc to_y = add2tc(number, tracked_distance(x), offset_of(y));
  const expr2tc overwritten = and2tc(
    same_object2tc(x, y),
    lessthan2tc(sub2tc(number, to_x, offset_of(y)), size));
  body.push_back(code_assign2tc(
    uninit(),
    and2tc(uninit(), or2tc(not2tc(from_y), not2tc(overwritten))),
    loc));
  track(from_x, y, to_y, loc);
  track(from_y, x, to_x, loc);
}

// The distance of the byte `offset` of an object from `member`, a place in it.
expr2tc member_distance(const expr2tc &offset, const expr2tc &member)
{
  expr2tc start = typecast2tc(offset->type, compute_pointer_offset(member));
  simplify(start);
  if (is_sub2t(offset) && is_constant_int2t(to_sub2t(offset).side_2))
  {
    start = add2tc(offset->type, to_sub2t(offset).side_2, start);
    simplify(start);
    return sub2tc(offset->type, to_sub2t(offset).side_1, start);
  }
  return sub2tc(offset->type, offset, start);
}

// Whether that byte is one of the `size` bytes of `member`.
expr2tc
within_member(const expr2tc &offset, const expr2tc &member, const BigInt &size)
{
  return lessthan2tc(
    member_distance(offset, member), constant_int2tc(offset->type, size));
}

// Whether some field of the union type has data in the byte `offset`, or nil if
// one has in every byte.
expr2tc convertert::union_data(size_t type, const expr2tc &offset) const
{
  const auto &fields = mir.types.data[type].fields;
  std::vector<expr2tc> members;
  for (size_t i = 0; i < fields.size; ++i)
  {
    const BigInt size = type_byte_size(types[fields.data[i]]);
    const expr2tc data = holds_data(fields.data[i], offset, data_uset::value);
    if (!data && size == type_byte_size(types[type]))
      return expr2tc();
    members.push_back(
      conjoin(lessthan2tc(offset, constant_int2tc(offset->type, size)), data));
  }
  return disjunction(members);
}

// Whether the byte `offset` of a value of the enum type is one of its tag, and
// the size of the tag.
std::pair<expr2tc, BigInt>
convertert::tag_data(size_t type, const expr2tc &offset) const
{
  const expr2tc value = symbol2tc(types[type], "enum");
  const expr2tc tag = mir.types.data[type].niche_path.size
                        ? thin_pointer(niche_tag(value, type).first)
                        : field(value, type, 0);
  const BigInt size = type_byte_size(tag->type);
  return {within_member(offset, tag, size), size};
}

// holds_data() of an enum: whether the byte `offset` is in its tag or holds
// data of its active variant. Of any variant if `value` is nil.
expr2tc convertert::enum_data(
  size_t type,
  const expr2tc &offset,
  data_uset use,
  const expr2tc &value) const
{
  const auto &info = mir.types.data[type];
  if (use == data_uset::read)
    return tag_data(type, offset).first;
  // The driver gives no offsets if this object is not laid out as rustc's.
  if (use == data_uset::write || !info.offsets.size || info.is_bucket)
    return expr2tc();
  const auto [tag, tag_size] = tag_data(type, offset);
  std::vector<expr2tc> members{tag};
  size_t full = 0;
  size_t inhabited = 0;
  for (size_t v = 0; v + 1 < info.fields.size; ++v)
  {
    if (is_uninhabited(info, v))
      continue;
    ++inhabited;
    const size_t payload = info.fields.data[v + 1];
    BigInt size = type_byte_size(types[payload]);
    expr2tc data;
    if (!size.is_zero())
    {
      const expr2tc start = field(symbol2tc(types[type], "enum"), type, v + 1);
      data = holds_data(
        payload,
        member_distance(offset, start),
        data_uset::value,
        field(value, type, v + 1));
      members.push_back(conjoin(
        value ? has_variant(value, type, v) : value,
        conjoin(within_member(offset, start, size), data)));
    }
    // Without a tag of its own, the enum's tag is in each payload with a size.
    if (!info.niche_path.size || size.is_zero())
      size += tag_size;
    full += !data && size == type_byte_size(types[type]);
  }
  return full && (!value || full == inhabited) ? expr2tc()
                                               : disjunction(members);
}

// Whether the byte `offset` of a value of the type holds data, or nil if every
// byte does. Padding holds none. A read may find any byte of a `MaybeUninit`, a
// union or an enum's payload uninitialised, but not of an enum's tag; a write
// counts as writing them all, except those of a union that are padding in each
// of its fields. `value`, if not nil, says which variant of an enum is active.
expr2tc convertert::holds_data(
  size_t type,
  const expr2tc &offset,
  data_uset use,
  const expr2tc &value) const
{
  const auto &info = mir.types.data[type];
  const type2tc &number = offset->type;
  switch (info.kind)
  {
  case rust_typet::unit:
    return gen_false_expr();
  case rust_typet::array:
  {
    // Not zero, as the array is not empty.
    const expr2tc size =
      constant_int2tc(number, type_byte_size(types[info.pointee]));
    const expr2tc length = constant_int2tc(number, BigInt(info.length));
    return holds_data(
      info.pointee,
      modulus2tc(number, offset, size),
      use,
      value ? expr2tc(index2tc(
                types[info.pointee],
                value,
                modulus2tc(number, div2tc(number, offset, size), length)))
            : value);
  }
  case rust_typet::union_:
    return use == data_uset::read ? gen_false_expr() : union_data(type, offset);
  case rust_typet::enum_:
    if (is_single_variant(info))
    {
      const size_t number = info.untagged + 1;
      const expr2tc start = field(symbol2tc(types[type], "enum"), type, number);
      return holds_data(
        info.fields.data[number],
        member_distance(offset, start),
        use,
        field(value, type, number));
    }
    return enum_data(type, offset, use, value);
  case rust_typet::tuple:
  case rust_typet::struct_:
  {
    std::vector<expr2tc> members;
    BigInt full = 0;
    for (size_t i = 0; i < info.fields.size; ++i)
    {
      const size_t member = info.fields.data[i];
      const bool any = info.validity.size &&
                       info.validity.data[i].kind == rust_validity_kindt::any;
      // The padding of a `MaybeUninit` matters, that of a coroutine's locals
      // does not.
      if (any && (use != data_uset::value || info.fields.size != 1))
        return use == data_uset::read ? gen_false_expr() : expr2tc();
      const BigInt size = type_byte_size(types[member]);
      if (size.is_zero())
        continue;
      const expr2tc place = field(symbol2tc(types[type], "struct"), type, i);
      const expr2tc data = holds_data(
        member,
        member_distance(offset, place),
        use,
        any ? expr2tc() : field(value, type, i));
      if (!data)
        full += size;
      members.push_back(conjoin(within_member(offset, place, size), data));
    }
    return full == type_byte_size(types[type]) ? expr2tc()
                                               : disjunction(members);
  }
  default:
    return expr2tc();
  }
}

void convertert::find_maybe_uninit()
{
  // A type held by value has an earlier entry.
  const auto holds = [this](size_t member) {
    return maybe_uninit[index(member, maybe_uninit.size())];
  };
  for (size_t i = 0; i < mir.types.size; ++i)
  {
    const auto &info = mir.types.data[i];
    bool found = info.kind == rust_typet::union_;
    if (info.kind == rust_typet::array)
      found = holds(info.pointee);
    else if (is_aggregate(info.kind) || info.kind == rust_typet::enum_)
      found |= std::any_of(
                 info.validity.data,
                 info.validity.data + info.validity.size,
                 [](const rust_validityt &validity) {
                   return validity.kind == rust_validity_kindt::any;
                 }) ||
               std::any_of(
                 info.fields.data, info.fields.data + info.fields.size, holds);
    maybe_uninit.push_back(found);
  }
}

// The locals of which the function takes the address, or that may hold
// uninitialised data. Any function may take the address of a static item.
std::vector<bool> convertert::followed_locals(const rust_functiont &input) const
{
  std::vector<bool> result;
  for (size_t i = 0; i < input.locals.size; ++i)
  {
    const auto &local = input.locals.data[i];
    result.push_back(
      local.is_static == 2 || maybe_uninit[type_index(local.type)]);
  }
  for (size_t i = 0; i < input.blocks.size; ++i)
  {
    const auto &statements = input.blocks.data[i].statements;
    validate_slice(statements);
    for (size_t j = 0; j < statements.size; ++j)
    {
      const auto &object = statements.data[j].lhs;
      if (statements.data[j].op != rust_opt::ref || object.is_local != 1)
        continue;
      const auto &projection = object.projection;
      if (
        std::none_of(
          projection.data,
          projection.data + projection.size,
          [](const rust_projectiont &p) {
            return p.kind == rust_projection_kindt::deref;
          }))
        result[index(object.value, result.size())] = true;
    }
  }
  return result;
}

// The address of a place of a type with a size that is reached through a
// pointer or in a local that is `followed`, otherwise nil.
expr2tc convertert::followed_address(const expr2tc &value, bool followed) const
{
  expr2tc base = value;
  while (is_member2t(base) || is_index2t(base))
    base = is_member2t(base) ? to_member2t(base).source_value
                             : to_index2t(base).source_value;
  const type2tc bytes = pointer_type2tc(get_uint8_type());
  expr2tc start;
  if (is_dereference2t(base))
    start = typecast2tc(bytes, expr2tc(to_dereference2t(base).value));
  else if (followed && is_symbol2t(base))
    start = typecast2tc(bytes, address_of2tc(base->type, base));
  else
    return expr2tc();
  expr2tc offset = compute_pointer_offset(value);
  simplify(offset);
  return is_constant_int2t(offset) && to_constant_int2t(offset).value.is_zero()
           ? start
           : expr2tc(add2tc(bytes, start, offset));
}

expr2tc convertert::followed_address(const rust_operandt &object) const
{
  if (!track_uninit || object.is_local != 1)
    return expr2tc();
  const auto [value, type] = place(object);
  if (is_unsized(kind(type)) || type_byte_size(types[type]).is_zero())
    return expr2tc();
  return followed_address(value, locals[object.value].followed);
}

expr2tc convertert::size_of(size_t type) const
{
  return constant_int2tc(size_type2(), type_byte_size(types[type]));
}

expr2tc convertert::passed(const expr2tc &offset) const
{
  const type2tc byte = get_uint8_type();
  return add2tc(
    pointer_type2tc(byte),
    address_of2tc(byte, symbol2tc(byte, passed_id)),
    offset);
}

// A `MaybeUninit` copied by value keeps its uninitialised bytes.
void convertert::copy_value(
  const rust_operandt &source,
  const expr2tc &target,
  size_t type,
  const locationt &loc)
{
  if (maybe_uninit[type])
    copy_tracked(followed_address(source), target, size_of(type), loc);
}

// The uninitialised bytes a statement gives its destination, all of whose bytes
// count as written before.
void convertert::copy_values(const rust_statementt &object)
{
  if (object.dst.is_local != 1)
    return;
  auto [dst, type] = place(object.dst);
  const auto loc = location(object.line);
  if (!maybe_uninit[type])
    return;
  const bool followed = locals[object.dst.value].followed;
  const expr2tc start = followed_address(object.dst);
  const auto &info = mir.types.data[type];
  switch (object.op)
  {
  case rust_opt::use:
  case rust_opt::maybe_uninit_array:
    copy_value(object.lhs, start, type, loc);
    return;
  case rust_opt::union_aggregate:
  {
    const bool is_union = info.kind == rust_typet::union_;
    if (!is_union && !object.variant)
    {
      deinitialise(object.dst, loc);
      return;
    }
    const size_t member = info.fields.data[is_union ? object.variant : 0];
    copy_value(object.operands.data[0], start, member, loc);
    const BigInt written = type_byte_size(types[member]);
    if (written < type_byte_size(types[type]))
      deinitialise(object.dst, loc, written);
    return;
  }
  case rust_opt::repeat:
  {
    if (!start)
      return;
    const expr2tc size = size_of(info.pointee);
    const expr2tc element = arbitrary(size_type2(), loc);
    const expr2tc in_array =
      lessthan2tc(element, constant_int2tc(size_type2(), info.length));
    body.push_back(code_assume2tc(in_array, loc));
    copy_value(
      object.lhs,
      add2tc(start->type, start, mul2tc(size_type2(), element, size)),
      info.pointee,
      loc);
    return;
  }
  case rust_opt::aggregate:
    break;
  default:
    return;
  }
  if (info.kind == rust_typet::enum_)
  {
    dst = field(dst, type, object.variant + 1);
    type = info.fields.data[object.variant + 1];
  }
  const auto &members = mir.types.data[type];
  for (size_t i = 0; i < object.operands.size; ++i)
  {
    const bool array = members.kind == rust_typet::array;
    const size_t member = array ? members.pointee : members.fields.data[i];
    if (!maybe_uninit[member])
      continue;
    const expr2tc target =
      array ? expr2tc(index2tc(
                types[member], dst, constant_int2tc(size_type2(), BigInt(i))))
            : field(dst, type, i);
    copy_value(
      object.operands.data[i], followed_address(target, followed), member, loc);
  }
}

void convertert::pass_arguments(const rust_terminatort &object)
{
  if (!track_uninit)
    return;
  BigInt start = 0;
  for (size_t i = 0; i < object.args.size; ++i)
  {
    if (object.args.data[i].is_local != 1)
      continue;
    const size_t type = place(object.args.data[i]).second;
    if (!maybe_uninit[type])
      continue;
    copy_value(
      object.args.data[i],
      passed(constant_int2tc(size_type2(), start)),
      type,
      location(object.line));
    start += type_byte_size(types[type]);
  }
}

void convertert::pass_result(const locationt &loc)
{
  const auto &result = locals.front();
  if (track_uninit && maybe_uninit[result.type])
    copy_tracked(
      followed_address(result.symbol, true),
      passed(gen_zero(size_type2())),
      size_of(result.type),
      loc,
      true);
}

void convertert::receive_result(const rust_terminatort &object)
{
  if (object.op != rust_opt::call && object.op != rust_opt::call_indirect)
    return;
  const size_t type = place(object.dst).second;
  const expr2tc target = followed_address(object.dst);
  const auto loc = location(object.line);
  if (maybe_uninit[type])
    copy_tracked(
      passed(gen_zero(size_type2())), target, size_of(type), loc, true);
  deinitialise_padding(target, place(object.dst).first, type, loc);
}

void convertert::receive_parameters(const rust_functiont &input)
{
  if (!track_uninit)
    return;
  BigInt start = 0;
  for (size_t i = 1; i <= input.arg_count; ++i)
  {
    const size_t type = locals[i].type;
    const expr2tc target =
      followed_address(locals[i].symbol, locals[i].followed);
    if (maybe_uninit[type])
    {
      copy_tracked(
        passed(constant_int2tc(size_type2(), start)),
        target,
        size_of(type),
        location(0),
        true);
      start += type_byte_size(types[type]);
    }
    deinitialise_padding(target, locals[i].symbol, type, location(0));
  }
}

// Whether the tracked byte is uninitialised and holds data of the place
// `object`, or nil if the place is not followed.
expr2tc
convertert::tracked_data(const rust_operandt &object, data_uset use) const
{
  const expr2tc pointer = followed_address(object);
  return pointer ? tracked_data(pointer, place(object).second, use) : expr2tc();
}

// The same of the value of the type at `pointer`.
expr2tc convertert::tracked_data(
  const expr2tc &pointer,
  size_t type,
  data_uset use) const
{
  return conjoin(
    tracked_within(
      pointer, constant_int2tc(size_type2(), type_byte_size(types[type]))),
    holds_data(type, tracked_distance(pointer), use));
}

void convertert::check_initialised(const expr2tc &where, const locationt &loc)
{
  if (!track_uninit)
    return;
  auto check = loc;
  check.comment("read of uninitialised memory");
  body.push_back(code_assert2tc(not2tc(where), check));
}

void convertert::check_initialised(const rust_operandt &object, size_t line)
{
  const expr2tc where = tracked_data(object, data_uset::read);
  if (where && !is_false(where))
    check_initialised(where, location(line));
}

// The operands a statement reads. The others only name a place.
void convertert::check_initialised(const rust_statementt &object)
{
  switch (object.op)
  {
  case rust_opt::ref:
  case rust_opt::length:
  case rust_opt::deref_check:
  case rust_opt::valid_value:
  case rust_opt::extent:
    return;
  default:
    break;
  }
  check_initialised(object.lhs, object.line);
  check_initialised(object.rhs, object.line);
  validate_slice(object.operands);
  for (size_t i = 0; i < object.operands.size; ++i)
    check_initialised(object.operands.data[i], object.line);
}

void convertert::check_initialised(const rust_terminatort &object)
{
  if (object.op == rust_opt::length)
    return;
  check_initialised(object.arg, object.line);
  validate_slice(object.args);
  for (size_t i = 0; i < object.args.size; ++i)
    check_initialised(object.args.data[i], object.line);
}

// An element that a loop reads through `element`, a dereference.
void convertert::check_element(const expr2tc &element, const locationt &loc)
{
  check_initialised(
    tracked_within(
      to_dereference2t(element).value,
      constant_int2tc(size_type2(), type_byte_size(element->type))),
    loc);
}

void convertert::written(const rust_operandt &dst, size_t line)
{
  const expr2tc where = tracked_data(dst, data_uset::write);
  if (where && !is_false(where))
    initialise(where, location(line));
}

// A function that chooses one of its places replaces the one another function
// chose: the program is also checked for its not choosing.
void convertert::freeze(const rust_functiont &input)
{
  chosen.clear();
  validate_slice(input.frozen);
  const auto loc = location(0);
  const type2tc byte = get_uint8_type();
  const expr2tc start = symbol2tc(pointer_type2tc(byte), frozen_id);
  for (size_t i = 0; i < input.frozen.size; ++i)
  {
    const auto [value, type] = place(input.frozen.data[i]);
    if (type_byte_size(types[type]).is_zero())
      continue;
    const expr2tc choice = arbitrary(get_bool_type(), loc);
    body.push_back(code_assign2tc(
      start,
      if2tc(start->type, choice, followed_address(value, true), start),
      loc));
    body.push_back(code_assign2tc(
      frozen_size(),
      if2tc(size_type2(), choice, size_of(type), frozen_size()),
      loc));
    chosen.push_back(choice);
  }
}

void convertert::unfreeze(const locationt &loc)
{
  if (!chosen.empty())
    body.push_back(code_assign2tc(
      frozen_size(),
      if2tc(
        size_type2(),
        disjunction(chosen),
        gen_zero(size_type2()),
        frozen_size()),
      loc));
}

// Asserts that no byte of the `size` ones at `pointer` is frozen.
void convertert::check_frozen(
  const expr2tc &pointer,
  const expr2tc &size,
  const locationt &loc)
{
  if (!track_frozen)
    return;
  const expr2tc start = symbol2tc(pointer_type2tc(get_uint8_type()), frozen_id);
  const expr2tc after =
    sub2tc(size_type2(), offset_of(pointer), offset_of(start));
  const expr2tc before =
    sub2tc(size_type2(), offset_of(start), offset_of(pointer));
  const expr2tc overlap =
    or2tc(lessthan2tc(after, frozen_size()), lessthan2tc(before, size));
  auto check = loc;
  check.comment(
    "dereference failure: write access to const object captured by a closure");
  body.push_back(code_assert2tc(
    not2tc(and2tc(
      and2tc(
        greaterthan2tc(frozen_size(), gen_zero(size_type2())),
        greaterthan2tc(size, gen_zero(size_type2()))),
      and2tc(same_object2tc(pointer, start), overlap))),
    check));
}

// A place in a local is not frozen: only a pointer leads to a captured variable
// outside its own function.
void convertert::check_frozen(const rust_operandt &dst, size_t line)
{
  if (!track_frozen || dst.is_local != 1)
    return;
  const auto [value, type] = place(dst);
  if (is_unsized(kind(type)) || type_byte_size(types[type]).is_zero())
    return;
  if (const expr2tc pointer = followed_address(value, false))
    check_frozen(pointer, size_of(type), location(line));
}

// `get_disjoint_unchecked_mut(indices)` in the crate's unsafe code: the
// indices must not overlap, or two `&mut` alias an element. The rule is core's
// `GetDisjointMutIndex::is_overlapping`: equal `usize`s, `a.start < b.end &&
// b.start < a.end` for `Range` and `<=` for `RangeInclusive`.
void convertert::distinct_indices(const rust_statementt &object)
{
  const expr2tc indices = operand(object.lhs).first;
  if (!is_array_type(indices->type) || object.variant > 2)
    invalid("distinct_indices operand");
  const array_type2t &array = to_array_type(indices->type);
  if (!is_constant_int2t(array.array_size))
    invalid("distinct_indices of an array of unknown length");
  const uint64_t length = to_constant_int2t(array.array_size).as_ulong();
  const auto element = [&](uint64_t i) {
    return index2tc(
      array.subtype, indices, constant_int2tc(size_type2(), BigInt(i)));
  };
  const auto field = [&](const expr2tc &range, const char *name) {
    const auto number = struct_union_get_component_number(array.subtype, name);
    if (!number)
      invalid("distinct_indices of a range without start and end");
    return member2tc(
      to_struct_type(array.subtype).members[*number], range, name);
  };
  const auto overlap = [&](uint64_t i, uint64_t j) -> expr2tc {
    const expr2tc a = element(i);
    const expr2tc b = element(j);
    if (object.variant == 0)
      return equality2tc(a, b);
    const auto before = [&](const expr2tc &x, const expr2tc &y) -> expr2tc {
      return object.variant == 1 ? expr2tc(lessthan2tc(x, y))
                                 : expr2tc(lessthanequal2tc(x, y));
    };
    return and2tc(
      before(field(a, "start"), field(b, "end")),
      before(field(b, "start"), field(a, "end")));
  };
  auto loc = location(object.line);
  loc.comment("get_disjoint_unchecked_mut: indices overlap");
  for (uint64_t i = 0; i < length; ++i)
    for (uint64_t j = i + 1; j < length; ++j)
      body.push_back(code_assert2tc(not2tc(overlap(i, j)), loc));
}

// `CStr::from_bytes_with_nul_unchecked(bytes)` in the crate's unsafe code:
// undefined behaviour unless `bytes` ends in a nul and holds no other. "No
// other" is asserted of a nondeterministic index below the last one, which
// covers every index without a loop over a symbolic length.
void convertert::nul_terminated(const rust_statementt &object)
{
  const expr2tc bytes = operand(object.lhs).first;
  const expr2tc index = operand(object.rhs).first;
  if (!is_struct_type(bytes->type))
    invalid("nul_terminated operand");
  const auto &members = to_struct_type(bytes->type).members;
  if (members.size() != 2 || !is_pointer_type(members[0]))
    invalid("nul_terminated of a non-slice");
  const type2tc element = pointee_of(members[0]);
  const expr2tc data = member2tc(members[0], bytes, "data");
  const expr2tc len = member2tc(size_type2(), bytes, "len");
  const auto at = [&](const expr2tc &offset) {
    return dereference2tc(element, add2tc(members[0], data, offset));
  };
  const expr2tc last = sub2tc(size_type2(), len, gen_one(size_type2()));
  const expr2tc nonempty = notequal2tc(len, gen_zero(size_type2()));
  auto loc = location(object.line);
  loc.comment("from_bytes_with_nul_unchecked: input was not nul-terminated");
  body.push_back(code_assert2tc(nonempty, loc));
  body.push_back(code_assume2tc(nonempty, loc));
  body.push_back(code_assert2tc(equality2tc(at(last), gen_zero(element)), loc));
  loc.comment("from_bytes_with_nul_unchecked: input contained interior nul");
  body.push_back(code_assign2tc(index, gen_nondet(size_type2()), loc));
  body.push_back(code_ifthenelse2tc(
    lessthan2tc(index, last),
    code_assert2tc(notequal2tc(at(index), gen_zero(element)), loc),
    expr2tc(),
    loc));
}

// `core::slice::memchr::memrchr(x, text)`: `Some(i)` for the greatest `i` with
// `text[i] == x`, else `None`. Not inline, so rustc exports no MIR for it. Each
// byte is read through its own dereference, which symex checks.
void convertert::memrchr(const rust_statementt &object)
{
  validate_slice(object.operands);
  if (object.operands.size != 1)
    invalid("memrchr takes a loop index");
  const auto [needle, needle_kind] = operand(object.lhs);
  const expr2tc slice = operand(object.rhs).first;
  const auto [dst, dst_type] = place(object.dst);
  const expr2tc index = place(object.operands.data[0]).first;
  if (needle_kind != rust_typet::u8 || !is_struct_type(slice->type))
    invalid("memrchr operands");
  const auto &members = to_struct_type(slice->type).members;
  const auto &info = mir.types.data[dst_type];
  if (
    members.size() != 2 || !is_pointer_type(members[0]) ||
    to_pointer_type(members[0]).subtype != needle->type ||
    info.kind != rust_typet::enum_ || info.fields.size != 3 ||
    text(info.field_names.data[1]) != "None" ||
    text(info.field_names.data[2]) != "Some")
    invalid("memrchr operands");
  const expr2tc data = member2tc(members[0], slice, "data");
  const expr2tc len = member2tc(size_type2(), slice, "len");
  const auto option = [&](size_t variant, const std::vector<expr2tc> &payload) {
    std::vector<expr2tc> fields{constant(
      kind(info.fields.data[0]),
      info.discriminants.data[2 * variant],
      info.discriminants.data[2 * variant + 1])};
    for (size_t i = 1; i < 3; ++i)
      fields.push_back(
        i == variant + 1 ? padded_value(types[info.fields.data[i]], payload)
                         : gen_zero(types[info.fields.data[i]]));
    return padded_value(types[dst_type], fields);
  };
  const auto loc = location(object.line);
  const std::string label =
    "memrchr" + std::to_string(object.operands.data[0].value);
  body.push_back(code_assign2tc(index, len, loc));
  body.push_back(
    code_label2tc(label, code_block2tc(std::vector<expr2tc>{}), loc));
  body.push_back(code_ifthenelse2tc(
    equality2tc(index, gen_zero(size_type2())),
    code_goto2tc(label + "_none", loc),
    expr2tc(),
    loc));
  body.push_back(code_assign2tc(
    index, sub2tc(size_type2(), index, gen_one(size_type2())), loc));
  const expr2tc byte =
    dereference2tc(needle->type, add2tc(members[0], data, index));
  check_element(byte, loc);
  body.push_back(code_ifthenelse2tc(
    equality2tc(byte, needle),
    code_block2tc(
      std::vector<expr2tc>{
        code_assign2tc(dst, option(1, {index}), loc),
        code_goto2tc(label + "_end", loc)}),
    expr2tc(),
    loc));
  body.push_back(code_goto2tc(label, loc));
  body.push_back(
    code_label2tc(label + "_none", code_block2tc(std::vector<expr2tc>{}), loc));
  body.push_back(code_assign2tc(dst, option(0, {}), loc));
  body.push_back(
    code_label2tc(label + "_end", code_block2tc(std::vector<expr2tc>{}), loc));
}

// `Rc::from_raw`, `increment_strong_count`, `decrement_strong_count` and
// `Weak::from_raw` take the pointer `into_raw` returned: the address of the
// value in an `RcInner` allocation of `object.overflow` bytes and alignment
// `object.rhs`, `object.variant` bytes in (a `Weak::new` pointer is the address
// `usize::MAX`), or in a static of `object.operands`. The check refuses any
// other pointer, which alloc's body would turn into reads and writes of
// whatever precedes it.
void convertert::rc_raw(const rust_statementt &object)
{
  const expr2tc pointer = operand(object.lhs).first;
  if (!is_pointer_type(pointer->type))
    invalid("rc_raw of a non-pointer");
  const auto number = [](size_t value) {
    return constant_int2tc(size_type2(), BigInt(value));
  };
  expr2tc in_allocation = and2tc(
    equality2tc(allocated_size(pointer), number(object.overflow)),
    equality2tc(allocated_alignment(pointer), operand(object.rhs).first));
  for (size_t i = 0; i < object.operands.size; ++i)
  {
    const expr2tc shared = operand(object.operands.data[i]).first;
    in_allocation = or2tc(
      in_allocation,
      same_object2tc(pointer, address_of2tc(shared->type, shared)));
  }
  in_allocation = and2tc(
    in_allocation,
    equality2tc(
      typecast2tc(
        size_type2(), pointer_offset2tc(signed_size_type2(), pointer)),
      number(object.variant)));
  const expr2tc dangling = equality2tc(address(pointer), gen_ulong(UINT64_MAX));
  body.push_back(assertion(
    or2tc(in_allocation, dangling),
    "the pointer is not the data pointer of an Rc or Arc allocation",
    location(object.line)));
}

// "The associated Rc instance must be valid (i.e. the strong count must be at
// least 1)": a `Weak` keeps the allocation after the last `Rc` is dropped. The
// count is the first field of an `RcInner` or `ArcInner`.
void convertert::rc_strong(const rust_statementt &object)
{
  const expr2tc pointer = operand(object.lhs).first;
  if (!is_pointer_type(pointer->type))
    invalid("rc_strong of a non-pointer");
  const type2tc size = size_type2();
  const type2tc bytes = pointer_type2tc(get_uint8_type());
  const expr2tc start = sub2tc(
    bytes,
    typecast2tc(bytes, pointer),
    constant_int2tc(size, BigInt(object.variant)));
  const expr2tc count =
    dereference2tc(size, typecast2tc(pointer_type2tc(size), start));
  body.push_back(assertion(
    notequal2tc(count, gen_zero(size)),
    "the strong count is zero",
    location(object.line)));
}

// `Box::from_raw` takes a pointer from `Box::into_raw` (or an allocation of
// `T`'s layout from the global allocator): the start of a live heap object of
// `object.overflow` bytes and alignment `object.rhs`.
void convertert::box_raw(const rust_statementt &object)
{
  const expr2tc pointer = operand(object.lhs).first;
  if (!is_pointer_type(pointer->type))
    invalid("box_raw of a non-pointer");
  const expr2tc size = constant_int2tc(size_type2(), BigInt(object.overflow));
  body.push_back(assertion(
    allocation_start(pointer, size),
    "the pointer is not the start of a heap allocation of the box's size",
    location(object.line)));
  body.push_back(assertion(
    equality2tc(allocated_alignment(pointer), operand(object.rhs).first),
    "the layout's alignment differs from the allocation's",
    location(object.line)));
}

// `Vec::from_raw_parts` ("Memory layout" in `std::vec`): the pointer is
// aligned and, unless the element size or the capacity is zero, the start of an
// allocation with the layout of an array of `capacity` elements, which is at
// most `isize::MAX` bytes. alloc's body checks the length and the null pointer.
// That the first elements are valid is not asserted: as for `Vec::set_len`,
// reading one that is not fails.
void convertert::vec_raw(const rust_statementt &object)
{
  const expr2tc pointer = operand(object.lhs).first;
  const expr2tc capacity = operand(object.rhs).first;
  if (!is_pointer_type(pointer->type) || capacity->type != size_type2())
    invalid("vec_raw operands");
  const auto loc = location(object.line);
  if (object.overflow)
  {
    const auto number = [](const BigInt &value) {
      return constant_int2tc(size_type2(), value);
    };
    const BigInt size(object.overflow);
    const expr2tc empty = equality2tc(capacity, gen_zero(size_type2()));
    // `capacity * size` must not wrap.
    const expr2tc bounded =
      lessthanequal2tc(capacity, number((BigInt::power2(63) - 1) / size));
    body.push_back(assertion(
      or2tc(
        empty,
        and2tc(
          bounded,
          allocation_start(
            pointer, mul2tc(size_type2(), capacity, number(size))))),
      "the pointer is not the start of a heap allocation of the vector's "
      "capacity",
      loc));
    body.push_back(assertion(
      or2tc(
        empty,
        equality2tc(
          allocated_alignment(pointer), number(BigInt(object.variant)))),
      "the layout's alignment differs from the allocation's",
      loc));
  }
  check_aligned(pointer, object.variant, "vector of a misaligned pointer", loc);
}

// `core::str::count::{do_count_chars, char_count_general_case}(text)`: the
// number of bytes that are not UTF-8 continuation bytes (`0b10xx_xxxx`). Not
// inline, so rustc exports no MIR for them. Each byte is read through its own
// dereference, which symex checks.
void convertert::count_chars(const rust_statementt &object)
{
  validate_slice(object.operands);
  if (object.operands.size != 1)
    invalid("count_chars takes a loop index");
  const expr2tc text = operand(object.lhs).first;
  const expr2tc dst = place(object.dst).first;
  const expr2tc index = place(object.operands.data[0]).first;
  if (!is_struct_type(text->type))
    invalid("count_chars of a non-slice");
  const auto &members = to_struct_type(text->type).members;
  if (members.size() != 2 || !is_pointer_type(members[0]))
    invalid("count_chars of a non-slice");
  const type2tc element = pointee_of(members[0]);
  if (!is_unsignedbv_type(element) || element->get_width() != 8)
    invalid("count_chars of a non-byte slice");
  const expr2tc data = member2tc(members[0], text, "data");
  const expr2tc len = member2tc(size_type2(), text, "len");
  const expr2tc byte = dereference2tc(element, add2tc(members[0], data, index));
  const auto byte_constant = [&](unsigned value) {
    return constant_int2tc(element, BigInt(value));
  };
  const auto loc = location(object.line);
  const std::string label =
    "count_chars" + std::to_string(object.operands.data[0].value);
  body.push_back(code_assign2tc(dst, gen_zero(size_type2()), loc));
  body.push_back(code_assign2tc(index, gen_zero(size_type2()), loc));
  body.push_back(
    code_label2tc(label, code_block2tc(std::vector<expr2tc>{}), loc));
  body.push_back(code_ifthenelse2tc(
    equality2tc(index, len),
    code_goto2tc(label + "_end", loc),
    expr2tc(),
    loc));
  check_element(byte, loc);
  body.push_back(code_ifthenelse2tc(
    not2tc(and2tc(
      greaterthanequal2tc(byte, byte_constant(0x80)),
      lessthan2tc(byte, byte_constant(0xC0)))),
    code_assign2tc(dst, add2tc(size_type2(), dst, gen_one(size_type2())), loc),
    expr2tc(),
    loc));
  body.push_back(code_assign2tc(
    index, add2tc(size_type2(), index, gen_one(size_type2())), loc));
  body.push_back(code_goto2tc(label, loc));
  body.push_back(
    code_label2tc(label + "_end", code_block2tc(std::vector<expr2tc>{}), loc));
}

// `__ESBMC_memset` sets the range in one assignment when symex can; otherwise
// it calls `__memset_impl`, which is this byte loop.
expr2tc convertert::memset_function()
{
  const std::string id = "c:@F@__ESBMC_memset";
  const std::string impl = "c:@F@__memset_impl";
  const std::vector<type2tc> parameters{
    pointer_type2tc(get_empty_type()), int_type2(), size_type2()};
  const std::vector<irep_idt> names{
    impl + "@ptr", impl + "@value", impl + "@n"};
  const type2tc type = code_type2tc(parameters, get_empty_type(), names, false);
  if (context.find_symbol(id))
    return symbol2tc(type, id);
  library_function("__ESBMC_memset", type);

  const expr2tc pointer =
    declare_local(names[0].as_string(), parameters[0], true);
  const expr2tc value =
    declare_local(names[1].as_string(), parameters[1], true);
  const expr2tc count =
    declare_local(names[2].as_string(), parameters[2], true);
  const expr2tc index = declare_local(impl + "@i", size_type2(), false);
  const type2tc byte = get_uint8_type();

  auto caller = std::move(body);
  body = {code_decl2tc(size_type2(), impl + "@i")};
  fill(
    typecast2tc(pointer_type2tc(byte), pointer),
    typecast2tc(byte, value),
    count,
    index,
    0,
    0);
  add_function_symbol(impl, type, code_block2tc(body));
  body = std::move(caller);
  return symbol2tc(type, id);
}

expr2tc convertert::declare_local(
  const std::string &id,
  const type2tc &type,
  bool is_parameter)
{
  symbolt symbol;
  symbol.id = id;
  symbol.name = id;
  symbol.mode = "C";
  symbol.module = "rust";
  symbol.lvalue = true;
  symbol.is_parameter = is_parameter;
  symbol.set_type(type);
  context.move(symbol);
  return symbol2tc(type, id);
}

// `__ESBMC_memcpy` and `__ESBMC_memmove` copy the range in one assignment when
// symex can; otherwise they call `__memcpy_impl` and `__memmove_impl`, which
// are these loops. Floats are copied whole: a float array cannot hold the
// bytes of a partly copied NaN (#8711).
expr2tc convertert::copy_function(bool overlapping)
{
  const std::string name = overlapping ? "memmove" : "memcpy";
  const std::string id = "c:@F@__ESBMC_" + name;
  const std::string impl = "c:@F@__" + name + "_impl";
  const type2tc untyped = pointer_type2tc(get_empty_type());
  const std::vector<type2tc> parameters{untyped, untyped, size_type2()};
  const std::vector<irep_idt> names{impl + "@dst", impl + "@src", impl + "@n"};
  const type2tc type = code_type2tc(parameters, get_empty_type(), names, false);
  if (context.find_symbol(id))
    return symbol2tc(type, id);
  library_function("__ESBMC_" + name, type);

  const expr2tc dst = declare_local(names[0].as_string(), parameters[0], true);
  const expr2tc src = declare_local(names[1].as_string(), parameters[1], true);
  const expr2tc count =
    declare_local(names[2].as_string(), parameters[2], true);
  const expr2tc index = declare_local(impl + "@i", size_type2(), false);

  auto caller = std::move(body);
  body = {code_decl2tc(size_type2(), impl + "@i")};
  const locationt loc = location(0);
  const std::string done = name + "_done";
  for (const type2tc &element :
       {float_type2(), double_type2(), get_uint8_type()})
  {
    const expr2tc size = constant_int2tc(size_type2(), type_byte_size(element));
    const std::string label = name + std::to_string(element->get_width());
    if (is_floatbv_type(element))
      body.push_back(code_ifthenelse2tc(
        notequal2tc(copied_float_size(), size),
        code_goto2tc(label + "_skip", loc),
        expr2tc(),
        loc));
    const type2tc pointer = pointer_type2tc(element);
    copy_loop(
      typecast2tc(pointer, dst),
      typecast2tc(pointer, src),
      div2tc(size_type2(), count, size),
      index,
      label,
      overlapping,
      loc);
    body.push_back(code_goto2tc(done, loc));
    body.push_back(code_label2tc(
      label + "_skip", code_block2tc(std::vector<expr2tc>{}), loc));
  }
  body.push_back(
    code_label2tc(done, code_block2tc(std::vector<expr2tc>{}), loc));
  add_function_symbol(impl, type, code_block2tc(body));
  body = std::move(caller);
  return symbol2tc(type, id);
}

// The global allocator returns a pointer aligned as its layout asks and no
// more (`GlobalAlloc::alloc`), so these take the alignment last.
expr2tc convertert::allocation_function(const std::string &name)
{
  std::vector<type2tc> parameters{size_type2(), size_type2()};
  std::vector<irep_idt> names{"size", "align"};
  if (name == "realloc")
  {
    parameters.insert(parameters.begin(), pointer_type2tc(get_empty_type()));
    names.insert(names.begin(), "ptr");
  }
  const type2tc type =
    code_type2tc(parameters, pointer_type2tc(get_empty_type()), names, false);
  return library_function(name, type);
}

expr2tc
convertert::library_function(const std::string &name, const type2tc &type)
{
  const std::string id = "c:@F@" + name;
  if (!context.find_symbol(id))
  {
    symbolt symbol;
    symbol.id = id;
    symbol.name = name;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.set_type(type);
    context.move(symbol);
  }
  return symbol2tc(type, id);
}

// Symbolic execution reads the arrays when a dereference may hit an invalid
// pointer, as with references havocked by the k-induction step; left free,
// they let a stack object look dynamic and freed. Every typecast2t names the
// rounding mode (0, to nearest even); without a definition symex does not
// propagate the address of a pointer cast more than once, and the exit test of
// a loop over a `vec![..]` buffer never folds. The returned assignments zero
// them at entry, as the C frontend's static initialisation does.
std::vector<expr2tc> convertert::add_symex_globals()
{
  std::vector<expr2tc> init;
  const type2tc flags = array_type2tc(get_bool_type(), expr2tc(), true);
  const type2tc sizes = array_type2tc(size_type2(), expr2tc(), true);
  std::vector<std::pair<std::string, type2tc>> globals{
    {"__ESBMC_alloc", flags},
    {"__ESBMC_is_dynamic", flags},
    {"__ESBMC_alloc_size", sizes},
    {"__ESBMC_alloc_align", sizes},
    {"__ESBMC_rust_layout_size", sizes},
    {"__ESBMC_rust_extent", sizes},
    {"__ESBMC_rust_copied_float_size", size_type2()},
    {"__ESBMC_rounding_mode", get_int32_type()}};
  if (track_uninit)
    globals.insert(
      globals.end(),
      {{"__ESBMC_rust_uninit", get_bool_type()},
       {"__ESBMC_rust_tracked_object", pointer_type2()},
       {"__ESBMC_rust_tracked_offset", size_type2()},
       {"__ESBMC_rust_passed", get_uint8_type()}});
  if (track_frozen)
    globals.insert(
      globals.end(),
      {{"__ESBMC_rust_frozen", pointer_type2tc(get_uint8_type())},
       {"__ESBMC_rust_frozen_size", size_type2()}});
  for (const auto &[name, type] : globals)
  {
    symbolt symbol;
    symbol.id = "c:@" + name;
    symbol.name = name;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.lvalue = true;
    symbol.static_lifetime = true;
    symbol.set_type(type);
    symbol.set_value(gen_zero(type, true));
    init.push_back(
      code_assign2tc(symbol2tc(type, symbol.id), gen_zero(type, true)));
    if (context.move(symbol))
      invalid("duplicate global");
  }
  return init;
}

void convertert::declare(const rust_functiont &input)
{
  validate_slice(input.locals);
  validate_slice(input.blocks);
  if (!input.blocks.size)
    invalid("expected nonempty blocks");
  if (input.arg_count >= input.locals.size)
    invalid("missing return place or parameter");
  ids.push_back("rust::" + text(input.name));
  std::vector<type2tc> parameters;
  std::vector<irep_idt> names;
  for (size_t i = 1; i <= input.arg_count; ++i)
  {
    const auto &local = input.locals.data[i];
    parameters.push_back(types[type_index(local.type)]);
    names.push_back(local_id(ids.back(), i, text(local.name)));
  }
  const size_t result = type_index(input.locals.data[0].type);
  signatures.push_back(code_type2tc(
    parameters,
    kind(result) == rust_typet::unit ? get_empty_type() : types[result],
    names,
    false));
}

std::vector<size_t> successors(const rust_functiont &input, size_t block)
{
  const auto &terminator = input.blocks.data[block].terminator;
  std::vector<size_t> next;
  switch (terminator.op)
  {
  case rust_opt::switch_:
    for (size_t i = 0; i < terminator.targets.size; ++i)
      next.push_back(terminator.targets.data[i].target);
    next.push_back(terminator.otherwise);
    break;
  case rust_opt::return_:
  case rust_opt::unreachable:
  case rust_opt::panic:
  case rust_opt::slice_index_fail:
    break;
  default:
    if (terminator.target != SIZE_MAX)
      next.push_back(terminator.target);
  }
  return next;
}

// Whether a path leads from `from` to `head` without another block of `avoid`,
// such as the head of an enclosing loop.
bool returns_to(
  const rust_functiont &input,
  std::vector<bool> avoid,
  size_t from,
  size_t head)
{
  std::vector<size_t> work{from};
  while (!work.empty())
  {
    const size_t block = work.back();
    work.pop_back();
    if (block == head)
      return true;
    if (block >= avoid.size() || avoid[block])
      continue;
    avoid[block] = true;
    const auto next = successors(input, block);
    work.insert(work.end(), next.begin(), next.end());
  }
  return false;
}

// Every block ends in an explicit jump, so the emission order is free. In a
// function with a loop, symbolic execution treats a backward jump to a join
// block that precedes its arms as one more loop, and a state left pending at
// the conditional is merged into a later iteration. Reverse post-order puts
// each join after its predecessors, so that only loop edges go backward. A
// function without a loop keeps MIR order: its paths run to the end one by
// one, and merging them at joins makes the formulas of core's allocation code
// several times slower under Z3. The loop-invariant pass takes the blocks from
// a loop's head to its back edge for the loop, so when it runs, the successors
// of a head that leave the loop come after it.
std::vector<size_t> block_order(const rust_functiont &input)
{
  const size_t count = input.blocks.size;
  std::vector<size_t> order(count);
  for (size_t i = 0; i < count; ++i)
    order[i] = i;
  if (!count)
    return order;

  std::vector<bool> seen(count, false);
  std::vector<bool> open(count, false);
  std::vector<size_t> post;
  bool has_loop = false;
  std::vector<std::pair<size_t, std::vector<size_t>>> stack;
  const bool contiguous_loops = config.options.loop_invariants_used();
  const auto visit = [&](size_t block) {
    seen[block] = open[block] = true;
    auto next = successors(input, block);
    if (contiguous_loops)
      std::ranges::stable_partition(next, [&](size_t target) {
        return returns_to(input, open, target, block);
      });
    stack.emplace_back(block, std::move(next));
  };
  visit(0);
  while (!stack.empty())
  {
    auto &[block, next] = stack.back();
    if (next.empty())
    {
      open[block] = false;
      post.push_back(block);
      stack.pop_back();
      continue;
    }
    const size_t target = next.back();
    next.pop_back();
    if (target >= count)
      continue;
    if (open[target])
      has_loop = true;
    else if (!seen[target])
      visit(target);
  }
  if (!has_loop)
    return order;

  order.assign(post.rbegin(), post.rend());
  for (size_t i = 0; i < count; ++i)
    if (!seen[i])
      order.push_back(i);
  return order;
}

// The loop-invariant pass takes each back edge for a loop of its own, so a
// `continue` would get the invariant of its loop checked twice. When the pass
// runs, the blocks that jump back to one head share a jump, after the last of
// them. Returns those blocks for each head that has several.
std::map<size_t, std::set<size_t>>
find_latches(const rust_functiont &input, const std::vector<size_t> &order)
{
  std::map<size_t, std::set<size_t>> sources;
  if (!config.options.loop_invariants_used())
    return sources;
  std::set<size_t> emitted;
  for (const size_t block : order)
  {
    emitted.insert(block);
    for (const size_t target : successors(input, block))
      if (emitted.count(target))
        sources[target].insert(block);
  }
  std::erase_if(
    sources, [](const auto &entry) { return entry.second.size() < 2; });
  return sources;
}

// Symex reports a write through a pointer to an object whose type is marked.
void convertert::mark_read_only(
  typet &type,
  const rust_slicet<rust_localt> &all,
  const rust_localt &local) const
{
  if (local.is_static)
  {
    type.cmt_constant(local.read_only != 0);
    return;
  }
  type.set("#immutable_binding", local.read_only != 0);
  if (local.read_only <= 1)
    return;
  if (local.read_only >= all.size)
    invalid("invalid immutability marker");
  const auto &marker = all.data[local.read_only];
  type.set(
    "#immutable_while",
    local_id(function_id, local.read_only, text(marker.name)));
}

void convertert::function(size_t which)
{
  const auto &input = mir.functions.data[which];
  function_id = ids[which];
  locals.clear();
  body.clear();
  const std::vector<bool> followed = followed_locals(input);
  for (size_t i = 0; i < input.locals.size; ++i)
  {
    const auto &local = input.locals.data[i];
    const auto name = text(local.name);
    const size_t type = type_index(local.type);
    if (kind(type) == rust_typet::slice)
      invalid("unsized local");
    // Only a non-parameter local (is_static 0 to 2) can be static.
    if (local.is_static > 2 * (i > input.arg_count))
      invalid("invalid static local");
    const auto &local_type = types[type];
    // A static item (2) is one global, declared by each function using it;
    // the driver gives it one type.
    const bool global = local.is_static == 2;
    const auto id =
      global ? "rust::static::" + name : local_id(function_id, i, name);
    symbolt symbol;
    symbol.id = id;
    symbol.name = name.empty() ? id : name;
    symbol.mode = "C";
    symbol.module = "rust";
    symbol.lvalue = true;
    symbol.is_parameter = i >= 1 && i <= input.arg_count;
    // Assigned the borrowed constant before each borrow.
    symbol.static_lifetime = local.is_static != 0;
    typet symbol_type = object_type(type);
    mark_read_only(symbol_type, input.locals, local);
    symbol.set_type(symbol_type);
    symbol.location.set_file(source);
    symbol.location.set_function(function_id);
    if (context.move(symbol) && !global)
      invalid("duplicate local symbol");
    locals.push_back({type, symbol2tc(local_type, id), followed[i]});
    // Symbolic execution declares parameters when it binds the arguments.
    if (!local.is_static && (i == 0 || i > input.arg_count))
      body.push_back(code_decl2tc(local_type, id));
  }

  receive_parameters(input);
  freeze(input);
  contract(which);
  block_count = input.blocks.size;
  const auto order = block_order(input);
  latches = find_latches(input, order);
  auto pending = latches;
  for (const size_t i : order)
  {
    block = i;
    const auto &lowered = input.blocks.data[i];
    validate_slice(lowered.statements);
    const auto loc = location(lowered.terminator.line);
    const expr2tc empty = code_block2tc(std::vector<expr2tc>{});
    body.push_back(code_label2tc("bb" + std::to_string(i), empty, loc));
    for (size_t j = 0; j < lowered.statements.size; ++j)
      statement(lowered.statements.data[j]);
    terminator(lowered.terminator);
    end_loops(input, pending);
  }
  add_function_symbol(function_id, signatures[which], code_block2tc(body));
  if (contract_line)
    context.find_symbol(function_id)->location = location(*contract_line);
}

// Emits the shared jump back to each loop head whose last source in `pending`
// is the block just lowered.
void convertert::end_loops(
  const rust_functiont &input,
  std::map<size_t, std::set<size_t>> &pending)
{
  for (auto &[head, sources] : pending)
    if (sources.erase(block) && sources.empty())
    {
      const std::string name = std::to_string(head);
      const auto loc = location(input.blocks.data[head].terminator.line);
      body.push_back(code_label2tc(
        "latch" + name, code_block2tc(std::vector<expr2tc>{}), loc));
      body.push_back(code_goto2tc("bb" + name, loc));
    }
}

void convertert::convert()
{
  validate_slice(mir.functions);
  if (!mir.functions.size || mir.functions.data[0].arg_count)
    invalid("expected an entry point without parameters");
  declare_types();
  if (mir.is_unsafe)
    scan_unions();
  scan_statements();
  find_maybe_uninit();
  find_heap_scale();
  const auto is_float = [](const type2tc &t) { return is_floatbv_type(t); };
  float_union = std::ranges::any_of(types, [&](const type2tc &t) {
    return is_union_type(t) &&
           std::ranges::any_of(to_union_type(t).members, is_float);
  });
  for (size_t i = 0; i < mir.functions.size; ++i)
    declare(mir.functions.data[i]);
  for (size_t i = 0; i < mir.functions.size; ++i)
    function(i);
  std::vector<expr2tc> entry = add_symex_globals();
  entry.push_back(code_function_call2tc(
    expr2tc(),
    symbol2tc(signatures.front(), ids.front()),
    std::vector<expr2tc>()));
  add_function_symbol(
    "__ESBMC_main",
    code_type2tc(
      std::vector<type2tc>(), get_empty_type(), std::vector<irep_idt>(), false),
    code_block2tc(entry));
}
} // namespace

void convert_rust_mir(
  const rust_mirt &mir,
  const std::string &source,
  contextt &context)
{
  convertert(mir, source, context).convert();
}
