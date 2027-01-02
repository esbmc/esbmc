#ifndef ESBMC_RUST_FFI_H
#define ESBMC_RUST_FFI_H

#include <cstddef>
#include <cstdint>

// Mirrored in driver.rs: keep the discriminants in step with it. The driver
// writes the fields of each struct in the order below, see rust_mir_file.cpp.
enum class rust_typet : uint32_t
{
  unit = 0,
  boolean = 1,
  u8 = 2,
  u16 = 3,
  u32 = 4,
  u64 = 5,
  i8 = 6,
  i16 = 7,
  i32 = 8,
  i64 = 9,
  reference = 10,
  tuple = 11,
  struct_ = 12,
  array = 13,
  enum_ = 14,
  slice = 15,
  f32 = 16,
  f64 = 17,
  // The address of a `dyn` value's concrete object, of unknown type.
  opaque = 18,
  // `dyn Trait` with fields data (opaque) and vtable (u64): the concrete
  // type's tag. A reference to it shares that representation.
  dyn_ = 19,
  fn_pointer = 20,
  // A Unicode scalar value: at most 0x10FFFF and not a surrogate.
  char_ = 21,
  u128 = 22,
  i128 = 23,
  // A union with fields: its members overlap from offset 0.
  union_ = 24,
  // A struct whose last field is a slice (`PolymorphicIter<[MaybeUninit<T>]>`),
  // a `dyn` value (`RcInner<dyn Trait>`) or another such struct. It and a
  // reference to it are a struct of the object's address and its metadata: the
  // slice's length, or the `dyn` value's tag and alignment.
  tail_struct = 25
};

enum class rust_opt : uint32_t
{
  use = 0,
  cast = 1,
  add = 2,
  sub = 3,
  eq = 4,
  ne = 5,
  lt = 6,
  le = 7,
  gt = 8,
  ge = 9,
  checked_add = 10,
  checked_sub = 11,
  goto_ = 12,
  switch_ = 13,
  return_ = 14,
  panic = 15,
  assert_ = 16,
  nondet = 17,
  assume = 18,
  mul = 19,
  div = 20,
  rem = 21,
  shl = 22,
  shr = 23,
  bitand_ = 24,
  bitor_ = 25,
  bitxor_ = 26,
  neg = 27,
  not_ = 28,
  checked_mul = 29,
  call = 30,
  ref = 31,
  aggregate = 32,
  repeat = 33,
  discriminant = 34,
  unreachable = 35,
  unsize = 36,
  length = 37,
  // UB on overflow, which is asserted.
  unchecked_add = 38,
  unchecked_sub = 39,
  unchecked_mul = 40,
  saturating_add = 41,
  saturating_sub = 42,
  // Ordering of two integers.
  cmp = 43,
  // The address of the function the statement's variant indexes.
  function_address = 44,
  // A call through the fn pointer in arg.
  call_indirect = 45,
  float_abs = 46,
  sqrt = 47,
  // The fused multiply-add of the statement's three operands.
  mul_add = 48,
  // Rounds to an integer in the ieee_floatt::rounding_modet the variant holds.
  round_to_integral = 49,
  copysign = 50,
  // Allocates the object the pointer dst points to and moves arg into it, or
  // leaves it uninitialised if `expected` is 1. args are the size and the
  // alignment of the layout passed to the allocator.
  box_new = 51,
  // Frees the object the pointer arg points to; args, if any, are the size and
  // the alignment of the layout passed to `dealloc`, or of a dropped box.
  free_ = 52,
  // Whether the slices arg and args[0] of scalars are equal; args[1] is a
  // usize local for the loop index.
  slice_eq = 53,
  // A statement assigning lhs if operands[0] holds, otherwise rhs.
  select = 54,
  // Variant 1 is in-bounds arithmetic; 0 is not, and may reach address 0; 2 is
  // core's sorts stepping out of the slice by one element.
  offset = 55,
  slice_index_fail = 56,
  // Variant 0 is `offset_from`. The others assert that a comparison of lhs and
  // rhs is defined: 1 for pointers into one object, 2 also for bytes of two
  // live objects (see `extent`), 3 also for the starts of two live objects that
  // are not zero-sized.
  offset_from = 57,
  // The leading zero bits of lhs, an unsigned integer; ctlz_nonzero
  // asserts lhs is not zero.
  ctlz = 58,
  ctlz_nonzero = 59,
  // lhs, a reference to a dyn type, as a reference to a super trait's dyn type:
  // the discriminants of both types relate their tags.
  dyn_upcast = 60,
  // dst = malloc(arg), and dst = realloc(arg, args[0]); both assume success.
  // The last of args is the layout's alignment.
  alloc = 61,
  realloc = 62,
  // The set bits of lhs, an integer.
  ctpop = 63,
  // dst = calloc(arg, 1); args[0] is the layout's alignment.
  alloc_zeroed = 64,
  // memset of args[0] elements from the pointer lhs to the byte rhs.
  write_bytes = 65,
  // core's copy: not modelled, reaching one fails.
  copy_nonoverlapping = 66,
  live = 67,
  dead = 68,
  // lhs, an integer, with its bytes or bits in reverse order.
  bswap = 69,
  bitreverse = 70,
  // lhs, an integer, rotated by rhs (a u32) modulo its width.
  rotate_left = 71,
  rotate_right = 72,
  // copy_nonoverlapping from the crate's unsafe code: args are the count and a
  // loop index; lhs is the source pointer and rhs the destination; variant is
  // the alignment of the element type, or 0 in core's and alloc's own copies,
  // which core's precondition checks.
  copy_checked = 73,
  // ptr::copy from the crate's unsafe code: as copy_checked, the ranges may
  // overlap.
  copy_overlapping = 74,
  // The trailing zero bits of lhs, an integer; cttz_nonzero asserts lhs is not
  // zero.
  cttz = 75,
  cttz_nonzero = 76,
  // ptr::read_unaligned and ptr::write_unaligned of an integer from the crate's
  // unsafe code: lhs is the pointer, rhs the value written.
  read_unaligned = 77,
  write_unaligned = 78,
  // Reads the place lhs so that symex checks it: the borrow of a place
  // reached through a raw pointer.
  deref_check = 79,
  // lhs, plain integer data, reinterpreted as the destination's type of the
  // same size: its bytes in memory order (little-endian), regrouped.
  transmute = 80,
  // lhs, a float, as the unsigned integer of its width, or lhs, that integer,
  // as the float. A NaN's bits are any NaN pattern.
  float_bits = 82,
  // lhs and rhs, pointers to one type, exchange pointees; args[0] is a local of
  // that type. The pointees must not overlap.
  swap_nonoverlapping = 83,
  // lhs, a pointer, and rhs, a length: when the length is not zero, the first
  // and the last of that many elements must be valid to read.
  valid_range = 84,
  // The null pointer of the destination's thin raw pointer type.
  null_pointer = 85,
  // As swap_nonoverlapping, for `ptr::swap`: the pointees may overlap or be
  // the same place.
  swap_overlapping = 86,
  // Division and remainder from the unchecked intrinsics, and exact_div: the
  // divisor must not be zero, a signed MIN / -1 is undefined, and exact_div
  // needs a zero remainder. Asserted.
  exact_div = 87,
  unchecked_div = 88,
  unchecked_rem = 89,
  // A shift from the unchecked intrinsics: the amount must be less than the
  // width of lhs. Asserted.
  unchecked_shl = 90,
  unchecked_shr = 91,
  // dst, an i32, is the memcmp of the byte ranges lhs and rhs (thin pointers)
  // of operands[0] bytes; operands[1] is the loop index. Both ranges must be
  // valid to read, unless the count is zero.
  compare_bytes = 92,
  // dst, a union, with the one field operands[0] written as field variant.
  union_aggregate = 93,
  // lhs, a one-byte enum whose tag is a niche of the one bool or u8 payload
  // of variant `variant`, as a u8: that payload, or rhs plus the variant's
  // index.
  enum_bits = 94,
  // dst, an integer, is the float lhs truncated toward zero. The float must
  // not be NaN or infinite and its truncation must fit dst. Asserted.
  float_to_int_unchecked = 95,
  // lhs, a usize, as the thin raw pointer type of the destination, or a thin
  // raw pointer that holds a number, not an address, as that usize.
  int_to_ptr = 96,
  // dst, a float, is a function of the float lhs: sin (variant 0), cos (1),
  // powi (2, by the i32 rhs), exp (3), exp2 (4), ln (5), log2 (6), log10 (7)
  // or powf (8, by the float rhs). libm's result is unspecified: an enclosure,
  // not one value.
  float_enclosure = 97,
  // dst is the all-zero value of its type. The driver passes only types whose
  // all-zero bit pattern is valid.
  zero = 98,
  // lhs, an array of usize (variant 0), Range<usize> (1) or
  // RangeInclusive<usize> (2): no two elements are equal or overlap, by the
  // rule of core's GetDisjointMutIndex::is_overlapping. Asserted.
  distinct_indices = 99,
  // lhs, an array of T (variant 0) or of MaybeUninit<T> (1), as the array of
  // the other: each element is wrapped in, or read out of, its `value`.
  maybe_uninit_array = 100,
  // lhs, a reference to a struct ending in an array or in a sized value, as a
  // reference to the struct ending in the slice of that array, whose length is
  // rhs, or in the `dyn` value with the tag rhs (tail_struct).
  unsize_tail_struct = 101,
  // lhs, a `&[u8]`; rhs, a usize scratch local. Asserted: the slice is
  // nonempty, its last byte is nul and no other byte is.
  nul_terminated = 102,
  // dst, an Option<usize>: the last index at which the `&[u8]` rhs holds the
  // u8 lhs, else None. operands[0] is the usize loop index.
  memrchr = 103,
  // dst, a usize: the number of bytes of the `&str` or `&[u8]` lhs that are
  // not UTF-8 continuation bytes (0x80..=0xBF). operands[0] is the usize loop
  // index.
  count_chars = 104,
  // lhs, a thin pointer: asserted to point to the value of an Rc or Arc,
  // `variant` bytes into an allocation of operands[0] bytes and alignment rhs,
  // or, if it has no bytes, into a static of the other operands.
  rc_raw = 105,
  // lhs, a thin pointer: asserted, unless operands[0] is 0, to point to the
  // start of a heap object of operands[0] bytes, allocated with alignment rhs
  // (`Box::from_raw`).
  box_raw = 106,
  // Asserts that the pointer lhs, of a reference or a box or, with variant 1,
  // an argument of ptr::swap, is not null.
  non_null = 107,
  // dst, a thin pointer, is valid for no access, not null and aligned to lhs,
  // core's `Alignment`.
  dangling = 108,
  // Asserts that the place lhs, reached through a pointer, holds a valid value
  // of its type or, with variant 1, that its enum tag is one of a variant.
  // rhs is a usize local that nothing assigns.
  valid_value = 109,
  // No other live object is in the first `variant` bytes of the object that
  // holds the place lhs. With 0, one may be: a constant that codegen may
  // merge, a zero-sized object, or a local moved out of.
  extent = 110,
  // dst, a thin raw pointer or a usize, is the fn pointer lhs.
  fn_to_pointer = 111,
  // dst, a fn pointer, is the thin raw pointer lhs. Asserted: lhs is the
  // address of a function taken as a fn pointer of dst's type.
  pointer_to_fn = 112,
  // Asserts that the raw pointer lhs, accessed for a zero-sized pointee, is a
  // multiple of rhs, the pointee's alignment.
  aligned = 113,
  // f32::min and f64::min, or max, of lhs and rhs: the other operand if one is
  // NaN, and either one if they are equal (-0.0 and 0.0).
  float_min = 114,
  float_max = 115,
  // The contract of `Vec::from_raw_parts` for the pointer lhs and the capacity
  // rhs, with elements of `overflow` bytes and alignment `variant`. Asserted.
  vec_raw = 116,
  // Whether the raw pointers lhs and rhs, for which offset_from with variant 2
  // or 3 holds, are equal or, with variant 1, not equal.
  same_address = 117,
  // A call, like `call`, of a closure that states an invariant of the loop that
  // follows: dst, a bool local that nothing else uses, holds its result.
  loop_invariant = 118,
  // lhs, a reference to a slice of MaybeUninit<T>, where T is not zero-sized:
  // every element must hold an initialised T. Asserted.
  initialised_slice = 119,
  // lhs, a pointer to a `dyn`, has the vtable tag rhs. Asserted.
  has_tag = 120,
  // lhs, a pointer to the value of an Rc or Arc, `variant` bytes after the
  // strong count, which must not be zero. Asserted.
  rc_strong = 121,
  // Whether the raw pointers lhs and rhs point into one object.
  same_object = 122,
  // A call, like `call`, of a function without effects that tells whether a
  // clause of the contract of this function holds. It takes the parameters of
  // this function and, for `ensures`, its result; dst as for loop_invariant.
  requires_ = 123,
  ensures = 124,
  // The size (variant 0) or alignment (1), rustc's, of the value that lhs, a
  // pointer to a `dyn`, points to, or, if `overflow` is not 0, of the `repr(C)`
  // struct that holds that many bytes of counts and then the value. usize::MAX
  // or 0 if its vtable is invalid.
  dyn_layout = 125,
  // lhs, a pointer to a `dyn`, as a pointer to a tail_struct that ends in it,
  // or the reverse: the address is kept.
  counted_dyn = 126
};

template <typename T>
struct rust_slicet
{
  const T *data;
  size_t size;
};

using rust_textt = rust_slicet<char>;

enum class rust_validity_kindt : uint32_t
{
  // The field is valid if its type says so.
  by_type = 0,
  // Every bit pattern is valid.
  any = 1,
  // An integer, char or address is also restricted to a range (a rustc pattern
  // type).
  range = 2,
  // As by_type, but a reference in the field may dangle (`MaybeDangling`).
  may_dangle = 3,
  // As by_type, and the pointer in the field, whose own field is a range, is
  // aligned and does not dangle, like a reference (the pointer of a `Box`).
  owner = 4,
  // No value is valid: a reference or box to an uninhabited type.
  none = 5
};

// The values start to end of the field's unsigned bits, wrapping around if
// start is greater than end. Each bound is two words, as a discriminant.
struct rust_validityt
{
  rust_validity_kindt kind;
  uint64_t start;
  uint64_t start_high;
  uint64_t end;
  uint64_t end_high;
};

// A reference has a pointee; an array has its element type in pointee and a
// length; a slice has its element type in pointee; a tuple or struct has
// fields; a fn pointer has its parameter types in fields and its result type
// in pointee. An enum has its discriminant type as field 0 and the payload
// struct of variant v as field v + 1, with one discriminant per variant as two
// words: bits 0 to 63, then bits 64 to 127.
// The discriminant type of an enum without variants is the unit type, and so is
// that of an enum without a tag, as only its variant `untagged` has values.
// offsets, if not empty, are rustc's byte offsets of the fields of a tuple,
// struct or enum, which is then length bytes long. The payloads of such an enum
// all start at one offset and span the rest of it, if they have a sized field.
// niche_path, if not empty, says that such an enum has no tag of its own: the
// fields it names, from the payload of variant `untagged`, lead to an integer
// or a pointer that holds niche_values[v] (two words, as a discriminant) for
// each other variant v that is not in `absent`, the uninhabited variants
// without a tag value. `uninhabited` lists every variant that has no value.
// If another variant also has a sized field and offsets is not empty, the
// payloads overlap, and that of each variant but `untagged` ends in a field
// `#tag` for the bits of that integer. If offsets is empty, they do not, and
// each payload with a sized field ends in a bool `#built`, set when it is
// built. Field and pointee indices refer to earlier entries of
// rust_mirt::types. A dyn has, for each concrete type coerced to it, the vtable
// tag and the index of that type, of any entry, as two words of discriminants.
// A `RawVec<T>`, a struct, has the index of T as its only discriminant if T is
// not laid out as rustc does. align and size are rustc's, in bytes, or 0 for an
// unsized type. is_bucket says that the enum is the runtime's `Slot`, a bucket
// of a hash table, in which the bytes of a removed entry stay. validity, if not
// empty, restricts each field of a struct, the address in a reference (a raw
// pointer, which has the same kind, has none) or the niche that holds the tag
// of an enum.
struct rust_type_infot
{
  rust_typet kind;
  size_t pointee;
  rust_textt name;
  rust_slicet<size_t> fields;
  rust_slicet<rust_textt> field_names;
  uint64_t length;
  rust_slicet<uint64_t> discriminants;
  rust_slicet<uint64_t> offsets;
  uint64_t align;
  size_t untagged;
  rust_slicet<uint64_t> niche_values;
  rust_slicet<size_t> absent;
  rust_slicet<size_t> uninhabited;
  rust_slicet<size_t> niche_path;
  rust_slicet<rust_validityt> validity;
  uint64_t size;
  uint32_t is_bucket;
};

enum class rust_projection_kindt : uint32_t
{
  field = 0,
  deref = 1,
  // value is the local holding the usize index.
  index = 2,
  constant_index = 3,
  // value is the variant index.
  downcast = 4,
  // value counts back from the end: 1 is the last element.
  constant_index_from_end = 5,
  // Elements value to `to` of an array, or value to len - `to` of a slice;
  // type is the result's type.
  subslice = 6
};

struct rust_projectiont
{
  rust_projection_kindt kind;
  uint32_t value;
  uint32_t to;
  uint32_t type;
};

// A local operand uses value as an index and applies projection to it; its
// type comes from the local table. A constant has a scalar type.
struct rust_operandt
{
  rust_typet type;
  uint32_t is_local;
  uint64_t value;
  rust_slicet<rust_projectiont> projection;
  // Bits 64 to 127 of a 128-bit constant.
  uint64_t high;
};

// type indexes rust_mirt::types. A static local (is_static 1) holds a
// borrowed constant and outlives the function; is_static 2 is the static
// item named `name`, one global shared by every function. read_only 1 says that
// the bytes of a static, or of a local once assigned, are immutable. A larger
// value, only for a local, says that they are while the bool local with that
// index is live: until drop glue may write them.
struct rust_localt
{
  size_t type;
  rust_textt name;
  uint64_t is_static;
  uint64_t read_only;
};

struct rust_statementt
{
  rust_opt op;
  size_t line;
  rust_operandt dst;
  // The local that receives a checked operation's flag, or the type index of
  // a function_address.
  size_t overflow;
  rust_operandt lhs;
  rust_operandt rhs;
  // Fields of an aggregate, in declaration order.
  rust_slicet<rust_operandt> operands;
  // Variant of an enum aggregate, or the function_address target as an index
  // into rust_mirt::functions, or 1 for a `use` that only accesses the
  // memory, whatever it holds.
  size_t variant;
};

struct rust_switch_targett
{
  uint64_t value;
  size_t target;
  // Bits 64 to 127 of the value.
  uint64_t high;
};

struct rust_terminatort
{
  rust_opt op;
  size_t line;
  rust_operandt dst;
  // Block index; SIZE_MAX for a call that never returns.
  size_t target;
  size_t otherwise;
  uint32_t expected;
  rust_operandt arg;
  rust_textt message;
  rust_slicet<rust_switch_targett> targets;
  rust_slicet<rust_operandt> args;
  // Index into rust_mirt::functions.
  size_t callee;
};

struct rust_blockt
{
  rust_slicet<rust_statementt> statements;
  rust_terminatort terminator;
};

// Locals follow MIR numbering: 0 is the return place, 1..=arg_count are the
// parameters. frozen lists places whose bytes nothing may write from the entry
// of the function to its return.
struct rust_functiont
{
  rust_textt name;
  size_t arg_count;
  rust_slicet<rust_localt> locals;
  rust_slicet<rust_blockt> blocks;
  rust_slicet<rust_operandt> frozen;
};

// functions[0] is the entry point.
struct rust_mirt
{
  rust_slicet<rust_functiont> functions;
  rust_slicet<rust_type_infot> types;
  // Whether the crate has `unsafe` code.
  uint32_t is_unsafe;
};

#endif
