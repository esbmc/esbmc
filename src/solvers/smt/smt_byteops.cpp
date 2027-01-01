#include <algorithm>
#include <solvers/smt/smt_solver.h>
#include <util/expr/type_byte_size.h>

/* The pointer whose address byte @p data reads at a constant offset, or nil. */
static expr2tc pointer_byte_source(
  const byte_extract2t &data,
  const expr2tc &source,
  const expr2tc &offs,
  unsigned src_width)
{
  const expr2tc &from = is_typecast2t(source)  ? to_typecast2t(source).from
                        : is_bitcast2t(source) ? to_bitcast2t(source).from
                                               : source;
  if (
    !is_pointer_type(from) || data.big_endian || !is_constant_int2t(offs) ||
    data.type->get_width() != config.ansi_c.char_width ||
    from->type->get_width() != src_width)
    return expr2tc();
  const BigInt &i = to_constant_int2t(offs).value;
  if (i.is_negative() || i >= src_width / config.ansi_c.char_width)
    return expr2tc();
  return from;
}

smt_astt smt_solver_baset::convert_byte_extract(const expr2tc &expr)
{
  const byte_extract2t &data = to_byte_extract2t(expr);
  expr2tc source = data.source_value;
  expr2tc offs = data.source_offset;

  unsigned int src_width = source->type->get_width();

  // A byte extract from a zero-sized aggregate is always out of bounds.
  // Returning the usual out-of-bounds sentinel avoids fabricating width-0
  // bit-vectors that the SMT backends reject.
  if (src_width == 0)
  {
    smt_sortt s = mk_int_bv_sort(8);
    return mk_smt_symbol("out_of_bounds_byte_extract", s);
  }

  if (!int_encoding)
    return convert_byte_extract_bv_mode(data, source, offs, src_width);

  if (
    const expr2tc ptr = pointer_byte_source(data, source, offs, src_width);
    !is_nil_expr(ptr))
    return pointer_address_bytes_of(ptr, src_width)
      .bytes[to_constant_int2t(offs).value.to_uint64()];
  return convert_byte_extract_int_mode(data, source, offs, src_width);
}

/* Reading a whole object as another type of its width, as Kani's transmutes
 * do (#11023), keeps every bit, and a pointer keeps its provenance. Nil when
 * @p data reads only part of its source. */
static expr2tc whole_object_read(const byte_extract2t &data, unsigned src_width)
{
  const expr2tc &source = data.source_value;
  if (
    !is_constant_int2t(data.source_offset) ||
    !to_constant_int2t(data.source_offset).value.is_zero() ||
    data.type->get_width() != src_width)
    return expr2tc();
  return data.type == source->type ? source : bitcast2tc(data.type, source);
}

/* An address is an unbounded Int, so its bytes by div and mod are a nonlinear
 * problem per byte, and an address outside [0, 2^width) does not read back
 * from them. A pointer split into bytes gets fresh variables in [0, 256) with
 * address == sum(byte_i * 256^i) instead: linear, and an address that is
 * stored is one of the bit-vector range, as in bit-vector mode. Objects whose
 * addresses are never stored stay unbounded. */
const smt_solver_baset::pointer_address_bytest &
smt_solver_baset::pointer_address_bytes_of(const expr2tc &ptr, unsigned width)
{
  smt_astt address = convert_ast(typecast2tc(get_uint_type(width), ptr));
  pointer_address_bytest &entry = pointer_address_bytes[address];
  if (!entry.bytes.empty())
    return entry;

  entry.level = ctx_level;
  const BigInt byte_range = BigInt::power2(config.ansi_c.char_width);
  smt_astt zero = mk_smt_int(BigInt(0));
  smt_astt sum = nullptr;
  BigInt scale = 1;
  for (unsigned i = 0; i < width / config.ansi_c.char_width; i++)
  {
    smt_astt byte = mk_fresh(mk_int_sort(), "ptr_address_byte::", nullptr);
    assert_ast(mk_le(zero, byte));
    assert_ast(mk_lt(byte, mk_smt_int(byte_range)));
    smt_astt term = mk_mul(byte, mk_smt_int(scale));
    sum = sum ? mk_add(sum, term) : term;
    scale = scale * byte_range;
    entry.bytes.push_back(byte);
  }
  assert_ast(mk_eq(address, sum));
  return entry;
}

smt_astt smt_solver_baset::convert_byte_extract_int_mode(
  const byte_extract2t &data,
  expr2tc source,
  expr2tc offs,
  unsigned int src_width)
{
  if (
    const expr2tc whole = whole_object_read(data, src_width);
    !is_nil_expr(whole))
    return convert_ast(whole);

  // A typecast would take an aggregate's value, which has none (#11014).
  switch (source->type->type_id)
  {
  case type2t::struct_id:
  case type2t::union_id:
  case type2t::complex_id:
  case type2t::array_id:
  case type2t::floatbv_id:
    source = bitcast2tc(get_uint_type(src_width), source);
    break;
  default:
    break;
  }

  // Ensure we work with integer types only in int_encoding mode
  type2tc target_type = get_uint_type(src_width);
  if (!is_bv_type(source->type) && !is_fixedbv_type(source->type))
  {
    source = typecast2tc(target_type, source);
  }

  if (!is_constant_int2t(offs))
  {
    // Non-constant offset case - use mathematical operations
    // to simulate bit shifting and extraction

    // Ensure offset is integer type and same width as source
    if (
      !is_bv_type(offs->type) ||
      offs->type->get_width() != source->type->get_width())
      offs = typecast2tc(target_type, offs);

    // Handle endianness by adjusting the offset
    if (data.big_endian)
    {
      auto data_size = type_byte_size(source->type);
      expr2tc data_size_expr = constant_int2tc(target_type, data_size - 1);
      offs = sub2tc(target_type, data_size_expr, offs);
    }

    // Convert byte offset to bit offset (multiply by bits per byte)
    expr2tc bit_offset = mul2tc(
      target_type,
      offs,
      constant_int2tc(target_type, BigInt(config.ansi_c.char_width)));

    // Simulate right shift using division by 2^bit_offset
    expr2tc shifted_source = create_int_right_shift(source, bit_offset);

    // Extract bottom byte using modulo
    BigInt byte_modulus = BigInt(1) << config.ansi_c.char_width;
    expr2tc byte_mod = constant_int2tc(target_type, byte_modulus);
    expr2tc extracted_byte = modulus2tc(target_type, shifted_source, byte_mod);

    return convert_ast(extracted_byte);
  }
  else
  {
    // Constant offset case - can use direct mathematical operations
    const constant_int2t &intref = to_constant_int2t(offs);
    unsigned int byte_offset = intref.value.to_uint64();

    // Calculate the divisor for extracting the specific byte
    BigInt divisor = BigInt(1);
    unsigned int shift_amount;

    if (!data.big_endian)
    {
      // Little endian: byte 0 is least significant
      shift_amount = byte_offset * config.ansi_c.char_width;
    }
    else
    {
      // Big endian: byte 0 is most significant
      unsigned int total_bytes = src_width / config.ansi_c.char_width;
      if (byte_offset >= total_bytes)
      {
        // Out of bounds access
        smt_sortt s = mk_int_sort();
        return mk_smt_symbol("out_of_bounds_byte_extract", s);
      }
      shift_amount = (total_bytes - 1 - byte_offset) * config.ansi_c.char_width;
    }

    // Calculate 2^shift_amount
    for (unsigned int i = 0; i < shift_amount; i++)
      divisor = divisor * BigInt(2);

    // Perform integer division to simulate right shift
    if (shift_amount > 0)
    {
      expr2tc divisor_expr = constant_int2tc(target_type, divisor);
      source = div2tc(target_type, source, divisor_expr);
    }

    // Extract bottom byte using modulo
    BigInt byte_modulus = BigInt(1) << config.ansi_c.char_width;
    expr2tc byte_mod = constant_int2tc(target_type, byte_modulus);
    expr2tc result = modulus2tc(target_type, source, byte_mod);

    return convert_ast(result);
  }
}

smt_astt smt_solver_baset::convert_byte_extract_bv_mode(
  const byte_extract2t &data,
  expr2tc source,
  expr2tc offs,
  unsigned int src_width)
{
  if (!is_bv_type(source->type) && !is_fixedbv_type(source->type))
    source = bitcast2tc(get_uint_type(src_width), source);

  // ESBMC's own byte_extract2t is byte-granular (an 8-bit result), but a
  // migrated CBMC byte_extract_little_endian may reinterpret a wider value
  // The result is data.type wide; when the target isn't a plain bitvector
  // (pointer/float/aggregate) the extracted bits are reinterpreted into its
  // sort via a bitcast. For the ubiquitous 8-bit bitvector case out_width is 8
  // and this collapses to the original single-byte extraction.
  const unsigned out_width = data.type->get_width();
  const bool bv_result = is_bv_type(data.type) || is_fixedbv_type(data.type);

  if (!is_constant_int2t(offs))
  {
    // The approach: the argument is now a bitvector. Just shift it the
    // appropriate amount, according to the source offset, and select out the
    // bottom out_width bits.
    if (offs->type->get_width() != src_width)
      offs = typecast2tc(source->type, data.source_offset);

    // Endian-ness: if we're in non-"native" endian-ness mode, then flip the
    // offset distance. The rest of these calculations will still apply.
    if (data.big_endian)
    {
      auto data_size = type_byte_size(source->type);
      expr2tc data_size_expr = constant_int2tc(source->type, data_size - 1);
      expr2tc sub = sub2tc(source->type, data_size_expr, offs);
      offs = sub;
    }

    offs = mul2tc(offs->type, offs, constant_int2tc(offs->type, BigInt(8)));

    expr2tc shr = lshr2tc(source->type, source, offs);
    if (bv_result)
      return mk_extract(convert_ast(shr), out_width - 1, 0);
    expr2tc bits = extract2tc(get_uint_type(out_width), shr, out_width - 1, 0);
    return convert_ast(bitcast2tc(data.type, bits));
  }

  const constant_int2t &intref = to_constant_int2t(offs);

  unsigned width;
  width = data.source_value->type->get_width();

  unsigned int upper;
  unsigned int lower;
  if (!data.big_endian)
  {
    lower = intref.value.to_uint64() * 8; // i*8
    upper = lower + out_width - 1;        // i*8 + w - 1
  }
  else
  {
    unsigned int max = width - 1;
    upper = max - (intref.value.to_uint64() * 8); // max-(i*8)
    lower = upper - (out_width - 1);              // upper-(w-1)
  }

  if (width <= upper)
  {
    smt_sortt s = mk_int_bv_sort(8);
    return mk_smt_symbol("out_of_bounds_byte_extract", s);
  }

  if (bv_result)
    return mk_extract(convert_ast(source), upper, lower);
  expr2tc bits = extract2tc(get_uint_type(out_width), source, upper, lower);
  return convert_ast(bitcast2tc(data.type, bits));
}

expr2tc
smt_solver_baset::create_int_right_shift(expr2tc source, expr2tc shift_amount)
{
  // For non-constant shift amounts, we use conditional expressions
  // for common shift amounts (bit-aligned shifts from 0 to 64)

  // Unsigned division is Euclidean under --ir, so a negative source shifts
  // like its two's complement bits, as the constant-offset path does (#10596).
  type2tc target_type = get_uint_type(source->type->get_width());

  // Ensure shift_amount has the same type as source
  if (shift_amount->type != target_type)
    shift_amount = typecast2tc(target_type, shift_amount);

  // Ensure source has the target type
  if (source->type != target_type)
    source = typecast2tc(target_type, source);

  expr2tc result = source;

  // Create conditional chain for shift amounts up to pointer width
  // (architecture-dependent)
  for (size_t i = config.ansi_c.char_width; i <= config.ansi_c.pointer_width();
       i += config.ansi_c.char_width) // Only byte-aligned shifts for efficiency
  {
    expr2tc i_expr = constant_int2tc(target_type, BigInt(i));
    expr2tc condition = equality2tc(shift_amount, i_expr);

    BigInt divisor = BigInt(1);
    for (size_t j = 0; j < i; j++)
      divisor = divisor * BigInt(2);

    expr2tc divisor_expr = constant_int2tc(target_type, divisor);
    expr2tc shifted = div2tc(target_type, source, divisor_expr);

    result = if2tc(target_type, condition, shifted, result);
  }

  return result;
}

static bool has_only_integer_members(const type2tc &type, const namespacet &ns)
{
  if (!is_struct_type(type) || !is_flat_integer_struct(type, ns))
    return false;
  const std::vector<type2tc> &members = to_struct_type(type).members;
  return std::none_of(members.begin(), members.end(), [](const type2tc &m) {
    return is_pointer_type(m);
  });
}

/* The byte lies in exactly one member, so each member takes its own byte
 * update under a constant range test on the offset. That costs one
 * member-wide update per member instead of a mask and shift over the whole
 * struct (plan §16 Q5). Pointer members are left to the bit-level path, which
 * tracks a pointer's stored bits (#9227). */
static expr2tc
byte_update_by_member(const expr2tc &source, const byte_update2t &data)
{
  const expr2tc &offs = data.source_offset;
  const struct_type2t &st = to_struct_type(source->type);
  std::vector<expr2tc> members;
  members.reserve(st.members.size());
  BigInt start = 0;
  for (size_t i = 0; i < st.members.size(); i++)
  {
    const type2tc &type = st.members[i];
    expr2tc member = member2tc(type, source, st.member_names[i]);
    const BigInt end = start + type->get_width() / config.ansi_c.char_width;
    expr2tc in_member = and2tc(
      greaterthanequal2tc(offs, constant_int2tc(offs->type, start)),
      lessthan2tc(offs, constant_int2tc(offs->type, end)));
    simplify(in_member);
    if (!is_false(in_member))
      member = if2tc(
        type,
        in_member,
        byte_update2tc(
          type,
          member,
          sub2tc(offs->type, offs, constant_int2tc(offs->type, start)),
          data.update_value,
          data.big_endian),
        member);
    members.push_back(member);
    start = end;
  }
  return constant_struct2tc(source->type, std::move(members));
}

/* Nil unless @p data writes a byte of a struct of integer members through the
 * struct's bit-level view, the shape symex builds for a byte store. */
static expr2tc
struct_byte_update_by_member(const byte_update2t &data, const namespacet &ns)
{
  // flatten_to_bitvector orders members by the target's byte order.
  if (
    data.big_endian != lowest_address_high() ||
    data.update_value->type->get_width() != config.ansi_c.char_width)
    return expr2tc();

  if (!is_bitcast2t(data.source_value))
    return expr2tc();
  const expr2tc &from = to_bitcast2t(data.source_value).from;
  if (
    from->type->get_width() != data.type->get_width() ||
    !has_only_integer_members(from->type, ns))
    return expr2tc();
  return bitcast2tc(data.type, byte_update_by_member(from, data));
}

smt_astt smt_solver_baset::convert_byte_update(const expr2tc &expr)
{
  const byte_update2t &data = to_byte_update2t(expr);
  assert(data.type == data.source_value->type);

  if (expr2tc by_member = struct_byte_update_by_member(data, ns))
    return convert_ast(by_member);

  if (is_array_type(data.type))
  {
    type2tc subtype = to_array_type(data.type).subtype;
    BigInt sub_size_int = type_byte_size(subtype);
    assert(
      !sub_size_int.is_zero() &&
      "Unimplemented byte_update on array of zero-width elements");
    expr2tc sub_size = constant_int2tc(data.source_offset->type, sub_size_int);
    expr2tc index = div2tc(sub_size->type, data.source_offset, sub_size);
    expr2tc new_offs = modulus2tc(sub_size->type, data.source_offset, sub_size);
    expr2tc new_bu = byte_update2tc(
      subtype,
      index2tc(subtype, data.source_value, index),
      new_offs,
      data.update_value,
      data.big_endian);
    expr2tc with = with2tc(data.type, data.source_value, index, new_bu);
    return convert_ast(with);
  }

  // A byte update on a zero-sized aggregate (e.g. a struct whose only
  // field is an empty C++ class) has no observable effect. Bail out before
  // we fabricate a width-0 bit-vector for the SMT backends.
  if (data.type->get_width() == 0)
    return convert_ast(data.source_value);

  if (int_encoding)
    return convert_byte_update_int_mode(data);
  else
    return convert_byte_update_bv_mode(data);
}

smt_astt
smt_solver_baset::convert_byte_update_int_mode(const byte_update2t &data)
{
  expr2tc source = data.source_value;
  expr2tc offs = data.source_offset;
  expr2tc update_value = data.update_value;

  unsigned int src_width = source->type->get_width();

  // Preserve original source type for conversion back
  type2tc original_source_type = source->type;
  bool need_type_conversion_back = false;

  // Use consistent integer type for all operations
  type2tc target_type = get_uint_type(src_width);

  // A typecast would take an aggregate's value, which has none (#11014).
  const bool aggregate = is_structure_type(source) || is_complex_type(source) ||
                         is_array_type(source);
  if (aggregate)
    source = bitcast2tc(target_type, source);
  else if (!is_number_type(source->type) || !is_bv_type(source->type))
  {
    source = typecast2tc(target_type, source);
    need_type_conversion_back = true;
  }
  else if (source->type != target_type)
  {
    source = typecast2tc(target_type, source);
    if (!is_bv_type(original_source_type))
      need_type_conversion_back = true;
  }

  // Ensure update value is properly sized and typed
  if (!is_number_type(update_value->type))
    update_value = typecast2tc(get_uint_type(8), update_value);
  else if (update_value->type->get_width() != 8)
    update_value = typecast2tc(get_uint_type(8), update_value);

  expr2tc result;

  result = convert_byte_update_int_mode_expr(
    data, source, offs, update_value, src_width);

  // Convert back to original type if we converted from non-numeric
  if (aggregate)
    result = bitcast2tc(original_source_type, result);
  else if (need_type_conversion_back)
    result = typecast2tc(original_source_type, result);

  return convert_ast(result);
}

expr2tc smt_solver_baset::convert_byte_update_int_mode_expr(
  const byte_update2t &data,
  expr2tc source,
  expr2tc offs,
  expr2tc update_value,
  unsigned int src_width)
{
  // Use consistent integer type for all operations
  type2tc target_type = get_uint_type(src_width);

  // Ensure all operands have the same integer type
  if (source->type != target_type)
    source = typecast2tc(target_type, source);

  if (offs->type != target_type)
    offs = typecast2tc(target_type, offs);

  // Handle endianness by adjusting the offset
  if (data.big_endian)
  {
    auto data_size = type_byte_size(source->type);
    expr2tc data_size_expr = constant_int2tc(target_type, data_size - 1);
    offs = sub2tc(target_type, data_size_expr, offs);
  }

  expr2tc result = source; // Default case

  // Create conditional chain for byte offsets up to the maximum possible
  unsigned int max_bytes = src_width / config.ansi_c.char_width;

  for (unsigned int byte_pos = 0; byte_pos < max_bytes; byte_pos++)
  {
    expr2tc byte_pos_expr = constant_int2tc(target_type, BigInt(byte_pos));
    expr2tc condition = equality2tc(offs, byte_pos_expr);

    // Calculate bit offset for this byte position
    unsigned int shift_amount = byte_pos * config.ansi_c.char_width;

    // For integer encoding, we use mathematical operations instead of bitwise
    // operations to clear and set bytes

    // Calculate the value of the byte at the target position
    expr2tc byte_divisor;
    if (shift_amount > 0)
    {
      BigInt divisor_value = BigInt(1) << shift_amount;
      byte_divisor = constant_int2tc(target_type, divisor_value);
    }
    else
    {
      byte_divisor = constant_int2tc(target_type, BigInt(1));
    }

    // Extract the current byte at this position
    expr2tc shifted_source = div2tc(target_type, source, byte_divisor);
    BigInt byte_modulus = BigInt(1) << config.ansi_c.char_width;
    expr2tc byte_mod = constant_int2tc(target_type, byte_modulus);
    expr2tc current_byte = modulus2tc(target_type, shifted_source, byte_mod);

    // Calculate the contribution of this byte to the source value
    expr2tc current_byte_contribution =
      mul2tc(target_type, current_byte, byte_divisor);

    // Remove the current byte from source
    expr2tc source_without_byte =
      sub2tc(target_type, source, current_byte_contribution);

    // Prepare the new byte value - extend to target type
    expr2tc extended_update = typecast2tc(target_type, update_value);
    expr2tc new_byte_contribution =
      mul2tc(target_type, extended_update, byte_divisor);

    // Add the new byte to the source
    expr2tc updated_value =
      add2tc(target_type, source_without_byte, new_byte_contribution);

    // Add this case to the conditional chain
    result = if2tc(target_type, condition, updated_value, result);
  }

  return result;
}

expr2tc byte_update_bit_offset(const byte_update2t &data)
{
  const type2tc t = get_uint_type(data.source_value->type->get_width());
  expr2tc offs = typecast2tc(t, data.source_offset);

  // Endian-ness: if we're in non-"native" endian-ness mode, then flip the
  // offset distance. The rest of these calculations will still apply.
  if (data.big_endian)
    offs = sub2tc(t, constant_int2tc(t, type_byte_size(t) - 1), offs);

  return mul2tc(t, offs, constant_int2tc(t, BigInt(8)));
}

smt_astt
smt_solver_baset::convert_byte_update_as_bits(const byte_update2t &data)
{
  // This is a pointer or a bool, or something. We don't want to handle
  // casting of it in convert_byte_update_bv_mode, so wrap it up as a
  // bitvector and re-apply.
  type2tc bit_type = get_uint_type(data.type->get_width());
  expr2tc src_obj = bitcast2tc(bit_type, data.source_value);
  expr2tc new_update = byte_update2tc(
    bit_type, src_obj, data.source_offset, data.update_value, data.big_endian);
  if (step_stored && *step_stored == data)
    stored_pointer_bits[step_stored_at] = {convert_ast(new_update), ctx_level};
  expr2tc cast_back = bitcast2tc(data.type, new_update);
  return convert_ast(cast_back);
}

smt_astt
smt_solver_baset::convert_byte_update_bv_mode(const byte_update2t &data)
{
  if (!is_bv_type(data.type) && !is_fixedbv_type(data.type))
    return convert_byte_update_as_bits(data);

  if (!is_constant_int2t(data.source_offset))
  {
    expr2tc source = data.source_value;
    unsigned int src_width = source->type->get_width();
    type2tc org_type;
    if (!is_unsignedbv_type(source))
    {
      org_type = source->type;
      source = bitcast2tc(get_uint_type(src_width), source);
    }

    expr2tc offs = byte_update_bit_offset(data);

    expr2tc update = data.update_value;
    if (!is_unsignedbv_type(update) || update->type->get_width() != src_width)
      update = typecast2tc(
        get_uint_type(src_width),
        bitcast2tc(get_uint_type(update->type->get_width()), update));

    // The approach: mask, shift and or. Quite inefficient.

    expr2tc effs = constant_int2tc(offs->type, BigInt(255));

    expr2tc shl = shl2tc(offs->type, effs, offs);
    expr2tc noteffs = bitnot2tc(effs->type, shl);
    source = bitand2tc(source->type, source, noteffs);

    expr2tc shl2 = shl2tc(offs->type, update, offs);
    expr2tc e = bitor2tc(offs->type, shl2, source);

    if (org_type)
      e = bitcast2tc(org_type, e);

    return convert_ast(e);
  }

  // Merge an 8-bit update value into a larger source value. Collect widths
  // and offset information first.
  assert(
    is_number_type(data.source_value->type) &&
    "Byte update of unsupported data type");

  smt_astt value = convert_ast(data.update_value);
  smt_astt src_value = convert_ast(data.source_value);

  unsigned int width_op0 = data.source_value->type->get_width();
  unsigned int src_offset =
    to_constant_int2t(data.source_offset).value.to_uint64();

  // Flip location if we're in big-endian mode
  if (data.big_endian)
  {
    unsigned int data_size =
      type_byte_size(data.source_value->type).to_uint64() - 1;
    src_offset = data_size - src_offset;
  }

  assert(
    data.update_value->type->get_width() == 8 &&
    "Can't byte update non-byte operations");

  // Bail if this is an invalid update. This might be legitimate, in that one
  // can update a padding byte in a struct, leading to a crazy out of bounds
  // update. Either way, leave it to the dereference layer to decide on
  // invalidity.
  if (src_offset >= (width_op0 / 8))
    return convert_ast(data.source_value);

  // When source is exactly one byte wide, the update replaces it entirely.
  if (width_op0 == 8)
    return value;

  // Build in three parts: the most significant bits, any in the middle, and
  // the bottom, of the reconstructed / merged output. There might not be a
  // middle if the update byte is at the top or the bottom.
  unsigned int top_of_update = (8 * src_offset) + 8;

  smt_astt top;
  if (top_of_update == width_op0)
  {
    top = value;
  }
  else
    top = mk_extract(src_value, width_op0 - 1, top_of_update);

  smt_astt middle;
  if (top == value)
  {
    middle = nullptr;
  }
  else
  {
    middle = value;
  }

  smt_astt bottom;
  if (src_offset == 0)
  {
    middle = nullptr;
    bottom = value;
  }
  else
  {
    unsigned int bottom_of_update = (8 * src_offset);
    bottom = mk_extract(src_value, bottom_of_update - 1, 0);
  }

  // Concatenate the top and bottom, and possible middle, together.
  smt_astt concat;

  if (middle != nullptr)
    concat = mk_concat(top, middle);
  else
    concat = top;

  return mk_concat(concat, bottom);
}
