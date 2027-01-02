#include <cassert>
#include <goto-symex/scheduler/execution_state.h>
#include <goto-symex/engine/goto_symex.h>
#include <goto-symex/scheduler/reachability_tree.h>
#include <string>
#include <vector>
#include <util/arith/arith_tools.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2.h>
#include <irep2/irep2_utils.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/irep/migrate.h>
#include <util/base/prefix.h>
#include <util/irep/std_types.h>
#include <solvers/smt/smt_solver.h>
#include <algorithm>
#include <functional>
#include <list>
#include <optional>
#include <set>

/* The array whose elements hold @p object's bytes, or nil. The SMT layer
 * cannot byte-address an array; one of byte-wide integers the simplifier turns
 * into element reads, any other has to be indexed down to the element. */
static const array_type2t *multibyte_array(const expr2tc &object)
{
  if (!is_array_type(object))
    return nullptr;
  const array_type2t &arr = to_array_type(object->type);
  return is_bv_type(arr.subtype) && arr.subtype->get_width() == 8 ? nullptr
                                                                  : &arr;
}

/** Byte @p offset of @p object. */
static expr2tc
object_byte(const expr2tc &object, uint64_t offset, bool big_endian)
{
  const array_type2t *arr = multibyte_array(object);
  if (!arr)
    return byte_extract2tc(
      get_uint8_type(), object, gen_ulong(offset), big_endian);
  const uint64_t size = type_byte_size(arr->subtype).to_uint64();
  return object_byte(
    index2tc(arr->subtype, object, gen_ulong(offset / size)),
    offset % size,
    big_endian);
}

/** @p object with the @p n bytes from @p offset replaced by @p bytes. Each
 * array element is rebuilt from @p object's own element, not from the partial
 * result, so the term stays linear in @p n. */
static expr2tc update_object_bytes(
  const expr2tc &object,
  uint64_t offset,
  const expr2tc *bytes,
  uint64_t n,
  bool big_endian)
{
  expr2tc res = object;
  const array_type2t *arr = multibyte_array(object);
  if (!arr)
  {
    for (uint64_t i = 0; i < n; i++)
      res = byte_update2tc(
        object->type, res, gen_ulong(offset + i), bytes[i], big_endian);
    return res;
  }
  const uint64_t size = type_byte_size(arr->subtype).to_uint64();
  for (uint64_t i = 0; i < n;)
  {
    const uint64_t rel = (offset + i) % size;
    const uint64_t chunk = std::min(size - rel, n - i);
    const expr2tc index = gen_ulong((offset + i) / size);
    res = with2tc(
      object->type,
      res,
      index,
      update_object_bytes(
        index2tc(arr->subtype, object, index),
        rel,
        bytes + i,
        chunk,
        big_endian));
    i += chunk;
  }
  return res;
}

/* The shift, in bytes, that moves the low byte of a value into the place of
 * the @p n bytes at byte @p offset of a scalar of @p type. */
static size_t byte_shift(const type2tc &type, size_t offset, size_t n)
{
  return lowest_address_high() ? (type->get_width() / 8) - offset - n : offset;
}

// Computes the equivalent object value when considering a memset operation on
// it
static inline expr2tc gen_byte_expression_byte_update(
  const type2tc &type,
  const expr2tc &src,
  const expr2tc &value,
  const size_t num_of_bytes,
  const size_t offset)
{
  // Sadly, our simplifier can not typecast from value operations
  // safely. We can however :)
  auto new_src = src;
  auto new_type = type;

  auto found_constant = false;
  auto optimized = src->simplify();
  if (optimized)
  {
    found_constant = is_typecast2t(optimized) &&
                     is_constant_int2t(to_typecast2t(optimized).from);
    if (found_constant)
    {
      new_src = to_typecast2t(optimized).from;
      new_type = get_int64_type();
    }
  }

  expr2tc result = new_src;
  auto value_downcast = typecast2tc(get_uint8_type(), value);

  expr2tc off = constant_int2tc(get_int32_type(), BigInt(offset));
  for (size_t counter = 0; counter < num_of_bytes; counter++)
  {
    expr2tc increment = constant_int2tc(get_int32_type(), BigInt(counter));
    result = byte_update2tc(
      new_type,
      result,
      add2tc(off->type, off, increment),
      value_downcast,
      lowest_address_high());
  }

  if (found_constant)
    result = typecast2tc(type, result);

  simplify(result);

  return result;
}

// Computes the equivalent object value when considering a memset operation on
// it
static inline expr2tc gen_byte_expression(
  const type2tc &type,
  const expr2tc &src,
  const expr2tc &value,
  const size_t num_of_bytes,
  const size_t offset)
{
  /**
   * The idea of this expression is to compute the object value
   * in the case where every byte `value` was set up until num_of_bytes
   *
   * Note: this function assumes that all memory checks have been done!
   *
   * In summary, there are two main computations here:
   *
   * A. Generate the byte representation, this is mostly through
   *    the `result` expression. The expression is initialized with zero
   *    and then, until the num_of_bytes is reached it will do a full byte
   *    left-shift followed by an bitor operation with the byte value:
   *
   *    For example, for a integer(4 bytes) with memset using 3 bytes and value
   * 0xF1
   *
   *    step 1: 0x00000000 -- left-shift 8 -- 0x00000000 -- bitor -- 0x000000F1
   *    step 2: 0x000000F1 -- left-shift 8 -- 0x0000F100 -- bitor -- 0x0000F1F1
   *    step 3: 0x0000F1F1 -- left-shift 8 -- 0x00F1F100 -- bitor -- 0x00F1F1F1
   *
   *    Since we only want 3 bytes, the initialized object value would be
   * 0x00F1F1F1
   *
   * B. Generate a mask of the bits that were not set, this is done because
   * skipped bits need to be returned back. The computation of this is simple,
   * we initialize every bit that was changed by the byte-representation
   * computation with a 1, which is then negated to be applied with an bitand in
   * the original value:
   *
   *    Back to the example in A, we had the byte-representation of  0x00F1F1F1.
   * If the original value was 0xA2A2A2A2, then we would have the following
   * mask:
   *
   *    step 1: 0x00000000 -- set-bits -- 0x000000FF
   *    step 2: 0x000000FF -- set-bits -- 0x0000FFFF
   *    step 3: 0x0000FFFF -- set-bits -- 0x00FFFFFF
   *
   *   So, 0x00FFFFFF is the mask for all bits changed. We can negate it to:
   * 0xFF000000
   *
   *   Then, we can apply it to the original source value with bitand
   *
   *   0xA2A2A2A2 AND 0xFF000000 --> 0xA2000000
   *
   * Finally, we get the result from A and B and unify them through a bitor
   *
   *  0xA2000000 OR 0x00F1F1F1 --> 0xA2F1F1F1
   *
   * Note about offsets: To handle them, we apply left shifts to the remaining
   * offset after the computation of the object-value and initial mask
   * representation
   *
   */

  if (is_pointer_type(type))
  {
    // Zero bytes over the whole pointer make the null pointer. Building it
    // byte by byte instead makes the solver turn the pointer into an integer
    // and back at every byte (#13479).
    expr2tc byte = typecast2tc(get_uint8_type(), value);
    simplify(byte);
    if (
      offset == 0 && num_of_bytes >= type_byte_size(type).to_uint64() &&
      is_constant_int2t(byte) && to_constant_int2t(byte).value.is_zero())
      return gen_zero(type);

    return gen_byte_expression_byte_update(
      type, src, value, num_of_bytes, offset);
  }

  expr2tc result = gen_zero(type);
  auto value_downcast = typecast2tc(get_uint8_type(), value);
  auto value_upcast = typecast2tc(
    type,
    value_downcast); // so smt_conv won't complain about the width of the type

  expr2tc mask = gen_zero(type);

  const auto eight = constant_int2tc(type, BigInt(8));
  const auto one = constant_int2tc(type, BigInt(1));
  for (unsigned i = 0; i < num_of_bytes; i++)
  {
    result = shl2tc(type, result, eight);
    result = bitor2tc(type, result, value_upcast);

    for (int m = 0; m < 8; m++)
    {
      mask = shl2tc(type, mask, one);
      mask = bitor2tc(type, mask, one);
    }
  }

  // Do the rest of the offset!
  for (size_t i = 0; i < byte_shift(type, offset, num_of_bytes); i++)
  {
    result = shl2tc(type, result, eight);
    mask = shl2tc(type, mask, eight);
  }

  mask = bitnot2tc(type, mask);
  mask = bitand2tc(type, src, mask);
  result = bitor2tc(type, result, mask);

  simplify(result);
  return result;
}

/* Bitwise operations are valid for floats, but there is no implementation of
 * them here yet; and a vector or complex would reach the primitive arm below,
 * which casts one byte to the whole value (#7907). __memset_impl handles all.
 */
static bool lacks_byte_model(const type2tc &type)
{
  return is_floatbv_type(type) || is_fixedbv_type(type) ||
         is_vector_type(type) || is_complex_type(type);
}

static expr2tc gen_value_by_byte(
  const type2tc &type,
  const expr2tc &src,
  const expr2tc &value,
  size_t num_of_bytes,
  size_t offset);

/* Arm of gen_value_by_byte for arrays: get the total number_of_bytes and keep
 * subtracting until the end. */
static expr2tc gen_array_by_byte(
  const type2tc &type,
  const expr2tc &src,
  const expr2tc &value,
  const size_t num_of_bytes,
  const size_t offset)
{
  const type2tc &subtype = to_array_type(type).subtype;
  uint64_t base_size = type_byte_size(subtype).to_uint64();

  /* Filling the whole array gives every element the same value, so build it
   * once rather than one constant per element. A fully written scalar keeps
   * none of its old bits, so the element is built from zero, not from src. */
  if (
    offset == 0 && is_scalar_type(subtype) &&
    num_of_bytes >= type_byte_size(type).to_uint64())
  {
    expr2tc elem =
      gen_value_by_byte(subtype, gen_zero(subtype), value, base_size, 0);
    return elem ? constant_array_of2tc(type, elem) : expr2tc();
  }

  expr2tc result = gen_zero(type);
  constant_array2t &data = to_constant_array2t(result);
  uint64_t bytes_left = num_of_bytes;
  uint64_t offset_left = offset;

  for (unsigned i = 0; i < data.datatype_members.size(); i++)
  {
    BigInt position(i);
    expr2tc local_member =
      index2tc(subtype, src, constant_int2tc(get_uint32_type(), position));
    // Skip offsets
    if (offset_left >= base_size)
    {
      data.datatype_members[i] = local_member;
      offset_left -= base_size;
    }
    else
    {
      uint64_t bytes_to_write = std::min(bytes_left, base_size - offset_left);
      data.datatype_members[i] = gen_value_by_byte(
        subtype, local_member, value, bytes_to_write, offset_left);
      if (!data.datatype_members[i])
        return expr2tc();
      bytes_left -= bytes_to_write;
      offset_left = 0;
    }
  }

  return result;
}

static expr2tc gen_value_by_byte(
  const type2tc &type,
  const expr2tc &src,
  const expr2tc &value,
  const size_t num_of_bytes,
  const size_t offset)
{
  /**
   * @brief Construct a new object, initializing it with the memset equivalent
   *
   * There are a few corner cases here:
   *
   * 1 - Primitives: these are simple: just generate the byte_expression
   * directly 2 - Arrays: these are ok: just keep generating byte_expression for
   * each member until a limit has arrived. Dynamic memory is dealt here. 3 -
   * Structs/Union: these are the hardest as we have to take the alignment into
   *        account when dealing with it. Hopefully the clang-frontend already
   * give it to us.
   *
   */

  if (num_of_bytes == 0)
    return src;

  if (lacks_byte_model(type))
    return expr2tc();

  if (is_scalar_type(type) && type->get_width() == 8 && offset == 0)
    return typecast2tc(type, value);

  if (is_array_type(type))
    return gen_array_by_byte(type, src, value, num_of_bytes, offset);

  if (is_struct_type(type))
  {
    /** Similar to array, however get the size of
     * each component
     */
    expr2tc result = gen_zero(type);
    constant_struct2t &data = to_constant_struct2t(result);
    uint64_t bytes_left = num_of_bytes;
    uint64_t offset_left = offset;

    /* This walk charges each member type_byte_size() bytes, which over-counts
     * a bitfield: three members of 12, 8 and 4 bits occupy 3 bytes but are
     * charged 4, so a trailing member of a 4-byte struct is written with zero
     * bytes and silently keeps its old value. Leave those to __memset_impl. */
    for (const type2tc &member : to_struct_type(type).members)
      if (is_bv_type(member) && member->get_width() % 8 != 0)
        return expr2tc();

    for (unsigned i = 0; i < data.datatype_members.size(); i++)
    {
      irep_idt name = to_struct_type(type).member_names[i];
      expr2tc local_member =
        member2tc(to_struct_type(type).members[i], src, name);

      // Pointer members keep their old value (memset over a pointer is not
      // modelled byte-wise here)
      if (is_pointer_type(to_struct_type(type).members[i]))
        data.datatype_members[i] = local_member;

      type2tc current_member_type = data.datatype_members[i]->type;

      uint64_t current_member_size =
        type_byte_size(current_member_type).to_uint64();

      // Skip offsets
      if (offset_left >= current_member_size)
      {
        data.datatype_members[i] = local_member;
        offset_left -= current_member_size;
      }
      else
      {
        assert(offset_left < current_member_size);
        uint64_t bytes_to_write =
          std::min(bytes_left, current_member_size - offset_left);
        data.datatype_members[i] = gen_value_by_byte(
          current_member_type,
          local_member,
          value,
          bytes_to_write,
          offset_left);

        if (!data.datatype_members[i])
          return expr2tc();

        bytes_left -= bytes_to_write;
        offset_left = 0;
      }
    }
    return result;
  }

  if (is_union_type(type))
  {
    /**
     * Unions are not nice, let's go through every member
     * and get the biggest one! And then use it directly
     *
     * @warning there is a semantic difference on this when
     * compared to c:@F@__memset_impl. While this function
     * will yield the same result as `clang` would, ESBMC
     * will handle the dereference (in the __memset_impl)
     * using the first member, which can lead to overflows.
     * See GitHub Issue #639
     *
     */
    // A member-less union occupies no storage: no member to write into.
    size_t n = to_union_type(type).members.size();
    if (n == 0)
      return expr2tc();

    expr2tc result = gen_zero(type);
    constant_union2t &data = to_constant_union2t(result);

    uint64_t union_total_size = type_byte_size(type).to_uint64();
    // Let's find a member with the biggest size
    size_t selected_member_index = n;

    for (size_t i = 0; i < n; i++)
    {
      if (
        type_byte_size(to_union_type(type).members[i]).to_uint64() ==
        union_total_size)
      {
        selected_member_index = i;
        break;
      }
    }

    assert(selected_member_index < n);

    const irep_idt &name =
      to_union_type(type).member_names[selected_member_index];
    const type2tc &member_type =
      to_union_type(type).members[selected_member_index];
    expr2tc member = member2tc(member_type, src, name);

    data.init_field = name;
    data.datatype_members[0] =
      gen_value_by_byte(member_type, member, value, num_of_bytes, offset);
    return data.datatype_members[0] ? result : expr2tc();
  }

  // Found a primitive! Just apply the function
  return gen_byte_expression(type, src, value, num_of_bytes, offset);
}

expr2tc goto_symex_utils::gen_byte_memcpy(
  const expr2tc &src,
  const expr2tc &dst,
  const size_t num_of_bytes,
  const size_t src_offset,
  const size_t dst_offset)
{
  // Technically we already did all these checks before, this is just
  // an extra for DEBUG builds.
  assert(
    (src->type->get_width() - src_offset) >= num_of_bytes &&
    (dst->type->get_width() - dst_offset) >= num_of_bytes);

  if (is_pointer_type(src) || is_pointer_type(dst))
    return expr2tc();

  if (src->type != dst->type)
  {
    // A copy of the whole object is a bitcast. The C byte loop would rebuild
    // a float a byte at a time, and an intermediate NaN loses its bits:
    // floating-point theory has a single NaN.
    const unsigned width = num_of_bytes * 8;
    if (
      !src_offset && !dst_offset && src->type->get_width() == width &&
      dst->type->get_width() == width)
      return bitcast2tc(dst->type, src);
    return expr2tc();
  }

  expr2tc src_mask = gen_zero(src->type);
  expr2tc dst_mask = gen_zero(dst->type);

  const expr2tc eight = constant_int2tc(dst->type, BigInt(8));
  const expr2tc one = constant_int2tc(dst->type, BigInt(1));

  for (unsigned i = 0; i < num_of_bytes; i++)
    for (int m = 0; m < 8; m++)
    {
      src_mask = shl2tc(dst->type, src_mask, one);
      src_mask = bitor2tc(dst->type, src_mask, one);
      dst_mask = shl2tc(dst->type, dst_mask, one);
      dst_mask = bitor2tc(dst->type, dst_mask, one);
    }

  const size_t dst_shift = byte_shift(dst->type, dst_offset, num_of_bytes);
  const size_t src_shift = byte_shift(src->type, src_offset, num_of_bytes);
  for (size_t i = 0; i < dst_shift; i++)
    dst_mask = shl2tc(dst->type, dst_mask, eight);

  dst_mask = bitnot2tc(dst->type, dst_mask);
  dst_mask = bitand2tc(dst->type, dst, dst_mask);

  for (size_t i = 0; i < src_shift; i++)
    src_mask = shl2tc(dst->type, src_mask, eight);

  src_mask = bitand2tc(dst->type, src, src_mask);

  for (size_t i = src_shift; i < dst_shift; i++)
    src_mask = shl2tc(dst->type, src_mask, eight);

  for (size_t i = dst_shift; i < src_shift; i++)
    src_mask = lshr2tc(dst->type, src_mask, eight);

  expr2tc result = bitor2tc(dst->type, dst_mask, src_mask);
  simplify(result);
  return result;
}

/* Byte range of struct member @p i, false when it has none: member_offset
 * rounds bits down and type_byte_size rounds them up, so a bitfield reports a
 * range it does not own -- `unsigned b : 29` after `unsigned a : 3` claims all
 * four bytes of its struct. Grafting one drops its byte-sharing siblings (the
 * over-counting PR #6667 guarded memset against). */
static bool member_byte_range(
  const struct_type2t &st,
  const type2tc &root_type,
  size_t i,
  uint64_t &offset,
  uint64_t &size)
{
  uint64_t offset_bits =
    member_offset_bits(root_type, st.member_names[i]).to_uint64();
  uint64_t size_bits = type_byte_size_bits(st.members[i]).to_uint64();
  if (offset_bits % 8 || size_bits % 8)
    return false;
  offset = offset_bits / 8;
  size = size_bits / 8;
  return true;
}

// Whether @p type occupies exactly @p n whole bytes.
static bool spans_bytes(const type2tc &type, uint64_t n)
{
  return type_byte_size_bits(type).to_uint64() == n * 8;
}

// Whether [offset, offset+n) lies inside an object of @p type.
static bool fits_bytes(const type2tc &type, uint64_t offset, uint64_t n)
{
  try
  {
    return offset + n <= type_byte_size(type).to_uint64();
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
  }
  return false;
}

// Collect, shallowest first, every sub-object of @p root that occupies exactly
// [offset, offset+n) bytes. A struct shares its byte range with a sole member,
// so the shallowest match is not always the one whose type the destination
// expects: the caller tries each in turn until one matches that type.
static void collect_subobjects(
  const expr2tc &root,
  uint64_t offset,
  uint64_t n,
  std::vector<expr2tc> &out)
{
  try
  {
    if (offset == 0 && spans_bytes(root->type, n))
      out.push_back(root);

    if (is_struct_type(root->type))
    {
      const struct_type2t &st = to_struct_type(root->type);
      for (size_t i = 0; i < st.members.size(); i++)
      {
        uint64_t moff;
        uint64_t msize;
        if (!member_byte_range(st, root->type, i, moff, msize))
          continue;
        if (offset >= moff && offset + n <= moff + msize)
        {
          collect_subobjects(
            member2tc(st.members[i], root, st.member_names[i]),
            offset - moff,
            n,
            out);
          return;
        }
      }
      return;
    }

    if (is_array_type(root->type))
    {
      const array_type2t &at = to_array_type(root->type);
      uint64_t esize = type_byte_size(at.subtype).to_uint64();
      if (esize == 0)
        return;
      uint64_t rel = offset % esize;
      if (rel + n > esize)
        return;
      collect_subobjects(
        index2tc(at.subtype, root, gen_ulong(offset / esize)), rel, n, out);
    }
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
  }
}

static expr2tc replace_subobject(
  const expr2tc &root,
  uint64_t offset,
  uint64_t n,
  const expr2tc &value);

// The struct arm of replace_subobject: the sole member whose byte range
// contains [offset, offset+n) is descended into, and the `with` naming it
// wraps whatever that returns.
static expr2tc replace_in_struct(
  const expr2tc &root,
  uint64_t offset,
  uint64_t n,
  const expr2tc &value)
{
  const struct_type2t &st = to_struct_type(root->type);
  for (size_t i = 0; i < st.members.size(); i++)
  {
    uint64_t moff;
    uint64_t msize;
    if (!member_byte_range(st, root->type, i, moff, msize))
      continue;
    if (offset < moff || offset + n > moff + msize)
      continue;

    expr2tc updated = replace_subobject(
      member2tc(st.members[i], root, st.member_names[i]),
      offset - moff,
      n,
      value);
    if (!updated)
      return expr2tc();

    const irep_idt &name = st.member_names[i];
    type2tc str_type = array_type2tc(
      get_uint8_type(), gen_ulong(name.as_string().size() + 1), false);
    return with2tc(
      root->type,
      root,
      constant_string2tc(str_type, name, constant_string_kindt::DEFAULT),
      updated);
  }
  return expr2tc();
}

// @p root with the sub-object at [offset, offset+n) replaced by @p value,
// built as a chain of `with` updates; null when the range does not land on a
// whole-byte sub-object of value's type.
static expr2tc replace_subobject(
  const expr2tc &root,
  uint64_t offset,
  uint64_t n,
  const expr2tc &value)
{
  try
  {
    if (offset == 0 && spans_bytes(root->type, n) && root->type == value->type)
      return value;

    if (is_struct_type(root->type))
      return replace_in_struct(root, offset, n, value);

    if (is_array_type(root->type))
    {
      const array_type2t &at = to_array_type(root->type);
      uint64_t esize = type_byte_size(at.subtype).to_uint64();
      if (esize == 0)
        return expr2tc();
      uint64_t rel = offset % esize;
      if (rel + n > esize)
        return expr2tc();
      expr2tc idx = gen_ulong(offset / esize);
      expr2tc updated =
        replace_subobject(index2tc(at.subtype, root, idx), rel, n, value);
      if (!updated)
        return expr2tc();
      return with2tc(root->type, root, idx, updated);
    }
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
  }
  return expr2tc();
}

/** The @p n bytes of @p object from byte @p offset, as one bit-vector in the
 * target's byte order. */
static expr2tc object_bytes(const expr2tc &object, uint64_t offset, uint64_t n)
{
  const bool be = lowest_address_high();
  expr2tc value;
  for (uint64_t i = 0; i < n; i++)
  {
    expr2tc byte = object_byte(object, offset + i, be);
    if (!value)
      value = byte;
    else if (be)
      value = concat2tc(get_uint_type((i + 1) * 8), value, byte);
    else
      value = concat2tc(get_uint_type((i + 1) * 8), byte, value);
  }
  return value;
}

/* @p dst with the float it holds at [dst_offset, dst_offset+n) read whole from
 * @p src; null when that range is not a float or overruns @p src. The C byte
 * loop would rebuild it a byte at a time, and an intermediate NaN loses its
 * bits: floating-point theory has a single NaN (#8711). */
static expr2tc copy_into_float(
  const expr2tc &dst,
  uint64_t dst_offset,
  const expr2tc &src,
  uint64_t src_offset,
  uint64_t n)
{
  if (
    is_pointer_type(src) || is_empty_type(src->type) ||
    is_code_type(src->type) || !fits_bytes(src->type, src_offset, n))
    return expr2tc();

  std::vector<expr2tc> dst_subs;
  collect_subobjects(dst, dst_offset, n, dst_subs);
  for (const expr2tc &dst_sub : dst_subs)
  {
    if (!is_floatbv_type(dst_sub->type))
      continue;
    return replace_subobject(
      dst,
      dst_offset,
      n,
      bitcast2tc(dst_sub->type, object_bytes(src, src_offset, n)));
  }
  return expr2tc();
}

/* The element size of @p dst and @p src when both are fixed-size arrays of
 * one element type and the n-byte range is element-aligned on both sides;
 * 0 otherwise. */
static uint64_t copyable_element_size(
  const expr2tc &dst,
  uint64_t dst_offset,
  const expr2tc &src,
  uint64_t src_offset,
  uint64_t n)
{
  if (!is_array_type(dst->type) || !is_array_type(src->type))
    return 0;
  const type2tc &elem_t = to_array_type(dst->type).subtype;
  if (
    elem_t != to_array_type(src->type).subtype ||
    !fits_bytes(dst->type, dst_offset, n) ||
    !fits_bytes(src->type, src_offset, n))
    return 0;
  const uint64_t esize = type_byte_size(elem_t).to_uint64();
  if (esize == 0 || dst_offset % esize || src_offset % esize || n % esize)
    return 0;
  return esize;
}

/* @p dst with the elements over the copied range read from @p src, as an
 * array lambda so its size does not grow with the array. Both are read before
 * the assignment, so an overlapping copy keeps memmove semantics. */
static expr2tc copy_array_elements(
  const expr2tc &dst,
  uint64_t dst_offset,
  const expr2tc &src,
  uint64_t src_offset,
  uint64_t n)
{
  const uint64_t esize =
    copyable_element_size(dst, dst_offset, src, src_offset, n);
  if (esize == 0)
    return expr2tc();

  static unsigned lambdas = 0;
  const type2tc &elem_t = to_array_type(dst->type).subtype;
  const type2tc idx_t = size_type2();
  const expr2tc k =
    symbol2tc(idx_t, fmt::format("__ESBMC_memcpy_index${}", lambdas++));
  const expr2tc first = constant_int2tc(idx_t, BigInt(dst_offset / esize));
  const expr2tc last = constant_int2tc(idx_t, BigInt((dst_offset + n) / esize));
  const expr2tc src_first = constant_int2tc(idx_t, BigInt(src_offset / esize));
  const expr2tc src_k = add2tc(idx_t, src_first, sub2tc(idx_t, k, first));
  const expr2tc body = if2tc(
    elem_t,
    and2tc(lessthanequal2tc(first, k), lessthan2tc(k, last)),
    index2tc(elem_t, src, src_k),
    index2tc(elem_t, dst, k));
  return array_lambda2tc(dst->type, k, body);
}

// copy_array_elements, or the float copy when it declines.
static expr2tc copy_aggregate(
  const expr2tc &dst,
  uint64_t dst_offset,
  const expr2tc &src,
  uint64_t src_offset,
  uint64_t n)
{
  expr2tc result = copy_array_elements(dst, dst_offset, src, src_offset, n);
  return result ? result : copy_into_float(dst, dst_offset, src, src_offset, n);
}

// gen_byte_memcpy, or the float copy when it declines.
static expr2tc copy_primitive(
  const expr2tc &dst,
  uint64_t dst_offset,
  const expr2tc &src,
  uint64_t src_offset,
  uint64_t n)
{
  // gen_byte_memcpy's shifts and masks are only defined on integers.
  if (src->type == dst->type && lacks_byte_model(src->type))
  {
    const type2tc bits = get_uint_type(src->type->get_width());
    return bitcast2tc(
      dst->type,
      goto_symex_utils::gen_byte_memcpy(
        bitcast2tc(bits, src),
        bitcast2tc(bits, dst),
        n,
        src_offset,
        dst_offset));
  }

  expr2tc result =
    goto_symex_utils::gen_byte_memcpy(src, dst, n, src_offset, dst_offset);
  return result ? result : copy_into_float(dst, dst_offset, src, src_offset, n);
}

static inline expr2tc do_memcpy_expression(
  const expr2tc &dst,
  const size_t &dst_offset,
  const expr2tc &src,
  const size_t &src_offset,
  const size_t num_of_bytes)
{
  if (num_of_bytes == 0)
    return dst;

  // Short-circuit
  if (
    dst->type == src->type && !dst_offset && !src_offset &&
    type_byte_size(dst->type).to_uint64() == num_of_bytes)
    return src;

  if (
    is_array_type(src->type) || is_array_type(dst->type) ||
    is_struct_type(dst->type) || is_union_type(dst->type) ||
    is_struct_type(src->type) || is_union_type(src->type))
  {
    // An aggregate copy whose byte range corresponds exactly to a same-typed
    // sub-object on both sides (the compiler-generated trivial-copy shape,
    // github #4473) is a structural update: carve the source sub-object and
    // graft it into the destination. This avoids __memcpy_impl's byte loop,
    // which a low --unwind truncates into assume(false), vacuously passing
    // every downstream assertion under --no-unwinding-assertions.
    if (!is_union_type(dst->type) && !is_union_type(src->type))
    {
      std::vector<expr2tc> src_subs;
      collect_subobjects(src, src_offset, num_of_bytes, src_subs);
      for (const expr2tc &src_sub : src_subs)
      {
        expr2tc updated =
          replace_subobject(dst, dst_offset, num_of_bytes, src_sub);
        if (updated)
          return updated;
      }
    }

    return copy_aggregate(dst, dst_offset, src, src_offset, num_of_bytes);
  }

  // gen_byte_memcpy asserts on get_width(), which throws
  // symbolic_type_excp for empty/code types. Defer to the C impl in that
  // case rather than crash — seen when a Python defaultdict factory is a
  // lambda whose call result has no resolved primitive width.
  if (
    is_empty_type(src->type) || is_empty_type(dst->type) ||
    is_code_type(src->type) || is_code_type(dst->type))
  {
    log_debug("memcpy", "Skipping primitive path for empty/code type");
    return expr2tc();
  }

  // Base-case. Primitives!
  return copy_primitive(dst, dst_offset, src, src_offset, num_of_bytes);
}

// BigInt::to_uint64 drops the sign, so a pointer before its object would
// read as one inside it.
static bool is_nonnegative_constant(const expr2tc &e)
{
  return is_constant_int2t(e) && !to_constant_int2t(e).value.is_negative();
}

static void offset_simplifier(expr2tc &e)
{
  simplify(e);
}

void goto_symext::claim_not_code(const expr2tc &guard)
{
  if (options.get_bool_option("no-pointer-check"))
    return;

  // SAME_OBJECT(ptr, item) => DEREF ERROR
  claim(
    implies2tc(guard, gen_false_expr()),
    "dereference failure: trying to deref a ptr code");
}

bool goto_symext::has_unnamed_target(const expr2tc &ptr)
{
  expr2tc l1_ptr = ptr;
  cur_state->top().level1.rename(l1_ptr);
  value_setst::valuest targets;
  cur_state->value_set.get_value_set(l1_ptr, targets);
  return std::any_of(targets.begin(), targets.end(), [](const expr2tc &t) {
    return is_unknown2t(t) || is_invalid2t(t);
  });
}

void goto_symext::claim_valid_operand(
  const expr2tc &ptr,
  const expr2tc &n,
  const std::string &func)
{
  if (options.get_bool_option("no-pointer-check") || !has_unnamed_target(ptr))
    return;

  expr2tc check =
    or2tc(equality2tc(n, gen_zero(n->type)), not2tc(invalid_pointer2tc(ptr)));
  replace_dynamic_allocation(check);
  cur_state->guard.guard_expr(check);
  claim(check, "dereference failure: invalid pointer on " + func);
}

// Shared core for memcpy and memmove. The optimised path computes the new
// destination value from the *current* (pre-assignment) bytes of both objects
// and then assigns it, so overlapping regions are handled correctly — i.e. it
// already has memmove semantics. memcpy and memmove therefore differ only in
// the C fallback they bump to (@p bump_name) when the optimisation can't apply.
void goto_symext::memcpy_finish(
  const code_function_call2t &func_call,
  const expr2tc &dst_arg,
  const expr2tc &src_arg,
  const expr2tc &n_arg)
{
  claim_valid_operand(dst_arg, n_arg, "DST");
  claim_valid_operand(src_arg, n_arg, "SRC");

  if (!options.get_bool_option("no-pointer-check"))
  {
    expr2tc null_sym = symbol2tc(dst_arg->type, "NULL");

    expr2tc dst_null_check = not2tc(same_object2tc(dst_arg, null_sym));
    cur_state->guard.guard_expr(dst_null_check);
    claim(dst_null_check, " dereference failure: NULL pointer on DST");

    expr2tc src_null_check = not2tc(same_object2tc(src_arg, null_sym));
    cur_state->guard.guard_expr(src_null_check);
    claim(src_null_check, " dereference failure: NULL pointer on SRC");
  }

  expr2tc ret_ref = func_call.ret;
  if (!is_nil_expr(ret_ref))
  {
    dereference(ret_ref, dereferencet::READ);
    symex_assign(code_assign2tc(ret_ref, dst_arg), false, cur_state->guard);
  }
}

/** Byte @p pos of @p object, where @p pos need not be constant. */
static expr2tc
object_byte_at(const expr2tc &object, const expr2tc &pos, bool big_endian)
{
  // An array is indexed first even at a constant pos: object_byte would
  // byte-extract a byte array whole, which the solver cannot encode.
  if (!is_array_type(object))
    return is_constant_int2t(pos)
             ? object_byte(
                 object, to_constant_int2t(pos).value.to_uint64(), big_endian)
             : byte_extract2tc(get_uint8_type(), object, pos, big_endian);
  const array_type2t &arr = to_array_type(object->type);
  const type2tc &pos_t = pos->type;
  const expr2tc elem_size = constant_int2tc(pos_t, type_byte_size(arr.subtype));
  expr2tc index = div2tc(pos_t, pos, elem_size);
  expr2tc rel = modulus2tc(pos_t, pos, elem_size);
  simplify(index);
  simplify(rel);
  return object_byte_at(index2tc(arr.subtype, object, index), rel, big_endian);
}

/** @p offset is symbolic, or a constant inside an object of @p size. */
static bool fits_constant_offset(const expr2tc &offset, uint64_t size)
{
  if (!is_constant_int2t(offset))
    return true;
  const BigInt &off = to_constant_int2t(offset).value;
  return !off.is_negative() && off.to_uint64() <= size;
}

/** n bytes fit in an object of @p size from byte @p offset. */
static expr2tc
fits_object(const expr2tc &offset, uint64_t size, const expr2tc &n)
{
  const type2tc &off_t = offset->type;
  const expr2tc end = constant_int2tc(off_t, BigInt(size));
  expr2tc fits = and2tc(
    and2tc(
      greaterthanequal2tc(offset, gen_zero(off_t)),
      lessthanequal2tc(offset, end)),
    lessthanequal2tc(n, typecast2tc(n->type, sub2tc(off_t, end, offset))));
  simplify(fits);
  return fits;
}

// Past this the ite chain costs more than the C loop it replaces; a 4 KiB
// copy into an int array solves in about a second (#11005). A symbolic
// offset gets memset_symbolic's lower cap (#10991).
static const uint64_t MAX_MEMCPY_UNROLL = 4096;
static const uint64_t MAX_MEMCPY_UNROLL_SYMBOLIC_OFFSET = 1024;

/** The bytes a symbolic-length copy from @p src_off of an object of
 *  @p src_size into @p dst_obj at @p dst_off can reach, or 0 when it cannot
 *  be modelled without the C loop. */
static uint64_t symbolic_copy_width(
  const expr2tc &dst_obj,
  const expr2tc &dst_off,
  uint64_t dst_size,
  const expr2tc &src_off,
  uint64_t src_size,
  const type2tc &n_t)
{
  if (
    !fits_constant_offset(src_off, src_size) ||
    !fits_constant_offset(dst_off, dst_size))
    return 0;
  const bool symbolic_dst = !is_constant_int2t(dst_off);
  const bool symbolic_src = !is_constant_int2t(src_off);
  // At a symbolic destination offset the copy is a chain of stores, which
  // needs the destination to be an array of bytes.
  if (symbolic_dst && (!is_array_type(dst_obj) || multibyte_array(dst_obj)))
    return 0;

  const uint64_t src_first =
    symbolic_src ? 0 : to_constant_int2t(src_off).value.to_uint64();
  const uint64_t dst_first =
    symbolic_dst ? 0 : to_constant_int2t(dst_off).value.to_uint64();
  const uint64_t nbytes = std::min(src_size - src_first, dst_size - dst_first);
  if (!symbolic_src && !symbolic_dst)
    return nbytes > MAX_MEMCPY_UNROLL ? 0 : nbytes;
  // A signed length would let a negative n pass the bounds claim as a no-op.
  return is_unsignedbv_type(n_t) && nbytes <= MAX_MEMCPY_UNROLL_SYMBOLIC_OFFSET
           ? nbytes
           : 0;
}

/** Byte @p off + @p i, with @p off a byte offset. */
static expr2tc offset_at(const expr2tc &off, uint64_t i)
{
  expr2tc pos = add2tc(off->type, off, constant_int2tc(off->type, BigInt(i)));
  simplify(pos);
  return pos;
}

/** @p dst_obj, an array of bytes, after storing the first @p n of @p nbytes
 *  bytes from @p dst_off, one store per byte; @p src_byte gives byte i of the
 *  source. */
static expr2tc store_bytes(
  const expr2tc &dst_obj,
  const expr2tc &dst_off,
  const std::function<expr2tc(uint64_t)> &src_byte,
  const expr2tc &n,
  uint64_t nbytes)
{
  const type2tc &elem_t = to_array_type(dst_obj->type).subtype;
  expr2tc res = dst_obj;
  for (uint64_t i = 0; i < nbytes; ++i)
  {
    const expr2tc pos = offset_at(dst_off, i);
    expr2tc byte = src_byte(i);
    if (elem_t != byte->type)
      byte = typecast2tc(elem_t, byte);
    // Past n the old byte is stored back; a position the index domain wraps
    // lands below dst_off, so it cannot undo a copied byte.
    res = with2tc(
      dst_obj->type,
      res,
      pos,
      if2tc(
        elem_t,
        lessthan2tc(constant_int2tc(n->type, BigInt(i)), n),
        byte,
        index2tc(elem_t, dst_obj, pos)));
  }
  return res;
}

/** @p dst_obj after copying the first @p n of @p nbytes bytes from
 *  @p src_obj at @p src_off to @p dst_off. The source is read from its value
 *  *before* the assignment, so an overlapping copy keeps the memmove
 *  semantics the constant-length path already has. */
static expr2tc copy_symbolic_length(
  const expr2tc &dst_obj,
  const expr2tc &dst_off,
  const expr2tc &src_obj,
  const expr2tc &src_off,
  const expr2tc &n,
  uint64_t nbytes)
{
  const bool be = lowest_address_high();
  const type2tc byte_t = get_uint8_type();
  auto src_byte = [&](uint64_t i) {
    return object_byte_at(src_obj, offset_at(src_off, i), be);
  };
  auto copies = [&n](uint64_t i) {
    return lessthan2tc(constant_int2tc(n->type, BigInt(i)), n);
  };

  if (is_constant_int2t(dst_off))
  {
    const uint64_t first = to_constant_int2t(dst_off).value.to_uint64();
    std::vector<expr2tc> new_bytes;
    new_bytes.reserve(nbytes);
    for (uint64_t i = 0; i < nbytes; ++i)
      new_bytes.push_back(if2tc(
        byte_t, copies(i), src_byte(i), object_byte(dst_obj, first + i, be)));
    return update_object_bytes(dst_obj, first, new_bytes.data(), nbytes, be);
  }

  return store_bytes(dst_obj, dst_off, src_byte, n, nbytes);
}

bool goto_symext::memcpy_symbolic_length(
  const expr2tc &dst_arg,
  const expr2tc &src_arg,
  const expr2tc &n_arg)
{
  expr2tc src_obj;
  expr2tc dst_obj;
  expr2tc src_off;
  expr2tc dst_off;
  uint64_t src_size;
  uint64_t dst_size;
  if (
    !resolve_byte_object(src_arg, src_obj, src_off, src_size) ||
    !resolve_byte_object(dst_arg, dst_obj, dst_off, dst_size, false))
    return memcpy_dynamic(dst_arg, src_arg, n_arg);

  const type2tc n_t = n_arg->type;
  const uint64_t nbytes =
    symbolic_copy_width(dst_obj, dst_off, dst_size, src_off, src_size, n_t);
  if (nbytes == 0)
    return memcpy_dynamic(dst_arg, src_arg, n_arg);

  // Soundness: only bytes inside both objects are modelled, so if n could
  // exceed what is left of either the real memcpy would run past an object.
  // Claim the bound rather than silently dropping the access, exactly as
  // intrinsic_memcmp does.
  if (
    !options.get_bool_option("no-bounds-check") &&
    !options.get_bool_option("no-pointer-check"))
  {
    expr2tc in_bounds = or2tc(
      equality2tc(n_arg, gen_zero(n_t)),
      and2tc(
        fits_object(src_off, src_size, n_arg),
        fits_object(dst_off, dst_size, n_arg)));
    guard2tc g = cur_state->guard;
    claim(
      implies2tc(g.as_expr(), in_bounds),
      "dereference failure: memcpy length exceeds object bounds");
  }

  const expr2tc res =
    copy_symbolic_length(dst_obj, dst_off, src_obj, src_off, n_arg, nbytes);
  check_read_only_write(
    dst_obj,
    and2tc(
      greaterthan2tc(n_arg, gen_zero(n_t)),
      same_object2tc(
        dst_arg, address_of2tc(pointer_type2tc(dst_obj->type), dst_obj))));
  symex_assign(code_assign2tc(dst_obj, res), false, cur_state->guard);
  return true;
}

/** Whether @p object is an array of bytes with a finite size, constant or
 *  not, that symex can write whole. */
static bool is_sized_byte_array(const expr2tc &object)
{
  if (!is_symbol2t(object) || !is_array_type(object->type))
    return false;
  const array_type2t &arr = to_array_type(object->type);
  return !arr.size_is_infinite && !is_nil_expr(arr.array_size) &&
         is_bv_type(arr.subtype) && arr.subtype->get_width() == 8;
}

/** Bytes [off, off + n) lie within an object of @p size bytes, with the
 *  comparisons in @p n's unsigned type. */
static expr2tc
range_fits(const expr2tc &off, const expr2tc &size, const expr2tc &n)
{
  const type2tc &n_t = n->type;
  const expr2tc off_n = typecast2tc(n_t, off);
  const expr2tc size_n = typecast2tc(n_t, size);
  return and2tc(
    and2tc(
      greaterthanequal2tc(off, gen_zero(off->type)),
      lessthanequal2tc(off_n, size_n)),
    lessthanequal2tc(n, sub2tc(n_t, size_n, off_n)));
}

static bool is_zero_length_array(const expr2tc &object)
{
  if (!is_array_type(object) || to_array_type(object->type).size_is_infinite)
    return false;
  const expr2tc &size = to_array_type(object->type).array_size;
  return is_constant_int2t(size) && to_constant_int2t(size).value.is_zero();
}

/** @p value where @p guard holds, otherwise @p rest if there is one. */
static expr2tc
select_value(const expr2tc &guard, const expr2tc &value, const expr2tc &rest)
{
  return rest ? if2tc(rest->type, guard, typecast2tc(rest->type, value), rest)
              : value;
}

bool goto_symext::resolve_byte_arrays(
  const expr2tc &ptr,
  bool check_bounds,
  byte_arrayst &arrays)
{
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), ptr);
  dereference(deref, dereferencet::INTERNAL);

  // A zero-length object has no byte to copy, so beside another object it
  // only bounds n: the claim sees size 0 where the pointer refers to it.
  // Without that claim, leave the access to the C loop.
  expr2tc in_zero_length = gen_false_expr();
  if (check_bounds && internal_deref_items.size() > 1)
    internal_deref_items.remove_if(
      [&in_zero_length](const dereference_callbackt::internal_item &item) {
        if (!is_zero_length_array(item.object))
          return false;
        in_zero_length = or2tc(in_zero_length, item.guard);
        return true;
      });

  // Among several objects, size 0 also stands for a target that the value set
  // does not name: no copy is modelled there, so the claim must reject it.
  const bool unnamed =
    internal_deref_items.size() > 1 && has_unnamed_target(ptr);
  if (internal_deref_items.empty() || (unnamed && !check_bounds))
    return false;
  if (unnamed)
    arrays.size = gen_zero(size_type2());

  // Two items of one object would each need to see it before the copy.
  std::set<expr2tc> objects;
  for (dereference_callbackt::internal_item &item : internal_deref_items)
  {
    if (
      !is_sized_byte_array(item.object) || !objects.insert(item.object).second)
      return false;
    cur_state->rename(item.offset);
    cur_state->rename(item.guard);
    simplify(item.offset);
    arrays.offset = select_value(item.guard, item.offset, arrays.offset);
    arrays.size = select_value(
      item.guard, to_array_type(item.object->type).array_size, arrays.size);
    arrays.targets.push_back(item);
  }

  cur_state->rename(in_zero_length);
  const type2tc size_type = arrays.size->type;
  arrays.size =
    if2tc(size_type, in_zero_length, gen_zero(size_type), arrays.size);
  simplify(arrays.offset);
  simplify(arrays.size);
  return true;
}

/** The stores that copy any length from one of @p sources to each of
 *  @p destinations arrays, if the sizes of the sources are constant and bound
 *  it to MAX_MEMCPY_UNROLL_SYMBOLIC_OFFSET bytes. That many stores solve far
 *  faster than an array lambda (github_5444_dictcomp_return). */
static std::optional<uint64_t> bounded_store_count(
  const std::list<dereference_callbackt::internal_item> &sources,
  size_t destinations)
{
  uint64_t largest = 0;
  for (const dereference_callbackt::internal_item &item : sources)
  {
    const expr2tc &size = to_array_type(item.object->type).array_size;
    if (
      !is_constant_int2t(size) ||
      to_constant_int2t(size).value.to_uint64() >
        MAX_MEMCPY_UNROLL_SYMBOLIC_OFFSET / destinations)
      return std::nullopt;
    largest = std::max(largest, to_constant_int2t(size).value.to_uint64());
  }
  return largest;
}

/** The byte that @p byte_of gives for the one of @p sources that the source
 *  pointer refers to. */
static expr2tc select_source(
  const std::list<dereference_callbackt::internal_item> &sources,
  const std::function<expr2tc(const dereference_callbackt::internal_item &)>
    &byte_of)
{
  expr2tc byte;
  for (const dereference_callbackt::internal_item &src : sources)
  {
    byte = select_value(
      src.guard, typecast2tc(get_uint8_type(), byte_of(src)), byte);
  }
  return byte;
}

bool goto_symext::memcpy_dynamic(
  const expr2tc &dst_arg,
  const expr2tc &src_arg,
  const expr2tc &n)
{
  const bool check_bounds = !options.get_bool_option("no-bounds-check") &&
                            !options.get_bool_option("no-pointer-check");
  byte_arrayst dst;
  byte_arrayst src;
  if (
    !resolve_byte_arrays(dst_arg, check_bounds, dst) ||
    !resolve_byte_arrays(src_arg, check_bounds, src))
    return false;
  if (
    std::any_of(
      dst.targets.begin(), dst.targets.end(), [this](const auto &item) {
        return is_read_only(item.object);
      }))
    return false;

  const type2tc &n_t = n->type;
  const std::optional<uint64_t> nbytes =
    is_unsignedbv_type(n_t)
      ? bounded_store_count(src.targets, dst.targets.size())
      : std::nullopt;
  if (
    !nbytes && dst.targets.size() + src.targets.size() > 2 &&
    !encodes_array_lambdas(options))
    return false;

  if (check_bounds)
    claim(
      implies2tc(
        cur_state->guard.as_expr(),
        or2tc(
          equality2tc(n, gen_zero(n_t)),
          and2tc(
            range_fits(src.offset, src.size, n),
            range_fits(dst.offset, dst.size, n)))),
      "dereference failure: memcpy length exceeds object bounds");

  // Every destination reads the sources as they were before the copy.
  if (dst.targets.size() > 1)
    for (dereference_callbackt::internal_item &item : src.targets)
      cur_state->rename(item.object);

  for (const dereference_callbackt::internal_item &item : dst.targets)
    if (nbytes)
      copy_by_stores(item, src.targets, n, *nbytes);
    else
      copy_by_lambda(item, src.targets, n);
  return true;
}

void goto_symext::copy_by_stores(
  const dereference_callbackt::internal_item &dst,
  const std::list<dereference_callbackt::internal_item> &sources,
  const expr2tc &n,
  uint64_t nbytes)
{
  const bool be = lowest_address_high();
  auto src_byte = [&](uint64_t i) {
    return select_source(
      sources, [&](const dereference_callbackt::internal_item &src) {
        return object_byte_at(src.object, offset_at(src.offset, i), be);
      });
  };
  guard2tc guard = cur_state->guard;
  guard.add(dst.guard);
  symex_assign(
    code_assign2tc(
      dst.object, store_bytes(dst.object, dst.offset, src_byte, n, nbytes)),
    false,
    guard);
}

void goto_symext::copy_by_lambda(
  const dereference_callbackt::internal_item &dst,
  const std::list<dereference_callbackt::internal_item> &sources,
  const expr2tc &n)
{
  // As in memset_dynamic, the item's guard goes inside the lambda so the
  // value stays a lambda that later reads reduce. Both objects are read before
  // the assignment, so an overlapping copy keeps memmove semantics.
  static unsigned lambdas = 0;
  const type2tc &n_t = n->type;
  const type2tc idx_t = size_type2();
  const type2tc &elem_t = to_array_type(dst.object->type).subtype;
  const expr2tc k =
    symbol2tc(idx_t, fmt::format("__ESBMC_memcpy_dyn_index${}", lambdas++));
  const expr2tc k_n = typecast2tc(n_t, k);
  const expr2tc dst_off = typecast2tc(n_t, dst.offset);
  const expr2tc rel = sub2tc(n_t, k_n, dst_off);
  const expr2tc within = and2tc(
    dst.guard, and2tc(lessthanequal2tc(dst_off, k_n), lessthan2tc(rel, n)));
  const expr2tc byte = select_source(
    sources, [&](const dereference_callbackt::internal_item &src) {
      const expr2tc src_k =
        typecast2tc(idx_t, add2tc(n_t, typecast2tc(n_t, src.offset), rel));
      return index2tc(
        to_array_type(src.object->type).subtype, src.object, src_k);
    });
  symex_assign(
    code_assign2tc(
      dst.object,
      array_lambda2tc(
        dst.object->type,
        k,
        if2tc(
          elem_t,
          within,
          typecast2tc(elem_t, byte),
          index2tc(elem_t, dst.object, k)))),
    false,
    cur_state->guard);
}

void goto_symext::intrinsic_memcpy_impl(
  reachability_treet &art,
  const code_function_call2t &func_call,
  const std::string &bump_name)
{
  assert(func_call.operands.size() == 3 && "Wrong memcpy/memmove signature");

  using namespace std::string_literals;

  if (options.get_bool_option("no-simplify"))
  {
    bump_call(func_call, bump_name);
    return;
  }

  const execution_statet &ex_state = art.get_cur_state();
  if (ex_state.cur_state->guard.is_false())
    return;

  expr2tc dst_arg = func_call.operands[0];
  expr2tc src_arg = func_call.operands[1];
  expr2tc n_arg = func_call.operands[2];

  // Three steps:
  // 1. Check if n_arg is constant;
  // 2. Compute all SRC addresses and memory checks
  // 3. Compute all DST addresses, memory check and compute operation result

  cur_state->rename(n_arg);
  if (!n_arg)
  {
    bump_call(func_call, bump_name);
    return;
  }

  simplify(n_arg);
  if (!is_constant_int2t(n_arg))
  {
    // A non-constant length used to go straight to the C byte loop, which then
    // unwinds --unwind times on every call (docs/roadmap/
    // symex-dead-work-cost-plan.md W6).
    if (!memcpy_symbolic_length(dst_arg, src_arg, n_arg))
    {
      bump_call(func_call, bump_name);
      return;
    }
    memcpy_finish(func_call, dst_arg, src_arg, n_arg);
    return;
  }

  const unsigned long number_of_bytes = to_constant_int2t(n_arg).as_ulong();

  // Now grab all sources

  std::list<dereference_callbackt::internal_item> src_items;
  expr2tc src_deref = dereference2tc(get_empty_type(), src_arg);
  internal_deref_items.clear();
  dereference(src_deref, dereferencet::INTERNAL);

  if (internal_deref_items.empty())
  {
    bump_call(func_call, bump_name);
    return;
  }

  src_items.splice(src_items.end(), internal_deref_items);
  assert(internal_deref_items.empty());

  // Sane checks here
  for (dereference_callbackt::internal_item &item : src_items)
  {
    guard2tc guard = ex_state.cur_state->guard;
    guard.add(item.guard);
    expr2tc &item_object = item.object;
    expr2tc &item_offset = item.offset;

    cur_state->rename(item_object);
    cur_state->rename(item_offset);

    if (!item_object || !item_offset)
    {
      bump_call(func_call, bump_name);
      return;
    }

    offset_simplifier(item_offset);
    if (!is_nonnegative_constant(item_offset))
    {
      bump_call(func_call, bump_name);
      return;
    }

    const uint64_t number_of_offset =
      to_constant_int2t(item_offset).value.to_uint64();

    uint64_t type_size;
    try
    {
      type_size = type_byte_size(item_object->type).to_uint64();
    }
    catch (const array_type2t::dyn_sized_array_excp &)
    {
      bump_call(func_call, bump_name);
      return;
    }
    catch (const array_type2t::inf_sized_array_excp &)
    {
      bump_call(func_call, bump_name);
      return;
    }

    if (is_code_type(item_object->type))
    {
      if (config.options.get_bool_option("enable-unreachability-intrinsic"))
      {
        // Workaround:
        // linux-3.10-rc1-43_1a-bitvector-drivers--net--ethernet--broadcom--b44.ko--ldv_main0.cil.out.i
        // generates an INVALID address pointing to both a struct and
        // initializes an extern global function ptr with. Resulting in this
        // being triggered wrongly. Need to check if it's a VSA issue or ESBMC
        // initialization issue.
        bump_call(func_call, bump_name);
        return;
      }

      claim_not_code(item.guard);
      continue;
    }

    // Over reading?
    bool is_out_bounds = ((type_size - number_of_offset) < number_of_bytes) ||
                         (number_of_offset > type_size);
    if (
      is_out_bounds && !options.get_bool_option("no-pointer-check") &&
      !options.get_bool_option("no-bounds-check"))
    {
      std::string error_msg = fmt::format(
        "dereference failure on memcpy: reading memory segment of size {} with "
        "{} "
        "bytes",
        type_size - number_of_offset,
        number_of_bytes);

      // SAME_OBJECT(ptr, item) => DEREF ERROR
      expr2tc check = implies2tc(item.guard, gen_false_expr());
      claim(check, error_msg);
      continue;
    }
  }

  // Readings are sorted... now go for writings
  expr2tc dst_deref = dereference2tc(get_empty_type(), dst_arg);
  dereference(dst_deref, dereferencet::INTERNAL);

  // Nothing is assigned until every object can be: the C loop would copy from
  // an object that the copy had already changed.
  std::vector<std::pair<expr2tc, guard2tc>> copies;
  for (dereference_callbackt::internal_item &item : internal_deref_items)
  {
    guard2tc guard = ex_state.cur_state->guard;
    guard.add(item.guard);
    // expr2tc &item_object = item.object;
    // expr2tc &item_offset = item.offset;

    cur_state->rename(item.guard);
    cur_state->rename(item.offset);

    offset_simplifier(item.offset);
    if (!is_nonnegative_constant(item.offset))
    {
      bump_call(func_call, bump_name);
      return;
    }

    const uint64_t number_of_offset =
      to_constant_int2t(item.offset).value.to_uint64();

    uint64_t type_size;
    try
    {
      type_size = type_byte_size(item.object->type).to_uint64();
    }
    catch (const array_type2t::dyn_sized_array_excp &)
    {
      bump_call(func_call, bump_name);
      return;
    }
    catch (const array_type2t::inf_sized_array_excp &)
    {
      bump_call(func_call, bump_name);
      return;
    }
    bool is_out_bounds = ((type_size - number_of_offset) < number_of_bytes) ||
                         (number_of_offset > type_size);
    if (
      is_out_bounds && !options.get_bool_option("no-pointer-check") &&
      !options.get_bool_option("no-bounds-check"))
    {
      std::string error_msg = fmt::format(
        "dereference failure on memcpy: writing memory segment of size {} with "
        "{} "
        "bytes",
        type_size - number_of_offset,
        number_of_bytes);

      // SAME_OBJECT(ptr, item) => DEREF ERROR
      expr2tc check = implies2tc(item.guard, gen_false_expr());
      claim(check, error_msg);
      continue;
    }

    // The actual copy
    check_read_only_write(
      item.object, and2tc(item.guard, constant_bool2tc(number_of_bytes != 0)));
    for (const auto &src_item : src_items)
    {
      // Offset is garanteed to be a constant
      const uint64_t src_offset =
        to_constant_int2t(src_item.offset).value.to_uint64();
      const expr2tc new_object = do_memcpy_expression(
        item.object,
        number_of_offset,
        src_item.object,
        src_offset,
        number_of_bytes);

      if (!new_object)
      {
        bump_call(func_call, bump_name);
        return;
      }

      guard2tc assignment_guard = guard;
      assignment_guard.add(src_item.guard);

      copies.emplace_back(
        code_assign2tc(item.object, new_object), assignment_guard);
    }
  }
  for (const auto &[copy, guard] : copies)
    symex_assign(copy, false, guard);
  memcpy_finish(func_call, dst_arg, src_arg, n_arg);
}

void goto_symext::intrinsic_memcpy(
  reachability_treet &art,
  const code_function_call2t &func_call)
{
  intrinsic_memcpy_impl(art, func_call, "c:@F@__memcpy_impl");
}

void goto_symext::intrinsic_memmove(
  reachability_treet &art,
  const code_function_call2t &func_call)
{
  // memmove is byte-identical to memcpy in the optimised path (the new value
  // is built from the current bytes of src/dst before assigning, so overlap is
  // handled); only the C fallback differs.
  intrinsic_memcpy_impl(art, func_call, "c:@F@__memmove_impl");
}

bool goto_symext::resolve_byte_object(
  const expr2tc &ptr,
  expr2tc &object,
  expr2tc &offset,
  uint64_t &size,
  bool rename_object)
{
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), ptr);
  dereference(deref, dereferencet::INTERNAL);

  if (internal_deref_items.size() != 1)
    return false;

  dereference_callbackt::internal_item item = internal_deref_items.front();
  // A caller that assigns to the object needs it unrenamed: renaming yields
  // its current *value*, which is not an lvalue. symex_assign renames the RHS
  // itself, so reads through the unrenamed object still see the current value.
  if (rename_object)
    cur_state->rename(item.object);
  cur_state->rename(item.offset);
  if (!item.object || !item.offset)
    return false;
  offset_simplifier(item.offset);

  // Scalars and fixed-size arrays are byte-extractable. Structs/unions have a
  // non-flat byte layout we don't model here, and code/empty types have no
  // width — defer those to the C loop. (Dynamically/infinitely sized arrays
  // throw from type_byte_size below and also fall back.)
  const type2tc &t = item.object->type;
  if (
    is_struct_type(t) || is_union_type(t) || is_code_type(t) ||
    is_empty_type(t))
    return false;

  try
  {
    size = type_byte_size(t).to_uint64();
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
    return false;
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
    return false;
  }

  object = item.object;
  offset = item.offset;
  return true;
}

// Resolve @p ptr to a single concrete primitive object with a constant offset.
// Returns false (caller should bump to the C loop) if the pointer is symbolic,
// resolves to multiple objects, has a non-constant offset, or the n-byte read
// would run past the object. On success fills @p object / @p offset.
bool goto_symext::memcmp_resolve_operand(
  const expr2tc &ptr,
  unsigned long number_of_bytes,
  expr2tc &object,
  uint64_t &offset,
  uint64_t &avail_bytes)
{
  expr2tc off;
  uint64_t type_size;
  if (
    !resolve_byte_object(ptr, object, off, type_size) ||
    !is_nonnegative_constant(off))
    return false;
  offset = to_constant_int2t(off).value.to_uint64();

  if (offset > type_size)
    return false;
  // For a constant length, require the read to fit; for a symbolic length the
  // caller bounds the comparison by avail_bytes instead.
  if (number_of_bytes != 0 && (type_size - offset) < number_of_bytes)
    return false;

  avail_bytes = type_size - offset;
  return true;
}

// Resolving an operand drops a NULL target, so claim it separately. Only a
// call that reads bytes needs a valid pointer, as in the C model's loop.
void goto_symext::claim_nonnull_operand(
  const expr2tc &ptr,
  const expr2tc &n,
  const std::string &func)
{
  if (options.get_bool_option("no-pointer-check"))
    return;

  expr2tc null_sym = symbol2tc(ptr->type, "NULL");
  expr2tc check = or2tc(
    equality2tc(n, gen_zero(n->type)), not2tc(same_object2tc(ptr, null_sym)));
  cur_state->guard.guard_expr(check);
  claim(check, "dereference failure: NULL pointer on " + func);
}

void goto_symext::intrinsic_memcmp(
  reachability_treet &art,
  const code_function_call2t &func_call)
{
  assert(func_call.operands.size() == 3 && "Wrong memcmp signature");

  using namespace std::string_literals;
  const auto bump_name = "c:@F@__memcmp_impl"s;

  // --no-simplify keeps the literal C loop, matching memcpy/memset.
  if (options.get_bool_option("no-simplify"))
  {
    bump_call(func_call, bump_name);
    return;
  }

  const execution_statet &ex_state = art.get_cur_state();
  if (ex_state.cur_state->guard.is_false())
    return;

  expr2tc s1_arg = func_call.operands[0];
  expr2tc s2_arg = func_call.operands[1];
  expr2tc n_arg = func_call.operands[2];

  expr2tc ret_ref = func_call.ret;
  if (is_nil_expr(ret_ref))
    return; // result unused; nothing to model

  // Determine whether n is a known constant. A symbolic n is still handled
  // below, by bounding the comparison with the (concrete) object widths and
  // masking each byte position i with the predicate i < n.
  cur_state->rename(n_arg);
  if (!n_arg)
  {
    bump_call(func_call, bump_name);
    return;
  }
  simplify(n_arg);
  const bool n_is_const = is_constant_int2t(n_arg);
  const unsigned long const_n =
    n_is_const ? to_constant_int2t(n_arg).as_ulong() : 0;

  // n == 0 (constant): memcmp returns 0 without reading either pointer.
  if (n_is_const && const_n == 0)
  {
    dereference(ret_ref, dereferencet::READ);
    symex_assign(
      code_assign2tc(ret_ref, gen_zero(ret_ref->type)),
      false,
      cur_state->guard);
    return;
  }

  // Resolve both operands to concrete primitive objects. For a constant n the
  // resolver also checks the n-byte read is in bounds; for symbolic n it
  // reports the available byte count, which we use as the static comparison
  // bound.
  expr2tc obj1;
  expr2tc obj2;
  uint64_t off1;
  uint64_t off2;
  uint64_t avail1;
  uint64_t avail2;
  const unsigned long want = n_is_const ? const_n : 0;
  if (
    !memcmp_resolve_operand(s1_arg, want, obj1, off1, avail1) ||
    !memcmp_resolve_operand(s2_arg, want, obj2, off2, avail2))
  {
    bump_call(func_call, bump_name);
    return;
  }

  // Static byte bound for the unrolled comparison:
  //   constant n -> exactly n bytes (already checked in bounds);
  //   symbolic n -> min(avail1, avail2) bytes, with each position guarded by
  //                 i < n so positions at/after n contribute nothing.
  const uint64_t avail = std::min(avail1, avail2);
  const uint64_t nbytes = n_is_const ? const_n : avail;

  // Cap the unrolled width: a very large object would explode the ite chain.
  // Beyond this, defer to the C loop (which --unwind bounds anyway).
  static const uint64_t MAX_MEMCMP_UNROLL = 64;
  if (nbytes > MAX_MEMCMP_UNROLL)
  {
    bump_call(func_call, bump_name);
    return;
  }

  // Soundness for symbolic n: the unrolled comparison only examines the first
  // `avail` bytes (the smaller object's remaining size). If n could exceed
  // `avail`, the real memcmp would read past an object — an out-of-bounds
  // access we must not silently drop. Claim n <= avail so that path is
  // flagged as a dereference failure, exactly as the C loop's reads would be.
  if (
    !n_is_const && !options.get_bool_option("no-bounds-check") &&
    !options.get_bool_option("no-pointer-check"))
  {
    expr2tc in_bounds =
      lessthanequal2tc(n_arg, constant_int2tc(n_arg->type, BigInt(avail)));
    guard2tc g = ex_state.cur_state->guard;
    claim(
      implies2tc(g.as_expr(), in_bounds),
      "dereference failure: memcmp length exceeds object bounds");
  }

  claim_valid_operand(s1_arg, n_arg, "memcmp");
  claim_valid_operand(s2_arg, n_arg, "memcmp");
  claim_nonnull_operand(s1_arg, n_arg, "memcmp");
  claim_nonnull_operand(s2_arg, n_arg, "memcmp");

  // Build the lexicographic result as a nested ite over the byte reads, from
  // the last byte backwards so the first differing byte dominates:
  //   res = ite(active[0] && b1[0] != b2[0], (int)b1[0] - (int)b2[0],
  //         ite(active[1] && ..., ..., 0))
  // where active[i] is (i < n) for symbolic n, or always-true for constant n.
  // No loop is emitted, so nothing unwinds.
  const type2tc int_t = signedbv_type2tc(config.ansi_c.int_width);
  const bool be = config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN;
  const type2tc n_t = n_arg->type;

  expr2tc res = gen_zero(int_t);
  for (long i = (long)nbytes - 1; i >= 0; --i)
  {
    expr2tc b1 = object_byte(obj1, off1 + (uint64_t)i, be);
    expr2tc b2 = object_byte(obj2, off2 + (uint64_t)i, be);
    expr2tc diff =
      sub2tc(int_t, typecast2tc(int_t, b1), typecast2tc(int_t, b2));
    expr2tc differs = notequal2tc(b1, b2);
    if (!n_is_const)
    {
      // byte i is examined only when i < n
      expr2tc within =
        lessthan2tc(constant_int2tc(n_t, BigInt((uint64_t)i)), n_arg);
      // also allow i == n boundary? memcmp compares indices [0, n), so i < n.
      differs = and2tc(within, differs);
    }
    res = if2tc(int_t, differs, diff, res);
  }

  dereference(ret_ref, dereferencet::READ);
  symex_assign(code_assign2tc(ret_ref, res), false, cur_state->guard);
}

/**
 * @brief Intrinsic for C memchr.
 *
 * memchr(const void *buf, int ch, size_t n) scans the first n bytes of the
 * object pointed to by buf for the first byte equal to (unsigned char)ch and
 * returns a pointer to it, or NULL if no such byte appears in those n bytes.
 *
 * Instead of unwinding the operational-model loop (one branch per byte), we
 * read the n candidate bytes with byte_extract and fold them into a single
 * nested-ite pointer expression:
 *
 *   res = ite(byte[0] == ch, buf + 0,
 *         ite(byte[1] == ch, buf + 1,
 *         ...
 *         ite(byte[n-1] == ch, buf + (n-1), NULL)))
 *
 * Building from the last position outward keeps the *first* match as the
 * outermost selected arm. ch is symbolic-friendly (the comparison is encoded);
 * only n must be a known constant. If the object/offset cannot be resolved to
 * constants we bump to the __memchr_impl loop.
 */
void goto_symext::intrinsic_memchr(
  reachability_treet &art,
  const code_function_call2t &func_call)
{
  assert(func_call.operands.size() == 3 && "Wrong memchr signature");

  using namespace std::string_literals;
  const auto bump_name = "c:@F@__memchr_impl"s;

  if (options.get_bool_option("no-simplify"))
  {
    bump_call(func_call, bump_name);
    return;
  }

  const execution_statet &ex_state = art.get_cur_state();
  if (ex_state.cur_state->guard.is_false())
    return;

  expr2tc buf_arg = func_call.operands[0];
  expr2tc ch_arg = func_call.operands[1];
  expr2tc n_arg = func_call.operands[2];

  cur_state->rename(ch_arg);
  cur_state->rename(n_arg);
  if (!ch_arg || !n_arg || is_symbol2t(n_arg))
  {
    bump_call(func_call, bump_name);
    return;
  }

  simplify(n_arg);
  if (!is_constant_int2t(n_arg))
  {
    bump_call(func_call, bump_name);
    return;
  }

  const unsigned long number_of_bytes = to_constant_int2t(n_arg).as_ulong();

  // Resolve the object(s) buf points to.
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), buf_arg);
  dereference(deref, dereferencet::INTERNAL);

  if (internal_deref_items.empty())
  {
    bump_call(func_call, bump_name);
    return;
  }

  std::list<dereference_callbackt::internal_item> buf_items;
  buf_items.splice(buf_items.end(), internal_deref_items);

  const bool is_big_endian =
    (config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN);

  expr2tc ret_ref = func_call.ret;
  if (is_nil_expr(ret_ref))
    return;

  const type2tc ret_type = ret_ref->type;
  const expr2tc null_result = symbol2tc(ret_type, "NULL");

  // The result on a target the resolution dropped, an invalid or NULL buf,
  // which only n == 0 leaves without a failed claim.
  symex_assign(code_assign2tc(ret_ref, null_result), false, cur_state->guard);

  // Byte value to search for: (unsigned char)ch.
  const expr2tc ch_byte = typecast2tc(get_uint_type(8), ch_arg);

  for (auto &item : buf_items)
  {
    guard2tc guard = ex_state.cur_state->guard;
    guard.add(item.guard);

    expr2tc item_object = item.object;
    expr2tc item_offset = item.offset;
    cur_state->rename(item_object);
    cur_state->rename(item_offset);

    if (!item_object || !item_offset)
    {
      bump_call(func_call, bump_name);
      return;
    }

    offset_simplifier(item_offset);
    if (!is_nonnegative_constant(item_offset))
    {
      bump_call(func_call, bump_name);
      return;
    }

    const uint64_t number_of_offset =
      to_constant_int2t(item_offset).value.to_uint64();

    if (is_code_type(item_object->type))
    {
      bump_call(func_call, bump_name);
      return;
    }

    uint64_t type_size;
    try
    {
      type_size = type_byte_size(item_object->type).to_uint64();
    }
    catch (const array_type2t::dyn_sized_array_excp &)
    {
      bump_call(func_call, bump_name);
      return;
    }
    catch (const array_type2t::inf_sized_array_excp &)
    {
      bump_call(func_call, bump_name);
      return;
    }

    // Fold the candidate bytes inside the object into a nested-ite pointer,
    // from the last position outward so the first match wins.
    const uint64_t available =
      number_of_offset > type_size ? 0 : type_size - number_of_offset;
    const uint64_t in_bounds = std::min<uint64_t>(number_of_bytes, available);
    expr2tc result = null_result;
    expr2tc any_match = gen_false_expr();
    for (uint64_t k = in_bounds; k-- > 0;)
    {
      expr2tc byte =
        object_byte(item_object, number_of_offset + k, is_big_endian);
      expr2tc match = equality2tc(byte, ch_byte);
      expr2tc hit = add2tc(ret_type, buf_arg, gen_ulong(k));
      result = if2tc(ret_type, match, hit, result);
      any_match = or2tc(match, any_match);
    }

    // memchr stops at the first match (C17 7.24.5.1p2), so it reads past the
    // object only when none of the bytes inside it matches (#9439).
    if (
      in_bounds < number_of_bytes &&
      !options.get_bool_option("no-pointer-check") &&
      !options.get_bool_option("no-bounds-check"))
    {
      std::string error_msg = fmt::format(
        "dereference failure on memchr: reading memory segment of size {} with "
        "{} bytes",
        available,
        number_of_bytes);
      claim(implies2tc(item.guard, any_match), error_msg);
    }

    symex_assign(code_assign2tc(ret_ref, result), false, guard);
  }

  // C11/C17 7.24.5.1: with n == 0 no bytes are examined, so buf is never
  // dereferenced and need not be valid. The __memchr_impl model agrees
  // (its loop is `while (n && ...)`). Only claim non-NULL when n > 0.
  if (number_of_bytes != 0 && !options.get_bool_option("no-pointer-check"))
  {
    expr2tc null_sym = symbol2tc(buf_arg->type, "NULL");
    expr2tc null_check = not2tc(same_object2tc(buf_arg, null_sym));
    ex_state.cur_state->guard.guard_expr(null_check);
    claim(null_check, " dereference failure: NULL pointer on memchr");
  }
  claim_valid_operand(buf_arg, n_arg, "memchr");
}

/**
 * @brief This function will try to initialize the object pointed by
 * the address in a smarter way, minimizing the number of assignments.
 * This is intend to optimize the behavior of a memset operation:
 *
 * memset(void* ptr, int value, size_t num_of_bytes)
 *
 * - ptr can point to anything. We have to add checks!
 * - value is interpreted as a uchar.
 * - num_of_bytes must be known. If it is nondet, we will bump the call
 *
 * In plain C, the objective of a call such as:
 *
 * int a;
 * memset(&a, value, num)
 *
 * Would generate something as:
 *
 * int temp = 0;
 * for(int i = 0; i < num; i++) temp = byte | (temp << 8);
 * a = temp;
 *
 * This is just a simplification for understanding though. During the
 * instrumentation size checks will be added, and also, the original
 * bytes from `a` that were not overwritten must be mantained!
 * Arrays will need to be added up to an nth element.
 *
 * In ESBMC though, we have 2 main methods of dealing with memory objects:
 *
 * A. Heap objects, which are valid/invalid. They are the easiest to deal
 *    with, as the dereference will actually return a big array of char to us.
 *    For this case, we can just overwrite the members directly with the value
 *
 * B. Stack objects, which are typed. It will be hard, this will require
 * operations which depends on the base type and also on padding.
 */
void goto_symext::intrinsic_memset(
  reachability_treet &art,
  const code_function_call2t &func_call)
{
  // 1. Check for the functions parameters and do the deref and processing!

  assert(func_call.operands.size() == 3 && "Wrong memset signature");
  const execution_statet &ex_state = art.get_cur_state();
  if (ex_state.cur_state->guard.is_false())
    return;

  /* Get the arguments
   * arg0: ptr to object
   * arg1: int for the new byte value
   * arg2: number of bytes to be set */
  expr2tc arg0 = func_call.operands[0];
  expr2tc arg1 = func_call.operands[1];
  expr2tc arg2 = func_call.operands[2];

  // Checks where arg0 points to
  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), arg0);
  dereference(deref, dereferencet::INTERNAL);

  /* Preconditions for the optimization:
   * A: It should point to someplace
   * B: byte itself should be renamed properly
   * C: This is a simplification. So don't run with --no-simplify */
  cur_state->rename(arg1);
  cur_state->rename(arg2);
  if (
    internal_deref_items.empty() || !arg1 || !arg2 ||
    options.get_bool_option("no-simplify"))
  {
    /* Not sure what to do here, let's rely
     * on the default implementation then */
    log_debug("memset", "Couldn't optimize memset due to precondition");
    bump_call(func_call, "c:@F@__memset_impl");
    return;
  }

  simplify(arg2);
  // One assignment cannot be interleaved, unlike __memset_impl's byte loop, so
  // it would hide races and torn writes from a concurrent thread.
  if (
    ex_state.threads_state.size() == 1 && internal_deref_items.size() == 1 &&
    memset_symbolic(internal_deref_items.front(), arg1, arg2))
  {
    memset_finish(func_call, arg0, arg2);
    return;
  }

  if (!is_constant_int2t(arg2))
  {
    log_debug("memset", "TODO: simplifier issues :/");
    bump_call(func_call, "c:@F@__memset_impl");
    return;
  }

  unsigned long number_of_bytes = to_constant_int2t(arg2).as_ulong();

  // If any potential target is read-only (string literal or const
  // global/static), fall back to __memset_impl, which uses WRITE-mode
  // dereferences and reports the proper violation via valid_check() in
  // dereference.cpp.
  for (const auto &item : internal_deref_items)
    if (is_read_only(item.object))
    {
      bump_call(func_call, "c:@F@__memset_impl");
      return;
    }

  // Where are we pointing to?
  for (auto &item : internal_deref_items)
  {
    guard2tc guard = ex_state.cur_state->guard;
    expr2tc item_object = item.object;
    expr2tc item_offset = item.offset;
    guard.add(item.guard);

    cur_state->rename(item_object);
    cur_state->rename(item_offset);

    /* Pre-requisites locally:
     * item_object must be something!
     * item_offset must be something! */
    if (!item_object || !item_offset)
    {
      log_debug("memset", "Couldn't get item_object/item_offset");
      bump_call(func_call, "c:@F@__memset_impl");
      return;
    }

    simplify(item_offset);

    if (!is_nonnegative_constant(item_offset))
    {
      /* item_offset did not simplify to a constant (symbolic or too
       * complex); for now bump_call, later we should expand our simplifier
       */
      log_debug(
        "memset", "TODO: some simplifications are missing, bumping call");
      bump_call(func_call, "c:@F@__memset_impl");
      return;
    }

    uint64_t number_of_offset =
      to_constant_int2t(item_offset).value.to_uint64();

    /* This fails for VLAs or dynamically allocated arrays.
     * XXX: We could consider not failing and encoding the is_out_bounds
     *      condition below symbolically instead. */
    uint64_t type_size;
    try
    {
      type_size = type_byte_size(item_object->type).to_uint64();
    }
    catch (const array_type2t::dyn_sized_array_excp &)
    {
      bump_call(func_call, "c:@F@__memset_impl");
      return;
    }
    catch (const array_type2t::inf_sized_array_excp &)
    {
      bump_call(func_call, "c:@F@__memset_impl");
      return;
    }

    if (is_code_type(item_object->type))
    {
      claim_not_code(item.guard);
      continue;
    }

    bool is_out_bounds = ((type_size - number_of_offset) < number_of_bytes) ||
                         (number_of_offset > type_size);
    if (
      is_out_bounds && !options.get_bool_option("no-pointer-check") &&
      !options.get_bool_option("no-bounds-check"))
    {
      std::string error_msg = fmt::format(
        "dereference failure: memset of memory segment of size {} with {} "
        "bytes",
        type_size - number_of_offset,
        number_of_bytes);

      // SAME_OBJECT(ptr, item) => DEREF ERROR
      expr2tc check = implies2tc(item.guard, gen_false_expr());
      claim(check, error_msg);
      continue;
    }

    expr2tc new_object = gen_value_by_byte(
      item_object->type, item_object, arg1, number_of_bytes, number_of_offset);

    // Were we able to optimize it? If not... bump call
    if (!new_object)
    {
      log_debug("memset", "gen_value_by_byte failed");
      bump_call(func_call, "c:@F@__memset_impl");
      return;
    }
    // 4. Assign the new object
    symex_assign(code_assign2tc(item.object, new_object), false, guard);
  }
  memset_finish(func_call, arg0, arg2);
}

/** Byte size of @p t if it is an integer or a fixed-size array of integers,
 *  else 0. */
static uint64_t integer_object_size(const type2tc &t)
{
  if (
    !is_bv_type(t) &&
    !(is_array_type(t) && is_bv_type(to_array_type(t).subtype)))
    return 0;
  try
  {
    return type_byte_size(t).to_uint64();
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
    return 0;
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
    return 0;
  }
}

bool goto_symext::memset_symbolic(
  const dereference_callbackt::internal_item &item,
  const expr2tc &value,
  const expr2tc &n)
{
  const expr2tc &object = item.object;
  expr2tc off = item.offset;
  cur_state->rename(off);
  simplify(off);
  // A signed length would let a negative n pass the bounds claim as a no-op.
  if (
    (is_constant_int2t(off) && is_constant_int2t(n)) ||
    !is_unsignedbv_type(n->type))
    return false;

  // memcpy_symbolic_length's cap. A symbolic offset costs more: filling an
  // unsigned[1024] solves in 230 s, an unsigned[256] in 6 s (#10991).
  const uint64_t cap = is_constant_int2t(off) ? 4096 : 1024;
  const uint64_t size = integer_object_size(object->type);
  if (size == 0)
    return memset_dynamic(item, value, n);
  if (size > cap || is_read_only(object))
    return false;

  guard2tc guard = cur_state->guard;
  expr2tc item_guard = item.guard;
  cur_state->rename(item_guard);
  guard.add(item_guard);

  const type2tc &off_t = off->type;
  const type2tc &n_t = n->type;
  if (
    !options.get_bool_option("no-pointer-check") &&
    !options.get_bool_option("no-bounds-check"))
  {
    const expr2tc end = constant_int2tc(off_t, BigInt(size));
    expr2tc in_bounds = and2tc(
      and2tc(
        greaterthanequal2tc(off, gen_zero(off_t)), lessthanequal2tc(off, end)),
      lessthanequal2tc(n, typecast2tc(n_t, sub2tc(off_t, end, off))));
    claim(
      implies2tc(
        guard.as_expr(), or2tc(equality2tc(n, gen_zero(n_t)), in_bounds)),
      "dereference failure: memset length exceeds object bounds");
  }

  const type2tc byte_t = get_uint8_type();
  const expr2tc byte = typecast2tc(byte_t, value);
  const bool be = lowest_address_high();
  std::vector<expr2tc> new_bytes;
  new_bytes.reserve(size);
  for (uint64_t j = 0; j < size; ++j)
  {
    const expr2tc pos = constant_int2tc(off_t, BigInt(j));
    expr2tc within = and2tc(
      lessthanequal2tc(off, pos),
      lessthan2tc(typecast2tc(n_t, sub2tc(off_t, pos, off)), n));
    new_bytes.push_back(
      if2tc(byte_t, within, byte, object_byte(object, j, be)));
  }
  symex_assign(
    code_assign2tc(
      object, update_object_bytes(object, 0, new_bytes.data(), size, be)),
    false,
    guard);
  return true;
}

/** The size malloc was asked for, given the array size symex_mem gave the
 *  object: it wraps a request that may fail as ite(fits, size, 0). */
static const expr2tc &requested_size(const expr2tc &array_size)
{
  if (!is_if2t(array_size))
    return array_size;
  const if2t &ite = to_if2t(array_size);
  return is_constant_int2t(ite.false_value) &&
             to_constant_int2t(ite.false_value).value.is_zero()
           ? ite.true_value
           : array_size;
}

bool goto_symext::memset_dynamic(
  const dereference_callbackt::internal_item &item,
  const expr2tc &value,
  const expr2tc &n)
{
  const expr2tc &object = item.object;
  if (!is_sized_byte_array(object) || is_read_only(object))
    return false;
  const array_type2t &arr = to_array_type(object->type);

  expr2tc off = item.offset;
  cur_state->rename(off);
  simplify(off);
  const expr2tc &size = arr.array_size;
  const bool whole = is_constant_int2t(off) &&
                     to_constant_int2t(off).value.is_zero() &&
                     requested_size(size) == n;

  guard2tc guard = cur_state->guard;
  expr2tc item_guard = item.guard;
  cur_state->rename(item_guard);
  guard.add(item_guard);

  const type2tc &n_t = n->type;
  const expr2tc off_n = typecast2tc(n_t, off);
  const expr2tc size_n = typecast2tc(n_t, size);
  if (
    !options.get_bool_option("no-pointer-check") &&
    !options.get_bool_option("no-bounds-check"))
  {
    const expr2tc in_bounds =
      whole ? lessthanequal2tc(n, size_n) : range_fits(off, size, n);
    claim(
      implies2tc(
        guard.as_expr(), or2tc(equality2tc(n, gen_zero(n_t)), in_bounds)),
      "dereference failure: memset length exceeds object bounds");
  }

  const expr2tc byte = typecast2tc(arr.subtype, value);
  if (whole)
  {
    symex_assign(
      code_assign2tc(object, constant_array_of2tc(object->type, byte)),
      false,
      guard);
    return true;
  }

  // The item's guard goes inside the lambda: assigned under it, the value
  // would be ite(guard, lambda, old), which is not propagated, so a later
  // read would reach the solver as a quantified whole-array definition.
  static unsigned lambdas = 0;
  const expr2tc k =
    symbol2tc(size_type2(), fmt::format("__ESBMC_memset_index${}", lambdas++));
  const expr2tc k_n = typecast2tc(n_t, k);
  const expr2tc within = and2tc(
    item_guard,
    and2tc(
      lessthanequal2tc(off_n, k_n), lessthan2tc(sub2tc(n_t, k_n, off_n), n)));
  symex_assign(
    code_assign2tc(
      object,
      array_lambda2tc(
        object->type,
        k,
        if2tc(arr.subtype, within, byte, index2tc(arr.subtype, object, k)))),
    false,
    cur_state->guard);
  return true;
}

void goto_symext::memset_finish(
  const code_function_call2t &func_call,
  const expr2tc &ptr,
  const expr2tc &n)
{
  claim_valid_operand(ptr, n, "memset");
  if (!options.get_bool_option("no-pointer-check"))
  {
    expr2tc null_sym = symbol2tc(ptr->type, "NULL");
    expr2tc null_check = not2tc(same_object2tc(ptr, null_sym));
    cur_state->guard.guard_expr(null_check);
    claim(null_check, " dereference failure: NULL pointer");
  }

  expr2tc ret_ref = func_call.ret;
  if (!is_nil_expr(ret_ref))
  {
    dereference(ret_ref, dereferencet::READ);
    symex_assign(code_assign2tc(ret_ref, ptr), false, cur_state->guard);
  }
}

void goto_symext::intrinsic_havoc(
  const code_function_call2t &call,
  const irep_idt &name)
{
  if (name == "c:@F@__ESBMC_havoc_target")
    intrinsic_havoc_target(call);
  else
    intrinsic_havoc_object(call, name == "c:@F@__ESBMC_havoc_object");
}

void goto_symext::intrinsic_havoc_target(const code_function_call2t &call)
{
  assert(call.operands.size() == 1);
  if (cur_state->guard.is_false())
    return;

  // The prototype takes void *; the target has the type DFCC declared.
  expr2tc ptr = call.operands[0];
  while (is_typecast2t(ptr) && is_pointer_type(to_typecast2t(ptr).from))
    ptr = to_typecast2t(ptr).from;
  // A struct's pointee is its tag here; the stores the target resolves to are
  // typed with the struct itself.
  const type2tc target_type = ns.follow(to_pointer_type(ptr->type).subtype);
  if (is_empty_type(target_type) || is_code_type(target_type))
  {
    intrinsic_havoc_object(call, false);
    return;
  }

  expr2tc target = dereference2tc(target_type, ptr);
  dereference(target, dereferencet::HAVOC);
  symex_assign(code_assign2tc(target, gen_nondet(target_type)));
}

void goto_symext::intrinsic_havoc_object(
  const code_function_call2t &call,
  bool checked)
{
  assert(call.operands.size() == 1);
  if (cur_state->guard.is_false())
    return;

  if (checked && !options.get_bool_option("no-pointer-check"))
  {
    // An INTERNAL dereference drops an unknown or invalid target without a
    // claim. Check it as the byte write it stands for.
    expr2tc l1_ptr = call.operands[0];
    cur_state->top().level1.rename(l1_ptr);
    value_setst::valuest targets;
    cur_state->value_set.get_value_set(l1_ptr, targets);
    if (std::any_of(targets.begin(), targets.end(), [](const expr2tc &t) {
          return is_unknown2t(t) || is_invalid2t(t);
        }))
    {
      expr2tc write = dereference2tc(get_uint8_type(), call.operands[0]);
      dereference(write, dereferencet::WRITE);
    }
  }

  internal_deref_items.clear();
  expr2tc deref = dereference2tc(get_empty_type(), call.operands[0]);
  dereference(deref, dereferencet::INTERNAL_HAVOC, !checked);
  for (const auto &item : internal_deref_items)
  {
    if (checked)
      check_read_only_write(item.object, item.guard);
    // Anything else is a constant, such as a string literal, or a function.
    if (!is_symbol2t(item.object) || is_code_type(item.object->type))
      continue;
    expr2tc target_guard = item.guard;
    cur_state->rename(target_guard);
    guard2tc guard = cur_state->guard;
    guard.add(target_guard);
    symex_assign(
      code_assign2tc(item.object, gen_nondet(item.object->type)), false, guard);
  }
}
