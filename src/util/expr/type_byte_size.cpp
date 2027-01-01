#include <algorithm>
#include <cstdlib>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <irep2/irep2_utils.h>
#include <irep2/irep2_type.h>
#include <util/arith/arith_tools.h>
#include <util/config/config.h>
#include <util/lang/c_types.h>
#include <util/irep/expr.h>
#include <util/message/message.h>
#include <util/message/format.h>
#include <util/irep/migrate.h>
#include <util/irep/pad_names.h>
#include <util/irep/std_types.h>
#include <util/expr/type_byte_size.h>
#include <util/symtab/symbol.h>

namespace
{
struct type_sizet
{
  const namespacet *ns;
  /* Set once the walk follows a symbol type through `ns`: a size computed
   * without that is a function of the type alone and can be memoized. */
  bool followed_symbol = false;

  explicit type_sizet(const namespacet *ns) : ns(ns)
  {
  }
  type_sizet(const type_sizet &) = delete;
  type_sizet &operator=(const type_sizet &) = delete;

  BigInt member_offset_bits(const type2tc &type, const irep_idt &member);
  BigInt size_bits(const type2tc &type);
  expr2tc size_bits_expr(const type2tc &type);
  expr2tc pointer_offset_bits(const expr2tc &expr);
  expr2tc pointer_offset_bytes(const expr2tc &expr);
  expr2tc index_offset_bytes(const index2t &index);
  BigInt record_size_bits(const type2tc &type);
  expr2tc record_size_bits_expr(const type2tc &type);
};

/* A dereference sizes the whole pointed-to object on every access, so without
 * this a field access costs time linear in the record's width (#7521). */
thread_local std::unordered_map<type2tc, BigInt, type2_hash> record_sizes;

/* Equal record types are often distinct nodes, and a hit in record_sizes then
 * compares every member: Θ(M) per lookup of an M-member struct. Each entry
 * holds its node, so the address is not reused while the entry exists. */
thread_local std::unordered_map<const type2t *, std::pair<type2tc, BigInt>>
  record_sizes_by_node;

const BigInt *cached_record_size(const type2tc &type)
{
  if (
    auto it = record_sizes_by_node.find(type.get());
    it != record_sizes_by_node.end())
    return &it->second.second;
  auto it = record_sizes.find(type);
  if (it == record_sizes.end())
    return nullptr;
  return &record_sizes_by_node.emplace(type.get(), std::pair{type, it->second})
            .first->second.second;
}

/* The offsets of a struct's members, filled in member order up to the furthest
 * one asked for. Without it a walk over all M members costs Θ(M²). */
struct member_offset_table
{
  std::unordered_map<irep_idt, BigInt, std::hash<irep_idt>> by_name;
  size_t done = 0;
  BigInt next = 0;
};
thread_local std::unordered_map<type2tc, member_offset_table, type2_hash>
  member_offset_tables;
} // namespace

BigInt
type_sizet::member_offset_bits(const type2tc &type, const irep_idt &member)
{
  if (is_complex_type(type))
    return member_offset_bits(struct_layout(type), member);

  // empty union generate an array
  if (!is_struct_type(type))
    return 0;

  member_offset_table &table = member_offset_tables[type];
  if (auto hit = table.by_name.find(member); hit != table.by_name.end())
    return hit->second;

  const bool followed_outer = followed_symbol;
  followed_symbol = false;

  // A repeated name takes the offset of its first occurrence, and the size of
  // the member asked for is never computed.
  const struct_type2t &thetype = to_struct_type(type);
  std::optional<BigInt> result;
  while (table.done < thetype.members.size() && !result)
  {
    const irep_idt &name = thetype.member_names[table.done];
    table.by_name.emplace(name, table.next);
    if (name == member)
      result = table.next;
    else
    {
      table.next += size_bits(thetype.members[table.done]);
      table.done++;
    }
  }
  if (!result)
    result = table.next;

  if (followed_symbol)
    member_offset_tables.erase(type);
  followed_symbol |= followed_outer;
  return *result;
}

BigInt member_offset_bits(
  const type2tc &type,
  const irep_idt &member,
  const namespacet *ns)
{
  return type_sizet(ns).member_offset_bits(type, member);
}

BigInt
member_offset(const type2tc &type, const irep_idt &member, const namespacet *ns)
{
  return member_offset_bits(type, member, ns) / 8;
}

namespace
{
/* Members of either aggregate kind, paired with their names. A union overlays
 * all of its members at offset zero. Unlike irep2_type.h's
 * struct_union_members, these are references rather than copies, which is what
 * a recursive walk wants. */
struct aggregate_memberst
{
  const std::vector<type2tc> &types;
  const std::vector<irep_idt> &names;
  bool overlaid;
};

aggregate_memberst aggregate_members(const type2tc &type)
{
  if (is_union_type(type))
    return {
      to_union_type(type).members, to_union_type(type).member_names, true};
  return {
    to_struct_type(type).members, to_struct_type(type).member_names, false};
}

/* The references above are into the pointee, so a temporary argument would
 * leave them dangling at the end of the full expression. */
aggregate_memberst aggregate_members(type2tc &&) = delete;

/* With any_pointer, a pointer of another pointee type holds the same address
 * as a pointer `target`, so it names the same object (#10889). */
bool names_target(const type2tc &type, const type2tc &target, bool any_pointer)
{
  if (type == target)
    return true;
  return any_pointer && is_pointer_type(type) && is_pointer_type(target);
}

/* A member of no constant size ends the descent, keeping the paths already
 * found: it is the last member, since C11 6.7.2.1p18 puts a flexible array
 * member last and 6.7.2.1p9 bars a variably modified member outright, so no
 * later member is reachable by a constant offset. Continuing instead would
 * attribute this offset to a field that does not sit at it -- dropping paths
 * is the safe direction for a may-points-to set, inventing them is not. */
void collect_paths_at_offset(
  const type2tc &type_in,
  const BigInt &offset,
  const type2tc &target,
  const namespacet &ns,
  bool any_pointer,
  const std::string &prefix,
  std::vector<std::string> &dest)
{
  /* size_bits follows symbol types before measuring, so the inverse must too,
   * or a typedef'd aggregate silently loses its path. */
  const type2tc type = ns.follow(type_in);

  if (offset == 0 && names_target(type, target, any_pointer))
  {
    dest.push_back(prefix);
    return;
  }

  if (is_array_type(type))
  {
    const type2tc &subtype = to_array_type(type).subtype;
    BigInt esize;
    try
    {
      esize = type_byte_size(subtype, &ns);
    }
    catch (const array_type2t::array_size_excp &)
    {
      return;
    }
    if (esize > 0)
      collect_paths_at_offset(
        subtype, offset % esize, target, ns, any_pointer, prefix + "[]", dest);
    return;
  }

  if (!is_struct_type(type) && !is_union_type(type))
    return;

  const aggregate_memberst agg = aggregate_members(type);
  const BigInt offset_bits = offset * 8;
  BigInt start_bits = 0;

  for (size_t i = 0; i < agg.types.size(); i++)
  {
    BigInt size_bits;
    try
    {
      size_bits = type_byte_size_bits(agg.types[i], &ns);
    }
    catch (const array_type2t::array_size_excp &)
    {
      return;
    }

    if (offset_bits >= start_bits && offset_bits < start_bits + size_bits)
      collect_paths_at_offset(
        agg.types[i],
        (offset_bits - start_bits) / 8,
        target,
        ns,
        any_pointer,
        prefix + "." + agg.names[i].as_string(),
        dest);
    if (!agg.overlaid)
      start_bits += size_bits;
  }
}

void collect_paths_of_type(
  const type2tc &type_in,
  const type2tc &target,
  const namespacet &ns,
  const std::string &prefix,
  std::vector<std::string> &dest)
{
  const type2tc type = ns.follow(type_in);

  if (type == target)
  {
    dest.push_back(prefix);
    return;
  }

  if (is_array_type(type))
  {
    collect_paths_of_type(
      to_array_type(type).subtype, target, ns, prefix + "[]", dest);
    return;
  }

  if (!is_struct_type(type) && !is_union_type(type))
    return;

  const aggregate_memberst agg = aggregate_members(type);
  for (size_t i = 0; i < agg.types.size(); i++)
    collect_paths_of_type(
      agg.types[i], target, ns, prefix + "." + agg.names[i].as_string(), dest);
}
} // namespace

std::vector<std::string> member_paths_at_offset(
  const type2tc &type,
  const BigInt &offset,
  const type2tc &target,
  const namespacet &ns,
  bool any_pointer)
{
  std::vector<std::string> paths;
  collect_paths_at_offset(type, offset, target, ns, any_pointer, "", paths);
  return paths;
}

std::vector<std::string> member_paths_of_type(
  const type2tc &type,
  const type2tc &target,
  const namespacet &ns)
{
  std::vector<std::string> paths;
  collect_paths_of_type(type, target, ns, "", paths);
  return paths;
}

BigInt type_byte_size_default(
  const type2tc &type,
  const BigInt &defaultval,
  const namespacet *ns)
{
  try
  {
    return type_byte_size(type, ns);
  }
  catch (const array_type2t::dyn_sized_array_excp &e)
  {
    return defaultval;
  }
}

/// A _BitInt(N) with N not a multiple of the byte width occupies the smallest
/// power-of-two byte count holding N bits (#9351).
static BigInt padded_bv_bits(const BigInt &bits)
{
  if (bits % 8 == 0)
    return bits;
  BigInt bytes = 1;
  while (bits > bytes * 8)
    bytes *= 2;
  return bytes * 8;
}

static BigInt array_element_bits(const type2tc &sub, const BigInt &bits)
{
  return is_bv_type(sub) ? padded_bv_bits(bits) : bits;
}

BigInt type_sizet::size_bits(const type2tc &type)
{
  switch (type->type_id)
  {
  // This is a gcc extension.
  // https://gcc.gnu.org/onlinedocs/gcc-4.8.0/gcc/Pointer-Arith.html
  case type2t::empty_id:
    return 1;

  case type2t::code_id:
    return 0;

  case type2t::symbol_id:
    if (ns)
    {
      followed_symbol = true;
      return size_bits(ns->follow(type));
    }
    log_error("Symbolic type id in size_typet::size_bits\n{}", *type);
    abort();

  case type2t::cpp_name_id:
    if (ns)
    {
      followed_symbol = true;
      return size_bits(ns->follow(type));
    }
    log_error("Symbolic C++ type id in size_typet::size_bits\n{}", *type);
    abort();

  case type2t::bool_id:
  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
  case type2t::fixedbv_id:
  case type2t::floatbv_id:
  case type2t::complex_id:
  case type2t::pointer_id:
    return type->get_width();

  case type2t::vector_id:
  case type2t::array_id:
  {
    // Attempt to compute constant array offset. If we can't, we can't
    // reasonably return anything anyway, so throw.
    if (array_or_vector_size_is_infinite(type))
      throw array_type2t::inf_sized_array_excp();

    expr2tc arrsize = array_or_vector_size(type);
    simplify(arrsize);
    if (!is_constant_int2t(arrsize))
      throw array_type2t::dyn_sized_array_excp(arrsize);

    const type2tc &subtype = array_or_vector_subtype(type);
    BigInt subsize = array_element_bits(subtype, size_bits(subtype));
    const constant_int2t &arrsize_int = to_constant_int2t(arrsize);
    return subsize * arrsize_int.value;
  }

  case type2t::struct_id:
  case type2t::union_id:
    return record_size_bits(type);

  default:
    log_error("Unrecognised type in size_typet::size_bits:\n{}", *type);
    abort();
  }
}

BigInt type_sizet::record_size_bits(const type2tc &type)
{
  if (const BigInt *size = cached_record_size(type))
    return *size;

  const bool followed_outer = followed_symbol;
  followed_symbol = false;

  BigInt size = 0;
  if (is_struct_type(type))
  {
    // Sum the sizes of all members. Inter-member and trailing padding
    // (for word-boundary and array-of-struct alignment; see C89 6.3.3.4) is
    // inserted by the frontend as explicit padding members, so summing
    // member sizes already accounts for it.
    for (auto const &it : to_struct_type(type).members)
      size += size_bits(it);
  }
  else
  {
    // Very simple: the largest field size, rounded up to a word boundary for
    // array allocation alignment.
    for (auto const &it : to_union_type(type).members)
      size = std::max(size, size_bits(it));
  }

  if (!followed_symbol)
    record_sizes.emplace(type, size);
  followed_symbol |= followed_outer;
  return size;
}

bool is_flat_integer_struct(const type2tc &type, const namespacet &ns)
{
  const type2tc followed = ns.follow(type);
  if (!is_struct_type(followed))
    return false;

  const std::vector<type2tc> &members = to_struct_type(followed).members;
  if (members.empty())
    return false;

  return std::all_of(members.begin(), members.end(), [&ns](const type2tc &m) {
    const type2tc member = ns.follow(m);
    if (is_pointer_type(member))
      return true;
    return (is_signedbv_type(member) || is_unsignedbv_type(member)) &&
           member->get_width() % config.ansi_c.char_width == 0;
  });
}

BigInt type_byte_size_bits(const type2tc &type, const namespacet *ns)
{
  return type_sizet(ns).size_bits(type);
}

BigInt type_byte_size(const type2tc &type, const namespacet *ns)
{
  BigInt bits = type_byte_size_bits(type, ns);
  if (is_bv_type(type))
    bits = padded_bv_bits(bits);

  return (bits + 7) / 8;
}

static expr2tc bitsize(BigInt n)
{
  return constant_int2tc(bitsize_type2(), std::move(n));
}

expr2tc type_sizet::size_bits_expr(const type2tc &type)
{
  /* The structure of this function is the same as that of
   * size_bits(). We don't call that and just handle the exception
   * though, since that would mean we'd unnecessarily recurse multiple times
   * into the type. */

  switch (type->type_id)
  {
  // This is a gcc extension.
  // https://gcc.gnu.org/onlinedocs/gcc-4.8.0/gcc/Pointer-Arith.html
  case type2t::empty_id:
    return bitsize(1);

  case type2t::code_id:
    return bitsize(0);

  case type2t::symbol_id:
    if (ns)
    {
      followed_symbol = true;
      return size_bits_expr(ns->follow(type));
    }
    log_error("Symbolic type id in type_size_t::size_bits_expr\n{}", *type);
    abort();

  case type2t::cpp_name_id:
    if (ns)
    {
      followed_symbol = true;
      return size_bits_expr(ns->follow(type));
    }
    log_error("Symbolic C++ type id in type_size_t::size_bits_expr\n{}", *type);
    abort();

  case type2t::bool_id:
  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
  case type2t::fixedbv_id:
  case type2t::floatbv_id:
  case type2t::complex_id:
  case type2t::pointer_id:
    return bitsize(type->get_width());

  case type2t::array_id:
  case type2t::vector_id:
  {
    if (array_or_vector_size_is_infinite(type))
      throw array_type2t::inf_sized_array_excp();

    expr2tc arrsize = array_or_vector_size(type);
    simplify(arrsize);

    const type2tc &subtype = array_or_vector_subtype(type);
    expr2tc subsize = size_bits_expr(subtype);
    simplify(subsize);
    if (is_constant_int2t(subsize))
      subsize =
        bitsize(array_element_bits(subtype, to_constant_int2t(subsize).value));

    if (is_constant_int2t(arrsize) && is_constant_int2t(subsize))
      return bitsize(
        to_constant_int2t(subsize).value * to_constant_int2t(arrsize).value);

    type2tc t = bitsize_type2();
    if (arrsize->type != t)
      arrsize = typecast2tc(t, arrsize);
    return mul2tc(t, subsize, arrsize);
  }

  case type2t::struct_id:
  case type2t::union_id:
  {
    if (const BigInt *size = cached_record_size(type))
      return bitsize(*size);

    const bool followed_outer = followed_symbol;
    followed_symbol = false;
    expr2tc size = record_size_bits_expr(type);
    if (!followed_symbol && is_constant_int2t(size))
      record_sizes.emplace(type, to_constant_int2t(size).value);
    followed_symbol |= followed_outer;
    return size;
  }

  default:
    log_error("Unrecognised type in type_size_t::size_bits_expr:\n{}", *type);
    abort();
  }
}

expr2tc type_sizet::record_size_bits_expr(const type2tc &type)
{
  type2tc t = bitsize_type2();
  if (is_struct_type(type))
  {
    // Sum the sizes of all members. Inter-member and trailing padding
    // (for word-boundary and array-of-struct alignment; see C89 6.3.3.4) is
    // inserted by the frontend as explicit padding members, so summing
    // member sizes already accounts for it.
    BigInt acc_cnst = 0;
    expr2tc acc_dyn;
    for (const type2tc &member : to_struct_type(type).members)
    {
      expr2tc s = size_bits_expr(member);
      if (is_constant_int2t(s))
        acc_cnst += to_constant_int2t(s).value;
      else if (acc_dyn)
        acc_dyn = add2tc(t, acc_dyn, s);
      else
        acc_dyn = s;
    }

    if (!acc_dyn)
      return bitsize(acc_cnst);

    if (acc_cnst == 0)
      return acc_dyn;

    return add2tc(t, bitsize(acc_cnst), acc_dyn);
  }

  // Very simple: the largest field size, rounded up to a word boundary for
  // array allocation alignment.
  BigInt max_cnst = 0;
  expr2tc max_dyn;
  for (const type2tc &elem : to_union_type(type).members)
  {
    expr2tc s = size_bits_expr(elem);
    if (is_constant_int2t(s))
      max_cnst = std::max(max_cnst, to_constant_int2t(s).value);
    else if (max_dyn)
      max_dyn = if2tc(t, greaterthan2tc(max_dyn, s), max_dyn, s);
    else
      max_dyn = s;
  }

  if (!max_dyn)
    return bitsize(max_cnst);

  if (max_cnst == 0)
    return max_dyn;

  expr2tc c = bitsize(max_cnst);
  return if2tc(t, greaterthan2tc(max_dyn, c), max_dyn, c);
}

expr2tc type_byte_size_bits_expr(const type2tc &type, const namespacet *ns)
{
  return type_sizet(ns).size_bits_expr(type);
}

expr2tc type_byte_size_expr(const type2tc &type, const namespacet *ns)
{
  expr2tc n = type_byte_size_bits_expr(type, ns);
  type2tc t = size_type2();
  if (is_constant_int2t(n))
    return gen_long(t, (to_constant_int2t(n).value + 7) / 8);
  type2tc s = bitsize_type2();
  return typecast2tc(t, div2tc(s, add2tc(s, n, bitsize(7)), bitsize(8)));
}

expr2tc type_sizet::pointer_offset_bits(const expr2tc &expr)
{
  if (is_symbol2t(expr))
    return bitsize(0);

  if (is_index2t(expr))
  {
    const index2t &index = to_index2t(expr);

    expr2tc sub_size;
    /* A vector indexes like an array and its lanes sit at the same offsets,
     * so the element size is read the same way (#7907). */
    if (is_array_or_vector_type(index.source_value))
      sub_size =
        size_bits_expr(array_or_vector_subtype(index.source_value->type));
    else
      throw std::runtime_error(
        "Unexpected index type in computer_pointer_offset");

    /* Expression needs to be of the bitwidth capable of addressing bits in the
     * standard address space. */
    expr2tc result;
    type2tc t = bitsize_type2();
    if (is_constant_int2t(sub_size) && is_constant_int2t(index.index))
    {
      const constant_int2t &index_val = to_constant_int2t(index.index);
      const constant_int2t &ss_val = to_constant_int2t(sub_size);
      result = bitsize(ss_val.value * index_val.value);
    }
    else
    {
      /* Non constant, create multiply. */
      expr2tc the_index = index.index;
      if (sub_size->type != t)
        sub_size = typecast2tc(t, sub_size);
      if (the_index->type != t)
        the_index = typecast2tc(t, the_index);

      result = mul2tc(t, sub_size, the_index);
    }

    // Also accumulate any pointer offset in the source object.
    result = add2tc(t, result, pointer_offset_bits(index.source_value));

    return result;
  }

  if (is_member2t(expr))
  {
    const member2t &memb = to_member2t(expr);

    BigInt result = member_offset_bits(memb.source_value->type, memb.member);

    // Also accumulate any pointer offset in the source object.
    expr2tc res_expr = bitsize(result);
    res_expr =
      add2tc(res_expr->type, res_expr, pointer_offset_bits(memb.source_value));

    return res_expr;
  }

  if (is_constant_expr(expr))
  {
    // This is a constant struct, array, union, string, etc. There's nothing
    // at a lower level; the offset is zero.
    return bitsize(0);
  }

  if (is_typecast2t(expr))
  {
    // Blast straight through.
    return pointer_offset_bits(to_typecast2t(expr).from);
  }

  if (is_dynamic_object2t(expr))
  {
    // This is a dynamic object represented something allocated; from the static
    // pointer analysis. Assume that this is the bottom of the expression.
    return bitsize(0);
  }

  if (is_dereference2t(expr))
  {
    // This is a dereference at the base of a set of index/members. Here, we
    // can in theory end up evaluating across a large set of object types. So
    // there's no point continuing further or attempting to dereference, leave
    // it up to the caller to handle that.
    return bitsize(0);
  }

  log_error("compute_pointer_offset, unexpected irep:\n{}", expr->pretty());
  abort();
}

expr2tc compute_pointer_offset_bits(const expr2tc &expr, const namespacet *ns)
{
  return type_sizet(ns).pointer_offset_bits(expr);
}

/* As pointer_offset_bits(), but in bytes at the width of size_t; nil when a
 * step is not a constant whole number of bytes (a bit-field, a sub-byte or
 * variable-sized element). The same sum computed in bits and divided by 8 is
 * equal modulo 2^width, but costs a wider multiplier and a divider (#9226). */
expr2tc type_sizet::pointer_offset_bytes(const expr2tc &expr)
{
  const type2tc t = size_type2();

  if (is_index2t(expr))
    return index_offset_bytes(to_index2t(expr));

  if (is_member2t(expr))
  {
    const member2t &memb = to_member2t(expr);
    BigInt bits = member_offset_bits(memb.source_value->type, memb.member);
    if (bits % 8 != 0)
      return expr2tc();

    const expr2tc base = pointer_offset_bytes(memb.source_value);
    if (is_nil_expr(base))
      return base;
    return add2tc(t, constant_int2tc(t, bits / 8), base);
  }

  if (is_typecast2t(expr))
    return pointer_offset_bytes(to_typecast2t(expr).from);

  if (
    is_symbol2t(expr) || is_constant_expr(expr) || is_dynamic_object2t(expr) ||
    is_dereference2t(expr))
    return gen_zero(t);

  return expr2tc();
}

expr2tc type_sizet::index_offset_bytes(const index2t &index)
{
  if (!is_array_or_vector_type(index.source_value))
    return expr2tc();

  const expr2tc elem_bits =
    size_bits_expr(array_or_vector_subtype(index.source_value->type));
  if (
    !is_constant_int2t(elem_bits) ||
    to_constant_int2t(elem_bits).value % 8 != 0)
    return expr2tc();

  const expr2tc base = pointer_offset_bytes(index.source_value);
  if (is_nil_expr(base))
    return base;

  const type2tc t = size_type2();
  const expr2tc elem =
    constant_int2tc(t, to_constant_int2t(elem_bits).value / 8);
  const expr2tc idx =
    index.index->type == t ? index.index : typecast2tc(t, index.index);
  return add2tc(t, mul2tc(t, elem, idx), base);
}

static bool has_symbolic_index(const expr2tc &expr)
{
  if (is_index2t(expr))
    return !is_constant_int2t(to_index2t(expr).index) ||
           has_symbolic_index(to_index2t(expr).source_value);
  if (is_member2t(expr))
    return has_symbolic_index(to_member2t(expr).source_value);
  if (is_typecast2t(expr))
    return has_symbolic_index(to_typecast2t(expr).from);
  return false;
}

expr2tc compute_pointer_offset(const expr2tc &expr, const namespacet *ns)
{
  /* Only an offset with a symbolic index takes the byte form: moving
   * constant offsets too made Z3 12x slower on realloc14 and github_9375. */
  if (has_symbolic_index(expr))
    if (
      expr2tc bytes = type_sizet(ns).pointer_offset_bytes(expr);
      !is_nil_expr(bytes))
      return bytes;

  expr2tc bits = compute_pointer_offset_bits(expr, ns);
  expr2tc bytes = div2tc(bits->type, bits, bitsize(8));
  return typecast2tc(size_type2(), bytes);
}

const expr2tc &get_base_object(const expr2tc &expr)
{
  if (is_index2t(expr))
    return get_base_object(to_index2t(expr).source_value);

  if (is_member2t(expr))
    return get_base_object(to_member2t(expr).source_value);

  if (is_typecast2t(expr))
    return get_base_object(to_typecast2t(expr).from);

  if (is_address_of2t(expr))
    return get_base_object(to_address_of2t(expr).ptr_obj);

  if (is_dereference2t(expr))
    return get_base_object(to_dereference2t(expr).value);

  return expr;
}

std::size_t ext_int_representation_bytes(const typet &type)
{
  // We represent an ExtInt with the smallest integer type that can hold it
  // TODO: This should be limited to a maximum of 8 bytes, but pointer analysis
  // currently expects the fields to be aligned to the least power of 2 greater
  // than the width in bytes
  const std::size_t bits = string2integer(type.width().as_string()).to_uint64();

  std::size_t result;
  for (result = 1; bits > result * config.ansi_c.char_width; result *= 2)
    ;

  return result;
}

/// An array, or a _Complex T, which is laid out as T[2] (C17 6.2.5p13).
static bool aligns_as_subtype(const typet &type)
{
  return type.id() == typet::t_array || type.id() == typet::t_complex;
}

/// An 8-byte or wider scalar takes the target's ABI alignment when the C
/// frontend recorded one, which may be below its size (i386, #8694).
static BigInt scalar_alignment(const type2tc &type)
{
  const configt::ansi_ct &c = config.ansi_c;
  const BigInt natural = type_byte_size(type);
  const unsigned width = type->get_width();
  unsigned abi = 0;
  if (is_floatbv_type(type))
    abi = width == c.double_width        ? c.double_align
          : width == c.long_double_width ? c.long_double_align
                                         : 0;
  else if (is_bv_type(type) && width == c.long_long_int_width)
    abi = c.long_long_align;
  return abi != 0 && abi < natural ? BigInt(abi) : natural;
}

/// A _BitInt aligns like the smallest integer holding it, capped by the
/// target (#8692).
static BigInt bitint_alignment(const typet &type)
{
  const std::size_t natural = ext_int_representation_bytes(type);
  const unsigned cap = config.ansi_c.bitint_max_align;
  return cap != 0 && cap < natural ? BigInt(cap) : BigInt(natural);
}

BigInt access_alignment(const BigInt &bytes)
{
  const configt::ansi_ct &c = config.ansi_c;
  const unsigned abi = std::max(c.long_long_align, c.double_align);
  return bytes == 8 && abi != 0 && abi < 8 ? BigInt(abi) : bytes;
}

bool raises_record_alignment(const struct_union_typet::componentt &c)
{
  // Padding members carry no alignment demand of their own.
  return !c.get_is_padding() && (!c.get_is_unnamed_bitfield() ||
                                 config.ansi_c.unnamed_bitfield_aligns);
}

// The max over members (should really be the smallest common denominator).
static BigInt
max_member_alignment(const struct_union_typet &type, const namespacet &ns)
{
  BigInt result = 1;
  for (const auto &c : type.components())
    if (raises_record_alignment(c))
      result = std::max(result, alignment(c.type(), ns));
  return result;
}

BigInt alignment(const typet &type, const namespacet &ns)
{
  // we need to consider a number of different cases:
  // - alignment specified in the source, which will be recorded in
  // "alignment"; it holds for a "packed" type too, whose members alone are
  // packed
  // - natural alignment, when neither "alignment" nor "packed"
  // are set
  // - dense packing with only "packed" set.

  // is the alignment given?
  const exprt &given_alignment =
    static_cast<const exprt &>(type.find("alignment"));

  BigInt a_int = 0;

  // we trust it blindly, no matter how nonsensical
  // The constant's value, not its `#cformat` text; see padding.cpp for why.
  if (given_alignment.is_not_nil())
    to_integer(given_alignment, a_int);

  if (a_int > 0)
    return a_int;
  if (type.get_bool("packed"))
    return 1;

  // compute default
  BigInt result = 0;

  if (aligns_as_subtype(type))
    result = alignment(type.subtype(), ns);
  else if (type.id() == typet::t_struct || type.id() == typet::t_union)
    result = max_member_alignment(to_struct_union_type(type), ns);
  else if (type.get_bool("#bitfield"))
  {
    // we align these according to the 'underlying type'
    result = alignment(type.subtype(), ns);
  }
  else if (type.get_bool("#extint"))
    result = bitint_alignment(type);
  else if (
    type.id() == typet::t_unsignedbv || type.id() == typet::t_signedbv ||
    type.id() == typet::t_fixedbv || type.id() == typet::t_floatbv ||
    type.id() == typet::t_bool || type.id() == typet::t_pointer)
    result = scalar_alignment(migrate_type(type));
  else if (type.id() == typet::t_symbol)
    result = alignment(ns.follow(type), ns);
  else
    result = 1;

  return result;
}

/// raises_record_alignment() for an IREP2 member, which has only its name to
/// tell: an integer field without one is an unnamed bit-field. A lambda's
/// capture is not, but its record has an explicit alignment.
static bool raises_record_alignment(const type2tc &type, const irep_idt &name)
{
  const std::string &n = name.as_string();
  return !is_padding_name(n) &&
         (config.ansi_c.unnamed_bitfield_aligns || !is_bv_type(type) ||
          !has_prefix(n, anon_field_prefix));
}

/// The alignment of a struct or union: its explicit one, which `packed` keeps,
/// or the largest of its members'.
template <class record_type2t>
static BigInt record_alignment(const record_type2t &type, const namespacet &ns)
{
  if (type.alignment > 0)
    return type.alignment;

  BigInt result = 1;
  if (!type.packed)
    for (std::size_t i = 0; i < type.members.size(); i++)
      if (raises_record_alignment(type.members[i], type.member_names[i]))
        result = std::max(result, alignment(type.members[i], ns));
  return result;
}

BigInt alignment(const type2tc &type, const namespacet &ns)
{
  switch (type->type_id)
  {
  case type2t::array_id:
    return alignment(to_array_type(type).subtype, ns);
  case type2t::complex_id:
    return alignment(to_complex_type(type).subtype, ns);
  case type2t::struct_id:
    return record_alignment(to_struct_type(type), ns);
  case type2t::union_id:
    return record_alignment(to_union_type(type), ns);
  case type2t::symbol_id:
    return alignment(ns.follow(type), ns);
  case type2t::bool_id:
  case type2t::unsignedbv_id:
  case type2t::signedbv_id:
  case type2t::fixedbv_id:
  case type2t::floatbv_id:
  case type2t::pointer_id:
    return scalar_alignment(type);
  default:
    return 1;
  }
}

/* Whether a type opts out of alignment entirely: `packed` and `#pragma
 * pack(n)` both leave members at offsets their own types do not require, and
 * the dereference check honours that (dereferencet::is_aligned_member). The
 * recursion mirrors alignment()'s: ns.follow() resolves symbol types only, so
 * an array of packed structs has to be reached through its subtype. A type
 * marked `#exact_alignment` promises alignment() only: Rust aligns a [u8; 16]
 * to 1, where a C ABI may align it to its size (#13032). */
static bool declines_alignment(const typet &type, const namespacet &ns)
{
  const typet &t = ns.follow(type);

  if (t.get_bool("#exact_alignment"))
    return true;

  if (t.is_array())
    return declines_alignment(t.subtype(), ns);

  return t.get_bool("packed") || !t.get_string("max_field_alignment").empty();
}

static bool declines_alignment(const type2tc &type, const namespacet &ns)
{
  const type2tc t = ns.follow(type);

  if (is_array_type(t))
    return declines_alignment(to_array_type(t).subtype, ns);
  if (is_struct_type(t))
    return to_struct_type(t).packed ||
           to_struct_type(t).max_field_alignment != 0;
  return is_union_type(t) &&
         (to_union_type(t).packed || to_union_type(t).max_field_alignment != 0);
}

/* The largest power-of-two alignment an access to an object of this size can
 * demand, capped at the ABI's fundamental alignment. A symbolic size (VLA,
 * dynamic object) admits any access the type allows, so assume the cap. */
static BigInt base_alignment_bump(const expr2tc &size)
{
  const BigInt cap(config.ansi_c.max_alignment());

  if (!is_constant_int2t(size))
    return cap;

  const BigInt &bytes = to_constant_int2t(size).value;
  BigInt a = 1;
  while (a * 2 <= bytes && a < cap)
    a *= 2;
  return a;
}

bool is_power_of_two(const BigInt &v)
{
  if (v <= 0)
    return false;

  BigInt p = 1;
  while (p < v)
    p *= 2;
  return p == v;
}

template <class T>
static BigInt
base_alignment(const T &type, const expr2tc &size, const namespacet &ns)
{
  const BigInt a = alignment(type, ns);
  return declines_alignment(type, ns) ? a
                                      : std::max(a, base_alignment_bump(size));
}

#ifndef NDEBUG
/// Whether migrate_type() drops something alignment() reads from `type`: an
/// alignment set on anything but a record, or what tells a _BitInt and a
/// bit-field from a plain integer.
static bool migration_loses_alignment(const typet &type, const namespacet &ns)
{
  const typet &t = ns.follow(type);
  const auto is_record = [](const typet &t) {
    return t.id() == typet::t_struct || t.id() == typet::t_union;
  };

  if (
    type.get_bool("#exact_alignment") || t.get_bool("#extint") ||
    t.get_bool("#bitfield") ||
    (type.find("alignment").is_not_nil() && !is_record(type)))
    return true;
  if (aligns_as_subtype(t))
    return migration_loses_alignment(t.subtype(), ns);
  if (!is_record(t) || t.get_bool("packed") || t.find("alignment").is_not_nil())
    return false;

  const auto &members = to_struct_union_type(t).components();
  return std::any_of(members.begin(), members.end(), [&ns](const auto &c) {
    return has_prefix(c.get_name().as_string(), anon_field_prefix) ||
           migration_loses_alignment(c.type(), ns);
  });
}

static bool irep2_alignment_agrees(
  const typet &type,
  const expr2tc &size,
  const namespacet &ns)
{
  // Check a type once: migrate_type() returns a new node on each call, and the
  // cache of migrate_type_back() keeps every one, gigabytes for a wide struct.
  static thread_local std::unordered_set<typet, irep_full_hash, irep_full_eq>
    checked;
  const typet &followed = ns.follow(type);
  if (checked.count(followed) || migration_loses_alignment(type, ns))
    return true;

  const type2tc type2 = migrate_type(type);
  const bool agrees =
    alignment(type2, ns) == alignment(migrate_type_back(type2), ns) &&
    base_alignment(type2, size, ns) == base_alignment(type, size, ns);
  if (agrees)
    checked.insert(followed);
  return agrees;
}
#endif

BigInt object_base_alignment(
  const symbolt &object,
  const expr2tc &size,
  const namespacet &ns)
{
  const typet &type = object.get_type();
  assert(irep2_alignment_agrees(type, size, ns));
  return base_alignment(type, size, ns);
}

BigInt object_base_alignment(
  const type2tc &type,
  const expr2tc &size,
  const namespacet &ns)
{
  return base_alignment(type, size, ns);
}

void raise_to_allocated_alignment(
  typet &type,
  const type2tc &type2,
  const namespacet &ns)
{
  if (!declines_alignment(type, ns))
    return;

  const BigInt a = base_alignment_bump(type_byte_size_expr(type2, &ns));
  if (alignment(type, ns) < a)
    type.set("alignment", constant_exprt(a, size_type()));
}
