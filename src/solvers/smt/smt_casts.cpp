#include <solvers/smt/smt_solver.h>
#include <solvers/smt/fp/ir_ieee_conv.h>
#include <sstream>
#include <util/expr/base_type.h>
#include <util/expr/expr_util.h>
#include <util/expr/type_byte_size.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>
#include <util/message/format.h>

smt_astt smt_solver_baset::convert_typecast_to_bool(const typecast2t &cast)
{
  expr2tc neq = notequal2tc(cast.from, gen_zero(cast.from->type));
  return convert_ast(neq);
}

smt_astt
smt_solver_baset::convert_typecast_to_fixedbv_nonint(const expr2tc &expr)
{
  const typecast2t &cast = to_typecast2t(expr);

  if (is_pointer_type(cast.from))
  {
    log_error("Converting pointer to a float is unsupported");
    abort();
  }

  if (is_bv_type(cast.from))
    return convert_typecast_to_fixedbv_nonint_from_bv(expr);
  if (is_bool_type(cast.from))
    return convert_typecast_to_fixedbv_nonint_from_bool(expr);
  else if (is_fixedbv_type(cast.from))
    return convert_typecast_to_fixedbv_nonint_from_fixedbv(expr);

  log_error("unexpected typecast to fixedbv");
  abort();
}

smt_astt smt_solver_baset::convert_typecast_to_fixedbv_nonint_from_bv(
  const expr2tc &expr)
{
  const typecast2t &cast = to_typecast2t(expr);
  const fixedbv_type2t &fbvt = to_fixedbv_type(cast.type);
  unsigned to_fraction_bits = fbvt.width - fbvt.integer_bits;
  unsigned to_integer_bits = fbvt.integer_bits;
  assert(is_bv_type(cast.from));

  smt_astt a = convert_ast(cast.from);

  unsigned from_width = cast.from->type->get_width();

  smt_astt frontpart;
  if (from_width == to_integer_bits)
  {
    // Just concat fraction ozeros at the bottom
    frontpart = a;
  }
  else if (from_width > to_integer_bits)
  {
    frontpart = mk_extract(a, to_integer_bits - 1, 0);
  }
  else
  {
    assert(from_width < to_integer_bits);
    if (is_signedbv_type(cast.from))
      frontpart = mk_sign_ext(a, to_integer_bits - from_width);
    else
      frontpart = mk_zero_ext(a, to_integer_bits - from_width);
  }

  // Make all zeros fraction bits
  smt_astt zero_fracbits = mk_smt_bv(BigInt(0), to_fraction_bits);
  return mk_concat(frontpart, zero_fracbits);
}

smt_astt smt_solver_baset::convert_typecast_to_fixedbv_nonint_from_bool(
  const expr2tc &expr)
{
  const typecast2t &cast = to_typecast2t(expr);
  const fixedbv_type2t &fbvt = to_fixedbv_type(cast.type);
  unsigned to_integer_bits = fbvt.integer_bits;
  assert(is_bool_type(cast.from));

  smt_astt a = convert_ast(cast.from);

  smt_astt zero = mk_smt_bv(BigInt(0), to_integer_bits);
  smt_astt one = mk_smt_bv(BigInt(1), to_integer_bits);
  smt_astt switched = mk_ite(a, one, zero);

  smt_astt zero_fracbits = mk_smt_bv(BigInt(0), fbvt.width - to_integer_bits);
  return mk_concat(switched, zero_fracbits);
}

smt_astt smt_solver_baset::convert_typecast_to_fixedbv_nonint_from_fixedbv(
  const expr2tc &expr)
{
  const typecast2t &cast = to_typecast2t(expr);
  assert(is_fixedbv_type(cast.from));
  const fixedbv_type2t &fbvt = to_fixedbv_type(cast.type);
  const fixedbv_type2t &from_fbvt = to_fixedbv_type(cast.from->type);
  unsigned to_fraction_bits = fbvt.width - fbvt.integer_bits;
  unsigned to_integer_bits = fbvt.integer_bits;
  unsigned from_fraction_bits = from_fbvt.width - from_fbvt.integer_bits;
  unsigned from_integer_bits = from_fbvt.integer_bits;
  smt_astt magnitude;
  smt_astt fraction;
  smt_astt a = convert_ast(cast.from);

  // FIXME: conversion here for to_int_bits > from_int_bits is factually
  // broken, run 01_cbmc_Fixedbv8 with --no-simplify

  // The plan here is to extract the magnitude and fraction from the source
  // fbv, extend or truncate them appropriately, then concatenate them.

  // Start with the magnitude
  if (to_integer_bits <= from_integer_bits)
  {
    magnitude = mk_extract(
      a, (from_fraction_bits + to_integer_bits - 1), from_fraction_bits);
  }
  else
  {
    assert(to_integer_bits > from_integer_bits);
    unsigned from_width = from_fbvt.width;
    smt_astt ext = mk_extract(a, from_width - 1, from_fraction_bits);

    unsigned int additional_bits = to_integer_bits - from_integer_bits;
    magnitude = mk_sign_ext(ext, additional_bits);
  }

  // Followed by the fraction part
  if (to_fraction_bits <= from_fraction_bits)
  {
    fraction = mk_extract(
      a, from_fraction_bits - 1, from_fraction_bits - to_fraction_bits);
  }
  else
  {
    assert(to_fraction_bits > from_fraction_bits);

    // Increase the size of the fraction by adding zeros on the end. This is
    // not a zero extension because they're at the end, not the start
    smt_astt src_fraction = mk_extract(a, from_fraction_bits - 1, 0);
    smt_astt zeros =
      mk_smt_bv(BigInt(0), to_fraction_bits - from_fraction_bits);

    fraction = mk_concat(src_fraction, zeros);
  }

  // Finally, concatenate the adjusted magnitude / fraction
  return mk_concat(magnitude, fraction);
}

smt_astt smt_solver_baset::convert_typecast_to_fpbv(const typecast2t &cast)
{
  // Convert each type
  if (is_bool_type(cast.from))
  {
    // For bools, there is no direct conversion, so the cast is
    // transformed into fpa = b ? 1 : 0;
    return mk_ite(
      convert_ast(cast.from),
      convert_ast(gen_one(cast.type)),
      convert_ast(gen_zero(cast.type)));
  }

  if (is_unsignedbv_type(cast.from))
    return fp_api->mk_smt_typecast_ubv_to_fpbv(
      convert_ast(cast.from),
      convert_sort(cast.type),
      convert_rounding_mode(cast.rounding_mode));

  if (is_signedbv_type(cast.from))
    return fp_api->mk_smt_typecast_sbv_to_fpbv(
      convert_ast(cast.from),
      convert_sort(cast.type),
      convert_rounding_mode(cast.rounding_mode));

  if (is_floatbv_type(cast.from))
    return fp_api->mk_smt_typecast_from_fpbv_to_fpbv(
      convert_ast(cast.from),
      convert_sort(cast.type),
      convert_rounding_mode(cast.rounding_mode));

  log_error("Unexpected type in typecast to fpbv");
  abort();
}

smt_astt smt_solver_baset::convert_typecast_from_fpbv(const typecast2t &cast)
{
  if (is_unsignedbv_type(cast.type))
    return fp_api->mk_smt_typecast_from_fpbv_to_ubv(
      convert_ast(cast.from), cast.type->get_width());

  if (is_signedbv_type(cast.type))
    return fp_api->mk_smt_typecast_from_fpbv_to_sbv(
      convert_ast(cast.from), cast.type->get_width());

  if (is_floatbv_type(cast.type))
    return fp_api->mk_smt_typecast_from_fpbv_to_fpbv(
      convert_ast(cast.from),
      convert_sort(cast.type),
      convert_rounding_mode(cast.rounding_mode));

  log_error("Unexpected type in typecast from fpbv");
  abort();
}

smt_astt smt_solver_baset::convert_typecast_to_ints(const typecast2t &cast)
{
  if (int_encoding)
    return convert_typecast_to_ints_intmode(cast);

  if (is_signedbv_type(cast.from) || is_fixedbv_type(cast.from))
    return convert_typecast_to_ints_from_fbv_sint(cast);

  if (is_unsignedbv_type(cast.from))
    return convert_typecast_to_ints_from_unsigned(cast);

  if (is_floatbv_type(cast.from))
    return convert_typecast_from_fpbv(cast);

  if (is_bool_type(cast.from))
    return convert_typecast_to_ints_from_bool(cast);

  log_error("Unexpected type in int/ptr typecast");
  abort();
}

smt_astt
smt_solver_baset::convert_typecast_to_ints_intmode(const typecast2t &cast)
{
  assert(int_encoding);
  // Integer-mode conversion of integers. Immediately, we don't care about
  // bit widths, to the extent that any fixedbv <=> fixedbv conversion can
  // remain a real, and any {un,}signedbv <=> {un,}signedbv conversion can
  // remain an int. The only thing we actually need to care about is the
  // conversion between ints and reals.

  if (is_fixedbv_type(cast.type) && is_fixedbv_type(cast.from))
    return convert_ast(cast.from);

  if (is_bv_type(cast.type) && is_bv_type(cast.from))
  {
    // NB: this means negative numbers assigned to unsigned ints remain
    // negative. This IMO is one of the inaccuracies accepted by the use of
    // ir mode.
    smt_astt value = convert_ast(cast.from);
    const unsigned width = cast.type->get_width();

    // wrap_narrow_int() reduces it.
    if (ir_ieee_api->has_ranged_values(cast.type))
      return value;

    // signed char to unsigned char is the value modulo 256. Without this a
    // negative byte stays negative and the Python string models never see a
    // byte >= 0x80. Other widths keep the mathematical value: pointer offsets
    // (#10537) and bit-field reads (#11014) rely on it.
    if (cast.from->type == get_int8_type() && cast.type == get_uint8_type())
      return mk_ite(
        mk_lt(value, mk_smt_int(BigInt(0))),
        mk_add(value, mk_smt_int(BigInt::power2(width))),
        value);

    if (
      !is_concat2t(cast.from) || !is_unsignedbv_type(cast.from) ||
      !is_signedbv_type(cast.type) || cast.from->type->get_width() != width)
      return value;

    // Bytes joined into an unsigned value read back as a signed one, so a
    // value above the signed maximum is negative (#9531). Other casts keep
    // their value: the extra branch slows every --ir solve that has one.
    const BigInt modulus = BigInt::power2(width);
    const BigInt half = BigInt::power2(width - 1);
    return mk_ite(
      mk_ge(value, mk_smt_int(half)),
      mk_sub(value, mk_smt_int(modulus)),
      value);
  }

  smt_astt a = convert_ast(cast.from);

  // Handle conversions from booleans
  if (is_bool_type(cast.from))
  {
    smt_astt zero;
    smt_astt one;
    if (is_bv_type(cast.type))
    {
      zero = mk_smt_int(BigInt(0));
      one = mk_smt_int(BigInt(1));
    }
    else
    {
      zero = mk_smt_real("0");
      one = mk_smt_real("1");
    }

    return mk_ite(a, one, zero);
  }

  // Otherwise, we're looking at a cast between reals and int sorts.
  if (is_fixedbv_type(cast.type))
  {
    assert(is_bv_type(cast.from));
    return mk_int2real(a);
  }

  assert(is_bv_type(cast.type));
  assert(is_fixedbv_type(cast.from));
  return round_real_to_int(a);
}

smt_astt
smt_solver_baset::convert_typecast_to_ints_from_fbv_sint(const typecast2t &cast)
{
  assert(!int_encoding);
  unsigned to_width = cast.type->get_width();
  smt_astt a = convert_ast(cast.from);

  unsigned from_width = cast.from->type->get_width();

  if (is_fixedbv_type(cast.from) && is_bv_type(cast.type))
  {
    /* Round in the source width first. A fixedbv's low bits hold its fraction,
     * so resizing the raw bit pattern would yield the fraction rather than the
     * integer value (esbmc/esbmc#562). */
    smt_astt rounded = round_fixedbv_to_int(a, from_width, from_width);

    if (from_width == to_width)
      return rounded;

    if (from_width < to_width)
      return mk_sign_ext(rounded, to_width - from_width);

    return mk_extract(rounded, to_width - 1, 0);
  }

  if (from_width == to_width)
  {
    if (
      (is_signedbv_type(cast.type) && is_unsignedbv_type(cast.from)) ||
      (is_unsignedbv_type(cast.type) && is_signedbv_type(cast.from)))
      // Operands have differing signs (and same width). Just return.
      return convert_ast(cast.from);

    throw std::runtime_error("Unrecognized equal-width int typecast format");
  }

  if (from_width < to_width)
    return mk_sign_ext(a, to_width - from_width);

  return mk_extract(a, to_width - 1, 0);
}

smt_astt
smt_solver_baset::convert_typecast_to_ints_from_unsigned(const typecast2t &cast)
{
  assert(!int_encoding);
  unsigned to_width = cast.type->get_width();

  smt_astt a = convert_ast(cast.from);

  unsigned from_width = cast.from->type->get_width();

  if (from_width == to_width)
    return a;

  if (from_width < to_width)
    return mk_zero_ext(a, (to_width - from_width));

  assert(from_width > to_width);
  return mk_extract(a, to_width - 1, 0);
}

smt_astt
smt_solver_baset::convert_typecast_to_ints_from_bool(const typecast2t &cast)
{
  assert(!int_encoding);
  smt_astt a = convert_ast(cast.from);

  smt_astt zero;
  smt_astt one;
  unsigned width = cast.type->get_width();

  zero = mk_smt_bv(BigInt(0), width);
  one = mk_smt_bv(BigInt(1), width);

  return mk_ite(a, one, zero);
}

static bool can_carry_provenance(const type2tc &t)
{
  return t->get_width() >= config.ansi_c.capability_width();
}

static type2tc capability_struct_type2()
{
  assert(
    config.ansi_c.cheri_concentrate &&
    "uncompressed CHERI capabilities are not implemented");
  type2tc type = ptraddr_type2();
  std::vector<type2tc> members = {type, type};
  std::vector<irep_idt> names = {"pesbt", "cursor"};
  return struct_type2tc(members, names, names, "__ESBMC_capability_struct");
}

static type2tc capability_union_type2()
{
  type2tc type = ptraddr_type2();
  std::vector<type2tc> members = {
    get_uint_type(config.ansi_c.capability_width()),
    capability_struct_type2(),
  };
  std::vector<irep_idt> names = {"cap", "str"};
  return union_type2tc(members, names, names, "__ESBMC_capability_union");
}

static expr2tc capability_struct2(const expr2tc &pesbt, const expr2tc &cursor)
{
  std::vector<expr2tc> members = {pesbt, cursor};
  return constant_struct2tc(capability_struct_type2(), members);
}

static expr2tc capability_struct_from_cap(const expr2tc &cap)
{
  /* CHERI-TODO: enable assert(is_pointer_type(cap)); */
  assert(cap->type->get_width() == config.ansi_c.capability_width());
  std::vector<expr2tc> member = {cap};
  return member2tc(
    capability_struct_type2(),
    constant_union2tc(capability_union_type2(), "cap", member),
    "str");
}

static expr2tc
capability_from_components(const expr2tc &pesbt, const expr2tc &cursor)
{
  std::vector<expr2tc> member = {capability_struct2(pesbt, cursor)};
  return member2tc(
    get_uint_type(config.ansi_c.capability_width()),
    constant_union2tc(capability_union_type2(), "str", member),
    "cap");
}

smt_astt smt_solver_baset::convert_typecast_to_ptr(const typecast2t &cast)
{
  // First, sanity check -- typecast from one kind of pointer to another kind
  // is a simple operation. Check for that first.
  if (is_pointer_type(cast.from))
    return convert_ast(cast.from);

  lay_out_objects();

  // Unpleasentness; we don't know what pointer this integer is going to
  // correspond to, and there's no way of telling statically, so we have
  // to enumerate all pointers it could point at. IE, all of them. Which
  // is expensive, but here we are.

  // First cast it to an unsignedbv
  type2tc int_type = ptraddr_type2();
  smt_sortt int_sort = convert_sort(int_type);
  expr2tc cast_to_unsigned = typecast2tc(int_type, cast.from);
  smt_astt target = convert_ast(cast_to_unsigned);

  // Construct array for all possible object outcomes
  std::vector<smt_astt> is_in_range(addr_space_data.back().size());
  std::vector<smt_astt> obj_ids(addr_space_data.back().size());
  std::vector<smt_astt> obj_starts(addr_space_data.back().size());

  std::map<unsigned, bool>::const_iterator it;
  unsigned int i;
  for (it = addr_space_data.back().begin(), i = 0;
       it != addr_space_data.back().end();
       ++it, i++)
  {
    unsigned id = it->first;
    obj_ids[i] = convert_terminal(constant_int2tc(int_type, BigInt(id)));

    std::stringstream ss1;
    std::stringstream ss2;
    ss1 << "__ESBMC_ptr_obj_start_" << id;
    smt_astt ptr_start = mk_smt_symbol(ss1.str(), int_sort);
    ss2 << "__ESBMC_ptr_obj_end_" << id;
    smt_astt ptr_end = mk_smt_symbol(ss2.str(), int_sort);

    obj_starts[i] = ptr_start;

    smt_astt ge =
      int_encoding ? mk_ge(target, ptr_start) : mk_bvuge(target, ptr_start);
    smt_astt le =
      int_encoding ? mk_le(target, ptr_end) : mk_bvule(target, ptr_end);
    smt_astt theand = mk_and(ge, le);
    is_in_range[i] = theand;
  }

  // Create a fresh new variable; encode implications that if the integer is
  // in the relevant range, that the value is the relevant id / offset.
  // Technically C doesn't allow for any variable to hold an invalid pointer,
  // except through initialization.

  std::string newname = mk_fresh_name("smt_solver_baset::int_to_ptr");
  expr2tc output_sym = symbol2tc(cast.type, newname);
  smt_astt output = convert_ast(output_sym);
  smt_astt output_obj = output->project(this, 0);
  smt_astt output_offs = output->project(this, 1);
  if (config.ansi_c.cheri)
  {
    smt_astt output_cap = output->project(this, 2);
    expr2tc other_cap;
    if (can_carry_provenance(cast.from->type))
      other_cap =
        member2tc(int_type, capability_struct_from_cap(cast.from), "pesbt");
    else
      other_cap = gen_zero(int_type);
    smt_astt other_cap_ast = convert_ast(other_cap);
    assert_ast(other_cap_ast->eq(this, output_cap));
  }

  const std::vector<smt_astt> newer_holds = held_by_newer_object(is_in_range);
  ast_vec guards;
  ast_vec reused;
  ast_vec names_none;
  for (i = 0; i < addr_space_data.back().size(); i++)
  {
    if (i == 1)
      continue; // Skip invalid, it contains everything.

    // Calculate ptr offset were it this; dereferencet's offset_within()
    // relies on it being target - start.
    smt_astt offs = int_encoding ? mk_sub(target, obj_starts[i])
                                 : mk_bvsub(target, obj_starts[i]);

    smt_astt this_obj = obj_ids[i];
    smt_astt this_offs = offs;

    smt_astt obj_eq = this_obj->eq(this, output_obj);
    smt_astt offs_eq = this_offs->eq(this, output_offs);
    smt_astt is_eq = mk_and(obj_eq, offs_eq);
    names_none.push_back(mk_not(obj_eq));

    smt_astt in_range = is_in_range[i];
    guards.push_back(in_range);
    if (newer_holds[i])
    {
      reused.push_back(mk_and(in_range, newer_holds[i]));
      in_range = mk_and(in_range, mk_not(newer_holds[i]));
    }
    smt_astt imp = mk_implies(in_range, is_eq);
    assert_ast(imp);
  }

  smt_astt not_matched = mk_not(make_n_ary_or(guards));

  // Cast from a byte-updated pointer: either the direct BV-mode update
  // byte_update<uint>(bitcast<uint>(ptr), ...) or a struct-field extraction
  // extract<W>(byte_update<uint>(bitcast<uint>(struct), ...)).
  // In both cases, constrain the output pointer's address to equal the target
  // integer rather than pinning the fallback to the invalid object.
  const bool from_byte_update =
    is_byte_update2t(cast.from) ||
    (is_extract2t(cast.from) && is_byte_update2t(to_extract2t(cast.from).from));

  // The base version, which name_object_by_value() reads, has no range for
  // these objects.
  if (!from_byte_update)
    assert_ast(mk_implies(not_matched, make_n_ary_and(names_none)));

  return name_object_by_value(
    output_sym,
    cast_to_unsigned,
    not_matched,
    reused.empty() ? nullptr : make_n_ary_or(reused),
    from_byte_update);
}

/* An integer names one pointer wherever it is converted: its object is a
 * function of the integer (#7855). A conversion before an allocation must then
 * be free to name that object, so where no object registered so far holds the
 * integer the pointer is in INVALID or a later object whose range does, read
 * from the base address-space version, which both reach; pre_solve() then
 * closes it over the registered objects. Under @p reused
 * (null: never) two objects have held the integer in turn, so it need not name
 * the same one each time. */
smt_astt smt_solver_baset::name_object_by_value(
  const expr2tc &ptr,
  const expr2tc &target,
  smt_astt not_matched,
  smt_astt reused,
  bool from_byte_update)
{
  tie_base_addrspace_to_invalid();
  smt_astt pointer = convert_ast(ptr);
  smt_astt obj = pointer->project(this, 0);
  smt_astt same_object = obj->eq(
    this,
    mk_smt_uninterpreted_function(
      "__ESBMC_int_to_ptr_object", {convert_ast(target)}, obj->sort));
  assert_ast(reused ? mk_or(reused, same_object) : same_object);
  int_to_ptr_objects.push_back({obj, ctx_level, {}});

  unsigned int addrspace = from_byte_update ? cur_addrspace() : base_addrspace;
  assert_ast(mk_implies(
    not_matched, address_holds(ptr, addrspace, target, !from_byte_update)));
  return pointer;
}

/* A pointer made from an integer names INVALID or a registered object: ids are
 * handed out densely, so one below the largest registered. Sound only once
 * every object is registered: a caller that converts more after a solve must
 * solve in a pushed context, whose pop reopens what was closed here, as
 * runtime_encoded_equationt does under --smt-during-symex (#12426). */
void smt_solver_baset::close_int_to_ptr_objects()
{
  type2tc int_type = ptraddr_type2();
  smt_astt invalid = convert_terminal(
    constant_int2tc(int_type, pointer_logic.back().get_invalid_object()));
  smt_astt bound = convert_terminal(
    constant_int2tc(int_type, addr_space_data.back().rbegin()->first + 1));
  for (int_to_ptr_objectt &c : int_to_ptr_objects)
  {
    if (c.closed_at)
      continue;
    smt_astt below =
      int_encoding ? mk_lt(c.object, bound) : mk_bvult(c.object, bound);
    assert_ast(mk_or(c.object->eq(this, invalid), below));
    c.closed_at = ctx_level;
  }
}

/** @p ptr's address, its object's start in @p addrspace plus its offset, is
 *  @p target; with @p in_range, that object's range also holds @p target. */
smt_astt smt_solver_baset::address_holds(
  const expr2tc &ptr,
  unsigned int addrspace,
  const expr2tc &target,
  bool in_range)
{
  expr2tc obj = pointer_object2tc(ptraddr_type2(), ptr);
  expr2tc start = addrspace_read(addrspace, 0, obj);
  expr2tc offs =
    pointer_offset2tc(get_int_type(config.ansi_c.address_width), ptr);
  expr2tc holds = equality2tc(
    add2tc(ptraddr_type2(), start, typecast2tc(ptraddr_type2(), offs)), target);
  if (in_range)
  {
    expr2tc end = addrspace_read(addrspace, 1, obj);
    holds = and2tc(
      holds,
      and2tc(lessthanequal2tc(start, target), lessthanequal2tc(target, end)));
  }
  return convert_ast(holds);
}

std::optional<unsigned int>
smt_solver_baset::registered_object(const expr2tc &address)
{
  if (!is_address_of2t(address))
    return std::nullopt;

  const expr2tc base = get_base_object(to_address_of2t(address).ptr_obj);
  if (
    !is_symbol2t(base) ||
    renumber_map.back().contains(to_symbol2t(base).get_symbol_name()))
    return std::nullopt;

  // Converting the address registers the object; add_object() then names it.
  convert_ast(address);
  return pointer_logic.back().add_object(base);
}

/* The address @p ptr takes, when it is the address of a known object. Every
 * address-space version holds the same start for that object, so naming it
 * directly saves the solver relating array reads (#9785). */
expr2tc smt_solver_baset::static_address_of(const expr2tc &ptr)
{
  const expr2tc *p = &ptr;
  while (is_typecast2t(*p) && is_pointer_type(to_typecast2t(*p).from))
    p = &to_typecast2t(*p).from;
  const std::optional<unsigned int> id = registered_object(*p);
  if (!id)
    return expr2tc();
  const expr2tc start =
    symbol2tc(ptraddr_type2(), "__ESBMC_ptr_obj_start_" + std::to_string(*id));
  return add2tc(
    ptraddr_type2(),
    start,
    typecast2tc(
      ptraddr_type2(), compute_pointer_offset(to_address_of2t(*p).ptr_obj)));
}

smt_astt smt_solver_baset::convert_typecast_from_ptr(const typecast2t &cast)
{
  lay_out_objects();
  type2tc addr_type = ptraddr_type2();
  type2tc diff_type = get_int_type(config.ansi_c.address_width);

  // The plan: index the object id -> address-space array and pick out the
  // start address, then add it to any additional pointer offset.

  expr2tc obj_num = pointer_object2tc(addr_type, cast.from);

  expr2tc address = static_address_of(cast.from);
  if (is_nil_expr(address))
  {
    expr2tc from_start = addrspace_read(cur_addrspace(), 0, obj_num);

    expr2tc ptr_offs = pointer_offset2tc(diff_type, cast.from);
    address = add2tc(addr_type, from_start, ptr_offs);
  }
  expr2tc pointer = address;

  /* Object 0 is NULL and occupies the single address 0; finalize_pointer_chain
   * makes every other live object disjoint from it, so only NULL has address
   * zero. Those constraints exist only for objects symex registered, so a
   * pointer whose object id is a free variable -- one returned by an
   * unmodelled function, say -- escaped the invariant and the solver could
   * place it at address 0. A `p != NULL` assumption was then lost the moment
   * the pointer went through its numeric address, which is what any store into
   * an untyped byte object does (#7008). */
  assert_expr(implies2tc(
    notequal2tc(obj_num, gen_zero(obj_num->type)),
    notequal2tc(address, gen_zero(address->type))));

  if (config.ansi_c.cheri && can_carry_provenance(cast.type))
  {
    /* encode capability information */
    pointer = capability_from_components(
      pointer_capability2tc(addr_type, cast.from), pointer);
  }

  // Finally, type-cast the address to the destination's type
  if (address->type->get_width() == cast.type->get_width())
  {
    // avoid redundant typecast chain
    return convert_ast(address);
  }
  return convert_ast(typecast2tc(cast.type, address));
}

smt_astt smt_solver_baset::convert_typecast_to_struct(const typecast2t &cast)
{
  const struct_type2t &struct_type_from = to_struct_type(cast.from->type);
  const struct_type2t &struct_type_to = to_struct_type(cast.type);

  std::vector<type2tc> new_members;
  std::vector<irep_idt> new_names;
  new_members.reserve(struct_type_to.members.size());
  new_names.reserve(struct_type_to.members.size());

  // This all goes to pot when we consider polymorphism, and in particular,
  // multiple inheritance. So, for normal structs, as usual, check that each
  // field has a compatible type. But for classes, check that either they're
  // the same class, or the source is a subclass of the target type. If so,
  // we just select out the common fields, which drops any additional data in
  // the subclass.

  bool same_format = true;
  if (is_subclass_of(cast.from->type, cast.type, ns))
  {
    same_format = false; // then we're fine
  }
  else if (struct_type_from.name == struct_type_to.name)
  {
    ; // Also fine
  }
  else
  {
    // Check that these two different structs have the same format.
    unsigned int i = 0;
    for (auto const &it : struct_type_to.members)
    {
      if (!base_type_eq(struct_type_from.members[i], it, ns))
      {
        log_error("Incompatible struct in cast-to-struct");
        abort();
      }

      i++;
    }
  }

  smt_sortt fresh_sort = convert_sort(cast.type);
  smt_astt fresh = tuple_api->tuple_fresh(fresh_sort);
  smt_astt src_ast = convert_ast(cast.from);

  unsigned int i2 = 0;
  if (same_format)
  {
    // Alas, Z3 considers field names as being part of the type, so we can't
    // just consider the source expression to be the casted expression.
    for (; i2 < struct_type_to.members.size(); i2++)
    {
      smt_astt args[2];
      args[0] = src_ast->project(this, i2);
      args[1] = fresh->project(this, i2);
      assert_ast(args[0]->eq(this, args[1]));
    }
  }
  else
  {
    // Due to inheritance, these structs don't have the same format. Therefore
    // we have to look up source fields by matching the field names between
    // structs, then using their index numbers construct equalities between
    // fields in the source value and a fresh value.
    for (auto const &it : struct_type_to.member_names)
    {
      // Linear search, yay :(
      unsigned int i3 = 0;
      for (auto const &it2 : struct_type_from.member_names)
      {
        if (it == it2)
          break;
        i3++;
      }

      assert(
        i3 != struct_type_from.member_names.size() &&
        "Superclass field doesn't exist in subclass during conversion "
        "cast");
      // Could assert that the types are the same; however, Z3 is going to
      // complain mightily if we get it wrong.

      smt_astt args[2];
      args[0] = src_ast->project(this, i3);
      args[1] = fresh->project(this, i2);

      assert_ast(args[0]->eq(this, args[1]));
      i2++;
    }
  }

  return fresh;
}

smt_astt smt_solver_baset::convert_typecast(const expr2tc &expr)
{
  const typecast2t &cast = to_typecast2t(expr);

  // Under integer encoding (--ir/--ir-ieee), fp values are represented as
  // reals. The following three cases handle fp<->int casts explicitly because
  // the generic bitvector-based path is incorrect when operands are
  // real-encoded.

  // fp -> fp: exact, except a narrowing cast under --ir-ieee
  if (
    int_encoding && is_floatbv_type(cast.from->type) &&
    is_floatbv_type(cast.type))
  {
    if (smt_astt narrowed = ir_ieee_api->encode_fp_narrowing(expr))
      return narrowed;
    return convert_ast(cast.from);
  }

  // fp -> int: round the real to the nearest integer
  if (
    int_encoding && is_floatbv_type(cast.from->type) &&
    (is_bv_type(cast.type) || is_fixedbv_type(cast.type)))
  {
    smt_astt from_real = convert_ast(cast.from);

    if (is_signedbv_type(cast.type))
      return round_real_to_int(from_real);
    else
    {
      // Unsigned: clamp negative values to zero
      smt_astt int_val = round_real_to_int(from_real);
      smt_astt zero = mk_smt_int(BigInt(0));
      smt_astt is_negative = mk_lt(int_val, zero);
      return mk_ite(is_negative, zero, int_val);
    }
  }

  // int -> fp: lift integer to float under integer encoding.
  // Under --ir-ieee, plain integer (bv) sources are rounded in the cast's
  // rounding mode so that values above the target significand boundary are
  // correctly rounded.  Plain --ir and fixedbv sources retain the previous
  // exact-lift behaviour.
  if (
    int_encoding &&
    (is_bv_type(cast.from->type) || is_fixedbv_type(cast.from->type)) &&
    is_floatbv_type(cast.type))
  {
    smt_astt from_int = convert_ast(cast.from);
    if (ir_ieee && is_bv_type(cast.from->type))
    {
      const floatbv_type2t &fbv_type = to_floatbv_type(cast.type);
      return round_int_to_fp(
        from_int, fbv_type, cast.from->type->get_width(), cast.rounding_mode);
    }
    return mk_int2real(from_int);
  }

  if (cast.type == cast.from->type)
    return convert_ast(cast.from);

  // Casts to and from pointers need to be addressed all as one
  if (is_pointer_type(cast.type))
    return convert_typecast_to_ptr(cast);

  // FAM Initialization?
  /*
   * The frontend does not handle 0-sized arrays
   * properly, making that FAM static direct initialization
   * such as: FAM f = {1, {}}
   * creates a typecast from an ADD into an ARRAY.
   * In future we should properly handle this case in the
   * frontend */
  if (is_add2t(cast.from) && is_array_type(cast.type))
  {
    // Should be an empty array;
    const expr2tc &zero = gen_zero(cast.type);
    return convert_ast(zero);
  }

  if (is_pointer_type(cast.from))
    return convert_typecast_from_ptr(cast);

  // Otherwise, look at the result type.
  if (is_bool_type(cast.type))
    return convert_typecast_to_bool(cast);

  if (is_fixedbv_type(cast.type) && !int_encoding)
    return convert_typecast_to_fixedbv_nonint(expr);

  if (is_bv_type(cast.type) || is_fixedbv_type(cast.type))
    return convert_typecast_to_ints(cast);

  if (is_floatbv_type(cast.type))
    return convert_typecast_to_fpbv(cast);

  if (is_struct_type(cast.type))
    return convert_typecast_to_struct(cast);

  if (is_union_type(cast.type))
  {
    if (base_type_eq(cast.type, cast.from->type, ns))
      return convert_ast(cast.from); // No additional conversion required

    log_error("Can't typecast between unions\n{}", *expr);
    abort();
  }

  // A cast between two array types of the same element type is a resize: the
  // SMT array sort carries no length, so the source converts unchanged. Reached
  // when a dynamic array's size is symbolic, e.g. a with2t over
  // symex_dynamic::dynamic_N_array whose array_size is a member + 1 (#7544).
  if (
    is_array_type(cast.type) && is_array_type(cast.from->type) &&
    base_type_eq(
      to_array_type(cast.type).subtype,
      to_array_type(cast.from->type).subtype,
      ns))
    return convert_ast(cast.from);

  log_error("Typecast for unexpected type\n{}", *expr);
  abort();
}
