#include <sstream>
#include <unordered_set>
#include <utility>
#include <solvers/smt/array_conv.h>
#include <solvers/smt/smt_solver.h>
#include <util/message/format.h>
#include <util/expr/type_byte_size.h>
#include <util/lang/c_types.h>
#include <util/base/prefix.h>

/** @file smt_memspace.cpp
 *  Modelling the memory address space of C isn't something that is handled
 *  during any of the higher levels of ESBMC; it's instead left until the
 *  conversion to SMT to be handled.
 *
 *  The substance of what's done in this file revolves around the correct
 *  manipulations of anything in an expression that has a pointer type. This is
 *  then complicated by the C requirement that all pointers have some kind of
 *  integer representation (i.e., an address) that fits in the machine word.
 *  Furthermore, we have to be able to:
 *    * Cast pointers to and from these two representations.
 *    * Compare pointers, add pointers, and subtract pointers.
 *    * Identify pointers, for the 'same-object' test.
 *    * Take the address of expressions and produce a pointer.
 *    * Allow the integer representation of a pointer to be anywhere in the
 *      C memory address space, but for memory allocations to not overlap.
 *
 *  All of this is quite difficult, but do-able. We could instead just use an
 *  integer as the representation of any pointers, but that quickly becomes
 *  inefficient for some of the operations above. The substance of the solution
 *  is two things: firstly, we define a representation of a pointer type that
 *  is convenient for our operations. Secondly, we record enough information to
 *  map a pointer to its integer representation, and back again.
 */

smt_astt smt_solver_baset::convert_ptr_cmp(
  const expr2tc &side1,
  const expr2tc &side2,
  const expr2tc &templ_expr)
{
  // Special handling for pointer comparisons (both ops are pointers; otherwise
  // it's obviously broken). Only the relational operators are lowered here;
  // pointer (in)equality is handled on the equality path of convert_ast, which
  // compares the full (object, offset) representation directly, so it never
  // reaches this function.
  assert(is_pointer_type(side1));
  assert(is_pointer_type(side2));
  assert(is_comp_expr(templ_expr));

  /* Compare the (object, offset) pairs lexicographically. Within one object
   * this is the offset comparison C defines for related pointers, compatible
   * with both C and CHERI-C. Across objects — reachable only when the
   * same-object assertion is disabled — it yields an arbitrary but consistent
   * total order, so the algebraic properties of the operator (e.g.
   * antisymmetry of <=) still hold; comparing only the offsets would let
   * p<=q and q<=p be satisfied simultaneously for distinct objects.
   *
   * The offsets are compared signed, as the rest of the model reads them:
   * __ESBMC_POINTER_OFFSET, the bounds checks and pointer subtraction all
   * treat a pointer below its object's base as a negative offset. Reading them
   * unsigned here made p >= b hold for p = b - 1, so a reverse iteration never
   * terminated (R36). An object larger than half the address space still
   * mis-orders — pointer_struct's offset member is ptraddr_type2(), full
   * unsigned width, so the signed annotation here is a reading convention and
   * not a bound — but that costs an 8 EiB allocation, where the unsigned
   * reading cost every below-base pointer (R37). */
  type2tc type = get_uint_type(config.ansi_c.address_width);
  type2tc stype = get_int_type(config.ansi_c.address_width);
  expr2tc o1 = pointer_object2tc(type, side1);
  expr2tc o2 = pointer_object2tc(type, side2);
  expr2tc s1 = pointer_offset2tc(stype, side1);
  expr2tc s2 = pointer_offset2tc(stype, side2);
  expr2tc same_obj = equality2tc(o1, o2);

  // Lexicographic step: the object ids decide the order; on a tie the offsets
  // break it. The object comparison is always strict — equal objects fall
  // through to the offset comparator, which carries the operator's own
  // strictness (< vs <=). Encoding this once keeps the four operators
  // consistent.
  auto lex = [&](const expr2tc &obj_cmp, const expr2tc &off_cmp) {
    return or2tc(obj_cmp, and2tc(same_obj, off_cmp));
  };

  expr2tc op;
  switch (templ_expr->expr_id)
  {
  case expr2t::lessthan_id:
    op = lex(lessthan2tc(o1, o2), lessthan2tc(s1, s2));
    break;
  case expr2t::greaterthan_id:
    op = lex(greaterthan2tc(o1, o2), greaterthan2tc(s1, s2));
    break;
  case expr2t::lessthanequal_id:
    op = lex(lessthan2tc(o1, o2), lessthanequal2tc(s1, s2));
    break;
  case expr2t::greaterthanequal_id:
    op = lex(greaterthan2tc(o1, o2), greaterthanequal2tc(s1, s2));
    break;
  default:
    // equality/notequal never reach here (see above).
    std::unreachable();
  }
  return convert_ast(op);
}

smt_astt
smt_solver_baset::convert_ptr_eq(const expr2tc &side1, const expr2tc &side2)
{
  smt_astt same = convert_ast(side1)->eq(this, convert_ast(side2));
  /* Only NULL has address 0 (#7008), so a pointer is at NULL's address only
   * when it is NULL. */
  for (const expr2tc *side : {&side1, &side2})
    if (is_symbol2t(*side) && to_symbol2t(*side).thename == "NULL")
      return same;

  const bool offset1 = may_be_int_offset(side1);
  const bool offset2 = may_be_int_offset(side2);
  if (!offset1 && !offset2)
    return same;

  smt_astt by_address =
    mk_smt_symbol(mk_fresh_name("smt_solver_baset::ptr_eq"), boolean_sort);
  ptr_eq_sites.push_back(
    {by_address, side1, side2, offset1, offset2, ctx_level, {}});
  return mk_or(same, by_address);
}

void smt_solver_baset::track_pointer_provenance()
{
  if (!symbol_provenance)
    symbol_provenance.emplace();
}

void smt_solver_baset::note_pointer_provenance(
  const expr2tc &lhs,
  const expr2tc &rhs)
{
  if (!symbol_provenance || !is_symbol2t(lhs))
    return;
  const int_provenancet p = int_provenance(rhs);
  if (p == int_provenancet::none)
    return;
  const irep_idt &name = to_symbol2t(lhs).get_symbol_name();
  auto [recorded, unseen] = symbol_provenance->emplace(name, p);
  if (unseen)
    provenance_levels.emplace_back(name, ctx_level);
  recorded->second = std::max(recorded->second, p);
  auto [definition, first] = provenance_definitions.emplace(name, rhs);
  // --multi-property reports the same assignment again for each claim.
  if (!first && definition->second != rhs)
    definition->second = expr2tc();
}

void smt_solver_baset::pop_pointer_provenance()
{
  while (!provenance_levels.empty() &&
         provenance_levels.back().second >= ctx_level)
  {
    const irep_idt &name = provenance_levels.back().first;
    symbol_provenance->erase(name);
    provenance_definitions.erase(name);
    provenance_levels.pop_back();
  }
}

static bool may_hold_pointer(const type2tc &type)
{
  if (is_pointer_type(type) || is_symbol_type(type))
    return true;
  if (is_array_type(type) || is_vector_type(type))
    return may_hold_pointer(array_or_vector_subtype(type));
  if (!is_struct_type(type) && !is_union_type(type))
    return false;
  const std::vector<type2tc> members = struct_union_members(type);
  return std::any_of(members.begin(), members.end(), may_hold_pointer);
}

/* A pointer made from an integer, from another object's bytes, or from a
 * union member of another type. */
static bool makes_pointer_from_integer(const expr2tc &x)
{
  if (is_typecast2t(x) || is_bitcast2t(x))
  {
    const expr2tc &from =
      is_typecast2t(x) ? to_typecast2t(x).from : to_bitcast2t(x).from;
    return may_hold_pointer(x->type) && !may_hold_pointer(from->type) &&
           !(is_constant_int2t(from) && to_constant_int2t(from).value == 0);
  }
  if (is_byte_extract2t(x) || is_byte_update2t(x))
    return may_hold_pointer(x->type);
  return is_member2t(x) && is_union_type(to_member2t(x).source_value->type) &&
         may_hold_pointer(x->type);
}

/* The operands that carry @p x's value: not an if's condition or an index,
 * which only select it. */
static std::vector<expr2tc> value_operands(const expr2tc &x)
{
  if (is_if2t(x))
    return {to_if2t(x).true_value, to_if2t(x).false_value};
  if (is_with2t(x))
    return {to_with2t(x).source_value, to_with2t(x).update_value};
  if (is_index2t(x))
    return {to_index2t(x).source_value};
  if (is_typecast2t(x))
    return {to_typecast2t(x).from};
  if (is_bitcast2t(x))
    return {to_bitcast2t(x).from};
  std::vector<expr2tc> ops;
  if (
    is_member2t(x) || is_add2t(x) || is_sub2t(x) || is_constant_struct2t(x) ||
    is_constant_array2t(x) || is_constant_union2t(x) ||
    is_constant_array_of2t(x))
    x->foreach_operand([&ops](const expr2tc &op) { ops.push_back(op); });
  return ops;
}

smt_solver_baset::int_provenancet
smt_solver_baset::int_provenance(const expr2tc &e) const
{
  using p = int_provenancet;
  std::unordered_map<const expr2t *, p> memo;
  std::function<p(const expr2tc &)> of = [&](const expr2tc &x) -> p {
    if (!x)
      return p::none;
    if (auto it = memo.find(x.get()); it != memo.end())
      return it->second;
    p r = p::none;
    if (is_symbol2t(x))
    {
      auto s = symbol_provenance->find(to_symbol2t(x).get_symbol_name());
      if (s != symbol_provenance->end())
        r = s->second;
    }
    else if (makes_pointer_from_integer(x))
      r = p::base;
    else
    {
      for (const expr2tc &op : value_operands(x))
        r = std::max(r, of(op));
      // Arithmetic over such a pointer can carry it, still INVALID, to a real
      // object's address.
      if (
        (is_add2t(x) || is_sub2t(x)) && is_pointer_type(x->type) &&
        r != p::none)
        r = p::offset;
    }
    memo[x.get()] = r;
    return r;
  };
  return of(e);
}

bool smt_solver_baset::may_be_int_offset(const expr2tc &e) const
{
  return !symbol_provenance || int_provenance(e) == int_provenancet::offset;
}

struct smt_solver_baset::provenance_memot
{
  std::unordered_map<const expr2t *, provenance_tagt> exprs;
  std::unordered_map<irep_idt, provenance_tagt, irep_id_hash> symbols;
  std::unordered_set<irep_idt, irep_id_hash> open;
};

namespace
{
using tagt = smt_solver_baset::provenance_tagt;

tagt member_tag(const tagt &t, unsigned int i)
{
  return t.members.empty() ? tagt{t.base, t.offset, {}} : t.members[i];
}

void spread(tagt &t, std::size_t count)
{
  if (t.members.empty())
    t.members.assign(count, tagt{t.base, t.offset, {}});
}

std::optional<unsigned int>
struct_member_index(const type2tc &type, const expr2tc &name)
{
  if (!is_struct_type(type) || !is_constant_string2t(name))
    return std::nullopt;
  return struct_union_get_component_number(
    type, to_constant_string2t(name).value);
}
} // namespace

/* The whole value's tags: any member may carry the pointer. */
static void join_members(smt_solver_baset &s, tagt &t)
{
  smt_solver_baset::ast_vec base;
  smt_solver_baset::ast_vec offset;
  for (const tagt &m : t.members)
  {
    base.push_back(m.base);
    offset.push_back(m.offset);
  }
  t.base = s.make_n_ary_or(base);
  t.offset = s.make_n_ary_or(offset);
}

static tagt ite_tag(smt_solver_baset &s, smt_astt c, tagt a, tagt b)
{
  tagt r{s.mk_ite(c, a.base, b.base), s.mk_ite(c, a.offset, b.offset), {}};
  if (a.members.empty() && b.members.empty())
    return r;
  const std::size_t n = std::max(a.members.size(), b.members.size());
  spread(a, n);
  spread(b, n);
  if (a.members.size() != b.members.size())
    return r;
  for (std::size_t i = 0; i < n; ++i)
    r.members.push_back(ite_tag(s, c, a.members[i], b.members[i]));
  return r;
}

smt_solver_baset::provenance_tagt smt_solver_baset::symbol_provenance_tag(
  const irep_idt &name,
  provenance_memot &memo)
{
  const smt_astt yes = mk_smt_bool(true);
  const smt_astt no = mk_smt_bool(false);
  auto cls = symbol_provenance->find(name);
  if (cls == symbol_provenance->end())
    return {no, no, {}};
  if (auto it = memo.symbols.find(name); it != memo.symbols.end())
    return it->second;
  auto def = provenance_definitions.find(name);
  if (
    def == provenance_definitions.end() || is_nil_expr(def->second) ||
    memo.open.contains(name))
    // No single definition to follow: what the static pass recorded.
    return {yes, cls->second == int_provenancet::offset ? yes : no, {}};
  memo.open.insert(name);
  const provenance_tagt r = provenance_tag(def->second, memo);
  memo.open.erase(name);
  return memo.symbols[name] = r;
}

std::optional<smt_solver_baset::provenance_tagt>
smt_solver_baset::struct_provenance_tag(
  const expr2tc &x,
  provenance_memot &memo)
{
  if (is_member2t(x))
  {
    const member2t &m = to_member2t(x);
    auto i = struct_union_get_component_number(m.source_value->type, m.member);
    if (!is_struct_type(m.source_value->type) || !i)
      return std::nullopt;
    return member_tag(provenance_tag(m.source_value, memo), *i);
  }
  if (is_with2t(x))
  {
    auto i = struct_member_index(x->type, to_with2t(x).update_field);
    if (!i)
      return std::nullopt;
    provenance_tagt r = provenance_tag(to_with2t(x).source_value, memo);
    spread(r, to_struct_type(x->type).members.size());
    r.members[*i] = provenance_tag(to_with2t(x).update_value, memo);
    join_members(*this, r);
    return r;
  }
  if (!is_constant_struct2t(x))
    return std::nullopt;
  provenance_tagt r{nullptr, nullptr, {}};
  for (const expr2tc &op : to_constant_struct2t(x).datatype_members)
    r.members.push_back(provenance_tag(op, memo));
  join_members(*this, r);
  return r;
}

smt_solver_baset::provenance_tagt
smt_solver_baset::provenance_tag(const expr2tc &x, provenance_memot &memo)
{
  const smt_astt yes = mk_smt_bool(true);
  const smt_astt no = mk_smt_bool(false);
  if (!x)
    return {no, no, {}};
  if (auto it = memo.exprs.find(x.get()); it != memo.exprs.end())
    return it->second;

  provenance_tagt r{no, no, {}};
  if (is_symbol2t(x))
    r = symbol_provenance_tag(to_symbol2t(x).get_symbol_name(), memo);
  else if (makes_pointer_from_integer(x))
    r = {yes, no, {}};
  else if (is_if2t(x))
    r = ite_tag(
      *this,
      convert_ast(to_if2t(x).cond),
      provenance_tag(to_if2t(x).true_value, memo),
      provenance_tag(to_if2t(x).false_value, memo));
  else if (auto s = struct_provenance_tag(x, memo))
    r = *s;
  else
  {
    ast_vec base;
    ast_vec offset;
    for (const expr2tc &op : value_operands(x))
    {
      const provenance_tagt t = provenance_tag(op, memo);
      base.push_back(t.base);
      offset.push_back(t.offset);
    }
    r.base = make_n_ary_or(base);
    r.offset = make_n_ary_or(offset);
    // Arithmetic over such a pointer can carry it, still INVALID, to a real
    // object's address.
    if ((is_add2t(x) || is_sub2t(x)) && is_pointer_type(x->type))
      r = {no, mk_or(r.base, r.offset), {}};
  }
  return memo.exprs[x.get()] = r;
}

/* Offsetting a pointer made from an integer outside every object keeps it in
 * INVALID, so it differs from a pointer into a real object at the same address
 * (#10905). Such a pointer's object is one convert_typecast_to_ptr() named; a
 * pointer of unknown origin keeps comparing by (object, offset). */
void smt_solver_baset::close_ptr_eq_sites()
{
  const type2tc addr_type = ptraddr_type2();
  smt_astt invalid = convert_terminal(
    constant_int2tc(addr_type, pointer_logic.back().get_invalid_object()));
  for (ptr_eq_sitet &site : ptr_eq_sites)
  {
    if (site.closed_at)
      continue;
    site.closed_at = ctx_level;

    if (int_to_ptr_objects.empty())
    {
      assert_ast(mk_not(site.by_address));
      continue;
    }

    ast_vec from_integer;
    provenance_memot memo;
    for (const auto &[side, offset] :
         {std::pair{&site.side1, site.offset1},
          std::pair{&site.side2, site.offset2}})
    {
      if (!offset)
        continue;
      smt_astt obj = convert_ast(pointer_object2tc(addr_type, *side));
      ast_vec names;
      for (const int_to_ptr_objectt &c : int_to_ptr_objects)
        names.push_back(obj->eq(this, c.object));
      const smt_astt path_offset = symbol_provenance
                                     ? provenance_tag(*side, memo).offset
                                     : mk_smt_bool(true);
      from_integer.push_back(mk_and(
        path_offset, mk_and(obj->eq(this, invalid), make_n_ary_or(names))));
    }
    smt_astt same_address = convert_ast(equality2tc(
      typecast2tc(addr_type, site.side1), typecast2tc(addr_type, site.side2)));
    assert_ast(site.by_address->eq(
      this, mk_and(make_n_ary_or(from_integer), same_address)));
  }
}

smt_astt smt_solver_baset::divide_by_element_size(
  const expr2tc &diff,
  const expr2tc &size)
{
  const type2tc &type = diff->type;
  smt_astt d = convert_ast(diff);
  if (is_constant_int2t(size) && is_power_of_two(to_constant_int2t(size).value))
  {
    const unsigned int k = to_constant_int2t(size).value.floorPow2();
    const unsigned int w = type->get_width();
    if (k == 0)
      return d;

    if (!int_encoding && k + 1 < w)
    {
      smt_astt zero = mk_smt_bv(BigInt(0), w);
      smt_astt bias =
        mk_ite(mk_bvslt(d, zero), mk_smt_bv(BigInt::power2(k) - 1, w), zero);
      return mk_bvashr(mk_bvadd(d, bias), mk_smt_bv(BigInt(k), w));
    }
  }

  smt_astt s = convert_ast(typecast2tc(type, size));
  return int_encoding ? mk_truncated_div(type, d, s) : mk_bvsdiv(d, s);
}

smt_astt smt_solver_baset::convert_pointer_arith(
  const expr2tc &expr,
  const type2tc &type)
{
  const expr2tc &side1 = *expr->get_sub_expr(0);
  const expr2tc &side2 = *expr->get_sub_expr(1);

  // So eight cases; one for each combination of two operands and the return
  // type, being pointer or nonpointer. So with P=pointer, N= notpointer,
  //    return    op1        op2        action
  //      N        N          N         Will never be fed here
  //      N        P          N         Expected arith option, then cast to int
  //      N        N          P            "
  //      N        P          P         Not permitted by C spec
  //      P        N          N         Return arith action with cast to pointer
  //      P        P          N         Calculate expected ptr arith operation
  //      P        N          P            "
  //      P        P          P         Not permitted by C spec
  //      NPP is the most dangerous - there's the possibility that an integer
  //      arithmatic is going to lead to an invalid pointer, that falls out of
  //      all dereference switch cases. So, we need to verify that all derefs
  //      have a finally case that asserts the val was a valid ptr XXXjmorse.
  int ret_is_ptr;
  int op1_is_ptr;
  int op2_is_ptr;
  ret_is_ptr = (is_pointer_type(type)) ? 4 : 0;
  op1_is_ptr = (is_pointer_type(side1)) ? 2 : 0;
  op2_is_ptr = (is_pointer_type(side2)) ? 1 : 0;

  switch (ret_is_ptr | op1_is_ptr | op2_is_ptr)
  {
  case 0:
    assert(false);
    break;
  case 3:
  case 7:
    // The C spec says that we're allowed to subtract two pointers to get
    // the offset of one from the other. However, they absolutely have to
    // point at the same data object, or it's undefined operation. This is
    // already asserted for elsewhere.
    if (expr->expr_id == expr2t::sub_id)
    {
      expr2tc offs1 = pointer_offset2tc(signed_size_type2(), side1);
      expr2tc offs2 = pointer_offset2tc(signed_size_type2(), side2);
      expr2tc the_ptr_offs = sub2tc(offs1->type, offs1, offs2);

      if (ret_is_ptr)
      {
        // Update field in tuple.
        smt_astt the_ptr = convert_ast(side1);
        return the_ptr->update(this, convert_ast(the_ptr_offs), 1);
      }

      // C11 6.5.6p9: both operands of a pointer difference must point to
      // elements of the same array object, so their element types are
      // compatible and -- crucially for the division below -- have equal
      // size. ESBMC's value-set/dereference machinery can nonetheless hand us
      // two operands whose pointer subtypes are structurally distinct yet
      // same-sized: classically a void* operand (subtype `empty`, for which
      // sizeof==1 by the GCC extension) paired with the concrete `char`
      // element type of the object it was resolved to. Sanity-check equal
      // element *size* rather than identical pointer types so these legitimate
      // cases are encoded instead of aborting; the divisor is still side1's
      // element size, which equals side2's whenever the old structural check
      // held. The size comparison is structural, so only assert it for
      // constant (non-VLA) sizes -- two semantically-equal symbolic sizes can
      // be different expression trees and must not abort a well-formed run.
      expr2tc type_size =
        type_byte_size_expr(to_pointer_type(side1->type).subtype, &ns);
      expr2tc side2_size =
        type_byte_size_expr(to_pointer_type(side2->type).subtype, &ns);
      assert(
        !is_constant_int2t(type_size) || !is_constant_int2t(side2_size) ||
        type_size == side2_size);
      return divide_by_element_size(the_ptr_offs, type_size);
    }
    else
    {
      log_error("Pointer arithmetic with two pointer operands");
      abort();
    }
    break;
  case 4:
    // Artithmetic operation that has the result type of ptr.
    // Should have been handled at a higher level
    log_error("Non-pointer op being interpreted as pointer without cast");
    abort();
    break;
  case 1:
  case 2:
  { // Block required to give a variable lifetime to the cast/add variables
    expr2tc ptr_op = (op1_is_ptr) ? side1 : side2;
    expr2tc non_ptr_op = (op1_is_ptr) ? side2 : side1;

    expr2tc add = add2tc(ptr_op->type, ptr_op, non_ptr_op);
    // That'll generate the correct pointer arithmetic; now typecast
    expr2tc cast = typecast2tc(type, add);
    return convert_ast(cast);
  }
  case 5:
  case 6:
  {
    expr2tc ptr_op = (op1_is_ptr) ? side1 : side2;
    expr2tc non_ptr_op = (op1_is_ptr) ? side2 : side1;

    // Actually perform some pointer arith
    const pointer_type2t &ptr_type = to_pointer_type(ptr_op->type);
    expr2tc pointee_size = type_byte_size_expr(ptr_type.subtype, &ns);
    type2tc inttype = machine_ptr;
    type2tc difftype = get_int_type(config.ansi_c.address_width);

    if (non_ptr_op->type->get_width() != config.ansi_c.pointer_width())
      non_ptr_op = typecast2tc(machine_ptr, non_ptr_op);

    expr2tc mul = mul2tc(inttype, non_ptr_op, pointee_size);

    // Add or sub that value
    expr2tc ptr_offset =
      typecast2tc(inttype, pointer_offset2tc(difftype, ptr_op));

    expr2tc newexpr;
    if (is_add2t(expr))
    {
      newexpr = add2tc(inttype, mul, ptr_offset);
    }
    else
    {
      // Preserve order for subtraction.
      expr2tc tmp_op1 = (op1_is_ptr) ? ptr_offset : mul;
      expr2tc tmp_op2 = (op1_is_ptr) ? mul : ptr_offset;
      newexpr = sub2tc(inttype, tmp_op1, tmp_op2);
    }

    // Voila, we have our pointer arithmatic
    smt_astt the_ptr = convert_ast(ptr_op);

    simplify(newexpr);

    // That calculated the offset; update field in pointer.
    return the_ptr->update(this, convert_ast(newexpr), 1);
  }
  }

  log_error("Fell through convert_pointer_logic");
  abort();
}

void smt_solver_baset::renumber_symbol_address(
  const expr2tc &guard,
  const expr2tc &addr_symbol,
  const expr2tc &new_size)
{
  const symbol2t &sym = to_symbol2t(addr_symbol);
  std::string str = sym.get_symbol_name();

  const typet *t = nullptr;
  if (const symbolt *s = ns.lookup(sym.thename))
    t = &s->get_type();

  // Two different approaches if we do or don't have an address-of pointer
  // variable already.

  renumber_mapt::iterator it = renumber_map.back().find(str);
  if (it != renumber_map.back().end())
  {
    // There's already an address-of variable for this pointer. Set up a new
    // object number, and nondeterministically pick the new value.

    unsigned int new_obj_num = pointer_logic.back().get_free_obj_num();
    smt_astt output = init_pointer_obj(new_obj_num, new_size, t, true);

    // Now merge with the old value for all future address-of's

    it->second = output->ite(this, convert_ast(guard), it->second);
  }
  else
  {
    // Newly bumped pointer. Still needs a new number though.
    unsigned int obj_num = pointer_logic.back().get_free_obj_num();
    smt_astt output = init_pointer_obj(obj_num, new_size, t, true);

    // Store in renumbered store.
    renumber_mapt::value_type v(str, output);
    renumber_map.back().insert(v);
  }
}

smt_astt smt_solver_baset::convert_identifier_pointer(
  const expr2tc &expr,
  const std::string &symbol,
  const typet *type)
{
  smt_astt a;
  std::string cte;
  std::string identifier;
  unsigned int obj_num;

  if (!ptr_foo_inited)
  {
    log_error(
      "SMT solver must call smt_post_init immediately after construction");
    abort();
  }

  if (is_symbol2t(expr))
  {
    const symbol2t &sym = to_symbol2t(expr);
    if (sym.thename == "NULL")
    {
      // For null, other pieces of code will have already initialized its
      // value, so we can just refer to a symbol.
      type2tc t = pointer_type2tc(get_empty_type());
      a = tuple_api->mk_tuple_symbol(symbol, convert_sort(t));

      return a;
    }
  }

  // Construct canonical address-of this thing, and check the cache. The addrof
  // expression this is sourced from might have ended up with the wrong type,
  // alas.
  expr2tc new_addr_of = address_of2tc(expr->type, expr);
  smt_cachet::const_iterator cache_result = smt_cache.find(new_addr_of);
  if (cache_result != smt_cache.end())
    return cache_result->ast;

  // Has this been touched by realloc / been re-numbered?
  renumber_mapt::iterator it = renumber_map.back().find(symbol);
  if (it != renumber_map.back().end())
  {
    // Yes -- take current obj num and we're done.
    return it->second;
  }

  // New object. add_object won't duplicate objs for identical exprs
  // (it's a map)
  obj_num = pointer_logic.back().add_object(expr);

  // Produce a symbol representing this.
  type2tc t = pointer_type2tc(get_empty_type());
  a = tuple_api->mk_tuple_symbol(symbol, convert_sort(t));

  // Laying out the object may convert this address again.
  smt_cache.insert({new_addr_of, a, ctx_level});

  // If this object hasn't yet been put in the address space record, we need to
  // assert that the symbol has the object ID we've allocated, and then fill out
  // the address space record.
  if (!addr_space_data.back().contains(obj_num))
  {
    // Fetch a size.
    type2tc ptr_loc_type = size_type2();
    expr2tc size;
    try
    {
      size = type_byte_size_expr(expr->type, &ns);
    }
    catch (const array_type2t::inf_sized_array_excp &e)
    {
      // This can occur when external symbols with no known size are used.
      // in that case, make a reasonable assumption on how large they might be,
      // say, 64k.
      size = constant_int2tc(ptr_loc_type, BigInt(0x10000));
    }

    const bool heap =
      is_symbol2t(expr) &&
      has_prefix(to_symbol2t(expr).thename.as_string(), "symex_dynamic::");
    smt_astt output = init_pointer_obj(obj_num, size, type, heap);
    assert_ast(a->eq(this, output));
  }

  return a;
}

/* At most the addresses an object reserves, [start, end] and the padding its
 * alignment may put before it; a size known only symbolically may be any. */
static BigInt reserved_extent(const expr2tc &size, const BigInt &align)
{
  expr2tc s = size;
  simplify(s);
  if (!is_constant_int2t(s))
    return BigInt::power2(size->type->get_width());
  return to_constant_int2t(s).value + align;
}

smt_astt smt_solver_baset::init_pointer_obj(
  unsigned int obj_num,
  const expr2tc &size,
  const typet *type,
  bool may_be_freed)
{
  std::vector<expr2tc> membs;
  const struct_type2t &ptr_struct = to_struct_type(pointer_struct);
  membs.push_back(constant_int2tc(ptr_struct.members[0], BigInt(obj_num)));
  membs.push_back(constant_int2tc(ptr_struct.members[1], BigInt(0)));
  if (config.ansi_c.cheri)
    membs.push_back(
      constant_int2tc(ptr_struct.members[2], BigInt(0))); /* CHERI-TODO */
  expr2tc ptr_val_s = constant_struct2tc(pointer_struct, membs);
  smt_astt ptr_val = tuple_api->tuple_create(ptr_val_s);

  type2tc ptr_loc_type = ptraddr_type2();

  std::stringstream sse1;
  std::stringstream sse2;
  sse1 << "__ESBMC_ptr_obj_start_" << obj_num;
  sse2 << "__ESBMC_ptr_obj_end_" << obj_num;
  std::string start_name = sse1.str();
  std::string end_name = sse2.str();

  expr2tc start_sym = symbol2tc(ptr_loc_type, start_name);
  expr2tc end_sym = symbol2tc(ptr_loc_type, end_name);

  /* The accessible object spans addresses [start, end), including start,
   * excluding end. The addresses reserved for this object, however, are
   * [start, end] including 'end'. The reason is that the "one-past end" pointer
   * still needs to be assigned to this object. Including one more byte at the
   * end has several benefits:
   * - The "one-past end" pointer is assigned to this object, as it should
   *   according to C, see the comment about pointer equality in convert_ast().
   * - It avoids the situation that two different objects are laid out
   *   contiguously in the address space and that an address could legally
   *   match both objects, which the if-then-else chain in
   *   convert_typecast_to_ptr() doesn't support.
   * - Zero-size objects still have one valid address value, so typecasts work.
   */
  expr2tc the_size = typecast2tc(ptr_loc_type, size);
  expr2tc end_value = add2tc(ptr_loc_type, start_sym, the_size);
  expr2tc endisequal = equality2tc(end_value, end_sym);

  /* Assert that start + size == end. The size is unguarded: a VLA declared on
   * a path not taken still gets a layout, so a size no object can have (e.g. a
   * negative bound, sign-extended) must not make every path infeasible
   * (#8048). The bound is the largest size symex lets an object have. */
  const BigInt max_size = options.get_bool_option("no-vla-size-check")
                            ? max_layable_size()
                            : max_object_size();
  expr2tc size_fits =
    lessthanequal2tc(the_size, constant_int2tc(ptr_loc_type, max_size));
  assert_expr(implies2tc(size_fits, endisequal));

  // Even better, if we're operating in bitvector mode, it's possible that
  // The solver will try to be clever and arrange the pointer range to cross
  // the end of the address space (ie, wrap around). So, also assert that
  // end >= start
  expr2tc no_wraparound = greaterthanequal2tc(end_sym, start_sym);
  assert_expr(no_wraparound);

  /* On a 64-bit target 2^63 lies in the non-canonical gap between user and
   * kernel addresses, so no object of at most PTRDIFF_MAX bytes crosses it and
   * the addresses inside one convert to intptr_t without wrapping (#10918).
   * A larger size, which only --no-vla-size-check lets through, could not fit
   * on either side, and layout is asserted on every path (#8048). */
  if (ptr_loc_type->get_width() == 64)
  {
    const expr2tc top = constant_int2tc(ptr_loc_type, BigInt::power2m1(63));
    assert_expr(implies2tc(
      and2tc(lessthanequal2tc(the_size, top), lessthanequal2tc(start_sym, top)),
      lessthanequal2tc(end_sym, top)));
  }

  /* An object's address is a multiple of its type's alignment (C11 6.2.8,
   * [basic.align]), so constrain the base address to it. This covers both an
   * explicit alignas and the natural alignment every other object has; without
   * the latter, `(uintptr_t)&x % alignof(T) == 0` is satisfiably false and
   * yields a spurious counterexample. Types of alignment 1 constrain nothing.
   */
  /* dereferencet::check_alignment() reads a scalar access as aligned from its
   * offset alone, so it assumes the base carries the access width; without
   * the same assumption here the two disagree on whether one pointer can be
   * misaligned (#6951). object_base_alignment() is that shared assumption --
   * the deref check consults it too, so a packed object, whose base this
   * leaves unconstrained, no longer reads as aligned there (#7707). */
  const BigInt a = type ? object_base_alignment(*type, size, ns) : BigInt(1);
  if (type)
  {
    if (
      a > 1 && !int_encoding && is_power_of_two(a) &&
      a.floorPow2() < ptr_loc_type->get_width())
    {
      // start % 2^k == 0 exactly when the low k bits of start are zero.
      const unsigned int k = a.floorPow2();
      const type2tc low_type = get_uint_type(k);
      assert_expr(equality2tc(
        extract2tc(low_type, start_sym, k - 1, 0), gen_zero(low_type)));
    }
    else if (a > 1)
    {
      expr2tc mod =
        modulus2tc(ptr_loc_type, start_sym, constant_int2tc(ptr_loc_type, a));
      assert_expr(equality2tc(mod, gen_zero(ptr_loc_type)));
    }
  }

  // Rounding an address inside the object up to an alignment must not wrap. An
  // aligned base ensures it; a base aligned below its size does not (#13032).
  if (type && type->get_bool("#exact_alignment"))
    assert_expr(lessthanequal2tc(
      end_sym,
      constant_int2tc(
        ptr_loc_type,
        BigInt::power2(ptr_loc_type->get_width()) -
          config.ansi_c.max_alignment())));

  // Kani's NonNull::dangling() is a small integer (#8207).
  if (const BigInt floor = first_object_address(); floor > 0)
    assert_expr(
      greaterthanequal2tc(start_sym, constant_int2tc(ptr_loc_type, floor)));

  /* SIG_DFL, SIG_ERR and SIG_IGN compare unequal to the address of any
   * function (C11 7.14p3). glibc, Darwin and the UCRT spell them 0, -1 and 1;
   * NULL already owns 0, so keep a function off the other two. */
  if (type && type->is_code())
  {
    assert_expr(greaterthan2tc(start_sym, constant_int2tc(ptr_loc_type, 1)));
    assert_expr(lessthan2tc(
      end_sym,
      constant_int2tc(
        ptr_loc_type, BigInt::power2m1(ptr_loc_type->get_width()))));
  }

  addr_space_data.back()[obj_num] = may_be_freed;
  address_reusable |= may_be_freed & heap_freed;
  register_layout(obj_num, reserved_extent(the_size, a));

  membs.clear();
  membs.push_back(start_sym);
  membs.push_back(end_sym);
  expr2tc range_struct = constant_struct2tc(addr_space_type, membs);
  std::stringstream ss;
  ss << "__ESBMC_ptr_addr_range_" << obj_num;
  expr2tc range_sym = symbol2tc(addr_space_type, ss.str());
  expr2tc eq = equality2tc(range_sym, range_struct);
  assert_expr(eq);

  // Update array
  bump_addrspace_array(obj_num, range_struct);

  return ptr_val;
}

bool smt_solver_baset::may_assert_lazily() const
{
  return supports_assumptions() &&
         !options.get_bool_option("smt-formula-only") &&
         !options.get_bool_option("smt-formula-too");
}

void smt_solver_baset::register_layout(
  unsigned int obj_num,
  const BigInt &reserved)
{
  // Packed from 2 up: NULL owns 0 and no function starts at 1.
  const BigInt extent =
    (object_layouts.empty() ? std::max(first_object_address(), BigInt(2))
                            : object_layouts.back().extent) +
    reserved;
  const bool lazy = registering_lazily && may_assert_lazily();
  object_layouts.push_back(
    {obj_num,
     current_valid_objects_sym,
     ctx_level,
     std::nullopt,
     extent,
     lazy});
  if (
    layout_needed_at ||
    extent > BigInt::power2(ptraddr_type2()->get_width() - 1))
    lay_out_objects();
}

void smt_solver_baset::lay_out_objects()
{
  if (!layout_needed_at)
    layout_needed_at = ctx_level;
  // Layouts are asserted in registration order, so the laid-out ones are a
  // prefix.
  if (object_layouts.empty() || object_layouts.back().laid_out_at)
    return;

  /* An object registered later than one with a higher number is kept apart
   * from it unconditionally, as it was when layouts were asserted on
   * registration. */
  std::unordered_set<unsigned int> registered;
  std::unordered_set<unsigned int> lazy;
  for (const object_layoutt &l : object_layouts)
    if (l.lazy)
      lazy.insert(l.obj);
  /* Converting an older __ESBMC_alloc version whose cache entry a pop dropped
   * makes it current again (convert_terminal). */
  const expr2tc valid_objects = current_valid_objects_sym;
  for (object_layoutt &l : object_layouts)
  {
    if (!l.laid_out_at)
    {
      finalize_pointer_chain(l.obj, l.valid_objects, registered, lazy);
      l.laid_out_at = ctx_level;
    }
    registered.insert(l.obj);
  }
  current_valid_objects_sym = valid_objects;
}

void smt_solver_baset::finalize_pointer_chain(
  unsigned int objnum,
  const expr2tc &valid_objects,
  const std::unordered_set<unsigned int> &registered,
  const std::unordered_set<unsigned int> &lazy)
{
  type2tc inttype = ptraddr_type2();

  std::stringstream start1;
  std::stringstream end1;
  start1 << "__ESBMC_ptr_obj_start_" << objnum;
  end1 << "__ESBMC_ptr_obj_end_" << objnum;
  expr2tc start_i = symbol2tc(inttype, start1.str());
  expr2tc end_i = symbol2tc(inttype, end1.str());

  unsigned int eager = 0;
  unsigned int deferred = 0;
  for (unsigned int j = 0; j < objnum; j++)
  {
    // Obj1 is designed to overlap
    if (j == 1)
      continue;

    std::stringstream startj;
    std::stringstream endj;
    startj << "__ESBMC_ptr_obj_start_" << j;
    endj << "__ESBMC_ptr_obj_end_" << j;
    expr2tc start_j = symbol2tc(inttype, startj.str());
    expr2tc end_j = symbol2tc(inttype, endj.str());

    // Formula: (i_end < j_start) || (i_start > j_end)
    // Previous assertions ensure start <= end for all objs.
    expr2tc lt1 = lessthan2tc(end_i, start_j);
    expr2tc gt1 = greaterthan2tc(start_i, end_j);
    expr2tc no_overlap = or2tc(lt1, gt1);

    expr2tc e = no_overlap;

    /* Only a heap object can be freed, so only its no-overlap constraint
     * depends on whether it is still alive in `__ESBMC_alloc`:
     *   (__ESBMC_alloc[j] == true) => (i_end < j_start || i_start > j_end)
     * __ESBMC_alloc is never set for a stack or static object, so those stay
     * disjoint from every other object unconditionally. */
    if (valid_objects && registered.contains(j) && addr_space_data.back().at(j))
      e = implies2tc(index2tc(get_bool_type(), valid_objects, gen_ulong(j)), e);

    if (lazy.contains(objnum) || lazy.contains(j))
    {
      lazy_layouts.push_back({objnum, j, e, ctx_level, std::nullopt});
      ++deferred;
    }
    else
    {
      assert_expr(e);
      ++eager;
    }
  }
  log_debug(
    "solver",
    "layout: object {} asserted {} eager and {} deferred constraints",
    objnum,
    eager,
    deferred);
}

void smt_solver_baset::note_heap_validity(
  const expr2tc &lhs,
  const expr2tc &rhs)
{
  if (to_symbol2t(lhs).thename != "c:@__ESBMC_alloc")
    return;

  // A store under a condition; the step's guard carries the condition too.
  const expr2tc &value = is_if2t(rhs) ? to_if2t(rhs).true_value : rhs;
  if (!is_with2t(value))
    return;

  const with2t &store = to_with2t(value);
  if (!is_true(store.update_value))
  {
    if (!heap_freed_at)
      heap_freed_at = ctx_level;
    return;
  }

  // The object, in the arm of each conditional that is not NULL.
  expr2tc ptr = store.update_field;
  while (is_typecast2t(ptr) || is_pointer_object2t(ptr) || is_if2t(ptr))
    ptr = is_typecast2t(ptr)         ? to_typecast2t(ptr).from
          : is_pointer_object2t(ptr) ? to_pointer_object2t(ptr).ptr_obj
          : is_symbol2t(to_if2t(ptr).true_value) ? to_if2t(ptr).false_value
                                                 : to_if2t(ptr).true_value;
  const std::optional<unsigned int> id = registered_object(ptr);
  if (!id)
    return;

  heap_allocations.push_back(
    {*id,
     step_guard ? step_guard : mk_smt_bool(true),
     equality2tc(
       store.update_field,
       constant_int2tc(store.update_field->type, BigInt(*id))),
     heap_freed_at.has_value(),
     ctx_level});
}

std::vector<smt_astt>
smt_solver_baset::held_by_newer_object(const std::vector<smt_astt> &is_in_range)
{
  const std::map<unsigned, bool> &objects = addr_space_data.back();
  std::vector<smt_astt> newer_holds(is_in_range.size(), nullptr);
  smt_astt newer = nullptr;
  for (auto a = heap_allocations.rbegin(); a != heap_allocations.rend(); ++a)
  {
    const auto it = objects.find(a->obj);
    assert(it != objects.end());
    const size_t i = std::distance(objects.begin(), it);
    newer_holds[i] = newer;
    if (!a->may_reuse)
      continue;
    smt_astt holds =
      mk_and(is_in_range[i], mk_and(a->guard, convert_ast(a->allocates)));
    newer = newer ? mk_or(newer, holds) : holds;
  }
  return newer_holds;
}

void smt_solver_baset::convert_laid_out_lazily(const expr2tc &expr)
{
  registering_lazily = true;
  convert_ast(expr);
  registering_lazily = false;
}

bool smt_solver_baset::assert_overlapping_layouts()
{
  const type2tc inttype = ptraddr_type2();
  std::unordered_map<std::string, std::optional<BigInt>> values;
  auto value = [&](const std::string &name) {
    auto [it, fresh] = values.try_emplace(name);
    if (fresh)
      if (const expr2tc v = get(symbol2tc(inttype, name)); is_constant_int2t(v))
        it->second = to_constant_int2t(v).value;
    return it->second;
  };
  auto apart = [&](unsigned int a, unsigned int b) {
    const auto end_a = value("__ESBMC_ptr_obj_end_" + std::to_string(a));
    const auto start_b = value("__ESBMC_ptr_obj_start_" + std::to_string(b));
    return end_a && start_b && *end_a < *start_b;
  };

  // Read the whole model first: an assertion discards it (#8097).
  std::vector<lazy_layoutt *> overlapping;
  for (lazy_layoutt &l : lazy_layouts)
    if (!l.asserted_at && !apart(l.obj1, l.obj2) && !apart(l.obj2, l.obj1))
      overlapping.push_back(&l);
  for (lazy_layoutt *l : overlapping)
  {
    assert_expr(l->no_overlap);
    l->asserted_at = ctx_level;
  }
  log_debug(
    "solver",
    "layout round: asserted {} of {} lazy layouts",
    overlapping.size(),
    lazy_layouts.size());
  return assert_lazy_ties() || !overlapping.empty();
}

/* The member/index chain @p obj rebuilt over each arm of the conditional at its
 * base, (c ? x : y).t.h as (c ? x.t.h : y.t.h), or nil if there is none. */
static expr2tc split_chain_over_if(const expr2tc &obj)
{
  if (is_if2t(obj))
    return obj;
  if (!is_member2t(obj) && !is_index2t(obj))
    return expr2tc();
  const expr2tc &source = is_member2t(obj) ? to_member2t(obj).source_value
                                           : to_index2t(obj).source_value;
  const expr2tc split = split_chain_over_if(source);
  if (is_nil_expr(split))
    return expr2tc();

  const if2t &i = to_if2t(split);
  expr2tc arms[2] = {obj, obj};
  for (int k = 0; k < 2; k++)
  {
    const expr2tc &value = k == 0 ? i.true_value : i.false_value;
    if (is_member2t(arms[k]))
      to_member2t(arms[k]).source_value = value;
    else
      to_index2t(arms[k]).source_value = value;
  }
  return if2tc(obj->type, i.cond, arms[0], arms[1]);
}

smt_astt smt_solver_baset::convert_addr_of(const expr2tc &expr)
{
  const address_of2t &obj = to_address_of2t(expr);

  std::string symbol_name;
  std::string out;

  if (is_index2t(obj.ptr_obj) || is_member2t(obj.ptr_obj))
  {
    // A conditional at the base of the chain, as in `(c ? x : y).m`, has no
    // single offset: take the address over each arm instead, as for
    // `&(c ? x : y)` below.
    const expr2tc split = split_chain_over_if(obj.ptr_obj);
    if (!is_nil_expr(split))
      return convert_ast(address_of2tc(obj.type, split));

    // This might be a composite index/member/blah chain
    expr2tc offs = compute_pointer_offset(obj.ptr_obj);
    expr2tc base = get_base_object(obj.ptr_obj);

    expr2tc addrof = address_of2tc(obj.type, base);
    smt_astt a = convert_ast(addrof);

    /* constant 1 refers to member 'pointer_offset' of 'pointer_struct' */
    // Update pointer offset to offset to that field.
    return a->update(this, convert_ast(offs), 1);
  }

  if (is_symbol2t(obj.ptr_obj))
  {
    const symbol2t &symbol = to_symbol2t(obj.ptr_obj);

    const typet *t = nullptr;
    if (const symbolt *s = ns.lookup(symbol.thename))
      t = &s->get_type();

    return convert_identifier_pointer(obj.ptr_obj, symbol.get_symbol_name(), t);
  }

  if (is_constant_string2t(obj.ptr_obj))
  {
    // XXXjmorse - we should avoid encoding invalid characters in the symbol,
    // but this works for now.
    const constant_string2t &str = to_constant_string2t(obj.ptr_obj);
    std::string identifier =
      "address_of_str_const(" + str.value.as_string() + ")";

    // XXX Oh look -- this is vulnerable to the poison null byte.
    std::replace(identifier.begin(), identifier.end(), '\0', '_');

    return convert_identifier_pointer(obj.ptr_obj, identifier, nullptr);
  }

  if (is_constant_array2t(obj.ptr_obj))
  {
    // This can occur (rather than being a constant string) when the C++
    // frontend performs const propagation in functions that pass around
    // character array references/pointers, but it drops some type information
    // along the way.
    // The pointer will remain consistent because any pointer taken to the
    // same constant array will be picked up in the expression cache
    static unsigned int constarr_num = 0;
    std::stringstream ss;
    ss << "address_of_arr_const(" << constarr_num++ << ")";
    return convert_identifier_pointer(obj.ptr_obj, ss.str(), nullptr);
  }

  if (is_if2t(obj.ptr_obj))
  {
    // We can't nondeterministically take the address of something; So instead
    // rewrite this to be if (cond) ? &a : &b;.

    const if2t &ifval = to_if2t(obj.ptr_obj);

    expr2tc addrof1 = address_of2tc(obj.type, ifval.true_value);
    expr2tc addrof2 = address_of2tc(obj.type, ifval.false_value);
    expr2tc newif = if2tc(obj.type, ifval.cond, addrof1, addrof2);
    return convert_ast(newif);
  }

  if (is_typecast2t(obj.ptr_obj))
  {
    // Take the address of whatever's being cast. Either way, they all end up
    // being of a pointer_tuple type, so this should be fine.
    expr2tc tmp = address_of2tc(obj.type, to_typecast2t(obj.ptr_obj).from);
    return convert_ast(tmp);
  }

  log_error("Unrecognized address_of operand:\n{}", *expr);
  abort();
}

void smt_solver_baset::init_addr_space_array()
{
  addr_space_sym_num.back() = 1;

  type2tc ptr_int_type = ptraddr_type2(); /* CHERI-TODO */
  expr2tc zero_ptr_int = constant_int2tc(ptr_int_type, BigInt(0));
  expr2tc one_ptr_int = constant_int2tc(ptr_int_type, BigInt(1));
  expr2tc obj1_end_const =
    constant_int2tc(ptr_int_type, BigInt::power2m1(ptr_int_type->get_width()));

  expr2tc obj0_start = symbol2tc(ptr_int_type, "__ESBMC_ptr_obj_start_0");
  expr2tc obj0_end = symbol2tc(ptr_int_type, "__ESBMC_ptr_obj_end_0");

  assert_expr(equality2tc(obj0_start, zero_ptr_int));
  assert_expr(equality2tc(obj0_end, zero_ptr_int));

  expr2tc obj1_start = symbol2tc(ptr_int_type, "__ESBMC_ptr_obj_start_1");
  expr2tc obj1_end = symbol2tc(ptr_int_type, "__ESBMC_ptr_obj_end_1");

  assert_expr(equality2tc(obj1_start, one_ptr_int));
  assert_expr(equality2tc(obj1_end, obj1_end_const));

  expr2tc addr0_tuple = constant_struct2tc(
    addr_space_type, std::vector<expr2tc>{obj0_start, obj0_end});
  assert_expr(equality2tc(
    symbol2tc(addr_space_type, "__ESBMC_ptr_addr_range_0"), addr0_tuple));

  expr2tc addr1_tuple = constant_struct2tc(
    addr_space_type, std::vector<expr2tc>{obj1_start, obj1_end});
  assert_expr(equality2tc(
    symbol2tc(addr_space_type, "__ESBMC_ptr_addr_range_1"), addr1_tuple));

  bump_addrspace_array(pointer_logic.back().get_null_object(), addr0_tuple);
  bump_addrspace_array(pointer_logic.back().get_invalid_object(), addr1_tuple);

  const struct_type2t &ptr_struct = to_struct_type(pointer_struct);

  std::vector<expr2tc> null_members = {
    constant_int2tc(ptr_struct.members[0], 0),
    constant_int2tc(ptr_struct.members[1], 0),
  };
  std::vector<expr2tc> inv_members = {
    constant_int2tc(ptr_struct.members[0], 1),
    constant_int2tc(ptr_struct.members[1], 0),
  };
  if (config.ansi_c.cheri)
  {
    null_members.emplace_back(constant_int2tc(ptr_struct.members[2], 0));
    /* same as NULL capability */
    inv_members.emplace_back(constant_int2tc(ptr_struct.members[2], 0));
  }
  expr2tc null_ptr_tuple = constant_struct2tc(pointer_struct, null_members);
  expr2tc invalid_ptr_tuple = constant_struct2tc(pointer_struct, inv_members);

  null_ptr_ast = convert_ast(null_ptr_tuple);
  invalid_ptr_ast = convert_ast(invalid_ptr_tuple);

  // Give value to 'NULL', 'INVALID' symbols
  assert_expr(equality2tc(symbol2tc(pointer_struct, "NULL"), null_ptr_tuple));
  assert_expr(
    equality2tc(symbol2tc(pointer_struct, "INVALID"), invalid_ptr_tuple));

  addr_space_data.back()[0] = false;
  addr_space_data.back()[1] = false;
}

static expr2tc addrspace_array(unsigned int version, unsigned int member)
{
  return symbol2tc(
    array_type2tc(ptraddr_type2(), expr2tc(), true),
    std::string(
      member ? "__ESBMC_addrspace_end_" : "__ESBMC_addrspace_start_") +
      std::to_string(version));
}

static expr2tc range_member(const expr2tc &range, unsigned int member)
{
  if (is_constant_struct2t(range))
    return to_constant_struct2t(range).datatype_members[member];
  const struct_type2t &t = to_struct_type(range->type);
  return member2tc(t.members[member], range, t.member_names[member]);
}

static expr2tc tuple_addrspace_array(const type2tc &type, unsigned int version)
{
  return symbol2tc(type, "__ESBMC_addrspace_arr_" + std::to_string(version));
}

/* array_convt, which encodes arrays itself, walks its arrays while it converts
 * an index, so a store converted then -- one registering an object does --
 * would add an array under it. There the address space stays one array of
 * ranges, stored when an object is registered, in the tuple flattener's own
 * array_convt. */
bool smt_solver_baset::eager_addrspace() const
{
  return dynamic_cast<array_convt *>(array_api) != nullptr;
}

static expr2tc tuple_addrspace_store(
  const type2tc &arr_type,
  unsigned int version,
  unsigned int idx,
  const expr2tc &range,
  const type2tc &machine_ptr)
{
  return equality2tc(
    tuple_addrspace_array(arr_type, version),
    with2tc(
      arr_type,
      tuple_addrspace_array(arr_type, version - 1),
      constant_int2tc(machine_ptr, BigInt(idx)),
      range));
}

void smt_solver_baset::bump_addrspace_array(
  unsigned int idx,
  const expr2tc &val)
{
  const unsigned int version = ++addr_space_sym_num.back();
  if (eager_addrspace())
    convert_assign(tuple_addrspace_store(
      addr_space_arr_type, version, idx, val, machine_ptr));
  else
    addrspace_stores.push_back({version, idx, val, ctx_level, std::nullopt});
  if (base_addrspace_read_at)
    tie_base_addrspace(idx, val, may_assert_lazily());
}

void smt_solver_baset::assert_addrspace_stores(unsigned int version)
{
  /* Bitwuzla reads a start/end array pair by a symbolic object about 5x slower
   * than one array of ranges once a formula registers some 45 objects, and
   * faster below that (#10797). The choice holds from the first read on. */
  if (!tuple_addrspace)
    tuple_addrspace = addr_space_data.back().size() >= 45;
  // Indexed: converting a store must not invalidate the walk.
  for (size_t i = 0; i < addrspace_stores.size(); i++)
  {
    addrspace_storet &s = addrspace_stores[i];
    if (s.version > version || s.asserted_at)
      continue;
    if (*tuple_addrspace)
      convert_assign(tuple_addrspace_store(
        addr_space_arr_type, s.version, s.idx, s.range, machine_ptr));
    else
    {
      expr2tc obj = constant_int2tc(machine_ptr, BigInt(s.idx));
      for (unsigned int m = 0; m < 2; m++)
      {
        expr2tc old_arr = addrspace_array(s.version - 1, m);
        expr2tc store =
          with2tc(old_arr->type, old_arr, obj, range_member(s.range, m));
        convert_assign(equality2tc(addrspace_array(s.version, m), store));
      }
    }
    s.asserted_at = ctx_level;
  }
}

expr2tc smt_solver_baset::addrspace_read(
  unsigned int version,
  unsigned int member,
  const expr2tc &obj)
{
  lay_out_objects();
  if (!base_addrspace_read_at)
    base_addrspace_read_at = ctx_level;
  if (!eager_addrspace())
    assert_addrspace_stores(version);
  if (eager_addrspace() || *tuple_addrspace)
  {
    const struct_type2t &as = to_struct_type(addr_space_type);
    return member2tc(
      as.members[member],
      index2tc(
        addr_space_type,
        tuple_addrspace_array(addr_space_arr_type, version),
        obj),
      as.member_names[member]);
  }
  return index2tc(ptraddr_type2(), addrspace_array(version, member), obj);
}

void smt_solver_baset::tie_base_addrspace(
  unsigned int idx,
  const expr2tc &val,
  bool lazily)
{
  expr2tc obj = constant_int2tc(machine_ptr, BigInt(idx));
  for (unsigned int m = 0; m < 2; m++)
  {
    expr2tc tie =
      equality2tc(addrspace_read(base_addrspace, m, obj), range_member(val, m));
    if (lazily)
      lazy_ties.push_back({tie, ctx_level, std::nullopt});
    else
      assert_expr(tie);
  }
}

bool smt_solver_baset::assert_lazy_ties()
{
  bool asserted = false;
  for (lazy_tiet &t : lazy_ties)
  {
    if (t.asserted_at)
      continue;
    assert_expr(t.tie);
    t.asserted_at = ctx_level;
    asserted = true;
  }
  return asserted;
}

void smt_solver_baset::tie_base_addrspace_to_invalid()
{
  if (invalid_tied_at)
    return;
  invalid_tied_at = ctx_level;
  tie_base_addrspace(
    pointer_logic.back().get_invalid_object(),
    symbol2tc(addr_space_type, "__ESBMC_ptr_addr_range_1"),
    false);
}

unsigned int smt_solver_baset::cur_addrspace() const
{
  return addr_space_sym_num.back();
}
