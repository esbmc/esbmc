#include <algorithm>
#include <cassert>
#include <numeric>
#include <langapi/language_util.h>
#include <pointer-analysis/dereference.h>
#include <pointer-analysis/value_set.h>
#include <sstream>
#include <util/arith/arith_tools.h>
#include <util/expr/base_type.h>
#include <util/lang/c_misc.h>
#include <util/lang/c_types.h>
#include <util/config/config.h>
#include <util/symtab/cprover_prefix.h>
#include <util/expr/expr_util.h>
#include <util/base/i2string.h>
#include <irep2/irep2.h>
#include <irep2/irep2_utils.h>
#include <util/message/format.h>
#include <util/irep/migrate.h>
#include <util/base/prefix.h>
#include <util/symtab/pretty.h>
#include <util/symtab/rename.h>
#include <util/irep/std_expr.h>
#include <util/expr/type_byte_size.h>

thread_local unsigned int dereferencet::invalid_counter = 0;

void dereferencet::reset_object_counter()
{
  invalid_counter = 0;
}

// Look for the base of an expression such as &a->b[1];, where all we're doing
// is performing some pointer arithmetic, rather than actually performing some
// dereference operation.
// Index of the widest member, so that a write through a union built over a
// byte array reaches every byte (#10939, #11013). The union is non-empty.
static size_t widest_union_member(const union_type2t &uniontype)
{
  size_t widest = 0;
  for (size_t i = 1; i < uniontype.members.size(); i++)
    if (
      type_byte_size_bits(uniontype.members[i]) >
      type_byte_size_bits(uniontype.members[widest]))
      widest = i;
  return widest;
}

static inline expr2tc get_base_dereference(const expr2tc &e)
{
  // XXX -- do we need to consider if2t's? And how?
  if (is_member2t(e))
  {
    return get_base_dereference(to_member2t(e).source_value);
  }
  if (is_index2t(e) && is_pointer_type(to_index2t(e).source_value))
  {
    return e;
  }
  else if (is_index2t(e))
  {
    return get_base_dereference(to_index2t(e).source_value);
  }
  else if (is_dereference2t(e))
  {
    return to_dereference2t(e).value;
  }
  else
  {
    return expr2tc();
  }
}

static inline expr2tc replace_dyn_offset_with_zero(const expr2tc &e)
{
  // Knowing the offset value is important when we try to
  // extract a value that is not aligned to a byte (e.g., suppose we have
  // a struct {unsigned field1 : 7; unsigned field2 : 10}, and to correctly
  // extract field2 we need to extract 3 bytes as field2 spans over 3 bytes
  // of the struct). Otherwise, the total number of bytes is completely
  // defined by its type size (i.e., type_byte_size_bits). If we are dealing
  // with a dynamic offset, we can make some reasonable assumptions.
  // Since the symbolic part of the dynamic_offset cannot encode an address
  // of a bit-field, we can safely assume that it is always aligned to a byte,
  // and we can replace the symbolic part with 0, thus obtaining the constant
  // offset to the field within the inner-most struct.
  // And this is all that's required to correctly calculate the number of bytes
  // occupied by a bit-field member.

  if (is_add2t(e))
    return add2tc(
      e->type,
      replace_dyn_offset_with_zero(to_add2t(e).side_1),
      replace_dyn_offset_with_zero(to_add2t(e).side_2));

  if (is_sub2t(e))
    return sub2tc(
      e->type,
      replace_dyn_offset_with_zero(to_sub2t(e).side_1),
      replace_dyn_offset_with_zero(to_sub2t(e).side_2));

  if (is_mul2t(e))
    return mul2tc(
      e->type,
      replace_dyn_offset_with_zero(to_mul2t(e).side_1),
      replace_dyn_offset_with_zero(to_mul2t(e).side_2));

  if (is_div2t(e))
    return div2tc(
      e->type,
      replace_dyn_offset_with_zero(to_div2t(e).side_1),
      replace_dyn_offset_with_zero(to_div2t(e).side_2));

  if (is_pointer_offset2t(e))
    return gen_long(e->type, 0);

  if (is_constant_int2t(e))
    return e;

  // If it is none of the above, just return 0
  return gen_long(e->type, 0);
}

bool dereferencet::has_dereference(const expr2tc &expr)
{
  if (is_nil_expr(expr))
    return false;

  // Check over each operand,
  bool result = false;
  expr->foreach_operand([&result](const expr2tc &e) {
    if (has_dereference(e))
      result = true;
  });

  // If a derefing operand is found, return true.
  if (result == true)
    return true;

  if (
    is_dereference2t(expr) ||
    (is_index2t(expr) && is_pointer_type(to_index2t(expr).source_value)))
    return true;

  return false;
}

const expr2tc &dereferencet::get_symbol(const expr2tc &expr)
{
  if (is_member2t(expr))
    return get_symbol(to_member2t(expr).source_value);
  if (is_index2t(expr))
    return get_symbol(to_index2t(expr).source_value);

  return expr;
}

/************************* Expression decomposing code ************************/

static expr2tc distribute_steps_over_if(const expr2tc &e);

/// Records what a forall2t/exists2t binds while its body is walked, so the
/// index fold in dereference_expr_nonscalar leaves the bound variable alone:
/// the rename callback carries no quantifier context and would substitute the
/// like-named program variable's SSA value (rename_quantified guards the same
/// concern at the renaming layer, #7024). Constructing one over any other
/// expression does nothing.
class dereferencet::quantifier_scopet
{
public:
  quantifier_scopet(dereferencet &deref, const expr2tc &expr) : deref(deref)
  {
    if (!is_forall2t(expr) && !is_exists2t(expr))
      return;

    /* Reached through a pointer -- `void *q = &i; __ESBMC_forall(q, ...
     * p->buf[i] ...)` -- the binder reads as `q` while binding `i`, so there
     * is no name to exclude and the whole body has to stay out of the fold. */
    name = quantifier_direct_bound_name(
      is_forall2t(expr) ? to_forall2t(expr).side_1 : to_exists2t(expr).side_1);
    active = true;
    if (name.empty())
      deref.opaque_binders++;
    else
      deref.quantifier_bound_vars.insert(name);
  }

  quantifier_scopet(const quantifier_scopet &) = delete;
  quantifier_scopet &operator=(const quantifier_scopet &) = delete;

  ~quantifier_scopet()
  {
    if (!active)
      return;
    if (name.empty())
    {
      deref.opaque_binders--;
      return;
    }
    // erase(iterator), not erase(key): an inner scope that rebound the same
    // name must not drop the outer scope's entry too.
    auto it = deref.quantifier_bound_vars.find(name);
    if (it != deref.quantifier_bound_vars.end())
      deref.quantifier_bound_vars.erase(it);
  }

private:
  dereferencet &deref;
  irep_idt name;
  bool active = false;
};

bool dereferencet::mentions_bound_var(const expr2tc &expr) const
{
  if (quantifier_bound_vars.empty() || is_nil_expr(expr))
    return false;
  if (is_symbol2t(expr))
    return quantifier_bound_vars.count(to_symbol2t(expr).thename) != 0;
  bool found = false;
  expr->foreach_operand([this, &found](const expr2tc &e) {
    if (!found)
      found = mentions_bound_var(e);
  });
  return found;
}

bool dereferencet::may_fold_index(const expr2tc &index) const
{
  return opaque_binders == 0 && !mentions_bound_var(index);
}

void dereferencet::dereference_expr(expr2tc &expr, guard2tc &guard, modet mode)
{
  if (!has_dereference(expr))
    return;

  switch (expr->expr_id)
  {
  case expr2t::and_id:
  case expr2t::or_id:
  case expr2t::implies_id:
  case expr2t::if_id:
    dereference_guard_expr(expr, guard, mode);
    break;

  case expr2t::address_of_id:
    dereference_addrof_expr(expr, guard, mode);
    break;

  case expr2t::dereference_id:
  {
    /* Interpret an actual dereference expression. First dereferences the
     * pointer expression, then dereferences the pointer itself, and stores the
     * result in 'expr'. */
    assert(is_dereference2t(expr));
    dereference2t &deref = to_dereference2t(expr);
    const expr2tc pointer = deref.value;
    // first make sure there are no dereferences in there
    dereference_expr(deref.value, guard, dereferencet::READ);

    source_pointer = pointer;
    expr2tc tmp_obj = deref.value;
    expr2tc result = dereference(tmp_obj, deref.type, guard, mode, expr2tc());
    expr = result;
    break;
  }

  case expr2t::index_id:
  case expr2t::member_id:
  {
    // Index/member ops applied on top of a dereference: resolve the chain
    // to a single dereference at the accumulated offset.

    // A conditional inside the chain -- `(c ? *ra : *rb).x` -- must be lifted
    // out first. The walk below accumulates the offset from the whole
    // expression, which it cannot do across an `if`; pushing the steps into
    // the arms gives each one a complete access path (#6717).
    expr2tc lifted = distribute_steps_over_if(expr);
    if (is_if2t(lifted))
    {
      expr = resolve_nonscalar_if(lifted, guard, mode);
      break;
    }

    expr2tc res = dereference_expr_nonscalar(expr, guard, mode, expr);

    // If a dereference successfully occurred, replace expr at this level.
    // XXX -- explain this better.
    if (!is_nil_expr(res))
      expr = res;
    break;
  }

  case expr2t::forall_id:
  case expr2t::exists_id:
  default:
  {
    // Recurse over the operands
    quantifier_scopet scope(*this, expr);
    expr->Foreach_operand([this, &guard, &mode](expr2tc &e) {
      if (is_nil_expr(e))
        return;
      dereference_expr(e, guard, mode);
    });
    break;
  }
  }
}

void dereferencet::dereference_guard_expr(
  expr2tc &expr,
  guard2tc &guard,
  modet mode)
{
  if (is_and2t(expr) || is_or2t(expr) || is_implies2t(expr))
  {
    // If this is an and or or expression, then if the first operand short
    // circuits the truth of the expression, then we shouldn't evaluate the
    // second expression. That means that the dereference assertions in the
    // 2nd should be guarded with the fact that the first operand didn't short
    // circuit. `a => b` reads b only under a, as `a && b` does (#10941).
    assert(is_bool_type(expr));

    // Save the guard so we can restore it afterwards.
    guard2tc old_guards(guard);

    expr->Foreach_operand([this, &guard, &expr](expr2tc &op) {
      assert(is_bool_type(op));

      // Handle any dereferences in this operand
      if (has_dereference(op))
        dereference_expr(op, guard, dereferencet::READ);

      // Guard the next operand against this operand short circuiting us.
      if (is_or2t(expr))
      {
        expr2tc tmp = not2tc(op);
        guard.add(tmp);
      }
      else
      {
        guard.add(op);
      }
    });

    // Reset guard to where it was.
    guard = std::move(old_guards);
    return;
  }

  assert(is_if2t(expr));
  // Only one side of this if gets evaluated according to the condition, which
  // means that pointer dereference assertion failures should have the
  // relevant guard applied. This makes sure they don't fire even when their
  // expression isn't evaluated.
  if2t &ifref = to_if2t(expr);
  dereference_expr(ifref.cond, guard, dereferencet::READ);

  bool o1 = has_dereference(ifref.true_value);
  bool o2 = has_dereference(ifref.false_value);

  if (o1)
  {
    guard2tc old_guards(guard);
    guard.add(ifref.cond);
    dereference_expr(ifref.true_value, guard, mode);
    guard = std::move(old_guards);
  }

  if (o2)
  {
    guard2tc old_guards(guard);
    expr2tc tmp = not2tc(ifref.cond);
    guard.add(tmp);
    dereference_expr(ifref.false_value, guard, mode);
    guard = std::move(old_guards);
  }

  return;
}

/* \p ptr_obj's address as \p base plus its byte offset: essentially pointer
 * arithmetic. */
static expr2tc
byte_address(const expr2tc &ptr_obj, const expr2tc &base, const type2tc &type)
{
  expr2tc offs = compute_pointer_offset(ptr_obj);
  assert(
    !is_nil_expr(offs) &&
    "Pointer offset of index/member combination should be valid int");
  offs = typecast2tc(pointer_type2(), offs);

  expr2tc output = typecast2tc(pointer_type2tc(get_uint8_type()), base);
  output = add2tc(output->type, output, offs);
  return typecast2tc(type, output);
}

/* Turn each `.*` step of an address over a dereference into the member it
 * selects, so that `&(p->*pm).f` is pointer arithmetic on p as `&p->m.f` is.
 * Dereferencing p in place would put a conditional over its targets under the
 * address (#13328). `p->*pm` still requires an object at p, so the dereference
 * is made for its claims. Returns whether \p expr has such a step. */
bool dereferencet::resolve_ptr_mem_steps(
  expr2tc &expr,
  guard2tc &guard,
  modet mode)
{
  if (!has_dereference(expr))
    return false;

  if (is_member2t(expr))
    return resolve_ptr_mem_steps(to_member2t(expr).source_value, guard, mode);
  if (is_index2t(expr))
    return resolve_ptr_mem_steps(to_index2t(expr).source_value, guard, mode);
  if (!is_ptr_mem2t(expr))
    return false;

  ptr_mem2t &ptr_mem = to_ptr_mem2t(expr);
  if (!resolve_ptr_mem_steps(ptr_mem.source_value, guard, mode))
  {
    expr2tc object = ptr_mem.source_value;
    dereference_expr(object, guard, mode);
  }
  dereference_expr(ptr_mem.member_pointer, guard, dereferencet::READ);
  dereference_callback.resolve_ptr_mem(expr);
  return true;
}

void dereferencet::dereference_addrof_expr(
  expr2tc &expr,
  guard2tc &guard,
  modet mode)
{
  // Crazy combinations of & and * that don't actually lead to a deref:

  // turn &*p to p
  // this has *no* side effect!
  address_of2t &addrof = to_address_of2t(expr);

  if (is_dereference2t(addrof.ptr_obj))
  {
    dereference2t &deref = to_dereference2t(addrof.ptr_obj);
    expr2tc result = deref.value;

    if (result->type != expr->type)
      result = typecast2tc(expr->type, result);

    expr = result;
  }
  else
  {
    // This might, alternately, be a chain of member and indexes applied to
    // a dereference. In which case what we're actually doing is computing
    // some pointer arith, manually.
    resolve_ptr_mem_steps(addrof.ptr_obj, guard, mode);
    expr2tc base = get_base_dereference(addrof.ptr_obj);
    if (!is_nil_expr(base))
    {
      //  We have a base. There may be additional dereferences in it.
      dereference_expr(base, guard, mode);
      if (!address_in_one_object(expr, base))
        expr = byte_address(addrof.ptr_obj, base, expr->type);
    }
    else
    {
      // It's not something that we can simplify from &foo->bar[baz] to not have
      // a dereference, but might still contain a dereference.
      dereference_expr(addrof.ptr_obj, guard, mode);
    }
  }

  // We modified this expression, but, we might have injected some pointer
  // arithmetic that contains another dereference. So we need to re-deref this
  // new expression.
  dereference_expr(expr, guard, mode);
}

/* The member/index chain \p e with its innermost dereference replaced by
 * \p object; nil if \p e indexes a pointer. */
static expr2tc rebase_on_object(const expr2tc &e, const expr2tc &object)
{
  if (is_dereference2t(e))
    return object;
  if (is_member2t(e))
  {
    const member2t &m = to_member2t(e);
    expr2tc source = rebase_on_object(m.source_value, object);
    return is_nil_expr(source) ? source : member2tc(e->type, source, m.member);
  }
  if (is_index2t(e) && !is_pointer_type(to_index2t(e).source_value))
  {
    const index2t &i = to_index2t(e);
    expr2tc source = rebase_on_object(i.source_value, object);
    return is_nil_expr(source) ? source : index2tc(e->type, source, i.index);
  }
  return expr2tc();
}

/* When \p base can only point at the start of one object of its pointee type,
 * or be null, &base->arr[k] is &object.arr[k]. Keeping that form, not byte
 * arithmetic, keeps the member in the value set (#10063). Taking an address
 * dereferences nothing, so no claim is made. */
bool dereferencet::address_in_one_object(expr2tc &expr, const expr2tc &base)
{
  if (!is_pointer_type(base))
    return false;
  value_setst::valuest targets;
  dereference_callback.points_to(base, targets);
  expr2tc object;
  bool may_be_null = false;
  for (const expr2tc &target : targets)
  {
    if (!is_object_descriptor2t(target))
      return false;
    const object_descriptor2t &o = to_object_descriptor2t(target);
    // Only NULL itself: NULL plus an offset (container_of on a null list
    // node) is not == NULL and would take the object's arm.
    if (
      !is_constant_int2t(o.offset) ||
      !to_constant_int2t(o.offset).value.is_zero())
      return false;
    if (is_null_object2t(o.object))
    {
      may_be_null = true;
      continue;
    }
    if (
      !is_nil_expr(object) ||
      !base_type_eq(o.object->type, to_pointer_type(base->type).subtype, ns))
      return false;
    object = o.object;
  }
  if (is_nil_expr(object))
    return false;

  const expr2tc orig_ptr_obj = to_address_of2t(expr).ptr_obj;
  expr2tc ptr_obj = rebase_on_object(orig_ptr_obj, object);
  if (is_nil_expr(ptr_obj))
    return false;
  expr2tc address = address_of2tc(ptr_obj->type, ptr_obj);
  if (address->type != expr->type)
    address = typecast2tc(expr->type, address);
  // A null base (e.g. a failed malloc) keeps its arithmetic, on NULL itself,
  // so its value-set entry stays apart from the object's.
  if (may_be_null)
  {
    const expr2tc null_ptr = symbol2tc(base->type, "NULL");
    address = if2tc(
      expr->type,
      equality2tc(base, null_ptr),
      byte_address(orig_ptr_obj, null_ptr, expr->type),
      address);
  }
  expr = address;
  return true;
}

/* Once per type: this fires on every access, so a program that reads a packed
 * struct in a loop otherwise buries its own output. */
static void warn_unchecked_packed_alignment(const type2tc &structure)
{
  static std::set<irep_idt> reported;
  irep_idt name = struct_union_name(structure);
  if (reported.insert(name).second)
    log_warning(
      "not checking alignment for access to packed {} {}",
      get_type_id(*structure),
      name.as_string());
}

static bool is_aligned_member(const expr2tc &expr, const namespacet &ns)
{
  if (!is_member2t(expr))
    return false;

  const expr2tc &structure = to_member2t(expr).source_value;

  if (struct_union_packed(structure->type))
  {
    /* Very (too?) conservative approach: all members of packed structures are
     * to be accessed in a known-unaligned way. Note, that's not true for
     * GCC/Clang: if they can prove some member is always aligned, they'll use
     * the faster instructions on aligned pointers. */
    return false;
  }

  /* `#pragma pack(n)` leaves members at offsets that need not respect their own
   * type's alignment, and the compiler emits an unaligned access for those, so
   * a direct member read is not a misalignment. Unions place every member at
   * offset 0, so only structs can under-align one.
   *
   * TODO: For a non-packed struct this holds only for non-padding members, as
   *       padding is not actually a member. We just treat it as one. */
  if (!is_struct_type(structure->type))
    return true;

  const member2t &member = to_member2t(expr);
  const BigInt offset =
    member_offset_bits(structure->type, member.member, &ns) / 8;
  return offset % alignment(migrate_type_back(member.type), ns) == 0;
}

/// Push member/index steps inside a conditional, so `(c ? a : b).f` becomes
/// `c ? a.f : b.f`. Returns \p e unchanged when there is no conditional to
/// lift. Both forms denote the same object; the rewrite only moves the
/// selection outside the access path.
static expr2tc distribute_steps_over_if(const expr2tc &e)
{
  if (is_member2t(e))
  {
    const member2t &m = to_member2t(e);
    expr2tc src = distribute_steps_over_if(m.source_value);
    if (is_if2t(src))
    {
      const if2t &i = to_if2t(src);
      return if2tc(
        e->type,
        i.cond,
        member2tc(e->type, i.true_value, m.member),
        member2tc(e->type, i.false_value, m.member));
    }
    return src == m.source_value ? e : member2tc(e->type, src, m.member);
  }

  if (is_index2t(e))
  {
    const index2t &idx = to_index2t(e);
    expr2tc src = distribute_steps_over_if(idx.source_value);
    if (is_if2t(src))
    {
      const if2t &i = to_if2t(src);
      return if2tc(
        e->type,
        i.cond,
        index2tc(e->type, i.true_value, idx.index),
        index2tc(e->type, i.false_value, idx.index));
    }
    return src == idx.source_value ? e : index2tc(e->type, src, idx.index);
  }

  return e;
}

/// Resolve each arm of a lifted conditional access path under the condition
/// that selects it, so a dereference failure in one arm cannot fire when the
/// other is taken. Arms that need no dereferencing are kept as they are.
expr2tc dereferencet::resolve_nonscalar_if(
  const expr2tc &expr,
  guard2tc &guard,
  modet mode)
{
  const if2t &ifref = to_if2t(expr);

  auto resolve_arm =
    [this, &guard, &mode](const expr2tc &arm, const expr2tc &cond) {
      guard2tc saved(guard);
      guard.add(cond);
      expr2tc copy = arm;
      expr2tc res = dereference_expr_nonscalar(copy, guard, mode, copy);
      guard = std::move(saved);
      return is_nil_expr(res) ? arm : res;
    };

  expr2tc t = resolve_arm(ifref.true_value, ifref.cond);
  expr2tc f = resolve_arm(ifref.false_value, not2tc(ifref.cond));
  return if2tc(expr->type, ifref.cond, t, f);
}

expr2tc dereferencet::dereference_expr_nonscalar(
  expr2tc &expr,
  guard2tc &guard,
  modet mode,
  const expr2tc &base)
{
  switch (expr->expr_id)
  {
  case expr2t::dereference_id:
  {
    /* The first expression we're called with is index2t or member2t.
     * Thus, expr differs from base. */
    assert(expr != base);
    dereference2t &deref = to_dereference2t(expr);
    const expr2tc pointer = deref.value;
    source_pointer = pointer;

    // Check that either the base type that these steps are applied to matches
    // the type of the object we're wrapping in these steps. It's a type error
    // if there isn't a match.
    type2tc base_of_steps_type = ns.follow(expr->type);
    if (!dereference_type_compare(expr, base_of_steps_type))
    {
      // The base types are incompatible.
      bad_base_type_failure(
        guard, get_type_id(*expr->type), get_type_id(*base_of_steps_type));
      return expr2tc();
    }

    // Determine offset accumulated to this point (in bits)
    expr2tc offset_to_scalar = compute_pointer_offset_bits(base, &ns);
    simplify(offset_to_scalar);

    // first make sure there are no dereferences in there
    dereference_expr(deref.value, guard, dereferencet::READ);

    source_pointer = pointer;
    return dereference(deref.value, base->type, guard, mode, offset_to_scalar);
  }

  case expr2t::typecast_id:
    // Just blast straight through
    return dereference_expr_nonscalar(
      to_typecast2t(expr).from, guard, mode, base);

  case expr2t::member_id:
  {
    member2t &member = to_member2t(expr);
    expr2tc &structure = member.source_value;
    if (
      !options.get_bool_option("no-align-check") && !mode.unaligned &&
      !is_aligned_member(expr, ns))
    {
      warn_unchecked_packed_alignment(structure->type);
      mode.unaligned = true;
    }
    return dereference_expr_nonscalar(structure, guard, mode, base);
  }

  case expr2t::index_id:
  {
    index2t &index = to_index2t(expr);
    dereference_expr(index.index, guard, dereferencet::READ);

    /* Now free of dereferences, fold in any value symex already knows for
     * the index (e.g. an array index stored in a struct field): a constant
     * index keeps this access on the constant-offset path, which produces a
     * member/index reference. A symbolic index degenerates to a whole-object
     * byte_extract/byte_update that constant propagation cannot see through:
     * the assignment drops the object's recorded constant, later guards over
     * it become undecidable and loops unwind to the bound (#7311).
     *
     * may_fold_index keeps quantified indices out: the rename callback would
     * replace a bound symbol with the like-named program variable's SSA
     * value, collapsing the quantified body to a constant (#7024 shape). */
    if (!is_constant_int2t(index.index) && may_fold_index(index.index))
    {
      dereference_callback.rename(index.index);
      simplify(index.index);
    }
    return dereference_expr_nonscalar(index.source_value, guard, mode, base);
  }

  case expr2t::constant_union_id:
  {
    constant_union2t &u = to_constant_union2t(expr);
    /* In the frontend (until the SMT counter-example), constant union
     * expressions should have a single initializer expression, see also the
     * comment for constant_union2t in <irep2/itep2_expr.h>. */
    assert(u.datatype_members.size() <= 1);
    assert(!is_write(mode));
    // A member-less union's constant holds nothing to dereference (#7498).
    if (u.datatype_members.empty())
      return expr2tc();
    return dereference_expr_nonscalar(
      u.datatype_members.front(), guard, mode, base);
  }

  case expr2t::ptr_mem_id:
  {
    // Which member this selects, and so its offset, is only known once symex
    // resolves it: dereference the object in place, not through the chain.
    ptr_mem2t &ptr_mem = to_ptr_mem2t(expr);
    dereference_expr(ptr_mem.source_value, guard, mode);
    dereference_expr(ptr_mem.member_pointer, guard, dereferencet::READ);
    return expr2tc();
  }

  default:
    break;
  }

  // A constant aggregate built around dereferences, as Kani inlines a closure's
  // environment into a quantifier (#11476), is a value: its dereferences are
  // reads, resolved in place, and none is at the bottom of this.
  if (is_constant_expr(expr) && has_dereference(expr))
  {
    expr->Foreach_operand([this, &guard](expr2tc &op) {
      dereference_expr(op, guard, dereferencet::READ);
    });
    return expr2tc();
  }

  // there should be no sudden transition back to scalars, except through
  // dereferences. Return nil to indicate that there was no dereference at
  // the bottom of this.
  assert(!is_scalar_type(expr));
  assert(is_constant_expr(expr) || is_symbol2t(expr));
  assert(!has_dereference(expr));

  return expr2tc();
}

/********************** Intermediate reference munging code *******************/

expr2tc dereferencet::dereference(
  const expr2tc &orig_src,
  const type2tc &to_type,
  const guard2tc &guard,
  modet mode,
  const expr2tc &lexical_offset)
{
  internal_items.clear();

  // Awkwardly, the pointer might not be of pointer type, for example with
  // nested dereferences that point at crazy locations. Happily this is not
  // a real problem: just cast to a pointer, and let the dereference handlers
  // cope with the fact that this expression doesn't point at anything. Of
  // course, if it does point at something, dereferencing continues.
  expr2tc src = orig_src;
  if (!is_pointer_type(orig_src))
    src = typecast2tc(pointer_type2tc(get_empty_type()), src);

  type2tc type = ns.follow(to_type);

  // collect objects src may point to
  value_setst::valuest points_to_set;

  dereference_callback.get_value_set(src, points_to_set);

  // now build big case split
  // only "good" objects

  /* If the value-set contains unknown or invalid, we cannot be sure it contains
   * all possible values and we have to add a fallback symbol in case all guards
   * evaluate to false. On the other hand when it is exhaustive, we only need to
   * encode (n-1) guards for the n values in the if-then-else chain below. This
   * is done by leaving 'value' initially empty.
   *
   * XXX fbrausse: get_value_set() should compute this information */
  bool known_exhaustive = true;
  for (const expr2tc &target : points_to_set)
    known_exhaustive &= !(is_unknown2t(target) || is_invalid2t(target));

  expr2tc value;
  if (!known_exhaustive)
    value = unresolved_value(src, lexical_offset, type, mode);

  const bool weak_target = has_weak_target(points_to_set, type);

  // Where p can land: every target build_reference_to() produced a guard for.
  expr2tc resolved = gen_false_expr();

  for (const expr2tc &target : points_to_set)
  {
    expr2tc new_value, pointer_guard;

    new_value = build_reference_to(
      target,
      mode,
      src,
      type,
      guard,
      lexical_offset,
      weak_target,
      pointer_guard);
    resolved = or2tc(resolved, pointer_guard);

    if (is_nil_expr(new_value))
      continue;

    assert(!is_nil_expr(pointer_guard));

    if (!dereference_type_compare(new_value, type))
    {
      guard2tc new_guard(guard);
      new_guard.add(pointer_guard);
      bad_base_type_failure(
        new_guard, get_type_id(*type), get_type_id(*new_value->type));
      continue;
    }

    // Chain a big if-then-else case.
    if (is_nil_expr(value))
      value = new_value;
    else
      value = if2tc(type, pointer_guard, new_value, value);
  }

  if (!known_exhaustive && (is_write(mode) || is_free(mode)))
    deref_invalid_ptr(src, guard, mode, resolved);
  null_offset_check(src, points_to_set, guard, mode);

  if (is_internal(mode))
  {
    // Deposit internal values with the caller, then clear.
    dereference_callback.dump_internal_state(internal_items);
    internal_items.clear();
  }
  else if (is_nil_expr(value))
  {
    /* Fallback if dereference failes entirely: to make this a valid formula,
     * return a failed symbol, so that this assignment gets a well typed free
     * value. */
    value = unresolved_value(src, lexical_offset, type, mode);
  }

  return value;
}

expr2tc dereferencet::unresolved_value(
  const expr2tc &src,
  const expr2tc &lexical_offset,
  const type2tc &type,
  modet mode)
{
  if (
    !is_read(mode) || !is_scalar_type(type) || !may_fold_index(src) ||
    !may_fold_index(lexical_offset) || contains_sideeffect(src) ||
    contains_sideeffect(lexical_offset))
    return make_failed_symbol(type);

  dereference_callbackt::read_locationt location{src, lexical_offset, type};
  dereference_callback.rename(location.pointer);
  if (!is_nil_expr(location.offset))
    dereference_callback.rename(location.offset);

  expr2tc *value = dereference_callback.unresolved_read(location);
  if (!value)
    return make_failed_symbol(type);
  if (is_nil_expr(*value))
    *value = make_failed_symbol(type);
  return *value;
}

expr2tc dereferencet::make_failed_symbol(const type2tc &out_type)
{
  type2tc the_type = out_type;

  symbolt symbol;
  symbol.id = "symex::invalid_object" + i2string(invalid_counter++);
  symbol.name = "invalid_object";
  set_symbol_type(symbol, the_type);

  // make it a lvalue, so we can assign to it
  symbol.lvalue = true;

  get_new_name(symbol, ns);

  symbolt *s = nullptr;
  new_context.move(symbol, s);
  assert(s != nullptr);

  // Due to migration hiccups, migration must occur after the symbol
  // appears in the symbol table.
  namespacet new_ns(new_context);
  const namespacet *old_ns = std::exchange(migrate_namespace_lookup, &new_ns);

  expr2tc value;
  migrate_expr(symbol_expr(*s), value);
  migrate_namespace_lookup = old_ns;

  return value;
}

/// The member of \p value at \p bits whose type is \p target, nil when there
/// is none or it is \p value itself.
static expr2tc member_subobject(
  const expr2tc &value,
  const BigInt &bits,
  const type2tc &target,
  const namespacet &ns)
{
  if (!is_struct_type(value) || base_type_eq(value->type, target, ns))
    return expr2tc();
  const struct_type2t &st = to_struct_type(value->type);
  try
  {
    for (size_t i = 0; i < st.members.size(); i++)
    {
      const BigInt off =
        member_offset_bits(value->type, st.member_names[i], &ns);
      const BigInt size = type_byte_size_bits(st.members[i], &ns);
      if (bits < off || bits >= off + size)
        continue;
      const expr2tc m = member2tc(st.members[i], value, st.member_names[i]);
      if (bits == off && base_type_eq(st.members[i], target, ns))
        return m;
      return member_subobject(m, bits - off, target, ns);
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

/// Split the member path \p path from \p type (as member_paths_of_type
/// spells it) at its one array of constant size into the members before it,
/// the array and the members within its element, with their bit offsets
/// \p base and \p within; false when the path crosses more than one array.
static bool split_member_path(
  const std::string &path,
  type2tc cur,
  const namespacet &ns,
  std::vector<std::pair<type2tc, irep_idt>> &outer,
  type2tc &array,
  std::vector<std::pair<type2tc, irep_idt>> &inner,
  BigInt &base,
  BigInt &within)
{
  try
  {
    for (size_t i = 0; i < path.size();)
    {
      if (path.compare(i, 2, "[]") == 0)
      {
        if (
          !is_nil_type(array) || !is_array_type(cur) ||
          !is_constant_int2t(to_array_type(cur).array_size))
          return false;
        array = cur;
        cur = to_array_type(cur).subtype;
        i += 2;
        continue;
      }
      if (!is_struct_type(cur))
        return false;
      const size_t end = path.find_first_of(".[", i + 1);
      const irep_idt name = path.substr(i + 1, end - i - 1);
      (is_nil_type(array) ? base : within) +=
        member_offset_bits(cur, name, &ns);
      const struct_type2t &st = to_struct_type(cur);
      const auto it =
        std::find(st.member_names.begin(), st.member_names.end(), name);
      const type2tc member = st.members[it - st.member_names.begin()];
      (is_nil_type(array) ? outer : inner).emplace_back(member, name);
      cur = member;
      i = end == std::string::npos ? path.size() : end;
    }
  }
  catch (const array_type2t::dyn_sized_array_excp &)
  {
    return false;
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
    return false;
  }
  return true;
}

/// Whether \p type holds an array of bytes, which may store an object of any
/// type (C11 6.5p7).
static bool has_byte_array(const type2tc &type, const namespacet &ns)
{
  const type2tc &t = ns.follow(type);
  if (is_array_type(t))
  {
    const type2tc &sub = ns.follow(to_array_type(t).subtype);
    return (is_bv_type(sub) && sub->get_width() == 8) || has_byte_array(sub, ns);
  }
  if (!is_struct_type(t))
    return false;
  for (const type2tc &m : to_struct_type(t).members)
    if (has_byte_array(m, ns))
      return true;
  return false;
}

/// The subobject of type \p target that the bit offset \p at addresses in
/// \p value, when all of them lie on one path through at most one array of
/// constant size and no union, and no byte array could store one elsewhere;
/// nil otherwise. \p lands receives whether \p at addresses one.
static expr2tc typed_subobject(
  const expr2tc &value,
  const expr2tc &at,
  const type2tc &target,
  const namespacet &ns,
  expr2tc &lands)
{
  if (
    !is_struct_type(value) || base_type_eq(value->type, target, ns) ||
    has_byte_array(value->type, ns))
    return expr2tc();
  const std::vector<std::string> paths =
    member_paths_of_type(value->type, target, ns);
  if (paths.size() != 1)
    return expr2tc();
  // Members before the array, the array, and members within its element.
  std::vector<std::pair<type2tc, irep_idt>> outer, inner;
  type2tc array;
  BigInt base = 0, within = 0;
  if (!split_member_path(
        paths.front(), value->type, ns, outer, array, inner, base, within))
    return expr2tc();

  const type2tc &t = at->type;
  expr2tc e = value;
  for (const auto &[type, name] : outer)
    e = member2tc(type, e, name);
  if (is_nil_type(array))
    lands = equality2tc(at, constant_int2tc(t, base));
  else
  {
    const array_type2t &a = to_array_type(array);
    const BigInt stride = type_byte_size_bits(a.subtype, &ns);
    const expr2tc first = constant_int2tc(t, base + within);
    const expr2tc rel = sub2tc(t, at, first);
    const expr2tc step = constant_int2tc(t, stride);
    const expr2tc index = div2tc(t, rel, step);
    lands = and2tc(
      greaterthanequal2tc(at, first),
      and2tc(
        equality2tc(modulus2tc(t, rel, step), gen_zero(t)),
        lessthan2tc(
          index,
          a.array_size->type == t ? a.array_size
                                  : typecast2tc(t, a.array_size))));
    e = index2tc(a.subtype, e, index);
  }
  for (const auto &[type, name] : inner)
    e = member2tc(type, e, name);
  return e;
}

void dereferencet::narrow_to_subobject(
  expr2tc &value,
  expr2tc &final_offset,
  const expr2tc &object_offset,
  const expr2tc &pointer_bits,
  const expr2tc &deref_expr,
  const expr2tc &lexical_offset,
  const guard2tc &guard)
{
  // Without bounds checks an index past a member's array reaches the rest of
  // the enclosing object, so the access must stay on the whole object.
  if (!is_pointer_type(deref_expr) || options.get_bool_option("no-bounds-check"))
    return;
  const type2tc &pointee = to_pointer_type(deref_expr->type).subtype;
  // The unknown-offset narrowing is sound only with its claim emitted.
  const bool claims =
    !options.get_bool_option("no-pointer-check") && !block_assertions;
  expr2tc sub;
  // A pointer to a member subobject reached through a member or index path
  // at a symbolic offset: the path stays inside that subobject, as an index
  // past one of its arrays leaves the array (C11 6.5.6p8) and is checked
  // there. Reading from the member spares a selection over every field of
  // the enclosing object.
  if (is_constant_int2t(object_offset))
  {
    if (is_nil_expr(lexical_offset) || is_constant_int2t(final_offset))
      return;
    sub = member_subobject(
      value, to_constant_int2t(object_offset).value * 8, pointee, ns);
  }
  // At an unknown offset, a struct lvalue can only access an object of its
  // own type (C11 6.5p7). When the object holds those along one path, access
  // that path at the element the offset selects, and claim the offset
  // selects one: a pointer of that type anywhere else is a type confusion
  // the byte-level read would have hidden.
  else if (claims && is_struct_type(ns.follow(pointee)))
  {
    expr2tc lands;
    sub = typed_subobject(value, pointer_bits, ns.follow(pointee), ns, lands);
    if (!is_nil_expr(sub))
    {
      guard2tc elsewhere(guard);
      elsewhere.add(not2tc(lands));
      dereference_failure(
        "pointer dereference",
        "struct pointer addresses no object of its type",
        elsewhere);
    }
  }
  if (is_nil_expr(sub))
    return;
  value = sub;
  final_offset = is_nil_expr(lexical_offset) ? gen_zero(final_offset->type)
                 : lexical_offset->type == final_offset->type
                   ? lexical_offset
                   : typecast2tc(final_offset->type, lexical_offset);
}

static bool is_vla(const array_type2t &arr)
{
  return !is_nil_expr(arr.array_size) && !is_constant_int2t(arr.array_size);
}

// Two declarators of `int (*)[n]` bind their own size symbols, yet the types
// are compatible: an array of non-constant size is compatible with any array
// of the same element type (C11 6.7.6.2p6).
static bool same_type_ignoring_vla_sizes(const type2tc &a, const type2tc &b)
{
  if (a == b)
    return true;

  if (is_pointer_type(a) && is_pointer_type(b))
    return same_type_ignoring_vla_sizes(
      to_pointer_type(a).subtype, to_pointer_type(b).subtype);

  if (!is_array_type(a) || !is_array_type(b))
    return false;

  const array_type2t &arr_a = to_array_type(a);
  const array_type2t &arr_b = to_array_type(b);
  const bool same_size = arr_a.size_is_infinite == arr_b.size_is_infinite &&
                         arr_a.array_size == arr_b.array_size;
  return (same_size || is_vla(arr_a) || is_vla(arr_b)) &&
         same_type_ignoring_vla_sizes(arr_a.subtype, arr_b.subtype);
}

static bool same_pointer_ignoring_vla_sizes(const type2tc &a, const type2tc &b)
{
  return is_pointer_type(a) && is_pointer_type(b) &&
         same_type_ignoring_vla_sizes(a, b);
}

// dt is a prefix of ot iff every member of dt matches the leading members of
// ot by both type and name.
static bool is_struct_prefix(const struct_type2t &dt, const struct_type2t &ot)
{
  if (ot.members.size() < dt.members.size())
    return false;

  for (size_t i = 0; i < dt.members.size(); ++i)
    if (
      dt.members[i] != ot.members[i] ||
      dt.member_names[i] != ot.member_names[i])
      return false;
  return true;
}

static bool has_field_at(
  const type2tc &t,
  const BigInt &offs_bits,
  const type2tc &target,
  const namespacet &ns);

static bool struct_has_field_at(
  const type2tc &t,
  const BigInt &offs_bits,
  const type2tc &target,
  const namespacet &ns)
{
  const type2tc layout = struct_layout(t);
  const struct_type2t &st = to_struct_type(layout);
  for (size_t i = 0; i < st.members.size(); i++)
  {
    const BigInt m_offs = member_offset_bits(t, st.member_names[i], &ns);
    if (
      offs_bits >= m_offs &&
      offs_bits < m_offs + type_byte_size_bits(st.members[i], &ns) &&
      has_field_at(st.members[i], offs_bits - m_offs, target, ns))
      return true;
  }
  return false;
}

static bool union_has_field_at(
  const type2tc &t,
  const BigInt &offs_bits,
  const type2tc &target,
  const namespacet &ns)
{
  for (const type2tc &m : to_union_type(t).members)
    if (
      offs_bits < type_byte_size_bits(m, &ns) &&
      has_field_at(m, offs_bits, target, ns))
      return true;
  return false;
}

// Whether an object of type t holds a field of exactly type target at
// offs_bits, through any nesting of structs, unions and constant-size arrays.
static bool has_field_at(
  const type2tc &t,
  const BigInt &offs_bits,
  const type2tc &target,
  const namespacet &ns)
{
  if (offs_bits == 0 && base_type_eq(t, target, ns))
    return true;
  if (has_struct_layout(t))
    return struct_has_field_at(t, offs_bits, target, ns);
  if (is_union_type(t))
    return union_has_field_at(t, offs_bits, target, ns);
  if (!is_array_type(t) || !is_constant_int2t(to_array_type(t).array_size))
    return false;
  const type2tc &sub = to_array_type(t).subtype;
  const BigInt sub_size = type_byte_size_bits(sub, &ns);
  return sub_size > 0 && offs_bits < type_byte_size_bits(t, &ns) &&
         has_field_at(sub, offs_bits % sub_size, target, ns);
}

// The union member a read of type at offset goes through. A member with a
// field of exactly that type there is preferred: reading through another
// member reinterprets the bytes, and a pointer rebuilt from an integer loses
// the object it points to (#9907). Otherwise, the first largest member.
static size_t select_union_member(
  const type2tc &union_type,
  const expr2tc &offset,
  const type2tc &type,
  const namespacet &ns)
{
  const union_type2t &uni_type = to_union_type(union_type);
  if (is_constant_int2t(offset))
    for (size_t i = 0; i < uni_type.members.size(); i++)
      if (
        has_field_at(
          uni_type.members[i], to_constant_int2t(offset).value, type, ns))
        return i;

  const BigInt union_total_size = type_byte_size(union_type);
  for (size_t i = 0; i < uni_type.members.size(); i++)
    if (type_byte_size(uni_type.members[i]) == union_total_size)
      return i;
  return SIZE_MAX;
}

bool dereferencet::dereference_type_compare(
  expr2tc &object,
  const type2tc &dereference_type) const
{
  const type2tc object_type = object->type;

  // Test for simple equality
  if (object->type == dereference_type)
    return true;

  if (same_pointer_ignoring_vla_sizes(object_type, dereference_type))
  {
    object = typecast2tc(dereference_type, object);
    return true;
  }

  if (
    same_function_pointer_ignoring_argument_names(
      object_type, dereference_type))
    return true;

  // Check for C++ subclasses; we can cast derived up to base safely.
  if (is_struct_type(object) && is_struct_type(dereference_type))
  {
    if (is_subclass_of(object->type, dereference_type, ns))
    {
      object = typecast2tc(dereference_type, object);
      return true;
    }
  }

  if (is_code_type(object) && is_code_type(dereference_type))
    return true;

  // check for struct prefixes

  type2tc ot_base(object_type), dt_base(dereference_type);

  base_type(ot_base, ns);
  base_type(dt_base, ns);

  if (is_struct_type(ot_base) && is_struct_type(dt_base))
  {
    if (is_struct_prefix(to_struct_type(dt_base), to_struct_type(ot_base)))
    {
      object = typecast2tc(dereference_type, object);
      return true; // ok, dt is a prefix of ot
    }
  }

  // really different

  return false;
}

/* The alignment in bits a read or write of @p type is checked against here, or
 * 0 when it is not checked: code, pointers and bit-fields are skipped, and a
 * vector's lanes are only checked at their own width (#7907). A whole struct
 * or union needs its own alignment, not its width (#11015). */
static BigInt checked_access_bits(const type2tc &type, const namespacet &ns)
{
  if (is_code_type(type) || is_pointer_type(type))
    return 0;
  if (is_complex_type(type))
    return checked_access_bits(to_complex_type(type).subtype, ns);
  if (is_struct_type(type) || is_union_type(type))
  {
    /* The symbol's type, as in object_base_alignment(): a union's `packed`
     * and a record's `#pragma pack(n)` do not survive migrate_type_back(). */
    const symbolt *sym = ns.lookup("tag-" + id2string(struct_union_name(type)));
    const typet legacy = sym ? sym->get_type() : migrate_type_back(type);
    const BigInt bits = ::alignment(legacy, ns) * 8;
    return bits > 8 ? bits : BigInt(0);
  }
  if (!(is_scalar_type(type) || is_vector_type(type)))
    return 0;
  const BigInt bits = type_byte_size_bits(type);
  return bits % 8 == 0 ? bits : BigInt(0);
}

void dereferencet::check_pointer_alignment(
  modet mode,
  const type2tc &type,
  const expr2tc &deref_expr,
  const guard2tc &guard,
  const expr2tc &what,
  bool weak_target)
{
  // Caller has already declared the access is known-unaligned (e.g.
  // member of a __attribute__((packed)) struct accessed through a
  // pointer such as `this`). dereference_expr_nonscalar() sets this
  // flag when walking into a packed-struct member; honour it here so
  // we mirror the suppression already done at the scalar
  // check_alignment() site below.
  if (mode.unaligned || !(is_read(mode) || is_write(mode)))
    return;

  const BigInt access_size_bits = checked_access_bits(type, ns);
  if (access_size_bits == 0)
    return;

  /* A packed object's base is free, so its offset alone decides nothing: the
   * object-aware checks in build_reference_to() claim the whole address. */
  if (is_object_descriptor2t(what) && !is_vector_type(type))
  {
    const expr2tc &object = to_object_descriptor2t(what).object;
    if (
      !is_null_object2t(get_base_object(object)) &&
      object_base_alignment(object) * 8 < access_size_bits)
      return;
  }

  /* This claim is not limited to `what`, so when p may point into an object
   * whose base is less aligned than the access, only its address decides. */
  if (weak_target)
  {
    check_alignment(
      access_size_bits,
      mul2tc(
        bitsize_type2(),
        typecast2tc(bitsize_type2(), typecast2tc(ptraddr_type2(), deref_expr)),
        gen_long(bitsize_type2(), 8)),
      guard,
      expr2tc());
    return;
  }

  expr2tc ptr_offset_bits = create_pointer_offset_bits(deref_expr);
  simplify(ptr_offset_bits);
  /* The object is not known here -- build_reference_to() has yet to unpack the
   * descriptor -- so this pre-check keeps assuming the base carries the width.
   * The object-aware sites below make the claim that actually bites. */
  check_alignment(access_size_bits, ptr_offset_bits, guard, expr2tc());
}

/// Whether an object of @p type has room for @p bits; true when its size is
/// not a constant. A smaller one fails the bounds check instead.
static bool fits(const type2tc &type, const BigInt &bits, const namespacet &ns)
{
  try
  {
    return type_byte_size_bits(type, &ns) >= bits;
  }
  catch (const array_type2t::array_size_excp &)
  {
    return true;
  }
}

bool dereferencet::has_weak_target(
  const value_setst::valuest &points_to_set,
  const type2tc &type) const
{
  // The object-aware checks claim a lone target on its own base.
  if (points_to_set.size() < 2)
    return false;

  const BigInt access_bits = checked_access_bits(type, ns);
  return access_bits != 0 &&
         std::any_of(
           points_to_set.begin(),
           points_to_set.end(),
           [&](const expr2tc &target) {
             if (!is_object_descriptor2t(target))
               return false;
             const expr2tc &object = to_object_descriptor2t(target).object;
             const expr2tc &base = get_base_object(object);
             return !is_null_object2t(base) &&
                    object_base_alignment(object) * 8 < access_bits &&
                    fits(base->type, access_bits, ns);
           });
}

expr2tc dereferencet::create_pointer_offset_bits(const expr2tc &deref_expr)
{
  expr2tc byte_offset =
    pointer_offset2tc(get_int_type(config.ansi_c.address_width), deref_expr);

  // simplify pointer offset expression
  simplify(byte_offset);

  // Convert from bytes to bits for check_alignment
  return mul2tc(
    bitsize_type2(),
    typecast2tc(bitsize_type2(), byte_offset),
    gen_long(bitsize_type2(), 8));
}

expr2tc dereferencet::accessed_object(
  const expr2tc &object,
  const expr2tc &deref_expr,
  modet mode,
  expr2tc &start) const
{
  // An array member the pointer stays in is accessed, and bounds checked, as
  // an object of its own (#9853); offsets are relative to it. Only a pointer
  // to the element type stays in the member: one punned to another type, as
  // a char * through a union, may walk the whole object.
  if (
    is_member2t(object) && !is_internal(mode) && is_pointer_type(deref_expr) &&
    base_type_eq(
      to_pointer_type(deref_expr->type).subtype,
      to_array_type(object->type).subtype,
      ns))
  {
    start = compute_pointer_offset(object, &ns);
    return object;
  }
  start = gen_ulong(0);
  // Value set tracking emits objects with some cruft built on top of them.
  return get_base_object(object);
}

/* The offset of @p ptr in @p root, where same_object(ptr, &root) holds. For a
 * pointer made from an integer that is the integer minus root's address, which
 * spares the solver the int-to-pointer object search (#9785). Relies on
 * smt_solver_baset::convert_typecast_to_ptr giving such a pointer the offset
 * integer - start. */
static expr2tc offset_within(const expr2tc &ptr, const expr2tc &root)
{
  const type2tc offset_type = get_int_type(config.ansi_c.address_width);
  const expr2tc *e = &ptr;
  while (is_typecast2t(*e) && is_pointer_type(to_typecast2t(*e).from))
    e = &to_typecast2t(*e).from;
  if (!is_typecast2t(*e) || !is_bv_type(to_typecast2t(*e).from))
    return pointer_offset2tc(offset_type, ptr);

  const expr2tc address = typecast2tc(ptraddr_type2(), to_typecast2t(*e).from);
  const expr2tc root_address = typecast2tc(
    ptraddr_type2(), address_of2tc(pointer_type2tc(root->type), root));
  return typecast2tc(
    offset_type, sub2tc(ptraddr_type2(), address, root_address));
}

expr2tc dereferencet::build_reference_to(
  const expr2tc &what,
  modet mode,
  const expr2tc &deref_expr,
  const type2tc &type,
  const guard2tc &guard,
  const expr2tc &lexical_offset,
  bool weak_target,
  expr2tc &pointer_guard)
{
  expr2tc value;
  pointer_guard = gen_false_expr();

  // Perform alignment checking for applicable access patterns
  check_pointer_alignment(mode, type, deref_expr, guard, what, weak_target);

  if (is_unknown2t(what) || is_invalid2t(what))
  {
    deref_invalid_ptr(deref_expr, guard, mode);
    // invalid_pointer does not hold for NULL, and an unknown or invalid
    // target does not name the NULL object (#10188).
    if (!is_free(mode) && !is_internal(mode))
    {
      guard2tc tmp_guard(guard);
      tmp_guard.add(
        same_object2tc(deref_expr, symbol2tc(pointer_type2tc(type), "NULL")));
      dereference_failure("pointer dereference", "NULL pointer", tmp_guard);
    }
    return value;
  }

  if (!is_object_descriptor2t(what))
  {
    log_error("unknown points-to: {}", get_expr_id(what));
    abort();
  }

  const object_descriptor2t &o = to_object_descriptor2t(what);

  const expr2tc &root_object = o.get_root_object();
  const expr2tc &object = o.object;

  if (is_null_object2t(root_object) && !is_free(mode) && !is_internal(mode))
  {
    type2tc nullptrtype = pointer_type2tc(type);
    expr2tc null_ptr = symbol2tc(nullptrtype, "NULL");

    pointer_guard = same_object2tc(deref_expr, null_ptr);

    guard2tc tmp_guard(guard);
    tmp_guard.add(pointer_guard);

    dereference_failure("pointer dereference", "NULL pointer", tmp_guard);

    // Don't build a reference to this. You can't actually access NULL, and the
    // solver will only get confused.
    return value;
  }
  if (is_null_object2t(root_object) && (is_free(mode) || is_internal(mode)))
  {
    // Freeing NULL is completely legit according to C
    return value;
  }

  // Produce a guard that the dereferenced pointer points at this object.
  type2tc ptr_type = pointer_type2tc(object->type);
  expr2tc obj_ptr = address_of2tc(ptr_type, object);
  pointer_guard = same_object2tc(deref_expr, obj_ptr);
  guard2tc tmp_guard(guard);
  tmp_guard.add(pointer_guard);

  // Check that the object we're accessing is actually alive and valid for this
  // mode.
  valid_check(object, tmp_guard, mode);

  // Don't do anything further if we're freeing things
  if (is_free(mode))
    return expr2tc();

  expr2tc member_start;
  value = accessed_object(object, deref_expr, mode, member_start);

  // Final offset computations start here
  expr2tc final_offset = o.offset;
#if 0
  // FIXME: benchmark this, on tacas.
  dereference_callback.rename(final_offset);
#endif

  // If offset is unknown, or whatever, we have to consider it
  // nondeterministic, and let the reference builders deal with it.
  unsigned int alignment = o.alignment;
  if (!is_constant_int2t(final_offset))
  {
    assert(alignment != 0);

    /* The expression being dereferenced doesn't need to be just a symbol: it
     * might have all kind of things messing with alignment in there. */
    if (!is_symbol2t(deref_expr))
    {
      alignment = 1;
    }

    final_offset = offset_within(deref_expr, o.get_root_object());
    final_offset = sub2tc(
      final_offset->type,
      final_offset,
      typecast2tc(final_offset->type, member_start));
    // simplify pointer offset expression
    simplify(final_offset);
  }

  type2tc offset_type = bitsize_type2();
  if (final_offset->type != offset_type)
    final_offset = typecast2tc(offset_type, final_offset);

  // Converting final_offset from bytes to bits!
  final_offset =
    mul2tc(final_offset->type, final_offset, gen_long(final_offset->type, 8));
  const expr2tc pointer_bits = final_offset;

  // Add any offset introduced lexically at the dereference site, i.e. member
  // or index exprs, like foo->bar[3]. If bar is of integer type, we translate
  // that to be a dereference of foo + extra_offset, resulting in an integer.
  if (!is_nil_expr(lexical_offset))
    final_offset = add2tc(final_offset->type, final_offset, lexical_offset);

  // If we're in internal mode, collect all of our data into one struct, insert
  // it into the list of internal data, and then bail. The caller does not want
  // to have a reference built at all.
  if (is_internal(mode))
  {
    dereference_callbackt::internal_item internal;
    internal.object = value;
    // Converting offset to bytes
    internal.offset = typecast2tc(
      signed_size_type2(),
      div2tc(
        final_offset->type, final_offset, gen_long(final_offset->type, 8)));
    internal.guard = pointer_guard;
    internal_items.push_back(internal);
    return expr2tc();
  }

  narrow_to_subobject(
    value,
    final_offset,
    o.offset,
    pointer_bits,
    deref_expr,
    lexical_offset,
    tmp_guard);

  if (is_code_type(value) || is_code_type(type))
  {
    if (!check_code_access(value, final_offset, type, tmp_guard, mode))
      return expr2tc();
    /* here, both of them are code */
  }
  else if (is_array_type(value)) // Encode some access bounds checks.
  {
    bool can_carry = is_pointer_type(deref_expr) &&
                     to_pointer_type(deref_expr->type).carry_provenance;
    expr2tc tmp_expr = can_carry ? deref_expr : expr2tc();
    bounds_check(value, final_offset, type, tmp_guard, tmp_expr);
  }
  else
  {
    check_data_obj_access(value, final_offset, type, tmp_guard, mode);
  }

  simplify(final_offset);

  // Converting alignment to bits here
  alignment *= 8;

  // Call reference building methods. For the given data object in value,
  // an expression of type type will be constructed that reads from it.
  build_reference_rec(value, final_offset, type, tmp_guard, mode, alignment);

  return value;
}

/* A pointer rebuilt from (unsigned long)NULL + 432 is NULL+432 in the value
 * set, but int_to_ptr places it in INVALID or in whatever object the solver
 * puts there, so build_reference_to's same_object(p, NULL) misses it. When the
 * value set is exhaustive, missing every other target is what being
 * NULL-derived means. NULL at offset 0 is left to same_object, which does not
 * trust a value set that can go stale (a pointer rewritten byte-wise keeps its
 * old targets). */
void dereferencet::null_offset_check(
  const expr2tc &deref_expr,
  const value_setst::valuest &points_to_set,
  const guard2tc &guard,
  modet mode)
{
  if (is_free(mode) || is_internal(mode))
    return;
  bool moved_null = false;
  expr2tc elsewhere = gen_false_expr();
  for (const expr2tc &target : points_to_set)
  {
    if (!is_object_descriptor2t(target))
      return;
    const object_descriptor2t &o = to_object_descriptor2t(target);
    if (is_null_object2t(o.get_root_object()))
      moved_null |= !is_constant_int2t(o.offset) ||
                    !to_constant_int2t(o.offset).value.is_zero();
    else
      elsewhere = or2tc(
        elsewhere,
        same_object2tc(
          deref_expr,
          address_of2tc(pointer_type2tc(o.object->type), o.object)));
  }
  if (!moved_null)
    return;
  guard2tc tmp_guard(guard);
  tmp_guard.add(not2tc(elsewhere));
  dereference_failure("pointer dereference", "NULL pointer", tmp_guard);
}

void dereferencet::deref_invalid_ptr(
  const expr2tc &deref_expr,
  const guard2tc &guard,
  modet mode,
  const expr2tc &resolved)
{
  if (is_internal(mode))
    // The caller just wants a list of references -- ensuring that the correct
    // assertions fire is a problem for something or someone else
    return;

  // Per-target call: dereference() checks WRITE and FREE once, after the loop.
  if (is_nil_expr(resolved) && (is_write(mode) || is_free(mode)))
    return;

  // constraint that it actually is an invalid pointer
  expr2tc invalid_pointer_expr = invalid_pointer2tc(deref_expr);

  /* obj(p) can be a real object outside the value set: invalid_pointer passes
   * it, and symex models no write or free there. */
  if (!is_nil_expr(resolved))
  {
    expr2tc unmodelled = not2tc(resolved);
    if (is_free(mode))
    {
      // valid_object is the alloc bit, so this also passes an alloca block.
      type2tc offs_type = get_int_type(config.ansi_c.address_width);
      unmodelled = and2tc(
        unmodelled,
        or2tc(
          not2tc(valid_object2tc(deref_expr)),
          notequal2tc(
            pointer_offset2tc(offs_type, deref_expr), gen_zero(offs_type))));
    }
    invalid_pointer_expr = or2tc(invalid_pointer_expr, unmodelled);
  }

  expr2tc validity_test;
  std::string foo;

  // Adjust error message and test depending on the context
  if (is_free(mode))
  {
    // You're allowed to free NULL.
    expr2tc null_ptr = symbol2tc(pointer_type2tc(get_empty_type()), "NULL");
    expr2tc neq = notequal2tc(null_ptr, deref_expr);
    expr2tc and_ = and2tc(neq, invalid_pointer_expr);
    validity_test = and_;
    foo = "invalid pointer freed";
  }
  else
  {
    validity_test = invalid_pointer_expr;
    foo = "invalid pointer";
  }

  // produce new guard

  guard2tc tmp_guard(guard);
  tmp_guard.add(validity_test);

  dereference_failure("pointer dereference", foo, tmp_guard);
}

/************************** Rereference building code *************************/

enum target_flags
{
  // Each src/dst category and offset kind is a distinct bit so the case
  // labels in build_reference_rec encode every combination uniquely, and
  // never collapse to the same integer (which used to happen when several
  // flags were defined as 0).
  flag_src_scalar = 0x01,
  flag_src_array = 0x02,
  flag_src_struct = 0x04,
  flag_src_union = 0x08,

  flag_dst_scalar = 0x10,
  flag_dst_struct = 0x20,
  flag_dst_union = 0x40,

  flag_is_const_offs = 0x80,
  flag_is_dyn_offs = 0x100,
};

/// Reinterpret a scalar as the struct or union of its width it is read as
/// (C type punning at offset 0). A float reaches an aggregate through the
/// unsigned integer of its width, as the solver cannot bitcast it to a union.
static void
reinterpret_scalar(expr2tc &value, const type2tc &type, const namespacet &ns)
{
  if (base_type_eq(value->type, type, ns))
    return;
  // A pointer read as a one-field struct is that field: under a bitcast the
  // value set would lose what a pointer written through the struct points to.
  if (
    is_pointer_type(value->type) && is_struct_type(type) &&
    to_struct_type(type).members.size() == 1)
  {
    const type2tc &member = to_struct_type(type).members.front();
    if (is_scalar_type(member) || is_struct_type(member))
    {
      reinterpret_scalar(value, member, ns);
      value = constant_struct2tc(type, std::vector<expr2tc>{value});
      return;
    }
  }
  if (is_floatbv_type(value->type))
    value = bitcast2tc(get_uint_type(value->type->get_width()), value);
  value = bitcast2tc(type, value);
}

/*
 * Legend:
 * - src = value
 * - dst = type
 * - off = offset
 *   - c = constant, constant_int2t
 *   - d = dynamic, any other expr2t
 * - note:
 *   - st = uses stitching via stitch_together_from_byte_array()
 *   - rec = recurses into build_reference_rec()
 *   - rec' = only restricted recursion into itself
 *
 * src and dst categories:
 * - s: scalar
 * - S: struct; as a source, also a complex
 * - U: union
 * - A: array or string; as a source, also a vector
 * - V: vector or complex, as a destination
 * - c: code
 *
 *   src | dst | off | method                                         | note
 *  -----+-----+-----+------------------------------------------------+---------
 *    c  |  *  |  *  | <none>                                         |
 *    *  |  c  |  *  | <none>                                         |
 *  -----+-----+-----+------------------------------------------------+---------
 *    *  |  A  |  *  | construct_array_ref                            | rec
 *    *  |  V  |  *  | construct_lanes_ref                            | rec
 *  -----+-----+-----+------------------------------------------------+---------
 *    s  |  s  |  c  | construct_from_const_offset                    | st
 *    S  |  s  |  c  | construct_from_const_struct_offset             | rec
 *    U  |  s  |  c  | <ad-hoc>                                       | rec
 *    A  |  s  |  c  | construct_from_array                           | rec, st
 *  -----+-----+-----+------------------------------------------------+---------
 *    s  |  S  |  c  | <bitcast if off==0 and sizes match, else bad>  |
 *    S  |  S  |  c  | construct_struct_ref_from_const_offset         | rec'
 *    U  |  S  |  c  | <ad-hoc>                                       | rec
 *    A  |  S  |  c  | construct_struct_ref_from_const_offset_array   | rec, st
 *  -----+-----+-----+------------------------------------------------+---------
 *    s  |  U  |  c  | <bitcast if off==0 and sizes match, else bad>  |
 *    S  |  U  |  c  | construct_struct_ref_from_const_offset         | rec'
 *    U  |  U  |  c  | construct_struct_ref_from_const_offset         | rec'
 *    A  |  U  |  c  | construct_struct_ref_from_const_offset_array   | rec, st
 *  -----+-----+-----+------------------------------------------------+---------
 *    s  |  s  |  d  | construct_from_dyn_offset                      | st
 *    S  |  s  |  d  | construct_from_dyn_struct_offset               | rec
 *    U  |  s  |  d  | <ad-hoc>                                       | rec
 *    A  |  s  |  d  | construct_from_array                           | rec, st
 *  -----+-----+-----+------------------------------------------------+---------
 *    s  |  S  |  d  | <bitcast if off==0 and sizes match, else bad>  |
 *    S  |  S  |  d  | construct_struct_ref_from_dyn_offset           | rec, st
 *    U  |  S  |  d  | <ad-hoc>                                       | rec
 *    A  |  S  |  d  | construct_struct_ref_from_dyn_offset           | rec, st
 *  -----+-----+-----+------------------------------------------------+---------
 *    s  |  U  |  d  | <bitcast if off==0 and sizes match, else bad>  |
 *    S  |  U  |  d  | construct_struct_ref_from_dyn_offset           | rec, st
 *    U  |  U  |  d  | construct_struct_ref_from_dyn_offset           | rec, st
 *    A  |  U  |  d  | construct_struct_ref_from_dyn_offset           | rec, st
 */

/// Which row of build_reference_rec's table the destination type selects.
static int dst_flag_of(const type2tc &type)
{
  if (is_struct_type(type))
    return flag_dst_struct;
  if (is_union_type(type))
    return flag_dst_union;
  if (is_scalar_type(type))
    return flag_dst_scalar;
  log_error("Unrecognized dest type during dereference\n{}", *type);
  abort();
}

/// Which column the source value selects.
static int src_flag_of(const expr2tc &value)
{
  if (has_struct_layout(value))
    return flag_src_struct;
  if (is_union_type(value))
    return flag_src_union;
  if (is_scalar_type(value))
    return flag_src_scalar;
  if (is_array_or_vector_type(value))
    return flag_src_array;
  log_error("Unrecognized src type during dereference\n{}", *value->type);
  abort();
}

void dereferencet::build_reference_rec(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  int flags = 0;
  if (is_constant_int2t(offset))
    flags |= flag_is_const_offs;
  else
    flags |= flag_is_dyn_offs;

  // All accesses to code need no further construction
  if (is_code_type(value) || is_code_type(type))
    return;

  // Zero-sized destination: the recursive paths below drill down to a scalar
  // base case that fails with a spurious width mismatch. Reading 0 bytes is a
  // no-op, so return any value of the target type (issue #723).
  if (type_byte_size_bits(type) == 0)
  {
    // Still not gen_zero for a member-less union: it now answers with a
    // zero-member constant_union2t, and everything downstream of here assumes
    // a union constant has exactly one initialiser (constant_union2t in
    // irep2_expr.h, and the assert in build_reference_rec's constant_union2t
    // arm). A nondet symbol of the target type is a zero-width value nothing
    // reads, and keeps that invariant intact.
    value = is_empty_union(type) ? make_failed_symbol(type) : gen_zero(type);
    return;
  }

  /* A vector, complex or array destination is a value, built whole or element
   * by element, so it needs no row in the table below (#7907). */
  if (construct_value_ref(value, offset, type, guard, mode, alignment))
    return;

  flags |= dst_flag_of(type);
  flags |= src_flag_of(value);

  // Consider the myriad of reference construction cases here
  switch (flags)
  {
  case flag_src_scalar | flag_dst_scalar | flag_is_const_offs:
    // Access a scalar from a scalar.
    construct_from_const_offset(value, offset, type);
    break;
  case flag_src_struct | flag_dst_scalar | flag_is_const_offs:
    // Extract a scalar from within a structure
    construct_from_const_struct_offset(value, offset, type, guard, mode);
    break;
  case flag_src_array | flag_dst_scalar | flag_is_const_offs:
    // Extract a scalar from within an array
    construct_from_array(value, offset, type, guard, mode, alignment);
    break;

  case flag_src_scalar | flag_dst_struct | flag_is_const_offs:
  {
    // A scalar can be reinterpreted as a struct if the access starts at
    // offset 0 and the sizes match (C type-punning via pointer cast).
    const constant_int2t &offs_int = to_constant_int2t(offset);
    if (offs_int.value == 0 && value->type->get_width() == type->get_width())
    {
      reinterpret_scalar(value, type, ns);
      break;
    }
    dereference_failure(
      "Bad dereference", "Structure pointer pointed at scalar", guard);
    break;
  }
  case flag_src_struct | flag_dst_struct | flag_is_const_offs:
    // Extract a structure from inside another struct.
    construct_struct_ref_from_const_offset(value, offset, type, guard, mode);
    break;
  case flag_src_array | flag_dst_struct | flag_is_const_offs:
    // Extract a structure from inside an array.
    construct_struct_ref_from_const_offset_array(
      value, offset, type, guard, mode, alignment);
    break;

  case flag_src_scalar | flag_dst_union | flag_is_const_offs:
  {
    // A scalar can be reinterpreted as a union if the access starts at
    // offset 0 and the sizes match (C type-punning via pointer cast).
    const constant_int2t &offs_int = to_constant_int2t(offset);
    if (offs_int.value == 0 && value->type->get_width() == type->get_width())
    {
      reinterpret_scalar(value, type, ns);
      break;
    }
    dereference_failure(
      "Bad dereference", "Union pointer pointed at scalar", guard);
    break;
  }
  case flag_src_struct | flag_dst_union | flag_is_const_offs:
    // Extract a union from inside a structure.
    construct_struct_ref_from_const_offset(value, offset, type, guard, mode);
    break;
  case flag_src_array | flag_dst_union | flag_is_const_offs:
    // Extract a union from inside an array.
    construct_struct_ref_from_const_offset_array(
      value, offset, type, guard, mode, alignment);
    break;

  case flag_src_scalar | flag_dst_scalar | flag_is_dyn_offs:
    // Access a scalar within a scalar (dyn offset)
    construct_from_dyn_offset(value, offset, type);
    break;
  case flag_src_struct | flag_dst_scalar | flag_is_dyn_offs:
    // Extract a scalar from within a structure (dyn offset)
    construct_from_dyn_struct_offset(
      value, offset, type, guard, alignment, mode);
    break;
  case flag_src_array | flag_dst_scalar | flag_is_dyn_offs:
    // Extract a scalar from within an array (dyn offset)
    construct_from_array(value, offset, type, guard, mode, alignment);
    break;

  case flag_src_scalar | flag_dst_struct | flag_is_dyn_offs:
  case flag_src_scalar | flag_dst_union | flag_is_dyn_offs:
  {
    // As at a constant offset: offset 0 with equal widths reinterprets the
    // scalar, any other offset leaves the object (#10939). A pointer is left
    // out, as the solver cannot bitcast it to an aggregate.
    const char *name = is_union_type(type) ? "Union pointer pointed at scalar"
                                           : "Struct pointer pointed at scalar";
    if (
      is_pointer_type(value->type) ||
      value->type->get_width() != type->get_width())
    {
      dereference_failure("Bad dereference", name, guard);
      break;
    }
    guard2tc off_nonzero = guard;
    off_nonzero.add(notequal2tc(offset, gen_zero(offset->type)));
    dereference_failure("Bad dereference", name, off_nonzero);
    reinterpret_scalar(value, type, ns);
    break;
  }
  case flag_src_struct | flag_dst_struct | flag_is_dyn_offs:
  case flag_src_array | flag_dst_struct | flag_is_dyn_offs:
    // Extract a structure from inside an array or another struct. Single
    // function supports both (which is bad).
    construct_struct_ref_from_dyn_offset(value, offset, type, guard, mode);
    break;

  case flag_src_struct | flag_dst_union | flag_is_dyn_offs:
  case flag_src_array | flag_dst_union | flag_is_dyn_offs:
    // Extract a structure from inside an array or another struct. Single
    // function supports both (which is bad).
    construct_struct_ref_from_dyn_offset(value, offset, type, guard, mode);
    break;

  case flag_src_union | flag_dst_union | flag_is_const_offs:
    construct_struct_ref_from_const_offset(value, offset, type, guard, mode);
    break;
  case flag_src_union | flag_dst_union | flag_is_dyn_offs:
    construct_struct_ref_from_dyn_offset(value, offset, type, guard, mode);
    break;

  // All union-src situations are currently approximations
  case flag_src_union | flag_dst_scalar | flag_is_const_offs:
  case flag_src_union | flag_dst_struct | flag_is_const_offs:
  case flag_src_union | flag_dst_scalar | flag_is_dyn_offs:
  case flag_src_union | flag_dst_struct | flag_is_dyn_offs:
  {
    const union_type2t &uni_type = to_union_type(value->type);

    if (is_empty_union(value->type))
    {
      dereference_failure(
        "Bad dereference", "Cannot dereference through empty union", guard);
      value = make_failed_symbol(type);
      break;
    }

    const size_t selected_member_index =
      select_union_member(value->type, offset, type, ns);
    assert(selected_member_index < SIZE_MAX);

    value = member2tc(
      uni_type.members[selected_member_index],
      value,
      uni_type.member_names[selected_member_index]);

    /* type didn't change, it's not an array, so recursion is safe */
    build_reference_rec(value, offset, type, guard, mode, alignment);
    break;
  }

  // No scope for constructing references to arrays
  default:
    log_error("Unrecognized input to build_reference_rec");
    abort();
  }
}

void dereferencet::construct_from_array(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  assert(is_array_or_vector_type(value));

  type2tc arr_subtype = array_or_vector_subtype(value->type);

  if (is_array_or_vector_type(arr_subtype))
  {
    construct_from_multidir_array(value, offset, type, guard, alignment, mode);
    return;
  }

  unsigned int subtype_size = type_byte_size_bits(arr_subtype).to_uint64();
  expr2tc subtype_sz_expr = constant_int2tc(offset->type, BigInt(subtype_size));
  // The value of "div" does not depend on the offset units (i.e., bits or
  // bytes) as it essentially represents an index in the array of the given
  // subtype
  expr2tc div =
    typecast2tc(pointer_type2(), div2tc(offset->type, offset, subtype_sz_expr));
  simplify(div);

  expr2tc mod = modulus2tc(offset->type, offset, subtype_sz_expr);
  simplify(mod);

  // If an array contains structs, the dereferencing process
  // accesses the indexed structure and resolves nested fields.
  switch (arr_subtype->type_id)
  {
  case type2t::struct_id:
  case type2t::union_id:
  case type2t::complex_id:
    construct_from_struct_array(
      value, offset, div, mod, type, guard, mode, alignment);
    return;
  default:
    break;
  }
  // prevent unexpected behaviors when handling non-structure
  // and non-scalar types
  assert(is_scalar_type(arr_subtype));

  // Two different ways we can access elements
  //  1) Just treat them as an element and select them out, possibly with some
  //     byte extracts applied to it
  //  2) Stitch everything together with extracts and concats.

  unsigned int deref_size = type->get_width();

  // Can we just select this out?
  bool is_correctly_aligned = false;
  // Additional complexity occurs if it's aligned but overflows boundaries
  bool overflows_boundaries;
  bool whole_element = false;
  if (is_constant_int2t(offset))
  {
    // Constant offset is aligned with array boundaries?
    unsigned int offs = to_constant_int2t(offset).value.to_uint64();
    unsigned int elem_offs = offs % subtype_size;
    is_correctly_aligned = (elem_offs == 0);
    overflows_boundaries = (elem_offs + deref_size > subtype_size);
  }
  else
  {
    // Dyn offset -- is alignment guarantee strong enough? `alignment` is in
    // bits here: the caller scaled it (see `alignment *= 8` in dereference()).
    is_correctly_aligned = (alignment >= subtype_size);
    /* A whole-element access needs no stitching. check_alignment() below
     * asserts the offset lands on an element boundary, which is exactly the
     * precondition index2tc needs, so an unproven alignment claim is a reason
     * to *check*, not to decompose.
     *
     * Floats: reassembling one costs a fp.to_ieee_bv / to_fp round trip per
     * byte, and SMT-LIB leaves the NaN pattern fp.to_ieee_bv returns
     * unconstrained -- so once an intermediate is NaN the solver may pick a
     * different pattern each time and the value read back is not the one
     * stored (esbmc/esbmc#6922).
     *
     * Pointers: stitching hides the pointer RHS from value_sett::assign and
     * breaks the downstream deref of the loaded pointer (esbmc/esbmc#4435).
     * That used to be papered over by claiming such an access was aligned
     * whenever alignment * 8 >= subtype_size -- an 8x over-approximation on
     * an alignment already in bits, which also suppressed check_alignment, so
     * a genuinely misaligned pointer read went unreported.
     *
     * Integer subtypes keep the original condition: their stitching is exact,
     * and weakening it would stop over-approximated alignments reaching
     * check_alignment (regression/esbmc/align-deref_fail). */
    whole_element =
      deref_size == subtype_size &&
      (is_floatbv_type(arr_subtype) || is_pointer_type(arr_subtype));
    overflows_boundaries =
      whole_element ? false
                    : (!is_correctly_aligned || deref_size > subtype_size);
  }

  // No alignment guarantee: assert that it's correct. A packed access type has
  // alignment 1, whether it is the member being read or the whole struct.
  const bool packed_type = is_structure_type(type) && struct_union_packed(type);
  if (!mode.unaligned && !packed_type)
  {
    /* An array access is as aligned as its element, not as wide as its whole
     * extent (#12133). */
    const BigInt own_bits = checked_access_bits(
      is_array_type(type) ? get_base_array_subtype(type) : type, ns);
    const BigInt access_bits =
      is_array_type(type) ? own_bits : BigInt(deref_size);
    // The elements may promise less than the access needs (#13032).
    if (object_base_alignment(value) * 8 < own_bits)
      check_alignment(own_bits, offset, guard, value, whole_element);
    else if (!is_correctly_aligned && access_bits != 0)
      check_alignment(access_bits, std::move(mod), guard, value, whole_element);
  }

  if (!overflows_boundaries)
  {
    // Just extract an element and apply other standard extraction stuff.
    // No scope for stitching being required.
    const expr2tc &arr_size = array_or_vector_size(value->type);
    if (arr_size && arr_size->type != div->type)
      div = typecast2tc(arr_size->type, div);
    value = index2tc(arr_subtype, value, div);
    build_reference_rec(value, mod, type, guard, mode, alignment);
  }
  else
  {
    // Might read from more than one element, legitimately. Requires stitching.
    // Alignment assertion / guarantee ensures we don't do something silly.
    // This will construct from whatever the subtype is...
    // Make sure that we extract a correct number of bytes
    // if the offset is dynamic
    expr2tc replaced_dyn_offset = replace_dyn_offset_with_zero(offset);
    simplify(replaced_dyn_offset);
    unsigned int num_bytes = compute_num_bytes_to_extract(
      replaced_dyn_offset, type_byte_size_bits(type).to_uint64());

    // Converting offset to bytes for byte extracting
    expr2tc offset_bytes = typecast2tc(
      size_type2(), div2tc(offset->type, offset, gen_long(offset->type, 8)));
    simplify(offset_bytes);

    // Extracting and stitching bytes together
    std::vector<expr2tc> bytes = extract_bytes(value, num_bytes, offset_bytes);
    value = stitch_together_from_byte_array(num_bytes, bytes);

    expr2tc offset_bits = typecast2tc(
      size_type2(),
      modulus2tc(offset->type, offset, gen_long(offset->type, 8)));
    simplify(offset_bits);

    // Extracting bits from the produced bv
    value = bitcast2tc(
      type,
      extract_bits_from_byte_array(
        value, offset_bits, type_byte_size_bits(type).to_uint64()));
  }
}

void dereferencet::construct_from_struct_array(
  expr2tc &value,
  const expr2tc &offset,
  const expr2tc &index,
  const expr2tc &elem_offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  /* Neither bounds_check() nor the member walk claims alignment, and
   * check_pointer_alignment() assumed an aligned base, which an array of
   * packed structs does not have (#7707). */
  if (!mode.unaligned && is_scalar_type(type))
  {
    const BigInt access_bits = type_byte_size_bits(type);
    if (object_base_alignment(value) * 8 < access_bits)
      check_alignment(access_bits, offset, guard, value);
  }

  // An access can start in one element and end in the next (#10088).
  const expr2tc array = value;
  if (is_constant_int2t(elem_offset))
  {
    value = stitch_across_elements(
      array, index, to_constant_int2t(elem_offset).value, type);
    if (!is_nil_expr(value))
      return;
  }
  value = index2tc(array_or_vector_subtype(array->type), array, index);
  build_reference_rec(value, elem_offset, type, guard, mode, alignment);
  if (!is_constant_int2t(elem_offset))
    add_element_spanning_arms(
      value, array, index, elem_offset, type, alignment, mode);
}

/* Vectors (#7907), complexes and arrays are built as values. An array
 * destination is a whole array read through a pointer: a Rust `let a: [u8; N] =
 * *p;` in a CBMC goto-binary, or a C union whose first member is an array. */
bool dereferencet::construct_value_ref(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  if (is_vector_type(type) || is_complex_type(type))
    construct_lanes_ref(value, offset, type, guard, mode, alignment);
  else if (is_array_type(type))
    construct_array_ref(value, offset, type, guard, mode, alignment);
  else
    return false;
  return true;
}

/* Unlike an array, a vector is a value, read and written whole. So is a
 * complex, whose lanes are its real and imaginary parts (C17 6.2.5p13). Unless
 * the object already is one of this type, each lane is a scalar access at its
 * own offset, so every object shape the scalar paths handle is handled here,
 * and a write goes through the lanes too (#7907). */
void dereferencet::construct_lanes_ref(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  if (
    is_constant_int2t(offset) && to_constant_int2t(offset).value == 0 &&
    dereference_type_compare(value, type))
    return;

  // An element of an array of such vectors, when the pointer's alignment
  // puts it on one, as a SIMD loop over the array has it.
  const BigInt vec_bits = type_byte_size_bits(type);
  if (
    is_array_type(value) && to_array_type(value->type).subtype == type &&
    alignment >= vec_bits)
  {
    expr2tc elem =
      div2tc(offset->type, offset, gen_long(offset->type, vec_bits));
    value = index2tc(type, value, typecast2tc(index_type2(), elem));
    return;
  }

  const bool is_complex = is_complex_type(type);
  const type2tc &lane_type =
    is_complex ? to_complex_type(type).subtype : to_vector_type(type).subtype;
  const BigInt lane_bits = type_byte_size_bits(lane_type);
  // Each lane sits at a multiple of its power-of-two width from the start.
  const unsigned long lane_alignment =
    std::min<unsigned long>(alignment, lane_bits.to_uint64());

  const uint64_t num_lanes = (vec_bits / lane_bits).to_uint64();
  std::vector<expr2tc> lanes;
  lanes.reserve(num_lanes);
  for (uint64_t i = 0; i < num_lanes; i++)
  {
    expr2tc lane = value;
    expr2tc lane_offset = add2tc(
      offset->type, offset, constant_int2tc(offset->type, lane_bits * i));
    simplify(lane_offset);
    build_reference_rec(
      lane, lane_offset, lane_type, guard, mode, lane_alignment);
    // As for a scalar access there: a free value, and a write goes nowhere.
    lanes.push_back(is_nil_expr(lane) ? make_failed_symbol(lane_type) : lane);
  }

  value = is_complex ? expr2tc(constant_struct2tc(type, std::move(lanes)))
                     : expr2tc(constant_vector2tc(type, std::move(lanes)));
}

/// The most elements construct_array_ref builds one by one. A 2^18-element
/// read takes about 20 s and 400 MB, growing linearly.
static constexpr unsigned max_array_ref_elements = 1u << 20;

void dereferencet::construct_array_ref(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  const array_type2t &arr_type = to_array_type(type);

  // No input reaches here with a flexible or variable-length target: a union
  // with a flexible array member is read without building that member.
  assert(
    !is_nil_expr(arr_type.array_size) &&
    is_constant_int2t(arr_type.array_size));

  // Fast path: loading the whole object at offset 0 with a matching layout,
  // which is the common case (e.g. a Rust `[u8; N]` value load). Avoids
  // unrolling into N element reads.
  if (is_constant_int2t(offset) && to_constant_int2t(offset).value == 0)
  {
    // Not base_type_eq: it ignores array sizes, so a [4] read of a [8] object
    // would come back whole.
    if (dereference_type_compare(value, type))
      return;
    if (is_scalar_type(value) && value->type->get_width() == type->get_width())
    {
      value = bitcast2tc(type, value);
      return;
    }
  }

  // General path: read each element from the source at its own offset and
  // assemble them. Each recursive call re-dispatches on the source shape, so
  // this transparently handles array, struct, scalar-reinterpret and union
  // sources, and nests for multidimensional arrays.
  const BigInt count = to_constant_int2t(arr_type.array_size).value;
  // Every element becomes its own read; past the bound memory runs out first.
  if (count > max_array_ref_elements)
  {
    dereference_failure(
      "Bad dereference",
      "Array too large to construct element by element",
      guard);
    value = make_failed_symbol(type);
    return;
  }

  const BigInt elem_bits = type_byte_size_bits(arr_type.subtype, &ns);
  // Element i sits i * elem_bits past the array, so on top of the array's
  // alignment only the largest power of two dividing elem_bits is guaranteed.
  const uint64_t stride = elem_bits.to_uint64();
  const unsigned long elem_alignment =
    std::min<unsigned long>(alignment, stride & -stride);

  const expr2tc source = value;
  std::vector<expr2tc> elements;
  elements.reserve(count.to_uint64());
  for (BigInt i = 0; i < count; i += 1)
  {
    expr2tc elem_offset = add2tc(
      offset->type, offset, constant_int2tc(offset->type, i * elem_bits));
    simplify(elem_offset);

    expr2tc element = source;
    build_reference_rec(
      element, elem_offset, arr_type.subtype, guard, mode, elem_alignment);
    // As in construct_lanes_ref: a failed read was already recorded, and a
    // write there goes nowhere.
    elements.push_back(
      is_nil_expr(element) ? make_failed_symbol(arr_type.subtype) : element);
  }

  value = constant_array2tc(type, std::move(elements));
}

void dereferencet::construct_from_const_offset(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type)
{
  const constant_int2t &theint = to_constant_int2t(offset);

  assert(is_scalar_type(value));
  // We're accessing some kind of scalar type; might be a valid, correct
  // access, or we might need to be byte extracting it.

  if (theint.value == 0 && value->type->get_width() == type->get_width())
  {
    // Offset is zero, and we select the entire contents of the field. We may
    // need to perform a cast though.
    if (!base_type_eq(value->type, type, ns))
      value = bitcast2tc(type, value);
    return;
  }

  // Oversized read of a non-member: give up, rely on dereference failure
  if (value->type->get_width() < type->get_width() && !is_member2t(value))
  {
    value = expr2tc();
    return;
  }

  // The access spans more than one member: step up through the enclosing
  // objects until one holds it, rebasing the offset onto each (#10045, #10046).
  const uint64_t access_bits = type_byte_size_bits(type).to_uint64();
  BigInt offs = theint.value;
  while (is_member2t(value) &&
         type_byte_size_bits(value->type, &ns) < offs + access_bits)
  {
    const member2t &themember = to_member2t(value);
    offs +=
      member_offset_bits(themember.source_value->type, themember.member, &ns);
    value = themember.source_value;
  }
  construct_from_bytes(value, constant_int2tc(offset->type, offs), type);
}

void dereferencet::construct_from_bytes(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type)
{
  const uint64_t access_bits = type_byte_size_bits(type).to_uint64();
  unsigned int num_bytes = compute_num_bytes_to_extract(offset, access_bits);

  // Converting offset to bytes before bytes extraction
  expr2tc offset_bytes = typecast2tc(
    size_type2(), div2tc(offset->type, offset, gen_long(offset->type, 8)));
  simplify(offset_bytes);

  // Extracting and stitching bytes together
  value = stitch_together_from_byte_array(
    num_bytes, extract_bytes(value, num_bytes, offset_bytes));

  expr2tc offset_bits =
    modulus2tc(offset->type, offset, gen_long(offset->type, 8));
  simplify(offset_bits);

  value = extract_bits_from_byte_array(value, offset_bits, access_bits);

  // Extracting bits from the produced bv
  value = bitcast2tc(type, value);
}

void dereferencet::construct_from_const_struct_offset(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  const type2tc layout = struct_layout(value->type);
  const struct_type2t &struct_type = to_struct_type(layout);
  const BigInt int_offset = to_constant_int2t(offset).value;
  BigInt access_size = type_byte_size_bits(type);

  unsigned int i = 0;
  for (auto const &it : struct_type.members)
  {
    BigInt m_offs =
      member_offset_bits(value->type, struct_type.member_names[i], &ns);
    BigInt m_size = type_byte_size_bits(it, &ns);

    if (m_size == 0)
    {
      // This field has no size: either a struct with no members, or an array
      // with no elements -- a flexible array member (C17 6.7.2.1p18) or a GNU
      // `[0]` member (#5393). Just skip over it: we can never correctly build a
      // reference to a field in it, because it has none. The next field in the
      // current struct lies at the same offset and is probably what the pointer
      // is supposed to point at; a flexible array member is the struct's last,
      // so the loop then falls out and the access is reported out of bounds,
      // which is what it is.
      // If user is seeking a reference to this substruct, a different method
      // should have been called (construct_struct_ref_from_const_offset).
      assert(is_struct_type(it) || is_union_type(it) || is_array_type(it));
      assert(!is_struct_type(type));
      i++;
      continue;
    }

    if (int_offset < m_offs)
    {
      // The offset is behind this field, but wasn't accepted by the previous
      // member. That means that the offset falls in the undefined gap in the
      // middle. Which might be an error -- reading from it definitely is,
      // but we might write to it in the course of memset.
      value = expr2tc();
      if (is_write(mode))
      {
        // This write goes to an invalid symbol, but no assertion is encoded,
        // so it's entirely safe.
      }
      else
      {
        assert(is_read(mode));
        // Oh dear. Encode a failure assertion.
        dereference_failure(
          "pointer dereference",
          "Dereference reads between struct fields",
          guard);
      }
      return;
    }

    if (int_offset == m_offs)
    {
      // Does this over-read?
      if (
        access_size > m_size && options.get_bool_option("struct-fields-check"))
      {
        dereference_failure(
          "pointer dereference", "Over-sized read of struct field", guard);
        value = expr2tc();
        return;
      }

      // This is a valid access to this field. Extract it, recurse.
      value = member2tc(it, value, struct_type.member_names[i]);
      // The offset is 0 here. So does not matter bytes or bits
      build_reference_rec(value, gen_ulong(0), type, guard, mode);

      return;
    }

    if (int_offset - m_offs + access_size <= m_size)
    {
      // This access is in the bounds of this member, but isn't at the start.
      // XXX that might be an alignment error.
      expr2tc memb = member2tc(it, value, struct_type.member_names[i]);
      expr2tc new_offs = constant_int2tc(pointer_type2(), int_offset - m_offs);

      // Extract.
      build_reference_rec(memb, new_offs, type, guard, mode);
      value = memb;
      return;
    }

    if (int_offset < (m_offs + m_size))
    {
      // An aligned access can start inside an array, struct or union member
      // and end in the next member; check_pointer_alignment() claims the
      // address (#10090). A scalar member it cannot leave unless misaligned.
      if (!is_scalar_type(it) && !options.get_bool_option("int-encoding"))
      {
        construct_from_bytes(value, offset, type);
        return;
      }
      alignment_failure("Misaligned access to struct field", guard);
      value = expr2tc();
      return;
    }

    // Wasn't that field.
    i++;
  }

  // Fell out of that struct -- means we've accessed out of bounds. Code at
  // a higher level will encode an assertion to this effect.
  value = expr2tc();
}

static bool occupies_whole_bytes(const BigInt &offset, const BigInt &size)
{
  const unsigned int width = config.ansi_c.char_width;
  return offset % width == 0 && size % width == 0;
}

bool dereferencet::skips_member(
  const expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  unsigned long alignment,
  modet mode,
  const BigInt &field_offset,
  const BigInt &field_size,
  std::list<std::pair<expr2tc, expr2tc>> &extract_list)
{
  const unsigned int width = config.ansi_c.char_width;
  if (
    options.get_bool_option("int-encoding") ||
    type_byte_size_bits(type) % width != 0 ||
    occupies_whole_bytes(field_offset, field_size))
    return field_size < width;

  // A bit-field, or the padding bits after one, does not occupy whole bytes,
  // so a whole-byte access starting in it is assembled from bits (#10087).
  add_arms_from(
    value,
    offset,
    type,
    guard,
    alignment,
    mode,
    field_offset,
    field_offset + field_size,
    extract_list);
  return true;
}

/* Whether every scalar in \p type is an integer of whole bytes, so that each
 * byte of \p type can be reached through its members alone. */
static bool is_whole_byte_integers(const type2tc &type, const namespacet &ns)
{
  const type2tc t = ns.follow(type);
  if (is_array_type(t))
  {
    const array_type2t &arr = to_array_type(t);
    return !is_nil_expr(arr.array_size) && is_constant_int2t(arr.array_size) &&
           !to_constant_int2t(arr.array_size).value.is_zero() &&
           is_whole_byte_integers(arr.subtype, ns);
  }
  if (is_struct_type(t))
  {
    const std::vector<type2tc> &members = to_struct_type(t).members;
    return std::all_of(members.begin(), members.end(), [&ns](const type2tc &m) {
      return is_whole_byte_integers(m, ns);
    });
  }
  return is_bv_type(t) && t->get_width() % config.ansi_c.char_width == 0;
}

/* The size in bytes from which a byte access to \p type is solved faster
 * through its members than as a shift of its bits, 0 for never. An array of
 * structs adds a second offset to resolve, which several writes to a small
 * struct do not pay back. */
static unsigned int member_walk_bytes(const type2tc &type, const namespacet &ns)
{
  if (is_complex_type(type))
    return 0;
  unsigned int bytes = 0;
  for (const type2tc &m : to_struct_type(type).members)
  {
    const type2tc t = ns.follow(m);
    if (is_struct_type(t))
      bytes = std::max(bytes, member_walk_bytes(t, ns));
    else if (is_array_type(t))
    {
      const bool of_structs =
        is_struct_type(ns.follow(get_base_array_subtype(t)));
      bytes = std::max(bytes, of_structs ? 1024u : 128u);
    }
  }
  return bytes;
}

/* A byte access satisfies every alignment rule, so it can go to the struct's
 * bits instead of its members, but not under --ir, where a struct has no
 * bits. */
bool dereferencet::byte_access_reads_struct_bits(
  const type2tc &struct_type,
  unsigned int access_sz) const
{
  if (
    access_sz != config.ansi_c.char_width ||
    options.get_bool_option("int-encoding"))
    return false;
  const unsigned int walk_from = member_walk_bytes(struct_type, ns);
  return walk_from == 0 || type_byte_size(struct_type, &ns) < walk_from ||
         !is_whole_byte_integers(struct_type, ns);
}

void dereferencet::construct_from_dyn_struct_offset(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  unsigned long alignment,
  modet mode,
  const expr2tc *failed_symbol)
{
  unsigned int access_sz = type_byte_size_bits(type).to_uint64();

  if (byte_access_reads_struct_bits(value->type, access_sz))
  {
    uint64_t struct_bits = type_byte_size_bits(value->type, &ns).to_uint64();
    value = bitcast2tc(get_uint_type(struct_bits), value);
    return construct_from_dyn_offset(value, offset, type);
  }

  // For each element of the struct, look at the alignment, and produce an
  // appropriate access (that we'll switch on).
  const type2tc layout = struct_layout(value->type);
  const struct_type2t &struct_type = to_struct_type(layout);
  expr2tc bits_offset = offset;

  expr2tc failed_container;
  if (failed_symbol == nullptr)
    failed_container = make_failed_symbol(type);
  else
    failed_container = *failed_symbol;

  // A list of guards, and outcomes. The result should be a gigantic
  // if-then-else chain based on those guards.
  std::list<std::pair<expr2tc, expr2tc>> extract_list;

  unsigned int i = 0;
  for (type2tc it : struct_type.members)
  {
    BigInt offs =
      member_offset_bits(value->type, struct_type.member_names[i], &ns);

    // Compute some kind of guard
    it = ns.follow(it);
    BigInt field_size = type_byte_size_bits(it, &ns);

    // A sub-byte access, such as a bit-field read, starts at the member
    // which holds it and has its width.
    if (access_sz % config.ansi_c.char_width != 0 && field_size == access_sz)
    {
      expr2tc field = member2tc(it, value, struct_type.member_names[i]);
      if (!base_type_eq(field->type, type, ns))
        field = bitcast2tc(type, field);
      extract_list.emplace_back(
        equality2tc(bits_offset, constant_int2tc(offset->type, offs)), field);
      i++;
      continue;
    }

    if (
      skips_member(
        value,
        offset,
        type,
        guard,
        alignment,
        mode,
        offs,
        field_size,
        extract_list))
    {
      i++;
      continue;
    }

    expr2tc field_offset = constant_int2tc(offset->type, offs);
    expr2tc field_top = constant_int2tc(offset->type, offs + field_size);
    expr2tc lower_bound = greaterthanequal2tc(bits_offset, field_offset);
    expr2tc upper_bound = lessthan2tc(bits_offset, field_top);
    expr2tc field_guard = and2tc(lower_bound, upper_bound);
    expr2tc field = member2tc(it, value, struct_type.member_names[i]);
    expr2tc new_offset = sub2tc(offset->type, offset, field_offset);
    simplify(new_offset);

    if (is_struct_type(it))
    {
      // Handle recursive structs
      construct_from_dyn_struct_offset(
        field, new_offset, type, guard, alignment, mode, &failed_container);
      extract_list.emplace_back(field_guard, field);
    }
    else if (is_array_type(it))
    {
      construct_from_array(field, new_offset, type, guard, mode, alignment);
      extract_list.emplace_back(field_guard, field);
    }
    else if (
      alignment >= config.ansi_c.word_size &&
      it->get_width() == type->get_width())
    {
      // This is fully aligned, just pull it out and possibly cast,
      // XXX endian?
      if (!base_type_eq(field->type, type, ns))
        field = bitcast2tc(type, field);
      extract_list.emplace_back(field_guard, field);
    }
    else
    {
      // Try to resolve this recursively
      guard2tc newguard(guard);
      newguard.add(field_guard);
      build_reference_rec(field, new_offset, type, newguard, mode, alignment);
      extract_list.emplace_back(field_guard, field);
    }

    // Emplaced after the field's own arm, so they take precedence (#10045).
    add_arms_from(
      value,
      offset,
      type,
      guard,
      alignment,
      mode,
      std::max(offs, offs + field_size - access_sz + config.ansi_c.char_width),
      offs + field_size,
      extract_list);

    i++;
  }

  // Build up the new value, switching on the field guard, with the failed
  // symbol at the base.
  expr2tc new_value = failed_container;
  for (const auto &it : extract_list)
    new_value = if2tc(type, it.first, it.second, new_value);

  value = new_value;
}

/* The offsets into \p container at which a \p type access can start are
 * multiples of this: of the known \p alignment and, unless the access is
 * packed, of the access type's, taken modulo the container's size, since the
 * container may be an array element (#10088). Not even under --no-align-check:
 * a byte step there gives every access through an integer-derived pointer an
 * arm per byte, so a misaligned spanning access is still dropped. A CBMC
 * goto-binary's producer asserts the alignment it needs, so there the type's
 * does not apply (#10891). */
BigInt dereferencet::spanning_step(
  const type2tc &type,
  const type2tc &container,
  unsigned long alignment,
  modet mode)
{
  uint64_t step = std::max<uint64_t>(alignment, config.ansi_c.char_width);
  if (!mode.unaligned && !options.get_bool_option("producer-asserts-alignment"))
  {
    const BigInt type_align = std::min(
      ::alignment(migrate_type_back(type), ns),
      ::alignment(migrate_type_back(container), ns));
    step = std::max<uint64_t>(step, type_align.to_uint64() * 8);
  }
  return std::gcd(step, type_byte_size_bits(container, &ns).to_uint64());
}

void dereferencet::add_arms_from(
  const expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  unsigned long alignment,
  modet mode,
  const BigInt &first,
  const BigInt &field_end,
  std::list<std::pair<expr2tc, expr2tc>> &extract_list)
{
  const unsigned int access_sz = type_byte_size_bits(type).to_uint64();
  // The arms are stitched from whole bytes.
  if (access_sz % config.ansi_c.char_width != 0)
    return;
  const BigInt struct_bits = type_byte_size_bits(value->type, &ns);
  const BigInt step = spanning_step(type, value->type, alignment, mode);
  for (BigInt p = (first + step - 1) / step * step;
       p < field_end && p + access_sz <= struct_bits;
       p += step)
  {
    const expr2tc at_p = equality2tc(offset, constant_int2tc(offset->type, p));
    // Integer encoding has no bytes of a struct to stitch, so such a store
    // would be dropped; a read is left a free value (#10089).
    if (options.get_bool_option("int-encoding"))
    {
      if (is_write(mode))
      {
        guard2tc spanning_guard(guard);
        spanning_guard.add(at_p);
        dereference_failure(
          "pointer dereference",
          "Store spanning struct members under integer encoding",
          spanning_guard);
      }
      continue;
    }
    extract_list.emplace_back(
      at_p, bitcast2tc(type, stitch_across_members(value, p, access_sz)));
  }
}

expr2tc dereferencet::stitch_across_members(
  const expr2tc &value,
  const BigInt &start,
  unsigned int bits)
{
  const unsigned int width = config.ansi_c.char_width;
  std::vector<expr2tc> bytes;
  for (BigInt pos = start; pos < start + bits; pos += width)
  {
    expr2tc byte = byte_of_struct(value, pos);
    if (is_nil_expr(byte))
      byte = bit_field_byte(value, pos);
    bytes.push_back(byte);
  }
  return stitch_together_from_byte_array(bytes.size(), bytes);
}

expr2tc dereferencet::byte_of_struct(const expr2tc &value, const BigInt &pos)
{
  const type2tc layout = struct_layout(value->type);
  const struct_type2t &struct_type = to_struct_type(layout);
  const unsigned int width = config.ansi_c.char_width;
  for (unsigned int i = 0; i < struct_type.members.size(); i++)
  {
    const irep_idt &name = struct_type.member_names[i];
    const type2tc member_type = ns.follow(struct_type.members[i]);
    const BigInt m_offs = member_offset_bits(value->type, name, &ns);
    const BigInt m_size = type_byte_size_bits(member_type, &ns);
    if (
      m_offs % width == 0 && m_size % width == 0 && m_offs <= pos &&
      pos < m_offs + m_size)
      return extract_bytes(
        member2tc(member_type, value, name),
        1,
        gen_ulong((pos - m_offs) / width))[0];
  }
  // Reading a bitfield byte from the whole struct would make a store rewrite
  // every member, pointers included.
  return expr2tc();
}

// A union's arms overlay one another, whichever last stored it (#10891).
expr2tc dereferencet::byte_of_union(const expr2tc &value, const BigInt &pos)
{
  const unsigned int width = config.ansi_c.char_width;
  assert(pos % width == 0);
  return extract_bytes(value, 1, gen_ulong(pos / width))[0];
}

expr2tc dereferencet::bit_field_byte(const expr2tc &value, const BigInt &pos)
{
  const struct_type2t &struct_type = to_struct_type(value->type);
  const unsigned int width = config.ansi_c.char_width;
  const bool big_endian =
    config.ansi_c.endianess == configt::ansi_ct::IS_BIG_ENDIAN;
  // Struct bit k of a member at offset o is its bit k - o counted from the
  // least significant end on little-endian targets, the most on big-endian.
  expr2tc byte;
  BigInt covered = 0;
  for (unsigned int i = 0; i < struct_type.members.size(); i++)
  {
    const irep_idt &name = struct_type.member_names[i];
    const type2tc member_type = ns.follow(struct_type.members[i]);
    const BigInt m_offs = member_offset_bits(value->type, name, &ns);
    const BigInt m_size = type_byte_size_bits(member_type, &ns);
    const BigInt lo = std::max(pos, m_offs);
    const BigInt hi = std::min(pos + width, m_offs + m_size);
    if (lo >= hi)
      continue;
    assert(is_bv_type(member_type));
    const unsigned int w = m_size.to_uint64();
    const unsigned int first = (lo - m_offs).to_uint64();
    const unsigned int last = (hi - m_offs).to_uint64() - 1;
    const unsigned int slice_width = last - first + 1;
    expr2tc slice = extract2tc(
      get_uint_type(slice_width),
      member2tc(member_type, value, name),
      big_endian ? w - 1 - first : last,
      big_endian ? w - 1 - last : first);
    covered += slice_width;
    if (is_nil_expr(byte))
      byte = slice;
    else
    {
      const type2tc t = get_uint_type(covered.to_uint64());
      byte = big_endian ? concat2tc(t, byte, slice) : concat2tc(t, slice, byte);
    }
  }
  assert(covered == width);
  return byte;
}

expr2tc dereferencet::stitch_across_elements(
  const expr2tc &array,
  const expr2tc &index,
  const BigInt &start,
  const type2tc &type)
{
  const type2tc &elem_type = array_or_vector_subtype(array->type);
  const BigInt elem_bits = type_byte_size_bits(elem_type, &ns);
  const BigInt access_bits = type_byte_size_bits(type, &ns);
  if (
    !(has_struct_layout(elem_type) || is_union_type(elem_type)) ||
    !is_scalar_type(type) || start + access_bits <= elem_bits ||
    options.get_bool_option("int-encoding"))
    return expr2tc();

  const unsigned int width = config.ansi_c.char_width;
  std::vector<expr2tc> bytes;
  for (BigInt pos = start; pos < start + access_bits; pos += width)
  {
    expr2tc elem_index = add2tc(
      index->type,
      index,
      constant_int2tc(index->type, (pos / elem_bits).to_uint64()));
    simplify(elem_index);
    const expr2tc elem = index2tc(elem_type, array, elem_index);
    const BigInt elem_pos = pos % elem_bits;
    expr2tc byte = is_union_type(elem) ? byte_of_union(elem, elem_pos)
                                       : byte_of_struct(elem, elem_pos);
    if (is_nil_expr(byte))
      byte = bit_field_byte(elem, elem_pos);
    bytes.push_back(byte);
  }
  return bitcast2tc(type, stitch_together_from_byte_array(bytes.size(), bytes));
}

void dereferencet::add_element_spanning_arms(
  expr2tc &value,
  const expr2tc &array,
  const expr2tc &index,
  const expr2tc &offset,
  const type2tc &type,
  unsigned long alignment,
  modet mode)
{
  const type2tc &elem_type = array_or_vector_subtype(array->type);
  const BigInt elem_bits = type_byte_size_bits(elem_type, &ns);
  const BigInt step = spanning_step(type, elem_type, alignment, mode);
  BigInt p = std::max(
    BigInt(0),
    elem_bits - type_byte_size_bits(type, &ns) + config.ansi_c.char_width);
  for (p = (p + step - 1) / step * step; p < elem_bits; p += step)
  {
    expr2tc spanning = stitch_across_elements(array, index, p, type);
    if (is_nil_expr(spanning))
      continue;
    value = if2tc(
      type,
      equality2tc(offset, constant_int2tc(offset->type, p)),
      spanning,
      value);
  }
}

void dereferencet::construct_from_dyn_offset(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type)
{
  expr2tc orig_value = value;

  assert(config.ansi_c.endianess != configt::ansi_ct::NO_ENDIANESS);
  assert(is_scalar_type(value));

  // If source and dest types match, then this access either is a direct hit
  // with offset == 0, or is out of bounds and should be a free value.
  if (base_type_eq(value->type, type, ns))
  {
    // Is offset zero?
    expr2tc eq = equality2tc(offset, gen_zero(offset->type));

    // Yes -> value, no -> free value
    expr2tc free_result = make_failed_symbol(type);
    expr2tc result = if2tc(type, eq, value, free_result);

    value = result;
    return;
  }

  expr2tc replaced_dyn_offset = replace_dyn_offset_with_zero(offset);
  simplify(replaced_dyn_offset);
  unsigned int num_bytes = compute_num_bytes_to_extract(
    replaced_dyn_offset, type_byte_size_bits(type).to_uint64());
  // Converting offset to bytes before bytes extraction
  expr2tc offset_bytes = typecast2tc(
    size_type2(), div2tc(offset->type, offset, gen_long(offset->type, 8)));
  simplify(offset_bytes);

  // Extracting and stitching bytes together
  value = stitch_together_from_byte_array(
    num_bytes, extract_bytes(value, num_bytes, offset_bytes));

  // Extracting bits from the produced bv
  value = extract_bits_from_byte_array(
    value, offset, type_byte_size_bits(type).to_uint64());
  value = bitcast2tc(type, value);
}

void dereferencet::construct_from_multidir_array(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  unsigned long alignment,
  modet mode)
{
  assert(is_array_type(value));
  const array_type2t arr_type = to_array_type(value->type);

  // Right: any access across the boundary of the outer dimension of this array
  // is an alignment violation as that can possess extra padding.
  // So, divide the offset by size of the inner dimension, make an index2t, and
  // construct a reference to that.
  expr2tc subtype_sz = type_byte_size_bits_expr(arr_type.subtype);
  if (subtype_sz->type != offset->type)
  {
    /* TODO: subtype_sz is in bits (with its type being bitsize_type2()).
     *       Need to make sure that this typecast is not truncating high bits.
     */
    subtype_sz = typecast2tc(offset->type, subtype_sz);
  }

  expr2tc div = div2tc(offset->type, offset, subtype_sz);
  simplify(div);

  expr2tc outer_idx = index2tc(arr_type.subtype, value, div);
  value = outer_idx;

  expr2tc mod = modulus2tc(offset->type, offset, subtype_sz);
  simplify(mod);

  construct_from_array(value, mod, type, guard, mode, alignment);
}

// Whether a struct or union of type read at offset_bits into a constant-size
// array extends past the element it starts in.
static bool aggregate_spans_elements(
  const type2tc &array_type,
  const BigInt &offset_bits,
  const type2tc &type)
{
  if (
    !is_array_type(array_type) ||
    !(is_struct_type(type) || is_union_type(type)) ||
    is_nil_expr(to_array_type(array_type).array_size) ||
    !is_constant_int2t(to_array_type(array_type).array_size))
    return false;
  const BigInt elem_bits =
    type_byte_size_bits(to_array_type(array_type).subtype);
  return elem_bits > 0 &&
         offset_bits % elem_bits + type_byte_size_bits(type) > elem_bits;
}

// Whether a struct or union of type read at offset_bits into a member of
// member_bits extends past that member.
static bool aggregate_wider_than_member(
  const type2tc &type,
  const BigInt &offset_bits,
  const BigInt &member_bits)
{
  return (is_struct_type(type) || is_union_type(type)) &&
         offset_bits + type_byte_size_bits(type) > member_bits;
}

void dereferencet::construct_struct_ref_from_const_offset_array(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode,
  unsigned long alignment)
{
  const constant_int2t &intref = to_constant_int2t(offset);

  assert(is_array_or_vector_type(value));

  // All in all: we don't care what's being accessed at this level, unless
  // this struct is being constructed out of a byte array. If that's
  // not the case, just let the array recursive handler handle it. It'll bail
  // if access is unaligned, and reduces us to constructing a constant
  // reference from the base subtype, through the correct recursive handler.
  // A vector of bytes takes that handler too: it stitches the bytes itself.
  if (
    is_vector_type(value->type) ||
    !is_byte_type(get_base_array_subtype(value->type)))
  {
    // A struct or union spanning several elements, e.g. struct { S a, b; }
    // read from S arr[2] (#10888) or union { char c[2]; } from a union array
    // (#11474), is rebuilt member by member.
    if (aggregate_spans_elements(value->type, intref.value, type))
    {
      expr2tc rebuilt =
        construct_struct_from_members(value, intref.value, type, guard, mode);
      if (!is_nil_expr(rebuilt))
      {
        value = rebuilt;
        return;
      }
    }
    construct_from_array(value, offset, type, guard, mode, alignment);
    return;
  }

  // Access is creating a structure/union reference from on top of a byte
  // array. Clearly, this is an expensive operation, but it's necessary for
  // the implementation of malloc.
  assert(is_struct_type(type) || is_union_type(type));

  if (is_union_type(type))
  {
    if (is_empty_union(type))
    {
      value = make_failed_symbol(type);
      return;
    }
    const union_type2t &uniontype = to_union_type(type);
    // For unions all members overlap at the same offset; reconstruct using
    // the widest member.
    const size_t i = widest_union_member(uniontype);
    expr2tc target = value;
    build_reference_rec(
      target, gen_ulong(intref.value), uniontype.members[i], guard, mode);
    std::vector<expr2tc> fields = {target};
    value = constant_union2tc(type, uniontype.member_names[i], fields);
    return;
  }

  const struct_type2t &structtype = to_struct_type(type);
  if (structtype.members.empty())
  {
    value = make_failed_symbol(type);
    return;
  }
  std::vector<expr2tc> fields;
  BigInt struct_offset = intref.value;
  for (const type2tc &target_type : structtype.members)
  {
    expr2tc target;
    if (is_array_type(target_type))
    {
      target = stitch_together_from_byte_array(
        target_type, value, gen_ulong(struct_offset));
    }
    else
    {
      target = value; // The byte array;
      build_reference_rec(
        target, gen_ulong(struct_offset), target_type, guard, mode);
    }
    fields.push_back(target);
    struct_offset += type_byte_size_bits(target_type);
  }

  // We now have a vector of fields reconstructed from the byte array
  value = constant_struct2tc(type, fields);
}

void dereferencet::construct_struct_ref_from_const_offset(
  expr2tc &value,
  const expr2tc &offs,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  // Minimal effort: the moment that we can throw this object out due to an
  // incompatible type, we do.
  const constant_int2t &intref = to_constant_int2t(offs);
  BigInt type_size = type_byte_size_bits(type);

  if (has_struct_layout(value) || is_union_type(value))
  {
    // Right. In this situation, there are several possibilities. First, if the
    // offset is zero, and the struct type is compatible, we've succeeded.
    // If the offset isn't zero or the type is not compatible, then there are
    // some possibilities:
    //
    //   a) it's a misaligned access, which is an error
    //   b) there's a member within that we should recurse to.

    // Good, just return this expression.
    if ((intref.value == 0) && dereference_type_compare(value, type))
      return;

    // If it's not compatible, recurse into the next relevant field to see if
    // we can construct a ref in there. This would match structs within structs
    // (but compatible check already gets that;), arrays of structs; and other
    // crazy inside structs.

    const std::vector<type2tc> &members = struct_union_members(value->type);
    const std::vector<irep_idt> &member_names =
      struct_union_member_names(value->type);
    unsigned int i = 0;
    for (auto const &it : members)
    {
      BigInt offs = member_offset_bits(value->type, member_names[i]);
      BigInt size = type_byte_size_bits(it);

      // Zero-sized members span an empty range, so the normal range check
      // [offs, offs+size) never matches. Handle them by requiring an exact
      // offset match, then dispatching separately from non-zero-sized ones.
      bool in_range = (size != 0)
                        ? (intref.value >= offs && intref.value < (offs + size))
                        : (intref.value == offs);

      // A struct or union wider than the member it starts in is not read from
      // that member alone; it is rebuilt member by member below (#10888).
      if (
        !is_scalar_type(it) && in_range &&
        !aggregate_wider_than_member(type, intref.value - offs, size))
      {
        if (size == 0)
        {
          // Zero-sized member and we don't want a zero-sized type: skip.
          if (type_size != 0)
            goto cont;

          // Both the member and the target are zero-sized. Access this member
          // only if its type matches; otherwise try the next member.
          expr2tc member = member2tc(it, value, member_names[i]);
          if (!dereference_type_compare(member, type))
            goto cont;
          value = member;
          return;
        }

        // Non-zero-sized substruct: recurse to continue the search.
        BigInt new_offs = intref.value - offs;
        expr2tc offs_expr = gen_ulong(new_offs);
        value = member2tc(it, value, member_names[i]);
        build_reference_rec(value, offs_expr, type, guard, mode);
        return;
      }
    cont:
      i++;
    }

    // A struct or union laid over scalar members whose names or types differ
    // from its own, e.g. struct { char a, b; } read as struct { char c, d; }
    // (#10888) or struct { int i; } as union { char b[4]; } (#10939).
    expr2tc rebuilt =
      construct_struct_from_members(value, intref.value, type, guard, mode);
    if (!is_nil_expr(rebuilt))
    {
      value = rebuilt;
      return;
    }

    // Fell out of that loop. Either this offset is out of range, or lies in
    // padding.
    dereference_failure(
      "Memory model", "Object accessed with illegal offset", guard);
    return;
  }
  log_error(
    "Unexpectedly {} type'd argument to construct_struct_ref",
    get_type_id(value->type));
  abort();
}

expr2tc dereferencet::construct_member_from_members(
  const expr2tc &value,
  const BigInt &member_offs,
  const type2tc &member_type,
  const guard2tc &guard,
  modet mode)
{
  expr2tc field = value;
  // A scalar that no source field matches exactly may straddle source
  // scalars (a packed target), so it is taken from the bytes; a matching
  // field is read directly, which keeps a pointer's object.
  if (
    is_scalar_type(member_type) &&
    !has_field_at(value->type, member_offs, member_type, ns) &&
    occupies_whole_bytes(member_offs, type_byte_size_bits(member_type)) &&
    !options.get_bool_option("int-encoding"))
    construct_from_bytes(field, gen_ulong(member_offs), member_type);
  else
    build_reference_rec(
      field, gen_ulong(member_offs), member_type, guard, mode);
  return field;
}

expr2tc dereferencet::construct_struct_from_members(
  const expr2tc &value,
  const BigInt &offset_bits,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  if (
    !(is_struct_type(type) || is_union_type(type)) ||
    offset_bits + type_byte_size_bits(type) > type_byte_size_bits(value->type))
    return expr2tc();

  // A union is built through a member spanning all of it, so that a write
  // through the result reaches every byte (#10939).
  if (is_union_type(type))
  {
    const union_type2t &uniontype = to_union_type(type);
    const BigInt size = type_byte_size_bits(type);
    // A union is as wide as its widest member, and a zero-sized one never
    // gets here (build_reference_rec returns early for it).
    const auto member = std::find_if(
      uniontype.members.begin(),
      uniontype.members.end(),
      [&size](const type2tc &m) { return type_byte_size_bits(m) == size; });
    assert(member != uniontype.members.end());
    const size_t i = member - uniontype.members.begin();
    expr2tc field =
      construct_member_from_members(value, offset_bits, *member, guard, mode);
    if (is_nil_expr(field))
      return expr2tc();
    return constant_union2tc(
      type, uniontype.member_names[i], std::vector<expr2tc>{field});
  }

  const struct_type2t &structtype = to_struct_type(type);
  std::vector<expr2tc> fields;
  for (size_t i = 0; i < structtype.members.size(); i++)
  {
    const BigInt member_offs =
      offset_bits + member_offset_bits(type, structtype.member_names[i], &ns);
    expr2tc field = construct_member_from_members(
      value, member_offs, structtype.members[i], guard, mode);
    if (is_nil_expr(field))
      return expr2tc();
    fields.push_back(field);
  }
  return constant_struct2tc(type, fields);
}

void dereferencet::construct_struct_ref_from_dyn_offset(
  expr2tc &value,
  const expr2tc &offs,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  if (
    is_empty_union(type) ||
    (is_struct_type(type) && to_struct_type(type).members.empty()))
  {
    value = make_failed_symbol(type);
    return;
  }

  // This is much more complicated -- because we don't know the offset here,
  // we need to go through all the possible fields that this might (legally)
  // resolve to and switch on them; then assert that one of them is accessed.
  // So:
  std::list<std::pair<expr2tc, expr2tc>> resolved_list;

  construct_struct_ref_from_dyn_offs_rec(
    value, offs, type, guard, gen_true_expr(), mode, resolved_list);

  if (resolved_list.size() == 0)
  {
    // No legal accesses.
    value = expr2tc();
    bad_base_type_failure(guard, "legal dynamic offset", "nothing");
    return;
  }

  // Switch on the available offsets.
  expr2tc result = make_failed_symbol(type);
  for (std::list<std::pair<expr2tc, expr2tc>>::const_iterator it =
         resolved_list.begin();
       it != resolved_list.end();
       ++it)
  {
    result = if2tc(type, it->first, it->second, result);
  }

  value = result;

  // Finally, record an assertion that if none of those accesses were legal,
  // then it's an illegal access.
  expr2tc accuml = gen_false_expr();
  for (std::list<std::pair<expr2tc, expr2tc>>::const_iterator it =
         resolved_list.begin();
       it != resolved_list.end();
       ++it)
  {
    accuml = or2tc(accuml, it->first);
  }

  accuml = not2tc(accuml);
  guard2tc tmp_guard = guard;
  tmp_guard.add(accuml);
  bad_base_type_failure(tmp_guard, "legal dynamic offset", "illegal offset");
}

void dereferencet::construct_struct_ref_from_dyn_offs_members(
  const expr2tc &value,
  const expr2tc &offs,
  const type2tc &type,
  const guard2tc &guard,
  const expr2tc &accuml_guard,
  modet mode,
  std::list<std::pair<expr2tc, expr2tc>> &output)
{
  const type2tc layout = struct_layout(value->type);
  const struct_type2t &struct_type = to_struct_type(layout);
  unsigned int i = 0;
  for (auto const &it : struct_type.members)
  {
    // Quickly skip over scalar subtypes.
    if (is_scalar_type(it))
    {
      i++;
      continue;
    }

    BigInt memb_offs =
      member_offset_bits(value->type, struct_type.member_names[i]);
    BigInt size = type_byte_size_bits(it);
    expr2tc memb_offs_expr = gen_long(bitsize_type2(), memb_offs);
    expr2tc limit_expr = gen_long(offs->type, memb_offs + size);
    expr2tc memb = member2tc(it, value, struct_type.member_names[i]);

    // Compute a guard and update the offset for an access to this field.
    // Guard is that the offset is in the range of this field. Offset has
    // offset to this field subtracted.
    expr2tc new_offset = sub2tc(offs->type, offs, memb_offs_expr);
    expr2tc gte = greaterthanequal2tc(offs, memb_offs_expr);
    expr2tc lt = lessthan2tc(offs, limit_expr);
    expr2tc range_guard = and2tc(accuml_guard, and2tc(gte, lt));

    simplify(new_offset);
    construct_struct_ref_from_dyn_offs_rec(
      memb, new_offset, type, guard, range_guard, mode, output);
    i++;
  }
}

static expr2tc at_offset_zero(const expr2tc &offs, const expr2tc &accuml_guard)
{
  return and2tc(accuml_guard, equality2tc(offs, gen_long(offs->type, 0)));
}

/// The pointer @p value as the equally wide one-field struct @p type, possibly
/// nested, or nil for any other type. Building the struct around the pointer
/// keeps the object it points to when the struct is written. Unions, arrays and
/// split fields are refused.
static expr2tc wrap_pointer(const expr2tc &value, const type2tc &type)
{
  if (is_pointer_type(type) || is_bv_type(type))
    return bitcast2tc(type, value);
  if (!is_struct_type(type) || to_struct_type(type).members.size() != 1)
    return expr2tc();
  expr2tc field = wrap_pointer(value, to_struct_type(type).members[0]);
  if (is_nil_expr(field))
    return expr2tc();
  return constant_struct2tc(type, std::vector<expr2tc>{field});
}

/// An element of a scalar array is a legal struct/union access at offset 0
/// when the sizes match, as in build_reference_rec's constant-offset scalar
/// case (#10891). The solver cannot bitcast a pointer to a struct, so a pointer
/// is only accessed as a struct that wraps it (#12810).
static void add_scalar_element_candidate(
  const expr2tc &value,
  const expr2tc &offs,
  const type2tc &type,
  const expr2tc &accuml_guard,
  std::list<std::pair<expr2tc, expr2tc>> &output)
{
  if (
    !is_scalar_type(value->type) ||
    value->type->get_width() != type->get_width())
    return;
  expr2tc element = is_pointer_type(value->type) ? wrap_pointer(value, type)
                                                 : bitcast2tc(type, value);
  if (!is_nil_expr(element))
    output.emplace_back(at_offset_zero(offs, accuml_guard), element);
}

void dereferencet::add_rebuilt_struct_candidate(
  const expr2tc &value,
  const expr2tc &offs,
  const type2tc &type,
  const guard2tc &guard,
  const expr2tc &accuml_guard,
  modet mode,
  std::list<std::pair<expr2tc, expr2tc>> &output)
{
  expr2tc offs_is_zero = at_offset_zero(offs, accuml_guard);
  guard2tc tmp_guard = guard;
  tmp_guard.add(offs_is_zero);
  expr2tc rebuilt =
    construct_struct_from_members(value, BigInt(0), type, tmp_guard, mode);
  if (!is_nil_expr(rebuilt))
    output.emplace_back(offs_is_zero, rebuilt);
}

void dereferencet::add_stitched_struct_candidate(
  const expr2tc &value,
  const expr2tc &offs,
  const expr2tc &arr_size_in_bits,
  const type2tc &type,
  const guard2tc &guard,
  const expr2tc &accuml_guard,
  modet mode,
  std::list<std::pair<expr2tc, expr2tc>> &output)
{
  const type2tc &subtype = to_array_type(value->type).subtype;
  /* An element's own type is read whole by the element path, and in C a struct
   * as aligned as the element starts where the member walk finds it, so only
   * a less aligned one, such as a packed struct, can straddle two elements. A
   * CBMC goto-binary need not carry `packed`, so there any other type can. */
  const bool aggregate = is_structure_type(subtype);
  if (
    !(is_struct_type(type) || is_union_type(type)) ||
    !(is_bv_type(subtype) || aggregate) ||
    (aggregate && base_type_eq(type, subtype, ns)) ||
    (aggregate && !options.get_bool_option("producer-asserts-alignment") &&
     ::alignment(migrate_type_back(type), ns) >=
       ::alignment(migrate_type_back(subtype), ns)))
    return;
  expr2tc size = gen_long(offs->type, type_byte_size_bits(type));
  expr2tc fits = and2tc(
    accuml_guard,
    and2tc(
      lessthanequal2tc(size, arr_size_in_bits),
      lessthanequal2tc(offs, sub2tc(offs->type, arr_size_in_bits, size))));
  simplify(fits);
  guard2tc tmp_guard = guard;
  tmp_guard.add(fits);
  // The struct's own alignment, not its width, is what the access needs.
  if (!mode.unaligned)
    check_alignment(
      ::alignment(migrate_type_back(type), ns) * 8, offs, tmp_guard, value);
  modet unaligned_mode = mode;
  unaligned_mode.unaligned = true;
  // From aggregate elements the struct is stitched as an integer of its width.
  const type2tc target =
    is_bv_type(subtype) ? type
                        : get_uint_type(type_byte_size_bits(type).to_uint64());
  expr2tc stitched = value;
  construct_from_array(stitched, offs, target, tmp_guard, unaligned_mode, 8);
  output.emplace_back(
    fits, target == type ? stitched : bitcast2tc(type, stitched));
}

void dereferencet::construct_struct_ref_from_dyn_offs_rec(
  const expr2tc &value,
  const expr2tc &offs,
  const type2tc &type,
  const guard2tc &guard,
  const expr2tc &accuml_guard,
  modet mode,
  std::list<std::pair<expr2tc, expr2tc>> &output)
{
  // Look for all the possible offsets that could result in a legitimate access
  // to the given (struct?) type. Insert into the output list, with a guard
  // based on the 'offs' argument, that identifies when this field is legally
  // accessed.

  // Is this a non-byte-array array?
  if (
    is_array_type(value->type) &&
    !is_byte_type(get_base_array_subtype(value->type)))
  {
    const array_type2t &arr_type = to_array_type(value->type);
    // We can legally access various offsets into arrays. Generate an index
    // and recurse. The complicated part is the new offset and guard: we need
    // to guard for offsets that are inside this array, and modulus the offset
    // by the array size.

    BigInt subtype_size = type_byte_size_bits(arr_type.subtype);
    expr2tc sub_size = constant_int2tc(offs->type, subtype_size);
    expr2tc div = div2tc(offs->type, offs, sub_size);
    expr2tc mod = modulus2tc(offs->type, offs, sub_size);
    expr2tc index = index2tc(arr_type.subtype, value, div);

    // We have our index; now compute guard/offset. Guard expression is
    // (offs >= 0 && offs < size_of_this_array)
    expr2tc new_offset = mod;
    expr2tc gte = greaterthanequal2tc(offs, gen_long(offs->type, 0));
    expr2tc range_guard = and2tc(accuml_guard, gte);

    if (!arr_type.size_is_infinite)
    {
      expr2tc array_size = arr_type.array_size;
      if (array_size->type != sub_size->type)
        array_size = typecast2tc(sub_size->type, array_size);
      expr2tc arr_size_in_bits = mul2tc(sub_size->type, array_size, sub_size);
      expr2tc lt = lessthan2tc(offs, arr_size_in_bits);
      range_guard = and2tc(accuml_guard, lt);

      add_stitched_struct_candidate(
        value,
        offs,
        arr_size_in_bits,
        type,
        guard,
        and2tc(accuml_guard, gte),
        mode,
        output);
    }
    simplify(range_guard);

    construct_struct_ref_from_dyn_offs_rec(
      index, new_offset, type, guard, range_guard, mode, output);
    return;
  }

  if (has_struct_layout(value))
  {
    // OK. If this type is compatible and matches, we're good. There can't
    // be any subtypes in this struct that match because then it'd be defined
    // recursively.
    expr2tc tmp = value;
    if (dereference_type_compare(tmp, type))
    {
      // Excellent. Guard that the offset is zero.
      // Still need to consider the fields, though, since the offset is dynamic.
      expr2tc offs_is_zero = at_offset_zero(offs, accuml_guard);
      output.emplace_back(offs_is_zero, tmp);

      // An exact match is the whole object: a member can then only compare
      // as a base class of it, and taking one would downcast it.
      if (tmp == value)
        return;
    }
    else
      add_rebuilt_struct_candidate(
        value, offs, type, guard, accuml_guard, mode, output);

    // It's not compatible, but a subtype may be. Iterate over all of them.
    construct_struct_ref_from_dyn_offs_members(
      value, offs, type, guard, accuml_guard, mode, output);
    return;
  }

  if (is_union_type(value->type))
  {
    // Handle union types. All members of a union are at offset 0.
    // If target type matches, guard that offset is zero and return.
    expr2tc tmp = value;
    if (dereference_type_compare(tmp, type))
    {
      expr2tc offs_is_zero = at_offset_zero(offs, accuml_guard);
      output.emplace_back(offs_is_zero, tmp);
    }
    else
      add_rebuilt_struct_candidate(
        value, offs, type, guard, accuml_guard, mode, output);

    // For union members, all are at offset 0, so recurse into each member
    // that could contain the target type.
    const union_type2t &union_type = to_union_type(value->type);
    unsigned int i = 0;
    for (auto const &it : union_type.members)
    {
      if (is_scalar_type(it))
      {
        i++;
        continue;
      }

      // All union members are at offset 0
      expr2tc memb = member2tc(it, value, union_type.member_names[i]);

      construct_struct_ref_from_dyn_offs_rec(
        memb, offs, type, guard, accuml_guard, mode, output);
      i++;
    }
    return;
  }

  if (
    is_array_type(value->type) &&
    is_byte_type(get_base_array_subtype(value->type)))
  {
    // This is a byte array. We can reconstruct a structure from this, if
    // we don't overflow bounds. Start by encoding an assertion.
    guard2tc tmp(guard);
    tmp.add(accuml_guard);

    // Only encode a bounds check if we're directly accessing an array symbol:
    // if it isn't, then it's a member of some other struct. If it's the wrong
    // size, a higher level check will encode relevant assertions.
    // Offset is converted to bits for the bounds check.
    if (is_symbol2t(value))
      bounds_check(value, offs, type, tmp);

    // We are left with constructing a structure/union from a byte array.
    if (is_struct_type(type))
    {
      std::vector<expr2tc> fields;
      const struct_type2t &structtype = to_struct_type(type);
      expr2tc array_offset = offs;
      for (const type2tc &target_type : structtype.members)
      {
        expr2tc target = value; // The byte array;

        simplify(array_offset);
        construct_struct_member_from_byte_array(
          target, array_offset, target_type, tmp, mode);
        fields.push_back(target);

        // Update dynamic offset into array
        array_offset = add2tc(
          array_offset->type,
          array_offset,
          gen_long(array_offset->type, type_byte_size_bits(target_type)));
      }

      // We now have a vector of fields reconstructed from the byte array
      expr2tc the_struct = constant_struct2tc(type, std::move(fields));
      output.emplace_back(accuml_guard, the_struct);
    }
    else if (is_union_type(type))
    {
      if (is_empty_union(type))
        return;
      const union_type2t &uniontype = to_union_type(type);
      const size_t i = widest_union_member(uniontype);
      expr2tc target = value; // The byte array
      expr2tc union_offs = offs;
      simplify(union_offs);
      build_reference_rec(target, union_offs, uniontype.members[i], tmp, mode);

      std::vector<expr2tc> members = {target};
      expr2tc the_union =
        constant_union2tc(type, uniontype.member_names[i], members);
      output.emplace_back(accuml_guard, the_union);
    }
    return;
  }

  add_scalar_element_candidate(value, offs, type, accuml_guard, output);
}

void dereferencet::construct_struct_member_from_byte_array(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  // A zero-length or flexible array member owns no bytes (C17 6.7.2.1p18).
  if (is_array_type(type) && type_byte_size_bits(type) == 0)
    value = gen_zero(type);
  else if (is_array_type(type))
    construct_from_array(value, offset, type, guard, mode);
  else
    build_reference_rec(value, offset, type, guard, mode);
}

/**************************** Dereference utilities ***************************/

void dereferencet::dereference_failure(
  const std::string &error_class,
  const std::string &error_name,
  const guard2tc &guard)
{
  // This just wraps dereference failure in a no-pointer-check check.
  if (!options.get_bool_option("no-pointer-check") && !block_assertions)
  {
    if (options.get_bool_option("conv-assert-to-assume"))
      dereference_callback.dereference_assume(guard);
    else
      dereference_callback.dereference_failure(
        error_class, error_name, guard, source_pointer);
  }
}

void dereferencet::bad_base_type_failure(
  const guard2tc &guard,
  const std::string &wants,
  const std::string &have)
{
  std::stringstream ss;
  ss << "Object accessed with incompatible base type. Wanted " << wants
     << " but got " << have;
  dereference_failure("Memory model", ss.str(), guard);
}

void dereferencet::alignment_failure(
  const std::string &error_name,
  const guard2tc &guard)
{
  // This just wraps dereference failure in a no-pointer-check check.
  if (!options.get_bool_option("no-align-check"))
    dereference_failure("Pointer alignment", error_name, guard);
}

std::vector<expr2tc> dereferencet::extract_bytes(
  const expr2tc &object,
  unsigned int num_bytes,
  const expr2tc &offset) const
{
  /* A zero-width object has no bytes to extract, and the stitching below reads
   * bytes[num_bytes - 1] -- an out-of-bounds access in ESBMC itself rather than
   * a verdict. Callers must build zero-width values without stitching. */
  if (num_bytes == 0)
  {
    log_error("dereference: cannot read a zero-width object");
    abort();
  }

  std::vector<expr2tc> bytes;
  bytes.reserve(num_bytes);

  /* The SMT backend doesn't handle byte-extract expressions on arrays. To avoid
   * extracting bytes from array symbols directly, for each byte to extract
   * build the index expressions into it in the main loop over num_bytes below.
   *
   * Since the subtypes are known statically, pre-compute the subtypes and their
   * size expressions (in case they are symbolically sized), for all array-like
   * subtypes from the outer to the inner one. If the source object is not of
   * array type, this vector will stay empty.
   */
  std::vector<std::pair<type2tc, expr2tc>> subtypes_sizes;
  type2tc base = object->type;
  const type2tc &bytetype = get_uint8_type();
  while (1)
  {
    if (is_array_type(base))
      base = to_array_type(base).subtype;
    else if (is_vector_type(base))
      base = to_vector_type(base).subtype;
    else
      break;

    subtypes_sizes.emplace_back(base, type_byte_size_expr(base));
  }

  bool base_is_byte = is_byte_type(base);
  for (unsigned i = 0; i < num_bytes; i++)
  {
    expr2tc off = offset;
    if (i)
      off = add2tc(off->type, off, gen_long(off->type, i));

    /* As the offset is dynamic, build the index expressions for each byte to
     * extract individually.  We could cache the offset expressions for each
     * subtype level since modulo circles around, but num_bytes usually is small
     * and this only works on arrays that are not VLAs. */
    expr2tc src = object;
    for (const auto &[type, size] : subtypes_sizes)
    {
      src = index2tc(type, src, div2tc(off->type, off, size));
      off = modulus2tc(off->type, off, size);
    }

    assert(src->type == base);
    if (!base_is_byte) // Don't produce a byte update of a byte.
      src = byte_extract2tc(bytetype, src, off, is_big_endian);
    else if (!is_unsignedbv_type(base))
      src = bitcast2tc(bytetype, src);

    bytes.emplace_back(src);
  }

  return bytes;
}

expr2tc dereferencet::stitch_together_from_byte_array(
  unsigned int num_bytes,
  const std::vector<expr2tc> &bytes)
{
  /* Every caller sources `bytes` from extract_bytes(), which refuses a
   * zero-width read before we get here. */
  assert(num_bytes != 0);

  // We are composing a larger data type out of bytes -- we must consider
  // what byte order we are going to stitch it together out of.
  expr2tc accuml;
  if (is_big_endian)
  {
    // First bytes at top of accumulated bitstring
    accuml = bytes[0];
    for (unsigned int i = 1; i < num_bytes; i++)
    {
      type2tc res_type = get_uint_type(accuml->type->get_width() + 8);
      accuml = concat2tc(res_type, accuml, bytes[i]);
    }
  }
  else
  {
    // Little endian, accumulate in reverse order
    accuml = bytes[num_bytes - 1];
    for (int i = num_bytes - 2; i >= 0; i--)
    {
      type2tc res_type = get_uint_type(accuml->type->get_width() + 8);
      accuml = concat2tc(res_type, accuml, bytes[i]);
    }
  }

  return accuml;
}

expr2tc dereferencet::stitch_together_from_byte_array(
  const type2tc &type,
  const expr2tc &byte_array,
  const expr2tc &offset_bits)
{
  /* TODO: check array bounds, (alignment?) */
  assert(is_array_type(byte_array));
  assert(get_base_array_subtype(byte_array->type)->get_width() == 8);

  /* Is the value to be constructed also a byte-array? */
  if (is_array_type(type) && is_constant_int2t(offset_bits))
  {
    const array_type2t &ret_type = to_array_type(type);
    const array_type2t &arr_type = to_array_type(byte_array->type);
    /* of known and matching size and zero offset? */
    if (
      is_constant_int2t(arr_type.array_size) &&
      is_constant_int2t(ret_type.array_size) &&
      to_constant_int2t(offset_bits).value == 0 &&
      arr_type.subtype == ret_type.subtype &&
      to_constant_int2t(arr_type.array_size).value ==
        to_constant_int2t(ret_type.array_size).value)
      return byte_array;
  }

  BigInt num_bits = type_byte_size_bits(type);
  // A zero-length or flexible array member owns no bytes (C17 6.7.2.1p18).
  if (num_bits == 0)
    return gen_zero(type);

  expr2tc offset_bytes =
    div2tc(offset_bits->type, offset_bits, gen_long(offset_bits->type, 8));
  simplify(offset_bytes);

  assert(num_bits.is_uint64());
  uint64_t num_bits64 = num_bits.to_uint64();
  assert(num_bits64 <= ULONG_MAX);
  unsigned int num_bytes =
    compute_num_bytes_to_extract(offset_bits, num_bits64);

  expr2tc bit_offset_in_byte =
    modulus2tc(offset_bits->type, offset_bits, gen_long(offset_bits->type, 8));
  simplify(bit_offset_in_byte);

  return bitcast2tc(
    type,
    extract_bits_from_byte_array(
      stitch_together_from_byte_array(
        num_bytes, extract_bytes(byte_array, num_bytes, offset_bytes)),
      bit_offset_in_byte,
      num_bits64));
}

// The single definition of "dynamic object" shared by the validity/free check
// and the heap-vs-stack CWE classification below: symex names every dynamic
// allocation "symex_dynamic::...". Heap allocations (malloc/calloc/realloc) use
// that bare prefix; alloca, which lives on the stack, carries the extra
// "alloca::" infix (see symex_mem() in
// goto-symex/engine/builtin_functions/memory_alloc.cpp).
static bool is_symex_dynamic_object(const std::string &id)
{
  return has_prefix(id, "symex_dynamic::");
}

void dereferencet::valid_check(
  const expr2tc &object,
  const guard2tc &guard,
  modet mode)
{
  const expr2tc &symbol = get_symbol(object);

  if (is_constant_string2t(symbol))
  {
    // always valid, but can't write or free
    if (is_write(mode))
      read_only_write_check(object, guard);
    else if (is_free(mode))
      dereference_failure(
        "pointer dereference", "free() of non-dynamic memory", guard);
  }
  else if (is_nil_expr(symbol))
  {
    // always "valid", shut up
    return;
  }
  else if (is_symbol2t(symbol))
  {
    // Hacks, but as dereferencet object isn't persistent, necessary. Fix by
    // making dereferencet persistent.
    if (
      has_prefix(
        to_symbol2t(symbol).thename.as_string(), "symex::invalid_object"))
    {
      // This is an invalid object; if we're in read or write mode, that's an
      // error.
      if (is_read(mode) || is_write(mode))
        dereference_failure("pointer dereference", "invalid pointer", guard);
      return;
    }

    const symbolt &sym = *ns.lookup(to_symbol2t(symbol).thename);
    if (is_symex_dynamic_object(sym.id.as_string()))
    {
      // Assert that it hasn't (nondeterministically) been invalidated.
      expr2tc addrof = address_of2tc(symbol->type, symbol);
      expr2tc valid_expr = valid_object2tc(addrof);
      expr2tc not_valid_expr = not2tc(valid_expr);

      guard2tc tmp_guard(guard);
      tmp_guard.add(not_valid_expr);

      std::string foo = is_free(mode) ? "invalidated dynamic object freed"
                                      : "invalidated dynamic object";
      dereference_failure("pointer dereference", foo, tmp_guard);
    }
    else
    {
      // Not dynamic; if we're in free mode, that's an error.
      if (is_free(mode))
      {
        dereference_failure(
          "pointer dereference", "free() of non-dynamic memory", guard);
        return;
      }

      // Otherwise, this is a pointer to some kind of lexical variable, with
      // either global or function-local scope. Ask symex to determine if
      // it's live.
      if (!dereference_callback.is_live_variable(symbol))
      {
        // Any access where this guard is true -> failure
        dereference_failure(
          "pointer dereference",
          "accessed expired variable pointer `" +
            get_pretty_name(to_symbol2t(symbol).thename.as_string()) + "'",
          guard);
        return;
      }

      if (is_write(mode) && !mode.havoc)
        read_only_write_check(object, guard);
    }
  }
}

bool dereferencet::is_read_only(const expr2tc &object) const
{
  const expr2tc &symbol = get_symbol(object);
  if (is_constant_string2t(symbol))
    return true;
  const symbolt *sym =
    is_symbol2t(symbol) ? ns.lookup(to_symbol2t(symbol).thename) : nullptr;
  return sym != nullptr && (is_const_static(*sym) ||
                            (sym->get_type().get_bool("#immutable_binding") &&
                             dereference_callback.is_immutable_now(symbol)));
}

void dereferencet::read_only_write_check(
  const expr2tc &object,
  const guard2tc &guard)
{
  if (is_code_type(object->type))
  {
    dereference_failure(
      "Code separation", "Program code accessed in write or free mode", guard);
    return;
  }
  if (!is_read_only(object))
    return;
  const expr2tc &symbol = get_symbol(object);
  dereference_failure(
    "pointer dereference",
    is_constant_string2t(symbol)
      ? "write access to string constant"
      : "write access to const object `" +
          get_pretty_name(to_symbol2t(symbol).thename.as_string()) + "'",
    guard);
}

// True when `obj`'s base object is a heap allocation (malloc/calloc/realloc):
// an "symex_dynamic::" object that is not the stack-resident "alloca::"
// variant. Only heap overflows map to CWE-122 (Heap-based Buffer Overflow).
// When the base is not a resolvable symbol (an unknown/nondet object), we
// deliberately fall back to the stack classification (CWE-121): symex
// dereferences per concrete object, so a genuine heap access resolves to a
// symbol here, and the fallback only affects objects whose origin is already
// unknown.
static bool is_heap_object(const expr2tc &obj, const namespacet &ns)
{
  const expr2tc &base = get_base_object(obj);
  if (!is_symbol2t(base))
    return false;
  const symbolt *sym = ns.lookup(to_symbol2t(base).thename);
  if (!sym)
    return false;
  const std::string id = sym->id.as_string();
  return is_symex_dynamic_object(id) &&
         !has_prefix(id, "symex_dynamic::alloca::");
}

static expr2tc array_access_out_of_bounds(
  const expr2tc &offset,
  const expr2tc &array_size,
  const BigInt &width)
{
  if (is_constant_int2t(array_size))
  {
    const BigInt &size = to_constant_int2t(array_size).value;
    // For offsets within the object, adding the access width cannot wrap.
    if (
      size >= width && size + width < BigInt::power2(size_type2()->get_width()))
      return greaterthan2tc(
        offset, constant_int2tc(size_type2(), size - width));
  }

  const expr2tc end =
    add2tc(size_type2(), offset, constant_int2tc(size_type2(), width));
  return or2tc(
    greaterthan2tc(offset, array_size), greaterthan2tc(end, array_size));
}

void dereferencet::bounds_check(
  const expr2tc &expr,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  const expr2tc &deref)
{
  if (options.get_bool_option("no-bounds-check"))
    return;

  assert(is_array_type(expr));
  const array_type2t arr_type = to_array_type(expr->type);

  if (config.ansi_c.cheri && !is_nil_expr(deref))
  {
    /*
     * CHERI capability bounds check:
     * Check that the dereferenced address remains within the bounds of
     * the CHERI capability associated with the pointer in it.
     *
     * Convert pointer into its raw integer address form via 'ptraddr_type2()'
     * Use capability_top2tc and capability_base2tc to get the upper and
     * lower bounds for the capability.
     *
     * cheri_bounds violation will be (addr >= top || addr < base)
     *
     */
    expr2tc addr = typecast2tc(ptraddr_type2(), deref);
    expr2tc top = capability_top2tc(deref);
    expr2tc base = capability_base2tc(deref);

    expr2tc gt = greaterthanequal2tc(addr, top);
    expr2tc lt = lessthan2tc(addr, base);
    expr2tc in_cheri_bounds = or2tc(gt, lt);
    /*
     * In CHERI Clang if a pointer is marked as can_carry_provenance does not
     * mean it must carries CHERI capability. Therefore, we need to determine
     * here whether the capacity exists.
     *
     * pointer_capability == zero ?
     */
    expr2tc is_zero = equality2tc(
      pointer_capability2tc(ptraddr_type2(), deref), gen_zero(ptraddr_type2()));
    expr2tc cap = and2tc(is_zero, in_cheri_bounds);

    guard2tc cap_guard(guard);
    cap_guard.add(cap);
    dereference_failure(
      "capability bounds", "CHERI capability bounds violated", cap_guard);
  }

  if (!arr_type.array_size)
  {
    /* Infinite size array, doesn't have bounds to check. We arrive here in two
     * situations: access to an incomplete type (originally an array, struct or
     * union) or access to an array marked to have infinite size. These cases
     * only happen when the program actually builds and dereferences pointers
     * to the object.
     *
     * We actually allow also the first case since there is not enough
     * information about the type (it's incomplete). This is in line with how
     * we handle functions with no body. See also the comments in migrate_type()
     * about incomplete types and Github issue #1210. */
    assert(arr_type.size_is_infinite);
    return;
  }

  unsigned int access_size = type_byte_size(type).to_uint64();

  expr2tc arrsize;
  if (
    is_symbol2t(expr) &&
    has_prefix(
      ns.lookup(to_symbol2t(expr).thename)->id.as_string(), "symex_dynamic::"))
  {
    // Construct a dynamic_size irep.
    expr2tc addrof = address_of2tc(expr->type, expr);
    arrsize = dynamic_size2tc(addrof);
  }
  else if (!is_constant_int2t(arr_type.array_size))
  {
    // Also a dynamic_size irep.
    expr2tc addrof = address_of2tc(expr->type, expr);
    arrsize = dynamic_size2tc(addrof);
  }
  else
  {
    // Calculate size from type.

    // Firstly, bail if this is an infinite sized array. There are no bounds
    // checks to be performed.
    if (arr_type.size_is_infinite)
      return;

    // Secondly, try to calc the size of the array.
    type2tc subtype = arr_type.subtype;
    expr2tc total_elems = typecast2tc(size_type2(), arr_type.array_size);

    // Multiply sizes of all nested array dimensions
    while (is_array_type(subtype))
    {
      const array_type2t &nested_arr_type = to_array_type(subtype);
      if (nested_arr_type.size_is_infinite)
        return;

      expr2tc nested_size =
        typecast2tc(size_type2(), nested_arr_type.array_size);
      total_elems = mul2tc(size_type2(), total_elems, nested_size);

      subtype = nested_arr_type.subtype;
    }

    expr2tc subtype_size =
      constant_int2tc(size_type2(), type_byte_size(subtype));
    arrsize = mul2tc(size_type2(), total_elems, subtype_size);
    // Keep --ir's unbounded byte-size product out of the bit-vector rewrite.
    if (!options.get_bool_option("int-encoding"))
      simplify(arrsize);
  }

  // Transforming offset to bytes
  expr2tc unsigned_offset = typecast2tc(
    size_type2(), div2tc(offset->type, offset, gen_long(offset->type, 8)));
  simplify(unsigned_offset);

  guard2tc tmp_guard1(guard);
  tmp_guard1.add(
    array_access_out_of_bounds(unsigned_offset, arrsize, access_size));
  dereference_failure(
    "array bounds",
    is_heap_object(expr, ns) ? "array bounds violated: heap object"
                             : "array bounds violated",
    tmp_guard1);
}

bool dereferencet::check_code_access(
  expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  assert(is_code_type(value) || is_code_type(type));

  if (!is_code_type(type))
  {
    dereference_failure(
      "Code separation", "Program code accessed with non-code type", guard);
    return false;
  }

  if (!is_code_type(value))
  {
    dereference_failure(
      "Code separation", "Data object accessed with code type", guard);
    return false;
  }

  if (!is_read(mode))
  {
    dereference_failure(
      "Code separation", "Program code accessed in write or free mode", guard);
  }

  // Only other constraint is that the offset has to be zero; there are no
  // other rules about what code objects look like.
  expr2tc neq = notequal2tc(offset, gen_zero(offset->type));
  guard2tc tmp_guard = guard;
  tmp_guard.add(neq);
  dereference_failure(
    "Code separation", "Program code accessed with non-zero offset", tmp_guard);

  // As for setting the 'value', it's currently already set to the base code
  // object. There's nothing we can actually change it to mean anything, so
  // don't fiddle with it.

  return true;
}

void dereferencet::check_data_obj_access(
  const expr2tc &value,
  const expr2tc &offset,
  const type2tc &type,
  const guard2tc &guard,
  modet mode)
{
  assert(!is_array_type(value));
  assert(offset->type == bitsize_type2());

  BigInt data_sz = type_byte_size_bits(value->type);
  BigInt access_sz = type_byte_size_bits(type);

  // Only erroneous thing we check for right now is that the offset is out of
  // bounds, misaligned access happens elsewhere. The highest byte read is at
  // offset+access_sz-1, so the access fails if offset+access_sz > data_sz.
  // The lower bound is not checked separately: an offset below the object
  // arrives here as a huge unsigned value. That relies on the sum not
  // wrapping, so it is rearranged into offset > data_sz-access_sz, which is
  // equivalent over the integers and cannot overflow. Adding instead let every
  // offset in [-access_sz, 0) wrap back into range (R35).
  expr2tc gt =
    access_sz > data_sz
      ? gen_true_expr()
      : greaterthan2tc(offset, gen_long(offset->type, data_sz - access_sz));

  if (!options.get_bool_option("no-bounds-check"))
  {
    guard2tc tmp_guard = guard;
    tmp_guard.add(gt);
    // A size-one heap object (e.g. malloc(sizeof(int))) is intentionally tagged
    // CWE-122 here even though CWE-122's canonical text implies a buffer/array:
    // it is still a heap out-of-bounds access, and coarsening scalar heap
    // objects to CWE-122 matches the existing read/write coarsening (the list
    // keeps both CWE-125 and CWE-787).
    dereference_failure(
      "pointer dereference",
      is_heap_object(value, ns) ? "Access to object out of bounds: heap object"
                                : "Access to object out of bounds",
      tmp_guard);
  }

  /* Also, if if it's a scalar and the access is not performed in an unaligned
   * manner (e.g. for __attribute__((packed)) structures),
   * check that the access being made is aligned. */
  if (is_complex_type(type))
    access_sz = checked_access_bits(type, ns);
  else if (!is_scalar_type(type))
    return;
  if (!mode.unaligned)
    check_alignment(access_sz, offset, guard, value);
}

BigInt dereferencet::object_base_alignment(const expr2tc &object) const
{
  /* The base carries the guarantee, so a member or element has to be resolved
   * back to the object it lives in before its alignment means anything. */
  const expr2tc &base = get_base_object(object);

  /* The legacy typet, not migrate_type_back(): `max_field_alignment` is an
   * irep attribute that does not survive migration, and without it a
   * `#pragma pack(n)` record reads as naturally aligned. */
  const symbolt *sym =
    is_symbol2t(base) ? ns.lookup(to_symbol2t(base).thename) : nullptr;
  const typet type = sym ? sym->get_type() : migrate_type_back(base->type);

  expr2tc size;
  try
  {
    size = type_byte_size_expr(base->type, &ns);
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
    /* Same stand-in convert_identifier_pointer() uses for an unknown extent,
     * so both models keep answering from one number. */
    size = gen_ulong(0x10000);
  }

  return ::object_base_alignment(type, size, ns);
}

void dereferencet::check_alignment(
  BigInt minwidth,
  const expr2tc &offset_bits,
  const guard2tc &guard,
  const expr2tc &object,
  bool guards_access)
{
  if (
    options.get_bool_option("no-align-check") ||
    (options.get_bool_option("producer-asserts-alignment") && !guards_access))
    return;

  // If we are dealing with a bitfield, then
  // skip the alignment check
  if (minwidth % 8 != 0)
    return;

  if (is_constant_int2t(offset_bits))
  {
    if (to_constant_int2t(offset_bits).value.to_uint64() % 8 != 0)
      return;
  }

  // Perform conversion to bytes here
  minwidth = access_alignment(minwidth / 8);
  expr2tc addr = typecast2tc(
    size_type2(),
    div2tc(offset_bits->type, offset_bits, gen_long(offset_bits->type, 8)));
  simplify(addr);

  /* The offset is only half the address. Reading it alone assumes the object's
   * base already carries the access width, which the address-space model
   * guarantees for every object but the ones that decline alignment -- `packed`
   * and `#pragma pack(n)`, whose base it deliberately leaves free. For those,
   * decide the claim on the whole address, so a program that constrains its own
   * object still discharges it (#6951, #7707).
   *
   * A width that is not a power of two -- `long double` under --32 -- has no
   * meaningful mask either way, so leave it on the offset path it was already
   * on rather than report against a base no object could satisfy. */
  if (
    !is_nil_expr(object) && is_power_of_two(minwidth) &&
    object_base_alignment(object) < minwidth)
  {
    expr2tc base = typecast2tc(
      size_type2(), address_of2tc(pointer_type2tc(object->type), object));
    addr = add2tc(size_type2(), base, addr);
    simplify(addr);
  }

  expr2tc mask_expr = gen_ulong(minwidth - 1);
  expr2tc neq;

  if (options.get_bool_option("int-encoding"))
  {
    expr2tc align = gen_ulong(minwidth);
    expr2tc moded = modulus2tc(align->type, addr, align);
    neq = notequal2tc(moded, gen_zero(moded->type));
  }
  else
  {
    expr2tc anded = bitand2tc(mask_expr->type, mask_expr, addr);
    neq = notequal2tc(anded, gen_zero(anded->type));
  }

  guard2tc tmp_guard2 = guard;
  tmp_guard2.add(neq);
  alignment_failure(
    "Incorrect alignment when accessing data object", tmp_guard2);
}

unsigned int dereferencet::compute_num_bytes_to_extract(
  const expr2tc &offset,
  unsigned long num_bits)
{
  // We need to calculate the correct number of bytes to extract.
  // This is so that we do not miss any bits in case there are
  // bitfields lying on the border of two neighboring bytes
  // (e.g., |ooooooox|xooooooo|).
  //
  // By default we assume that the "offset" is aligned to 8 bits.
  // So we just compute the number of bytes that completely contain
  // the target bits (hence, adding 7 before division).
  unsigned int num_bytes = (num_bits + 7) / 8;

  // If "offset" is known (i.e., constant), we should take this into
  // account when calculating the number of bytes to extract.
  if (is_constant_int2t(offset))
  {
    unsigned long offset_int = to_constant_int2t(offset).value.to_uint64();
    unsigned int bits_in_first_byte = offset_int % 8;
    // Again, adding 7 here to make sure that we do not "cut off"
    // any bits from the last byte.
    num_bytes =
      (bits_in_first_byte + num_bits + 7) / 8 - (bits_in_first_byte / 8);
  }
  return num_bytes;
}

expr2tc dereferencet::extract_bits_from_byte_array(
  const expr2tc &value,
  const expr2tc &offset,
  unsigned long num_bits)
{
  // Extract the target bits using bitwise AND
  // and bit-shifting as follows:
  //
  //   value := ((rtype)value >> shft) & mask;
  //
  // where
  //   mask - is a bitvector with 1's starting at 'offset' and
  //          for as long as 'type->width', and 0's everywhere else
  //   shft = offset - (offset / 8) * 8 (i.e., offset in bits minus
  //          the number of full bytes converted to bits)
  //   rtype = unsignedbv type of width equal to num_bits

  type2tc rtype = get_uint_type(num_bits);

  if (is_constant_int2t(offset))
  {
    // If everything is aligned to 8 bits, we can just return the initial value
    if (
      (num_bits % 8 == 0) &&
      (to_constant_int2t(offset).value.to_uint64() % 8 == 0))
      return value->type == rtype ? value : typecast2tc(rtype, value);
  }
  else
  {
    // If the offset is not known (i.e., just some pointer_offset2t)
    // but the number of bits to be extracted is a multiple of 8,
    // we are just going to return the value
    if (num_bits % 8 == 0)
      return value->type == rtype ? value : typecast2tc(rtype, value);
  }

  expr2tc shft_expr =
    modulus2tc(offset->type, offset, gen_long(offset->type, 8));
  simplify(shft_expr);

  expr2tc mask_expr = constant_int2tc(rtype, (BigInt(1) << num_bits) - 1);

  assert(num_bits <= UINT_MAX);

  expr2tc result;
  result = lshr2tc(value->type, value, shft_expr);
  result = typecast2tc(rtype, result);
  result = bitand2tc(rtype, result, mask_expr);
  // Don't simplify here: when the mask is the all-ones constant for rtype
  // (always the case — mask = (1<<num_bits) - 1) the simplifier collapses
  // the bitand wrapper and (for shft = 0) the inner lshr, leaving a shape
  // symex_assign_bitfield can no longer recognise as a bitfield write.
  // Read-side use simplifies again later through the normal pipeline.
  return result;
}