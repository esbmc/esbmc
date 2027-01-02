#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <limits>
#include <set>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <util/arith/arith_tools.h>
#include <util/config/config.h>
#include <util/expr/base_type.h>
#include <util/lang/c_types.h>
#include <util/expr/expr_reassociate.h>
#include <util/expr/expr_util.h>
#include <irep2/irep2.h>
#include <irep2/irep2_utils.h>
#include <irep2/simplification_check.h>
#include <util/expr/type_byte_size.h>
#include <util/expr/simplify_assumptions.h>

expr2tc expr2t::do_simplify() const
{
  return expr2tc();
}

namespace
{
/** do_simplify() gets one shot on the still-unsimplified overflow node: it
 *  only recognises a structural pattern (widened-operand multiply) where the
 *  result is provably decisive, so it can't be fooled by the arithmetic
 *  reassociation that gates overflow out of the operands-first walk in
 *  expr2t::simplify(). Returns nil when no shortcut applies. Split out to
 *  keep expr2t::simplify() inside the complexity gate. */
expr2tc try_overflow_shortcut(const expr2t &node)
{
  expr2tc shortcut = node.do_simplify();
  if (is_nil_expr(shortcut))
    return expr2tc();
  simplification_check::verify_node_rewrite(node, shortcut);
  return shortcut;
}
} // namespace

/** The result of a rewrite of \p node to \p top, with the new subterms
 *  simplified. An index into a constant array yields one of its elements, or
 *  an array of one value yields that value. The operand walk has already
 *  simplified those, and doing so again walks all of it, which is Theta(size)
 *  for a struct of many members. */
static expr2tc resimplify_rewrite(
  const expr2t &node,
  const expr2tc &top,
  bool suppress_reassoc)
{
  if (node.expr_id == expr2t::index_id)
  {
    const index2t &idx = static_cast<const index2t &>(node);
    if (
      is_constant_array_of2t(idx.source_value) ||
      ((is_constant_array2t(idx.source_value) ||
        is_constant_vector2t(idx.source_value)) &&
       is_constant_int2t(idx.index)))
      return top;
  }
  expr2tc resimplified = top->simplify(suppress_reassoc);
  return is_nil_expr(resimplified) ? top : resimplified;
}

namespace
{
/** Simplified constant aggregates, live for one outermost simplify() call. An
 *  aggregate shared by many subterms, such as a struct initialiser read at a
 *  nondet member through one arm per member, is otherwise walked once per
 *  reference. Each entry holds its key, so no address is reused while the
 *  table is live. */
struct aggregate_memot
{
  std::unordered_map<const expr2t *, std::pair<expr2tc, expr2tc>> by_node[2];
  unsigned depth = 0;
};
thread_local aggregate_memot aggregate_memo;

struct aggregate_memo_scopet
{
  aggregate_memo_scopet()
  {
    ++aggregate_memo.depth;
  }
  ~aggregate_memo_scopet()
  {
    if (--aggregate_memo.depth == 0)
    {
      aggregate_memo.by_node[0].clear();
      aggregate_memo.by_node[1].clear();
    }
  }
};

bool is_constant_aggregate(const expr2tc &e)
{
  return is_constant_struct2t(e) || is_constant_array2t(e) ||
         is_constant_array_of2t(e) || is_constant_vector2t(e) ||
         is_constant_union2t(e);
}

expr2tc simplify_operand(const expr2tc &e, bool suppress_reassoc)
{
  if (!is_constant_aggregate(e))
    return e->simplify(suppress_reassoc);
  auto &table = aggregate_memo.by_node[suppress_reassoc];
  if (auto hit = table.find(e.get()); hit != table.end())
    return hit->second.second;
  expr2tc result = e->simplify(suppress_reassoc);
  table.emplace(e.get(), std::make_pair(e, result));
  return result;
}
} // namespace

static bool is_null_pointer(const expr2tc &expr);

/// Whether the pointer @p e is NULL under any casts.
static bool is_cast_null(const expr2tc &e)
{
  return is_pointer_type(e) &&
         (is_typecast2t(e) ? is_cast_null(to_typecast2t(e).from)
                           : is_null_pointer(e));
}

/// Whether the integer @p e is `(T)NULL`, or a sum or cast of at most @p depth
/// levels with one in it.
static bool has_null_number(const expr2tc &e, unsigned depth = 3)
{
  if (!is_bv_type(e) || depth == 0)
    return false;
  if (is_typecast2t(e))
    return is_cast_null(to_typecast2t(e).from) ||
           has_null_number(to_typecast2t(e).from, depth - 1);
  if (is_add2t(e))
    return has_null_number(to_add2t(e).side_1, depth - 1) ||
           has_null_number(to_add2t(e).side_2, depth - 1);
  return is_sub2t(e) && (has_null_number(to_sub2t(e).side_1, depth - 1) ||
                         has_null_number(to_sub2t(e).side_2, depth - 1));
}

/// Writes each `(T)NULL` that has_null_number finds in @p e as the number zero.
static void write_null_as_zero(expr2tc &e)
{
  if (!has_null_number(e))
    return;
  if (is_typecast2t(e) && is_cast_null(to_typecast2t(e).from))
    e = gen_zero(e->type);
  else
    e->Foreach_operand([](expr2tc &op) {
      if (!is_nil_expr(op))
        write_null_as_zero(op);
    });
}

/// Whether @p node only uses the numeric value of its integer operands, so that
/// its result cannot be turned back into the pointer one was made from.
static bool is_number_only(const expr2t &node)
{
  static constexpr std::array kinds{
    expr2t::index_id,
    expr2t::mul_id,
    expr2t::div_id,
    expr2t::modulus_id,
    expr2t::shl_id,
    expr2t::ashr_id,
    expr2t::lshr_id,
    expr2t::equality_id,
    expr2t::notequal_id,
    expr2t::lessthan_id,
    expr2t::greaterthan_id,
    expr2t::lessthanequal_id,
    expr2t::greaterthanequal_id};
  if (node.expr_id == expr2t::typecast_id)
    return is_floatbv_type(node.type) ||
           (is_bv_type(node.type) &&
            node.type->get_width() < config.ansi_c.address_width);
  return std::find(kinds.begin(), kinds.end(), node.expr_id) != kinds.end();
}

/// @p node with `(T)NULL` in its operands as the number zero, or nil. The cast
/// stays where the value set may read NULL provenance through it
/// (dereferencet::null_offset_check), but there a thread number passed as
/// `(void *)0` is symbolic (#14539).
static expr2tc read_null_as_zero(const expr2t &node)
{
  if (config.ansi_c.cheri || !is_number_only(node))
    return expr2tc();
  if (
    is_bv_type(node.type) && node.expr_id == expr2t::typecast_id &&
    is_cast_null(static_cast<const typecast2t &>(node).from))
    return gen_zero(node.type);

  bool found = false;
  node.foreach_operand([&found](const expr2tc &op) {
    found |= !is_nil_expr(op) && has_null_number(op);
  });
  if (!found)
    return expr2tc();
  expr2tc result = node.clone();
  result->Foreach_operand([](expr2tc &op) {
    if (!is_nil_expr(op))
      write_null_as_zero(op);
  });
  return result;
}

static expr2tc top_level_rewrite(const expr2t &node)
{
  const expr2tc result = node.do_simplify();
  return is_nil_expr(result) ? read_null_as_zero(node) : result;
}

expr2tc expr2t::simplify() const
{
  return simplify(/*suppress_reassoc=*/false);
}

expr2tc expr2t::simplify(bool suppress_reassoc) const
{
  // suppress_reassoc here is the cascading umbrella set by the public
  // API caller (e.g. simplify_no_reassoc): true means peephole-only
  // walk over the whole subtree, false means normal simplification.
  // It propagates unchanged into recursive simplify() calls below.
  const aggregate_memo_scopet memo_scope;
  try
  {
    // Corner case! Don't even try to simplify address of's operands, might end
    // up taking the address of some /completely/ arbitary pice of data, by
    // simplifiying an index to its data, discarding the symbol.
    // Running the node's own do_simplify here is not safe either: rewriting
    // every &base[c] to &base[0] + c costs the value-set analysis the concrete
    // offset and k-induction stops converging
    // (regression/incremental-smt/incremental-24). The comparisons that need
    // the two forms to meet normalize their own operands instead — see
    // normalize_addressof_index.
    if (expr_id == address_of_id) // unlikely
      return expr2tc();

    // And overflows too. We don't wish an add to distribute itself, for
    // example, when we're trying to work out whether or not it's going to
    // overflow. try_overflow_shortcut() gives do_simplify() one shot at the
    // still-unsimplified operand first — see its comment above.
    if (expr_id == overflow_id)
      return try_overflow_shortcut(*this);

    // Short-circuit pre-pass for and/or/if. do_simplify() runs only the
    // node-local peepholes — it never recurses into operands — so calling
    // it before the operand walk is cheap. Two wins:
    //   - decisive-constant folds (false && X, true || X, if(true,x,_),
    //     if(false,_,y)) discharge without walking the dead operand;
    //   - if the dead arm contains a dyn_sized_array_excp, the catch
    //     below would otherwise return nil for the whole simplify.
    // Algebraic rules that fire here (e.g. if(c,x,x), x&&x, absorption)
    // can return a result whose sub-expressions still need
    // canonicalization. The recursive simplify() below handles that.
    // For arithmetic/bitwise nodes the early peepholes need canonical
    // operands first, so we keep this restricted to and/or/if.
    if (expr_id == and_id || expr_id == or_id || expr_id == if_id)
    {
      expr2tc shortcut = do_simplify();
      if (!is_nil_expr(shortcut))
      {
        simplification_check::verify_node_rewrite(*this, shortcut);
        expr2tc resimp = shortcut->simplify(suppress_reassoc);
        return is_nil_expr(resimp) ? shortcut : resimp;
      }
    }

    // Step 1: simplify all sub-operands first. This way do_simplify()
    // always sees canonical operands and its peepholes can match nested
    // patterns without a second-shot retry.
    //
    // Pass our own suppress_reassoc unchanged into operand simplify().
    // An earlier version OR'd in a "same-chain kind" bit that would tell
    // a child of the same chain (e.g. add inside add) to skip its own
    // chain-root reassoc step, on the theory that our step 4 would fold
    // its chain into ours anyway. That was a perf-only optimization but
    // had a soundness leak: the same-chain bit propagated through that
    // child's recursive simplify() into its grandchildren, so an
    // unrelated nested chain kind (e.g. a mul under our add child) saw
    // suppress_reassoc=true and never canonicalized. Per Codex review
    // 26: drop the same-chain skip; the redundant reassoc inside a
    // same-chain child is locally bounded and produces a canonicalized
    // sub-chain that our step 4 then merges. Correctness over a small
    // amount of duplicated work.
    // Single-pass operand walk via foreach_operand: visits every operand
    // exactly once, with no per-step get_sub_expr(idx) re-walk from index
    // zero. The indexed form was O(F * N) per node (F = number of fields,
    // N = number of operands in the widest vector field), which dominated
    // simplify() on wide constant_array / chain expressions.
    bool changed = false;
    std::list<expr2tc> newoperands;
    size_t idx = 0;
    const bool is_with = expr_id == with_id;

    foreach_operand([&](const expr2tc &e) {
      expr2tc tmp;

      // Don't simplify the first operand of a with-of-with: it's already
      // been simplified at construction time.
      if (is_with && idx == 0 && is_with2t(e))
      {
        newoperands.push_back(tmp);
        ++idx;
        return;
      }

      if (!is_nil_expr(e))
      {
        tmp = simplify_operand(e, suppress_reassoc);
        if (!is_nil_expr(tmp))
          changed = true;
      }

      newoperands.push_back(tmp);
      ++idx;
    });

    // Step 2: build the "current" form of the expression — either the
    // original (if no operand changed) or a clone with rewritten operands.
    // do_simplify() runs on whichever of those we end up with.
    expr2tc current;
    if (changed)
    {
      current = clone();
      std::list<expr2tc>::iterator it = newoperands.begin();
      current->Foreach_operand([&it](expr2tc &e) {
        if (*it)
          e = *it;
        ++it;
      });
    }

    // Step 3: top-level peephole. If do_simplify() returned something
    // structurally different, recurse once on the result so any new
    // sub-expressions it introduced get simplified too.
    expr2tc result;
    expr2tc top = top_level_rewrite(changed ? *current : *this);
    if (!is_nil_expr(top))
    {
      simplification_check::verify_rewrite_or_node(current, *this, top);

      // Pass our own suppress_reassoc through: if a peephole rewrote an
      // add into a sub (or vice versa), that result is still subject to
      // whatever suppression we were given.
      result =
        resimplify_rewrite(changed ? *current : *this, top, suppress_reassoc);
    }
    else if (changed)
    {
      // No top-level rewrite, but operands changed.
      result = current;
    }

    // Step 4: chain-root reassociation. Fires only when the caller didn't
    // suppress reassoc and the result is still a chain root (add/sub/neg
    // for arith). The recursive resimplify above means peephole-introduced
    // chain roots are also caught here.
    //
    // Gate on expr_id BEFORE cloning. Most expressions in the codebase
    // aren't chain roots, and the clone(): result fallback was paying for
    // that path on every simplify() call.
    if (!suppress_reassoc)
    {
      // Use the post-step-3 result if it exists; otherwise the original
      // expr_id is unchanged. Avoid clone() until we know we'll mutate.
      const expr2t::expr_ids canonical_id =
        is_nil_expr(result) ? expr_id : result->expr_id;
      const bool is_arith_chain = canonical_id == add_id ||
                                  canonical_id == sub_id ||
                                  canonical_id == neg_id;
      const bool is_other_chain =
        canonical_id == mul_id || canonical_id == bitand_id ||
        canonical_id == bitor_id || canonical_id == bitxor_id;
      if (is_arith_chain || is_other_chain)
      {
        expr2tc canonical = is_nil_expr(result) ? clone() : result;
        // The reassociators replace the container rather than mutating through
        // it, so this keeps the pre-rewrite tree without a clone.
        const expr2tc before_reassoc = canonical;
        bool rewrote = false;
        if (is_arith_chain)
          rewrote = reassociate_arith(canonical);
        else if (canonical_id == mul_id)
          rewrote = reassociate_mul(canonical);
        else if (canonical_id == bitand_id)
          rewrote = reassociate_bitand(canonical);
        else if (canonical_id == bitor_id)
          rewrote = reassociate_bitor(canonical);
        else if (canonical_id == bitxor_id)
          rewrote = reassociate_bitxor(canonical);
        if (rewrote)
        {
          simplification_check::verify_rewrite(before_reassoc, canonical);
          // Run peepholes on the rebuilt tree so add(x, neg(y)) -> sub(x, y)
          // and friends collapse. simplify_no_reassoc forces
          // suppress_reassoc=true throughout to avoid re-entering the
          // chain-root path.
          simplify_no_reassoc(canonical);
          return canonical;
        }
      }
    }

    return result;
  }
  catch (const array_type2t::dyn_sized_array_excp &e)
  {
    // Pretty much anything in any expression could be fouled up by there
    // being a dynamically sized array somewhere in there. In this circumstance,
    // don't even attempt partial simpilfication. We'd probably have to double
    // the size of simplification code in that case.
    return expr2tc();
  }
}

static expr2tc try_simplification(const expr2tc &expr)
{
  expr2tc to_simplify = expr->do_simplify();
  if (is_nil_expr(to_simplify))
    return expr;
  simplification_check::verify_rewrite(expr, to_simplify);
  return to_simplify;
}

static expr2tc typecast_check_return(const type2tc &type, const expr2tc &expr)
{
  // If the expr is already nil, do nothing
  if (is_nil_expr(expr))
    return expr2tc();

  // Don't type cast from constant to pointer
  // TODO: check if this is right
  if (is_pointer_type(type) && is_number_type(expr))
    return try_simplification(expr);

  // No need to typecast
  if (expr->type == type)
    return expr;

  // Create a typecast of the result
  return try_simplification(typecast2tc(type, expr));
}

namespace
{
struct int_kind
{
  using value_type = BigInt;
  static bool is_type(const expr2tc &e)
  {
    return is_bv_type(e);
  }
  static bool is_const(const expr2tc &e)
  {
    return is_constant_int2t(e);
  }
  static value_type &value(expr2tc &c)
  {
    return to_constant_int2t(c).value;
  }
};
struct fixedbv_kind
{
  using value_type = fixedbvt;
  static bool is_type(const expr2tc &e)
  {
    return is_fixedbv_type(e);
  }
  static bool is_const(const expr2tc &e)
  {
    return is_constant_fixedbv2t(e);
  }
  static value_type &value(expr2tc &c)
  {
    return to_constant_fixedbv2t(c).value;
  }
};
struct floatbv_kind
{
  using value_type = ieee_floatt;
  static bool is_type(const expr2tc &e)
  {
    return is_floatbv_type(e);
  }
  static bool is_const(const expr2tc &e)
  {
    return is_constant_floatbv2t(e);
  }
  static value_type &value(expr2tc &c)
  {
    return to_constant_floatbv2t(c).value;
  }
};
struct bool_kind
{
  using value_type = bool;
  static bool is_type(const expr2tc &e)
  {
    return is_bool_type(e);
  }
  static bool is_const(const expr2tc &e)
  {
    return is_constant_bool2t(e);
  }
  static value_type &value(expr2tc &c)
  {
    return to_constant_bool2t(c).value;
  }
};

// The value-vs-reference knob. Arith/logic functors are instantiated
// TFunctor<V>; relation functors TFunctor<V&>. Both are handed the same
// runtime accessor (returning V&), so only the template argument differs.
template <class V>
using by_value = V;
template <class V>
using by_ref = V &;

template <
  template <class> class TFunctor,
  template <class> class Wrap,
  class Kind>
expr2tc fold_kind(const expr2tc &a, const expr2tc &b)
{
  using V = Kind::value_type;
  return TFunctor<Wrap<V>>::simplify(a, b, &Kind::is_const, &Kind::value);
}

// Fold two constant operands of a runtime-selected numeric kind through
// TFunctor. Returns nullopt when no arm matched either operand; an optional
// holding nil when an arm matched but the functor declined; the folded
// constant otherwise. That three-way result lets a caller (relations)
// reproduce the original if/else-if fall-through exactly. `Floats` is a
// compile-time knob: arith passes false so the floatbv arm -- and thus
// TFunctor<ieee_floatt>, which does not compile for e.g. Modtor (ieee_floatt
// has no operator%=) -- is never instantiated.
template <
  template <class> class TFunctor,
  template <class> class Wrap = by_value,
  bool Floats = true>
std::optional<expr2tc>
dispatch_binary_fold(const expr2tc &s1, const expr2tc &s2)
{
  if (int_kind::is_type(s1) || int_kind::is_type(s2))
    return fold_kind<TFunctor, Wrap, int_kind>(s1, s2);
  if (fixedbv_kind::is_type(s1) || fixedbv_kind::is_type(s2))
    return fold_kind<TFunctor, Wrap, fixedbv_kind>(s1, s2);
  if constexpr (Floats)
  {
    if (floatbv_kind::is_type(s1) || floatbv_kind::is_type(s2))
      return fold_kind<TFunctor, Wrap, floatbv_kind>(s1, s2);
  }
  if (bool_kind::is_type(s1) || bool_kind::is_type(s2))
    return fold_kind<TFunctor, Wrap, bool_kind>(s1, s2);
  return std::nullopt;
}
} // namespace

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_arith_2ops(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (!is_number_type(type) && !is_pointer_type(type) && !is_vector_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the operands are already simplified. Local references kept for the
  // rest of the driver to use without renaming.
  const expr2tc &simplified_side_1 = side_1;
  const expr2tc &simplified_side_2 = side_2;

  if (
    !is_constant_expr(simplified_side_1) &&
    !is_constant_expr(simplified_side_2))
    return expr2tc();

  // This should be handled by ieee_*
  assert(!is_floatbv_type(type));

  expr2tc simpl_res;
  if (is_vector_type(type))
  {
    // Vector operands are constant_vector2t, not scalar bv, so the seam's
    // type predicates cannot route them: call the functor directly with the
    // bv accessor and let its distribute_vector_operation fire.
    simpl_res = fold_kind<TFunctor, by_value, int_kind>(
      simplified_side_1, simplified_side_2);
  }
  else
  {
    // Floats=false: no floatbv arm here (see the assert above), so
    // TFunctor<ieee_floatt> is never instantiated for arith.
    simpl_res = dispatch_binary_fold<TFunctor, by_value, false>(
                  simplified_side_1, simplified_side_2)
                  .value_or(expr2tc());

    // Fix rounding when a bv overflow occurs. Only the bv arm yields a
    // constant_int2t result, so this reproduces the original per-arm fixup.
    if (!is_nil_expr(simpl_res) && is_constant_int2t(simpl_res))
    {
      if (
        int_encoding_fold_wraps(
          to_constant_int2t(simpl_res).value, simpl_res->type))
        return expr2tc();
      simpl_res =
        from_integer(to_constant_int2t(simpl_res).value, simpl_res->type);
    }
  }

  return typecast_check_return(type, simpl_res);
}

template <class constant_type>
struct Addtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return add2tc(t, e1, e2);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    if (is_constant(op1))
    {
      // Found a zero? Simplify to op2
      expr2tc c1 = op1;
      if (get_value(c1) == 0)
        return op2;
    }

    if (is_constant(op2))
    {
      // Found a zero? Simplify to op1
      expr2tc c2 = op2;
      if (get_value(c2) == 0)
        return op1;
    }

    // Two constants? Simplify to result of the addition
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      get_value(c1) += get_value(c2);
      return c1;
    }

    return expr2tc();
  }
};

// Forward declarations; definitions live further down in this file.
static bool fits_in_width(const BigInt &value, unsigned width, bool is_signed);
static bool is_all_ones_constant(const expr2tc &e);
static bool coerce_to_common_type(expr2tc &a, expr2tc &b);

/// p + C -> p + C', the signed step that moves p by as many bytes, when C steps
/// scale past the address width: `int *` plus 2^62 + 1 is plus 1. The folds
/// that cancel a shared base keep C as the distance and need this form
/// (#13253).
static expr2tc
wrap_pointer_step(const type2tc &type, const expr2tc &ptr, const expr2tc &step)
{
  const type2tc &pointee = to_pointer_type(type).subtype;
  if (
    !is_pointer_type(ptr) || !is_constant_int2t(step) ||
    is_empty_type(pointee) || is_code_type(pointee) ||
    (is_symbol_type(pointee) && !migrate_namespace_lookup))
    return expr2tc();

  try
  {
    const BigInt size = type_byte_size(pointee, migrate_namespace_lookup);
    const BigInt &count = to_constant_int2t(step).value;
    const BigInt bytes = binary2integer(
      integer2binary(count * size, ptraddr_type2()->get_width()), true);
    if (bytes == count * size || bytes % size != 0)
      return expr2tc();
    return add2tc(type, ptr, from_integer(bytes / size, index_type2()));
  }
  catch (const array_type2t::array_size_excp &)
  {
    return expr2tc();
  }
}

/// (p + C1) + C2 -> p + (C1 + C2), for a pointer-typed add.
///
/// Symex sometimes calls do_simplify() directly after renaming a pointer
/// increment, bypassing the full expr2t::simplify() reassociation pass. Keep
/// this pointer-only fold local so repeated increments still canonicalize.
static expr2tc simplify_pointer_add_const(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  auto split_pointer_add_const =
    [](const expr2tc &expr, expr2tc &base, expr2tc &constant) -> bool {
    if (!is_add2t(expr))
      return false;

    const add2t &add = to_add2t(expr);
    if (is_pointer_type(add.side_1) && is_constant_int2t(add.side_2))
    {
      base = add.side_1;
      constant = add.side_2;
      return true;
    }

    if (is_pointer_type(add.side_2) && is_constant_int2t(add.side_1))
    {
      base = add.side_2;
      constant = add.side_1;
      return true;
    }

    return false;
  };

  // Each unfolded `add(pointer, ptr, c)` step sign-extends c to the pointer
  // offset width (index_type2, signed long) before the SMT bv add (see
  // smt_memspace.cpp:155). Cast both constants to the offset type, sum the
  // sign-extended values there, and re-emit the folded constant at that same
  // type. This avoids a per-operand type-match guard that would refuse the
  // fold whenever C produces mixed-width offsets (e.g. `&arr[0] + (int)1 +
  // (long)2`).
  auto fold_offsets = [](const expr2tc &c1, const expr2tc &c2) -> expr2tc {
    const type2tc &offset_t = index_type2();
    auto extend = [&](const expr2tc &c) -> BigInt {
      const BigInt &v = to_constant_int2t(c).value;
      const unsigned w = c->type->get_width();
      const bool is_signed = is_signedbv_type(c->type);
      return binary2integer(integer2binary(v, w), is_signed);
    };
    BigInt folded = extend(c1) + extend(c2);
    return from_integer(folded, offset_t);
  };

  auto rebuild = [&type](const expr2tc &base, const expr2tc &folded) {
    return to_constant_int2t(folded).value.is_zero()
             ? base
             : add2tc(type, base, folded);
  };

  if (
    expr2tc wrapped = wrap_pointer_step(type, side_1, side_2);
    !is_nil_expr(wrapped))
    return wrapped;
  if (
    expr2tc wrapped = wrap_pointer_step(type, side_2, side_1);
    !is_nil_expr(wrapped))
    return wrapped;

  expr2tc base;
  expr2tc constant;
  if (
    is_constant_int2t(side_2) &&
    split_pointer_add_const(side_1, base, constant))
    return rebuild(base, fold_offsets(constant, side_2));

  if (
    is_constant_int2t(side_1) &&
    split_pointer_add_const(side_2, base, constant))
    return rebuild(base, fold_offsets(constant, side_1));

  return expr2tc();
}

/// ~B + C -> (C - 1) - B for one ordering of the operands, since ~B == -B - 1.
///
/// The bitnot folds into the constant beside it, and vanishes outright at
/// C == 1. Applied across one level of an add chain too, this is the
/// `(A + 1) + ~B -> A - B` family in whichever permutation reassociation
/// leaves behind. A constant is required, so the rewrite never trades a
/// bitnot for a longer expression.
static expr2tc fold_bitnot_plus_const(
  const type2tc &type,
  const expr2tc &first,
  const expr2tc &second)
{
  auto bitnot_value = [&type](const expr2tc &e) -> expr2tc {
    return is_bitnot2t(e) && e->type == type ? to_bitnot2t(e).value : expr2tc();
  };
  auto is_const = [&type](const expr2tc &e) {
    return is_constant_int2t(e) && e->type == type &&
           !int_encoding_fold_wraps(to_constant_int2t(e).value - 1, type);
  };
  auto decrement = [&type](const expr2tc &c) {
    return from_integer(to_constant_int2t(c).value - 1, type);
  };
  auto fold = [&](const expr2tc &a, const expr2tc &b, const expr2tc &c) {
    return add2tc(type, sub2tc(type, a, b), decrement(c));
  };

  // ~B + C
  if (expr2tc b = bitnot_value(first); !is_nil_expr(b) && is_const(second))
    return sub2tc(type, decrement(second), b);

  if (!is_add2t(first) || first->type != type)
    return expr2tc();
  const add2t &inner = to_add2t(first);

  // (A + C) + ~B
  if (expr2tc b = bitnot_value(second); !is_nil_expr(b))
  {
    if (is_const(inner.side_2))
      return fold(inner.side_1, b, inner.side_2);
    if (is_const(inner.side_1))
      return fold(inner.side_2, b, inner.side_1);
  }

  // (A + ~B) + C
  if (is_const(second))
  {
    if (expr2tc b = bitnot_value(inner.side_2); !is_nil_expr(b))
      return fold(inner.side_1, b, second);
    if (expr2tc b = bitnot_value(inner.side_1); !is_nil_expr(b))
      return fold(inner.side_2, b, second);
  }

  return expr2tc();
}

/// Bitvector-only add identities that reassociation leaves behind (#626).
static expr2tc simplify_add_bv_identities(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  // No x + x -> x << 1 here: measured, the rewrite costs more than it pays.
  // It takes the add out of reach of the add-based folds and constant
  // propagation downstream, which on regression/esbmc-unix/00_bbuf_02 left
  // 253 rather than 71 VCCs after simplification and ran 25x longer (#626).
  if (
    expr2tc folded = fold_bitnot_plus_const(type, side_1, side_2);
    !is_nil_expr(folded))
    return folded;

  return fold_bitnot_plus_const(type, side_2, side_1);
}

expr2tc add2t::do_simplify() const
{
  // x + 0 = x, 0 + x = x. Mirrors Addtor::simplify but short-circuits before
  // simplify_arith_2ops walks the operands.
  if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())
    return side_1;
  if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
    return side_2;

  if (is_pointer_type(type))
    if (
      expr2tc folded = simplify_pointer_add_const(type, side_1, side_2);
      !is_nil_expr(folded))
      return folded;

  // x + (-x) = 0
  if (is_neg2t(side_2) && to_neg2t(side_2).value == side_1)
    return gen_zero(type);
  if (is_neg2t(side_1) && to_neg2t(side_1).value == side_2)
    return gen_zero(type);

  // Recognize (base - X) + X = base and X + (base - X) = base. Restricted
  // to non-pointer types: in pointer arithmetic the inner sub may be a
  // pointer-pointer subtraction yielding a ptrdiff integer, and rebuilding
  // the result drops `base`'s pointer provenance — at the SMT layer the
  // returned value loses the object-identity that the original chain had,
  // breaking memory-model proofs (e.g. github_1590).
  if (!is_pointer_type(type))
  {
    if (is_sub2t(side_1))
    {
      const sub2t &sub = to_sub2t(side_1);
      if (sub.side_2 == side_2)
        return sub.side_1;
    }

    if (is_sub2t(side_2))
    {
      const sub2t &sub = to_sub2t(side_2);
      if (sub.side_2 == side_1)
        return sub.side_1;
    }
  }

  // x + ~x -> -1
  if (is_bitnot2t(side_2) && to_bitnot2t(side_2).value == side_1)
    return constant_int2tc(type, BigInt(-1));
  if (is_bitnot2t(side_1) && to_bitnot2t(side_1).value == side_2)
    return constant_int2tc(type, BigInt(-1));

  if (is_bv_type(type))
    if (
      expr2tc folded = simplify_add_bv_identities(type, side_1, side_2);
      !is_nil_expr(folded))
      return folded;

  // (-x) + (-y) -> -(x + y). Signed-bv only: for unsigned bv, neg2t lowers
  // to (modulus - x) % modulus, so the rewrite would fold two cheap structural
  // negs into one wrap, but the wrap re-enters modulus simplification on a
  // larger expression. Stick to signed where neg is structural.
  if (is_signedbv_type(type) && is_neg2t(side_1) && is_neg2t(side_2))
  {
    expr2tc sum = add2tc(type, to_neg2t(side_1).value, to_neg2t(side_2).value);
    return neg2tc(type, sum);
  }

  // x + (-y) -> x - y
  if (is_neg2t(side_2))
    return sub2tc(type, side_1, to_neg2t(side_2).value);

  // (-x) + y -> y - x
  if (is_neg2t(side_1))
    return sub2tc(type, side_2, to_neg2t(side_1).value);

  // x + (negative constant c) -> x - (-c). The reassoc rebuild can produce
  // an `add(x, -c)` once neg2t::do_simplify folds neg(constant) into a
  // negative constant, after which the `is_neg2t` peepholes above no
  // longer match. Catch the value-shaped form too.
  if (
    is_signedbv_type(type) && is_constant_int2t(side_2) &&
    to_constant_int2t(side_2).value.is_negative() &&
    !int_encoding_fold_wraps(-to_constant_int2t(side_2).value, type))
    return sub2tc(
      type, side_1, from_integer(-to_constant_int2t(side_2).value, type));
  if (
    is_signedbv_type(type) && is_constant_int2t(side_1) &&
    to_constant_int2t(side_1).value.is_negative() &&
    !int_encoding_fold_wraps(-to_constant_int2t(side_1).value, type))
    return sub2tc(
      type, side_2, from_integer(-to_constant_int2t(side_1).value, type));

  return simplify_arith_2ops<Addtor, add2t>(type, side_1, side_2);
}

template <class constant_type>
struct Subtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return sub2tc(t, e1, e2);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    if (is_constant(op1))
    {
      // Found a zero? Simplify to -op2
      expr2tc c1 = op1;
      if (get_value(c1) == 0)
      {
        expr2tc c = neg2tc(op2->type, op2);
        ::simplify(c);
        return c;
      }
    }

    if (is_constant(op2))
    {
      // Found a zero? Simplify to op1
      expr2tc c2 = op2;
      if (get_value(c2) == 0)
        return op1;
    }

    // Two constants? Simplify to result of the subtraction
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      get_value(c1) -= get_value(c2);
      return c1;
    }

    return expr2tc();
  }
};

/**
 * Check if value fits in given bit width without overflow
 */
static bool fits_in_width(const BigInt &value, unsigned width, bool is_signed)
{
  if (is_signed)
  {
    BigInt min_val = -(BigInt::power2(width - 1));
    BigInt max_val = BigInt::power2(width - 1) - 1;
    return value >= min_val && value <= max_val;
  }
  else
  {
    if (value < 0)
      return false;
    BigInt max_val = BigInt::power2(width) - 1;
    return value <= max_val;
  }
}

/// True if @p e is a constant_int that holds the all-ones bit pattern for its
/// type. For signed bv that's -1 (BigInt(-1)); for unsigned bv that's
/// 2^width - 1 (UINT_MAX). Useful for bitwise identities like x & all1 = x.
static bool is_all_ones_constant(const expr2tc &e)
{
  if (!is_constant_int2t(e))
    return false;
  const BigInt &v = to_constant_int2t(e).value;
  if (is_signedbv_type(e->type))
    return v == BigInt(-1);
  if (is_unsignedbv_type(e->type))
    return v == BigInt::power2(e->type->get_width()) - 1;
  return false;
}

/// Coerce two operands of a binary fold to a common type so a freshly
/// rebuilt node is well-formed even when @p a and @p b carry different
/// concrete bv widths. Picks the wider of the two operand types; for
/// non-constant operands a type mismatch is unsoundable, so returns false.
/// Constants are reinterpreted at the common type via integer2binary
/// round-trip so the bit pattern under sign-extension matches what the SMT
/// layer would see.
///
/// Use whenever a peephole cancellation produces a fresh node from two
/// surviving operands whose types may diverge — pointer-arith chains commonly
/// mix `(int)1` with `(long)2` after C-frontend promotion, so a strict
/// type-match guard would refuse the fold.
static bool coerce_to_common_type(expr2tc &a, expr2tc &b)
{
  if (a->type == b->type)
    return true;
  if (!is_constant_int2t(a) || !is_constant_int2t(b))
    return false;
  const type2tc &common =
    a->type->get_width() >= b->type->get_width() ? a->type : b->type;
  auto recast = [&](const expr2tc &v) -> expr2tc {
    const BigInt &raw = to_constant_int2t(v).value;
    const unsigned w = v->type->get_width();
    const bool is_signed = is_signedbv_type(v->type);
    BigInt extended = binary2integer(integer2binary(raw, w), is_signed);
    return from_integer(extended, common);
  };
  if (a->type != common)
    a = recast(a);
  if (b->type != common)
    b = recast(b);
  return true;
}

/// Decompose an address into the object it is rooted at and its constant byte
/// offset within it, walking constant subscripts and members and looking
/// through the pointer casts a byte-distance idiom spells. False when any step
/// is not a compile-time constant or a cast drops address bits, which leaves
/// the difference unfolded.
static bool
address_root_and_offset(const expr2tc &e, expr2tc &root, BigInt &offset)
{
  expr2tc addr = e;
  while (is_typecast2t(addr))
  {
    if (addr->type->get_width() < config.ansi_c.pointer_width())
      return false;
    addr = to_typecast2t(addr).from;
  }
  if (is_add2t(addr) && is_pointer_type(addr))
  {
    const add2t &sum = to_add2t(addr);
    const expr2tc &step = sum.side_2;
    if (
      !is_pointer_type(sum.side_1) || !is_constant_int2t(step) ||
      is_empty_type(to_pointer_type(sum.side_1->type).subtype) ||
      !address_root_and_offset(sum.side_1, root, offset))
      return false;
    offset +=
      to_constant_int2t(step).value *
      type_byte_size(
        to_pointer_type(sum.side_1->type).subtype, migrate_namespace_lookup);
    return offset >= 0;
  }
  if (!is_address_of2t(addr))
    return false;

  offset = 0;
  expr2tc obj = to_address_of2t(addr).ptr_obj;
  while (is_index2t(obj) || is_member2t(obj))
  {
    if (is_index2t(obj))
    {
      const index2t &idx = to_index2t(obj);
      if (!is_constant_int2t(idx.index))
        return false;
      offset += to_constant_int2t(idx.index).value *
                type_byte_size(idx.type, migrate_namespace_lookup);
      obj = idx.source_value;
      continue;
    }
    const member2t &mem = to_member2t(obj);
    offset += member_offset(
      mem.source_value->type, mem.member, migrate_namespace_lookup);
    obj = mem.source_value;
  }

  root = obj;
  return true;
}

/// &base.x - &base.y and &base[i] - &base[j] fold to the distance between the
/// two sub-objects, in units of the operands' own pointee type. C23 6.5.6p9
/// defines pointer subtraction as that difference, so this is the standard's
/// own answer rather than an optimisation; a differing root is undefined there
/// and is left unfolded (#6779). Without it the difference stays a comparison
/// operand symex cannot decide, and a loop bounded by it never exits.
static expr2tc
fold_address_difference(const expr2tc &a, const expr2tc &b, const type2tc &type)
{
  if (a->type != b->type || !is_pointer_type(a->type))
    return expr2tc();

  const type2tc &pointee = to_pointer_type(a->type).subtype;
  if (is_empty_type(pointee))
    return expr2tc(); // void *, whose difference has no unit to divide by

  // Only dyn_sized_array_excp is caught for the whole simplification; an
  // unmeasurable type here means this fold has no answer, not that the rest of
  // the expression is unsimplifiable.
  try
  {
    expr2tc root_a;
    expr2tc root_b;
    BigInt off_a;
    BigInt off_b;
    if (
      !address_root_and_offset(a, root_a, off_a) ||
      !address_root_and_offset(b, root_b, off_b) || root_a != root_b)
      return expr2tc();

    // (char *)&a[4] - (char *)&a[0] is 16, not 4: the cast decides the unit,
    // so the byte distance is scaled by the operands' own pointee type rather
    // than by whatever the sub-objects happen to be.
    const BigInt unit = type_byte_size(pointee, migrate_namespace_lookup);
    const BigInt distance = off_a - off_b;
    if (unit == 0 || distance % unit != 0)
      return expr2tc();

    return constant_int2tc(type, distance / unit);
  }
  catch (const array_type2t::array_size_excp &)
  {
    return expr2tc();
  }
}

static bool split_address_sum(
  const expr2tc &sum,
  expr2tc &addr,
  expr2tc &plus,
  expr2tc &minus);

/// `((uintptr_t)p + k) - (uintptr_t)q` as k plus the constant distance from q
/// to p, when both point into one object. The offset of a read through
/// `(uintptr_t)p + k` is this difference, and with the addresses left in it
/// known_low_bits cannot tell which bytes the read may reach (plan §16, Q6).
static expr2tc fold_integer_address_difference(
  const expr2tc &a,
  const expr2tc &b,
  const type2tc &type)
{
  expr2tc addr;
  expr2tc plus;
  expr2tc minus;
  if (
    config.ansi_c.cheri || !is_bv_type(type) ||
    type->get_width() != config.ansi_c.pointer_width() || !is_typecast2t(b) ||
    !split_address_sum(a, addr, plus, minus))
    return expr2tc();

  try
  {
    expr2tc root_a;
    expr2tc root_b;
    BigInt off_a;
    BigInt off_b;
    if (
      !address_root_and_offset(addr, root_a, off_a) ||
      !address_root_and_offset(b, root_b, off_b) || root_a != root_b)
      return expr2tc();

    const expr2tc moved = sub2tc(
      type,
      typecast_check_return(type, plus),
      typecast_check_return(type, minus));
    if (off_a < off_b)
      return sub2tc(type, moved, constant_int2tc(type, off_b - off_a));
    return add2tc(type, moved, constant_int2tc(type, off_a - off_b));
  }
  catch (const array_type2t::array_size_excp &)
  {
    return expr2tc();
  }
}

/// (w + x) - (y + z) with one shared addend cancels the common term; nil when
/// no addend is shared or the surviving pair cannot be rebuilt.
///
/// Pointer-arith chains can have a common pointer base with mixed-width integer
/// offsets, and the surviving sub's result type is the parent sub's type
/// (ptrdiff for pointer-pointer subtraction, otherwise the arith type) — so the
/// operands are coerced before the rebuilt sub2tc is handed back.
static expr2tc
fold_common_addend(const expr2tc &a, const expr2tc &b, const type2tc &type)
{
  if (!is_add2t(a) || !is_add2t(b))
    return expr2tc();

  auto cancel_sub = [&](const expr2tc &a_in, const expr2tc &b_in) -> expr2tc {
    expr2tc lhs = a_in;
    expr2tc rhs = b_in;
    if (!coerce_to_common_type(lhs, rhs))
      return expr2tc();
    // The arith_2ops invariant requires the operand widths match the result
    // type's width when neither side is a pointer. For pointer-pointer
    // cancellation the result type is ptrdiff but the surviving operands are
    // integer offsets — only fold when widths match.
    if (lhs->type->get_width() != type->get_width())
      return expr2tc();
    return sub2tc(type, lhs, rhs);
  };

  const add2t &add_a = to_add2t(a);
  const add2t &add_b = to_add2t(b);
  const std::pair<const expr2tc &, const expr2tc &> pairs[] = {
    {add_a.side_1, add_b.side_1},
    {add_a.side_1, add_b.side_2},
    {add_a.side_2, add_b.side_1},
    {add_a.side_2, add_b.side_2},
  };
  // Each shared-addend case keeps the two operands the match did not consume.
  const std::pair<const expr2tc &, const expr2tc &> survivors[] = {
    {add_a.side_2, add_b.side_2},
    {add_a.side_2, add_b.side_1},
    {add_a.side_1, add_b.side_2},
    {add_a.side_1, add_b.side_1},
  };

  for (std::size_t i = 0; i < 4; ++i)
    if (pairs[i].first == pairs[i].second)
    {
      expr2tc folded = cancel_sub(survivors[i].first, survivors[i].second);
      if (!is_nil_expr(folded))
        return folded;
    }

  return expr2tc();
}

/// `p - c` -> `p + (-c)` for a signed constant c.
///
/// A decrementing walk otherwise never reaches the `base + offset` form an
/// incrementing one has, and every shared-base cancellation that decides a
/// pointer comparison matches add2t, so the guard of a `p--` loop stays
/// undecidable and the loop never exits (#6779). An unsigned c is left alone:
/// negating it is a wrap this rewrite has no reason to commit to.
static expr2tc fold_pointer_minus_const(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (
    !is_pointer_type(type) || !is_constant_int2t(side_2) ||
    !is_signedbv_type(side_2->type))
    return expr2tc();

  return add2tc(
    type,
    side_1,
    constant_int2tc(side_2->type, -to_constant_int2t(side_2).value));
}

/// The folds a subtraction over addresses has: the distance between two of
/// them, as pointers or as integers, and a decrement re-spelled as an
/// increment.
static expr2tc fold_pointer_sub(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (
    expr2tc diff = fold_address_difference(side_1, side_2, type);
    !is_nil_expr(diff))
    return diff;

  if (
    expr2tc diff = fold_integer_address_difference(side_1, side_2, type);
    !is_nil_expr(diff))
    return diff;

  return fold_pointer_minus_const(type, side_1, side_2);
}

expr2tc sub2t::do_simplify() const
{
  // x - 0 = x. Mirrors Subtor::simplify but short-circuits before
  // simplify_arith_2ops walks the operands.
  if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())
    return side_1;

  // 0 - x = -x. Same motivation; Subtor::simplify also allocates a fresh
  // neg + recursive simplify, which is wasted on the trivial case.
  if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
    return neg2tc(type, side_2);

  // x - x = 0 (self-subtraction). Use the sub2t's own result type, not
  // side_1's type: pointer subtraction has pointer operands but a
  // ptrdiff/integer result, so gen_zero(side_1->type) would synthesize
  // a pointer-typed zero (i.e. NULL) and corrupt downstream encoding.
  if (side_1 == side_2)
    return gen_zero(type);

  if (
    expr2tc folded = fold_pointer_sub(type, side_1, side_2);
    !is_nil_expr(folded))
    return folded;

  if (is_bv_type(type))
  {
    // Recognize (base + X) - X = base pattern. A pointer difference is
    // bv-typed too, but `(a + k) - a` leaves the offset k in the add's own
    // type, not ptrdiff's, so cast it to the result type (both count
    // elements).
    if (is_add2t(side_1))
    {
      const add2t &add = to_add2t(side_1);

      if (add.side_2 == side_2)
        return typecast_check_return(type, add.side_1);
      if (add.side_1 == side_2)
        return typecast_check_return(type, add.side_2);
    }

    // -1 - x -> ~x
    if (
      is_constant_int2t(side_1) &&
      to_constant_int2t(side_1).value == BigInt(-1))
      return bitnot2tc(type, side_2);

    // (~x) - (~y) -> y - x
    if (is_bitnot2t(side_1) && is_bitnot2t(side_2))
      return sub2tc(type, to_bitnot2t(side_2).value, to_bitnot2t(side_1).value);

    // x - (x - y) -> y, cast like the (base + X) - X arm above
    if (is_sub2t(side_2))
    {
      const sub2t &sub = to_sub2t(side_2);

      if (sub.side_1 == side_1)
        return typecast_check_return(type, sub.side_2);
    }

    // x - (x + y) -> -y and x - (y + x) -> -y; cast before negating, or an
    // unsigned offset is negated in its own width and then zero-extended
    if (is_add2t(side_2))
    {
      const add2t &add = to_add2t(side_2);

      if (add.side_1 == side_1)
        return neg2tc(type, typecast_check_return(type, add.side_2));
      if (add.side_2 == side_1)
        return neg2tc(type, typecast_check_return(type, add.side_1));
    }

    if (
      expr2tc folded = fold_common_addend(side_1, side_2, type);
      !is_nil_expr(folded))
      return folded;
  }

  // x - (-y) -> x + y
  if (is_neg2t(side_2))
    return add2tc(type, side_1, to_neg2t(side_2).value);

  // (-x) - y -> -(x + y)
  if (is_neg2t(side_1))
  {
    expr2tc sum = add2tc(type, to_neg2t(side_1).value, side_2);
    return neg2tc(type, sum);
  }

  return simplify_arith_2ops<Subtor, sub2t>(type, side_1, side_2);
}

template <class constant_type>
struct Multor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return mul2tc(t, e1, e2);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    if (is_constant(op1))
    {
      expr2tc c1 = op1;

      // Found a zero? Simplify to zero
      if (get_value(c1) == 0)
        return op1;

      // Found an one? Simplify to op2
      if (get_value(c1) == 1)
        return op2;
    }

    if (is_constant(op2))
    {
      expr2tc c2 = op2;

      // Found a zero? Simplify to zero
      if (get_value(c2) == 0)
        return op2;

      // Found an one? Simplify to op1
      if (get_value(c2) == 1)
        return op1;
    }

    // Two constants? Simplify to result of the multiplication
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      if constexpr (std::is_same_v<constant_type, bool>)
        get_value(c1) &= get_value(c2);
      else
        get_value(c1) *= get_value(c2);
      return c1;
    }

    return expr2tc();
  }
};

expr2tc mul2t::do_simplify() const
{
  // Scalar identity/absorber shortcuts. Skip when the result type is a
  // vector — returning a scalar `side_1`/`side_2` (or a scalar neg2t) would
  // produce a value of the wrong type. Vector shapes go through
  // simplify_arith_2ops, which calls distribute_vector_operation.
  if (!is_vector_type(type))
  {
    // x * 0 = 0, 0 * x = 0, x * 1 = x, 1 * x = x.
    if (is_constant_int2t(side_2))
    {
      const BigInt &v = to_constant_int2t(side_2).value;
      if (v.is_zero())
        return side_2;
      if (v == BigInt(1))
        return side_1;
    }
    if (is_constant_int2t(side_1))
    {
      const BigInt &v = to_constant_int2t(side_1).value;
      if (v.is_zero())
        return side_1;
      if (v == BigInt(1))
        return side_2;
    }

    // (-x) * (-y) -> x * y. Signed-bv only: for unsigned bv, the result is
    // still equal mod 2^N, but neg2t lowers to (modulus - x) % modulus, so
    // dropping the negs avoids double-wrap simplification on a larger
    // expression. Stick to signed where neg is structural.
    if (is_signedbv_type(type) && is_neg2t(side_1) && is_neg2t(side_2))
      return mul2tc(type, to_neg2t(side_1).value, to_neg2t(side_2).value);

    // (-x) * y -> -(x * y), x * (-y) -> -(x * y). Signed-bv only for the
    // same reason as above. Pulls neg outside so reassoc / constant-folding
    // can see the inner mul.
    if (is_signedbv_type(type) && is_neg2t(side_1))
      return neg2tc(type, mul2tc(type, to_neg2t(side_1).value, side_2));
    if (is_signedbv_type(type) && is_neg2t(side_2))
      return neg2tc(type, mul2tc(type, side_1, to_neg2t(side_2).value));

    // x * (-1) = -x
    if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value == -1)
      return neg2tc(type, side_1);
    if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value == -1)
      return neg2tc(type, side_2);
  }

  return simplify_arith_2ops<Multor, mul2t>(type, side_1, side_2);
}

namespace
{
template <bool Div, typename constant_type>
struct DivModtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        if constexpr (Div)
          return div2tc(t, e1, e2);
        else
          return modulus2tc(t, e1, e2);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    if (is_constant(op2))
    {
      expr2tc c2 = op2;

      // Denominator is zero? Don't simplify
      if (get_value(c2) == 0)
        return expr2tc();

      // Denominator is one? x/1 -> x (numerator); x%1 -> 0.
      if (get_value(c2) == 1)
      {
        if constexpr (Div)
          return op1;
        else
          return gen_zero(op1->type);
      }
    }

    // Two constants? Simplify to result of the division
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;

      // Numerator is zero? Simplify to zero, as we know
      // that op2 is not zero
      if (get_value(c1) == 0)
        return op1;

      expr2tc c2 = op2;
      if constexpr (Div)
        get_value(c1) /= get_value(c2);
      else
        get_value(c1) %= get_value(c2);
      return c1;
    }

    return expr2tc();
  }
};

template <class constant_type>
struct Divtor : DivModtor<true, constant_type>
{
  using DivModtor<true, constant_type>::simplify;
};

template <class constant_type>
struct Modtor : DivModtor<false, constant_type>
{
  using DivModtor<false, constant_type>::simplify;
};

} // namespace

expr2tc div2t::do_simplify() const
{
  return simplify_arith_2ops<Divtor, div2t>(type, side_1, side_2);
}

static expr2tc fold_remainder_of_address(const modulus2t &mod);

expr2tc modulus2t::do_simplify() const
{
  // NOTE: deliberately no `x % x = 0` rule. For x == 0, the original is
  // modulo-by-zero (UB), and folding to 0 here would suppress the
  // div-by-zero check that runs as a separate VCC. Mirror of the
  // intentionally-absent `x / x = 1` rule in div2t::do_simplify.
  if (expr2tc folded = fold_remainder_of_address(*this))
    return folded;
  return simplify_arith_2ops<Modtor, modulus2t>(type, side_1, side_2);
}

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_arith_1op(const type2tc &type, const expr2tc &value)
{
  if (!is_number_type(type) && !is_vector_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so `value` is already simplified.
  const expr2tc &to_simplify = value;
  if (!is_constant_expr(to_simplify))
    return expr2tc();

  expr2tc simpl_res;
  if (is_bv_type(value))
  {
    std::function<constant_int2t &(expr2tc &)> to_constant =
      (constant_int2t & (*)(expr2tc &)) to_constant_int2t;

    simpl_res = TFunctor<constant_int2t>::simplify(to_simplify, to_constant);

    // Properly handle truncation when an overflow occurs
    // or when the result gets out of the bounds of the type
    if (!is_nil_expr(simpl_res) && is_constant_int2t(simpl_res))
    {
      if (
        int_encoding_fold_wraps(
          to_constant_int2t(simpl_res).value, simpl_res->type))
        return expr2tc();
      simpl_res =
        from_integer(to_constant_int2t(simpl_res).value, simpl_res->type);
    }
  }
  else if (is_fixedbv_type(value))
  {
    std::function<constant_fixedbv2t &(expr2tc &)> to_constant =
      (constant_fixedbv2t & (*)(expr2tc &)) to_constant_fixedbv2t;

    simpl_res =
      TFunctor<constant_fixedbv2t>::simplify(to_simplify, to_constant);
  }
  else if (is_floatbv_type(value))
  {
    std::function<constant_floatbv2t &(expr2tc &)> to_constant =
      (constant_floatbv2t & (*)(expr2tc &)) to_constant_floatbv2t;

    simpl_res =
      TFunctor<constant_floatbv2t>::simplify(to_simplify, to_constant);

    // The functor edits a copy of the operand, so the folded value would keep
    // the operand's source spelling, which c_expr2string prints in its place.
    to_constant_floatbv2t(simpl_res).cformat = irep_idt();
  }
  else
    return expr2tc();

  return typecast_check_return(type, simpl_res);
}

template <class constant_type>
struct Negator
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    expr2tc c = number;
    to_constant(c).value = -to_constant(c).value;
    return c;
  }
};

expr2tc neg2t::do_simplify() const
{
  // -(-x) -> x
  if (is_neg2t(value))
    return to_neg2t(value).value;

  if (is_constant_vector2t(value))
  {
    std::vector<expr2tc> members = to_constant_vector2t(value).datatype_members;
    for (size_t i = 0; i < members.size(); i++)
    {
      auto &op = members[i];
      members[i] = neg2tc(op->type, op);
    }
    return constant_vector2tc(value->type, std::move(members));
  }
  /* No unsigned special case: -x on an unsigned type is modular negation,
   * which is exactly what mk_bvneg gives at the SMT layer, and what
   * Negator + from_integer gives when folding a constant.
   *
   * The previous form built `(2^w - x) % 2^w`, but 2^w is not representable
   * in a w-bit unsigned type: constant_int2tc wrapped it to 0, so every SSA
   * that negated an unsigned carried `(0 - x) % 0`. It computed the right
   * answer only because SMT-LIB defines `bvurem x 0` as `x` (#4625). */
  return simplify_arith_1op<Negator, neg2t>(type, value);
}

template <class constant_type>
struct abstor
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    expr2tc c = number;

    if (!to_constant(c).value.is_negative())
      return number;

    to_constant(c).value = -to_constant(c).value;
    return c;
  }
};

expr2tc abs2t::do_simplify() const
{
  // abs(abs(x)) -> abs(x)
  if (is_abs2t(value))
    return value;

  // abs(-x) -> abs(x)
  if (is_neg2t(value))
    return abs2tc(type, to_neg2t(value).value);

  return simplify_arith_1op<abstor, abs2t>(type, value);
}

/** Do the float constants in two expressions that already compare equal agree
 *  on their signs? Callers rely on @p a and @p b having the same shape. */
static bool float_signs_agree(const expr2tc &a, const expr2tc &b)
{
  if (is_nil_expr(a) || is_nil_expr(b))
    return true;

  if (is_constant_floatbv2t(a))
    return to_constant_floatbv2t(a).value.get_sign() ==
           to_constant_floatbv2t(b).value.get_sign();

  for (unsigned int i = 0; i < a->get_num_sub_exprs(); i++)
    if (!float_signs_agree(*a->get_sub_expr(i), *b->get_sub_expr(i)))
      return false;
  return true;
}

/** Whether two expressions denote the same value, sign included.
 *
 *  expr2tc equality on constant floats is IEEE equality (ieee_float.cpp), and
 *  under it -0.0 == +0.0. A rewrite that drops one of two "equal" operands --
 *  if(c, x, y) -> x, or with(s, f, v) -> s -- therefore returns the wrong sign
 *  whenever they disagree on it, at any depth inside an aggregate constant
 *  (esbmc/esbmc#7321). NaN needs no guard here: IEEE equality already reports
 *  two NaNs as unequal, so those rewrites never fire on them. */
static bool same_value_and_sign(const expr2tc &a, const expr2tc &b)
{
  return a == b && float_signs_agree(a, b);
}

/** Whether a constant is zero, and +0.0 if it is a float. */
static bool is_plus_zero(const expr2tc &e)
{
  return is_false(e) && same_value_and_sign(e, gen_zero(e->type));
}

/* An index may be out of bounds. That's an error in the program, but not in
 * the model we're generating, so permit it. Can't simplify it though. */
static bool index_outside(const constant_int2t &index, size_t size)
{
  return index.value.is_negative() || index.value >= size;
}

expr2tc with2t::do_simplify() const
{
  // with(with(s, f, v_old), f, v_new) -> with(s, f, v_new). Two writes to
  // the same field/index — the older one is dead. Works for any source
  // shape (struct field, array index, vector lane); update_field equality
  // is structural so it covers constant_string field names and constant_int
  // indices uniformly.
  if (is_with2t(source_value))
  {
    const with2t &inner = to_with2t(source_value);
    if (inner.update_field == update_field)
      return with2tc(type, inner.source_value, update_field, update_value);
  }

  // A store on a lambda stays a lambda, so reads still simplify and the solver
  // never needs the whole array as a quantified term.
  if (is_array_lambda2t(source_value))
  {
    const array_lambda2t &lambda = to_array_lambda2t(source_value);
    expr2tc j = lambda.binder;
    expr2tc idx = update_field;
    const unsigned jw = j->type->get_width();
    const unsigned iw = idx->type->get_width();
    if (j->type != idx->type && jw == iw)
      return expr2tc();
    if (jw < iw)
      j = typecast2tc(idx->type, j);
    else if (iw < jw)
      idx = typecast2tc(j->type, idx);
    return array_lambda2tc(
      type,
      lambda.binder,
      if2tc(lambda.body->type, equality2tc(j, idx), update_value, lambda.body));
  }

  if (is_constant_struct2t(source_value))
  {
    const constant_struct2t &c_struct = to_constant_struct2t(source_value);
    const constant_string2t &memb = to_constant_string2t(update_field);
    unsigned no = struct_union_get_component_number(type, memb.value).value();
    assert(no < c_struct.datatype_members.size());

    if (same_value_and_sign(c_struct.datatype_members[no], update_value))
      return source_value;

    // Clone constant struct, update its field according to this "with".
    constant_struct2t copy = c_struct;
    copy.datatype_members[no] = update_value;
    return constant_struct2tc(std::move(copy));
  }
  else if (is_constant_union2t(source_value))
  {
    const constant_union2t &c_union = to_constant_union2t(source_value);
    const union_type2t &thetype = to_union_type(c_union.type);
    const constant_string2t &memb = to_constant_string2t(update_field);
    unsigned no =
      struct_union_get_component_number(c_union.type, memb.value).value();
    assert(no < thetype.member_names.size());

    // If the update value type matches the current lump of data's type, we can
    // just replace it with the new value. As far as I can tell, constant unions
    // only ever contain one member, and it's the member most recently written.
    if (thetype.members[no] != update_value->type)
      return expr2tc();

    // A literal of the written member alone would zero the bytes of the old
    // member that the write leaves untouched, unless it covers all of them.
    try
    {
      if (
        !c_union.datatype_members.empty() &&
        type_byte_size_bits(update_value->type, migrate_namespace_lookup) <
          type_byte_size_bits(
            c_union.datatype_members[0]->type, migrate_namespace_lookup))
        return expr2tc();
    }
    catch (const array_type2t::array_size_excp &)
    {
      return expr2tc();
    }

    if (
      c_union.init_field == thetype.member_names[no] &&
      !c_union.datatype_members.empty() &&
      same_value_and_sign(c_union.datatype_members[0], update_value))
      return source_value;

    std::vector<expr2tc> newmembers = {update_value};
    return constant_union2tc(type, thetype.member_names[no], newmembers);
  }
  else if (is_constant_array2t(source_value) && is_constant_int2t(update_field))
  {
    const constant_array2t &array = to_constant_array2t(source_value);
    const constant_int2t &index = to_constant_int2t(update_field);

    if (index_outside(index, array.datatype_members.size()))
      return expr2tc();

    if (
      same_value_and_sign(
        array.datatype_members[index.as_ulong()], update_value))
      return source_value;

    constant_array2t arr = array; // copy
    arr.datatype_members[index.as_ulong()] = update_value;
    return constant_array2tc(std::move(arr));
  }
  else if (
    is_constant_vector2t(source_value) && is_constant_int2t(update_field))
  {
    const constant_vector2t &vec = to_constant_vector2t(source_value);
    const constant_int2t &index = to_constant_int2t(update_field);

    if (index_outside(index, vec.datatype_members.size()))
      return expr2tc();

    if (
      same_value_and_sign(vec.datatype_members[index.as_ulong()], update_value))
      return source_value;

    constant_vector2t vec2 = vec; // copy
    vec2.datatype_members[index.as_ulong()] = update_value;
    return constant_vector2tc(std::move(vec2));
  }
  else if (is_constant_array_of2t(source_value))
  {
    const constant_array_of2t &array = to_constant_array_of2t(source_value);
    const array_type2t &arr_type = to_array_type(array.type);

    // Don't simplify away these withs if the array_of is infinitely sized:
    // infinite arrays aren't supported by the SMT backend, so a per-element
    // assignment must remain visible rather than being const-propagated
    // back into the initializer.
    if (arr_type.size_is_infinite)
      return expr2tc();

    // Eliminate this operation if the update value matches the initializer.
    if (same_value_and_sign(update_value, array.initializer))
      return source_value;

    return expr2tc();
  }
  return expr2tc();
}

/// Project a member read out of a constant union literal, or return
/// nothing. A cross-member read between integer members of one width
/// is an exact bit reinterpretation: { .r=v }.s is (s-type)v. Wider or
/// non-integer members stay unfolded.
static expr2tc fold_union_member_read(
  const constant_union2t &uni,
  const irep_idt &member,
  const type2tc &type)
{
  if (uni.datatype_members.empty())
    return expr2tc();

  const expr2tc &val = uni.datatype_members[0];
  if (uni.init_field != member)
  {
    if (
      is_bv_type(type) && is_bv_type(val->type) &&
      type->get_width() == val->type->get_width())
    {
      expr2tc cast = typecast2tc(type, val);
      return try_simplification(cast);
    }
    return expr2tc();
  }

  /* If the selected type isn't compatible, whatever field is in the
   * constant union isn't the field being selected; don't simplify. */
  if (
    !is_pointer_type(type) &&
    !base_type_eq(type, val->type, *migrate_namespace_lookup))
    return expr2tc();

  return val;
}

/// The selected member of a struct literal, or nil when the fold does not
/// apply.
///
/// member2t's constructor asserts that the member resolves exactly once in the
/// source's type, but only in debug builds; a release build reached the
/// `.value()` this replaces and threw bad_optional_access, and an operand count
/// short of the type's components read past the end of the vector. Both are the
/// shape of the tuple-projection bound (#7758): decline, which is always sound,
/// rather than trust the invariant (docs/roadmap/scope-clang-cpp-irep2.md
/// §7.4).
static expr2tc fold_struct_member_read(
  const constant_struct2t &lit,
  const irep_idt &member,
  const type2tc &type)
{
  const std::optional<unsigned int> no =
    struct_union_get_component_number(lit.type, member);
  if (!no.has_value() || *no >= lit.datatype_members.size())
    return expr2tc();

  const expr2tc &s = lit.datatype_members[*no];
  // Be defensive: if member extraction type doesn't match, skip
  // simplification instead of aborting in the simplifier.
  if (
    !is_pointer_type(type) &&
    !base_type_eq(type, s->type, *migrate_namespace_lookup))
    return expr2tc();

  return s;
}

expr2tc member2t::do_simplify() const
{
  if (is_constant_union2t(source_value))
    return fold_union_member_read(
      to_constant_union2t(source_value), member, type);

  if (is_constant_struct2t(source_value))
  {
    return fold_struct_member_read(
      to_constant_struct2t(source_value), member, type);
  }
  else if (is_with2t(source_value))
  {
    const with2t &with = to_with2t(source_value);

    // Only safe to peer through a `with` when we know which field/index it
    // updates. A non-constant_string update_field could in principle alias
    // any member; treat it as opaque.
    if (!is_constant_string2t(with.update_field))
      return expr2tc();

    // LLVM-style extractvalue/insertvalue folding: a matching update wins.
    if (member == to_constant_string2t(with.update_field).value)
      return with.update_value;

    // Unrelated update: transparent only for non-union sources. Union members
    // share the same memory bytes, so a write to one member observably
    // changes another member's value — we cannot step past the `with`.
    if (is_union_type(with.source_value->type))
      return expr2tc();

    return member2tc(type, with.source_value, member);
  }
  // Handle bitcast expressions
  else if (is_bitcast2t(source_value))
  {
    const bitcast2t &bc = to_bitcast2t(source_value);
    // If bitcast wraps byte_update, try to extract from the original before
    // byte_update
    if (is_byte_update2t(bc.from))
    {
      const byte_update2t &bu = to_byte_update2t(bc.from);
      // If bu.source_value is also a bitcast, recurse through it
      if (is_bitcast2t(bu.source_value))
      {
        const bitcast2t &inner_bc = to_bitcast2t(bu.source_value);
        if (is_struct_type(inner_bc.from->type))
        {
          expr2tc member_of_original = member2tc(type, inner_bc.from, member);
          expr2tc simplified = member_of_original->simplify();
          if (!is_nil_expr(simplified))
            return simplified;
        }
      }
    }
  }

  return expr2tc();
}

static expr2tc simplify_object(const expr2tc &expr)
{
  if (is_add2t(expr) || is_sub2t(expr))
  {
    if (is_pointer_type(expr->type))
    {
      expr2tc left_op =
        is_add2t(expr) ? to_add2t(expr).side_1 : to_sub2t(expr).side_1;
      expr2tc right_op =
        is_add2t(expr) ? to_add2t(expr).side_2 : to_sub2t(expr).side_2;

      // Look for pointer operands - prioritize left side, then right side
      if (is_pointer_type(left_op->type))
      {
        expr2tc simplified = simplify_object(left_op);
        return is_nil_expr(simplified) ? left_op : simplified;
      }
      else if (is_pointer_type(right_op->type))
      {
        expr2tc simplified = simplify_object(right_op);
        return is_nil_expr(simplified) ? right_op : simplified;
      }
    }
  }
  else if (is_typecast2t(expr))
  {
    const typecast2t &cast_expr = to_typecast2t(expr);
    if (is_pointer_type(cast_expr.from->type))
    {
      expr2tc simplified = simplify_object(cast_expr.from);
      return is_nil_expr(simplified) ? cast_expr.from : simplified;
    }
  }
  // NOTE: address_of(member/index) look-through gated off — the SMT backend
  // expects pointer_object's argument to keep its original pointer type
  // because the projection is type-driven. Rewriting through the inner
  // member/index produces a pointer of a different subtype and triggers
  // "Projecting from non-tuple based AST" downstream.

  return expr2tc();
}

static bool is_null_pointer_constant(const expr2tc &expr)
{
  if (is_constant_int2t(expr))
    return to_constant_int2t(expr).value.is_zero();

  if (is_typecast2t(expr) && is_pointer_type(expr->type))
    return is_null_pointer_constant(to_typecast2t(expr).from);

  return false;
}

expr2tc pointer_object2t::do_simplify() const
{
  expr2tc simplified_obj = simplify_object(ptr_obj);

  if (!is_nil_expr(simplified_obj))
    return pointer_object2tc(type, simplified_obj);

  return expr2tc();
}

expr2tc pointer_capability2t::do_simplify() const
{
  return expr2tc();
}

/// Whether a symbol-typed (named struct/union) subtype of @p ptr_op
/// can be resolved here: type_byte_size_expr follows it through the
/// installed namespace. Without one the offset is left to the SMT
/// layer. Resolution can still find an incomplete or dynamically
/// sized type; type_byte_size_expr owns that outcome.
static bool ptr_subtype_resolvable(const expr2tc &ptr_op)
{
  return !is_symbol_type(to_pointer_type(ptr_op->type).subtype) ||
         migrate_namespace_lookup != nullptr;
}

expr2tc pointer_offset2t::do_simplify() const
{
  // XXX - this could be better. But the current implementation catches most
  // cases that ESBMC produces internally.

  // NULL is object 0 at offset 0 whatever it is a pointer to, so the pointee
  // does not gate this. It used to: #2803 restricted the fold to non-symbol
  // subtypes with no reason recorded, and offsetof lowers to
  // `(char *)(struct S *)NULL + k`, so a struct pointee — the only shape
  // offsetof ever produces — never folded and a loop bounded by an offsetof
  // never exited (#6779).
  if (
    is_symbol2t(ptr_obj) && to_symbol2t(ptr_obj).thename == "NULL" &&
    is_pointer_type(ptr_obj->type))
    return gen_zero(type);

  if (is_address_of2t(ptr_obj))
  {
    const address_of2t &addrof = to_address_of2t(ptr_obj);
    if (is_symbol2t(addrof.ptr_obj) || is_constant_string2t(addrof.ptr_obj))
      return gen_zero(type);

    if (is_index2t(addrof.ptr_obj))
    {
      const index2t &index = to_index2t(addrof.ptr_obj);

      // check if index is constant, looking through typecasts
      expr2tc index_value = index.index;

      // Look through typecast to find the underlying constant
      if (is_typecast2t(index_value))
        index_value = to_typecast2t(index_value).from;

      if (is_constant_int2t(index_value))
      {
        // Fast path for &symbol[0] / &string_lit[0]: byte offset is 0.
        if (
          to_constant_int2t(index_value).value.is_zero() &&
          (is_symbol2t(index.source_value) ||
           is_constant_string2t(index.source_value)))
          return gen_zero(type);

        // compute_pointer_offset builds a fresh typecast/div/mul/add tree;
        // try_simplification only walks the root, so use the full simplifier
        // to fold member_offset + idx*sizeof down to a constant for nested
        // shapes like &(member.array)[0].
        expr2tc offs = compute_pointer_offset(addrof.ptr_obj);
        expr2tc folded = offs->simplify();
        if (!is_nil_expr(folded))
          offs = folded;
        if (is_constant_int2t(offs))
          return constant_int2tc(type, to_constant_int2t(offs).value);
      }
    }

    if (is_member2t(addrof.ptr_obj))
    {
      const member2t &member = to_member2t(addrof.ptr_obj);

      // First, try to use our existing compute_pointer_offset function
      // This should handle most struct member cases
      // compute_pointer_offset is in the size type, but a pointer offset is
      // signed: a comparison over it would mix the two (#11477).
      expr2tc offs = try_simplification(compute_pointer_offset(addrof.ptr_obj));
      if (
        !is_nil_expr(offs) &&
        (!is_dereference2t(member.source_value) ||
         is_null_pointer_constant(to_dereference2t(member.source_value).value)))
        return try_simplification(typecast2tc(type, offs));

      // For dereference-rooted members (i.e. &p->m), the byte offset is
      // pointer_offset(p) + member_offset. Reserve gen_zero for the
      // concrete-object case where p is known to be NULL or where the
      // source isn't a dereference at all.
      const bool is_deref_source = is_dereference2t(member.source_value);
      const expr2tc base_offset =
        is_deref_source
          ? pointer_offset2tc(type, to_dereference2t(member.source_value).value)
          : gen_zero(type);

      // Union members all have member_offset 0 relative to the union base,
      // so &p->u_member's byte offset is just pointer_offset(p).
      if (is_union_type(member.source_value->type))
        return base_offset;

      if (is_struct_type(member.source_value->type))
      {
        unsigned member_no = struct_union_get_component_number(
                               member.source_value->type, member.member)
                               .value();
        if (member_no == 0)
          return base_offset;
      }
    }
  }
  else if (is_typecast2t(ptr_obj))
  {
    const typecast2t &cast = to_typecast2t(ptr_obj);
    if (
      is_pointer_type(ptr_obj->type) && is_constant_int2t(cast.from) &&
      to_constant_int2t(cast.from).value.is_zero())
      return gen_zero(type);

    expr2tc new_ptr_offs = pointer_offset2tc(type, cast.from);
    expr2tc reduced = new_ptr_offs->simplify();

    // If we got a good simplification, return it
    if (!is_nil_expr(reduced))
      return reduced;
  }
  else if (is_add2t(ptr_obj))
  {
    const add2t &add = to_add2t(ptr_obj);

    // So, one of these should be a ptr type, or there isn't any point in this
    // being a pointer_offset irep.
    if (!is_pointer_type(add.side_1) && !is_pointer_type(add.side_2))
      return expr2tc();

    // Can't have pointer-on-pointer arith.
    assert(!(is_pointer_type(add.side_1) && is_pointer_type(add.side_2)));

    expr2tc ptr_op = is_pointer_type(add.side_1) ? add.side_1 : add.side_2;
    expr2tc non_ptr_op = is_pointer_type(add.side_1) ? add.side_2 : add.side_1;

    // p + 0 has the same offset as p. Skip the rewrite-and-resimplify loop.
    if (
      is_constant_int2t(non_ptr_op) &&
      to_constant_int2t(non_ptr_op).value.is_zero())
      return pointer_offset2tc(type, ptr_op);

    // Bailing on every symbol type here (the same #2803-era
    // restriction the NULL arm above shed in #6779) left
    // pointer_offset(&arr_of_structs[0] + k) unfolded, so every field
    // read through such a pointer became a symbolic-offset byte
    // extract over the whole aggregate.
    if (!ptr_subtype_resolvable(ptr_op))
      return expr2tc();

    // Turn the pointer one into pointer_offset.
    expr2tc new_ptr_op = pointer_offset2tc(type, ptr_op);
    // And multiply the non pointer one by the type size.
    type2tc ptr_subtype = to_pointer_type(ptr_op->type).subtype;
    expr2tc type_size =
      type_byte_size_expr(ptr_subtype, migrate_namespace_lookup);

    if (non_ptr_op->type != type)
      non_ptr_op = typecast2tc(type, non_ptr_op);
    // type_byte_size_expr returns size_type2 (unsigned 64-bit). The outer
    // type may be signed (signed_long for pointer offsets). Coerce to
    // match so the mul/add chain is homogeneously typed; a mixed s64/u64
    // mul confuses downstream equality folding (see github_1590-style
    // pointer-arith proofs).
    if (type_size->type != type)
      type_size = typecast2tc(type, type_size);

    expr2tc new_non_ptr_op = mul2tc(type, non_ptr_op, type_size);

    expr2tc new_add = add2tc(type, new_ptr_op, new_non_ptr_op);

    // So, this add is a valid simplification. We may be able to simplify
    // further though.
    expr2tc tmp = new_add->simplify();
    if (is_nil_expr(tmp))
      return new_add;

    return tmp;
  }
  else if (is_sub2t(ptr_obj))
  {
    const sub2t &sub = to_sub2t(ptr_obj);

    // Handle ptr - offset
    if (is_pointer_type(sub.side_1) && !is_pointer_type(sub.side_2))
    {
      expr2tc ptr_op = sub.side_1;
      expr2tc offset_op = sub.side_2;

      // p - 0 has the same offset as p. Skip the rewrite-and-resimplify loop.
      if (
        is_constant_int2t(offset_op) &&
        to_constant_int2t(offset_op).value.is_zero())
        return pointer_offset2tc(type, ptr_op);

      // Can't do any kind of simplification if the ptr op has a symbolic type.
      // Let the SMT layer handle this. In the future, can we pass around a
      // namespace?
      if (is_symbol_type(to_pointer_type(ptr_op->type).subtype))
        return expr2tc();

      expr2tc ptr_offset = pointer_offset2tc(type, ptr_op);
      type2tc ptr_subtype = to_pointer_type(ptr_op->type).subtype;
      expr2tc type_size =
        type_byte_size_expr(ptr_subtype, migrate_namespace_lookup);

      if (offset_op->type != type)
        offset_op = typecast2tc(type, offset_op);
      // type_byte_size_expr returns size_type2 (unsigned 64-bit). The outer
      // type may be signed (signed_long). Coerce so the mul is homogeneous.
      if (type_size->type != type)
        type_size = typecast2tc(type, type_size);

      expr2tc scaled_offset = mul2tc(type, offset_op, type_size);
      expr2tc result = sub2tc(type, ptr_offset, scaled_offset);

      expr2tc simplified = result->simplify();
      return is_nil_expr(simplified) ? result : simplified;
    }
  }

  return expr2tc();
}

static bool index_values_equal(const expr2tc &idx1, const expr2tc &idx2)
{
  // Same expression (including symbolic) trivially has equal value.
  // Catches the `with(arr, j, v) [j]` pattern where j is symbolic.
  if (idx1 == idx2)
    return true;

  // For constant integers, compare values regardless of signedness
  if (is_constant_int2t(idx1) && is_constant_int2t(idx2))
  {
    const BigInt &val1 = to_constant_int2t(idx1).value;
    const BigInt &val2 = to_constant_int2t(idx2).value;
    return val1 == val2;
  }

  return false;
}

static expr2tc resolve_with_chain_lookup(
  const type2tc &elem_type,
  const expr2tc &source,
  const expr2tc &lookup_index)
{
  expr2tc current = source;

  // Collect all WITH operations in reverse order (most recent first)
  std::vector<std::pair<expr2tc, expr2tc>> updates; // field, value pairs

  while (is_with2t(current))
  {
    const with2t &with_op = to_with2t(current);
    updates.emplace_back(with_op.update_field, with_op.update_value);
    current = with_op.source_value;
  }

  // Walk most-recent first. A matching update wins. A provably distinct
  // constant-index update is transparent — we can step over it. A symbolic
  // update we can't reason about stops the walk: any later read could alias.
  bool lookup_is_const = is_constant_int2t(lookup_index);
  for (const auto &update : updates)
  {
    if (index_values_equal(update.first, lookup_index))
      return update.second;

    if (!(lookup_is_const && is_constant_int2t(update.first)))
      return expr2tc(); // can't prove non-aliasing, give up
  }

  // All updates were distinct constant indices and didn't match. The read
  // sees through to the chain's base. Returning index(base, lookup) lets
  // the constant-array / constant-array-of arms below fire on the base.
  if (current != source)
    return index2tc(elem_type, current, lookup_index);

  return expr2tc();
}

namespace
{
/// What is known of an integer's low bits: it is `value` modulo 2^bits, for
/// at most 64 bits.
struct low_bitst
{
  unsigned bits;
  uint64_t value;

  low_bitst(unsigned b, uint64_t v) : bits(b), value(v & mask(b))
  {
  }

  /// Whether no integer has both these and \p other's low bits.
  bool excludes(const low_bitst &other) const
  {
    return ((value ^ other.value) & mask(std::min(bits, other.bits))) != 0;
  }

private:
  static uint64_t mask(unsigned b)
  {
    return b >= 64 ? ~uint64_t(0) : (uint64_t(1) << b) - 1;
  }
};
} // namespace

static low_bitst low_bits_of_constant(const constant_int2t &c)
{
  const unsigned width = std::min(c.type->get_width(), 64u);
  // The magnitude fits; to_int64() also has the low bits of a negative value.
  if (c.value.is_uint64())
    return low_bitst(width, static_cast<uint64_t>(c.value.to_int64()));
  return low_bitst(0, 0);
}

/// The number of low bits of \p x known to be zero.
static unsigned trailing_zeros(const low_bitst &x)
{
  unsigned n = 0;
  while (n < x.bits && !(x.value >> n & 1))
    ++n;
  return n;
}

/// The low bits of \p e that hold whatever its symbols are. Wrapping at the
/// type's width keeps them, so no bound on the operands is needed.
static low_bitst known_low_bits(const expr2tc &e)
{
  const low_bitst unknown(0, 0);
  if (!is_bv_type(e))
    return unknown;
  const unsigned width = std::min(e->type->get_width(), 64u);
  switch (e->expr_id)
  {
  case expr2t::constant_int_id:
    return low_bits_of_constant(to_constant_int2t(e));
  case expr2t::typecast_id:
  {
    const low_bitst from = known_low_bits(to_typecast2t(e).from);
    return low_bitst(std::min(width, from.bits), from.value);
  }
  case expr2t::add_id:
  {
    const low_bitst l = known_low_bits(to_add2t(e).side_1);
    const low_bitst r = known_low_bits(to_add2t(e).side_2);
    return low_bitst(std::min(l.bits, r.bits), l.value + r.value);
  }
  case expr2t::sub_id:
  {
    const low_bitst l = known_low_bits(to_sub2t(e).side_1);
    const low_bitst r = known_low_bits(to_sub2t(e).side_2);
    return low_bitst(std::min(l.bits, r.bits), l.value - r.value);
  }
  case expr2t::mul_id:
  {
    // A factor that is a multiple of 2^t gives the other one t more low bits.
    const low_bitst l = known_low_bits(to_mul2t(e).side_1);
    const low_bitst r = known_low_bits(to_mul2t(e).side_2);
    const unsigned bits =
      std::min(l.bits + trailing_zeros(r), r.bits + trailing_zeros(l));
    return low_bitst(std::min(width, bits), l.value * r.value);
  }
  case expr2t::div_id:
  {
    // Unsigned only: a signed quotient rounds towards zero, which the low bits
    // do not decide. Under --ir an unsigned value may be negative too.
    const div2t &div = to_div2t(e);
    if (
      !is_unsignedbv_type(e) || !is_constant_int2t(div.side_2) ||
      !is_power_of_two(to_constant_int2t(div.side_2).value) ||
      config.options.get_bool_option("int-encoding"))
      return unknown;
    const low_bitst x = known_low_bits(div.side_1);
    const low_bitst by = known_low_bits(div.side_2);
    const unsigned shift = trailing_zeros(by);
    // A divisor of 2^64 or more has no known bits, so no shift either.
    return shift < std::min(x.bits, by.bits)
             ? low_bitst(x.bits - shift, x.value >> shift)
             : unknown;
  }
  default:
    return unknown;
  }
}

/// `chain[index]` without the updates whose index differs from \p index in its
/// low bits, or nil when there is none. A word read of a byte array is one read
/// per byte, at `4 * i + k`, and only the updates at k modulo 4 can reach it;
/// leaving the rest to the solver costs it a case split per update and byte.
static expr2tc drop_unreachable_updates(
  const type2tc &elem_type,
  const expr2tc &chain,
  const expr2tc &index)
{
  // The encoder stores into a row in place only while the row is read out of
  // the chain it is written back to (decompose_stores).
  if (is_array_type(elem_type))
    return expr2tc();
  const low_bitst at = known_low_bits(index);
  if (at.bits == 0)
    return expr2tc();

  std::vector<const expr2tc *> kept;
  // The updates below the last dropped one are shared, not rebuilt.
  std::size_t rebuilt = 0;
  const expr2tc *base = nullptr;
  for (const expr2tc *w = &chain; is_with2t(*w);)
  {
    const with2t &with = to_with2t(*w);
    if (at.excludes(known_low_bits(with.update_field)))
    {
      base = &with.source_value;
      rebuilt = kept.size();
    }
    else
      kept.push_back(w);
    w = &with.source_value;
  }
  if (!base)
    return expr2tc();

  expr2tc result = *base;
  while (rebuilt-- > 0)
  {
    const with2t &with = to_with2t(*kept[rebuilt]);
    result = with2tc(with.type, result, with.update_field, with.update_value);
  }
  return index2tc(elem_type, result, index);
}

static void
substitute_binder(expr2tc &e, const irep_idt &binder, const expr2tc &value)
{
  if (is_symbol2t(e))
  {
    if (to_symbol2t(e).thename == binder)
      e = value;
    return;
  }
  // A nested lambda binding the same name shadows it.
  if (
    is_array_lambda2t(e) &&
    to_symbol2t(to_array_lambda2t(e).binder).thename == binder)
    return;
  e->Foreach_operand(
    [&binder, &value](expr2tc &op) { substitute_binder(op, binder, value); });
}

expr2tc index2t::do_simplify() const
{
  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so source_value and index are already simplified.
  const expr2tc &src = source_value;
  const expr2tc &idx_e = index;

  if (is_array_lambda2t(src))
  {
    const array_lambda2t &lambda = to_array_lambda2t(src);
    expr2tc body = lambda.body;
    // Reads may index with another integer type than the binder's.
    const expr2tc idx = idx_e->type == lambda.binder->type
                          ? idx_e
                          : typecast2tc(lambda.binder->type, idx_e);
    substitute_binder(body, to_symbol2t(lambda.binder).thename, idx);
    expr2tc simplified = body->simplify();
    return is_nil_expr(simplified) ? body : simplified;
  }

  if (is_with2t(src))
  {
    expr2tc resolved = resolve_with_chain_lookup(type, src, idx_e);
    if (!is_nil_expr(resolved))
      return resolved;
    return drop_unreachable_updates(type, src, idx_e);
  }

  if (is_constant_array2t(src) && is_constant_int2t(idx_e))
  {
    // Index might be greater than the constant array size. This means we can't
    // simplify it, and the user might be eaten by an assertion failure in the
    // model. We don't have to think about this now though.
    const constant_int2t &idx = to_constant_int2t(idx_e);
    if (idx.value.is_negative())
      return expr2tc();

    const constant_array2t &arr = to_constant_array2t(src);
    // Bound-check on the BigInt (correct at any width) before as_ulong(), so a
    // wider-than-64-bit index bails out of simplification instead of being
    // truncated — mirrors the constant_vector path below.
    if (idx.value >= arr.datatype_members.size())
      return expr2tc();

    return arr.datatype_members[idx.as_ulong()];
  }

  if (is_constant_vector2t(src) && is_constant_int2t(idx_e))
  {
    const constant_vector2t &arr = to_constant_vector2t(src);
    const constant_int2t &idx = to_constant_int2t(idx_e);

    // Index might be greater than the constant array size. This means we can't
    // simplify it, and the user might be eaten by an assertion failure in the
    // model. We don't have to think about this now though.
    if (idx.value.is_negative())
      return expr2tc();

    if (idx.value >= arr.datatype_members.size())
      return expr2tc();

    return arr.datatype_members[idx.as_ulong()];
  }

  if (is_constant_string2t(src) && is_constant_int2t(idx_e))
  {
    // Same index situation
    const constant_int2t &idx = to_constant_int2t(idx_e);
    if (idx.value.is_negative())
      return expr2tc();

    const constant_string2t &str = to_constant_string2t(src);
    // BigInt bound-check before as_ulong() (allow reading null term), so a
    // wider-than-64-bit index bails rather than truncating.
    if (idx.value >= str.array_size())
      return expr2tc();

    // String constants had better be some kind of integer type
    assert(is_bv_type(type));
    expr2tc c = str.at(idx.as_ulong());
    assert(c);
    return c;
  }

  // Only thing this index can evaluate to is the default value of this array.
  if (is_constant_array_of2t(src))
    return to_constant_array_of2t(src).initializer;

  return expr2tc();
}

expr2tc not2t::do_simplify() const
{
  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so `value` is already simplified.
  const expr2tc &simp = value;

  // !!x = x (double negation)
  if (is_not2t(simp))
    return to_not2t(simp).value;

  // !true / !false fold. Constant operands are common after the operands-first
  // walk; check before allocating new expressions in the rewrites below.
  if (is_constant_bool2t(simp))
    return constant_bool2tc(!to_constant_bool2t(simp).value);

  // De Morgan's laws for logical operations
  // !(x && y) = !x || !y
  if (is_and2t(simp))
  {
    const and2t &and_expr = to_and2t(simp);
    return or2tc(not2tc(and_expr.side_1), not2tc(and_expr.side_2));
  }

  // !(x || y) = !x && !y
  if (is_or2t(simp))
  {
    const or2t &or_expr = to_or2t(simp);
    return and2tc(not2tc(or_expr.side_1), not2tc(or_expr.side_2));
  }

  // !(x ^ y) = !x == !y. For booleans, xor is just inequality, so the negated
  // form is structural equality. Lets the equality folder see through.
  if (is_xor2t(simp))
  {
    const xor2t &xor_expr = to_xor2t(simp);
    return equality2tc(xor_expr.side_1, xor_expr.side_2);
  }

  // !(x => y) = x && !y. ESBMC keeps a structural `implies2t` rather than
  // expanding to !x || y up front, so handle the negation explicitly.
  if (is_implies2t(simp))
  {
    const implies2t &imp = to_implies2t(simp);
    return and2tc(imp.side_1, not2tc(imp.side_2));
  }

  // Comparison negations - only for non-floating point types
  // !(x == y) = x != y
  if (is_equality2t(simp))
  {
    const equality2t &eq = to_equality2t(simp);
    if (is_floatbv_type(eq.side_1) || is_floatbv_type(eq.side_2))
      return expr2tc();
    else
      return notequal2tc(eq.side_1, eq.side_2);
  }

  // !(x != y) = x == y
  if (is_notequal2t(simp))
  {
    const notequal2t &neq = to_notequal2t(simp);
    if (is_floatbv_type(neq.side_1) || is_floatbv_type(neq.side_2))
      return expr2tc();
    else
      return equality2tc(neq.side_1, neq.side_2);
  }

  // !(x < y) = x >= y
  if (is_lessthan2t(simp))
  {
    const lessthan2t &lt = to_lessthan2t(simp);
    if (is_floatbv_type(lt.side_1) || is_floatbv_type(lt.side_2))
      return expr2tc();
    else
      return greaterthanequal2tc(lt.side_1, lt.side_2);
  }

  // !(x <= y) = x > y
  if (is_lessthanequal2t(simp))
  {
    const lessthanequal2t &lte = to_lessthanequal2t(simp);
    if (is_floatbv_type(lte.side_1) || is_floatbv_type(lte.side_2))
      return expr2tc();
    else
      return greaterthan2tc(lte.side_1, lte.side_2);
  }

  // !(x > y) = x <= y
  if (is_greaterthan2t(simp))
  {
    const greaterthan2t &gt = to_greaterthan2t(simp);
    if (is_floatbv_type(gt.side_1) || is_floatbv_type(gt.side_2))
      return expr2tc();
    else
      return lessthanequal2tc(gt.side_1, gt.side_2);
  }

  // !(x >= y) = x < y
  if (is_greaterthanequal2t(simp))
  {
    const greaterthanequal2t &gte = to_greaterthanequal2t(simp);
    if (is_floatbv_type(gte.side_1) || is_floatbv_type(gte.side_2))
      return expr2tc();
    else
      return lessthan2tc(gte.side_1, gte.side_2);
  }

  return expr2tc();
}

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_logic_2ops(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (!is_number_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the operands are already simplified.
  const expr2tc &simplified_side_1 = side_1;
  const expr2tc &simplified_side_2 = side_2;

  if (
    !is_constant_expr(simplified_side_1) &&
    !is_constant_expr(simplified_side_2))
    return expr2tc();

  return typecast_check_return(
    type,
    dispatch_binary_fold<TFunctor>(simplified_side_1, simplified_side_2)
      .value_or(expr2tc()));
}

template <class constant_type>
struct Andtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Two constants? Simplify to result of the and
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(!(get_value(c1) == 0) && !(get_value(c2) == 0));
    }

    if (is_constant(op1))
    {
      // False? never true
      expr2tc c1 = op1;
      return (get_value(c1) == 0) ? gen_false_expr() : op2;
    }

    if (is_constant(op2))
    {
      // False? never true
      expr2tc c2 = op2;
      return (get_value(c2) == 0) ? gen_false_expr() : op1;
    }

    return expr2tc();
  }
};

template <typename OpType, typename OpConstructor>
expr2tc simplify_associative_binary_op(
  const type2tc &result_type,
  const expr2tc &side_1,
  const expr2tc &side_2,
  bool (*is_op_type)(const expr2tc &),
  const OpType &(*to_op_type)(const expr2tc &),
  OpConstructor op_constructor)
{
  if (is_op_type(side_1) && is_op_type(side_2))
  {
    const OpType &op1 = to_op_type(side_1);
    const OpType &op2 = to_op_type(side_2);

    // Check all four possible combinations for common factors
    if (op1.side_1 == op2.side_1)
    {
      expr2tc combined = op_constructor(op1.side_2, op2.side_2);
      return typecast_check_return(
        result_type, op_constructor(op1.side_1, combined));
    }
    if (op1.side_1 == op2.side_2)
    {
      expr2tc combined = op_constructor(op1.side_2, op2.side_1);
      return typecast_check_return(
        result_type, op_constructor(op1.side_1, combined));
    }
    if (op1.side_2 == op2.side_1)
    {
      expr2tc combined = op_constructor(op1.side_1, op2.side_2);
      return typecast_check_return(
        result_type, op_constructor(op1.side_2, combined));
    }
    if (op1.side_2 == op2.side_2)
    {
      expr2tc combined = op_constructor(op1.side_1, op2.side_1);
      return typecast_check_return(
        result_type, op_constructor(op1.side_2, combined));
    }
  }
  return expr2tc(); // Return empty expr2tc to indicate no simplification was
                    // performed
}

expr2tc and2t::do_simplify() const
{
  // Constant short-circuits. After operands-first simplify these are common,
  // and Andtor's full dispatch is wasted effort if we can answer cheaply.
  if (is_constant_bool2t(side_1))
    return to_constant_bool2t(side_1).value ? side_2 : gen_false_expr();
  if (is_constant_bool2t(side_2))
    return to_constant_bool2t(side_2).value ? side_1 : gen_false_expr();

  if (side_1 == side_2)
    return side_1; // x && x = x

  // x && !x = false
  if (is_not2t(side_1) && to_not2t(side_1).value == side_2)
    return gen_false_expr();
  if (is_not2t(side_2) && to_not2t(side_2).value == side_1)
    return gen_false_expr();

  // Absorption: x && (x || y) = x
  if (is_or2t(side_2))
  {
    const or2t &or_expr = to_or2t(side_2);
    if (or_expr.side_1 == side_1 || or_expr.side_2 == side_1)
      return side_1;
  }
  if (is_or2t(side_1))
  {
    const or2t &or_expr = to_or2t(side_1);
    if (or_expr.side_1 == side_2 || or_expr.side_2 == side_2)
      return side_2;
  }

  // Complementary absorption: x && (!x || y) = x && y. The (!x || y) factor
  // contributes no extra information beyond y when x already holds.
  auto match_complement =
    [](const expr2tc &needle, const expr2tc &candidate) -> bool {
    return is_not2t(candidate) && to_not2t(candidate).value == needle;
  };
  if (is_or2t(side_2))
  {
    const or2t &o = to_or2t(side_2);
    if (match_complement(side_1, o.side_1))
      return and2tc(side_1, o.side_2);
    if (match_complement(side_1, o.side_2))
      return and2tc(side_1, o.side_1);
  }
  if (is_or2t(side_1))
  {
    const or2t &o = to_or2t(side_1);
    if (match_complement(side_2, o.side_1))
      return and2tc(side_2, o.side_2);
    if (match_complement(side_2, o.side_2))
      return and2tc(side_2, o.side_1);
  }

  // (x && y) && y = x && y, (x && y) && x = x && y, and the symmetric forms
  // with the outer and's operands swapped. Idempotence after associativity.
  if (is_and2t(side_1))
  {
    const and2t &inner = to_and2t(side_1);
    if (inner.side_1 == side_2 || inner.side_2 == side_2)
      return side_1;
  }
  if (is_and2t(side_2))
  {
    const and2t &inner = to_and2t(side_2);
    if (inner.side_1 == side_1 || inner.side_2 == side_1)
      return side_2;
  }

  // Try associative simplification: (x && a) && (x && b) = x && (a && b)
  expr2tc simplified = simplify_associative_binary_op<and2t>(
    type,
    side_1,
    side_2,
    is_and2t,
    to_and2t,
    [](const expr2tc &left, const expr2tc &right) {
      return and2tc(left, right);
    });

  if (!is_nil_expr(simplified))
    return simplified;

  return simplify_logic_2ops<Andtor, and2t>(type, side_1, side_2);
}

template <class constant_type>
struct Ortor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Two constants? Simplify to result of the or
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(!(get_value(c1) == 0) || !(get_value(c2) == 0));
    }

    if (is_constant(op1))
    {
      // True? return true
      expr2tc c1 = op1;
      return (!(get_value(c1) == 0)) ? gen_true_expr() : op2;
    }

    if (is_constant(op2))
    {
      // True? return true
      expr2tc c2 = op2;
      return (!(get_value(c2) == 0)) ? gen_true_expr() : op1;
    }

    return expr2tc();
  }
};

expr2tc or2t::do_simplify() const
{
  // Constant short-circuits. After operands-first simplify these are common,
  // and Ortor's full dispatch is wasted effort if we can answer cheaply.
  if (is_constant_bool2t(side_1))
    return to_constant_bool2t(side_1).value ? gen_true_expr() : side_2;
  if (is_constant_bool2t(side_2))
    return to_constant_bool2t(side_2).value ? gen_true_expr() : side_1;

  if (side_1 == side_2)
    return side_1; // x || x = x

  // Special case: if one side is a not of the other, and they're otherwise
  // identical, simplify to true
  if (is_not2t(side_1))
  {
    const not2t &ref = to_not2t(side_1);
    if (ref.value == side_2)
      return gen_true_expr();
  }
  else if (is_not2t(side_2))
  {
    const not2t &ref = to_not2t(side_2);
    if (ref.value == side_1)
      return gen_true_expr();
  }

  // Absorption: x || (x && y) = x
  if (is_and2t(side_2))
  {
    const and2t &and_expr = to_and2t(side_2);
    if (and_expr.side_1 == side_1 || and_expr.side_2 == side_1)
      return side_1;
  }
  if (is_and2t(side_1))
  {
    const and2t &and_expr = to_and2t(side_1);
    if (and_expr.side_1 == side_2 || and_expr.side_2 == side_2)
      return side_2;
  }

  // Complementary absorption: x || (!x && y) = x || y. The (!x && y) factor
  // contributes no extra information beyond y when x already fails.
  auto match_complement =
    [](const expr2tc &needle, const expr2tc &candidate) -> bool {
    return is_not2t(candidate) && to_not2t(candidate).value == needle;
  };
  if (is_and2t(side_2))
  {
    const and2t &a = to_and2t(side_2);
    if (match_complement(side_1, a.side_1))
      return or2tc(side_1, a.side_2);
    if (match_complement(side_1, a.side_2))
      return or2tc(side_1, a.side_1);
  }
  if (is_and2t(side_1))
  {
    const and2t &a = to_and2t(side_1);
    if (match_complement(side_2, a.side_1))
      return or2tc(side_2, a.side_2);
    if (match_complement(side_2, a.side_2))
      return or2tc(side_2, a.side_1);
  }

  // (x || y) || y = x || y, (x || y) || x = x || y, and the symmetric forms
  // with the outer or's operands swapped. Idempotence after associativity.
  if (is_or2t(side_1))
  {
    const or2t &inner = to_or2t(side_1);
    if (inner.side_1 == side_2 || inner.side_2 == side_2)
      return side_1;
  }
  if (is_or2t(side_2))
  {
    const or2t &inner = to_or2t(side_2);
    if (inner.side_1 == side_1 || inner.side_2 == side_1)
      return side_2;
  }

  // Try associative simplification: (x || a) || (x || b) = x || (a || b)
  expr2tc simplified = simplify_associative_binary_op<or2t>(
    type,
    side_1,
    side_2,
    is_or2t,
    to_or2t,
    [](const expr2tc &left, const expr2tc &right) {
      return or2tc(left, right);
    });

  if (!is_nil_expr(simplified))
    return simplified;

  // Otherwise, default
  return simplify_logic_2ops<Ortor, or2t>(type, side_1, side_2);
}

template <class constant_type>
struct Xortor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    if (is_constant(op1))
    {
      expr2tc c1 = op1;
      // False? Simplify to op2
      if (get_value(c1) == 0)
        return op2;
    }

    if (is_constant(op2))
    {
      expr2tc c2 = op2;
      // False? Simplify to op1
      if (get_value(c2) == 0)
        return op1;
    }

    // Two constants? Simplify to result of the xor
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(!(get_value(c1) == 0) ^ !(get_value(c2) == 0));
    }

    return expr2tc();
  }
};

expr2tc xor2t::do_simplify() const
{
  // Constant short-circuits. xor2t result is always bool, so a true constant
  // toggles the other side and a false constant is the identity.
  if (is_constant_bool2t(side_1))
    return to_constant_bool2t(side_1).value ? not2tc(side_2) : side_2;
  if (is_constant_bool2t(side_2))
    return to_constant_bool2t(side_2).value ? not2tc(side_1) : side_1;

  // x ^ x = false (self-xor)
  if (side_1 == side_2)
    return gen_false_expr();

  // x ^ !x = true, !x ^ x = true (complementary)
  if (is_not2t(side_1) && to_not2t(side_1).value == side_2)
    return gen_true_expr();
  if (is_not2t(side_2) && to_not2t(side_2).value == side_1)
    return gen_true_expr();

  // !x ^ !y = x ^ y (double-negation cancels through xor)
  if (is_not2t(side_1) && is_not2t(side_2))
    return xor2tc(to_not2t(side_1).value, to_not2t(side_2).value);

  // (x ^ y) ^ y = x and three symmetric forms (cancellation through assoc)
  if (is_xor2t(side_1))
  {
    const xor2t &inner = to_xor2t(side_1);
    if (inner.side_2 == side_2)
      return inner.side_1;
    if (inner.side_1 == side_2)
      return inner.side_2;
  }
  if (is_xor2t(side_2))
  {
    const xor2t &inner = to_xor2t(side_2);
    if (inner.side_2 == side_1)
      return inner.side_1;
    if (inner.side_1 == side_1)
      return inner.side_2;
  }

  return simplify_logic_2ops<Xortor, xor2t>(type, side_1, side_2);
}

template <class constant_type>
struct Impliestor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // False => * evaluate to true, always
    if (is_constant(op1))
    {
      expr2tc c1 = op1;
      if (get_value(c1) == 0)
        return gen_true_expr();
    }

    // Otherwise, the only other thing that will make this expr always true is
    // if side 2 is true.
    if (is_constant(op2))
    {
      expr2tc c2 = op2;
      if (!(get_value(c2) == 0))
        return gen_true_expr();
    }

    return expr2tc();
  }
};

expr2tc implies2t::do_simplify() const
{
  // Constant short-circuits. False antecedent makes the implication trivially
  // true; true consequent likewise. False consequent reduces to !antecedent;
  // true antecedent reduces to the consequent.
  if (is_constant_bool2t(side_1))
    return to_constant_bool2t(side_1).value ? side_2 : gen_true_expr();
  if (is_constant_bool2t(side_2))
    return to_constant_bool2t(side_2).value ? gen_true_expr() : not2tc(side_1);

  // x => x = true (self-implication)
  if (side_1 == side_2)
    return gen_true_expr();

  // !x => x = x and x => !x = !x. Implication subsumes the antecedent into
  // the consequent's truth value.
  if (is_not2t(side_1) && to_not2t(side_1).value == side_2)
    return side_2;
  if (is_not2t(side_2) && to_not2t(side_2).value == side_1)
    return side_2;

  return simplify_logic_2ops<Impliestor, implies2t>(type, side_1, side_2);
}

/// The low WIDTH bits of VALUE in two's complement, as an unsigned number.
static BigInt unsigned_bits(const BigInt &value, unsigned width)
{
  const BigInt modulus = BigInt::power2(width);
  BigInt bits = value % modulus;
  if (bits.is_negative())
    bits += modulus;
  return bits;
}

/// Shift a constant of a type with more than 64 bits.
template <typename constructor>
static expr2tc
fold_wide_shift(const type2tc &type, const BigInt &value, const BigInt &amount)
{
  const unsigned width = type->get_width();
  if (amount.is_negative() || amount >= width)
    return expr2tc();

  const BigInt factor = BigInt::power2(amount.to_uint64());
  if constexpr (std::is_same_v<constructor, shl2t>)
  {
    const BigInt res = value * factor;
    return int_encoding_fold_wraps(res, type) ? expr2tc()
                                              : from_integer(res, type);
  }
  else if constexpr (std::is_same_v<constructor, lshr2t>)
    return from_integer(unsigned_bits(value, width) / factor, type);
  else
  {
    if (!is_signedbv_type(type))
      return expr2tc();
    // The shift rounds down, and the division towards zero.
    BigInt res = value / factor;
    if (value.is_negative() && res * factor != value)
      res -= 1;
    return from_integer(res, type);
  }
}

/// Apply a bitwise OPFUNC to constants of a type with more than 64 bits.
template <typename U64Op>
static expr2tc fold_wide_bitwise(
  U64Op opfunc,
  const type2tc &type,
  const BigInt &value_1,
  const BigInt &value_2)
{
  const unsigned width = type->get_width();
  const BigInt bits_1 = unsigned_bits(value_1, width);
  const BigInt bits_2 = unsigned_bits(value_2, width);
  BigInt res = 0;
  for (unsigned i = 0; i < width; i += 64)
  {
    const BigInt place = BigInt::power2(i);
    res += place * BigInt(opfunc(
                     unsigned_bits(bits_1 / place, 64).to_uint64(),
                     unsigned_bits(bits_2 / place, 64).to_uint64()));
  }
  return from_integer(res, type);
}

/// Constant bit operations and shifts on a type with more than 64 bits.
template <typename constructor, typename U64Op>
static expr2tc fold_wide_bit_operation(
  U64Op opfunc,
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (
    !is_constant_int2t(side_1) || !is_constant_int2t(side_2) ||
    !is_bv_type(type) || type->get_width() <= 64 ||
    side_1->type->get_width() != type->get_width())
    return expr2tc();
  const BigInt &value_1 = to_constant_int2t(side_1).value;
  const BigInt &value_2 = to_constant_int2t(side_2).value;
  if constexpr (
    std::is_same_v<constructor, shl2t> || std::is_same_v<constructor, lshr2t> ||
    std::is_same_v<constructor, ashr2t>)
    return fold_wide_shift<constructor>(type, value_1, value_2);
  else
    return fold_wide_bitwise(opfunc, type, value_1, value_2);
}

template <typename constructor, typename U64Op>
static expr2tc do_bit_munge_operation(
  U64Op opfunc,
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the operands are already simplified.
  const expr2tc &simplified_side_1 = side_1;
  const expr2tc &simplified_side_2 = side_2;

  /* Only constant-fold integer bitwise/shift ops. If you're a float,
   * pointer, or whatever, you're on your own. */
  if (
    is_constant_int2t(simplified_side_1) &&
    is_constant_int2t(simplified_side_2) && type->get_width() <= 64)
  {
    // So - we can't make BigInt by itself do the operation. But we can try to
    // map it to the corresponding operation on our native types.
    const constant_int2t &int1 = to_constant_int2t(simplified_side_1);
    const constant_int2t &int2 = to_constant_int2t(simplified_side_2);
    const BigInt &bl = int1.value;
    const BigInt &br = int2.value;

    /* The bit pattern in two's complement. Pick to_uint64()/to_int64()
     * based on each operand's own type so we never cross the int64 sign
     * boundary on an unsignedbv-with-bit-63-set value. The cast back to
     * uint64_t recovers the same bit pattern either way, but using the
     * type-matching accessor is robust under future BigInt changes. Bail
     * if the value can't be represented in the chosen 64-bit form. */
    auto fits_uint64 = [](const expr2tc &e, const BigInt &v) {
      return is_unsignedbv_type(e) ? v.is_uint64() : v.is_int64();
    };
    if (
      !fits_uint64(simplified_side_1, bl) ||
      !fits_uint64(simplified_side_2, br))
      return expr2tc();
    uint64_t l = is_unsignedbv_type(simplified_side_1)
                   ? bl.to_uint64()
                   : (uint64_t)bl.to_int64();
    uint64_t r = is_unsignedbv_type(simplified_side_2)
                   ? br.to_uint64()
                   : (uint64_t)br.to_int64();

    bool is_shift = false;
    bool can_eval = true;

    /* For &, |, ^, ~, << our low bits are determined only by the corresponding
     * low bits of the arguments, however for >> this is not necessarily true!
     */
    if constexpr (
      std::is_same_v<constructor, lshr2t> ||
      std::is_same_v<constructor, ashr2t>)
    {
      /* do we have a small enough LHS to evaluate on uint64_t? */
      can_eval &=
        br == 0 ||
        (is_signedbv_type(simplified_side_1) ? bl.is_int64() : bl.is_uint64());
      is_shift = true;
    }
    else
      is_shift = std::is_same_v<constructor, shl2t>;

    /* TODO fbrausse: In C, a << b is undefined for signed a if the result is
     * not representable. */

    /* Evaluating shifts with the shift amount >= 64 on (u)int64_t is undefined
     * behavior in C++, we should avoid doing that during simplification. A
     * negative amount is equally out of range: br is used above to build the
     * uint64_t operand r, so a signed -1 becomes 2^64-1 and would shift far
     * past the width. Require 0 <= br < 64 and otherwise leave the shift
     * symbolic for the solver. */
    can_eval &= !is_shift || (br >= 0 && br < 64);
    if constexpr (std::is_same_v<constructor, shl2t>)
      can_eval =
        can_eval && !int_encoding_fold_wraps(bl * BigInt::power2(r), type);
    if (can_eval)
    {
      uint64_t res = opfunc(l, r);

      uint64_t trunc_mask = 0;
      if (type->get_width() < 64)
      {
        // truncate the result to the type's width
        trunc_mask = ~(uint64_t)0 << type->get_width();
        res &= ~trunc_mask;
      }

      BigInt z;
      if (is_signedbv_type(type))
      {
        // if res's sign-bit is set, sign-extend it
        if (res >> (type->get_width() - 1))
          res |= trunc_mask;
        z = BigInt((int64_t)res);
      }
      else
        z = BigInt((uint64_t)res);

      return constant_int2tc(type, z);
    }
  }

  return fold_wide_bit_operation<constructor>(opfunc, type, side_1, side_2);
}

static expr2tc fold_mask_of_address(
  const type2tc &type,
  const expr2tc &a,
  const expr2tc &mask);

expr2tc bitand2t::do_simplify() const
{
  if (side_1 == side_2)
    return side_1; // x & x = x

  // x & ~x = 0
  if (is_bitnot2t(side_1) && to_bitnot2t(side_1).value == side_2)
    return gen_zero(type);
  if (is_bitnot2t(side_2) && to_bitnot2t(side_2).value == side_1)
    return gen_zero(type);

  // Scalar identity/absorber shortcuts. Skip when the result type is a
  // vector — returning a scalar `side_1`/`side_2` from a vector-typed op
  // would corrupt the type. Vector shapes go through the
  // distribute_vector_operation path below.
  if (!is_vector_type(type))
  {
    for (const auto &[x, mask] :
         {std::tie(side_1, side_2), std::tie(side_2, side_1)})
    {
      if (is_constant_int2t(mask) && to_constant_int2t(mask).value.is_zero())
        return mask; // x & 0 = 0
      if (is_all_ones_constant(mask))
        return x; // x & all1 = x
      if (expr2tc folded = fold_mask_of_address(type, x, mask))
        return folded;
    }
  }

  // (x & y) & y = x & y, (x & y) & x = x & y, and the symmetric forms with
  // the outer and's operands swapped. Idempotence after associativity.
  if (is_bitand2t(side_1))
  {
    const bitand2t &inner = to_bitand2t(side_1);
    if (inner.side_1 == side_2 || inner.side_2 == side_2)
      return side_1;
  }
  if (is_bitand2t(side_2))
  {
    const bitand2t &inner = to_bitand2t(side_2);
    if (inner.side_1 == side_1 || inner.side_2 == side_1)
      return side_2;
  }

  // Absorption: x & (x | y) = x
  if (is_bitor2t(side_2))
  {
    const bitor2t &bor = to_bitor2t(side_2);
    if (bor.side_1 == side_1 || bor.side_2 == side_1)
      return side_1;
  }
  if (is_bitor2t(side_1))
  {
    const bitor2t &bor = to_bitor2t(side_1);
    if (bor.side_1 == side_2 || bor.side_2 == side_2)
      return side_2;
  }

  // (a | ~b) & (a | b) -> a
  if (is_bitor2t(side_1) && is_bitor2t(side_2))
  {
    const bitor2t &or1 = to_bitor2t(side_1);
    const bitor2t &or2 = to_bitor2t(side_2);

    // Check if one expr is the bitwise not of another
    auto is_complement = [](const expr2tc &a, const expr2tc &b) -> bool {
      return (is_bitnot2t(a) && to_bitnot2t(a).value == b) ||
             (is_bitnot2t(b) && to_bitnot2t(b).value == a);
    };

    // Check all four combinations: we're looking for a common operand 'a'
    // and complementary operands 'b' and '~b'

    // Case 1: or1.side_1 is the common operand
    if (or1.side_1 == or2.side_1 && is_complement(or1.side_2, or2.side_2))
      return or1.side_1;
    if (or1.side_1 == or2.side_2 && is_complement(or1.side_2, or2.side_1))
      return or1.side_1;

    // Case 2: or1.side_2 is the common operand
    if (or1.side_2 == or2.side_1 && is_complement(or1.side_1, or2.side_2))
      return or1.side_2;
    if (or1.side_2 == or2.side_2 && is_complement(or1.side_1, or2.side_1))
      return or1.side_2;
  }

  auto op = [](uint64_t op1, uint64_t op2) { return (op1 & op2); };

  // Is a vector operation ? Apply the op
  if (is_constant_vector2t(side_1) || is_constant_vector2t(side_2))
  {
    auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
      return bitand2tc(t, e1, e2);
    };
    return distribute_vector_operation(op, side_1, side_2);
  }

  return do_bit_munge_operation<bitand2t>(op, type, side_1, side_2);
}

expr2tc bitor2t::do_simplify() const
{
  if (side_1 == side_2)
    return side_1; // x | x = x

  // Scalar identity/absorber shortcuts. Skip when the result type is a
  // vector — returning scalar all-ones / `side_1`/`side_2` from a
  // vector-typed op would corrupt the type. Vector shapes go through the
  // distribute_vector_operation path below.
  if (!is_vector_type(type))
  {
    // x | ~x = all1 (all bits set). Use the type's all-ones value so the
    // result preserves type-correct width for unsigned types.
    auto make_all_ones = [&](const type2tc &t) -> expr2tc {
      if (is_unsignedbv_type(t))
        return constant_int2tc(t, BigInt::power2(t->get_width()) - 1);
      return constant_int2tc(t, BigInt(-1));
    };
    if (is_bitnot2t(side_1) && to_bitnot2t(side_1).value == side_2)
      return make_all_ones(type);
    if (is_bitnot2t(side_2) && to_bitnot2t(side_2).value == side_1)
      return make_all_ones(type);

    // 0 | x = x, all1 | x = all1
    if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())

      return side_2; // 0 | x = x

    if (is_all_ones_constant(side_1))
      return side_1; // all1 | x = all1

    // x | 0 = x, x | all1 = all1
    if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())

      return side_1; // x | 0 = x

    if (is_all_ones_constant(side_2))
      return side_2; // x | all1 = all1
  }

  // Absorption: x | (x & y) = x
  if (is_bitand2t(side_2))
  {
    const bitand2t &band = to_bitand2t(side_2);
    if (band.side_1 == side_1 || band.side_2 == side_1)
      return side_1;
  }
  if (is_bitand2t(side_1))
  {
    const bitand2t &band = to_bitand2t(side_1);
    if (band.side_1 == side_2 || band.side_2 == side_2)
      return side_2;
  }

  // (x | y) | y = x | y, (x | y) | x = x | y, and the symmetric forms with
  // the outer or's operands swapped. Idempotence after associativity.
  if (is_bitor2t(side_1))
  {
    const bitor2t &inner = to_bitor2t(side_1);
    if (inner.side_1 == side_2 || inner.side_2 == side_2)
      return side_1;
  }
  if (is_bitor2t(side_2))
  {
    const bitor2t &inner = to_bitor2t(side_2);
    if (inner.side_1 == side_1 || inner.side_2 == side_1)
      return side_2;
  }

  // Helper lambdas used by multiple simplifications
  auto is_complement = [](const expr2tc &a, const expr2tc &b) -> bool {
    return (is_bitnot2t(a) && to_bitnot2t(a).value == b) ||
           (is_bitnot2t(b) && to_bitnot2t(b).value == a);
  };

  auto unwrap_if_not = [](const expr2tc &e) -> expr2tc {
    if (is_bitnot2t(e))
      return to_bitnot2t(e).value;
    return expr2tc();
  };

  // (a & ~b) | (a ^ b) --> a ^ b
  // (a ^ b) | (a & ~b) --> a ^ b (symmetric case handled together)
  if (
    (is_bitand2t(side_1) && is_bitxor2t(side_2)) ||
    (is_bitxor2t(side_1) && is_bitand2t(side_2)))
  {
    const expr2tc &band_expr = is_bitand2t(side_1) ? side_1 : side_2;
    const expr2tc &bxor_expr = is_bitxor2t(side_1) ? side_1 : side_2;

    const bitand2t &band = to_bitand2t(band_expr);
    const bitxor2t &bxor = to_bitxor2t(bxor_expr);

    // Check all combinations where one AND operand matches one XOR operand
    // and the other AND operand is the complement of the other XOR operand
    if (band.side_1 == bxor.side_1 && is_complement(band.side_2, bxor.side_2))
      return bxor_expr;

    if (band.side_1 == bxor.side_2 && is_complement(band.side_2, bxor.side_1))
      return bxor_expr;

    if (band.side_2 == bxor.side_1 && is_complement(band.side_1, bxor.side_2))
      return bxor_expr;

    if (band.side_2 == bxor.side_2 && is_complement(band.side_1, bxor.side_1))
      return bxor_expr;
  }

  // (~a & b) | ~(a | b) --> ~a
  // ~(a | b) | (~a & b) --> ~a (symmetric case handled together)
  if (
    (is_bitand2t(side_1) && is_bitnot2t(side_2)) ||
    (is_bitnot2t(side_1) && is_bitand2t(side_2)))
  {
    const expr2tc &band_expr = is_bitand2t(side_1) ? side_1 : side_2;
    const expr2tc &bnot_expr = is_bitnot2t(side_1) ? side_1 : side_2;

    const bitand2t &band = to_bitand2t(band_expr);
    const bitnot2t &bnot = to_bitnot2t(bnot_expr);

    // Check if the NOT operand is an OR
    if (is_bitor2t(bnot.value))
    {
      const bitor2t &bor = to_bitor2t(bnot.value);

      // Case 1: band.side_1 = ~a, band.side_2 = b
      expr2tc unwrapped1 = unwrap_if_not(band.side_1);
      // Check if OR contains both unwrapped1 (a) and band.side_2 (b)
      if (
        (!is_nil_expr(unwrapped1)) &&
        ((bor.side_1 == unwrapped1 && bor.side_2 == band.side_2) ||
         (bor.side_2 == unwrapped1 && bor.side_1 == band.side_2)))
        return band.side_1; // return ~a

      // Case 2: band.side_2 = ~a, band.side_1 = b
      expr2tc unwrapped2 = unwrap_if_not(band.side_2);
      // Check if OR contains both unwrapped2 (a) and band.side_1 (b)
      if (
        (!is_nil_expr(unwrapped2)) &&
        ((bor.side_1 == unwrapped2 && bor.side_2 == band.side_1) ||
         (bor.side_2 == unwrapped2 && bor.side_1 == band.side_1)))
        return band.side_2; // return ~a
    }
  }

  // (~a ^ b) | (a & b) --> ~a ^ b
  // (a & b) | (~a ^ b) --> ~a ^ b (symmetric case handled together)
  if (
    (is_bitxor2t(side_1) && is_bitand2t(side_2)) ||
    (is_bitand2t(side_1) && is_bitxor2t(side_2)))
  {
    const expr2tc &bxor_expr = is_bitxor2t(side_1) ? side_1 : side_2;
    const expr2tc &band_expr = is_bitand2t(side_1) ? side_1 : side_2;

    const bitxor2t &bxor = to_bitxor2t(bxor_expr);
    const bitand2t &band = to_bitand2t(band_expr);

    // Case 1: bxor.side_1 = ~a, bxor.side_2 = b
    expr2tc unwrapped1 = unwrap_if_not(bxor.side_1);
    // Check if AND contains both unwrapped1 (a) and bxor.side_2 (b)
    if (
      (!is_nil_expr(unwrapped1)) &&
      ((band.side_1 == unwrapped1 && band.side_2 == bxor.side_2) ||
       (band.side_2 == unwrapped1 && band.side_1 == bxor.side_2)))
      return bxor_expr;

    // Case 2: bxor.side_2 = ~a, bxor.side_1 = b
    expr2tc unwrapped2 = unwrap_if_not(bxor.side_2);
    // Check if AND contains both unwrapped2 (a) and bxor.side_1 (b)
    if (
      (!is_nil_expr(unwrapped2)) &&
      ((band.side_1 == unwrapped2 && band.side_2 == bxor.side_1) ||
       (band.side_2 == unwrapped2 && band.side_1 == bxor.side_1)))
      return bxor_expr;
  }

  // (a ^ b) | (a | b) --> a | b
  // (a | b) | (a ^ b) --> a | b (symmetric case handled together)
  if (
    (is_bitxor2t(side_1) && is_bitor2t(side_2)) ||
    (is_bitor2t(side_1) && is_bitxor2t(side_2)))
  {
    const expr2tc &xor_expr_ptr = is_bitxor2t(side_1) ? side_1 : side_2;
    const expr2tc &or_expr_ptr = is_bitor2t(side_1) ? side_1 : side_2;

    const bitxor2t &xor_expr = to_bitxor2t(xor_expr_ptr);
    const bitor2t &or_expr = to_bitor2t(or_expr_ptr);

    // Check if XOR operands match OR operands (any order)
    bool match =
      (xor_expr.side_1 == or_expr.side_1 &&
       xor_expr.side_2 == or_expr.side_2) ||
      (xor_expr.side_1 == or_expr.side_2 && xor_expr.side_2 == or_expr.side_1);

    if (match)
    {
      // Return the OR subexpression unchanged. An earlier version sorted
      // its operands by raw shared_ptr address to canonicalize the shape,
      // but that depended on allocation order — making the simplified
      // tree, pretty-print, and CRC/hash output non-deterministic across
      // runs. The OR expression already exists in its natural form;
      // re-emitting it here would just churn the IR.
      return or_expr_ptr;
    }
  }

  // ~(a ^ b) | (a & b) --> ~(a ^ b)
  if (
    (is_bitnot2t(side_1) && is_bitand2t(side_2)) ||
    (is_bitand2t(side_1) && is_bitnot2t(side_2)))
  {
    const expr2tc &bnot_expr = is_bitnot2t(side_1) ? side_1 : side_2;
    const expr2tc &band_expr = is_bitand2t(side_1) ? side_1 : side_2;

    const bitnot2t &bnot = to_bitnot2t(bnot_expr);
    const bitand2t &band = to_bitand2t(band_expr);

    // Check if the NOT operand is an XOR
    if (is_bitxor2t(bnot.value))
    {
      const bitxor2t &bxor = to_bitxor2t(bnot.value);

      // Check if AND operands match XOR operands (any order)
      bool match = (bxor.side_1 == band.side_1 && bxor.side_2 == band.side_2) ||
                   (bxor.side_1 == band.side_2 && bxor.side_2 == band.side_1);

      if (match)
        return bnot_expr; // Return ~(a ^ b)
    }
  }

  // ~(a & b) | (a ^ b) --> ~(a & b)
  if (
    (is_bitnot2t(side_1) && is_bitxor2t(side_2)) ||
    (is_bitxor2t(side_1) && is_bitnot2t(side_2)))
  {
    const expr2tc &bnot_expr = is_bitnot2t(side_1) ? side_1 : side_2;
    const expr2tc &bxor_expr = is_bitxor2t(side_1) ? side_1 : side_2;

    const bitnot2t &bnot = to_bitnot2t(bnot_expr);
    const bitxor2t &bxor = to_bitxor2t(bxor_expr);

    // Check if the NOT operand is an AND
    if (is_bitand2t(bnot.value))
    {
      const bitand2t &band = to_bitand2t(bnot.value);

      // Check if XOR operands match AND operands (any order)
      bool match = (bxor.side_1 == band.side_1 && bxor.side_2 == band.side_2) ||
                   (bxor.side_1 == band.side_2 && bxor.side_2 == band.side_1);

      if (match)
        return bnot_expr; // Return ~(a & b)
    }
  }

  auto op = [](uint64_t op1, uint64_t op2) { return (op1 | op2); };

  // Is a vector operation ? Apply the op
  if (is_constant_vector2t(side_1) || is_constant_vector2t(side_2))
  {
    auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
      return bitor2tc(t, e1, e2);
    };
    return distribute_vector_operation(op, side_1, side_2);
  }

  return do_bit_munge_operation<bitor2t>(op, type, side_1, side_2);
}

expr2tc bitxor2t::do_simplify() const
{
  // x ^ x = 0 (gen_zero is type-correct for vectors too)
  if (side_1 == side_2)
    return gen_zero(type);

  // Scalar identity/absorber shortcuts. Skip when type is a vector — a
  // scalar `constant_int2tc(type, -1)` or a scalar operand return would
  // corrupt the vector type. distribute_vector_operation below handles
  // those shapes.
  if (!is_vector_type(type))
  {
    // x ^ ~x = all1, ~x ^ x = all1 (complementary toggle covers all bits)
    auto make_all_ones = [&](const type2tc &t) -> expr2tc {
      if (is_unsignedbv_type(t))
        return constant_int2tc(t, BigInt::power2(t->get_width()) - 1);
      return constant_int2tc(t, BigInt(-1));
    };
    if (is_bitnot2t(side_1) && to_bitnot2t(side_1).value == side_2)
      return make_all_ones(type);
    if (is_bitnot2t(side_2) && to_bitnot2t(side_2).value == side_1)
      return make_all_ones(type);

    // x ^ 0 = x
    if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
      return side_2;
    // 0 ^ x = x
    if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())
      return side_1;

    // x ^ all1 = ~x, all1 ^ x = ~x (toggle-all-bits)
    if (is_all_ones_constant(side_2))
      return bitnot2tc(type, side_1);
    if (is_all_ones_constant(side_1))
      return bitnot2tc(type, side_2);
  }

  // ~x ^ ~y = x ^ y
  if (is_bitnot2t(side_1) && is_bitnot2t(side_2))
    return bitxor2tc(
      type, to_bitnot2t(side_1).value, to_bitnot2t(side_2).value);

  // (x ^ y) ^ y = x, (x ^ y) ^ x = y, and the symmetric forms with the
  // outer xor's operands swapped.
  if (is_bitxor2t(side_1))
  {
    const bitxor2t &inner = to_bitxor2t(side_1);
    if (inner.side_2 == side_2)
      return inner.side_1;
    if (inner.side_1 == side_2)
      return inner.side_2;
  }
  if (is_bitxor2t(side_2))
  {
    const bitxor2t &inner = to_bitxor2t(side_2);
    if (inner.side_2 == side_1)
      return inner.side_1;
    if (inner.side_1 == side_1)
      return inner.side_2;
  }

  auto op = [](uint64_t op1, uint64_t op2) { return (op1 ^ op2); };

  // Is a vector operation ? Apply the op
  if (is_constant_vector2t(side_1) || is_constant_vector2t(side_2))
  {
    auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
      return bitxor2tc(t, e1, e2);
    };
    return distribute_vector_operation(op, side_1, side_2);
  }

  return do_bit_munge_operation<bitxor2t>(op, type, side_1, side_2);
}

expr2tc bitnot2t::do_simplify() const
{
  // ~(~x) = x (double complement)
  if (is_bitnot2t(value))
    return to_bitnot2t(value).value;

  // De Morgan's law: ~(x & y) = (~x) | (~y)
  if (is_bitand2t(value))
  {
    const bitand2t &band = to_bitand2t(value);
    return bitor2tc(
      type,
      bitnot2tc(band.side_1->type, band.side_1),
      bitnot2tc(band.side_2->type, band.side_2));
  }

  // De Morgan's law: ~(x | y) = (~x) & (~y)
  if (is_bitor2t(value))
  {
    const bitor2t &bor = to_bitor2t(value);
    return bitand2tc(
      type,
      bitnot2tc(bor.side_1->type, bor.side_1),
      bitnot2tc(bor.side_2->type, bor.side_2));
  }

  auto op = [](uint64_t op1, uint64_t) { return ~op1; };

  if (is_constant_vector2t(value))
  {
    constant_vector2t vector = to_constant_vector2t(value); // copy
    for (size_t i = 0; i < vector.datatype_members.size(); i++)
    {
      auto &op = vector.datatype_members[i];
      vector.datatype_members[i] = bitnot2tc(op->type, op);
    }
    return constant_vector2tc(std::move(vector));
  }

  return do_bit_munge_operation<bitnot2t>(op, type, value, value);
}

/// Try to combine `outer(inner(x, c1), c2)` where both `c1` and `c2` are
/// constant ints into `outer(x, c1 + c2)`. Returns nil unless every operand
/// is well-shaped and the combined amount is strictly less than the result
/// width — beyond that, C semantics make the original UB and we must not
/// mask the runtime overflow check.
template <class ShiftT>
static expr2tc combine_constant_shifts(
  const type2tc &type,
  const expr2tc &outer_lhs,
  const expr2tc &outer_amt,
  bool (*is_inner)(const expr2tc &),
  const ShiftT &(*to_inner)(const expr2tc &))
{
  // Vector shifts: type->get_width() reports the *total* vector width, not
  // per-lane. Combining (v4u8 << c1) << c2 with sum < 32 would still wrap
  // each 8-bit lane past its width and mask shift UB. Skip vectors here
  // and let do_bit_munge_operation handle them via vector distribution.
  if (is_vector_type(type))
    return expr2tc();

  if (!is_constant_int2t(outer_amt) || !is_inner(outer_lhs))
    return expr2tc();

  const ShiftT &inner = to_inner(outer_lhs);
  if (!is_constant_int2t(inner.side_2))
    return expr2tc();

  const BigInt &c1 = to_constant_int2t(inner.side_2).value;
  const BigInt &c2 = to_constant_int2t(outer_amt).value;
  if (c1.is_negative() || c2.is_negative())
    return expr2tc();

  BigInt sum = c1 + c2;
  if (sum >= BigInt(type->get_width()))
    return expr2tc();

  // The combined count must also fit in the shift-count operand's type
  // without truncation. ESBMC's IR allows the shift-count type to be
  // narrower than the lhs (the SMT converter zero-extends it to the lhs
  // width). If the combined sum doesn't fit in outer_amt->type, building
  // from_integer(sum, outer_amt->type) would silently wrap. Example:
  // u128 x << u5(20) << u5(20) — sum = 40, outer_amt is u5, 40 wraps to
  // 8, producing the wrong shift.
  const unsigned amt_width = outer_amt->type->get_width();
  const bool amt_signed = is_signedbv_type(outer_amt->type);
  if (!fits_in_width(sum, amt_width, amt_signed))
    return expr2tc();

  return make_irep<ShiftT>(
    type, inner.side_1, from_integer(sum, outer_amt->type));
}

expr2tc shl2t::do_simplify() const
{
  // x << 0 = x
  if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())
    return side_1;

  // 0 << x = 0
  if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
    return side_1;

  // (x << c1) << c2 -> x << (c1 + c2) when c1 + c2 < width.
  if (
    expr2tc combined =
      combine_constant_shifts<shl2t>(type, side_1, side_2, is_shl2t, to_shl2t))
    return combined;

  auto op = [](uint64_t op1, uint64_t op2) { return op1 << op2; };

  if (is_constant_vector2t(side_1) || is_constant_vector2t(side_2))
  {
    auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
      return shl2tc(t, e1, e2);
    };
    return distribute_vector_operation(op, side_1, side_2);
  }

  return do_bit_munge_operation<shl2t>(op, type, side_1, side_2);
}

expr2tc lshr2t::do_simplify() const
{
  // x >> 0 = x
  if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())
    return side_1;

  // 0 >> x = 0
  if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
    return side_1;

  auto op = [](uint64_t op1, uint64_t op2) { return op1 >> op2; };

  if (is_constant_vector2t(side_1) || is_constant_vector2t(side_2))
  {
    auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
      return lshr2tc(t, e1, e2);
    };
    return distribute_vector_operation(op, side_1, side_2);
  }

  return do_bit_munge_operation<lshr2t>(op, type, side_1, side_2);
}

expr2tc ashr2t::do_simplify() const
{
  // x >> 0 = x
  if (is_constant_int2t(side_2) && to_constant_int2t(side_2).value.is_zero())
    return side_1;

  // 0 >>s x = 0 (arithmetic right shift of zero is still zero)
  if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
    return side_1;

  // (x >>s c1) >>s c2 -> x >>s (c1 + c2) when c1 + c2 < width. Sound for
  // arithmetic right shift: stacking sign-extending shifts is associative
  // up to the width boundary; at or past width the result is all sign-bit
  // copies, but C UB rules apply and we leave that to overflow checking.
  if (
    expr2tc combined = combine_constant_shifts<ashr2t>(
      type, side_1, side_2, is_ashr2t, to_ashr2t))
    return combined;

  auto op = [](uint64_t op1, uint64_t op2) {
    /* simulating the arithmetic right shift in C++ requires LHS to be signed */
    return (int64_t)op1 >> op2;
  };

  // Is a vector operation ? Apply the op
  if (is_constant_vector2t(side_1) || is_constant_vector2t(side_2))
  {
    auto op = [](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
      return ashr2tc(t, e1, e2);
    };
    return distribute_vector_operation(op, side_1, side_2);
  }

  return do_bit_munge_operation<ashr2t>(op, type, side_1, side_2);
}

/* Reads the bits of a constant float, or a float from constant bits. Without
 * --ir, the bits of a NaN stay open: the solver decides whether its floats keep
 * them. */
static expr2tc fold_constant_bitcast(const type2tc &type, const expr2tc &from)
{
  const unsigned width = from->type->get_width();
  if (type->get_width() != width || (width != 32 && width != 64))
    return expr2tc();
  const bool fold_nan = config.options.get_bool_option("int-encoding");

  if (is_constant_floatbv2t(from) && is_bv_type(type))
  {
    const ieee_floatt &value = to_constant_floatbv2t(from).value;
    if (value.is_NaN() && !fold_nan)
      return expr2tc();
    BigInt bits = value.pack();
    if (is_signedbv_type(type) && bits >= BigInt::power2(width - 1))
      bits -= BigInt::power2(width);
    return constant_int2tc(type, bits);
  }
  if (is_constant_int2t(from) && is_floatbv_type(type))
  {
    BigInt bits = to_constant_int2t(from).value;
    if (bits.is_negative())
      bits += BigInt::power2(width);
    ieee_floatt value(to_floatbv_type(type));
    value.unpack(bits);
    if (value.is_NaN() && !fold_nan)
      return expr2tc();
    return constant_floatbv2tc(value);
  }
  return expr2tc();
}

static bool address_of_is_provably_non_null(const expr2tc &e);
static bool is_null_pointer_value(const expr2tc &expr);

bool pointer_survives_bitcast(const expr2tc &e)
{
  if (!is_pointer_type(e) || config.ansi_c.cheri)
    return false;
  if (is_null_pointer_value(e))
    return true;
  const expr2tc *p = &e;
  while (is_pointer_type(*p))
    if (is_typecast2t(*p))
      p = &to_typecast2t(*p).from;
    else if (is_add2t(*p) && is_constant_int2t(to_add2t(*p).side_2))
      p = &to_add2t(*p).side_1;
    else
      break;
  return address_of_is_provably_non_null(*p);
}

/// bitcast(bitcast(x, T1), T2), \p type being T2, when that is x: between
/// integers, as for a byte read out of a `signed char` buffer, and when
/// pointer_survives_bitcast.
static expr2tc fold_bitcast_round_trip(const type2tc &type, const expr2tc &from)
{
  if (!is_bitcast2t(from))
    return expr2tc();
  const expr2tc &x = to_bitcast2t(from).from;
  if (is_bv_type(type) && is_bv_type(from) && x->type == type)
    return x;
  if (is_pointer_type(type) && pointer_survives_bitcast(x))
    return typecast2tc(type, x);
  return expr2tc();
}

expr2tc bitcast2t::do_simplify() const
{
  // Follow approach of old irep, i.e., copy it
  if (type == from->type)
  {
    // Bitcast to same type means this can be eliminated entirely
    return from;
  }

  // bitcast(bitcast(x, T1), T2) chain-collapse intentionally NOT applied:
  // when the SMT pointer-arith pipeline has cast a pointer through ulong
  // and back, the round-trip is load-bearing — collapsing it produces a
  // logically-equivalent but solver-harder formula because the bitcast
  // boundary is what tells smt_memspace.cpp to materialize pointer object
  // and offset components (without it, every pointer-as-pointer use stays
  // an array index, which generates a much larger case-split tree).
  // fold_bitcast_round_trip takes the cases that do not need it.
  if (
    expr2tc folded = fold_bitcast_round_trip(type, from); !is_nil_expr(folded))
    return folded;

  /* Between two pointer types a bitcast keeps the (object, offset) pair, as
   * a typecast does, and only the typecast is seen through by the null,
   * same-object and constant-propagation rules: a pointer read back through
   * a pointer to another pointer type otherwise names no object. */
  if (is_pointer_type(type) && is_pointer_type(from->type))
    return typecast2tc(type, from);

  /* A bitcast between a pointer and a bit-vector must stay a bitcast: it
   * reinterprets the bits ESBMC stored, which convert_bitcast() models as an
   * injection, while a typecast means the numeric address, which does not
   * identify a pointer (#7855). */
  if (is_pointer_type(type) || is_pointer_type(from->type))
    return expr2tc();

  if (expr2tc folded = fold_constant_bitcast(type, from); !is_nil_expr(folded))
    return folded;

  // This should be fine, just use typecast
  if (
    !is_floatbv_type(type) && !is_floatbv_type(from->type) &&
    !is_fixedbv_type(type) && !is_fixedbv_type(from->type))
    return typecast2tc(type, from)->do_simplify();

  return expr2tc();
}

/* &x is the address of a real object and is never NULL. The shapes that look
 * like an address-of but need not be are the dereference-rooted ones: &*p is
 * p, and &p->m / &(*p)[i] are p plus a constant offset -- the offsetof idiom
 * &((struct S *)0)->m is exactly that, and pointer_offset2t::do_simplify in
 * this file folds it to the member offset, 0 for the first member. Indexing a
 * pointer is *(p + i), a dereference in all but name. expr2t::simplify
 * deliberately leaves address_of's operand alone, so all of these reach the
 * callers intact; walk the member/index chain and answer only for a root that
 * is a declared object or a literal, such as the constant array that the
 * Python frontend makes of a str. */
static bool address_of_is_provably_non_null(const expr2tc &e)
{
  if (!is_address_of2t(e))
    return false;

  const expr2tc obj = whole_object(to_address_of2t(e).ptr_obj);

  return is_symbol2t(obj) || is_constant_string2t(obj) ||
         is_constant_array2t(obj);
}

/* NULL reaches the simplifier both as the symbol and as a constant zero cast
 * to a pointer; a null-guard rule has to accept either. */
static bool is_null_pointer_value(const expr2tc &expr)
{
  // `p != NULL` against a `T *` reaches here as (T *)NULL.
  if (is_typecast2t(expr) && is_pointer_type(expr->type))
    return is_null_pointer_value(to_typecast2t(expr).from);
  return is_null_pointer(expr) || is_null_pointer_constant(expr);
}

/// Typecast of a constant bool to a number type; nullopt when no arm matches.
static std::optional<expr2tc> fold_constant_bool_source(
  const type2tc &type,
  const expr2tc &simp,
  const expr2tc &rounding_mode)
{
  // bool to int. A signed 1-bit type holds true as -1.
  if (is_bv_type(type))
    return from_integer(BigInt(to_constant_bool2t(simp).value), type);

  if (is_fixedbv_type(type))
  {
    fixedbvt fbv;
    fbv.spec = fixedbv_spect(to_fixedbv_type(type));
    fbv.from_integer(to_constant_bool2t(simp).value);
    return constant_fixedbv2tc(fbv);
  }

  if (is_floatbv_type(type))
  {
    if (!is_constant_int2t(rounding_mode))
      return expr2tc();

    ieee_floatt fpbv;

    BigInt rm_value = to_constant_int2t(rounding_mode).value;
    fpbv.rounding_mode = ieee_floatt::rounding_modet(rm_value.to_int64());

    // Bool -> float: convert the bool's integer value (0 or 1) into
    // a float of the destination type.
    fpbv.spec = ieee_float_spect(to_floatbv_type(type));
    fpbv.from_integer(BigInt(to_constant_bool2t(simp).value));

    return constant_floatbv2tc(fpbv);
  }
  return std::nullopt;
}

/// Typecast of a constant integer to a number type; nullopt when no arm
/// matches.
static std::optional<expr2tc> fold_constant_bv_source(
  const type2tc &type,
  const expr2tc &simp,
  const expr2tc &rounding_mode)
{
  // int to int/float/double
  const constant_int2t &theint = to_constant_int2t(simp);

  if (is_bv_type(type))
  {
    // Typecasting an integer constant to a (possibly smaller) integer
    // type: from_integer(BigInt, type2tc) truncates/sign-extends to the
    // destination width via the same binary round-trip the legacy
    // from_integer + to_integer pair performed.
    if (int_encoding_fold_wraps(theint.value, type))
      return expr2tc();
    return from_integer(theint.value, type);
  }

  if (is_fixedbv_type(type))
  {
    fixedbvt fbv;
    fbv.spec = fixedbv_spect(to_fixedbv_type(type));
    fbv.from_integer(theint.value);
    return constant_fixedbv2tc(fbv);
  }

  if (is_bool_type(type))
    return theint.value.is_zero() ? gen_false_expr() : gen_true_expr();

  if (is_floatbv_type(type))
  {
    if (!is_constant_int2t(rounding_mode))
      return expr2tc();

    ieee_floatt fpbv;

    BigInt rm_value = to_constant_int2t(rounding_mode).value;
    fpbv.rounding_mode = ieee_floatt::rounding_modet(rm_value.to_int64());

    fpbv.spec = ieee_float_spect(to_floatbv_type(type));
    fpbv.from_integer(to_constant_int2t(simp).value);

    return constant_floatbv2tc(fpbv);
  }
  return std::nullopt;
}

/// Typecast of a constant fixed-point value to a number type; nullopt when no
/// arm matches.
static std::optional<expr2tc> fold_constant_fixedbv_source(
  const type2tc &type,
  const expr2tc &simp,
  const expr2tc &rounding_mode)
{
  (void)rounding_mode;
  // float/double to int/float/double
  fixedbvt fbv(to_constant_fixedbv2t(simp).value);

  if (is_bv_type(type))
    return constant_int2tc(type, fbv.to_integer());

  if (is_fixedbv_type(type))
  {
    fbv.truncate_to(fixedbv_spect(to_fixedbv_type(type)));
    return constant_fixedbv2tc(fbv);
  }

  if (is_bool_type(type))
  {
    const constant_fixedbv2t &fbv = to_constant_fixedbv2t(simp);
    return fbv.value.is_zero() ? gen_false_expr() : gen_true_expr();
  }
  return std::nullopt;
}

/// Typecast of a constant float to a number type; nullopt when no arm matches.
static std::optional<expr2tc> fold_constant_floatbv_source(
  const type2tc &type,
  const expr2tc &simp,
  const expr2tc &rounding_mode)
{
  // float/double to int/float/double
  if (!is_constant_int2t(rounding_mode))
    return expr2tc();

  ieee_floatt fpbv(to_constant_floatbv2t(simp).value);

  BigInt rm_value = to_constant_int2t(rounding_mode).value;
  fpbv.rounding_mode = ieee_floatt::rounding_modet(rm_value.to_int64());

  if (is_bv_type(type))
    return constant_int2tc(type, fpbv.to_integer());

  if (is_floatbv_type(type))
  {
    fpbv.change_spec(ieee_float_spect(to_floatbv_type(type)));
    return constant_floatbv2tc(fpbv);
  }

  if (is_bool_type(type))
    return fpbv.is_zero() ? gen_false_expr() : gen_true_expr();
  return std::nullopt;
}

/// `(T)(void *)x` as `(T)(uintptr_t)x`: the solver gives a pointer made from an
/// integer that integer as its address (smt_casts.cpp), so the round trip is
/// exact. Without this, a thread argument passed as `(void *)i` indexes arrays
/// with an opaque cast (#6480). `(T)NULL` stays: the value set reads NULL
/// provenance through it (dereferencet::null_offset_check).
static expr2tc fold_pointer_to_integer(const type2tc &type, const expr2tc &ptr)
{
  if (
    !is_bv_type(type) || config.ansi_c.cheri || !is_typecast2t(ptr) ||
    !is_pointer_type(ptr) || !is_bv_type(to_typecast2t(ptr).from))
    return expr2tc();

  const expr2tc &x = to_typecast2t(ptr).from;
  const unsigned int addr_width = config.ansi_c.address_width;
  if (x->type->get_width() == addr_width && type->get_width() <= addr_width)
    return typecast2tc(type, x);

  return typecast2tc(type, typecast2tc(ptraddr_type2(), x));
}

/// A pointer-to-pointer typecast, dropped when it does not change the width
/// of the pointee.
static expr2tc
simplify_pointer_to_pointer(const type2tc &type, const expr2tc &simp)
{
  // Casting from one pointer to another is meaningless... except when there's
  // pointer arithmetic about to be applied to it. So, only remove typecasts
  // that don't change the subtype width.
  const pointer_type2t &ptr_to = to_pointer_type(type);
  const pointer_type2t &ptr_from = to_pointer_type(simp->type);

  if (
    is_symbol_type(ptr_to.subtype) || is_symbol_type(ptr_from.subtype) ||
    is_code_type(ptr_to.subtype) || is_code_type(ptr_from.subtype))
    return expr2tc(); // Not worth thinking about

  if (
    is_array_type(ptr_to.subtype) &&
    is_symbol_type(to_array_type(ptr_to.subtype).subtype))
    return expr2tc(); // Not worth thinking about

  if (
    is_array_type(ptr_from.subtype) &&
    is_symbol_type(to_array_type(ptr_from.subtype).subtype))
    return expr2tc(); // Not worth thinking about

  try
  {
    unsigned int to_width =
      is_empty_type(ptr_to.subtype) ? 8 : ptr_to.subtype->get_width();
    unsigned int from_width =
      is_empty_type(ptr_from.subtype) ? 8 : ptr_from.subtype->get_width();

    if (to_width == from_width)
      return simp;
  }
  catch (const array_type2t::dyn_sized_array_excp &e)
  {
    // Something crazy, and probably C++ based, occurred. Don't attempt to
    // simplify.
  }
  catch (const array_type2t::inf_sized_array_excp &)
  {
    // e.g. the address of an unbounded operational-model array
  }
  catch (const type2t::symbolic_type_excp &e)
  {
    /* might happen if there is a symbolic type in a ptr's subtype; these
     * have not been squashed by thrash_type_symbols() */
  }

  return expr2tc();
}

/// Constant-operand typecasts, dispatched on the source type.
///
/// nullopt when no arm matches, so the caller falls through to the
/// non-constant cases exactly as the inline chain did; a nil expr2tc means an
/// arm matched and declined (a non-constant rounding mode), which is
/// do_simplify's own "no simplification" answer.
static std::optional<expr2tc> fold_constant_typecast(
  const type2tc &type,
  const expr2tc &simp,
  const expr2tc &rounding_mode)
{
  if (!is_number_type(type))
    return std::nullopt;

  if (is_bool_type(simp))
    return fold_constant_bool_source(type, simp, rounding_mode);
  if (is_bv_type(simp))
    return fold_constant_bv_source(type, simp, rounding_mode);
  if (is_fixedbv_type(simp))
    return fold_constant_fixedbv_source(type, simp, rounding_mode);
  if (is_floatbv_type(simp))
    return fold_constant_floatbv_source(type, simp, rounding_mode);
  return std::nullopt;
}

/// Fold a typecast of a typecast. Same-type casts collapse; so does
/// (T *)(uintptr_t)p, where the integer is p's own address and the
/// object-by-address chain of convert_typecast_to_ptr (plan §16, Q6) is not
/// needed. Nil when nothing folds.
static expr2tc
fold_nested_typecast(const type2tc &type, const typecast2t &inner)
{
  if (type == inner.type)
    return typecast2tc(type, inner.from);

  if (
    is_pointer_type(type) && is_pointer_type(inner.from) &&
    is_bv_type(inner.type) && !config.ansi_c.cheri &&
    inner.type->get_width() == type->get_width())
    return inner.from->type == type ? inner.from
                                    : typecast2tc(type, inner.from);

  return expr2tc();
}

/// (T *)(c ? x : y) as c ? (T *)x : (T *)y, when both arms fold to something
/// other than an integer-to-pointer cast, so the object-by-address chain of
/// convert_typecast_to_ptr is not built (plan §16, Q6).
static expr2tc fold_typecast_into_if(const type2tc &type, const if2t &ite)
{
  const auto fold = [&type](const expr2tc &arm) {
    expr2tc cast = typecast2tc(type, arm);
    simplify(cast);
    const bool int_to_ptr =
      is_typecast2t(cast) && !is_pointer_type(to_typecast2t(cast).from);
    return int_to_ptr ? expr2tc() : cast;
  };
  expr2tc t = fold(ite.true_value);
  if (is_nil_expr(t))
    return t;
  expr2tc f = fold(ite.false_value);
  return is_nil_expr(f) ? f : if2tc(type, ite.cond, t, f);
}

thread_local const simplify_assumptions::sourcet
  *simplify_assumptions::current = nullptr;
thread_local const simplify_assumptions::canonicalt
  *simplify_assumptions::current_canonical = nullptr;

/// The bound `e <= v` (\p upper) or `e >= v` that the comparison \p cmp gives
/// \p e, which is compared with \p kv on its left or right; `e == kv` gives its
/// upper one. False for any other expression.
static bool comparison_bound(
  const expr2tc &cmp,
  bool e_left,
  const BigInt &kv,
  bool &upper,
  BigInt &v)
{
  bool less;
  bool strict;
  switch (cmp->expr_id)
  {
  case expr2t::lessthan_id:
  case expr2t::lessthanequal_id:
    less = true;
    strict = is_lessthan2t(cmp);
    break;
  case expr2t::greaterthan_id:
  case expr2t::greaterthanequal_id:
    less = false;
    strict = is_greaterthan2t(cmp);
    break;
  case expr2t::equality_id:
    upper = true;
    v = kv;
    return true;
  default:
    return false;
  }
  upper = less == e_left;
  v = kv + (strict ? (upper ? -1 : 1) : 0);
  return true;
}

/// Whether the bound \p v on \p side also bounds \p e, which is \p side itself
/// or what it casts; \p non_negative when it shows that \p e >= 0 too.
static bool bounds_operand(
  const expr2tc &side,
  const expr2tc &e,
  bool upper,
  const BigInt &v,
  bool &non_negative)
{
  non_negative = false;
  if (side == e)
    return true;
  if (
    !is_typecast2t(side) || to_typecast2t(side).from != e ||
    !is_bv_type(side) || !is_bv_type(e))
    return false;
  const unsigned from = e->type->get_width();
  const unsigned to = side->type->get_width();
  if (is_signedbv_type(e) == is_signedbv_type(side))
    return to >= from;
  if (is_unsignedbv_type(e))
    return to > from;
  // A negative e converts to 2^to - 2^(from - 1) or more.
  non_negative = true;
  return upper && to >= from && v < power(2, to) - power(2, from - 1);
}

/// Cut the upper bound \p hi, meaningless until \p have_hi, to \p v.
static void cut_upper(const BigInt &v, BigInt &hi, bool &have_hi)
{
  hi = have_hi ? std::min(hi, v) : v;
  have_hi = true;
}

/// Raise the lower bound \p lo, meaningless until \p have_lo, to \p v.
static void raise_lower(const BigInt &v, BigInt &lo, bool &have_lo)
{
  lo = have_lo ? std::max(lo, v) : v;
  have_lo = true;
}

/// Which bounds to take from a comparison with a non-constant.
enum class relationst
{
  none,
  lower,
  upper,
  both
};

static void narrow_by_comparison(
  const expr2tc &cmp,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi);

static void narrow_by_relation(
  const expr2tc &cmp,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi,
  relationst relations);

static void narrow_by_condition(
  const expr2tc &cond,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi,
  relationst relations);

/// The `?:`, or the cast of a boolean, that \p cond is, negates, or compares
/// with a constant; null if there is none. \p cond asks for it to differ from
/// \p k if \p differs, and to equal it otherwise. Being true is `!= 0`.
static const expr2tc *
tested_value(const expr2tc &cond, BigInt &k, bool &differs)
{
  const expr2tc *tested = &cond;
  k = 0;
  differs = !is_not2t(cond) && !is_equality2t(cond);
  if (is_not2t(cond))
    tested = &to_not2t(cond).value;
  else if (is_equality2t(cond) || is_notequal2t(cond))
  {
    const bool k_left = is_constant_int2t(*cond->get_sub_expr(0));
    const expr2tc &constant = *cond->get_sub_expr(k_left ? 0 : 1);
    if (!is_constant_int2t(constant))
      return nullptr;
    k = to_constant_int2t(constant).value;
    tested = cond->get_sub_expr(k_left ? 1 : 0);
  }
  const bool cast =
    is_typecast2t(*tested) && is_bool_type(to_typecast2t(*tested).from);
  return cast || is_if2t(*tested) ? tested : nullptr;
}

static void collect_excluded(
  const expr2tc &cond,
  const expr2tc &e,
  std::set<BigInt> &excluded);

/// Move the bounds \p lo and \p hi inwards past the values in \p excluded.
static void skip_excluded(
  const std::set<BigInt> &excluded,
  BigInt &lo,
  BigInt &hi,
  bool have_lo,
  bool have_hi)
{
  while (have_hi && excluded.contains(hi))
    --hi;
  while (have_lo && excluded.contains(lo))
    ++lo;
}

/// Whether narrow_by_condition would read a `?:` in \p cond.
static bool reads_choice(const expr2tc &cond)
{
  BigInt k;
  bool differs;
  if (const expr2tc *tested = tested_value(cond, k, differs))
    return is_if2t(*tested) || reads_choice(to_typecast2t(*tested).from);
  if (is_not2t(cond))
    return reads_choice(to_not2t(cond).value);
  return (is_and2t(cond) || is_or2t(cond)) &&
         (reads_choice(*cond->get_sub_expr(0)) ||
          reads_choice(*cond->get_sub_expr(1)));
}

/// The conjuncts of \p cond in which reads_choice finds no `?:`; nil if none.
static expr2tc without_choices(const expr2tc &cond)
{
  if (is_nil_expr(cond))
    return cond;
  if (!is_and2t(cond))
    return reads_choice(cond) ? expr2tc() : cond;
  const expr2tc a = without_choices(to_and2t(cond).side_1);
  const expr2tc b = without_choices(to_and2t(cond).side_2);
  if (is_nil_expr(a) || is_nil_expr(b))
    return is_nil_expr(a) ? b : a;
  return and2tc(a, b);
}

/// narrow_by_condition for one \p arm of a disjunction or a `?:`, and for
/// \p test, which selects it, nil for a disjunction. A relation in it may use
/// what the arm and the test say of the other side. Only a conjunction says
/// more than the relation, and assuming the rest of a long disjunction in each
/// of its arms would make the scans quadratic. A conjunct of the test that
/// holds a `?:` is not used: both arms read their test, so nested ones would
/// take 2^depth.
static void narrow_by_arm(
  const expr2tc &test,
  const expr2tc &arm,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi,
  relationst relations)
{
  std::optional<simplify_assumptions> selected;
  std::optional<simplify_assumptions> holds;
  std::set<BigInt> excluded;
  const expr2tc given = without_choices(test);
  if (!is_nil_expr(given))
  {
    collect_excluded(given, e, excluded);
    if (relations != relationst::none)
      selected.emplace(given);
    narrow_by_condition(given, e, lo, hi, have_lo, have_hi, relations);
  }
  if (relations != relationst::none && is_and2t(arm))
    holds.emplace(arm);
  narrow_by_condition(arm, e, lo, hi, have_lo, have_hi, relations);
  collect_excluded(arm, e, excluded);
  skip_excluded(excluded, lo, hi, have_lo, have_hi);
}

/// Tighten [\p lo, \p hi] by the range covering two arms, either of which may
/// be the true one; see narrow_by_arm. An arm that is false adds nothing to it.
static void narrow_by_either(
  const expr2tc &given_1,
  const expr2tc &arm_1,
  const expr2tc &given_2,
  const expr2tc &arm_2,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi,
  relationst relations)
{
  if (is_false(arm_1) || is_false(arm_2))
  {
    const bool second = is_false(arm_1);
    narrow_by_arm(
      second ? given_2 : given_1,
      second ? arm_2 : arm_1,
      e,
      lo,
      hi,
      have_lo,
      have_hi,
      relations);
    return;
  }
  // Each arm starts from the range so far, whose ends it may exclude.
  BigInt alo = lo;
  BigInt ahi = hi;
  BigInt blo = lo;
  BigInt bhi = hi;
  bool have_alo = have_lo;
  bool have_ahi = have_hi;
  bool have_blo = have_lo;
  bool have_bhi = have_hi;
  narrow_by_arm(given_1, arm_1, e, alo, ahi, have_alo, have_ahi, relations);
  if (have_alo == have_lo && have_ahi == have_hi && alo == lo && ahi == hi)
    return;
  narrow_by_arm(given_2, arm_2, e, blo, bhi, have_blo, have_bhi, relations);
  if (have_ahi && have_bhi)
    cut_upper(std::max(ahi, bhi), hi, have_hi);
  if (have_alo && have_blo)
    raise_lower(std::min(alo, blo), lo, have_lo);
}

/// Whether \p value is a constant, a cast of a boolean, or a nest of `?:` over
/// them, that never differs from \p k if \p differs, and never equals it
/// otherwise. `c ? 1 : 0` is simplified to such a cast.
static bool no_arm_holds(const expr2tc &value, const expr2tc &k, bool differs)
{
  if (is_if2t(value))
    return no_arm_holds(to_if2t(value).true_value, k, differs) &&
           no_arm_holds(to_if2t(value).false_value, k, differs);
  if (is_typecast2t(value) && is_bool_type(to_typecast2t(value).from))
    return !differs && is_constant_int2t(k) &&
           !to_constant_int2t(k).value.is_zero() &&
           k != from_integer(1, k->type);
  return is_constant_int2t(value) && (value != k) != differs;
}

/// The condition that \p value, an arm of a `?:`, differs from \p k, or that it
/// equals \p k unless \p differs. \p k is zero for a boolean. False for a
/// nested `?:` when no_arm_holds.
static expr2tc
arm_condition(const expr2tc &value, const BigInt &k, bool differs)
{
  // from_integer gives a true signed 1-bit value as -1.
  const expr2tc other =
    k.is_zero() ? gen_zero(value->type) : from_integer(k, value->type);
  if (is_typecast2t(value) && is_bool_type(to_typecast2t(value).from))
  {
    if (!k.is_zero() && other != from_integer(1, value->type))
      return constant_bool2tc(differs);
    return arm_condition(
      to_typecast2t(value).from, 0, k.is_zero() ? differs : !differs);
  }
  if (is_constant_int2t(value))
    return constant_bool2tc((value != other) == differs);
  if (is_if2t(value) && no_arm_holds(value, other, differs))
    return gen_false_expr();
  if (is_bool_type(value))
  {
    if (differs)
      return value;
    // One level only, see narrow_by_condition; narrow_by_arm assumes an `&&`.
    const expr2tc negated = not2tc(value);
    const expr2tc pushed = negated->do_simplify();
    return pushed ? pushed : negated;
  }
  return differs ? notequal2tc(value, other) : equality2tc(value, other);
}

/// Tighten [\p lo, \p hi] by \p cond: a comparison; a conjunction, by both its
/// arms; or a disjunction or a `?:`, by the range covering both. Comparisons
/// with a non-constant count as \p relations says.
static void narrow_by_condition(
  const expr2tc &cond,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi,
  relationst relations)
{
  BigInt compared;
  bool differs;
  const expr2tc *tested = tested_value(cond, compared, differs);
  if (tested && is_typecast2t(*tested))
    narrow_by_condition(
      arm_condition(*tested, compared, differs),
      e,
      lo,
      hi,
      have_lo,
      have_hi,
      relations);
  else if (tested)
    narrow_by_either(
      to_if2t(*tested).cond,
      arm_condition(to_if2t(*tested).true_value, compared, differs),
      not2tc(to_if2t(*tested).cond),
      arm_condition(to_if2t(*tested).false_value, compared, differs),
      e,
      lo,
      hi,
      have_lo,
      have_hi,
      relations);
  if (is_comparison_expr(cond))
  {
    narrow_by_comparison(cond, e, lo, hi, have_lo, have_hi);
    if (relations != relationst::none)
      narrow_by_relation(cond, e, lo, hi, have_lo, have_hi, relations);
  }
  else if (is_not2t(cond))
  {
    // One level only: simplify() would ask for the live conditions again.
    if (const expr2tc pushed = cond->do_simplify())
      narrow_by_condition(pushed, e, lo, hi, have_lo, have_hi, relations);
  }
  else if (is_and2t(cond))
  {
    const and2t &both = to_and2t(cond);
    narrow_by_condition(both.side_1, e, lo, hi, have_lo, have_hi, relations);
    narrow_by_condition(both.side_2, e, lo, hi, have_lo, have_hi, relations);
  }
  else if (is_or2t(cond))
  {
    const or2t &either = to_or2t(cond);
    const expr2tc always;
    narrow_by_either(
      always,
      either.side_1,
      always,
      either.side_2,
      e,
      lo,
      hi,
      have_lo,
      have_hi,
      relations);
  }
}

/// Tighten [\p lo, \p hi] by \p cmp when it orders or equates \p e, or a cast
/// of it, against a constant. \p lo may be negative.
static void narrow_by_comparison(
  const expr2tc &cmp,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi)
{
  const expr2tc &side_1 = *cmp->get_sub_expr(0);
  const expr2tc &side_2 = *cmp->get_sub_expr(1);
  const bool e_left = is_constant_int2t(side_2);
  const expr2tc &k = e_left ? side_2 : side_1;
  bool upper;
  bool non_negative;
  BigInt v;
  if (
    !is_constant_int2t(k) ||
    !comparison_bound(cmp, e_left, to_constant_int2t(k).value, upper, v) ||
    !bounds_operand(e_left ? side_1 : side_2, e, upper, v, non_negative))
    return;
  if (upper)
  {
    cut_upper(v, hi, have_hi);
    if (non_negative)
      raise_lower(0, lo, have_lo);
  }
  if (!upper || is_equality2t(cmp))
    raise_lower(v, lo, have_lo);
}

static bool non_negative_bound(const expr2tc &e, BigInt &lo, BigInt &hi);

static void narrow_by_assumptions(
  const expr2tc &e,
  relationst relations,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi);

/// The largest value v of \p e when \p upper, otherwise the least one. Either
/// may be negative unless non_negative_bound bounds e.
static bool operand_bound(const expr2tc &e, bool upper, BigInt &v)
{
  BigInt lo = 0;
  BigInt hi;
  bool have_lo = !is_symbol2t(e) && non_negative_bound(e, lo, hi);
  bool have_hi = have_lo;
  if (!have_lo)
  {
    lo = 0;
    have_lo = is_unsignedbv_type(e);
    have_hi = have_lo || is_signedbv_type(e);
    if (have_hi)
      hi = power(2, e->type->get_width() - (have_lo ? 0 : 1)) - 1;
    const relationst wanted = upper ? relationst::upper : relationst::lower;
    narrow_by_assumptions(e, wanted, lo, hi, have_lo, have_hi);
  }
  v = upper ? hi : lo;
  return upper ? have_hi : have_lo;
}

/// The bound \p v that `side <= k + strict` gives \p e when \p upper, or that
/// `side >= k + strict` does. False when bounds_operand rejects it, or when
/// \p relations leaves it out; an upper bound on a cast can also show that e is
/// not negative, so a lower one needs it.
static bool related_bound(
  const expr2tc &side,
  const expr2tc &k,
  const expr2tc &e,
  bool upper,
  relationst relations,
  const BigInt &strict,
  BigInt &v,
  bool &non_negative)
{
  if (!bounds_operand(side, e, upper, 0, non_negative))
    return false;
  const relationst other = upper ? relationst::lower : relationst::upper;
  if ((relations == other && !non_negative) || !operand_bound(k, upper, v))
    return false;
  v += strict;
  return bounds_operand(side, e, upper, v, non_negative);
}

/// Tighten [\p lo, \p hi] by \p cmp when it orders or equates \p e, or a cast
/// of it, against a non-constant that operand_bound bounds.
static void narrow_by_relation(
  const expr2tc &cmp,
  const expr2tc &e,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi,
  relationst relations)
{
  for (const bool e_left : {true, false})
  {
    const expr2tc &side = *cmp->get_sub_expr(e_left ? 0 : 1);
    const expr2tc &k = *cmp->get_sub_expr(e_left ? 1 : 0);
    bool upper;
    bool non_negative;
    BigInt strict;
    BigInt v;
    if (
      is_constant_int2t(k) || side->type != k->type ||
      !comparison_bound(cmp, e_left, 0, upper, strict))
      continue;
    if (
      upper &&
      related_bound(side, k, e, true, relations, strict, v, non_negative))
    {
      cut_upper(v, hi, have_hi);
      if (non_negative)
        raise_lower(0, lo, have_lo);
    }
    if (
      (!upper || is_equality2t(cmp)) &&
      related_bound(side, k, e, false, relations, strict, v, non_negative))
      raise_lower(v, lo, have_lo);
  }
}

/// Add to \p excluded each constant that \p cond says \p e, or an integer cast
/// of it, differs from: \p cond is a disequality, a conjunction of them, or a
/// negation or a cast of a condition that amounts to one. No width check: a
/// constant of the cast's type that \p e equals converts to itself.
static void collect_excluded(
  const expr2tc &cond,
  const expr2tc &e,
  std::set<BigInt> &excluded)
{
  if (is_and2t(cond))
  {
    collect_excluded(to_and2t(cond).side_1, e, excluded);
    collect_excluded(to_and2t(cond).side_2, e, excluded);
  }
  BigInt compared;
  bool differs;
  const expr2tc *tested = tested_value(cond, compared, differs);
  if (tested && is_typecast2t(*tested))
    collect_excluded(arm_condition(*tested, compared, differs), e, excluded);
  else if (is_not2t(cond))
  {
    // One level only, see narrow_by_condition.
    if (const expr2tc pushed = cond->do_simplify())
      collect_excluded(pushed, e, excluded);
  }
  if (!is_notequal2t(cond))
    return;
  const notequal2t &ne = to_notequal2t(cond);
  const bool e_left = is_constant_int2t(ne.side_2);
  const expr2tc &k = e_left ? ne.side_2 : ne.side_1;
  const expr2tc &side = e_left ? ne.side_1 : ne.side_2;
  if (!is_constant_int2t(k))
    return;
  if (
    side == e ||
    (is_bv_type(side) && is_typecast2t(side) && to_typecast2t(side).from == e))
    excluded.insert(to_constant_int2t(k).value);
}

/// Tighten [\p lo, \p hi] by the conditions the simplifier may assume about the
/// symbol \p e. A bound \p relations leaves out may be looser than it could be.
static void narrow_by_assumptions(
  const expr2tc &e,
  relationst relations,
  BigInt &lo,
  BigInt &hi,
  bool &have_lo,
  bool &have_hi)
{
  // The symbols whose relations the query in progress is following, so that
  // `i < n && n < i` ends, and all it has followed. One is followed again once
  // done, since another arm may say more of it. The limits bound the scans of
  // the conditions, exponential in a chain of such symbols otherwise, and the
  // recursion; repeats have their own, so that they do not use up the first.
  static thread_local std::vector<expr2tc> following;
  static thread_local std::vector<expr2tc> followed;
  static thread_local size_t repeats;
  constexpr size_t limit = 8;
  if (following.empty())
  {
    followed.clear();
    repeats = 0;
  }
  const auto in = [&e](const std::vector<expr2tc> &symbols) {
    return std::find(symbols.begin(), symbols.end(), e) != symbols.end();
  };
  const bool repeat = in(followed);
  const bool follow =
    !in(following) && (repeat ? repeats : followed.size()) < limit;
  if (!follow)
    relations = relationst::none;
  else
  {
    following.push_back(e);
    if (repeat)
      ++repeats;
    else
      followed.push_back(e);
  }
  std::set<BigInt> excluded;
  simplify_assumptions::for_each([&](const expr2tc &cond) {
    narrow_by_condition(cond, e, lo, hi, have_lo, have_hi, relations);
    collect_excluded(cond, e, excluded);
  });
  skip_excluded(excluded, lo, hi, have_lo, have_hi);
  if (follow)
    following.pop_back();
}

static bool
operator_bound(const expr2tc &e, const BigInt &max, BigInt &lo, BigInt &hi);

/// Bounds on \p e from its type, whose largest value is \p max, its operator,
/// or that of the value it copies when a symbol, and the conditions the
/// simplifier may assume. A condition on a computed copy names the computation,
/// so one is looked up as well.
static bool
assumed_bound(const expr2tc &e, const BigInt &max, BigInt &lo, BigInt &hi)
{
  bool have_lo = is_unsignedbv_type(e);
  bool have_hi = true;
  lo = 0;
  hi = max;
  expr2tc key = e;
  if (is_symbol2t(e))
    simplify_assumptions::canonicalise(key);
  BigInt vlo;
  BigInt vhi;
  if (!is_symbol2t(key) && operator_bound(key, max, vlo, vhi))
  {
    lo = std::move(vlo);
    hi = std::move(vhi);
    have_lo = have_hi = true;
  }
  narrow_by_assumptions(key, relationst::both, lo, hi, have_lo, have_hi);
  return have_lo && have_hi && lo >= 0 && lo <= hi && hi <= max;
}

/// Bounds on `c ? a : b`: those of \p a, under \p c, and of \p b, joined.
static bool selected_bound(const if2t &sel, BigInt &lo, BigInt &hi)
{
  BigInt alo;
  BigInt ahi;
  BigInt blo;
  BigInt bhi;
  bool taken;
  {
    const simplify_assumptions holds(sel.cond);
    taken = non_negative_bound(sel.true_value, alo, ahi);
  }
  if (!taken || !non_negative_bound(sel.false_value, blo, bhi))
    return false;
  lo = alo < blo ? alo : blo;
  hi = ahi > bhi ? ahi : bhi;
  return true;
}

/// Bounds on 2^k for a shift count \p k below \p width.
static bool
shift_scale_bound(const expr2tc &k, unsigned width, BigInt &lo, BigInt &hi)
{
  if (!non_negative_bound(k, lo, hi) || hi >= width)
    return false;
  lo = power(2, lo.to_uint64());
  hi = power(2, hi.to_uint64());
  return true;
}

/// non_negative_bound of `x << k`, as x * 2^k.
static bool
shl_bound(const shl2t &shl, const BigInt &max, BigInt &lo, BigInt &hi)
{
  BigInt least;
  BigInt greatest;
  if (
    !shift_scale_bound(shl.side_2, shl.type->get_width(), least, greatest) ||
    !non_negative_bound(shl.side_1, lo, hi))
    return false;
  lo *= least;
  hi *= greatest;
  return hi <= max;
}

/// non_negative_bound of `x - y`, when no value of x is below one of y.
static bool sub_bound(const sub2t &sub, BigInt &lo, BigInt &hi)
{
  BigInt ylo;
  BigInt yhi;
  if (
    !non_negative_bound(sub.side_1, lo, hi) ||
    !non_negative_bound(sub.side_2, ylo, yhi) || lo < yhi)
    return false;
  lo -= yhi;
  hi -= ylo;
  return true;
}

/// non_negative_bound of `x / c` for c > 0, and of `x >> c`, which is
/// `x / 2^c` once x is known not to be negative.
static bool quotient_bound(
  const expr2tc &x,
  const expr2tc &c,
  bool shift,
  BigInt &lo,
  BigInt &hi)
{
  BigInt least;
  BigInt greatest;
  if (
    !non_negative_bound(x, lo, hi) ||
    !(shift ? shift_scale_bound(c, x->type->get_width(), least, greatest)
            : non_negative_bound(c, least, greatest)) ||
    least <= 0)
    return false;
  lo /= greatest;
  hi /= least;
  return true;
}

/// non_negative_bound of `x % y`, below y and at most x. A zero y gives
/// neither: the remainder is then x in a bit-vector and arbitrary in an integer
/// encoding.
static bool remainder_bound(const modulus2t &mod, BigInt &lo, BigInt &hi)
{
  BigInt ylo;
  BigInt yhi;
  if (!non_negative_bound(mod.side_2, ylo, yhi) || ylo.is_zero())
    return false;
  const bool have_x = non_negative_bound(mod.side_1, lo, hi);
  // A signed dividend may be negative, and so may its remainder.
  if (!have_x && !is_unsignedbv_type(mod.type))
    return false;
  hi = have_x ? std::min(hi, yhi - 1) : yhi - 1;
  lo = 0;
  return true;
}

/// non_negative_bound of `a & b`: the smaller of the operands' upper bounds.
static bool bitand_bound(const bitand2t &band, BigInt &lo, BigInt &hi)
{
  BigInt other;
  const bool left = non_negative_bound(band.side_1, lo, hi);
  const bool right = non_negative_bound(band.side_2, lo, other);
  if (right && (!left || other < hi))
    hi = std::move(other);
  lo = 0;
  return left || right;
}

/// non_negative_bound of `x | y`, or of `x ^ y` when not \p is_or: neither sets
/// a bit above the highest its operands can have, nor exceeds their sum.
static bool bitor_bound(
  const expr2tc &x,
  const expr2tc &y,
  bool is_or,
  BigInt &lo,
  BigInt &hi)
{
  BigInt ylo;
  BigInt yhi;
  if (!non_negative_bound(x, lo, hi) || !non_negative_bound(y, ylo, yhi))
    return false;
  lo = is_or ? std::max(lo, ylo) : BigInt(0);
  BigInt above = 1;
  while (above <= hi || above <= yhi)
    above *= 2;
  hi = std::min(hi + yhi, above - 1);
  return true;
}

/// non_negative_bound of \p e from its operator and the bounds of its operands.
static bool
operator_bound(const expr2tc &e, const BigInt &max, BigInt &lo, BigInt &hi)
{
  BigInt alo;
  BigInt ahi;
  BigInt blo;
  BigInt bhi;
  switch (e->expr_id)
  {
  case expr2t::constant_int_id:
    lo = hi = to_constant_int2t(e).value;
    return hi >= 0 && hi <= max;
  case expr2t::typecast_id:
    return non_negative_bound(to_typecast2t(e).from, lo, hi) && hi <= max;
  case expr2t::modulus_id:
    return remainder_bound(to_modulus2t(e), lo, hi);
  case expr2t::bitand_id:
    return bitand_bound(to_bitand2t(e), lo, hi);
  case expr2t::div_id:
    return quotient_bound(
      to_div2t(e).side_1, to_div2t(e).side_2, false, lo, hi);
  case expr2t::lshr_id:
    return quotient_bound(
      to_lshr2t(e).side_1, to_lshr2t(e).side_2, true, lo, hi);
  case expr2t::ashr_id:
    // An unsigned operand with its top bit set would be sign-extended.
    return is_signedbv_type(e) &&
           quotient_bound(
             to_ashr2t(e).side_1, to_ashr2t(e).side_2, true, lo, hi);
  case expr2t::bitor_id:
    return bitor_bound(
      to_bitor2t(e).side_1, to_bitor2t(e).side_2, true, lo, hi);
  case expr2t::bitxor_id:
    return bitor_bound(
      to_bitxor2t(e).side_1, to_bitxor2t(e).side_2, false, lo, hi);
  case expr2t::if_id:
    return selected_bound(to_if2t(e), lo, hi);
  case expr2t::shl_id:
    return shl_bound(to_shl2t(e), max, lo, hi);
  case expr2t::sub_id:
    return sub_bound(to_sub2t(e), lo, hi);
  case expr2t::add_id:
    if (
      !non_negative_bound(to_add2t(e).side_1, alo, ahi) ||
      !non_negative_bound(to_add2t(e).side_2, blo, bhi))
      return false;
    lo = alo + blo;
    hi = ahi + bhi;
    return hi <= max;
  case expr2t::mul_id:
    if (
      !non_negative_bound(to_mul2t(e).side_1, alo, ahi) ||
      !non_negative_bound(to_mul2t(e).side_2, blo, bhi))
      return false;
    lo = alo * blo;
    hi = ahi * bhi;
    return hi <= max;
  default:
    return false;
  }
}

/// Bounds [\p lo, \p hi] on the bit-vector \p e, which is then known to lie
/// in them: built from non-negative constants, booleans, symbols the
/// simplify_assumptions or an unsigned type bound, `&` by a constant, `?:` of
/// two so bounded values (the true one under its condition), and `+`, `-`, `*`,
/// `/`, `%`, `<<`, `>>`, `|`, `^` and casts of operands so bounded. False when
/// no such bounds are known.
static bool non_negative_bound(const expr2tc &e, BigInt &lo, BigInt &hi)
{
  lo = 0;
  hi = 1;
  if (!is_unsignedbv_type(e) && !is_signedbv_type(e))
    return is_bool_type(e);
  const unsigned width = e->type->get_width();
  const BigInt max = power(2, is_unsignedbv_type(e) ? width : width - 1) - 1;
  if (is_constant_int2t(e) || is_typecast2t(e))
    return operator_bound(e, max, lo, hi);
  return assumed_bound(e, max, lo, hi);
}

/// The byte position, inside the object \p size bytes long, of the address
/// \p offset bytes into it moved up by \p plus and down by \p minus: a
/// constant, or nil when the result may fall outside. Unless both are constant,
/// both must be bounded.
static expr2tc position_in_object(
  const BigInt &offset,
  const expr2tc &plus,
  const expr2tc &minus,
  const BigInt &size)
{
  if (!is_constant_int2t(plus) || !is_constant_int2t(minus))
  {
    BigInt plo;
    BigInt phi;
    BigInt mlo;
    BigInt mhi;
    if (
      !non_negative_bound(plus, plo, phi) ||
      !non_negative_bound(minus, mlo, mhi) || offset + plo < mhi ||
      offset + phi - mlo >= size)
      return expr2tc();
    const type2tc type = ptraddr_type2();
    return sub2tc(
      type,
      add2tc(type, constant_int2tc(type, offset), typecast2tc(type, plus)),
      typecast2tc(type, minus));
  }
  const BigInt modulus = power(2, config.ansi_c.pointer_width());
  BigInt at =
    (offset + to_constant_int2t(plus).value - to_constant_int2t(minus).value) %
    modulus;
  if (at < 0)
    at += modulus;
  if (at >= size)
    return expr2tc();
  return constant_int2tc(ptraddr_type2(), at);
}

/// (T *)((uintptr_t)&x + plus - minus), for constant terms or terms bounded by
/// non_negative_bound, as (T *)((char *)&x + o) when the address lands at byte
/// o inside x, so the object-by-address chain of convert_typecast_to_ptr is not
/// built (plan §16, Q6). Outside x, one past its end included, the integer may
/// name another object in some layout, which only the chain models, so that
/// stays.
static expr2tc fold_cast_of_address_offset(
  const type2tc &type,
  const typecast2t &addr,
  const expr2tc &plus,
  const expr2tc &minus)
{
  const unsigned width = config.ansi_c.pointer_width();
  if (!is_pointer_type(addr.from) || addr.type->get_width() != width)
    return expr2tc();

  try
  {
    expr2tc root;
    BigInt offset;
    if (
      !address_root_and_offset(addr.from, root, offset) || !is_symbol2t(root) ||
      is_code_type(root))
      return expr2tc();
    const expr2tc at = position_in_object(
      offset,
      plus,
      minus,
      type_byte_size(root->type, migrate_namespace_lookup));
    if (is_nil_expr(at))
      return expr2tc();
    const type2tc bytes = pointer_type2tc(get_uint8_type());
    return typecast2tc(
      type,
      add2tc(bytes, typecast2tc(bytes, address_of2tc(root->type, root)), at));
  }
  catch (const array_type2t::array_size_excp &)
  {
    return expr2tc();
  }
}

/// \p sum as \p addr + \p plus - \p minus, with \p addr the integer of an
/// address and the rest the other terms of the nested sums around it, 0 where
/// there are none. False for a sum of pointer type, whose terms count elements
/// and not bytes.
static bool split_address_sum(
  const expr2tc &sum,
  expr2tc &addr,
  expr2tc &plus,
  expr2tc &minus)
{
  if (!is_bv_type(sum))
    return false;
  const auto is_address = [](const expr2tc &e) {
    return is_typecast2t(e) && is_pointer_type(to_typecast2t(e).from);
  };
  addr = sum;
  plus = minus = gen_zero(sum->type);
  // The difference of two pointers counts elements, so stop at one.
  while (is_add2t(addr) ||
         (is_sub2t(addr) && is_bv_type(to_sub2t(addr).side_1)))
  {
    if (is_sub2t(addr))
    {
      minus = add2tc(sum->type, to_sub2t(addr).side_2, minus);
      addr = expr2tc(to_sub2t(addr).side_1);
      continue;
    }
    const expr2tc l = to_add2t(addr).side_1;
    const expr2tc r = to_add2t(addr).side_2;
    // Follow one operand only: walking both is exponential on a shared sum.
    const bool l_is_sum = is_add2t(l) || (is_sub2t(l) && !is_add2t(r));
    const bool k_on_right = is_address(l) || (l_is_sum && !is_address(r));
    plus = add2tc(sum->type, k_on_right ? r : l, plus);
    addr = k_on_right ? l : r;
  }
  // Without this, nested sums that hold no address are simplified anew at every
  // level, which is exponential.
  if (!is_address(addr))
    return false;
  simplify(plus);
  simplify(minus);
  return true;
}

/// (T *)(a + k) or (T *)(a - k) for a pointer-width integer a: folded when a
/// is the integer of an address, or a choice of such integers, which the
/// offset is pushed into.
static expr2tc fold_cast_of_offset(const type2tc &type, const expr2tc &simp)
{
  const bool add = is_add2t(simp);
  const expr2tc &l = add ? to_add2t(simp).side_1 : to_sub2t(simp).side_1;
  const expr2tc &r = add ? to_add2t(simp).side_2 : to_sub2t(simp).side_2;
  if (
    config.ansi_c.cheri ||
    simp->type->get_width() != config.ansi_c.pointer_width())
    return expr2tc();
  expr2tc addr;
  expr2tc plus;
  expr2tc minus;
  if (split_address_sum(simp, addr, plus, minus))
  {
    if (
      expr2tc folded =
        fold_cast_of_address_offset(type, to_typecast2t(addr), plus, minus))
      return folded;
  }
  // Only a sum may carry the choice on its right.
  const bool k_on_right = !add || is_if2t(l);
  const expr2tc &a = k_on_right ? l : r;
  const expr2tc &k = k_on_right ? r : l;
  if (!is_if2t(a))
    return expr2tc();
  const if2t &ite = to_if2t(a);
  const auto offset = [&](const expr2tc &arm) -> expr2tc {
    if (add)
      return add2tc(simp->type, arm, k);
    return sub2tc(simp->type, arm, k);
  };
  const expr2tc choice = if2tc(
    simp->type, ite.cond, offset(ite.true_value), offset(ite.false_value));
  return fold_typecast_into_if(type, to_if2t(choice));
}

/// Whether the address-space model puts the base of \p root on a multiple of
/// \p align (smt_solver_baset::init_pointer_obj).
static bool base_is_aligned(const expr2tc &root, const BigInt &align)
{
  const symbolt *sym =
    migrate_namespace_lookup->lookup(to_symbol2t(root).thename);
  try
  {
    return sym && object_base_alignment(
                    *sym,
                    type_byte_size_expr(root->type, migrate_namespace_lookup),
                    *migrate_namespace_lookup) >= align;
  }
  catch (const array_type2t::array_size_excp &)
  {
    return false; // an object of incomplete type
  }
}

/// \p sum as the address of the object \p root plus \p pos bytes, modulo the
/// address space.
static bool
split_object_address(const expr2tc &sum, expr2tc &root, expr2tc &pos)
{
  expr2tc addr;
  expr2tc plus;
  expr2tc minus;
  BigInt offset;
  if (
    config.ansi_c.cheri || config.options.get_bool_option("int-encoding") ||
    sum->type->get_width() != config.ansi_c.pointer_width() ||
    !split_address_sum(sum, addr, plus, minus))
    return false;

  try
  {
    if (
      !address_root_and_offset(to_typecast2t(addr).from, root, offset) ||
      !is_symbol2t(root) || is_code_type(root))
      return false;
  }
  catch (const array_type2t::array_size_excp &)
  {
    return false;
  }

  const type2tc &type = sum->type;
  pos = sub2tc(type, add2tc(type, constant_int2tc(type, offset), plus), minus);
  simplify(pos);
  return true;
}

/// `a & m` for the integer a of an address k bytes into an object whose base is
/// a multiple of A: k & m when m is below A, and the base plus k & m when m is
/// -A. C code and Rust's align_offset align a pointer with these, and a loop up
/// to the aligned address has no constant bound without them.
static expr2tc
fold_mask_of_address(const type2tc &type, const expr2tc &a, const expr2tc &mask)
{
  expr2tc root;
  expr2tc pos;
  if (!is_constant_int2t(mask) || !split_object_address(a, root, pos))
    return expr2tc();
  const BigInt modulus = BigInt::power2(type->get_width());
  BigInt m = to_constant_int2t(mask).value;
  if (m.is_negative())
    m += modulus;

  const expr2tc masked = bitand2tc(type, pos, mask);
  if (base_is_aligned(root, m + 1))
    return masked;
  if (!is_power_of_two(modulus - m) || !base_is_aligned(root, modulus - m))
    return expr2tc();
  return add2tc(
    type, typecast2tc(type, address_of2tc(root->type, root)), masked);
}

/// `a % A` for the unsigned integer a of an address, as `a & (A - 1)`.
static expr2tc fold_remainder_of_address(const modulus2t &mod)
{
  if (
    !is_unsignedbv_type(mod.type) || !is_constant_int2t(mod.side_2) ||
    !is_power_of_two(to_constant_int2t(mod.side_2).value))
    return expr2tc();
  return fold_mask_of_address(
    mod.type,
    mod.side_1,
    constant_int2tc(mod.type, to_constant_int2t(mod.side_2).value - 1));
}

static expr2tc
fold_cast_of_cast_or_choice(const type2tc &type, const expr2tc &simp)
{
  if (is_typecast2t(simp))
    return fold_nested_typecast(type, to_typecast2t(simp));
  if (is_pointer_type(type) && is_if2t(simp) && is_bv_type(simp))
    return fold_typecast_into_if(type, to_if2t(simp));
  if (is_pointer_type(type) && (is_add2t(simp) || is_sub2t(simp)))
    return fold_cast_of_offset(type, simp);
  return expr2tc();
}

expr2tc typecast2t::do_simplify() const
{
  // Follow approach of old irep, i.e., copy it
  if (type == from->type)
  {
    // Typecast to same type means this can be eliminated entirely
    return from;
  }

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so `from` is already simplified.
  const expr2tc &simp = from;

  // Casting the address of a declared object to bool is true. Without this a
  // `p ? a : b` guard on such an address stays symbolic, so the value it
  // selects is not propagated as a constant and any loop bounded by it unwinds
  // to --unwind rather than its real trip count
  // (docs/roadmap/symex-dead-work-cost-plan.md W4).
  if (is_bool_type(type) && address_of_is_provably_non_null(simp))
    return gen_true_expr();

  if (is_constant_expr(simp))
  {
    if (auto folded = fold_constant_typecast(type, simp, rounding_mode))
      return *folded;
  }
  else if (is_bool_type(type))
  {
    // Bool type -> turn into inequality with zero. Building notequal directly
    // avoids constructing an intermediate `not(equality(...))` that the not2t
    // simplifier would immediately collapse.
    expr2tc zero2 = gen_zero(simp->type);
    return notequal2tc(simp, zero2);
  }
  else if (expr2tc folded = fold_pointer_to_integer(type, simp))
    return folded;
  else if (is_pointer_type(type) && is_pointer_type(simp))
    return simplify_pointer_to_pointer(type, simp);
  else if (is_pointer_type(type) && (is_index2t(simp) || is_member2t(simp)))
  {
    if (expr2tc folded = address_table_read_as_pointers(type, simp))
      return folded;
  }
  else
    return fold_cast_of_cast_or_choice(type, simp);

  return expr2tc();
}

expr2tc nearbyint2t::do_simplify() const
{
  if (!is_number_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so `from` is already simplified.

  // nearbyint(nearbyint(x)) -> nearbyint(x). Rounding to integral is
  // idempotent: the inner result is already integral, so the outer round
  // returns the same value regardless of rounding mode.
  if (is_nearbyint2t(from))
    return typecast_check_return(type, from);

  if (!is_constant_floatbv2t(from))
    return expr2tc();

  // NaN, zeros and infinities are unaffected by rounding in every mode.
  ieee_floatt n = to_constant_floatbv2t(from).value;
  if (n.is_NaN() || n.is_zero() || n.is_infinity())
    return typecast_check_return(type, from);

  if (!is_constant_int2t(rounding_mode))
    return expr2tc();
  const BigInt &mode = to_constant_int2t(rounding_mode).value;
  if (mode < ieee_floatt::ROUND_TO_EVEN || mode > ieee_floatt::ROUND_TO_ZERO)
    return expr2tc();
  n.rounding_mode = static_cast<ieee_floatt::rounding_modet>(mode.to_int64());
  return typecast_check_return(
    type, constant_floatbv2tc(n.round_to_integral()));
}

/// Linearise the constant-indexed rows enclosing @p idx: for `&a[c1]..[cn][e]`
/// return the same chain with every enclosing index zeroed, and set @p offset
/// to `c1*s1 + .. + cn*sn` counted in elements of the innermost type. Nil when
/// there is no enclosing index, when one is not constant, or when a dimension
/// has no constant size — the caller then keeps the single-level form.
///
/// This is what lets a pointer walking `a` as flat memory meet a bound spelled
/// `&a[1][2]`: both sides reduce to an offset off `&a[0][0]` (#6778).
static expr2tc linearise_enclosing_indices(const index2t &idx, BigInt &offset)
{
  // The cursor stays a pointer into the chain `idx` owns: the non-const
  // to_index2t overload goes through get(), whose detach() clones every shared
  // node it walks past.
  std::vector<type2tc> row_types;
  BigInt linear = 0;
  BigInt stride = 1;

  const expr2tc *base = &idx.source_value;
  while (is_index2t(*base))
  {
    const index2t &row = to_index2t(*base);
    if (!is_constant_int2t(row.index) || !is_array_type(row.type))
      return expr2tc();

    const expr2tc &dim = to_array_type(row.type).array_size;
    if (is_nil_expr(dim) || !is_constant_int2t(dim))
      return expr2tc();

    stride *= to_constant_int2t(dim).value;
    linear += to_constant_int2t(row.index).value * stride;
    row_types.push_back(row.type);
    base = &row.source_value;
  }

  if (row_types.empty())
    return expr2tc();

  expr2tc zero = constant_int2tc(index_type2(), BigInt(0));
  expr2tc rebuilt = *base;
  for (auto row = row_types.rbegin(); row != row_types.rend(); ++row)
    rebuilt = index2tc(*row, rebuilt, zero);

  offset = std::move(linear);
  return rebuilt;
}

expr2tc address_of2t::do_simplify() const
{
  // NB: address_of never has its operands simplified below its feet for
  // sanity's sake — expr2t::simplify returns nil immediately for address_of_id
  // (see line ~29). This do_simplify is invoked through try_simplification by
  // other simplifiers, so we can't assume `ptr_obj` is already simplified.

  // &(*p) -> p. The C standard guarantees this round-trip (no actual access
  // happens), and dereference2t's result type is the pointee type, so the
  // outer address_of yields back the original pointer's type. Only fire when
  // the types actually match — frontends may insert typecasts that break the
  // structural identity.
  if (is_dereference2t(ptr_obj))
  {
    const expr2tc &p = to_dereference2t(ptr_obj).value;
    if (p->type == type)
      return p;
  }

  // Only attempt to simplify indexes. Whatever we're taking the address of,
  // we can't simplify away the symbol.
  if (is_index2t(ptr_obj))
  {
    const index2t &idx = to_index2t(ptr_obj);
    const pointer_type2t &ptr_type = to_pointer_type(type);

    BigInt extra = 0;
    expr2tc zeroed = linearise_enclosing_indices(idx, extra);
    const bool outer_is_zero = is_constant_int2t(idx.index) &&
                               to_constant_int2t(idx.index).value.is_zero();

    // Don't simplify &a[0]: with no enclosing row to linearise there is no
    // offset to spell. This is also the fixpoint condition -- the rewrite below
    // emits an all-zero index chain, which re-enters here and must stop.
    if (outer_is_zero && extra.is_zero())
      return expr2tc();

    expr2tc zero = constant_int2tc(index_type2(), BigInt(0));
    expr2tc src = is_nil_expr(zeroed) ? idx.source_value : zeroed;
    expr2tc base =
      address_of2tc(ptr_type.subtype, index2tc(idx.type, src, zero));
    if (!extra.is_zero())
      base = add2tc(type, base, from_integer(extra, index_type2()));

    return outer_is_zero ? base
                         : add2tc(type, base, try_simplification(idx.index));
  }

  return expr2tc();
}

/// Fold a relation between two constants. The constant kind and the comparison
/// itself are per-domain, so this dispatches on the operand type; C compares
/// two booleans only after widening them to int, but a Java goto binary
/// compares them directly. Split out of simplify_relations, whose own decision
/// count is already over the complexity gate's threshold.
template <template <typename> class TFunctor>
static expr2tc simplify_constant_relation(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  // Scalar arms (bv/fixedbv/floatbv/bool) fold by reference through the shared
  // seam. An optional carrying a value -- even a nil one -- means a scalar arm
  // matched, so the pointer arm below stays an `else` of that match: a matched
  // arm that declined must not fall through to it.
  if (auto folded = dispatch_binary_fold<TFunctor, by_ref>(side_1, side_2))
    return typecast_check_return(type, *folded);

  expr2tc simpl_res;
  if (is_pointer_type(side_1) || is_pointer_type(side_2))
  {
    std::function<bool(const expr2tc &)> is_constant =
      [&](const expr2tc &t) -> bool {
      if (is_pointer_type(t) && is_symbol2t(t))
      {
        symbol2t s = to_symbol2t(t);
        if (s.thename == "NULL")
          return true;
      }
      return false;
    };

    std::function<int(expr2tc &)> get_value = [](expr2tc &) -> int {
      return 0xbadbeef;
    };

    simpl_res = TFunctor<int>::simplify(side_1, side_2, is_constant, get_value);
  }
  else
    return expr2tc();

  return typecast_check_return(type, simpl_res);
}

/// Sum a chain's subscripts, each scaled into @p pointee-sized units; nil when
/// a step is not a whole number of them or cannot be measured at all.
///
/// Members contribute nothing: the rebuilt base keeps the member path as it
/// is, so their offset is already in there. Counting it here too only shows up
/// once the struct has padding before the member
/// (`struct { char c; int v[3]; } s[2]`).
static expr2tc subscript_offset_in_units(
  const std::vector<const expr2tc *> &chain,
  const type2tc &pointee,
  const type2tc &offset_t)
{
  try
  {
    const BigInt unit = type_byte_size(pointee, migrate_namespace_lookup);
    if (unit == 0)
      return expr2tc();

    expr2tc offset = constant_int2tc(offset_t, BigInt(0));
    for (const expr2tc *step : chain)
    {
      if (is_member2t(*step))
        continue;

      const index2t &idx = to_index2t(*step);
      const BigInt size = type_byte_size(idx.type, migrate_namespace_lookup);
      if (size % unit != 0)
        return expr2tc();

      expr2tc sub = idx.index;
      if (sub->type != offset_t)
        sub = typecast2tc(offset_t, sub);
      const BigInt scale = size / unit;
      if (scale != 1)
        sub = mul2tc(offset_t, sub, constant_int2tc(offset_t, scale));
      offset = add2tc(offset_t, offset, sub);
    }
    return offset;
  }
  catch (const array_type2t::array_size_excp &)
  {
    return expr2tc();
  }
}

/// Flatten `&a[i][j]` to `&a[0][0] + (i * N + j)`, and `&s[i].v[j]` likewise,
/// with the offset counted in the pointer's own pointee type.
///
/// address_of2t::do_simplify rewrites only the innermost subscript, so two
/// addresses that differ in an outer one keep different bases and the
/// cancellation below cannot reach them: a flat walk from `&a[0][0]` to
/// `&a[1][2]` never exits. Zeroing every subscript gives them a base to share;
/// members are kept as they are and contribute their own constant offset, so
/// an array of structs walked as flat memory is the same rewrite rather than a
/// second one. Only the comparison's operands are rewritten, so no dereference
/// is built from the flattened form (#6778).
///
/// A subscript contributes `subscript * (sizeof(element) / unit)`, which keeps
/// a symbolic subscript symbolic.
static expr2tc flatten_nested_index_address(const address_of2t &ao)
{
  const type2tc &pointee = to_pointer_type(ao.type).subtype;
  if (is_empty_type(pointee))
    return expr2tc();

  std::vector<const expr2tc *> chain;
  const expr2tc *root = &ao.ptr_obj;
  while (is_index2t(*root) || is_member2t(*root))
  {
    chain.push_back(root);
    root = is_index2t(*root) ? &to_index2t(*root).source_value
                             : &to_member2t(*root).source_value;
  }

  // A single subscript is address_of2t::do_simplify's own case; leave it there
  // so this only ever widens what already folded.
  if (chain.size() < 2)
    return expr2tc();

  const type2tc &offset_t = index_type2();
  expr2tc offset = subscript_offset_in_units(chain, pointee, offset_t);
  if (is_nil_expr(offset))
    return expr2tc();

  expr2tc base = *root;
  for (size_t i = chain.size(); i-- > 0;)
  {
    const expr2tc &step = *chain[i];
    base = is_index2t(step)
             ? index2tc(step->type, base, constant_int2tc(offset_t, BigInt(0)))
             : member2tc(step->type, base, to_member2t(step).member);
  }

  expr2tc flat =
    add2tc(ao.type, address_of2tc(pointee, base), try_simplification(offset));
  expr2tc simplified = flat->simplify();
  return is_nil_expr(simplified) ? flat : simplified;
}

/// `(char *)&root.m[i]`, or a byte member's own `&root.c`, as
/// `(char *)&root + byte offset`: a byte-wise walk
/// and its bound then share one base whichever member or element each end
/// names, as the relation folds below need. Nil unless the pointee is a byte,
/// the chain is rooted at a symbol, and its offset is constant.
/// The named object a member/index chain @p obj lives in, or nil when the
/// chain passes anything else: a dereference would root it at the pointer
/// variable instead of the pointee.
static const expr2tc *byte_view_root(const expr2tc &obj)
{
  const expr2tc *root = &obj;
  while (is_member2t(*root) || is_index2t(*root))
    root = is_index2t(*root) ? &to_index2t(*root).source_value
                             : &to_member2t(*root).source_value;
  return is_symbol2t(*root) ? root : nullptr;
}

/// One anchor for every byte view of @p root, so both ends compare equal: a
/// cast the frontend wrote and one built here need not. An array is anchored
/// at its first element, since a pointer to the whole array can have a width
/// get_width() rejects (alloca_ptrdiff_max); a byte array is left to the index
/// path, where the cast would be a no-op. Nil for any other root.
static expr2tc byte_view_anchor(const expr2tc &root, const type2tc &to)
{
  const type2tc &t = root->type;
  if (is_struct_type(t) || is_union_type(t))
    return typecast2tc(to, address_of2tc(t, root));
  if (!is_array_type(t) || is_byte_type(to_array_type(t).subtype))
    return expr2tc();
  const type2tc &elem = to_array_type(t).subtype;
  return typecast2tc(
    to,
    address_of2tc(
      elem, index2tc(elem, root, constant_int2tc(index_type2(), BigInt(0)))));
}

static expr2tc byte_address_on_root(const expr2tc &e)
{
  if (
    !is_pointer_type(e->type) ||
    !is_byte_type(to_pointer_type(e->type).subtype))
    return expr2tc();
  const expr2tc &from = is_typecast2t(e) ? to_typecast2t(e).from : e;
  if (!is_address_of2t(from))
    return expr2tc();
  const expr2tc &obj = to_address_of2t(from).ptr_obj;
  const expr2tc *root = byte_view_root(obj);
  if (!root)
    return expr2tc();
  const expr2tc anchor = byte_view_anchor(*root, e->type);
  // The anchor of an array of byte arrays is its first row's address, a byte
  // view of that row: rewriting it again to anchor + 0 never terminates.
  if (is_nil_expr(anchor) || e == anchor)
    return expr2tc();
  if (root == &obj)
    return is_typecast2t(e) ? anchor : expr2tc();

  expr2tc offset = compute_pointer_offset(obj);
  if (expr2tc folded = offset->simplify(); !is_nil_expr(folded))
    offset = folded;
  if (!is_constant_int2t(offset))
    return expr2tc();
  return add2tc(e->type, anchor, offset);
}

/// Reach the address_of under pointer arithmetic: an induction variable
/// started at `&a[1][0]` arrives here as `&a[1][0] + k` and has to be put on
/// the same base as the bound it is compared against. Nil when nothing nested
/// was found, so the single-subscript path below stays as it was.
static expr2tc flatten_addressof_under_add(const expr2tc &e)
{
  if (expr2tc byte = byte_address_on_root(e); !is_nil_expr(byte))
    return byte;

  if (is_address_of2t(e))
  {
    const address_of2t &ao = to_address_of2t(e);
    if (expr2tc flat = flatten_nested_index_address(ao); !is_nil_expr(flat))
      return flat;

    // A single subscript is address_of2t::do_simplify's case, and the
    // top-level operand already gets it; an address under pointer arithmetic
    // did not, so `&a[4] + k` kept a base its bare `&a[0]` bound could never
    // meet and a 1-D descending walk never exited (#6779).
    return is_index2t(ao.ptr_obj) ? ao.do_simplify() : expr2tc();
  }

  if (!is_add2t(e))
    return expr2tc();

  const add2t &a = to_add2t(e);
  expr2tc f1 = flatten_addressof_under_add(a.side_1);
  expr2tc f2 = flatten_addressof_under_add(a.side_2);
  if (is_nil_expr(f1) && is_nil_expr(f2))
    return expr2tc();

  expr2tc rebuilt = add2tc(
    e->type, is_nil_expr(f1) ? a.side_1 : f1, is_nil_expr(f2) ? a.side_2 : f2);
  expr2tc simplified = rebuilt->simplify();
  return is_nil_expr(simplified) ? rebuilt : simplified;
}

static expr2tc normalize_addressof_index(const expr2tc &e)
{
  if (expr2tc flat = flatten_addressof_under_add(e); !is_nil_expr(flat))
    return flat;

  if (!is_address_of2t(e) || !is_index2t(to_address_of2t(e).ptr_obj))
    return e;

  expr2tc folded = to_address_of2t(e).do_simplify();
  return is_nil_expr(folded) ? e : folded;
}

/// Put both operands of a pointer comparison into `&base[0] + c` form, and
/// return the rebuilt comparison when either changed. @p rebuild re-emits the
/// node so the common-addend cancellation in the caller can decide it.
template <typename Rebuild>
static expr2tc normalize_addressof_operands(
  const expr2tc &a,
  const expr2tc &b,
  Rebuild rebuild)
{
  expr2tc na = normalize_addressof_index(a);
  expr2tc nb = normalize_addressof_index(b);
  if (na == a && nb == b)
    return expr2tc();

  expr2tc rebuilt = rebuild(na, nb);
  expr2tc simplified = rebuilt->simplify();
  return is_nil_expr(simplified) ? rebuilt : simplified;
}

/// A bare byte base is `base + 0`: `(char *)&o < (char *)&o + 12` is
/// `0 < 12`. Bytes only, since with a zero-sized pointee `p` and `p + 1` are
/// one address. @p base_first says which side of the relation @p base was.
template <typename constructor>
static expr2tc compare_with_bare_base(
  const type2tc &type,
  const expr2tc &base,
  const expr2tc &sum,
  bool base_first)
{
  if (
    !is_byte_type(to_pointer_type(base->type).subtype) || !is_add2t(sum) ||
    to_add2t(sum).side_1 != base || !is_constant(to_add2t(sum).side_2))
    return expr2tc();
  expr2tc c = to_add2t(sum).side_2;
  expr2tc zero = gen_zero(c->type);
  return typecast_check_return(
    type,
    base_first ? make_irep<constructor>(zero, c)
               : make_irep<constructor>(c, zero));
}

/// `(&x + c1) ~ (&x + c2)` reduces to `c1 ~ c2`: when the bases match,
/// comparing addresses is comparing offsets. Split out of simplify_relations
/// to keep its decision count off the complexity gate.
template <typename constructor>
static expr2tc cancel_shared_pointer_base(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (!is_pointer_type(side_1) || !is_pointer_type(side_2))
    return expr2tc();

  if (!is_add2t(side_1))
    return compare_with_bare_base<constructor>(type, side_1, side_2, true);
  if (!is_add2t(side_2))
    return compare_with_bare_base<constructor>(type, side_2, side_1, false);

  const add2t &lhs = to_add2t(side_1);
  const add2t &rhs = to_add2t(side_2);

  // Coerce both offsets to a common type so the rebuilt node is well-formed
  // even when they carry different concrete bv widths — `arr + (int)c` vs
  // `arr + (long)c` from a p++ chain.
  auto cancel = [&type](const expr2tc &a_in, const expr2tc &b_in) -> expr2tc {
    expr2tc a = a_in;
    expr2tc b = b_in;
    if (!coerce_to_common_type(a, b))
      return expr2tc();
    return typecast_check_return(type, make_irep<constructor>(a, b));
  };

  // {base to match, its counterpart} then {the two surviving offsets}.
  const expr2tc *const combinations[][4] = {
    {&lhs.side_1, &rhs.side_1, &lhs.side_2, &rhs.side_2},
    {&lhs.side_2, &rhs.side_2, &lhs.side_1, &rhs.side_1},
    {&lhs.side_1, &rhs.side_2, &lhs.side_2, &rhs.side_1},
    {&lhs.side_2, &rhs.side_1, &lhs.side_1, &rhs.side_2}};

  for (const auto &c : combinations)
    if (*c[0] == *c[1] && is_constant(*c[2]) && is_constant(*c[3]))
      if (expr2tc r = cancel(*c[2], *c[3]); !is_nil_expr(r))
        return r;

  return expr2tc();
}

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_relations(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (!is_number_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the operands are already simplified.
  const expr2tc &simplified_side_1 = side_1;
  const expr2tc &simplified_side_2 = side_2;

  if (!is_constant(simplified_side_1) || !is_constant(simplified_side_2))
  {
    // Put both sides on a common base first; the cancellation below can only
    // see a shared base once `&a[c]` has become `&a[0] + c`. Equality and
    // inequality do this for themselves before they get here, so this is what
    // gives the ordered relations the same reach — a walk bounded by
    // `p < &a[4]` folds where before only `p != &a[4]` did (#6778).
    auto rebuild = [&type](const expr2tc &a, const expr2tc &b) {
      return typecast_check_return(type, make_irep<constructor>(a, b));
    };
    if (
      expr2tc r = normalize_addressof_operands(
        simplified_side_1, simplified_side_2, rebuild);
      !is_nil_expr(r))
      return r;

    if (
      expr2tc r = cancel_shared_pointer_base<constructor>(
        type, simplified_side_1, simplified_side_2);
      !is_nil_expr(r))
      return r;

    return expr2tc();
  }

  return simplify_constant_relation<TFunctor>(
    type, simplified_side_1, simplified_side_2);
}

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_floatbv_relations(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2)
{
  if (!is_number_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the operands are already simplified.
  const expr2tc &simplified_side_1 = side_1;
  const expr2tc &simplified_side_2 = side_2;

  if (
    !is_constant_expr(simplified_side_1) &&
    !is_constant_expr(simplified_side_2) &&
    !(simplified_side_1 == simplified_side_2))
    return expr2tc();

  expr2tc simpl_res;

  if (is_floatbv_type(simplified_side_1) || is_floatbv_type(simplified_side_2))
  {
    std::function<bool(const expr2tc &)> is_constant =
      (bool (*)(const expr2tc &))&is_constant_floatbv2t;

    std::function<ieee_floatt &(expr2tc &)> get_value =
      [](expr2tc &c) -> ieee_floatt & {
      return to_constant_floatbv2t(c).value;
    };

    simpl_res = TFunctor<ieee_floatt>::simplify(
      simplified_side_1, simplified_side_2, is_constant, get_value);
  }
  else
    assert(0);

  return typecast_check_return(type, simpl_res);
}

template <class constant_type>
struct IEEE_equalitytor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // Two constants? Simplify to result of the comparison
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) == get_value(c2));
    }

    if (op1 == op2)
    {
      // x == x is the same as saying !isnan(x)
      expr2tc is_nan = isnan2tc(op1);
      expr2tc is_not_nan = not2tc(is_nan);
      return try_simplification(is_not_nan);
    }

    return expr2tc();
  }
};

template <class constant_type>
struct Equalitytor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [](type2tc, expr2tc e1, expr2tc e2) {
        return equality2tc(e1, e2);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) == get_value(c2));
    }

    return expr2tc();
  }
};

/// Recognise `(T)b` compared against zero, for `b` already boolean. Widening a
/// bool to an integer yields exactly 0 or 1, so comparing it with zero recovers
/// `b` itself -- the bool->int->bool round trip every condition over a stored
/// _Bool produces. Returns `b`, or nil when the operands are not that shape
/// (#4626). The reverse trip does not fold: (int)(_Bool)i keeps only whether i
/// was non-zero, so it is not the identity on i.
static expr2tc
widened_bool_compared_to_zero(const expr2tc &side_1, const expr2tc &side_2)
{
  auto match = [](const expr2tc &cast, const expr2tc &zero) -> expr2tc {
    if (!is_typecast2t(cast) || !is_bv_type(cast->type))
      return expr2tc();
    if (!is_constant_int2t(zero) || !to_constant_int2t(zero).value.is_zero())
      return expr2tc();
    const expr2tc &inner = to_typecast2t(cast).from;
    return is_bool_type(inner->type) ? inner : expr2tc();
  };

  expr2tc r = match(side_1, side_2);
  return is_nil_expr(r) ? match(side_2, side_1) : r;
}

/// (x + c1) REL c2 -> x REL (c2 - c1), and (x - c1) REL c2 -> x REL (c2 + c1),
/// for REL in {==, !=}: the two hold together, since `!= x y` is exactly the
/// negation of `== x y`.
///
/// Requires homogeneous types across the entire shape: the add or sub, BOTH
/// its operands, and c2 must share a single arithmetic domain. Mixed widths
/// (e.g. (x_u8 + c_u16) == c2_u16) would silently rewrite into something that
/// confuses modular semantics. The folded constant must also fit the compared
/// type, or the rewrite would wrap where the original did not.
template <class Rel2t>
static expr2tc
fold_const_across_addsub(const expr2tc &side_1, const expr2tc &side_2)
{
  if (!is_constant_int2t(side_2) || side_1->type != side_2->type)
    return expr2tc();

  const BigInt &c2 = to_constant_int2t(side_2).value;
  const type2tc &t = side_2->type;

  auto rebuild = [&t](const expr2tc &rest, const BigInt &folded) -> expr2tc {
    if (!fits_in_width(folded, t->get_width(), is_signedbv_type(t)))
      return expr2tc();
    return make_irep<Rel2t>(rest, constant_int2tc(t, folded));
  };

  auto homogeneous = [&t](const expr2tc &a, const expr2tc &b) {
    return a->type == t && b->type == t;
  };

  if (is_add2t(side_1))
  {
    const add2t &add_expr = to_add2t(side_1);
    if (!homogeneous(add_expr.side_1, add_expr.side_2))
      return expr2tc();

    if (is_constant_int2t(add_expr.side_2))
      if (
        expr2tc r = rebuild(
          add_expr.side_1, c2 - to_constant_int2t(add_expr.side_2).value);
        !is_nil_expr(r))
        return r;

    if (is_constant_int2t(add_expr.side_1))
      return rebuild(
        add_expr.side_2, c2 - to_constant_int2t(add_expr.side_1).value);

    return expr2tc();
  }

  if (is_sub2t(side_1))
  {
    const sub2t &sub_expr = to_sub2t(side_1);
    if (!homogeneous(sub_expr.side_1, sub_expr.side_2))
      return expr2tc();

    if (is_constant_int2t(sub_expr.side_2))
      return rebuild(
        sub_expr.side_1, c2 + to_constant_int2t(sub_expr.side_2).value);
  }

  return expr2tc();
}

/// Rewrite `&base[c]` to `&base[0] + c` for one comparison operand.
///
/// A loop exit spelled `&a[4]` must meet an induction variable built from
/// increments off `a`, which carries the `&a[0] + k` shape; without a common
/// form the guard stays a comparison symex cannot decide and the loop never
/// exits (#6778). The rewrite is applied here rather than in expr2t::simplify
/// because folding every address_of loses the concrete offset the value-set
/// analysis needs (regression/incremental-smt/incremental-24).
/// Re-emit a comparison over @p a_in and @p b_in after coercing them to a
/// common type; nil when they have none. Pointer-arith chains reach the
/// cancellations below with mixed-width integer offsets (`(int)c` against
/// `(long)e`), so the coercion is not optional.
template <typename Rebuild>
static expr2tc
coerce_and_rebuild(const expr2tc &a_in, const expr2tc &b_in, Rebuild rebuild)
{
  expr2tc a = a_in;
  expr2tc b = b_in;
  if (!coerce_to_common_type(a, b))
    return expr2tc();
  return rebuild(a, b);
}

/// `d + c ~ d + e -> c ~ e` and `(d - c) ~ (d - e) -> c ~ e`: cancel the addend
/// or minuend the two sides share.
///
/// Shared by equality2t and notequal2t: `!= x y` holds iff `== x y` doesn't, so
/// a rewrite that preserves equality preserves inequality too.
template <typename Rebuild>
static expr2tc cancel_common_addend_operand(
  const expr2tc &side_1,
  const expr2tc &side_2,
  Rebuild rebuild)
{
  if (is_add2t(side_1) && is_add2t(side_2))
  {
    const add2t &a1 = to_add2t(side_1);
    const add2t &a2 = to_add2t(side_2);
    // {addend to match, its counterpart} then {the two survivors}.
    const expr2tc *const combinations[][4] = {
      {&a1.side_1, &a2.side_1, &a1.side_2, &a2.side_2},
      {&a1.side_1, &a2.side_2, &a1.side_2, &a2.side_1},
      {&a1.side_2, &a2.side_1, &a1.side_1, &a2.side_2},
      {&a1.side_2, &a2.side_2, &a1.side_1, &a2.side_1}};

    for (const auto &c : combinations)
      if (*c[0] == *c[1])
        if (
          expr2tc r = coerce_and_rebuild(*c[2], *c[3], rebuild);
          !is_nil_expr(r))
          return r;
  }

  if (is_sub2t(side_1) && is_sub2t(side_2))
  {
    const sub2t &s1 = to_sub2t(side_1);
    const sub2t &s2 = to_sub2t(side_2);
    if (s1.side_1 == s2.side_1)
      return coerce_and_rebuild(s1.side_2, s2.side_2, rebuild);
  }

  return expr2tc();
}

/// `(-x) ~ (-y)` and `(~x) ~ (~y)`: cancel the wrapper both sides share.
template <typename Rebuild>
static expr2tc cancel_common_unary_operand(
  const expr2tc &side_1,
  const expr2tc &side_2,
  Rebuild rebuild)
{
  if (is_neg2t(side_1) && is_neg2t(side_2))
    return coerce_and_rebuild(
      to_neg2t(side_1).value, to_neg2t(side_2).value, rebuild);

  if (is_bitnot2t(side_1) && is_bitnot2t(side_2))
    return coerce_and_rebuild(
      to_bitnot2t(side_1).value, to_bitnot2t(side_2).value, rebuild);

  return expr2tc();
}

// Peels pointer casts and constant ± offsets, which keep the object a
// pointer refers to. Only pointer-typed links preserve nullness: a cast
// through an integer type may truncate, and integer arithmetic can wrap
// to zero, so the peel stops at the first non-pointer node.
static const expr2tc &peel_pointer_offsets(const expr2tc &e)
{
  const expr2tc *p = &e;
  while (is_pointer_type((*p)->type))
  {
    if (is_typecast2t(*p) && is_pointer_type(to_typecast2t(*p).from->type))
      p = &to_typecast2t(*p).from;
    else if (is_add2t(*p) && is_constant_int2t(to_add2t(*p).side_2))
      p = &to_add2t(*p).side_1;
    else if (is_add2t(*p) && is_constant_int2t(to_add2t(*p).side_1))
      p = &to_add2t(*p).side_2;
    else if (is_sub2t(*p) && is_constant_int2t(to_sub2t(*p).side_2))
      p = &to_sub2t(*p).side_1;
    else
      break;
  }
  return *p;
}

static expr2tc obj_equals_addr_of(const expr2tc &a, const expr2tc &b);

// `&a + j == &b + k` with a and b provably distinct objects, or nil.
static expr2tc
fold_distinct_objects_cmp(const expr2tc &s1, const expr2tc &s2, bool eq)
{
  const expr2tc &p1 = peel_pointer_offsets(s1);
  const expr2tc &p2 = peel_pointer_offsets(s2);
  if (!is_address_of2t(p1) || !is_address_of2t(p2))
    return expr2tc();
  expr2tc same = obj_equals_addr_of(
    to_address_of2t(p1).ptr_obj, to_address_of2t(p2).ptr_obj);
  if (
    !is_nil_expr(same) && is_constant_bool2t(same) &&
    !to_constant_bool2t(same).value)
    return eq ? gen_false_expr() : gen_true_expr();
  return expr2tc();
}

// The named object an address points into, through constant pointer
// arithmetic, casts, indices and members; nil for any other root.
static expr2tc named_root_object(const expr2tc &ptr)
{
  const expr2tc &p = peel_pointer_offsets(ptr);
  if (!is_address_of2t(p))
    return expr2tc();
  const expr2tc obj = whole_object(to_address_of2t(p).ptr_obj);
  return is_symbol2t(obj) ? obj : expr2tc();
}

// `p == q`, or the same through a cast to an integer at least as wide as an
// address, for two addresses into one named object. Both are that object's
// base plus an offset, so they are equal exactly when the offsets are, modulo
// the address width (#11159).
static expr2tc
fold_same_object_cmp(const expr2tc &s1, const expr2tc &s2, bool eq)
{
  const unsigned width = ptraddr_type2()->get_width();
  const auto address = [width](const expr2tc &e) -> expr2tc {
    if (is_pointer_type(e))
      return e;
    if (
      is_typecast2t(e) && is_bv_type(e) && e->type->get_width() >= width &&
      is_pointer_type(to_typecast2t(e).from))
      return to_typecast2t(e).from;
    return expr2tc();
  };
  if (is_pointer_type(s1) != is_pointer_type(s2))
    return expr2tc();
  const expr2tc p1 = address(s1);
  const expr2tc p2 = address(s2);
  if (is_nil_expr(p1) || is_nil_expr(p2))
    return expr2tc();
  const expr2tc root = named_root_object(p1);
  if (is_nil_expr(root) || root != named_root_object(p2))
    return expr2tc();

  expr2tc o1 = pointer_offset2tc(signed_size_type2(), p1);
  expr2tc o2 = pointer_offset2tc(signed_size_type2(), p2);
  simplify(o1);
  simplify(o2);
  if (!is_constant_int2t(o1) || !is_constant_int2t(o2))
    return expr2tc();
  const BigInt diff =
    (to_constant_int2t(o1).value - to_constant_int2t(o2).value) %
    BigInt::power2(width);
  return diff.is_zero() == eq ? gen_true_expr() : gen_false_expr();
}

// `(T)&obj` against 0, where the cast is as wide as the pointer: the numeric
// address of a declared object is not zero, unless a narrower cast truncates
// it.
static bool is_nonzero_address_cmp(const expr2tc &cast, const expr2tc &zero)
{
  if (
    !is_typecast2t(cast) || !is_bv_type(cast) || !is_constant_int2t(zero) ||
    !to_constant_int2t(zero).value.is_zero())
    return false;
  const expr2tc &from = to_typecast2t(cast).from;
  return address_of_is_provably_non_null(from) &&
         cast->type->get_width() >= from->type->get_width();
}

// Returns a Boolean constant when a pointer comparison is decidable,
// nil otherwise. `eq` selects the polarity. A pointer value is an
// (object, offset) pair. No object lives at address zero, so
// `(T *)(&sym + k) == NULL` folds exactly like `&sym == NULL`. Two
// addresses rooted in different objects differ in the object, so
// `&a + j == &b + k` folds false whatever the offsets.
static expr2tc
simplify_pointer_cmp(const expr2tc &s1, const expr2tc &s2, bool eq)
{
  if (is_nonzero_address_cmp(s1, s2) || is_nonzero_address_cmp(s2, s1))
    return eq ? gen_false_expr() : gen_true_expr();
  if (!is_pointer_type(s1) && !is_pointer_type(s2))
    return expr2tc();
  bool n1 = is_null_pointer_value(s1);
  bool n2 = is_null_pointer_value(s2);
  if (n1 && n2)
    return eq ? gen_true_expr() : gen_false_expr();
  if (n1 != n2)
  {
    if (address_of_is_provably_non_null(peel_pointer_offsets(n1 ? s2 : s1)))
      return eq ? gen_false_expr() : gen_true_expr();
    return expr2tc();
  }
  return fold_distinct_objects_cmp(s1, s2, eq);
}

/// (x * c) == 0 -> x == 0 when c is odd, or nothing. Restricted to odd
/// constants because modular bv multiplication is injective only for
/// invertibles mod 2^width — i.e. constants coprime to 2^width, which
/// for power-of-two moduli is exactly the odd constants. With c=2 in
/// 8-bit unsigned, for example, x=128 also satisfies x*2 == 0 (mod
/// 256), so dropping the multiplication would silently strengthen the
/// predicate. The type guards keep the rewritten equality homogeneous.
static expr2tc
fold_odd_multiple_of_zero(const expr2tc &side_1, const expr2tc &side_2)
{
  if (!is_mul2t(side_1) || !is_constant_int2t(side_2))
    return expr2tc();
  if (!to_constant_int2t(side_2).value.is_zero())
    return expr2tc();

  const mul2t &mul_expr = to_mul2t(side_1);
  if (
    is_constant_int2t(mul_expr.side_2) &&
    mul_expr.side_1->type == side_2->type &&
    to_constant_int2t(mul_expr.side_2).value.is_odd())
    return equality2tc(mul_expr.side_1, side_2);
  if (
    is_constant_int2t(mul_expr.side_1) &&
    mul_expr.side_2->type == side_2->type &&
    to_constant_int2t(mul_expr.side_1).value.is_odd())
    return equality2tc(mul_expr.side_2, side_2);
  return expr2tc();
}

expr2tc equality2t::do_simplify() const
{
  // Self-comparison: x == x is always true (except for floats with NaN)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return gen_true_expr();

  if (expr2tc r = simplify_pointer_cmp(side_1, side_2, true))
    return r;

  if (expr2tc r = fold_same_object_cmp(side_1, side_2, true))
    return r;

  // If we're dealing with floatbvs, call IEEE_equalitytor instead
  if (is_floatbv_type(side_1) || is_floatbv_type(side_2))
    return simplify_floatbv_relations<IEEE_equalitytor, equality2t>(
      type, side_1, side_2);

  // (T)b == 0 -> !b
  if (
    expr2tc b = widened_bool_compared_to_zero(side_1, side_2); !is_nil_expr(b))
    return not2tc(b);

  if (
    expr2tc r = fold_const_across_addsub<equality2t>(side_1, side_2);
    !is_nil_expr(r))
    return r;

  auto rebuild_eq = [](const expr2tc &a, const expr2tc &b) {
    return equality2tc(a, b);
  };

  if (
    expr2tc r = normalize_addressof_operands(side_1, side_2, rebuild_eq);
    !is_nil_expr(r))
    return r;

  if (expr2tc r = fold_odd_multiple_of_zero(side_1, side_2); !is_nil_expr(r))
    return r;

  if (
    expr2tc r = cancel_common_addend_operand(side_1, side_2, rebuild_eq);
    !is_nil_expr(r))
    return r;

  if (
    expr2tc r = cancel_common_unary_operand(side_1, side_2, rebuild_eq);
    !is_nil_expr(r))
    return r;

  return simplify_relations<Equalitytor, equality2t>(type, side_1, side_2);
}

template <class constant_type>
struct IEEE_notequalitytor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // Two constants? Simplify to result of the comparison
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) != get_value(c2));
    }

    if (op1 == op2)
    {
      // x != x is the same as saying isnan(x)
      expr2tc is_nan = isnan2tc(op1);
      return try_simplification(is_nan);
    }

    return expr2tc();
  }
};

template <class constant_type>
struct Notequaltor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) != get_value(c2));
    }

    return expr2tc();
  }
};

expr2tc notequal2t::do_simplify() const
{
  // Self-comparison: x != x is always false (except for floats with NaN)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return gen_false_expr();

  if (expr2tc r = simplify_pointer_cmp(side_1, side_2, false))
    return r;

  if (expr2tc r = fold_same_object_cmp(side_1, side_2, false))
    return r;

  // If we're dealing with floatbvs, call IEEE_notequalitytor instead
  if (is_floatbv_type(side_1) || is_floatbv_type(side_2))
    return simplify_floatbv_relations<IEEE_notequalitytor, equality2t>(
      type, side_1, side_2);

  // (T)b != 0 -> b
  if (
    expr2tc b = widened_bool_compared_to_zero(side_1, side_2); !is_nil_expr(b))
    return b;

  // The shape-canonicalizations below mirror equality2t::do_simplify. They are
  // the same rewrites: != x y holds iff == x y doesn't, so any rewrite that
  // preserves equality also preserves inequality.

  if (
    expr2tc r = fold_const_across_addsub<notequal2t>(side_1, side_2);
    !is_nil_expr(r))
    return r;

  auto rebuild_neq = [](const expr2tc &a, const expr2tc &b) {
    return notequal2tc(a, b);
  };

  if (
    expr2tc r = normalize_addressof_operands(side_1, side_2, rebuild_neq);
    !is_nil_expr(r))
    return r;

  if (
    expr2tc r = cancel_common_addend_operand(side_1, side_2, rebuild_neq);
    !is_nil_expr(r))
    return r;

  if (
    expr2tc r = cancel_common_unary_operand(side_1, side_2, rebuild_neq);
    !is_nil_expr(r))
    return r;

  return simplify_relations<Notequaltor, notequal2t>(type, side_1, side_2);
}

/// A bool constant is never negative, and GCC rejects `bool < 0` outright
/// (-Wbool-compare), so the sign shortcut below has to be skipped for the
/// bool instantiation rather than merely evaluate to false.
template <class T>
static bool is_negative_constant(const T &v)
{
  if constexpr (std::is_same_v<std::remove_cv_t<T>, bool>)
    return false;
  else
    return v < 0;
}

template <class constant_type>
struct Lessthantor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // op1 < zero and op2 is unsigned: always true
    if (is_constant(op1))
    {
      expr2tc c1 = op1;
      if (is_negative_constant(get_value(c1)) && is_unsignedbv_type(op2))
        return gen_true_expr();
    }

    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) < get_value(c2));
    }

    return expr2tc();
  }
};

/// Under --ir an integer is unbounded, so its type does not bound its value
/// and folds that rely on the type's range are unsound (#9534).
static bool type_bounds_value()
{
  return !config.options.get_bool_option("int-encoding");
}

/// Type-extreme detector. For an integer constant @p c against bv type @p t,
/// reports whether the constant equals the type's representable max or min.
/// Used to short-circuit ordered comparisons against the bounds of the type.
static bool is_type_max(const BigInt &c, const type2tc &t)
{
  if (!is_bv_type(t) || !type_bounds_value())
    return false;
  unsigned w = t->get_width();
  if (is_signedbv_type(t))
    return c == BigInt::power2(w - 1) - 1;
  return c == BigInt::power2(w) - 1;
}

static bool is_type_min(const BigInt &c, const type2tc &t)
{
  if (!is_bv_type(t) || !type_bounds_value())
    return false;
  if (is_signedbv_type(t))
    return c == -BigInt::power2(t->get_width() - 1);
  return c.is_zero();
}

// Provably non-negative by type structure alone: an unsigned
// bitvector, possibly zero-extended into a STRICTLY wider signed type
// (the C promotion `(int)a_u16` shape — the sign bit is never set).
static bool is_provably_nonneg(const expr2tc &e)
{
  if (!type_bounds_value())
    return false;
  if (is_unsignedbv_type(e))
    return true;
  if (is_typecast2t(e))
  {
    const typecast2t &tc = to_typecast2t(e);
    if (
      is_signedbv_type(tc.type) && is_unsignedbv_type(tc.from) &&
      tc.type->get_width() > tc.from->type->get_width())
      return true;
  }
  return false;
}

expr2tc lessthan2t::do_simplify() const
{
  // Self-comparison: x < x is always false (except for floats with NaN)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return gen_false_expr();

  // (wider-signed)(unsigned) < 0 is always false: zero-extension can
  // never produce a negative value.
  if (
    is_constant_int2t(side_2) && side_2->type == side_1->type &&
    to_constant_int2t(side_2).value.is_zero() && is_provably_nonneg(side_1))
    return gen_false_expr();

  // Type-extreme bounds. x < TYPE_MIN is always false; nothing in the type's
  // range is less than the minimum representable value. Subsumes the existing
  // "unsigned < 0" rule. Require the constant to share the variable side's
  // type so we don't fold based on a TYPE_MIN of the wrong domain.
  if (
    is_constant_int2t(side_2) && side_2->type == side_1->type &&
    is_type_min(to_constant_int2t(side_2).value, side_1->type))
    return gen_false_expr();

  // TYPE_MAX < x is always false; nothing in the type's range exceeds the
  // maximum representable value.
  if (
    is_constant_int2t(side_1) && side_1->type == side_2->type &&
    is_type_max(to_constant_int2t(side_1).value, side_2->type))
    return gen_false_expr();

  return simplify_relations<Lessthantor, lessthan2t>(type, side_1, side_2);
}

template <class constant_type>
struct Greaterthantor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // op2 < zero and op1 is unsigned: always true
    if (is_constant(op2))
    {
      expr2tc c2 = op2;
      if (is_negative_constant(get_value(c2)) && is_unsignedbv_type(op1))
        return gen_true_expr();
    }

    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) > get_value(c2));
    }

    return expr2tc();
  }
};

expr2tc greaterthan2t::do_simplify() const
{
  // Self-comparison: x > x is always false (except for floats with NaN)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return gen_false_expr();

  // 0 > (wider-signed)(unsigned) is always false: the mirror of the
  // `< 0` fold above, for the constant-on-the-left spelling.
  if (
    is_constant_int2t(side_1) && side_1->type == side_2->type &&
    to_constant_int2t(side_1).value.is_zero() && is_provably_nonneg(side_2))
    return gen_false_expr();

  // x > TYPE_MAX is always false; nothing exceeds the max representable.
  // Require the constant to share the variable side's type.
  if (
    is_constant_int2t(side_2) && side_2->type == side_1->type &&
    is_type_max(to_constant_int2t(side_2).value, side_1->type))
    return gen_false_expr();

  // TYPE_MIN > x is always false; nothing is below the min representable.
  if (
    is_constant_int2t(side_1) && side_1->type == side_2->type &&
    is_type_min(to_constant_int2t(side_1).value, side_2->type))
    return gen_false_expr();

  return simplify_relations<Greaterthantor, greaterthan2t>(
    type, side_1, side_2);
}

template <class constant_type>
struct Lessthanequaltor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // op1 <= zero and op2 is unsigned: always true
    if (is_constant(op1))
    {
      expr2tc c1 = op1;
      if ((get_value(c1) <= 0) && is_unsignedbv_type(op2))
        return gen_true_expr();
    }

    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) <= get_value(c2));
    }

    return expr2tc();
  }
};

expr2tc lessthanequal2t::do_simplify() const
{
  // 0 <= (wider-signed)(unsigned) is always true: the mirror of the
  // `>= 0` fold below, for the constant-on-the-left spelling.
  if (
    is_constant_int2t(side_1) && side_1->type == side_2->type &&
    to_constant_int2t(side_1).value.is_zero() && is_provably_nonneg(side_2))
    return gen_true_expr();

  // Self-comparison: x <= x is always true (except for floats with NaN)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return gen_true_expr();

  // x <= TYPE_MAX is always true; the max representable bounds the type.
  // Require the constant to share the variable side's type.
  if (
    is_constant_int2t(side_2) && side_2->type == side_1->type &&
    is_type_max(to_constant_int2t(side_2).value, side_1->type))
    return gen_true_expr();

  // TYPE_MIN <= x is always true; the min representable bounds the type.
  if (
    is_constant_int2t(side_1) && side_1->type == side_2->type &&
    is_type_min(to_constant_int2t(side_1).value, side_2->type))
    return gen_true_expr();

  return simplify_relations<Lessthanequaltor, lessthanequal2t>(
    type, side_1, side_2);
}

template <class constant_type>
struct Greaterthanequaltor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type(expr2tc &)> get_value)
  {
    // op2 <= zero and op1 is unsigned: always true
    if (is_constant(op2))
    {
      expr2tc c2 = op2;
      if ((get_value(c2) <= 0) && is_unsignedbv_type(op1))
        return gen_true_expr();
    }

    if (is_constant(op1) && is_constant(op2))
    {
      expr2tc c1 = op1;
      expr2tc c2 = op2;
      return constant_bool2tc(get_value(c1) >= get_value(c2));
    }

    return expr2tc();
  }
};

expr2tc greaterthanequal2t::do_simplify() const
{
  // Self-comparison: x >= x is always true (except for floats with NaN)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return gen_true_expr();

  // (wider-signed)(unsigned) >= 0 is always true: zero-extension can
  // never produce a negative value.
  if (
    is_constant_int2t(side_2) && side_2->type == side_1->type &&
    to_constant_int2t(side_2).value.is_zero() && is_provably_nonneg(side_1))
    return gen_true_expr();

  // x >= TYPE_MIN is always true; the min representable bounds the type.
  // Subsumes the existing "unsigned >= 0" rule. Require the constant to
  // share the variable side's type so we don't fold based on the wrong
  // domain's TYPE_MIN.
  if (
    is_constant_int2t(side_2) && side_2->type == side_1->type &&
    is_type_min(to_constant_int2t(side_2).value, side_1->type))
    return gen_true_expr();

  // TYPE_MAX >= x is always true; the max representable bounds the type.
  if (
    is_constant_int2t(side_1) && side_1->type == side_2->type &&
    is_type_max(to_constant_int2t(side_1).value, side_2->type))
    return gen_true_expr();

  return simplify_relations<Greaterthanequaltor, greaterthanequal2t>(
    type, side_1, side_2);
}

expr2tc cmp_three_way2t::do_simplify() const
{
  auto cmp_int = [](const BigInt &a, const BigInt &b) {
    return (a < b) ? -1 : (a == b ? 0 : 1);
  };

  // Self-comparison on a non-float type is always equivalent. (Floats need
  // partial_ordering::unordered for NaN; leave that case alone.)
  if (side_1 == side_2 && !is_floatbv_type(side_1) && !is_floatbv_type(side_2))
    return make_cmp_value(type, 0);

  // Both sides constant integers: fold to the appropriate value.
  if (is_constant_int2t(side_1) && is_constant_int2t(side_2))
  {
    const BigInt &a = to_constant_int2t(side_1).value;
    const BigInt &b = to_constant_int2t(side_2).value;
    return make_cmp_value(type, cmp_int(a, b));
  }

  // Same-base pointer ordering. (&arr+c1) <=> (&arr+c2) folds to T{cmp(c1,c2)}
  // — this is well-defined per [expr.spaceship]/4 because both operands point
  // into the same array object (or one past the end). Mirrors the shared-base
  // cancellation in simplify_relations: same four permutations of base/offset.
  // Pointers into different objects are unspecified and intentionally left
  // alone.
  if (
    is_add2t(side_1) && is_add2t(side_2) && is_pointer_type(side_1) &&
    is_pointer_type(side_2))
  {
    const add2t &lhs = to_add2t(side_1);
    const add2t &rhs = to_add2t(side_2);

    auto fold = [&](const expr2tc &a, const expr2tc &b) -> expr2tc {
      if (!is_constant_int2t(a) || !is_constant_int2t(b))
        return expr2tc();
      return make_cmp_value(
        type, cmp_int(to_constant_int2t(a).value, to_constant_int2t(b).value));
    };

    if (lhs.side_1 == rhs.side_1)
      if (expr2tc r = fold(lhs.side_2, rhs.side_2); !is_nil_expr(r))
        return r;
    if (lhs.side_2 == rhs.side_2)
      if (expr2tc r = fold(lhs.side_1, rhs.side_1); !is_nil_expr(r))
        return r;
    if (lhs.side_1 == rhs.side_2)
      if (expr2tc r = fold(lhs.side_2, rhs.side_1); !is_nil_expr(r))
        return r;
    if (lhs.side_2 == rhs.side_1)
      if (expr2tc r = fold(lhs.side_1, rhs.side_2); !is_nil_expr(r))
        return r;
  }

  return expr2tc();
}

// Check if two conditions are equivalent (accounting for casts)
static bool conditions_equivalent(const expr2tc &a, const expr2tc &b)
{
  if (a == b)
    return true;

  // Strip typecast from a
  expr2tc a_stripped = a;
  while (is_typecast2t(a_stripped))
    a_stripped = to_typecast2t(a_stripped).from;

  // Strip typecast from b
  expr2tc b_stripped = b;
  while (is_typecast2t(b_stripped))
    b_stripped = to_typecast2t(b_stripped).from;

  // Also handle (x != 0) <-> x pattern
  if (is_notequal2t(a_stripped))
  {
    const notequal2t &ne = to_notequal2t(a_stripped);
    if (is_constant_int2t(ne.side_2) && to_constant_int2t(ne.side_2).value == 0)
      a_stripped = ne.side_1;
  }

  if (is_notequal2t(b_stripped))
  {
    const notequal2t &ne = to_notequal2t(b_stripped);
    if (is_constant_int2t(ne.side_2) && to_constant_int2t(ne.side_2).value == 0)
      b_stripped = ne.side_1;
  }

  return a_stripped == b_stripped;
}

expr2tc if2t::do_simplify() const
{
  // if(c, x, x) -> x. Sound for any type, including bool — moved here from
  // below the bool-arm so it fires for bool-typed selects whose branches
  // happen to be the same symbolic value (the bool arm previously short-
  // circuited to nil before this rule could be reached).
  if (same_value_and_sign(true_value, false_value))
    return typecast_check_return(type, true_value);

  // Constant-condition fold. expr2t::simplify already simplified `cond`.
  if (is_constant_expr(cond))
  {
    if (is_true(cond))
      return typecast_check_return(type, true_value);
    if (is_false(cond))
      return typecast_check_return(type, false_value);
  }

  // LLVM-style select-around-abs: a sign test that picks between x and -x is
  // exactly abs(x). Restricted to signed bv: floating-point abs has IEEE
  // 754-specific behavior for signed zero and NaN that this rewrite would
  // not preserve (e.g. (-0.0 >= 0.0) is true, but abs(-0.0) is +0.0).
  if (is_signedbv_type(type))
  {
    auto match_zero = [](const expr2tc &e) {
      return is_constant_int2t(e) && to_constant_int2t(e).value.is_zero();
    };
    // Decode @p c as a sign test "x is non-negative" (out_positive=true) or
    // "x is non-positive" (out_positive=false), returning x. Recognizes the
    // four relations and both operand orders. Zero must match the operand's
    // type. Returns nil if @p c isn't a sign test.
    auto decode_sign_test =
      [&](const expr2tc &c, expr2tc &x, bool &out_positive) -> bool {
      auto handle = [&](
                      const expr2tc &s1,
                      const expr2tc &s2,
                      bool x_is_left,
                      bool positive_when_x_left) -> bool {
        const expr2tc &candidate_x = x_is_left ? s1 : s2;
        const expr2tc &candidate_z = x_is_left ? s2 : s1;
        if (!match_zero(candidate_z) || candidate_x->type != type)
          return false;
        x = candidate_x;
        out_positive = x_is_left ? positive_when_x_left : !positive_when_x_left;
        return true;
      };
      // (x >= 0) and (0 >= x) ≡ (x <= 0)
      if (is_greaterthanequal2t(c))
      {
        const greaterthanequal2t &r = to_greaterthanequal2t(c);
        if (match_zero(r.side_2))
          return handle(r.side_1, r.side_2, true, true);
        if (match_zero(r.side_1))
          return handle(r.side_1, r.side_2, false, true);
        return false;
      }
      // (x > 0) and (0 > x) ≡ (x < 0)
      if (is_greaterthan2t(c))
      {
        const greaterthan2t &r = to_greaterthan2t(c);
        if (match_zero(r.side_2))
          return handle(r.side_1, r.side_2, true, true);
        if (match_zero(r.side_1))
          return handle(r.side_1, r.side_2, false, true);
        return false;
      }
      // (x <= 0) and (0 <= x) ≡ (x >= 0)
      if (is_lessthanequal2t(c))
      {
        const lessthanequal2t &r = to_lessthanequal2t(c);
        if (match_zero(r.side_2))
          return handle(r.side_1, r.side_2, true, false);
        if (match_zero(r.side_1))
          return handle(r.side_1, r.side_2, false, false);
        return false;
      }
      // (x < 0) and (0 < x) ≡ (x > 0)
      if (is_lessthan2t(c))
      {
        const lessthan2t &r = to_lessthan2t(c);
        if (match_zero(r.side_2))
          return handle(r.side_1, r.side_2, true, false);
        if (match_zero(r.side_1))
          return handle(r.side_1, r.side_2, false, false);
        return false;
      }
      return false;
    };

    expr2tc x;
    bool positive_test;
    if (decode_sign_test(cond, x, positive_test))
    {
      // positive_test == true means cond is "x non-negative" — true_value
      // should be x, false_value should be -x.
      // positive_test == false means cond is "x non-positive" — true_value
      // should be -x, false_value should be x.
      const expr2tc &expected_t = positive_test ? x : neg2tc(type, x);
      const expr2tc &expected_f = positive_test ? neg2tc(type, x) : x;
      if (true_value == expected_t && false_value == expected_f)
        return abs2tc(type, x);
    }
  }

  if (is_bool_type(type))
  {
    // We can only do these simplification if the expecting results is boolean
    // A bug was introduced in 2835092f that applied these simplifications to
    // integers, which resulted in expressions like:
    //
    // c:@t2&1#4 == (guard?0!0&0#3 ? 2 : 0)
    //
    // to be simplified to:
    //
    // c:@t2&1#4 == (unsigned int)guard?0!0&0#3

    expr2tc simp;
    if (is_true(true_value) && is_false(false_value))
    {
      // a?1:0 <-> a
      simp = cond;
    }
    else if (is_false(true_value) && is_true(false_value))
    {
      // a?0:1 <-> !a
      simp = not2tc(cond);
    }
    else if (is_false(false_value))
    {
      // a?b:0 <-> a AND b
      simp = and2tc(cond, true_value);
    }
    else if (is_true(false_value))
    {
      // a?b:1 <-> !a OR b
      simp = or2tc(not2tc(cond), true_value);
    }
    else if (is_true(true_value))
    {
      // a?1:b <-> a||(!a && b) <-> a OR b
      simp = or2tc(cond, false_value);
    }
    else if (is_false(true_value))
    {
      // a?0:b <-> !a && b
      simp = and2tc(not2tc(cond), false_value);
    }
    else
      simp = expr2tc(); // none matched; fall through to generic patterns below

    if (!is_nil_expr(simp))
    {
      ::simplify(simp);
      return simp;
    }
  }

  if (
    is_constant_number(true_value) && is_true(true_value) &&
    (gen_one(true_value->type) == true_value) && is_plus_zero(false_value))
    return typecast_check_return(type, cond);

  if (
    is_constant_number(false_value) && is_plus_zero(true_value) &&
    (gen_one(false_value->type) == false_value) && is_true(false_value))
    return typecast_check_return(type, not2tc(cond));

  // Nested-if collapse on the false branch. The outer `c` is true on the way
  // into the inner if (we're in its false_value position when c is false), so
  // the inner if can be reduced when its condition is c or !c.

  // The if-collapse folds below all reuse `type` for the rebuilt node
  // while taking operands from the inner if. The if2t constructor asserts
  // type->type_id == trueval->type->type_id, so when the inner branches
  // carry a different type (e.g. mixed-width operands after upstream
  // simplification) we'd crash. Gate each fold on the inner operand's
  // type matching the outer.

  // (c ? x : (c ? y : z)) == (c ? x : z)
  if (is_if2t(false_value))
  {
    const if2t &inner_if = to_if2t(false_value);
    if (inner_if.cond == cond && inner_if.false_value->type == type)
      return if2tc(type, cond, true_value, inner_if.false_value);
  }

  // (c ? x : (!c ? y : z)) == (c ? x : y)
  if (is_if2t(false_value))
  {
    const if2t &inner_if = to_if2t(false_value);
    if (is_not2t(inner_if.cond))
    {
      const not2t &inner_neg = to_not2t(inner_if.cond);
      if (
        conditions_equivalent(inner_neg.value, cond) &&
        inner_if.true_value->type == type)
        return if2tc(type, cond, true_value, inner_if.true_value);
    }
  }

  // (!c ? x : (c ? y : z)) == (c ? y : x)
  if (is_not2t(cond))
  {
    const not2t &neg = to_not2t(cond);
    if (is_if2t(false_value))
    {
      const if2t &inner_if = to_if2t(false_value);
      if (
        conditions_equivalent(inner_if.cond, neg.value) &&
        inner_if.true_value->type == type)
        return if2tc(type, inner_if.cond, inner_if.true_value, true_value);
    }
  }

  // Symmetric collapses on the true branch. When the outer c is true we're
  // in the inner if's true_value position, so the inner if's condition is
  // also constrained.

  // (c ? (c ? a : b) : x) == (c ? a : x)
  if (is_if2t(true_value))
  {
    const if2t &inner_if = to_if2t(true_value);
    if (inner_if.cond == cond && inner_if.true_value->type == type)
      return if2tc(type, cond, inner_if.true_value, false_value);
  }

  // (c ? (!c ? a : b) : x) == (c ? b : x)
  if (is_if2t(true_value))
  {
    const if2t &inner_if = to_if2t(true_value);
    if (is_not2t(inner_if.cond))
    {
      const not2t &inner_neg = to_not2t(inner_if.cond);
      if (
        conditions_equivalent(inner_neg.value, cond) &&
        inner_if.false_value->type == type)
        return if2tc(type, cond, inner_if.false_value, false_value);
    }
  }

  // (!c ? (c ? a : b) : x) == (!c ? b : x)
  if (is_not2t(cond))
  {
    const not2t &neg = to_not2t(cond);
    if (is_if2t(true_value))
    {
      const if2t &inner_if = to_if2t(true_value);
      if (
        conditions_equivalent(inner_if.cond, neg.value) &&
        inner_if.false_value->type == type)
        return if2tc(type, cond, inner_if.false_value, false_value);
    }
  }

  return expr2tc();
}

expr2tc overflow_cast2t::do_simplify() const
{
  // SMT lowering (smt_overflow.cpp:overflow_cast) defines this as
  // `operand < 0 || operand > 2^bits - 1` — an unsigned narrowing check —
  // except for a signed operand at its own width, which is tested against
  // its type's range.
  // Bool operand: always fits (true=1, false=0), so the cast never overflows.
  if (is_bool_type(operand->type))
    return gen_false_expr();

  // Unsigned source whose width fits in the destination: the value is
  // already in [0, 2^src_width - 1] ⊆ [0, 2^bits - 1], so no overflow.
  if (is_unsignedbv_type(operand->type) && bits >= operand->type->get_width())
    return gen_false_expr();

  // Constant operand: directly compute the bound check.
  if (is_constant_int2t(operand))
  {
    const BigInt &v = to_constant_int2t(operand).value;
    const unsigned width = operand->type->get_width();
    if (is_signedbv_type(operand->type) && bits >= width)
    {
      const BigInt half = BigInt::power2(width - 1);
      return v < -half || v >= half ? gen_true_expr() : gen_false_expr();
    }
    if (v.is_negative())
      return gen_true_expr();
    return v > BigInt::power2(bits) - 1 ? gen_true_expr() : gen_false_expr();
  }

  return expr2tc();
}

/* An add, subtract or multiply of two constants of the operand's type
 * overflows iff the exact result lies outside the type's range. Without this
 * the flag stays symbolic, and a loop that exits on it never terminates under
 * symbolic execution (#12380). */
static expr2tc fold_constant_overflow(const expr2tc &operand)
{
  const expr2tc *side_1 = nullptr;
  const expr2tc *side_2 = nullptr;
  switch (operand->expr_id)
  {
  case expr2t::add_id:
    side_1 = &to_add2t(operand).side_1;
    side_2 = &to_add2t(operand).side_2;
    break;
  case expr2t::sub_id:
    side_1 = &to_sub2t(operand).side_1;
    side_2 = &to_sub2t(operand).side_2;
    break;
  case expr2t::mul_id:
    side_1 = &to_mul2t(operand).side_1;
    side_2 = &to_mul2t(operand).side_2;
    break;
  default:
    return expr2tc();
  }

  const bool is_signed = is_signedbv_type(operand->type);
  if (
    (!is_signed && !is_unsignedbv_type(operand->type)) ||
    !is_constant_int2t(*side_1) || !is_constant_int2t(*side_2) ||
    (*side_1)->type != operand->type || (*side_2)->type != operand->type)
    return expr2tc();

  const BigInt &a = to_constant_int2t(*side_1).value;
  const BigInt &b = to_constant_int2t(*side_2).value;
  const BigInt exact = operand->expr_id == expr2t::add_id   ? a + b
                       : operand->expr_id == expr2t::sub_id ? a - b
                                                            : a * b;
  return fits_in_width(exact, operand->type->get_width(), is_signed)
           ? gen_false_expr()
           : gen_true_expr();
}

expr2tc overflow2t::do_simplify() const
{
  expr2tc folded = fold_constant_overflow(operand);
  if (!is_nil_expr(folded))
    return folded;

  // `(wideT)a * (wideT)b`: a same-signedness w1-bit and w2-bit value always
  // produce a product that fits in w1+w2 bits of that signedness, so a
  // destination at least that wide can never overflow. Without this, the SMT
  // encoding (smt_overflow.cpp, mul_id) doubles the destination width and
  // asks the solver to prove UNSAT over that wide a multiplier — a classic
  // hard case for bit-blasting solvers (#7840).
  if (!is_mul2t(operand))
    return expr2tc();

  const mul2t &mul = to_mul2t(operand);
  if (!is_typecast2t(mul.side_1) || !is_typecast2t(mul.side_2))
    return expr2tc();

  // The cast target is what the multiply actually operates on; require it to
  // match the multiply's own declared type. assert_arith_2ops_consistency
  // (irep2_expr.cpp) only checks width, never signedness, and some
  // constructions (e.g. migrate.cpp's `mul2tc(op0->type, op0, op1)` for
  // "overflow-*") set a mul's type from one operand alone. Without this
  // check, from1/from2's signedness could be read against a destination type
  // that isn't actually the type the multiplication is evaluated at.
  if (mul.side_1->type != operand->type || mul.side_2->type != operand->type)
    return expr2tc();

  const expr2tc &from1 = to_typecast2t(mul.side_1).from;
  const expr2tc &from2 = to_typecast2t(mul.side_2).from;

  const bool both_signed = is_signedbv_type(from1) && is_signedbv_type(from2) &&
                           is_signedbv_type(operand->type);
  const bool both_unsigned = is_unsignedbv_type(from1) &&
                             is_unsignedbv_type(from2) &&
                             is_unsignedbv_type(operand->type);
  if (!both_signed && !both_unsigned)
    return expr2tc();

  unsigned int w1 = from1->type->get_width();
  unsigned int w2 = from2->type->get_width();
  unsigned int dest_width = operand->type->get_width();
  if (w1 + w2 <= dest_width)
    return gen_false_expr();

  return expr2tc();
}

/* An array element or struct member against the object it may lie in: a
 * symbol, or for an element also a string literal (`&"x"[0]` is in `&"x"`). */
static expr2tc element_vs_object(const expr2tc &elem, const expr2tc &obj)
{
  if (is_index2t(elem) && (is_symbol2t(obj) || is_constant_string2t(obj)))
    return obj_equals_addr_of(to_index2t(elem).source_value, obj);
  if (is_member2t(elem) && is_symbol2t(obj))
    return obj_equals_addr_of(to_member2t(elem).source_value, obj);
  return expr2tc();
}

static expr2tc handle_symmetric_cases(const expr2tc &a, const expr2tc &b)
{
  expr2tc res = element_vs_object(a, b);
  if (!is_nil_expr(res))
    return res;
  res = element_vs_object(b, a);
  if (!is_nil_expr(res))
    return res;

  // Array element vs struct member
  if (is_index2t(a) && is_member2t(b))
    return obj_equals_addr_of(
      to_index2t(a).source_value, to_member2t(b).source_value);
  if (is_member2t(a) && is_index2t(b))
    return obj_equals_addr_of(
      to_member2t(a).source_value, to_index2t(b).source_value);

  return expr2tc(); // no match
}

/* Whether a symbol under `&` names one object of its own: a declared
 * variable or a symex-made dynamic object. Pointer-typed symbols, unions,
 * types not yet resolved, and the NULL and invalid placeholders are refused,
 * so a caller treats them as possibly the same as anything. */
static bool symbol_is_own_object(const symbol2t &s)
{
  if (
    is_pointer_type(s.type) || is_union_type(s.type) || is_symbol_type(s.type))
    return false;
  const std::string &name = s.thename.as_string();
  return name != "NULL" && name != "INVALID" &&
         !name.starts_with("symex::invalid_object");
}

/* Two such symbols with different names are different objects: each
 * declaration and each allocation gets its own name, and the SMT pointer
 * model numbers objects the same way. The same name at different renaming
 * levels can be one object or two (a recursive call's local), so that case
 * stays undecided. */
static bool distinct_named_objects(const symbol2t &a, const symbol2t &b)
{
  return a.thename != b.thename && symbol_is_own_object(a) &&
         symbol_is_own_object(b);
}

static expr2tc obj_equals_addr_of(const expr2tc &a, const expr2tc &b)
{
  if (is_symbol2t(a) && is_symbol2t(b))
  {
    if (a == b)
      return gen_true_expr();
    if (distinct_named_objects(to_symbol2t(a), to_symbol2t(b)))
      return gen_false_expr();
    return expr2tc();
  }
  else if (is_index2t(a) && is_index2t(b))
  {
    // For array elements, check if they belong to the same base array
    // In ESBMC's semantics, different elements of the same array
    // are considered part of the same object
    return obj_equals_addr_of(
      to_index2t(a).source_value, to_index2t(b).source_value);
  }
  else if (is_member2t(a) && is_member2t(b))
  {
    // For struct members, check if they belong to the same base struct
    // In ESBMC's semantics, different members of the same struct
    // are considered part of the same object
    return obj_equals_addr_of(
      to_member2t(a).source_value, to_member2t(b).source_value);
  }
  else if (is_constant_string2t(a) && is_constant_string2t(b))
  {
    bool val = (to_constant_string2t(a).value == to_constant_string2t(b).value);
    if (val)
      return gen_true_expr();

    return gen_false_expr();
  }

  expr2tc res = handle_symmetric_cases(a, b);
  if (!is_nil_expr(res))
    return res;

  // We can't determine if they are the same object
  return expr2tc();
}

static bool is_null_pointer(const expr2tc &expr)
{
  // Check for explicit NULL symbol
  if (is_symbol2t(expr) && to_symbol2t(expr).get_symbol_name() == "NULL")
    return true;

  return false;
}

expr2tc same_object2t::do_simplify() const
{
  expr2tc op1 = side_1;
  expr2tc op2 = side_2;

  // Look through typecast expressions to find the actual operands.
  // Defensive even after operands-first simplify: typecast2t::do_simplify
  // only strips when types match exactly; pointer-to-pointer different-
  // subtype casts may still be present here.
  while (is_typecast2t(op1))
    op1 = to_typecast2t(op1).from;
  while (is_typecast2t(op2))
    op2 = to_typecast2t(op2).from;

  // Handle NULL pointer comparisons first
  bool op1_is_null = is_null_pointer_value(op1);
  bool op2_is_null = is_null_pointer_value(op2);

  if (op1_is_null && op2_is_null)
    return gen_true_expr(); // Both NULL

  // Exactly one side is NULL: can the other side equal NULL? &x is the
  // address of a real object, never NULL, so they're definitely different
  // objects. Symbols (pointer variables) might hold NULL — leave to SMT.
  if (op1_is_null && address_of_is_provably_non_null(op2))
    return gen_false_expr();
  if (op2_is_null && address_of_is_provably_non_null(op1))
    return gen_false_expr();

  // Handle address-of expressions
  if (is_address_of2t(op1) && is_address_of2t(op2))
    return obj_equals_addr_of(
      to_address_of2t(op1).ptr_obj, to_address_of2t(op2).ptr_obj);

  // Addresses into one named object, whatever the constant offsets
  if (
    expr2tc root = named_root_object(op1);
    !is_nil_expr(root) && root == named_root_object(op2))
    return gen_true_expr();

  // One pointer symbol; different symbols may hold the same value, so the
  // solver decides those
  if (is_symbol2t(op1) && op1 == op2)
    return gen_true_expr();

  // If we can't simplify, return empty expression
  return expr2tc();
}

expr2tc concat2t::do_simplify() const
{
  // Two-constant fold: concat(c1, c2) places c1 in the high bits, c2 in the
  // low bits, so the combined value is c1 * 2^width(c2) + c2. Operands-first
  // ordering means a chain like concat(c1, concat(c2, c3)) folds bottom-up
  // — the inner concat folds first, then the outer two-constant fold fires.
  if (is_constant_int2t(side_1) && is_constant_int2t(side_2))
  {
    const BigInt &value1 = to_constant_int2t(side_1).value;
    const BigInt &value2 = to_constant_int2t(side_2).value;

    assert(!value1.is_negative());
    assert(!value2.is_negative());

    BigInt accuml = value1;
    accuml *= BigInt::power2(side_2->type->get_width());
    accuml += value2;

    return constant_int2tc(type, accuml);
  }

  // concat(0, x) -> zext(x). When the high bits are constant zero, the
  // result is x with its width zero-extended. ESBMC's typecast widens by
  // sign-extending signed sources, so emitting a plain typecast2tc is
  // unsound for signed x: e.g. signed 8-bit 0xff would become 0xffff
  // instead of the bit-preserving 0x00ff that concat semantics require.
  // Restrict to unsigned/bool sources, where typecast widening is already
  // a zero-extension. For signed, route through the unsigned-of-same-width
  // intermediate so the widening cast becomes zero-extension.
  if (is_constant_int2t(side_1) && to_constant_int2t(side_1).value.is_zero())
  {
    if (is_unsignedbv_type(side_2) || is_bool_type(side_2))
      return typecast2tc(type, side_2);
    if (is_signedbv_type(side_2))
    {
      const unsigned w = side_2->type->get_width();
      expr2tc unsigned_x = typecast2tc(unsignedbv_type2tc(w), side_2);
      return typecast2tc(type, unsigned_x);
    }
  }

  // Detect pattern: nested CONCATs of byte_extracts
  std::function<void(const expr2tc &, std::vector<expr2tc> &)> collect_leaves;
  collect_leaves = [&](const expr2tc &e, std::vector<expr2tc> &leaves) {
    if (is_concat2t(e))
    {
      const concat2t &c = to_concat2t(e);
      collect_leaves(c.side_1, leaves);
      collect_leaves(c.side_2, leaves);
    }
    else
    {
      leaves.push_back(e);
    }
  };

  // Collect concat leaves directly from side_1/side_2 instead of cloning
  // the whole subtree. The lambda dispatches on the operand's expr_id, so
  // it doesn't need a wrapping concat2tc to traverse our own children.
  std::vector<expr2tc> leaves;
  collect_leaves(side_1, leaves);
  collect_leaves(side_2, leaves);

  // Quick exit if not enough leaves or not all byte extracts
  if (leaves.size() < 2)
    return expr2tc();

  for (const auto &leaf : leaves)
  {
    if (!is_byte_extract2t(leaf) || leaf->type->get_width() != 8)
      return expr2tc();
  }

  // Verify all from same source with contiguous offsets
  const byte_extract2t &first_be = to_byte_extract2t(leaves[0]);
  expr2tc source = first_be.source_value;
  bool big_endian = first_be.big_endian;

  // Only optimize complete reconstructions where widths match
  if (
    leaves.size() * 8 != type->get_width() ||
    source->type->get_width() != type->get_width() || big_endian)
    return expr2tc();

  std::vector<BigInt> offsets;
  for (const auto &leaf : leaves)
  {
    const byte_extract2t &be = to_byte_extract2t(leaf);

    if (
      be.source_value != source || be.big_endian != big_endian ||
      !is_constant_int2t(be.source_offset))
      return expr2tc();

    offsets.push_back(to_constant_int2t(be.source_offset).value);
  }

  // Check for contiguous sequence: [n-1, n-2, ..., 1, 0] (little-endian only;
  // big-endian was rejected above pending careful endianness verification).
  for (size_t i = 0; i < offsets.size(); i++)
  {
    BigInt expected = BigInt(offsets.size() - 1 - i);
    if (offsets[i] != expected)
      return expr2tc();
  }

  if (source->type == type)
  {
    // Types match exactly - return as-is
    return source;
  }
  else
  {
    // Same width, different types - use bitcast for bit reinterpretation
    expr2tc result = bitcast2tc(type, source);
    return result;
  }
}

expr2tc extract2t::do_simplify() const
{
  assert(is_bv_type(type));

  // Full-width extract is a no-op when the types match. extract(x, w-1, 0)
  // selects every bit of x; the rewrite avoids emitting a redundant op.
  if (lower == 0 && from->type == type && upper + 1 == from->type->get_width())
    return from;

  // extract(concat(a, b), upper, lower) where the extract lies entirely in
  // one side of the concat collapses to that side. Symex emits this shape
  // routinely as the inverse of the byte-level concat reconstruction.
  if (is_concat2t(from))
  {
    const concat2t &c = to_concat2t(from);
    unsigned low_w = c.side_2->type->get_width();

    // Extract entirely in the high side: shift bit positions down by low_w.
    if (lower >= low_w)
      return extract2tc(type, c.side_1, upper - low_w, lower - low_w);

    // Extract entirely in the low side: bit positions are unchanged.
    if (upper < low_w)
      return extract2tc(type, c.side_2, upper, lower);
  }

  if (!is_constant_int2t(from))
    return expr2tc();

  // If you're hitting this, a non-bitfield related piece of code is now
  // generating extracts, and you have to consider performing extracts on
  // negative numbers.
  assert(is_unsignedbv_type(from->type));
  const BigInt &theint = to_constant_int2t(from).value;
  assert(!theint.is_negative());
  if (!theint.is_uint64())
    return expr2tc();

  // Take the value, mask and shift.
  uint64_t theval = theint.to_uint64();
  theval >>= lower;
  if (upper + 1 < 64)
    theval &= ~(~0ULL << (upper + 1));
  bool isneg = (theval >> upper) & 1;

  if (is_signedbv_type(type) && isneg)
  {
    // Type punning.
    union
    {
      int64_t sign;
      uint64_t nosign;
    } totallytmp;

    theval |= 0xFFFFFFFFFFFFFFFFULL << upper;
    totallytmp.nosign = theval;
    return constant_int2tc(type, BigInt(totallytmp.sign));
  }

  return constant_int2tc(type, BigInt(theval));
}

expr2tc sizeof2t::do_simplify() const
{
  // Unwrap to the eagerly-computed byte size (esbmc/esbmc#5337). `value`
  // already holds clang's authoritative sizeof (or the VLA byte-size
  // expression), so no recomputation is needed here. Re-type to this node's own
  // size type if they differ, so an arithmetic context built around the node
  // (e.g. `n*sizeof(T)`) never sees a width/sign-mismatched operand once the
  // node folds.
  if (value->type == type)
    return value;
  return typecast2tc(type, value);
}

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_floatbv_1op(const type2tc &type, const expr2tc &value)
{
  if (!is_number_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so `value` is already simplified.
  const expr2tc &to_simplify = value;
  if (!is_constant_expr(to_simplify))
    return expr2tc();

  expr2tc simpl_res;

  if (is_fixedbv_type(value))
  {
    std::function<constant_fixedbv2t &(expr2tc &)> to_constant =
      (constant_fixedbv2t & (*)(expr2tc &)) to_constant_fixedbv2t;

    simpl_res =
      TFunctor<constant_fixedbv2t>::simplify(to_simplify, to_constant);
  }
  else if (is_floatbv_type(value))
  {
    std::function<constant_floatbv2t &(expr2tc &)> to_constant =
      (constant_floatbv2t & (*)(expr2tc &)) to_constant_floatbv2t;

    simpl_res =
      TFunctor<constant_floatbv2t>::simplify(to_simplify, to_constant);
  }
  else
    return expr2tc();

  return typecast_check_return(type, simpl_res);
}

template <class constant_type>
struct Isnantor
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    expr2tc c = number;
    return constant_bool2tc(to_constant(c).value.is_NaN());
  }
};

expr2tc isnan2t::do_simplify() const
{
  // Negation and absolute value preserve NaN classification (IEEE 754
  // operations only flip / clear the sign bit, no payload change).
  if (is_neg2t(value))
    return isnan2tc(to_neg2t(value).value);
  if (is_abs2t(value))
    return isnan2tc(to_abs2t(value).value);

  return simplify_floatbv_1op<Isnantor, isnan2t>(type, value);
}

template <class constant_type>
struct Isinftor
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    expr2tc c = number;
    return constant_bool2tc(to_constant(c).value.is_infinity());
  }
};

expr2tc isinf2t::do_simplify() const
{
  // Negation and absolute value preserve the infinity classification.
  if (is_neg2t(value))
    return isinf2tc(to_neg2t(value).value);
  if (is_abs2t(value))
    return isinf2tc(to_abs2t(value).value);

  return simplify_floatbv_1op<Isinftor, isinf2t>(type, value);
}

template <class constant_type>
struct Isnormaltor
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    expr2tc c = number;
    return constant_bool2tc(to_constant(c).value.is_normal());
  }
};

expr2tc isnormal2t::do_simplify() const
{
  // Negation and absolute value preserve the normal/subnormal/zero/inf/NaN
  // classification — only the sign bit changes.
  if (is_neg2t(value))
    return isnormal2tc(to_neg2t(value).value);
  if (is_abs2t(value))
    return isnormal2tc(to_abs2t(value).value);

  return simplify_floatbv_1op<Isnormaltor, isnormal2t>(type, value);
}

template <class constant_type>
struct Isfinitetor
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    expr2tc c = number;
    return constant_bool2tc(to_constant(c).value.is_finite());
  }
};

expr2tc isfinite2t::do_simplify() const
{
  // Negation and absolute value preserve the finite classification.
  if (is_neg2t(value))
    return isfinite2tc(to_neg2t(value).value);
  if (is_abs2t(value))
    return isfinite2tc(to_abs2t(value).value);

  return simplify_floatbv_1op<Isfinitetor, isfinite2t>(type, value);
}

template <class constant_type>
struct Signbittor
{
  static expr2tc simplify(
    const expr2tc &number,
    std::function<constant_type &(expr2tc &)> to_constant)
  {
    auto c = number;
    return constant_bool2tc(to_constant(c).value.get_sign());
  }
};

// No fold of signbit(neg(x)) or signbit(abs(x)): under --fixedbv and --ir
// neither flips or clears the sign the way IEEE 754 does.
expr2tc signbit2t::do_simplify() const
{
  return simplify_floatbv_1op<Signbittor, signbit2t>(type, operand);
}

expr2tc popcount2t::do_simplify() const
{
  // popcount(bswap(x)) = popcount(x). Byte-swap permutes bits but doesn't
  // add or remove any. Lets a constant-folded inner popcount fire if x is
  // itself constant, and shrinks the AST otherwise.
  if (is_bswap2t(operand))
    return popcount2tc(to_bswap2t(operand).value);

  if (!is_constant_int2t(operand))
    return expr2tc();

  // Use integer2binary at the operand's fixed BV width: integer2string
  // emits a magnitude/sign textual form (e.g. "-101" for -5), so counting
  // '1' chars on a negative signed BV value would miss the high one-bits
  // of two's-complement. integer2binary returns the exact two's-
  // complement bit pattern.
  const BigInt &v = to_constant_int2t(operand).value;
  std::string bin = integer2binary(v, operand->type->get_width());
  return constant_int2tc(type, count(bin.begin(), bin.end(), '1'));
}

expr2tc bswap2t::do_simplify() const
{
  // bswap(bswap(x)) = x. Reversing byte order twice is identity. Catches
  // defensive byte-swaps inserted by frontends and the symmetric
  // user-code "swap to network order, swap back" pattern.
  if (is_bswap2t(value) && to_bswap2t(value).value->type == type)
    return to_bswap2t(value).value;

  // Single-byte bswap is a no-op for any operand. Constant-fold loop below
  // already returns the same value for constant 8-bit operands, but
  // symbolic 8-bit operands would emit a useless bswap2t otherwise.
  if (type->get_width() <= 8 && value->type == type)
    return value;

  if (!is_constant_int2t(value))
    return expr2tc();

  const std::size_t bits_per_byte = 8;
  const std::size_t width = type->get_width();
  // Normalize to the unsigned two's-complement bit pattern. BigInt
  // arithmetic with shifts/modulo on a negative value produces signed
  // results that don't match byte-level 2c; round-trip through
  // integer2binary at the fixed width to get the exact bits, then
  // re-interpret as unsigned.
  const BigInt &raw = to_constant_int2t(value).value;
  BigInt v = binary2integer(integer2binary(raw, width), false);

  std::vector<BigInt> bytes;
  // take apart
  for (std::size_t bit = 0; bit < width; bit += bits_per_byte)
    bytes.push_back((v >> bit) % power(2, bits_per_byte));

  // put back together, but backwards
  BigInt new_value = 0;
  for (std::size_t bit = 0; bit < width; bit += bits_per_byte)
  {
    assert(!bytes.empty());
    new_value += bytes.back() << bit;
    bytes.pop_back();
  }

  // For a signedbv result type, from_integer will reinterpret the
  // unsigned bit pattern as signed via the same binary round-trip.
  return from_integer(new_value, type);
}

/// The 2-op float functors fold into a copy of the first operand; drop its
/// source spelling, which c_expr2string would print in place of the value.
static void drop_float_cformat(expr2tc &e)
{
  if (is_constant_floatbv2t(e))
    to_constant_floatbv2t(e).cformat = irep_idt();
}

template <template <typename> class TFunctor, typename constructor>
static expr2tc simplify_floatbv_2ops(
  const type2tc &type,
  const expr2tc &side_1,
  const expr2tc &side_2,
  const expr2tc &rounding_mode)
{
  assert(
    is_vector_type(type) ? is_floatbv_type(to_vector_type(type).subtype)
                         : is_floatbv_type(type));

  if (!is_number_type(type) && !is_pointer_type(type) && !is_vector_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the operands are already simplified. Local copies are kept because
  // the int->float coercion below mutates them in place.
  expr2tc simplified_side_1 = side_1;
  expr2tc simplified_side_2 = side_2;

  // Robustness: some frontends may build floatbv ops with integer/bool
  // constants as operands. Coerce them to float constants before trying
  // float simplification to avoid malformed FP nodes reaching the solver.
  if (is_floatbv_type(type) && is_constant_int2t(rounding_mode))
  {
    const BigInt rm_value = to_constant_int2t(rounding_mode).value;
    const auto rm = ieee_floatt::rounding_modet(rm_value.to_int64());
    const ieee_float_spect target_spec(to_floatbv_type(type));

    auto coerce_to_float_constant = [&](expr2tc &side) {
      if (is_constant_floatbv2t(side))
        return;

      if (is_constant_int2t(side))
      {
        ieee_floatt fp;
        fp.rounding_mode = rm;
        fp.spec = target_spec;
        fp.from_integer(to_constant_int2t(side).value);
        side = constant_floatbv2tc(fp);
        return;
      }

      if (is_constant_bool2t(side))
      {
        ieee_floatt fp;
        fp.rounding_mode = rm;
        fp.spec = target_spec;
        fp.from_integer(BigInt(to_constant_bool2t(side).value ? 1 : 0));
        side = constant_floatbv2tc(fp);
      }
    };

    coerce_to_float_constant(simplified_side_1);
    coerce_to_float_constant(simplified_side_2);
  }

  // Try to handle NaN
  if (
    is_constant_floatbv2t(simplified_side_1) &&
    to_constant_floatbv2t(simplified_side_1).value.is_NaN())
    return simplified_side_1;

  if (
    is_constant_floatbv2t(simplified_side_2) &&
    to_constant_floatbv2t(simplified_side_2).value.is_NaN())
    return simplified_side_2;

  if (
    !is_constant_expr(simplified_side_1) ||
    !is_constant_expr(simplified_side_2) || !is_constant_int2t(rounding_mode))
  {
    // Were we able to simplify the sides?
    if ((side_1 != simplified_side_1) || (side_2 != simplified_side_2))
    {
      expr2tc new_op = make_irep<constructor>(
        type, simplified_side_1, simplified_side_2, rounding_mode);

      return typecast_check_return(type, new_op);
    }

    return expr2tc();
  }

  expr2tc simpl_res = expr2tc();

  if (is_vector_type(type))
  {
    std::function<bool(const expr2tc &)> is_constant =
      (bool (*)(const expr2tc &))&is_constant_floatbv2t;

    std::function<ieee_floatt &(expr2tc &)> get_value =
      [](expr2tc &c) -> ieee_floatt & {
      return to_constant_floatbv2t(c).value;
    };

    simpl_res = TFunctor<ieee_floatt>::simplify(
      simplified_side_1,
      simplified_side_2,
      rounding_mode,
      is_constant,
      get_value);
  }
  else if (
    is_floatbv_type(simplified_side_1) || is_floatbv_type(simplified_side_2))
  {
    std::function<bool(const expr2tc &)> is_constant =
      (bool (*)(const expr2tc &))&is_constant_floatbv2t;

    std::function<ieee_floatt &(expr2tc &)> get_value =
      [](expr2tc &c) -> ieee_floatt & {
      return to_constant_floatbv2t(c).value;
    };

    simpl_res = TFunctor<ieee_floatt>::simplify(
      simplified_side_1,
      simplified_side_2,
      rounding_mode,
      is_constant,
      get_value);
    drop_float_cformat(simpl_res);
  }
  else
  {
    // Do not abort on unexpected constant operand kinds; just skip
    // simplification for this node and keep the original expression.
    return expr2tc();
  }

  return typecast_check_return(type, simpl_res);
}

template <class constant_type>
struct IEEE_addtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const expr2tc &rm,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [&rm](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return ieee_add2tc(t, e1, e2, rm);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    // Two constants? Simplify to result of the addition
    if (is_constant(op1) && is_constant(op2))
    {
      ieee_floatt::rounding_modet mode =
        static_cast<ieee_floatt::rounding_modet>(
          to_constant_int2t(rm).value.to_int64());

      expr2tc c1 = op1;
      get_value(c1).rounding_mode = mode;

      expr2tc c2 = op2;
      get_value(c2).rounding_mode = mode;

      get_value(c1) += get_value(c2);
      return c1;
    }

    return expr2tc();
  }
};

expr2tc ieee_add2t::do_simplify() const
{
  return simplify_floatbv_2ops<IEEE_addtor, ieee_add2t>(
    type, side_1, side_2, rounding_mode);
}

template <class constant_type>
struct IEEE_subtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const expr2tc &rm,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [&rm](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return ieee_sub2tc(t, e1, e2, rm);
      };
      return distribute_vector_operation(op, op1, op2);
    }
    // Two constants? Simplify to result of the subtraction
    if (is_constant(op1) && is_constant(op2))
    {
      ieee_floatt::rounding_modet mode =
        static_cast<ieee_floatt::rounding_modet>(
          to_constant_int2t(rm).value.to_int64());

      expr2tc c1 = op1;
      get_value(c1).rounding_mode = mode;

      expr2tc c2 = op2;
      get_value(c2).rounding_mode = mode;

      get_value(c1) -= get_value(c2);
      return c1;
    }

    return expr2tc();
  }
};

expr2tc ieee_sub2t::do_simplify() const
{
  return simplify_floatbv_2ops<IEEE_subtor, ieee_sub2t>(
    type, side_1, side_2, rounding_mode);
}

template <class constant_type>
struct IEEE_multor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const expr2tc &rm,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    // Is a vector operation ? Apply the op
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [&rm](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return ieee_mul2tc(t, e1, e2, rm);
      };
      return distribute_vector_operation(op, op1, op2);
    }

    // Two constants? Simplify to result of the multiplication
    if (is_constant(op1) && is_constant(op2))
    {
      ieee_floatt::rounding_modet mode =
        static_cast<ieee_floatt::rounding_modet>(
          to_constant_int2t(rm).value.to_int64());

      expr2tc c1 = op1;
      get_value(c1).rounding_mode = mode;

      expr2tc c2 = op2;
      get_value(c2).rounding_mode = mode;

      get_value(c1) *= get_value(c2);
      return c1;
    }

    // x * 1 = x and 1 * x = x. Sound under IEEE 754: NaN propagates (NaN*1=
    // NaN, returning op preserves the NaN), zero stays zero with its sign,
    // and infinity stays infinity with its sign. Mirrors the existing
    // x / 1 = x rule in IEEE_divtor.
    if (is_constant(op2))
    {
      expr2tc c2 = op2;
      if (get_value(c2) == 1)
        return op1;
    }
    if (is_constant(op1))
    {
      expr2tc c1 = op1;
      if (get_value(c1) == 1)
        return op2;
    }

    return expr2tc();
  }
};

expr2tc ieee_mul2t::do_simplify() const
{
  return simplify_floatbv_2ops<IEEE_multor, ieee_mul2t>(
    type, side_1, side_2, rounding_mode);
}

template <class constant_type>
struct IEEE_divtor
{
  static expr2tc simplify(
    const expr2tc &op1,
    const expr2tc &op2,
    const expr2tc &rm,
    const std::function<bool(const expr2tc &)> &is_constant,
    std::function<constant_type &(expr2tc &)> get_value)
  {
    if (is_constant_vector2t(op1) || is_constant_vector2t(op2))
    {
      auto op = [&rm](const type2tc &t, const expr2tc &e1, const expr2tc &e2) {
        return ieee_div2tc(t, e1, e2, rm);
      };
      return distribute_vector_operation(op, op1, op2);
    }
    // Two constants? Simplify to result of the division
    if (is_constant(op1) && is_constant(op2))
    {
      ieee_floatt::rounding_modet mode =
        static_cast<ieee_floatt::rounding_modet>(
          to_constant_int2t(rm).value.to_int64());

      expr2tc c1 = op1;
      get_value(c1).rounding_mode = mode;

      expr2tc c2 = op2;
      get_value(c2).rounding_mode = mode;

      get_value(c1) /= get_value(c2);
      return c1;
    }

    if (is_constant(op2))
    {
      ieee_floatt::rounding_modet mode =
        static_cast<ieee_floatt::rounding_modet>(
          to_constant_int2t(rm).value.to_int64());

      expr2tc c2 = op2;
      get_value(c2).rounding_mode = mode;

      // Denominator is one? Exact for all rounding modes.
      if (get_value(c2) == 1)
        return op1;
    }

    return expr2tc();
  }
};

expr2tc ieee_div2t::do_simplify() const
{
  return simplify_floatbv_2ops<IEEE_divtor, ieee_div2t>(
    type, side_1, side_2, rounding_mode);
}

expr2tc ieee_rem2t::do_simplify() const
{
  // The operation is exact, so no rounding mode participates.
  // Under --fixedbv the libm models' ieee_rem nodes are fixedbv (#10774).
  if (!is_floatbv_type(type))
    return expr2tc();
  const ieee_float_spect spec(to_floatbv_type(type));

  if (is_constant_floatbv2t(side_1))
  {
    const ieee_floatt &v1 = to_constant_floatbv2t(side_1).value;
    // NaN % y and inf % y are NaN for every y.
    if (v1.is_NaN() || v1.is_infinity())
      return constant_floatbv2tc(ieee_floatt::NaN(spec));
  }

  if (is_constant_floatbv2t(side_2))
  {
    const ieee_floatt &v2 = to_constant_floatbv2t(side_2).value;
    // x % NaN and x % 0 are NaN for every x.
    if (v2.is_NaN() || v2.is_zero())
      return constant_floatbv2tc(ieee_floatt::NaN(spec));

    if (is_constant_floatbv2t(side_1))
    {
      // NaN and infinite x returned above. x % inf and 0 % y are x itself,
      // including the sign of a zero.
      ieee_floatt r = to_constant_floatbv2t(side_1).value;
      if (v2.is_infinity() || r.is_zero())
        return side_1;

      // The host's remainder is exact too (IEC 60559 remainder, C17 F.10.7.2).
      if (r.is_double())
        r.from_double(std::remainder(r.to_double(), v2.to_double()));
      else if (r.is_float())
        r.from_float(std::remainder(r.to_float(), v2.to_float()));
      else
        return expr2tc();
      return constant_floatbv2tc(r);
    }
  }

  return expr2tc();
}

// Whether fma(x, y, z) is a NaN whatever the rounding mode.
static bool
fma_yields_nan(const ieee_floatt &x, const ieee_floatt &y, const ieee_floatt &z)
{
  // A NaN operand gives NaN. So does 0 * Inf or Inf * 0, which is a domain
  // error whether or not z is a NaN.
  if (x.is_NaN() || y.is_NaN() || z.is_NaN())
    return true;
  if ((x.is_zero() && y.is_infinity()) || (y.is_zero() && x.is_infinity()))
    return true;

  // If x*y is an exact infinity and z is an infinity with the opposite sign,
  // NaN is returned and FE_INVALID is raised. The exact product of two finite
  // operands is finite even when rounding it alone would overflow, so test the
  // operands rather than a rounded x * y (#9426).
  const bool product_sign = x.get_sign() != y.get_sign();
  return (x.is_infinity() || y.is_infinity()) && z.is_infinity() &&
         product_sign != z.get_sign();
}

expr2tc ieee_fma2t::do_simplify() const
{
  assert(is_floatbv_type(type));

  if (!is_number_type(type) && !is_pointer_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so the three values are already simplified.
  if (
    !is_constant_expr(value_1) || !is_constant_expr(value_2) ||
    !is_constant_expr(value_3) || !is_constant_int2t(rounding_mode))
    return expr2tc();

  ieee_floatt n1 = to_constant_floatbv2t(value_1).value;
  ieee_floatt n2 = to_constant_floatbv2t(value_2).value;
  ieee_floatt n3 = to_constant_floatbv2t(value_3).value;

  if (!fma_yields_nan(n1, n2, n3))
    return expr2tc();
  n1.make_NaN();
  return constant_floatbv2tc(n1);
}

expr2tc ieee_sqrt2t::do_simplify() const
{
  if (!is_number_type(type))
    return expr2tc();

  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so `value` is already simplified.
  if (!is_constant_floatbv2t(value))
    return expr2tc();

  ieee_floatt n = to_constant_floatbv2t(value).value;
  if (n < 0)
  {
    n.make_NaN();
    return constant_floatbv2tc(n);
  }

  // sqrt(x) = x for x in {NaN, +/-0, +inf}. NaN and infinity propagate, and
  // sqrt(-0) is -0 / sqrt(+0) is +0 — both equal to the input.
  if (n.is_NaN() || n.is_zero() || n.is_infinity())
    return typecast_check_return(type, value);

  // Only --ir-ieee needs it: its sqrt of a non-square is an enclosure that
  // admits values one rounding step off, so a constant must be folded exactly.
  // The host's sqrt is correctly rounded to nearest-even, the only mode folded.
  if (
    !config.options.get_bool_option("int-encoding") ||
    !is_constant_int2t(rounding_mode) ||
    to_constant_int2t(rounding_mode).value != ieee_floatt::ROUND_TO_EVEN)
    return expr2tc();
  if (n.is_double())
    n.from_double(std::sqrt(n.to_double()));
  else if (n.is_float())
    n.from_float(std::sqrt(n.to_float()));
  else
    return expr2tc();
  return constant_floatbv2tc(n);
}

expr2tc constant_struct2t::do_simplify() const
{
  return expr2tc();
}

expr2tc constant_array2t::do_simplify() const
{
  // Don't fold uniform constant_array N to constant_array_of. The SMT
  // encoding for array_of (default_convert_array_of in smt_conv.cpp) writes
  // the initializer at *every* domain index, including indices past the
  // array's declared size — making out-of-bounds reads of the resulting
  // SMT array return the initializer instead of an unconstrained value.
  // For finite arrays under --no-bounds-check, that hides OOB-read
  // assertion violations. Leave constant_array as-is and let array_create
  // (smt_conv.cpp) populate only the actual range.
  return expr2tc();
}

expr2tc byte_extract2t::do_simplify() const
{
  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so source_value and source_offset are already simplified. Operand-
  // change rebuilding is handled by the framework.
  const expr2tc &src = source_value;
  const expr2tc &off = source_offset;

  // Read-after-write on the same source: byte_extract(byte_update(s, off1,
  // v), off2) folds when both offsets are constant AND the update is a
  // single byte. ESBMC's BV byte_update lowering writes exactly one byte
  // (asserting width(update_value) == 8); a wider update_value here would
  // mean we're inferring multi-byte semantics that don't hold at the
  // solver layer, so reading off+1 etc. could fabricate bytes from the
  // wider value that the SMT model never actually wrote.
  if (
    is_byte_update2t(src) && is_constant_int2t(off) &&
    is_constant_int2t(to_byte_update2t(src).source_offset))
  {
    const byte_update2t &bu = to_byte_update2t(src);
    const BigInt &off1 = to_constant_int2t(bu.source_offset).value;
    const BigInt &off2 = to_constant_int2t(off).value;
    // Three constraints all required:
    //   1. The extract result must be a single byte. A wider extract that
    //      overlaps the update would need to splice the update byte with
    //      bytes from the original source, which we don't model here.
    //   2. The update value must be a single byte. ESBMC's BV byte_update
    //      lowering writes exactly one byte; a wider update_value would
    //      mean we're inferring multi-byte semantics that don't hold at
    //      the solver layer.
    //   3. Endianness flags must match.
    if (
      off1.is_uint64() && off2.is_uint64() && type->get_width() == 8 &&
      bu.update_value->type->get_width() == 8 && bu.big_endian == big_endian)
    {
      uint64_t lo = off1.to_uint64();
      uint64_t r = off2.to_uint64();
      // Bounds check: the SMT byte_update lowering treats an out-of-bounds
      // src_offset as a no-op (smt_byteops.cpp:499-500), and byte_extract
      // at an OOB offset returns an out_of_bounds_byte_extract sentinel
      // (smt_byteops.cpp:187-191). Folding the read-after-write to the
      // update value would replace those backend semantics with the byte
      // we'd have written, hiding any OOB-read effect. Require both
      // offsets to be in range; if either is out of bounds, leave the
      // expression unsimplified.
      const BigInt source_bytes =
        type_byte_size(bu.source_value->type, migrate_namespace_lookup);
      if (
        !source_bytes.is_uint64() || lo >= source_bytes.to_uint64() ||
        r >= source_bytes.to_uint64())
      {
        return expr2tc();
      }
      if (r != lo)
      {
        // Update doesn't touch this byte; see through to the original source.
        return byte_extract2tc(type, bu.source_value, off, big_endian);
      }
      // Update writes the single byte at off2; the byte_extract result is
      // exactly the update_value (with the byte type).
      if (bu.update_value->type == type)
        return bu.update_value;
      return typecast2tc(type, bu.update_value);
    }
  }

  if (is_array_type(src))
  {
    const array_type2t &at = to_array_type(src->type);
    if (is_bv_type(at.subtype) && at.subtype->get_width() == type->get_width())
      return bitcast2tc(type, index2tc(at.subtype, src, off));
  }

  if (is_constant_int2t(off) && type == get_uint8_type())
  {
    const BigInt &off_value = to_constant_int2t(off).value;
    if (src->type == type && off_value.is_zero())
      return src;

    if (off_value.is_uint64() && is_constant_expr(src))
    {
      uint64_t off64 = off_value.to_uint64();
      if (is_constant_int2t(src) && off64 * 8 >= off64)
      {
        off64 *= 8;
        const BigInt &src_value = to_constant_int2t(src).value;
        bool neg = is_signedbv_type(src) && src_value.is_negative();
        unsigned width = src->type->get_width();
        /* width bits in ss...ss|...|ssssssss|xxxxxxxx|xxxxxxxx|...|xxxxxxxx|
         * at most 64 bits x; s = neg ? 1 : 0; off64 is in bits */
        if (
          (neg ? src_value.is_int64() : src_value.is_uint64()) &&
          off64 + 8 <= width)
        {
          /* We assume two's complement, as does do_bit_munge_operation() */

          /* constant repetition of sign bit? */
          if (big_endian ? off64 + 64 + 8 <= width : off64 >= 64)
            return constant_int2tc(type, BigInt(neg ? 0xff : 0x00));
          /* now we know that we are extracting part of |xxxxxxxx|...|xxxxxxxx|
           */
          uint64_t x = neg ? src_value.to_int64() : src_value.to_uint64();
          if (big_endian)
          {
            /* off64 + 64 + 8 > width and off64 + 8 <= width
             * i.e. width-off64-8 in [0,64) */
            off64 = width - off64 - 8;
          }
          return constant_int2tc(type, BigInt((x >> off64) & 0xff));
        }
        /* XXX how to simplify this? */
      }
    }
  }

  return expr2tc();
}

expr2tc byte_update2t::do_simplify() const
{
  // expr2t::simplify walks operands bottom-up before invoking do_simplify,
  // so source_value, source_offset, and update_value are already simplified.
  if (
    !is_constant_int2t(source_value) || !is_constant_int2t(source_offset) ||
    !is_constant_int2t(update_value))
    return expr2tc();

  std::string value = integer2binary(
    to_constant_int2t(update_value).value, update_value->type->get_width());
  std::string src_value = integer2binary(
    to_constant_int2t(source_value).value, source_value->type->get_width());

  // Reject offsets that don't fit in unsigned 64-bit, are negative, or
  // when src_offset * 8 + value.length() would overflow / fall outside
  // the source. Computing src_offset as a plain `int` and multiplying
  // by 8 used to silently truncate large constant offsets before the
  // bounds check, leaving the simplifier path open to crafted IR.
  const BigInt &off_big = to_constant_int2t(source_offset).value;
  if (!off_big.is_uint64())
    return expr2tc();
  uint64_t src_offset = off_big.to_uint64();
  // src_offset * 8 must fit in uint64_t, and the resulting range must lie
  // within src_value. Use a portable divide-based overflow check (works
  // on MSVC, which doesn't expose __builtin_mul_overflow): if multiplying
  // would overflow, src_offset > UINT64_MAX / 8.
  if (src_offset > std::numeric_limits<uint64_t>::max() / 8)
    return expr2tc();
  uint64_t bit_offset = src_offset * 8;
  // Overflow-safe bounds check: a naive bit_offset + value.length() > N
  // can wrap when bit_offset is near UINT64_MAX. Test bit_offset against
  // the source length first, then test the remaining tail length without
  // any addition. Also ensure bit_offset fits the platform's size_t.
  if (bit_offset > std::numeric_limits<size_t>::max())
    return expr2tc();
  if (bit_offset > src_value.length())
    return expr2tc();
  if (value.length() > src_value.length() - bit_offset)
    return expr2tc();

  // Reverse both the source value and the value that will be updated if we are
  // assuming little endian, because in string the pos 0 is the leftmost element
  // while in bvs, pos 0 is the rightmost bit
  if (!big_endian)
  {
    std::reverse(src_value.begin(), src_value.end());
    std::reverse(value.begin(), value.end());
  }

  src_value.replace(static_cast<size_t>(bit_offset), value.length(), value);

  // Reverse back
  if (!big_endian)
    std::reverse(src_value.begin(), src_value.end());

  return typecast_check_return(
    type,
    constant_int2tc(
      get_uint_type(src_value.length()), string2integer(src_value, 2)));
}

// Nil-returning do_simplify stubs for classes that ride a fold macro
// declaring an out-of-line override but have no per-class simplification
// rule yet. Each just defers to expr2t's default behaviour.
#define ESBMC_NIL_SIMPLIFY(name)                                               \
  expr2tc name##2t ::do_simplify() const                                       \
  {                                                                            \
    return expr2tc();                                                          \
  }

ESBMC_NIL_SIMPLIFY(valid_object)
ESBMC_NIL_SIMPLIFY(races_check)
ESBMC_NIL_SIMPLIFY(deallocated_obj)
ESBMC_NIL_SIMPLIFY(unknown)
ESBMC_NIL_SIMPLIFY(invalid)
ESBMC_NIL_SIMPLIFY(null_object)
ESBMC_NIL_SIMPLIFY(capability_base)
ESBMC_NIL_SIMPLIFY(capability_top)
ESBMC_NIL_SIMPLIFY(dynamic_size)
ESBMC_NIL_SIMPLIFY(code_expression)
ESBMC_NIL_SIMPLIFY(code_return)
ESBMC_NIL_SIMPLIFY(code_free)
ESBMC_NIL_SIMPLIFY(code_cpp_del_array)
ESBMC_NIL_SIMPLIFY(code_cpp_delete)
ESBMC_NIL_SIMPLIFY(code_decl)
ESBMC_NIL_SIMPLIFY(code_dead)
ESBMC_NIL_SIMPLIFY(new_object)
ESBMC_NIL_SIMPLIFY(isinstance)
ESBMC_NIL_SIMPLIFY(hasattr)
ESBMC_NIL_SIMPLIFY(isnone)

#undef ESBMC_NIL_SIMPLIFY
