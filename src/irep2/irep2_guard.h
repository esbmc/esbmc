#ifndef IREP2_GUARD_H_
#define IREP2_GUARD_H_

#include <irep2/irep2.h>
#include <irep2/irep2_expr.h>
#include <irep2/guard_seq.h>

/** Path-condition guard container.
 *
 *  `guard2tc` is an `expr2tc` plus the flat list of conjuncts (`guard_list`)
 *  accumulated along an execution path, so it can be used wherever an
 *  `expr2tc` is expected.
 *
 *  Mutators keep the expr2tc base equal to the and-chain of the current
 *  conjuncts, so as_expr() and implicit conversions are pure reads.
 *  goto_symext::prefix_index keys a cache on this chain's nodes and relies on
 *  it being left-leaning. A default-constructed guard has an empty list and a
 *  nil base; as_expr() then returns `gen_true_expr()`.
 *
 *  Invariant: `guard_list` is treated as a set, since `x && x ≡ x`. operator-=
 *  and operator|= use set, not multiset, semantics. Adding the same conjunct
 *  twice leaves a redundant duplicate, which weakens the equality guarantees
 *  of the set operations but does not make path conditions unsound. */
class guard2tc : public expr2tc
{
public:
  guard_seq guard_list;

  guard2tc() = default;
  guard2tc(const guard2tc &) = default;
  guard2tc(guard2tc &&) noexcept = default;
  guard2tc &operator=(const guard2tc &) = default;
  guard2tc &operator=(guard2tc &&) noexcept = default;

  void add(const expr2tc &expr);
  void append(const guard2tc &other);

  expr2tc as_expr() const;
  void guard_expr(expr2tc &dest) const;

  bool disjunction_may_simplify(const guard2tc &other) const;
  bool is_true() const;
  bool is_false() const;

  void make_true();
  void make_false();

  /** Deleted. The inherited `irep_container::swap` would swap only the expr2tc
   *  base and leave `guard_list` out of sync. Use `g = std::move(other)`,
   *  which moves both members. */
  void swap(guard2tc &) = delete;

  void dump() const;

private:
  bool is_single_symbol() const;
  void clear();

  /** Append a single non-and2t conjunct, applying the same trivial
   *  absorptions add() does. Used by the fast path in add() and by
   *  the slow-path worklist after unfolding nested and2ts to leaves. */
  void add_leaf(const expr2tc &expr);

  /** Build the and-chain into the expr2tc base from guard_list. Used
   *  after operator-= / operator|= installs a fresh list. Asserts that
   *  the base is nil (callers reset it first). */
  void build_guard_expr();
  static guard2tc &or_by_common_conjuncts(guard2tc &g1, const guard2tc &g2);
  void set_guard_list_and_rebuild(guard_seq &&new_guard_list);
  void set_guard_list_and_base(guard_seq &&new_guard_list, const expr2tc &base);

  friend guard2tc &operator-=(guard2tc &g1, const guard2tc &g2);
  friend guard2tc &operator|=(guard2tc &g1, const guard2tc &g2);
  friend bool operator==(const guard2tc &g1, const guard2tc &g2);
};

#endif /* IREP2_GUARD_H_ */
