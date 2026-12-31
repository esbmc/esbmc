#ifndef IREP2_GUARD_SEQ_H_
#define IREP2_GUARD_SEQ_H_

#include <cstddef>
#include <immer/map.hpp>
#include <immer/vector.hpp>
#include <immer/memory_policy.hpp>
#include <irep2/irep2_expr.h>

/** Oldest-first immutable sequence of guard conjuncts with O(1) copy.
 *
 *  Backed by `immer::vector`, a persistent (structurally shared) vector trie.
 *  A flat `std::vector` was copied on every guard copy and rebuilt on every
 *  set operation, which cost Θ(N²) at deep loop unwinding. The order matches
 *  guard2tc's cached left-leaning and-chain; the prefix/diff logic relies on
 *  that index correspondence.
 *
 *  Costs: copy O(1); push_back / index O(log32 N); prefix (take) shares
 *  subtrees; iterate O(N). flex_vector would add only an O(log N) drop(), and
 *  the longest suffix measured in symex is 1 (guards diverge one conjunct at a
 *  time at merge points). On test_locks_13 immer::vector gave the same verdicts
 *  with ~5% fewer instructions and ~15% faster symex.
 *
 *  Ownership: NON-atomic refcount, no lock (`unsafe_refcount_policy` +
 *  `no_lock_policy`). This is sound only because guards are thread-confined:
 *  symex is single-threaded, and `--parallel-solving` threads only solve an
 *  already-built equation, which never stores the conjunct list (only the
 *  expr2tc base, whose refcount is atomic). If symex is ever parallelized,
 *  switch to `refcount_policy` (atomic; measured ~10-15% slower here).
 *  `no_lock` stays valid either way: immer's default spinlock protects
 *  transients shared across threads, and we never share those. */
class guard_seq
{
  using memory_policy = immer::memory_policy<
    immer::default_heap_policy,
    immer::unsafe_refcount_policy,
    immer::no_lock_policy>;
  using vector_t = immer::vector<expr2tc, memory_policy>;
  // Structural hash of a conjunct -> occurrences in v_. A count, not a flag,
  // so that prefix() can drop a hash that also occurs inside the kept prefix.
  using index_t = immer::map<
    std::size_t,
    std::size_t,
    std::hash<std::size_t>,
    std::equal_to<std::size_t>,
    memory_policy>;

  vector_t v_;
  index_t index_;

  guard_seq(vector_t v, index_t index)
    : v_(std::move(v)), index_(std::move(index))
  {
  }

public:
  guard_seq() = default;

  std::size_t size() const
  {
    return v_.size();
  }
  bool empty() const
  {
    return v_.empty();
  }

  // The reference points into immer storage and is valid only until the next
  // push_back()/clear() replaces the root: callers must not keep it across a
  // guard mutation. Returning by value was measured at ~2x symex time, since
  // each expr2tc copy is an atomic refcount bump and merges access elements
  // O(N) times.
  const expr2tc &operator[](std::size_t i) const
  {
    return v_[i];
  }
  const expr2tc &front() const
  {
    return v_.front();
  }
  const expr2tc &back() const
  {
    return v_.back();
  }

  void push_back(const expr2tc &e)
  {
    v_ = std::move(v_).push_back(e);
    const std::size_t h = irep2_hash()(e);
    const std::size_t *n = index_.find(h);
    index_ = std::move(index_).set(h, n ? *n + 1 : 1);
  }

  /** False only if no conjunct is structurally equal to `e`; true may be a
   *  hash collision. O(log32 N). */
  bool may_contain(const expr2tc &e) const
  {
    return index_.find(irep2_hash()(e)) != nullptr;
  }

  /** Logical prefix [0, n) — shares subtrees, no element copies. */
  guard_seq prefix(std::size_t n) const
  {
    if (n >= v_.size())
      return *this;
    index_t index = index_;
    for (std::size_t i = n; i < v_.size(); ++i)
    {
      const std::size_t h = irep2_hash()(v_[i]);
      const std::size_t c = *index.find(h);
      index =
        c == 1 ? std::move(index).erase(h) : std::move(index).set(h, c - 1);
    }
    return guard_seq(v_.take(n), std::move(index));
  }

  /** Logical suffix [n, size), rebuilt element-wise in O(suffix) because
   *  immer::vector has no drop(). The suffix is ~1 long in practice. */
  guard_seq suffix(std::size_t n) const
  {
    guard_seq r;
    for (std::size_t i = n; i < v_.size(); ++i)
      r.push_back(v_[i]);
    return r;
  }

  void clear()
  {
    v_ = vector_t{};
    index_ = index_t{};
  }

  using const_iterator = vector_t::const_iterator;
  const_iterator begin() const
  {
    return v_.begin();
  }
  const_iterator end() const
  {
    return v_.end();
  }

  bool operator==(const guard_seq &o) const
  {
    return v_ == o.v_;
  }
  bool operator!=(const guard_seq &o) const
  {
    return v_ != o.v_;
  }
};

#endif /* IREP2_GUARD_SEQ_H_ */
