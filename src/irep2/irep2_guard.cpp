#include <algorithm>
#include <utility>
#include <unordered_set>
#include <vector>
#include <irep2/irep2_guard.h>
#include <irep2/irep2_utils.h>

namespace
{
// Raw node pointer, used as the key type for the unordered_set<const
// expr2t *> membership probes (where a bare pointer key is what's wanted).
// Identity *comparisons* use the shared same_pointer() (irep2.h) instead.
const expr2t *expr_ptr(const expr2tc &expr)
{
  return expr.get();
}

// Node pointers of the conjuncts in g's divergent suffix [from, size), for
// operator-= and operator|=. A pointer match is a cheap sufficient test for
// equality only: nodes are not interned, so equal conjuncts may be distinct.
std::unordered_set<const expr2t *>
suffix_pointer_set(const guard2tc &g, std::size_t from)
{
  std::unordered_set<const expr2t *> s;
  s.reserve(g.guard_list.size() - from);
  for (std::size_t i = from; i < g.guard_list.size(); ++i)
    s.insert(expr_ptr(g.guard_list[i]));
  return s;
}

// A guard of at most this many conjuncts is probed against the other guard's
// membership index; longer ones fall through to the prefix walks.
constexpr std::size_t disjoint_probe_limit = 8;

// True when `small` has few conjuncts and none is structurally equal to a
// conjunct of `big`.
// Costs O(|small| log |big|) however long `big` is. At a loop-exit merge the
// parked guard is long and the folded one is a single disjunction, so the
// prefix walks and hash sets below would otherwise cost O(|big|) per merge.
bool disjoint_from(const guard2tc &small, const guard2tc &big)
{
  if (small.guard_list.size() > disjoint_probe_limit)
    return false;
  for (const auto &c : small.guard_list)
    if (big.guard_list.may_contain(c))
      return false;
  return true;
}

// g1 -= g2 leaves g1 as it is, nodes included, when either side is true or no
// conjunct of g2 occurs in g1.
bool nothing_to_subtract(const guard2tc &g1, const guard2tc &g2)
{
  return g1.is_true() || g2.is_true() || disjoint_from(g2, g1);
}

// Splits g1 and g2 into their common conjuncts and the residual of each,
// comparing conjuncts by node pointer.
void partition_by_pointer(
  const guard2tc &g1,
  const guard2tc &g2,
  guard2tc &common,
  guard2tc &new_g1,
  guard2tc &new_g2)
{
  if (g2.guard_list.size() <= g1.guard_list.size())
  {
    std::unordered_set<const expr2t *> g2_remaining;
    g2_remaining.reserve(g2.guard_list.size());
    for (const auto &c : g2.guard_list)
      g2_remaining.insert(expr_ptr(c));

    for (const auto &c : g1.guard_list)
    {
      if (g2_remaining.erase(expr_ptr(c)))
        common.guard_list.push_back(c);
      else
        new_g1.guard_list.push_back(c);
    }

    for (const auto &c : g2.guard_list)
      if (g2_remaining.count(expr_ptr(c)))
        new_g2.guard_list.push_back(c);
  }
  else
  {
    std::unordered_set<const expr2t *> g1_remaining;
    g1_remaining.reserve(g1.guard_list.size());
    for (const auto &c : g1.guard_list)
      g1_remaining.insert(expr_ptr(c));

    for (const auto &c : g2.guard_list)
      if (!g1_remaining.erase(expr_ptr(c)))
        new_g2.guard_list.push_back(c);

    for (const auto &c : g1.guard_list)
    {
      if (g1_remaining.count(expr_ptr(c)))
        new_g1.guard_list.push_back(c);
      else
        common.guard_list.push_back(c);
    }
  }
}

// Pointer identity is the fast path for symex guards; when it finds nothing in
// common, redo the split by value to keep the historical set semantics.
void partition_by_value_if_disjoint(
  const guard2tc &g1,
  const guard2tc &g2,
  guard2tc &common,
  guard2tc &new_g1,
  guard2tc &new_g2)
{
  if (common.is_true())
  {
    std::unordered_set<expr2tc, irep2_hash> g2_set(
      g2.guard_list.begin(), g2.guard_list.end());

    new_g1.guard_list.clear();
    new_g2.guard_list.clear();
    for (const auto &c : g1.guard_list)
    {
      if (g2_set.erase(c))
        common.guard_list.push_back(c);
      else
        new_g1.guard_list.push_back(c);
    }

    for (const auto &c : g2.guard_list)
      if (g2_set.count(c))
        new_g2.guard_list.push_back(c);
  }
}

#ifndef NDEBUG
// O(N) element scan of the shared conjunct prefix. Debug-only: a cross-check
// for the O(Δ) version below.
std::size_t
common_pointer_prefix_size_scan(const guard2tc &g1, const guard2tc &g2)
{
  std::size_t prefix_size = 0;
  const std::size_t min_size =
    std::min(g1.guard_list.size(), g2.guard_list.size());
  auto it1 = g1.guard_list.begin();
  auto it2 = g2.guard_list.begin();
  while (prefix_size < min_size && same_pointer(*it1, *it2))
  {
    ++prefix_size;
    ++it1;
    ++it2;
  }
  return prefix_size;
}
#endif

// Length of a shared conjunct prefix of g1 and g2, found in O(Δ) (Δ = the
// divergent suffix lengths) from the cached left-leaning and-chains. Sibling
// guards share the and-chain nodes of their common prefix, so we descend the
// deeper base by the depth difference, then both in lockstep down side_1 until
// they reach the same node. Only that proves a shared prefix; otherwise the
// result is 0.
//
// The result never exceeds the element scan's. It can be shorter when the
// guards hold the same conjuncts in separately built chains.
std::size_t common_pointer_prefix_size(const guard2tc &g1, const guard2tc &g2)
{
  std::size_t n1 = g1.guard_list.size();
  std::size_t n2 = g2.guard_list.size();

  std::size_t result;
  if (n1 == 0 || n2 == 0)
    result = 0;
  else
  {
    // The bases are the canonical and-chains; descend side_1 (older conjuncts).
    expr2tc a = g1;
    expr2tc b = g2;
    std::size_t da = n1, db = n2;
    while (da > db && is_and2t(a))
    {
      a = to_and2t(std::as_const(a)).side_1;
      --da;
    }
    while (db > da && is_and2t(b))
    {
      b = to_and2t(std::as_const(b)).side_1;
      --db;
    }
    // da == db now (the common depth). Lockstep until the nodes coincide.
    while (!same_pointer(a, b) && is_and2t(a) && is_and2t(b))
    {
      a = to_and2t(std::as_const(a)).side_1;
      b = to_and2t(std::as_const(b)).side_1;
      --da;
    }
    // Only reaching the same node confirms a shared conjunct prefix.
    result = same_pointer(a, b) ? da : 0;
  }

  // The walk is expected to agree with the O(N) scan. It does for guards that
  // share chain nodes, but not for equal conjuncts in separately built chains
  // (see above), where this assert fires although the shorter prefix is valid.
  assert(result == common_pointer_prefix_size_scan(g1, g2));
  return result;
}

#ifndef NDEBUG
// cached_prefix_expr decides the prefix relation from the and-chain base alone.
// That is sound only because the chain is always left-leaning and in list
// order, so equal base nodes imply element-wise equal conjunct lists. Callers
// that slice guard_list at prefix.size() after a hit assert that here, because
// a violation would silently give a wrong path condition. Debug-only.
bool guard_list_prefix_matches(const guard2tc &prefix, const guard2tc &guard)
{
  if (prefix.guard_list.size() > guard.guard_list.size())
    return false;
  for (std::size_t i = 0; i < prefix.guard_list.size(); ++i)
    if (!same_pointer(prefix.guard_list[i], guard.guard_list[i]))
      return false;
  return true;
}
#endif

bool cached_prefix_expr(
  const guard2tc &prefix,
  const guard2tc &guard,
  expr2tc &prefix_expr)
{
  const std::size_t prefix_size = prefix.guard_list.size();
  const std::size_t guard_size = guard.guard_list.size();
  if (prefix_size > guard_size)
    return false;

  if (prefix_size == 0)
    return true;

  if (prefix_size == guard_size)
  {
    if (!same_pointer(prefix, guard))
      return false;
    prefix_expr = prefix;
    assert(!is_nil_expr(prefix_expr));
    return true;
  }

  expr2tc cur = guard;
  for (std::size_t i = guard_size - prefix_size; i != 0; --i)
  {
    if (!is_and2t(cur))
      return false;
    cur = to_and2t(std::as_const(cur)).side_1;
  }

  if (!same_pointer(cur, prefix))
    return false;

  prefix_expr = cur;
  assert(!is_nil_expr(prefix_expr));
  return true;
}

bool cached_prefix_expr_at(
  const guard2tc &guard,
  const std::size_t prefix_size,
  expr2tc &prefix_expr)
{
  const std::size_t guard_size = guard.guard_list.size();
  if (prefix_size > guard_size)
    return false;

  if (prefix_size == 0)
  {
    prefix_expr = expr2tc();
    return true;
  }

  if (prefix_size == guard_size)
  {
    prefix_expr = guard;
    return true;
  }

  expr2tc cur = guard;
  for (std::size_t i = guard_size - prefix_size; i != 0; --i)
  {
    if (!is_and2t(cur))
      return false;
    cur = to_and2t(std::as_const(cur)).side_1;
  }

  prefix_expr = cur;
  return true;
}
} // namespace

expr2tc guard2tc::as_expr() const
{
  // Mutators keep the expr2tc base equal to the and-chain of the conjuncts.
  // Only the empty list needs translating: its base stays nil so that
  // default-constructed guards don't allocate.
  if (is_true())
    return gen_true_expr();
  return *this;
}

void guard2tc::add(const expr2tc &expr)
{
  // Fast path for the common case: a non-and2t leaf needs no worklist.
  if (!is_and2t(expr))
  {
    add_leaf(expr);
    return;
  }

  // Unfold nested and2ts with a heap worklist: symex can build left-leaning
  // chains deep enough (~10k+ levels) to overflow the stack under recursion.
  // Depth-first, side_1 before side_2, to keep the conjuncts in order.
  std::vector<expr2tc> worklist;
  worklist.push_back(expr);
  while (!worklist.empty())
  {
    expr2tc cur = std::move(worklist.back());
    worklist.pop_back();

    if (is_and2t(cur))
    {
      const and2t &theand = to_and2t(cur);
      worklist.push_back(theand.side_2);
      worklist.push_back(theand.side_1);
      continue;
    }
    add_leaf(cur);
  }
}

void guard2tc::add_leaf(const expr2tc &expr)
{
  // Invariant on entry: `expr` is not an and2t. Apply the trivial
  // absorptions and append.
  if (is_false() || ::is_true(expr))
    return;

  if (is_true() || ::is_false(expr))
    clear();

  guard_list.push_back(expr);

  // Update the cached and-chain incrementally.
  if (is_nil_expr(*this))
  {
    assert(guard_list.size() == 1);
    expr2tc::operator=(expr);
  }
  else
  {
    expr2tc::operator=(and2tc(*this, expr));
  }
}

void guard2tc::guard_expr(expr2tc &dest) const
{
  if (is_true())
    return;

  if (::is_false(dest))
  {
    dest = as_expr();
    make_not(dest);
    return;
  }

  dest = implies2tc(as_expr(), dest);
}

void guard2tc::build_guard_expr()
{
  // Only used after operator-= / operator|= installs a fresh list and
  // resets the base; matches the original guardt::build_guard_expr.
  assert(is_nil_expr(*this));

  if (is_true())
    return;

  if (is_single_symbol())
  {
    expr2tc::operator=(guard_list.front());
    return;
  }

  expr2tc res = and2tc(guard_list[0], guard_list[1]);
  for (std::size_t i = 2; i < guard_list.size(); ++i)
    res = and2tc(res, guard_list[i]);
  expr2tc::operator=(res);
}

void guard2tc::set_guard_list_and_rebuild(guard_seq &&new_guard_list)
{
  clear();
  guard_list = std::move(new_guard_list);
  build_guard_expr();
}

void guard2tc::set_guard_list_and_base(
  guard_seq &&new_guard_list,
  const expr2tc &base)
{
  clear();
  guard_list = std::move(new_guard_list);
  expr2tc::operator=(base);
}

void guard2tc::append(const guard2tc &other)
{
  // Caller must not pass *this as `other`: add() mutates guard_list while
  // we iterate it.
  for (const auto &c : other.guard_list)
    add(c);
}

guard2tc &operator-=(guard2tc &g1, const guard2tc &g2)
{
  if (nothing_to_subtract(g1, g2))
    return g1;

  // O(Δ) shared-prefix length via the cached and-chain (see
  // common_pointer_prefix_size); avoids the O(N) element scan that made deep
  // loop-back merges Θ(N²).
  std::size_t prefix_size = common_pointer_prefix_size(g1, g2);

  if (prefix_size != 0)
  {
    if (prefix_size == g1.guard_list.size())
    {
      g1.make_true();
      return g1;
    }

    if (prefix_size == g2.guard_list.size())
    {
      // g2 is a pointer-prefix of g1: the difference is g1's shared suffix.
      g1.set_guard_list_and_rebuild(g1.guard_list.suffix(prefix_size));
      return g1;
    }

    std::unordered_set<const expr2t *> g2_suffix =
      suffix_pointer_set(g2, prefix_size);

    std::unordered_set<expr2tc, irep2_hash> g2_suffix_exprs;
    bool built_g2_suffix_exprs = false;

    guard_seq diff;
    for (std::size_t i = prefix_size; i < g1.guard_list.size(); ++i)
    {
      const expr2tc &c = g1.guard_list[i];
      if (g2_suffix.find(expr_ptr(c)) != g2_suffix.end())
        continue;

      if (!built_g2_suffix_exprs)
      {
        g2_suffix_exprs.reserve(g2.guard_list.size() - prefix_size);
        for (std::size_t j = prefix_size; j < g2.guard_list.size(); ++j)
          g2_suffix_exprs.insert(g2.guard_list[j]);
        built_g2_suffix_exprs = true;
      }

      if (g2_suffix_exprs.find(c) == g2_suffix_exprs.end())
        diff.push_back(c);
    }

    g1.set_guard_list_and_rebuild(std::move(diff));
    return g1;
  }

  // Hot symex phi path: tmp_guard is commonly a copy of cur_state->guard
  // extended by one branch conjunct, so
  //   extended.base == and2tc(prefix.base, new_conjunct)
  // Detecting this lets g1 -= prefix build only the small suffix instead of
  // scanning and rebuilding the whole guard.
  expr2tc prefix_expr;
  if (cached_prefix_expr(g2, g1, prefix_expr))
  {
    // g2 is a cached prefix of g1: its conjuncts occupy g1.guard_list's
    // first |g2| positions, so the difference is g1's suffix.
    assert(guard_list_prefix_matches(g2, g1));

    if (g1.guard_list.size() == g2.guard_list.size())
    {
      g1.make_true();
      return g1;
    }

    g1.set_guard_list_and_rebuild(g1.guard_list.suffix(g2.guard_list.size()));
    return g1;
  }

  if (cached_prefix_expr(g1, g2, prefix_expr))
  {
    g1.make_true();
    return g1;
  }

  // Set difference (g1 minus g2) by hashed membership. std::set_difference
  // does not apply: it needs sorted ranges, and guard_list is in insertion
  // order.
  std::unordered_set<expr2tc, irep2_hash> g2_set(
    g2.guard_list.begin(), g2.guard_list.end());

  guard_seq diff;
  for (const auto &c : g1.guard_list)
    if (g2_set.find(c) == g2_set.end())
      diff.push_back(c);

  g1.set_guard_list_and_rebuild(std::move(diff));
  return g1;
}

guard2tc &operator|=(guard2tc &g1, const guard2tc &g2)
{
  // Trivial absorptions.
  if (g2.is_false() || g1.is_true())
    return g1;
  if (g1.is_false() || g2.is_true())
  {
    g1 = g2;
    return g1;
  }

  // No common conjunct: the disjunction has nothing to factor out.
  const bool g1_smaller = g1.guard_list.size() <= g2.guard_list.size();
  if (g1_smaller ? disjoint_from(g1, g2) : disjoint_from(g2, g1))
  {
    expr2tc or_expr = or2tc(g1.as_expr(), g2.as_expr());
    if (g1.is_single_symbol() && g2.is_single_symbol())
      simplify(or_expr);
    g1.make_true();
    g1.add(or_expr);
    return g1;
  }

  // Subsumption by a cached prefix: a guard grown by copy-then-add keeps the
  // old and-chain as the left operand of the new one, so only the appended
  // suffix needs walking.
  expr2tc prefix_expr;
  if (cached_prefix_expr(g1, g2, prefix_expr))
    return g1;

  if (cached_prefix_expr(g2, g1, prefix_expr))
  {
    // g2 is a cached prefix of g1, so g1 ⇒ g2 and g1 || g2 ≡ g2. prefix_expr
    // is already the and-chain of g2's conjuncts; install it, don't rebuild.
    assert(guard_list_prefix_matches(g2, g1));
    guard_seq prefix_list(g2.guard_list);
    g1.set_guard_list_and_base(std::move(prefix_list), prefix_expr);
    return g1;
  }

  std::size_t prefix_size = common_pointer_prefix_size(g1, g2);

  if (prefix_size != 0)
  {
    expr2tc prefix_expr;
    if (cached_prefix_expr_at(g1, prefix_size, prefix_expr))
    {
      if (prefix_size == g1.guard_list.size())
        return g1;

      if (prefix_size == g2.guard_list.size())
      {
        // g2 is a pointer-prefix of g1: keep g1's shared prefix and the
        // cached base prefix_expr that cached_prefix_expr_at just walked to.
        g1.set_guard_list_and_base(
          g1.guard_list.prefix(prefix_size), prefix_expr);
        return g1;
      }

      std::unordered_set<const expr2t *> g2_suffix =
        suffix_pointer_set(g2, prefix_size);

      // Working sets over the divergent suffix (size Δ), built as plain
      // vectors so the hash-set bookkeeping stays simple.
      std::vector<expr2tc> common_suffix;
      std::vector<expr2tc> new_g1_list;
      for (std::size_t i = prefix_size; i < g1.guard_list.size(); ++i)
      {
        const expr2tc &c = g1.guard_list[i];
        if (g2_suffix.erase(expr_ptr(c)))
          common_suffix.push_back(c);
        else
          new_g1_list.push_back(c);
      }

      if (new_g1_list.empty())
        return g1;

      std::vector<expr2tc> new_g2_list;
      for (std::size_t i = prefix_size; i < g2.guard_list.size(); ++i)
        if (g2_suffix.count(expr_ptr(g2.guard_list[i])))
          new_g2_list.push_back(g2.guard_list[i]);

      g1.set_guard_list_and_base(
        g1.guard_list.prefix(prefix_size), prefix_expr);
      for (const auto &c : common_suffix)
        g1.add(c);

      if (new_g2_list.empty())
        return g1;

      guard2tc new_g1;
      for (const auto &c : new_g1_list)
        new_g1.add(c);

      guard2tc new_g2;
      for (const auto &c : new_g2_list)
        new_g2.add(c);

      expr2tc or_expr = or2tc(new_g1.as_expr(), new_g2.as_expr());
      if (new_g1.is_single_symbol() && new_g2.is_single_symbol())
        simplify(or_expr);

      g1.add(or_expr);
      return g1;
    }
  }

  return guard2tc::or_by_common_conjuncts(g1, g2);
}

guard2tc &guard2tc::or_by_common_conjuncts(guard2tc &g1, const guard2tc &g2)
{
  // g1 || g2 == common && (g1' || g2'), where common is the conjunct
  // intersection and g1'/g2' are the residuals. Pointer comparison avoids
  // re-hashing long expression trees on every loop-back merge. It can miss
  // equal conjuncts held in distinct nodes, which only factors out less;
  // partition_by_value_if_disjoint retries by value when it finds none.
  guard2tc common;
  guard2tc new_g1;
  guard2tc new_g2;

  partition_by_pointer(g1, g2, common, new_g1, new_g2);
  partition_by_value_if_disjoint(g1, g2, common, new_g1, new_g2);

  // An empty residual means that side equals `common`, so the disjunction is
  // `common || (common && other) ≡ common`. This is the hot path at loop-back
  // merges, where one guard is the other plus a fresh branch conjunct.
  //
  // When nothing went into new_g1, common == g1 and g1's cached and-chain is
  // already correct. Keeping it makes the dominant merge O(1) instead of O(N)
  // on the base, so deep unwinding scales linearly, not quadratically.
  if (new_g1.is_true())
    return g1; // common == g1, base unchanged

  if (new_g2.is_true())
  {
    // common == g2; g1 must drop the conjuncts that were unique to it.
    // common is a strict subset of g1, so its chain is shorter — build
    // it once and install.
    common.build_guard_expr();
    g1 = std::move(common);
    return g1;
  }

  common.build_guard_expr();
  new_g1.build_guard_expr();
  new_g2.build_guard_expr();

  // When both residuals are atomic, the OR may simplify trivially
  // (e.g. `a || !a` → true); ask the simplifier.
  expr2tc or_expr = or2tc(new_g1.as_expr(), new_g2.as_expr());
  if (new_g1.is_single_symbol() && new_g2.is_single_symbol())
    ::simplify(or_expr);

  // common already has its and-chain materialised; move it into g1
  // (transfers vector + cached chain without per-element refcount
  // churn) then extend with the OR of the residuals.
  g1 = std::move(common);
  g1.add(or_expr);
  return g1;
}

void guard2tc::dump() const
{
  for (const auto &c : guard_list)
    c->dump();
}

bool operator==(const guard2tc &g1, const guard2tc &g2)
{
  // Same base node (or both nil: two true guards). The base determines the
  // conjunct list under the mutator invariants, so the lists match too.
  if (same_pointer(g1, g2))
    return true;

  // Differing cached crcs prove the guards differ without walking the lists
  // (e.g. in symex state dedup). The crc is computed lazily, so this applies
  // only when something has already hashed both guards.
  if (!is_nil_expr(g1) && !is_nil_expr(g2))
  {
    size_t c1 = g1->crc_val.load(std::memory_order_acquire);
    size_t c2 = g2->crc_val.load(std::memory_order_acquire);
    if (c1 != 0 && c2 != 0 && c1 != c2)
      return false;
  }
  return g1.guard_list == g2.guard_list;
}

bool guard2tc::disjunction_may_simplify(const guard2tc &other) const
{
  if (is_true() || is_false() || other.is_true() || other.is_false())
    return true;

  expr2tc me = as_expr();
  expr2tc og = other.as_expr();
  if ((is_single_symbol() || is_and2t(me)) && is_and2t(og))
    return true;

  make_not(og);
  return me == og;
}

bool guard2tc::is_true() const
{
  return guard_list.empty();
}

bool guard2tc::is_false() const
{
  if (guard_list.size() != 1)
    return false;
  return guard_list.front() == gen_false_expr();
}

void guard2tc::make_true()
{
  clear();
}

void guard2tc::make_false()
{
  clear();
  guard_list.push_back(gen_false_expr());
  expr2tc::operator=(guard_list.front());
}

bool guard2tc::is_single_symbol() const
{
  return guard_list.size() == 1;
}

void guard2tc::clear()
{
  guard_list.clear();
  expr2tc::reset();
}
