#ifndef ESBMC_IREP2_SIMPLIFICATION_CHECK_H
#define ESBMC_IREP2_SIMPLIFICATION_CHECK_H

#include <functional>
#include <irep2/irep2_expr.h>

/** Debug-mode guard on the expression simplifier (esbmc/esbmc#4625).
 *
 *  simplify() is reached from irep2, which does not link the solvers, so the
 *  SMT query cannot be issued from here. Instead the driver installs a checker
 *  once it holds a namespace and options. By default nothing is installed and
 *  the hook is inert, even when the build enabled it.
 *
 *  The hook runs per node, where each rewrite is made, not once per outermost
 *  call (esbmc/esbmc#7260): checking whole expressions missed the individual
 *  peepholes and the direct expr2t::simplify() callers. Coverage is not total:
 *   - simplify() returns nil for address_of before any rewrite;
 *   - overflow reaches one narrow rewrite, the widened-operand-multiply
 *     shortcut in overflow2t::do_simplify() (#7840), which
 *     is_unstatable_shape() declines: stating it as an equality would give the
 *     solver the double-width multiply that the shortcut exists to avoid;
 *   - frontend parsing runs unchecked, since the driver has no namespace yet;
 *   - rewrites made by the checker's own solver are skipped by the reentrancy
 *     guard below and counted in neither total;
 *   - check() declines shapes it cannot state as an equality. Only these show
 *     up in the declined counter. */
namespace simplification_check
{
/** Called for every rewrite the simplifier performs. Reporting a mismatch --
 *  logging, aborting -- is the checker's business, not the hook's. */
using checkert =
  std::function<void(const expr2tc &before, const expr2tc &after)>;

void install(checkert checker);

/** Uninstall, restoring the inert default. */
void clear();

namespace detail
{
void run(const expr2tc &before, const expr2tc &after);
}

/** Consult the installed checker. Compiled out unless the build sets
 *  -DENABLE_SIMPLIFIER_EQUIVALENCE_CHECK=ON: the simplifier runs on every
 *  expression, too often to pay for an indirect call by default. */
inline void verify_rewrite(const expr2tc &before, const expr2tc &after)
{
#ifdef ENABLE_SIMPLIFIER_EQUIVALENCE_CHECK
  detail::run(before, after);
#else
  (void)before;
  (void)after;
#endif
}

/** As above, where the rewritten node exists only as `this`. The clone is
 *  inside the guard: it is the whole cost of the call, and a normal build must
 *  not pay it. */
inline void verify_node_rewrite(const expr2t &before, const expr2tc &after)
{
#ifdef ENABLE_SIMPLIFIER_EQUIVALENCE_CHECK
  detail::run(before.clone(), after);
#else
  (void)before;
  (void)after;
#endif
}

/** As above, for a caller that holds the rewritten node in a container only
 *  sometimes -- a nil @p before means clone @p node instead. Choosing between
 *  them here rather than at the call site keeps the branch out of simplify(),
 *  which the complexity gate gives no room to grow. */
inline void verify_rewrite_or_node(
  const expr2tc &before,
  const expr2t &node,
  const expr2tc &after)
{
#ifdef ENABLE_SIMPLIFIER_EQUIVALENCE_CHECK
  detail::run(is_nil_expr(before) ? node.clone() : before, after);
#else
  (void)before;
  (void)node;
  (void)after;
#endif
}
} // namespace simplification_check

#endif
