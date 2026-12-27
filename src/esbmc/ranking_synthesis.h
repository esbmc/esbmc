#ifndef ESBMC_RANKING_SYNTHESIS_H
#define ESBMC_RANKING_SYNTHESIS_H

#include <goto-programs/goto_functions.h>
#include <util/symtab/namespace.h>
#include <util/config/options.h>
#include <util/base/threeval.h>

/// Linear ranking-function termination check.
///
/// For each loop in the program that matches a supported shape, try a
/// small fixed set of candidate linear ranking functions and discharge
/// two SMT obligations per candidate:
///
///   * decrease:  guard ∧ ¬(m' < m) is UNSAT   (m strictly decreases
///                each iteration), where m' is m with the body's
///                transition applied;
///   * bounded:   guard ∧ (m < L) is UNSAT      (m is bounded below by
///                a guard-implied constant L).
///
/// If no candidate from the guard works, synthesize_linear_ranking looks for
/// linear combinations of all variables the body changes.
///
/// If every loop has some candidate for which both obligations hold,
/// the program terminates (return TV_TRUE). If any loop cannot be
/// proven (unsupported shape, no candidate works), the check is
/// inconclusive (return TV_UNKNOWN) and the caller falls back to the
/// marker / forward-condition / inductive-step machinery. The check
/// never returns TV_FALSE — it can prove termination but never refute
/// it, so it can only ever turn an UNKNOWN into a SUCCESSFUL, never
/// produce a wrong verdict. Whatever it returns, the per-loop pass adds the
/// head of each loop it proves terminating to @p terminating_loops.
///
/// Must be called BEFORE goto_termination()'s havoc transform, on the
/// original (un-havoced) goto program — the obligations are built from
/// the real loop transition relation.
///
/// The measure is computed in a type wider than its operands so the
/// difference / decrement cannot overflow (signed overflow would be
/// UB and unsound); the lower bound L is derived from the guard, never
/// hardcoded.
///
/// On TV_TRUE, @p transition_invariants receives a witness transition
/// invariant (loop head, C expression) for each top-level loop of main.
tvt try_prove_termination_by_ranking(
  goto_functionst &goto_functions,
  optionst &options,
  const namespacet &ns,
  std::vector<locationt> &terminating_loops,
  std::vector<std::pair<locationt, std::string>> &transition_invariants);

#endif /* ESBMC_RANKING_SYNTHESIS_H */
