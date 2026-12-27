#ifndef ESBMC_RANKING_CEGIS_H
#define ESBMC_RANKING_CEGIS_H

#include <irep2/irep2_expr.h>
#include <util/config/options.h>
#include <util/symtab/namespace.h>

#include <optional>
#include <vector>

/// One way to get from one state at a loop head to the next.
struct ranking_transitiont
{
  /// Condition on the state before the iteration.
  expr2tc relation;
  /// The value of each state variable after it, over the state before it.
  std::vector<expr2tc> post;
};

/// Search for a lexicographic ranking function: linear combinations m1, ..., mn
/// of the integer variables @p state such that every transition in
/// @p transitions decreases the first mi it changes. Returns them, or nothing
/// if the search fails; the list is empty if no transition is feasible.
///
/// Weights are guessed from sampled transitions and each guess is checked
/// against the transition relation, whose counterexamples are the next samples
/// (counterexample-guided synthesis, as in Gonnord, Monniaux and Radanne,
/// PLDI 2015). The check evaluates the relation at the program's own bit
/// widths. It needs no lower bound for mi: each is computed in a type too wide
/// to overflow, from finitely many states, so it cannot decrease forever. That
/// argument fails for --ir, whose integers are unbounded; the search then
/// returns nothing.
std::optional<std::vector<expr2tc>> synthesize_linear_ranking(
  const std::vector<expr2tc> &state,
  const std::vector<ranking_transitiont> &transitions,
  const optionst &options,
  const namespacet &ns);

#endif
