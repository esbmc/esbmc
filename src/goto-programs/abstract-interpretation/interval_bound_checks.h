/// \file
/// Checks of the bounds that interval analysis adds to the inductive step.

#ifndef ESBMC_INTERVAL_BOUND_CHECKS_H
#define ESBMC_INTERVAL_BOUND_CHECKS_H

#include <goto-programs/goto_functions.h>
#include <util/symtab/context.h>

#include <string>
#include <vector>

/// The comment --check-interval-bounds gives each ASSUME of a bound. A check
/// of bound N carries the comment "interval bound N".
inline const std::string interval_bound_comment = "interval bound";

/// The comment of what --lockstep-invariants adds: the ASSUME of each
/// equality, checked like a bound, and before the havoc the ASSIGNs that save
/// what the equality compares with.
inline const std::string lockstep_comment = "lockstep equality";

struct interval_bound_checkst
{
  /// The program that checks the bounds, run as an inductive step that unwinds
  /// every loop twice. If no check fails, every bound holds.
  goto_functionst program;
  /// The ASSUME of each bound in the program under verification.
  std::vector<goto_programt::targett> bounds;
  /// The instructions of `program` that check or assume each bound.
  std::vector<std::vector<goto_programt::targett>> uses;

  /// Removes bound \p i from both programs.
  void drop(std::size_t i);
};

/// Builds the checks for the bounds in \p goto_functions, which k-induction
/// has transformed (#13765). The argument is that of a loop contract: a bound
/// at a loop head is asserted where the loop is entered, assumed at the head
/// after the havoc, and asserted at the head one iteration later, so it holds
/// at every visit. Any other bound is asserted where it stands. The program's
/// own assertions are removed: a bound may not rest on an unproved claim.
interval_bound_checkst
check_interval_bounds(goto_functionst &goto_functions, contextt &context);

#endif
