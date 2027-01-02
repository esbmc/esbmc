#ifndef GOTO_PROGRAMS_GOTO_TERMINATION_H_
#define GOTO_PROGRAMS_GOTO_TERMINATION_H_

#include <goto-programs/goto_functions.h>
#include <util/symtab/namespace.h>
#include <util/config/options.h>

/// Reduce non-termination to a reachability safety property.
///
/// Two transformations:
///
///   1. Apply k-induction's per-loop havoc + assume-entry-cond to
///      every function except __ESBMC_main, so the inductive step
///      runs from an arbitrary loop state. A state that fails the head
///      test of a loop skips that loop with its own values.
///   2. Insert per-loop markers on every edge that leaves a loop
///      (top-test exit, break, early-return-as-goto, goto-out-of-loop,
///      do-while fall-through), and where a library function ends the
///      program. An execution that skips every loop fails none. Each
///      marker is flagged inductive_step_instruction so base case and forward
///      condition skip it; only the inductive step sees the claim.
///
/// Reduction: if no marker can fail in the inductive step, no execution
/// that completes an iteration ends. That proves non-termination only if
/// some execution completes one, which the forward condition shows by
/// exceeding the bound.
///
/// Soundness gate: if any loop's modified-var set is empty,
/// k-induction's make_nondet_assign inserts no havoc for it
/// (e.g. loops that only write through dereferenced pointers,
/// `*p = ...`). In that case IS would run the loop concretely and a
/// "marker unreachable within k unwindings" UNSAT is no longer a
/// real non-termination witness. The pass sets options'
/// "disable-inductive-step" so the BMC driver treats IS as
/// inconclusive for the program.
void goto_termination(
  goto_functionst &goto_functions,
  contextt &context,
  optionst &options);

#endif /* GOTO_PROGRAMS_GOTO_TERMINATION_H_ */
