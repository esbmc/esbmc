#ifndef GOTO_PROGRAMS_LOCKSTEP_CANDIDATES_H_
#define GOTO_PROGRAMS_LOCKSTEP_CANDIDATES_H_

#include <goto-programs/goto_functions.h>
#include <util/symtab/context.h>

/// For each loop of \p goto_functions, which goto_k_induction has transformed,
/// whose every iteration adds the constant c to the integer u and d to v: saves
/// the values u0 and v0 that the loop is entered with, and adds
///
///   ASSUME(c * (v - v0) == d * (u - u0))
///
/// at its head, modulo the width of u and v, for the inductive step only. Each
/// loop relates the variable with the smallest step to the others of its width.
///
/// These are guesses: a write through a pointer or by a callee is not seen.
/// Each carries lockstep_comment, and check_interval_bounds has to prove it
/// before the step may run.
void add_lockstep_candidates(
  goto_functionst &goto_functions,
  contextt &context);

#endif
