#ifndef GOTO_PROGRAMS_GOTO_ENSURES_LOOP_SUMMARY_H_
#define GOTO_PROGRAMS_GOTO_ENSURES_LOOP_SUMMARY_H_

#include <goto-programs/goto_functions.h>
#include <util/symtab/context.h>

/// Replace the last loop of a function by its effect, proved from one
/// iteration, when the function ensures a property of each element the loop
/// writes:
///
///   ensures(forall q. R(q));  ...  for (; i < hi; i++) { body writes a[i] }
///
/// The body may call functions that change no lasting state and read the
/// array only at a[i]. The loop becomes
///
///   one iteration at a nondet index k in [i, hi), from the state on entry,
///   asserting that it writes no element but a[k] and that R(k) holds; then
///   a = lambda x. (i <= x < hi) ? nondet : a[x];  assume(forall q.
///   (i <= q < hi) -> R(q));  i = hi;
///
/// so the loop needs neither unwinding nor an invariant. Each iteration sees
/// a[k] as it was on entry, because no other iteration writes it, so the one
/// symbolic iteration covers them all. Returns the number of loops replaced.
unsigned
goto_ensures_loop_summary(goto_functionst &goto_functions, contextt &context);

#endif
