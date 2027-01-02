#pragma once

#include <goto-programs/goto_functions.h>
#include <util/symtab/context.h>

/// Under --partial-order, ends each iteration of a user loop that writes no
/// shared global and leaves the loop's locals unchanged with an assumption
/// that it does not happen. The next iteration would start from the same
/// state, and a failed assumption halts only its own thread, so a wait loop
/// such as `while (flag == 0) i = 0;` needs no more unwinding than its
/// productive iterations. A call may stay in the loop if the function, and each
/// one it calls, has no loop and writes only its own locals, as a wrapper of
/// __atomic_load_n does, and so may an atomic section that ends in the
/// iteration, as the read of an _Atomic object does. Loops with other calls,
/// inner loops, or writes through pointers are left alone. Returns the number
/// of loops changed.
unsigned reduce_spin_loops(goto_functionst &goto_functions, contextt &context);
