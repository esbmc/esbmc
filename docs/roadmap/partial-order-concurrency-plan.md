# Plan — a partial-order encoding for concurrent programs (`--partial-order`)

**Status (2026-12-29):** phases 1 to 3 merged; #10990 is closed, and what
remains of phase 4 is tracked in #13865, where the SV-COMP wrapper now
tries `--partial-order` on threaded `unreach-call` tasks by default, and on
`no-data-race` ones once a benchexec run confirms it; phase 5
items 1 to 4, the first two parts of item 5, `--spin-loop-reduction` and the
item 5 go/no-go measurements merged; the sanitizer run is dropped; item 5 is
a no-go (2026-12-28); `--lock-order-check`, `--k-induction`,
`--k-induction-parallel`, item 4's call results, the leak check, races on
array and struct locals that threads point to, thread arguments that point to any function's locals,
thread arguments that point into a pointer's target, as `&p[i]`,
thread arguments that reach a local through a local pointer or a parameter,
global pointers to a local of any function or thread, also stored
through a pointer in a callee,
global pointers and thread arguments that point to a `__thread` global,
shared locals with pointer fields and glibc's union `pthread_cond_t`,
heap objects with pointer fields, variable-length array locals that a pointer reaches,
races on two parts of an array or struct read in one statement,
locks that are fields of a global struct, or elements of an array field,
locks on a local or `__thread` mutex and on a mutex reached through a pointer,
also a global pointer to a global mutex,
locks on a mutex in a heap object, also at an offset that is not a constant,
recursive and error-checking ones included,
or a field of a struct a pointer points to,
recursive and error-checking mutexes, thread-specific data, cancellation,
glibc's union `sem_t` and `pthread_barrier_t`, and global unions,
races on union members, `_Atomic` ones included,
races through pointers to global arrays and structs and on an element
whose index is read through a pointer,
`pthread_mutex_destroy` under `--lock-order-check`,
condition variable and rwlock attributes, `thrd_current`,
assumptions under `--deadlock-check`,
`sem_getvalue`, semaphores under `--data-races-check`, cleanup handlers,
`thrd_detach`, `scanf`, `sscanf` and `fscanf` into a global,
user functions whose names start as a thread call's do,
extern pointers with no definition, such as glibc's `stdin`,
pointer fields of a global struct, arrays of pointers, the address of a
function without a body,
string literals in a global pointer or a pointer field, the address of a
global pointer,
pointer fields in a global union, as the kernel's `spinlock_t` holds,
thread results that point to a global or a heap object,
and the fixes for heap objects (#11730), for a thread argument and a
field footprint loaded through a pointer (#11872) and for a heap object's
size read by a thread spawned before its allocator halts (#11878) and for a
join result read on two paths so far
merged, and so are the fix for an `_Atomic` increment through a pointer
(#12412) and the result of `pthread_detach` (#12604); every task #11730 lists now gets the right answer at unwind 2 and 3.
A read through `memcpy`, `memmove`, `memcmp` or `memchr` is an event (§4,
phase 4).
The SV-COMP wrapper's `--partial-order` flag is merged (#11141), with the
removal of #11284's encoding; on `unreach-call` it gains 35 tasks and loses 2
(§4, phase 4). Every `weaver` run of `Concurrency.set` enters scope, and no `unreach-call`
verdict differs from the default's (§4, phase 4).
Phase 0 is done, with the measurements below (§4), and the
maintainer decided **go** on 2026-11-24. `--partial-order` verifies programs on global scalars, and
arrays and structs of them, including through pointers and through global
pointers that point only to globals and to heap objects,
and through thread arguments that point to a function's locals, parameters or heap objects, also when declared again, with threads created
in loops, thread attributes, mutexes, spinlocks, rwlocks and their trylocks,
condition variables and `pthread_cond_timedwait`, `pthread_exit`, the C11 `<threads.h>` calls built on them,
`pthread_once`, `pthread_self`, cancellation, semaphores, barriers and the scheduler intrinsics phase 1
lists, and calls through local and global function pointers, and checks data races on scalars and on the
elements and fields of arrays and structs, also through pointers to them, and deadlocks on mutexes, spinlocks,
rwlocks, their trylocks and joins, also under `--data-races-check-only`. Its
counterexamples list steps in the order the solver's clocks give them, and its
violation witnesses carry thread ids.
A loop or recursion cut by `--no-unwinding-assertions` stops only its own
thread and the threads that wait for it, and so does a lock on a mutex that
is never released. An access inside an atomic section races with a plain
one. A compound assignment to a narrow `_Atomic` object is recorded as a
write, and accesses to an `_Atomic` object never race. A failed
assumption, `abort()` included, stops only its own thread, also from inside
a callee, and a join on a thread that ends returns. A thread's argument
may be a value or a global's address, and a thread id may be stored in and
read from a global, also by a thread spawned after its joiner. A join may read the value its thread ends with, also a
pointer to a global or a heap object.
A global that no code changes after its initialiser is not an event.
Bitwuzla runs `--partial-order` faster than Z3. Clocks are as wide as the
event count needs, and Z3 is faster still with `--ir`, which Bitwuzla cannot
run. Loop guards are not pruned by the interval domain, which would carry one
thread's writes into the next. `--incremental-bmc` and `--falsification`
raise its unwinding bound, and the SV-COMP wrapper runs it by default. The
effort figures are estimates.
Phase 5 (§4) is new: it takes what Iekkë, second to Theta in C.Concurrency at
SV-COMP 2027, where ESBMC was eighth, measured on the same task set (§8).
**Origin:** [#10296](https://github.com/esbmc/esbmc/issues/10296), which found
`--schedule` unsound and slow, and its
[effort estimate](https://github.com/esbmc/esbmc/issues/10296#issuecomment-6798263610).
[#10847](https://github.com/esbmc/esbmc/pull/10847) and
[#10989](https://github.com/esbmc/esbmc/pull/10989) repaired `--schedule`;
its formula still grows exponentially with `--context-bound`. Tracked in
[#10990](https://github.com/esbmc/esbmc/issues/10990).
**Last updated:** 2026-12-29.

## 1. Goal

A new flag, `--partial-order`, verifies a multi-threaded program with one SMT
formula whose size is polynomial in the number of shared accesses and which
needs no context bound. Symex runs each thread once, without context switches.
Each shared access becomes an *event*, and constraints added after symex let
the solver choose the interleaving: a clock per event, a reads-from choice per
read, and a total order on the writes to each object. This is the approach of
CBMC's `partial_order_concurrency.cpp` and `memory_model_sc.cpp`, under
sequential consistency.

`--schedule` stayed until phase 4 (§4) had measurements; it is now removed
(#13865).

## 2. Baseline

From #10296, on a two-thread mutex counter (each thread runs
`lock; x = x + 1; unlock`):

| `--context-bound` | default | `--schedule` |
|---|---|---|
| 2 | 3 s | 6 s |
| 3 | 7 s | 29 s |
| 4 | 10 s | >150 s |

Phase 0 is judged against the default column, not against `--schedule`.

## 3. Where it attaches

- **Thread execution.** `reachability_treet` and `execution_statet`
  (`src/goto-symex/scheduler/`) already place every thread's steps in one
  equation under `--schedule`. Under `--partial-order` each thread runs to
  completion in a fixed order (`main`, then each spawned thread), with no
  clone and no backtracking. `goto_symext::intrinsic_spawn_thread`
  (`engine/builtin_functions/threads.cpp`) queues the start function instead
  of offering a context switch.
- **Shared-access detection.** `execution_statet::analyze_assign`,
  `analyze_read` and `get_expr_globals` (`scheduler/execution_state.cpp`)
  already find the shared objects an access touches, including those reached
  through a pointer (#9538). They emit events here instead of context-switch
  points.
- **SSA renaming.** A shared read normally renames to the current thread's
  latest L2 version (`level2t::rename`, `state/renaming.h`). Under
  `--partial-order` it gets a fresh, unconstrained L2 version; a shared write
  gets its usual new version. Both are recorded as events.
- **Event steps.** `symex_targett::step_typet` (`equation/symex_target.h`)
  gains `SHARED_READ`, `SHARED_WRITE`, `SPAWN`, `JOIN`, `ATOMIC_BEGIN` and
  `ATOMIC_END`. `sourcet::thread_nr` already tags every step with its thread.
- **Memory-model pass.** A new `equation/memory_model_sc.{h,cpp}` runs on the
  finished equation, before slicing and solving, and appends the order
  constraints as ASSUME steps, following the existing `ssa_step_algorithm`
  passes.

## 4. Phases

### Phase 0 — prototype (2–3 weeks, go/no-go)

Scope: global scalars only; no pointers, arrays, data-race check or witnesses.
`--partial-order` rejects anything outside this with an error.

- Events for reads and writes, `pthread_create`, `pthread_join`, and the
  `__ESBMC_atomic_begin`/`__ESBMC_atomic_end` pair the mutex model uses
  (`src/c2goto/library/pthread_lib.c`).
- Integer clocks, a reads-from choice per read, a total write order per
  object, and contiguous atomic sections.
- Compare with the default on the §2 program and on about 50 SV-COMP
  ConcurrencySafety tasks restricted to global scalars.

Done: `--partial-order` and its flag conflicts; a scope check on user code
(`goto-programs/partial_order_scope.cpp`) that names the first unsupported
construct; the five event step types, recorded by `symex_targett::event`.
Symex runs each thread to completion (`generate_partial_order_formula`) and
records user-global reads, under a fresh L2 name, and writes as events;
`--program-only` shows them. The operational model's state is still renamed
sequentially, so `pthread_join` waits on the spawn/join events of a later unit.
`equation/memory_model_sc.cpp` prepends hidden assumptions: a clock per event,
program order, a write order per object, and a reads-from choice per read with
its from-read constraints. A spawned thread's events follow its SPAWN event
and precede every JOIN on it; symex replaces `pthread_join` by a JOIN event,
so joins need a thread id that is not a global. No other thread's event falls
inside a user atomic section. Verification still rejects locks and
assumptions.

The three `github_10296_*` programs become `partial_order_github_10296_*`
pairs. Locks are still rejected, so the counter uses an atomic section.

Measurements (Z3, one core each, 2026-11-24). The §2 counter with an atomic
section in place of the mutex, N threads:

| N | default | `--context-bound 4` | `--partial-order` |
|---|---|---|---|
| 2 | 0.6 s | 0.6 s | 2.4 s |
| 3 | 10.7 s | 12.1 s | 10.1 s |
| 4 | >300 s | 269 s | 19.9 s |
| 5 | >300 s | >300 s | 58.4 s |

With the mutex, the default takes 1.1, 2.9 and 3.5 s at `--context-bound` 2,
3 and 4. Of 367 SV-COMP `unreach-call` tasks in `pthread*`, the scope check
rejects 113 and `--partial-order` decides 58 within 30 s, all from
`pthread-wmm`. On those 58, at 60 s each, it gets every verdict right with a
median of 14.1 s; the default decides 54 (median 1.3 s) and
`--context-bound` 2, 3 and 4 decide 58, 58 and 55 (medians 0.3, 0.5 and
0.5 s), with no wrong verdict.

Decision: **go**, by the maintainer on 2026-11-24.

**Go** if every verdict matches and the time grows more slowly than the
default's as the bound rises. **No-go** closes #10990 with the measurements
recorded here.

### Phase 1 — real programs (4–6 weeks)

- Arrays, and pointer dereferences expanded to one event per object in the
  value set.
- Threads created in a loop: one instance per unwinding.
- `pthread_mutex_*`, condition variables, `pthread_exit`.
- The scheduler-dependent intrinsics: `__ESBMC_yield` becomes a no-op;
  `__ESBMC_switch_to`, monitors and LTL are rejected;
  `__ESBMC_blocked_threads_count`, `__ESBMC_terminate_thread` and
  `__ESBMC_really_atomic_*` are ported or rejected one by one.

Done: a global array of scalars is one object. A read of an element reads the
whole array; an element write is an update, a write that also reads the
array's previous value, and the from-read constraint keeps every other write
out from between the two. A dereference reads, or updates, every global its
pointer's value set reaches; a global pointer and a global's address passed to
a function without a body are still rejected. A thread created in a loop is
one thread per unwinding, spawned under that unwinding's guard; a join whose
thread id differs between paths waits, on each path, for the thread it names.
`pthread_mutex_lock` and `pthread_mutex_unlock` on a global mutex are LOCK
and UNLOCK events; a lock is taken only if every earlier lock of its mutex was
released before it. An execution in which a thread waits forever for a lock is
not modelled; phase 2's deadlock check covers it. `pthread_cond_wait` is an
UNLOCK and a LOCK of its mutex: POSIX allows spurious wakeups and the
operational model takes one at will, so signals and broadcasts change nothing.
`pthread_exit` ends the path of the thread that calls it, main included.
`__ESBMC_terminate_thread` in user code does the same, and
`__ESBMC_really_atomic_*` opens and closes an atomic section like
`__ESBMC_atomic_*`; a read of the operational model's thread counters, such as
`__ESBMC_blocked_threads_count`, is rejected.

A call through a function pointer is accepted: symex runs each target in its
value set as an ordinary call, so the events in its body are recorded as for
a direct call. Taking the address of a function without a user body, such as
`pthread_mutex_lock`, is rejected, since symex records a sync call's events by
the callee's name (`partial_order_function_pointer*`,
`partial_order_race_function_pointer*`,
`partial_order_reject_function_pointer_lock`). Of the 32 `unreach-call` and
`no-data-race` tasks in sv-benchmarks `eb5dbd4` that the scope check
rejected for such a call, 4 enter scope (Z3 4.13.3, `--unwind 3
--no-unwinding-assertions`, 120 s); both modes
agree where both decide, and `--partial-order` decides in at most 1.9 s the
3 runs the default times out on. The other 28 stop later: 22 at a global
that is not a scalar or an array or struct of them, 6 at a global pointer.

A global function pointer is an event object, as any global pointer is: a
call through it reads it as an event, so it may see every user function a
thread assigns it, and runs each as above. Its initialiser may not name a
function without a user body (`partial_order_global_function_pointer*`,
`partial_order_race_global_function_pointer*`,
`partial_order_reject_global_function_pointer_lock`).

`scanf`, `sscanf` and `fscanf` may store into a global, or into an element
or field of one. Symex stores each conversion through `symex_assign`, so the
store is a write event, and a store to some of an object's bytes an update
(`partial_order_scanf*`, `partial_order_race_scanf*`). Of the 9
`unreach-call` and `no-data-race` runs in sv-benchmarks `eb5dbd4` that the
scope check rejected for it, 7 enter scope (Z3 4.8.12, `--unwind 3
--no-unwinding-assertions`, the wrapper's options, 60 s) and get the
expected verdict in at most 2.5 s; the default times out on 6 of them. The
other 2, `twostage_3`, stop at a mutex that is not a variable.

A mutex may be a heap object, or lie at a constant offset in one, as a
`malloc` through a `void *` wrapper allocates it: a lock names the heap
object and the offset its pointer's value set gives, and the object's
liveness is shared, so a `free` in main after the joins is not a use after
free (`partial_order_heap_mutex*`, `partial_order_deadlock_heap_mutex*`).
Of the 9 runs in sv-benchmarks `eb5dbd4` that stopped at such a mutex
(Bitwuzla, `--unwind 3 --no-unwinding-assertions`, 60 s), `twostage_3`
`unreach-call` and `twostage_3-race` `no-data-race` are now FALSE, as
expected, in under 5 s and 18 s, and the default times out on both;
`twostage_3` `no-data-race` times out in both modes. The 6
`per-thread-array-join-counter*` runs stopped: their mutex array has a
size that is not a constant.

A lock may also name a heap mutex at an offset that is not a constant, as
`&ms[i]` with `ms = malloc(n * sizeof(pthread_mutex_t))`. The lock events of
a heap object's mutexes share one name and carry the offset, and the memory
model pairs two of them only when their offsets are equal
(`partial_order_{,race_,deadlock_}heap_mutex_index*`). A recursive or
error-checking mutex may lie at such an offset: a thread's depths on a heap
object's mutexes are one array indexed by offset, so two index expressions
that name one mutex share its depth
(`partial_order_{recursive,errorcheck}_heap_mutex_index*`).

A lock on a field of a heap struct a pointer points to, as `&s->mutex` with
`s` from `container_of`, aborted symex, since the value set of `&s->mutex`
is unknown; the lock now looks up `s` and adds the field's byte offset
(`partial_order_{,race_}heap_mutex_member*`). The 2 runs that stopped there,
`goblint-regression/06-symbeq_{14,15}` `no-data-race` (sv-benchmarks
`eb5dbd4`, Z3 4.8.12, `--32 --unwind 3 --no-unwinding-assertions`), are now
SUCCESSFUL, as expected, in 1.4 and 0.8 s; the default at `--context-bound
3` gives the same. On `partial_order_heap_mutex_member_fail` and
`partial_order_heap_mutex_member_field_fail` the default reports no
violation, also with `--no-por`, though it finds the lost update when the
struct is a global; `--partial-order` finds it.

### Phase 2 — properties (3–4 weeks)

- Data race: two conflicting events from different threads, at least one a
  write, that the clocks do not order.
- Deadlock: no order lets the program finish.
- Rejected at first: atomicity, lock-order, the end-of-program leak check,
  k-induction and the incremental modes.

Done: `--data-races-check` claims, for each pair of conflicting events from
different threads, that no execution runs them back to back. The SC
constraints already order every such pair, so "unordered clocks" never
holds. Global arrays are rejected under the check, since an array is one
object.

`--deadlock-check` frees a stop time: the events before it are a prefix, and
only its locks need a release. The claim is that no prefix leaves main, and
every other thread with events left, waiting on a held mutex or on a join.
The other claims are checked on every prefix that reaches them: the claim's
thread and its spawn have run that far, and the prefix reaches no HALT (a
bound cut or a failed assumption). Condition waits, which wake at
will here, are rejected under the check.

Assumptions are accepted under `--deadlock-check`. A failed one halts its
thread, and no claim counts an execution that reaches the HALT, so an
assumption rules executions out and never waits, as in the default mode
(`partial_order_deadlock_assume*`).

`pthread_exit` and `thrd_exit` are accepted under `--deadlock-check`. Main's
call writes its end value as an event, and once that event is in the prefix
main need not wait: the threads outlive it, and some thread must wait
instead (`partial_order_deadlock_pthread_exit*`). `__ESBMC_terminate_thread`
in user code records no end and stays rejected under the check.

`--atomicity-check` is accepted. Its snapshot of a global and the assertion
that the global still holds it are two read events, so the solver may place
another thread's write between them. Only event objects are checked, since
symex renames the operational model's state in thread order
(`partial_order_atomicity*`).

`--lock-order-check` is accepted. Its operational model asserts at each
`pthread_mutex_unlock` that the mutex is held, and so does
`--deadlock-check`'s; symex records that claim with the UNLOCK event, and
the memory model states that some lock of the mutex has no release between
it and the unlock (`partial_order_lock_order*`,
`partial_order_deadlock_unlock_unheld_fail`). Its `pthread_mutex_destroy`
claims the opposite at the destroy, an UNLOCK event that happens only if the
mutex is not held, so it releases nothing; only main may
destroy a mutex, and then only main may initialise one, since the model's
check for a second destroy reads a field that symex renames in its own
thread order (`partial_order_lock_order_destroy*`,
`partial_order_reject_lock_order_*_thread`).

`--memory-leak-check` checks for leaks once every thread has run in symex,
where the operational model's valid bits hold every thread's frees, and
counts only executions that reach no HALT, as the default checks only
schedules in which every thread ends; before, `--partial-order` added no
check at the end and missed every leak (`partial_order_leak*`). Rejected
with it: a free that symex runs before the object's allocation, which would
set the valid bit again; a leak check that `abort()` or `exit()` runs after a
spawn; `--no-reachable-memory-leak`, which reads the globals' final values;
and `--deadlock-check`, which counts prefixes (`partial_order_reject_leak_*`).

### Phase 3 — traces and witnesses (1–2 weeks)

- `build_goto_trace` orders steps by their clock values in the model.
- Violation witnesses carry thread ids, reusing the waypoint threading from
  #10766.

Done: each event keeps its clock in its step, and `build_goto_trace` merges
the threads' steps by clock. A step takes the clock of its thread's next
event; a thread with no event follows its spawn. `--witness-output*` is
accepted: each spawn moves to its thread's first step when the merge put that
step first, so the YAML waypoints carry thread ids in clock order.

### Phase 4 — validation and tuning (3–4 weeks)

- Verdict comparison with the default on `regression/esbmc-unix` and
  `regression/esbmc-unix2`.
- A benchexec run on SV-COMP ConcurrencySafety (`needs-svcomp-run`).
- Integer vs bitvector clocks; Z3 vs Bitwuzla.
- Decide whether the SV-COMP wrapper uses `--partial-order` in any category
  and whether `--schedule` is removed.

`--schedule` is removed, as #13865 decided: the option, its execution state
and formula, and the guard that tied each step to its interleaving. Its own
tests go with it; tests that only passed it now run the default mode.

Done: `scripts/dev/partial_order_compare.py` runs each pthread test of a suite
with and without `--partial-order` and lists the disagreements. On
`esbmc-unix` and `esbmc-unix2` (564 tests, Z3, 20 s each, 2026-11-25), the
scope check or a flag conflict rejects 374, both modes decide 173 and agree
on 162 (median 0.29 s default, 0.26 s `--partial-order`), and
`--partial-order` times out on 9 that the default decides and runs out of
memory on `03_microbenchmark`. The 11
disagreements:

- Missed violations. `esbmc-unix2/01_pthread46` (`--unwind 2
  --no-unwinding-assertions`): two threads spawned in `main`'s `while(1)`
  loop both run `s++; assert(s == 1)`; the unwinding assumption that ends
  `main` also hid the threads' failure. Fixed: past its bound a thread
  records a HALT event instead of that assumption, and a join on a halted
  thread does not return, so only the joiner's later events and claims
  drop out; a thread halted inside an atomic section keeps every other
  event before it (`partial_order_loop_bound*`). Under `--deadlock-check`
  no claim counts an execution that reaches the HALT
  (`partial_order_deadlock_*cut*`). A lock may also wait forever: the thread halts before it,
  so a mutex that is never released, because its holder stopped at a bound
  or ended, no longer hides the other threads' earlier violations
  (`partial_order_lock_*`). A recursion past its bound now also records a
  HALT and ends its thread's path (`partial_order_recursion_bound*`).
  `github_2386_atomic_write_race_fail`: under `--data-races-check`, no race
  was reported between a write inside an atomic section and a plain read in
  `main`. Fixed: a section's bounds no longer separate a race, and two
  accesses inside atomic sections never race (`partial_order_atomic_race*`).
- False alarms. `github_4434_thread_local`: a `__thread` global was shared.
  Fixed: it is no longer an event, so each thread keeps its own SSA chain
  (`partial_order_thread_local*`).
  `github_9441_atomic_narrow_rmw`: a compound assignment to an `_Atomic`
  object narrower than int assigns to `(int)c`, which was not recorded as a
  write. Fixed: writes, element updates and dereference updates see through
  the cast (`partial_order_atomic_rmw*`).
  `esbmc-unix2/11_time_var_mutex`: a lock built from `abort()` in an atomic
  section did not keep a later thread out, since an assumption only
  constrained the claims after it in the equation. Fixed: a failed
  assumption halts its thread, as a loop bound does, and assumptions are
  accepted except under `--deadlock-check` (`partial_order_abort*`,
  `partial_order_assume_*`); the task now takes 100 s.
- Different semantics. In the four `github_6831_{stats,sleep_sets}*` tests
  the default runs `x++` as one step, so a lost update is not reachable;
  `--partial-order` reads and writes separately and finds it.
  `github_6474_reinit` re-initialises a locked mutex: the default unlocks
  it, `--partial-order` keeps it locked and reports a deadlock.
  `02_account_symbolic_05` runs the default at `--context-bound 1`.

Z3 against Bitwuzla (2026-11-27, one build with both, `--extra-args` of the
compare script). On the §2 counters, `--partial-order` takes, for 2 to 5
threads, 2.7, 5.1, 17.4 and 42.7 s with Z3 and 0.8, 3.4, 5.6 and 9.9 s with
Bitwuzla using atomic sections, and 1.0, 5.8, 58.2 and >120 s with Z3 and
0.5, 1.8, 5.0 and 22.1 s with Bitwuzla using the mutex. The default with
either solver passes 120 s from 4 threads with atomic sections and from 3
with the mutex. Variants without the last join are FAILED in every mode, in
under 0.5 s. On `esbmc-unix` and `esbmc-unix2` at 20 s, `--partial-order`
decides 175 tests with Z3 and 182 with Bitwuzla; Z3 times out on 7 that the
default decides, Bitwuzla on 1 (`03_arithmetic_progression_03`). Both
solvers give the same 11 disagreements: the 7 above that remained before
the `11_time_var_mutex` fix, and 4 false data races on an `atomic_uint`
(`github_2149_pthread_{2,6}`, `github_3955_{2,5}`), which C11 5.1.2.4p25
excludes. Fixed: the race check skips an object whose type is `_Atomic`
(`partial_order_atomic_object_race*`).

An access to a union member named the whole union, so two accesses to an
`_Atomic` member raced, as on `pthread-atomic-qualifier/atomic-qual-union-member`
(sv-benchmarks `eb5dbd4`), and so did a struct field next to a union field.
Fixed: the member stays in the access, and two members of one union overlap
(`partial_order_race_atomic_union_member*`, `partial_order_union_member_value*`).
Of the 2021 `unreach-call` and `no-data-race` runs of `Concurrency.set`
(Z3 4.13.3, `--unwind 3 --no-unwinding-assertions`), master decides 1100 in
10 s; rerun at 20 s with the fix, that task's verdict is the only change.

Clocks were 32-bit bitvectors. They now have the fewest bits that hold one
value per event and a stop time above them all. With Z3 (one core,
2026-11-27), the §2 counter with an atomic section takes 0.2, 0.2, 0.5 and
3.7 s for 2 to 5 threads, against 3.3, 5.3, 17.3 and 47.2 s at 32 bits. The
mutex counter is unchanged (55 s against 56 s at 4 threads), and so are the
`esbmc-unix{,2}` comparison's verdicts and times (75.8 s against 77.8 s in
total on the 175 tests decided). The Bitwuzla times above are at 32 bits;
narrow clocks under Bitwuzla are measured below.

Rerun with narrow clocks (Z3 4.13.3, 20 s each, 2026-11-27), the comparison
decides 211 tests in both modes and finds two more disagreements.
`esbmc-unix2/11_dekker` was a false alarm: symex runs the threads in turn,
and the online interval domain that prunes loop guards carried thread 1's
last write, `flag1 = 0`, into thread 2's loop guard, so thread 2 skipped its
wait loop. Fixed: that pruning is off under `--partial-order`, and
`--interval-symex-assert`, which prunes claims with the same domain, is
rejected (`partial_order_loop_guard*`). `esbmc-unix2/11_bluetooth` runs the
default at `--context-bound 2`; without the bound, or at 4, the default is
FAILED too.

Integer clocks. `--ir` makes every bitvector an integer, the program's own
data included, so it measures integer clocks only together with integer
data. On the §2 counters (thread ids in an array, Z3, 120 s), for 2, 3, 4,
5, 6 and 8 threads, `--partial-order --ir` takes 0.3, 0.2, 0.2, 0.3, 0.8 and
68.2 s with atomic sections, against 0.3, 0.3, 0.4, 4.5, 19.6 and >120 s
with bitvector clocks, and 0.3, 0.2, 0.3, 0.3, 0.5 and 31.3 s with the mutex,
against 0.3, 0.5, 0.6, 17.4, 76.2 and >120 s. Variants without the last join
are FAILED in under 0.5 s with either encoding. `--ir` does not change the
default's times, which pass 120 s from 4 threads with atomic sections and
from 3 with the mutex. On `esbmc-unix{,2}` both encodings give the same
verdicts; on the 212 tests `--partial-order` decides with both, it takes
58.7 s in total with `--ir` against 72.7 s with bitvectors.
`03_microbenchmark` runs out of memory with `--ir` instead of timing out.

Narrow clocks under Bitwuzla (Bitwuzla 0.9.0 and Z3 4.8.12 in one build, two
runs at a time on four cores, 2026-11-28). On the same counters, for 2, 3, 4,
5, 6 and 8 threads, `--partial-order --bitwuzla` takes 0.3, 0.3, 0.7, 1.9,
5.1 and >120 s with atomic sections and 0.3, 0.4, 0.5, 2.6, 8.1 and >120 s
with the mutex. Z3 on the same build takes 0.2, 0.3, 0.5, 4.5, 21.2 and
>120 s, and 0.3, 0.3, 0.7, 15.1, 67.1 and >120 s; with `--ir`, 0.2, 0.3,
0.3, 0.3, 0.8 and 62.2 s, and 0.2, 0.3, 0.3, 0.3, 0.7 and 35.9 s. The default
with Bitwuzla takes 0.4 and 6.9 s for 2 and 3 threads with atomic sections
and 2.3 s for 2 with the mutex, and passes 120 s beyond. Every variant
without the last join is FAILED in under 1.5 s. So narrow clocks help
Bitwuzla as they helped Z3, and Bitwuzla stays ahead of Z3 on bitvectors
from 5 threads; Z3 with `--ir` is fastest of all, and `--ir` rejects
`--bitwuzla`. On `esbmc-unix{,2}` (20 s each) with Bitwuzla,
`--partial-order` decides 219 tests and both modes decide 218, which take
71.7 s in total under `--partial-order` against 135.3 s under the default.
The 7 disagreements are the 6 semantic differences above and
`11_bluetooth`. `--partial-order` times out on `03_wronglock_01`, which the
default decides in 1.7 s, still runs out of memory on `03_microbenchmark`,
and decides `02_phase_02` in 0.3 s, where the default times out.

Rerun on master `7b4fa9868` (Z3 4.8.12, 8 s each, 2026-12-20), both modes
decide 472 tests and disagree on 15. Four were missed violations, the
`por_local_{memcpy,memmove,memcmp,memchr}_read_fail` tests: symex runs these
calls as intrinsics that read through a pointer argument, so the read had no
event and took main's last value. Fixed: the targets of the pointers each
intrinsic reads are read whole, as events (`partial_order_intrinsic_read*`).
Their `SUCCESSFUL` counterparts now fail as `por_local_mutex` does, on a
worker's access to main's local after main returns, which the default does
not report.
A global of number type that no code assigns after its initialiser, and
whose address no code takes, is not an event: every thread reads its initial
value, and symex propagates it as the default does. `03_wronglock_01`
bounds its spawn and join loops by two such globals, so each read was a
fresh value and symex unwound the loops without end
(`partial_order_constant_global*`). On `esbmc-unix{,2}` (Z3 4.8.12, 8 s
each, 2026-12-20), `03_wronglock_01` and `04_bzip2smp_01` are now FAILED,
as expected, in 0.6 and 2.7 s, where they timed out; no other verdict
changes, and the 482 tests decided before take 319 s against 332 s.

A pointer into a variable-length array local, held in a global or passed as
a thread argument, stopped symex with an uncaught exception: the access's
footprint took the element's size, which is not constant. Such an access now
touches the whole array (`partial_order_{,race_}vla_pointer_element*`,
`partial_order_thread_arg_vla*`). The same comparison (Z3 4.13.3, 8 s,
2026-12-20) found this on `mpor_aggregate_ptr_race_vla_element`, which is
now FAILED, as expected. Of its other 14 disagreements, 7 are the semantic
and bound differences above, 4 are the `por_local_*_read_fail` tests that
#12582 addresses, and in 3 (`por_local_mutex`, `github_152_success2`,
`03_bluetooth_driver_02`) a thread reads main's local after main returns
without a join, which the default does not report.

`--partial-order` runs under `--incremental-bmc` and `--falsification`: each
bound is one `--partial-order` run, and the forward condition proves the
program once no thread's loop passes the bound (`partial_order_incremental_bmc*`,
`partial_order_falsification_fail`). These strategies do not propagate
arrays, so a join on `id[j]` reads the ids' array in its event's guard; the
slicer now counts that read, where it had dropped the stores to the array
(`partial_order_incremental_join*`). A pass that runs symex again renumbered
heap objects from zero, while each k after the first starts above the
objects the earlier k minted, so the recorded targets named other objects
and `sssc12` reported a false race at k = 2; a pass now restarts from the
run's first number (`partial_order_incremental_heap_rerun*`, #11730). `--k-induction` runs too: the spawn
turns its inductive step off, as in the default mode, so it runs the base case
and the forward condition (`partial_order_k_induction*`). So does
`--k-induction-parallel`, whose forked processes each run the scope check on
the program they build; a rejected program ends as `VERIFICATION UNKNOWN`, as
a frontend error does there (`partial_order_k_induction_parallel*`).

The SV-COMP wrapper's `--partial-order` flag runs a threaded `unreach-call`
or `no-data-race` task as `--partial-order --incremental-bmc`, and falls back
to the default command when that run reaches no verdict within half the time
budget and 4 GB; `--sv-comp` no longer adds
falsification rounds under `--partial-order` (`partial_order_sv_comp*`).
`no-data-race` was left out at first: a 900 s run found false races on heap
objects (#11730), which the fixes that followed address.

That run's first attempt gave 689 wrong `false` verdicts, all from
`--smt-symex-guard`, which `--sv-comp` turns on: the equation encoded during
symex never received the clock and read-from constraints `--partial-order`
splices in. #11284 encoded them (#11196). The
900 s run still gave wrong `false` verdicts in `weaver`: the questions
`--smt-symex-guard`, `--smt-symex-assume` and `--smt-thread-guard` ask during
symex see the guards before the memory model rewrites them, so a join on a
thread that aborted, or was cut at its loop bound under `--incremental-bmc`,
returned. `--sv-comp` no longer turns `--smt-symex-guard` on under
`--partial-order` (`partial_order_sv_comp_abort*`,
`partial_order_sv_comp_loop_cut*`), and
`--partial-order` rejects the `smt-during-symex` option, which those three
flags and `--smt-symex-assert` turn on (`partial_order_reject_smt_*`). Only
those flags encode steps during symex, so the
memory model's constraints now always precede every encoded step, and
#11284's encoding of the steps spliced in front is removed.

Benchexec on the 789 `unreach-call` concurrency tasks of `svcomp27-freeze`
(`c9813a5008`, 900 s, 7 GB, one machine), the wrapper with and without its
`--partial-order` flag: the default command gets 486 right (score 639) and
the flag 519 (score 695), with no wrong result in either. The flag gains 35
tasks and loses 2, `pthread/triangular-longest-1` and `-2`. UAutomizer
confirms 144 of the default's 153 correctness witnesses and 154 of the
flag's 176, refuting none, and 61 of 333 and 64 of 343 violation witnesses. The maintainer
decided on 2026-12-28 (#13865) to pass the flag in the ConcurrencySafety run
definition on `unreach-call`, to measure `no-data-race` with it, and to
remove `--schedule` in a PR of its own.

The `--partial-order` attempt had a fixed 435 s, so in a 100 s or 300 s run
a task it did not decide never reached the default command. It now takes
half of the run's limit, which the wrapper's `--time-limit` gives, 900 s
unless set; `scripts/benchexec.sh` passes its `TIMEOUT` there, since
benchexec's `-T` changes the limit without telling the tool.

The wrapper's flag is on by default, and `--no-partial-order` turns it off.
A flag in one category's run definition would hold only for the run
definitions that carry it, and SV-COMP's own benchmark definition for ESBMC
would need the same change; the wrapper already limits the attempt to
threaded `unreach-call` and `no-data-race` tasks. The `no-data-race` part is
measured by a benchexec run before it is merged.

`--slice-assumes` gave false alarms, such as `partial_order_pointer_heap`
and `partial_order_free_heap_global` FAILED: the memory model's constraints
come first in the equation, and the slicer's one reverse pass dropped those
whose symbols no later step read. It is rejected
(`partial_order_reject_slice_assumes`).

A halt hid violations. Once any thread halted, a join on a thread that never
halts was taken never to return, since the disjunction of no halts is true,
and the joining thread's later claims held. So main's `reach_error()`, which
`--enable-unreachability-intrinsic` turns into a claim and `assume(0)`, was
never reported. Fixed: such a thread ends (`partial_order_halt_*`).

Enumerated schedules. `scripts/dev/partial_order_outcomes.py` generates small
programs with atomic accesses, enumerates their interleavings itself, and
checks that `--partial-order` reaches exactly the same tuples of read values.
It shares no code with either exploration, so it also finds an error that both
have (#13766).

SV-COMP subset. `partial_order_compare.py` also runs SV-COMP task
definitions, with the phase 0 options. On the 405 `unreach-call` tasks of
the 12 `c/pthread*` directories phase 0 used (Z3 4.13.3, 30 s, 4 jobs,
2026-11-28), `--partial-order` gave 37 wrong verdicts, all false alarms and
36 of them in `pthread-wmm`. `assume_abort_if_not` calls `abort()` in a
callee, and `pop_frame` restored the caller's entry guard, which dropped
the halt from it; a loop bound in a callee did the same. Fixed: a frame
records the halt and returning keeps the merged guard
(`partial_order_halt_callee*`). Now `--partial-order` decides 225 tasks
(210 from `pthread-wmm`, median 8.6 s) and the default 199 (median 3.2 s),
every verdict right; both decide 126 and agree on all of them. The scope
check rejects 101, 91 for a global that is not a scalar or an array of
scalars; 64 time out and 15 run out of memory, against 162 and 44 for the
default.

A global struct whose fields are scalars, arrays or structs of them is one
object, as an array is: a field read reads the struct, and a field write,
directly or through a pointer, updates it. `pthread_` types stay out, since
LOCK and UNLOCK events order them, and `--data-races-check` rejects a global
struct as it does an array (`partial_order_struct*`). On the 473
`unreach-call` tasks of the 26 `c/pthread*` directories of sv-benchmarks at
`67f8e5a3`, this moved no task into scope: the scope check rejects 136, 86
of them for a non-scalar global, and 58 of those, all in `pthread-wmm`, for
an `int *` global such as `x$read_delayed_var`.

A global pointer is now an event object too, if every value assigned to it,
its initialiser included, is a global's address or null. A read may see any
thread's write, so its value set becomes all of those values; taking the
pointer's address is rejected (`partial_order_global_pointer*`,
`partial_order_reject_pointer_*`). The 58 tasks enter scope and the scope
check rejects 78. On them (Z3 4.8.12, 30 s, 4 jobs, 2026-11-28; all expect
FAILED) `--partial-order` decides 29 (median 16.1 s on those both decide),
times out on 28 and runs out of memory on `safe008_power.opt`; the default
decides 45 (median 0.3 s). Both decide 26 and agree on all of them.
Taking a global pointer's address in a global or static initialiser, which
runs in `__ESBMC_main`, is rejected too; it had hidden a write through the
address (#11234). Both are accepted now; see phase 5, item 4.

`pthread_create` passes a thread argument other than NULL if it is a value,
which the thread receives as it was at the spawn, or a global's address, which
the thread dereferences as any pointer to a global. A pointer that may reach
a local is still rejected, since the thread would read the local's last value
in its owner's run (`partial_order_thread_arg*`). On the 405 SV-COMP tasks,
no first rejection changes: the 30 tasks whose sources pass an argument other
than NULL, 10 of them an address, are rejected earlier, 25 for a global that
is not a scalar or an array of scalars.

A join whose thread id reads a global, such as `pthread_join(t[i], 0)` with
a global loop counter `i`, is accepted: the id is symbolic, and the join
waits, under each value it may take, for the thread with that id
(`partial_order_join_global*`). `pthread_create` may also store the id in a
global: the store is an update through the pointer argument, so a join in
any thread reads it as an event (`partial_order_create_global*`). Such an id
may name a thread that a later thread spawns, after the joiner has run in
symex, so a join on a symbolic id is one JOIN event that the memory model
matches against every thread (#11231, `partial_order_join_late_spawn*`).

`pthread_join` may take a result pointer other than NULL. The value a thread
returns or passes to `pthread_exit` is a write event on a hidden object of
its own, and a join reads it after its JOIN event. Symex runs the joined
thread after its joiner, so the value has no value set there. A thread's
end value now records its targets, as a write to a global pointer does, and
a join reads them; a target the join missed makes the pass stale, so symex
runs again. A join into a global pointer adds them to its targets. A thread
that ends with a pointer to a local is rejected
(`partial_order_join_result_{pointer,pointer_stored,heap}*`,
`partial_order_reject_join_result_local`). On `pthread-join-result`
(sv-benchmarks `eb5dbd4`, Z3 4.8.12, `--32 --unwind 5
--no-unwinding-assertions`), `lookup-wrong-key` is FAILED, as expected, in
1.1 s, as the default at `--context-bound 3`, and `shared-buffer` under
`--data-races-check-only` reports its expected race in both modes;
`dangling-local` stops at the scope check.
Of the 20 `esbmc-unix{,2}` tests that read a join result, 10 include
`pthread.h`; 2 now pass the scope check, and both modes agree on them.
`pthread-join-result/count-scale` enters scope and is FAILED, as expected;
`lookup-wrong-key` and `shared-buffer` return a global's address.
A join into a global pointer, `pthread_join(id, &p)`, assigns `p` an unknown
value, so a dereference of the result is checked against any pointer; `p`
kept its initialiser's value set before, which hid a NULL dereference
(#11236, `partial_order_join_result_global_pointer*`).

`pthread_attr_*` calls are accepted: they have no body, and the operational
model ignores the attributes `pthread_create` gets. A join on a thread id
in heap memory crashed the solver, since symex renamed the id without
dereferencing it; it now reads the id as any other read
(`partial_order_thread_attr*`, `partial_order_join_heap*`). Two SV-COMP tasks,
both in `pthread-C-DAC`, were rejected for `pthread_attr_init`.
`pthread-finding-k-matches` now stops at a thread argument that points to a
local. `pthread-numerical-integration` joins on a global index, which #11207
accepts; with it, the task enters scope, and `--incremental-bmc` with and
without `--partial-order` reaches no verdict in 120 s.

`pthread_once` runs its operational model, whose atomic sections now count as
events, since they guard the user's `pthread_once_t`; its wait is atomic too,
so `--data-races-check` sees no race on it. `--deadlock-check`, which keeps
that wait's assumption, rejects it (`partial_order_once*`). Of the 10
`unreach-call` and 15 `no-data-race` tasks of `c/pthread-once` at
`67f8e5a3`, 20 enter scope; the other 5 were rejected, before #11214, for a
global pointer assigned other than a global's address, or a thread id
stored in a global.
On the 20 (Z3 4.8.12, `--unwind 3
--no-unwinding-assertions`, 60 s) `--partial-order` gets every verdict right
in at most 1.6 s; the default times out on 4.

`--data-races-check-only` limits the default's interleavings to the race
claims; `--partial-order` has none to limit, so it runs `--data-races-check`
(`partial_order_races_only*`). Of the 40 pthread tests in `esbmc-unix{,2}`
that pass the flag, 9 now pass the scope check, and both modes agree on all 9.

`--data-races-check` accepts a global array or struct. Each access event
names the element or field it touches, with its indices renamed, and two
accesses race only if those overlap (`partial_order_race_array*`,
`partial_order_race_struct*`). An index read through a pointer is
dereferenced before it is renamed, so it names the element it selects too
(`partial_order_race_deref_index*`). A statement that
reads two parts of one is one read event per part; the events share the
value read, and each compares only its own part of it
(`partial_order_race_two_parts*`, `partial_order_race_struct_two_parts*`).
Its address may be taken: an access through a pointer to such a global
names the element or field the pointer's value set selects, as for a heap
object or a shared local (`partial_order_race_global_address*`). A pointer
that may name two fields of one struct is taken to touch the whole struct.
On the 43 sv-benchmarks `eb5dbd4` `no-data-race` tasks rejected for this
(Z3 4.8.12, `--32 --unwind 3 --no-unwinding-assertions`, 60 s), 26 stop at
another check, `--partial-order` decides 12, each with the default's
verdict, times out on one the default proves, and 4 time out or run out of
memory in both modes.

`pthread_mutex_trylock` is a LOCK event, if it takes its mutex and returns 0,
or a BUSY event, if it returns `EBUSY`; a BUSY event needs a lock of its mutex
before it with no release in between (`partial_order_trylock*`). Under
`--deadlock-check` a pending trylock never waits, since it would return
`EBUSY`; this holds for spinlock and rwlock trylocks too
(`partial_order_deadlock_*trylock*`).

`pthread_spin_lock`, `pthread_spin_unlock` and `pthread_spin_trylock` on a
global spinlock are the LOCK, UNLOCK and trylock events of a mutex; a thread
that spins forever is a thread that waits forever for a lock
(`partial_order_spin*`, `partial_order_deadlock_spin*`).

`pthread_rwlock_wrlock` is a LOCK event and `pthread_rwlock_rdlock` an RDLOCK
event: two read locks need no release between them, any other pair does, and
only the holder's thread releases a rwlock (`partial_order_rwlock*`).
`pthread_rwlock_trywrlock` is a LOCK or a BUSY event, as a mutex trylock
is; `pthread_rwlock_tryrdlock` is an RDLOCK event or an RDBUSY event, which
needs a write lock held (`partial_order_rwlock_try*`). Under
`--deadlock-check` a pending read lock waits only for a write lock that has
no release, so two readers never deadlock (`partial_order_deadlock_rwlock*`).

The C11 `<threads.h>` calls are accepted where their operational model
(`c2goto/library/threads_lib.c`) calls a pthread function that is:
`thrd_create`, `thrd_join`, `thrd_exit`, `thrd_yield`, `thrd_sleep`, the
`mtx_*` and `cnd_*` calls, and `call_once`, `mtx_recursive` included
(`partial_order_c11_*`, `partial_order_reject_c11_*`). `thrd_detach` runs
`pthread_detach`'s model, and its result follows that call's
(`partial_order_c11_detach*`). `--deadlock-check`
accepts them too, since symex turns the model's `pthread_mutex_lock` and
`pthread_join` into events whatever the frontend renames them to, but
rejects `mtx_timedlock`, whose model may wait forever where the call would
time out, `cnd_wait` and `cnd_timedwait`, which wake at will here, and
`call_once`, as it rejects `pthread_once` (`partial_order_deadlock_c11*`). On
`partial_order_deadlock_c11_fail` the default reports no deadlock, since
the model's `pthread_mutex_lock` is the variant without the check;
`--partial-order` finds it.

`sem_init`, `sem_wait`, `sem_trywait`, `sem_post` and `sem_destroy` run their
operational model, whose atomic sections now count as events, as
`pthread_once`'s do, since they guard the user's `sem_t`. A wait whose
assumption fails halts its thread, as a lock that is never released does.
`--deadlock-check` rejects every semaphore call, since a wait's assumption
is kept (`partial_order_sem*`). `sem_getvalue` runs its model too: its read
of the user's `sem_t` and its store through the result pointer are events
(`partial_order_sem_getvalue*`). `--data-races-check` accepts a call on a
global `sem_t`: the model accesses it only in atomic sections, so no race is
claimed on it, and a wait orders the accesses around it
(`partial_order_race_sem*`).

Fixed: glibc's `sem_t` and `pthread_barrier_t` are unions, and a union was
not an event object, so a program preprocessed against glibc's headers had
no events on them. A semaphore ordered nothing, which reported a false race
on `pthread-race-challenges/semaphore-posix`, and a barrier wait missed a
reachable violation. A union of scalars, arrays and structs is now one
object, and a field of it names the whole union, since the fields overlap.
No race is claimed on a barrier, whose model reads its generation outside an
atomic section (`partial_order_glibc_*`, `partial_order_race_glibc_*`,
`partial_order_union*`, `partial_order_race_union*`). With Z3 4.8.12,
`--unwind 3 --no-unwinding-assertions` and 30 s, the 40 semaphore and
`pthread-barrier*` runs in sv-benchmarks `eb5dbd4` give no wrong verdict;
`semaphore-posix` now times out at 180 s, as the default does.

The timed waits are accepted: `mtx_timedlock` and `cnd_timedwait` are
`mtx_lock` and `cnd_wait` or a timeout, as their operational model chooses,
and `sem_timedwait` runs its model, as `sem_wait` does
(`partial_order_c11_timed*`, `partial_order_sem_timedwait*`).
`pthread_cond_timedwait` now has a model: it returns `ETIMEDOUT` or runs
`pthread_cond_wait`, as its operational model chooses, so the default no
longer keeps the mutex held across the wait. `--deadlock-check` rejects it,
as it does `cnd_timedwait` (`partial_order_cond_timedwait*`). On
`partial_order_sem_timedwait_fail` the default reports no violation, though
main may time out before the post; `--partial-order` finds it.

`pthread_self` and `pthread_equal` are accepted: each thread runs in its own
symex state, so `pthread_self` gives the id its `pthread_create` returned
(`partial_order_thread_self*`); so are C11's `thrd_current` and `thrd_equal`,
whose model calls them (`partial_order_c11_current*`). The
`pthread_mutexattr_*` calls are accepted too, but a kind other than a
constant is rejected (`partial_order_mutexattr*`,
`partial_order_reject_mutexattr_kind`). The operational model ignores a
mutex's sharing and priority attributes and every condition variable and
rwlock attribute, so their calls are accepted as the thread attribute calls
are (`partial_order_sync_attr*`).
A recursive mutex nests: symex counts, per thread and mutex, how often the
thread holds it, and a lock or trylock while it is held, or an unlock that
leaves it held, records no event. The kind is read as the operational model
lays the mutex out, so a program built against glibc's `<pthread.h>` nests
too (`partial_order_recursive_*`, `partial_order_deadlock_recursive*`). The 10
tasks in sv-benchmarks `eb5dbd4` that set a recursive kind, which the scope
check rejected, now enter scope (Z3 4.13.3, `--unwind 3
--no-unwinding-assertions`, 60 s): `--partial-order` gets every verdict right,
each in under 1 s, and so does the default, which takes 21 to 56 s on three.
An error-checking mutex keeps the same per-thread count: a lock by its owner
returns `EDEADLK` and an unlock by a thread that does not hold it returns
`EPERM`, and neither records an event; a trylock by its owner finds it busy
(`partial_order_errorcheck_*`, `partial_order_deadlock_errorcheck*`).

`pthread_detach` runs its operational model, so detaching a thread twice
fails, whichever thread detaches first. The model returns `ESRCH` for a
thread that has ended, which it read from bookkeeping that symex renames in
its own thread order, so its result was rejected. Each thread now writes a
hidden ended flag at its spawn and at its end, as events, and symex sets the
model's entry to that flag, read as an event, before the model runs; a
thread that halts at a bound never ends (`partial_order_detach_result*`,
`partial_order_c11_detach_result*`). The 7 `esbmc-unix2/01_pthread6{6..9}`
and `01_pthread7{0,1,2}` tests that the scope check rejected for it enter
scope (Z3 4.8.12, 60 s): 6 get the expected verdict, as the default does,
and `01_pthread67`, whose loops are bounded by a shared global, does not
end its unwinding.

`pthread_key_create`, `pthread_getspecific` and `pthread_setspecific`, and
C11's `tss_create`, `tss_get` and `tss_set`, run their operational model.
Each thread's values are slots only that thread reads, so symex's thread
order keeps them right, and a thread's return runs the key destructors.
Only main may create a key, since the model's key count is renamed in
symex's thread order, and a key destructor is rejected if the program calls
`pthread_exit`, where symex ends the thread without running it
(`partial_order_thread_specific*`, `partial_order_c11_tss*`,
`partial_order_reject_key_*`, `partial_order_reject_c11_tss_create_thread`).

`pthread_setcancelstate` and `pthread_setcanceltype` run their operational
model. Each thread reads and writes only its own
slots, so symex's thread order keeps them right, and the old state the call
stores through its pointer is an event. `pthread_cancel` writes a hidden
flag of the thread it names as an event, which the spawn clears; at
`pthread_testcancel`, which the `nanosleep` models call, a join, `sem_wait` or
a condition wait, the thread reads it and,
if its state enables it, ends with `PTHREAD_CANCELED`, releasing a wait's
mutex as the model does (`partial_order_cancel_state*`,
`partial_order_cancel*`). A cancel on an id that does not rename to a
constant stops the run, and a key destructor is rejected if the program
cancels (`partial_order_reject_cancel`,
`partial_order_reject_key_destructor_cancel`).

`pthread_cleanup_push` and `pthread_cleanup_pop` run their operational
model, whose handler stack has slots only their thread reads. Its flag that a
pop asserts is set by any thread's push, so a pop must follow a push in its
own function, as POSIX pairs them in one lexical scope, and a handler is
rejected if the program calls `pthread_exit` or `pthread_cancel`, where
symex ends the thread without running it (`partial_order_cleanup*`,
`partial_order_reject_cleanup_*`).

A lock may name a local or `__thread` mutex, or an element or field of a
local. Its events name the variable's level-1 instance, so each call, each
declaration in a loop and each thread has a mutex of its own
(`partial_order_local_mutex*`, `partial_order_thread_local_mutex*`,
`partial_order_cond_local_mutex*`, `partial_order_cond_timedwait_local_mutex*`,
`partial_order_deadlock_local_mutex*`).
Of the 14 `unreach-call` and `no-data-race` tasks in sv-benchmarks
`eb5dbd4` that the scope check rejected for a mutex that is not a global
(21 runs, Z3 4.8.12, `--unwind 3 --no-unwinding-assertions`, 60 s), one
enters scope:
`pthread-race-patterns/mutex-local-mutex-race`, whose race `--partial-order`
reports in 0.6 s and the default does not find in 60 s. The other 13 reach
their mutex through a pointer.

A lock on a mutex reached through a pointer, as `pthread_mutex_lock(&p->m)`,
is one event per target the dereference of the pointer chooses, under the
condition that the pointer names it. A thread argument may point to a local
struct with mutex fields (`partial_order_mutex_pointer_*`,
`partial_order_deadlock_mutex_pointer*`). None of the 28 tasks in
sv-benchmarks `eb5dbd4` that lock through a pointer enters scope yet
(Z3 4.8.12, `--unwind 3 --no-unwinding-assertions`): 21 stop at a global
pointer assigned other than a global's address, the 6 `pthread-divine`
barrier tasks at a thread argument, and one at a mutex kind.

A global pointer may hold a global mutex's, spinlock's or rwlock's address,
as `pthread_mutex_t *mp = &m1`: a lock through it names the mutex, so the
mutex is a target like a global's address and records no event of its own
(`partial_order_mutex_pointer_to_global*`,
`partial_order_race_mutex_pointer_to_global*`). On
`goblint-regression/28-race_reach_51-mutexptr_racefree` (sv-benchmarks
`eb5dbd4`, Z3 4.13.3, `--unwind 3 --no-unwinding-assertions`), the one
`unreach-call` task in the concurrency directories that stopped there,
`--partial-order` proves `unreach-call` in 0.8 s and `no-data-race` in
4.9 s; the default times out on both at 120 s.

A mutex, spinlock or rwlock may be an element of a global array. Each
element is a lock object of its own; a lock at a symbolic index is one
event per element, under the condition that the index names it
(`partial_order_mutex_array*`, `partial_order_deadlock_mutex_array*`).
A global struct, or an array of them, may also hold mutexes, spinlocks,
rwlocks and condition variables among its fields. Each lock field is a lock
object of its own, named by its field, and only the operational model writes
it (`partial_order_struct_mutex*`, `partial_order_struct_cond_wait*`,
`partial_order_race_struct_mutex*`).

`pthread_barrier_init`, `pthread_barrier_wait`, `pthread_barrier_destroy` and
the `pthread_barrierattr_*` calls run their operational model, whose atomic
sections count as events, as the semaphore calls' do, since they guard the
user's `pthread_barrier_t`; a global barrier is an event object, as a `sem_t`
is. A waiter whose round never completes halts at the model's assumption.
`--deadlock-check` rejects a barrier wait (`partial_order_barrier*`,
`partial_order_race_barrier*`, `partial_order_reject_deadlock_barrier`). Of
the 32 `unreach-call` and `no-data-race` tasks in sv-benchmarks `eb5dbd4`
that the scope check rejected for a barrier call (33 runs, Z3 4.8.12,
`--unwind 3 --no-unwinding-assertions`, 60 s), `--partial-order` decides 31,
every verdict right (median 1.6 s, against 0.7 s for the default on the 29
both decide); one stops at a global pointer and one times out. The default
times out on 3, and `--partial-order` decides 2 of them, in 2.0 and 12.7 s.

Fixed: an increment, decrement or compound assignment of an `_Atomic`
element, field or pointee, as `A[i]++` with `_Atomic int *A`, was a
separate read and write, so `--partial-order` could lose one thread's
update; the frontend wrapped the read-modify-write in an atomic section only
for an `_Atomic` variable (C11 6.5.2.4p2, 6.5.16.2p3). It now wraps every
`_Atomic` lvalue, read from the symbol table as the race check reads it
(`partial_order_atomic_rmw_deref*`). `weaver/popl20-min-max-inc-dec`
(#12412, `--32 --unwind 2` and 3 `--no-unwinding-assertions`, Z3 4.13.3)
was FAILED and is now SUCCESSFUL, as expected, in 15 and 48 s; the default,
also at `--context-bound 3`, times out at 120 s.

### Phase 5 — what Iekkë measured (proposed, 11–16 weeks)

Iekkë (§8) is CBMC with Deagle's front end and two concurrency encodings: a
bounded-round one for finding bugs and CBMC's partial order, the encoding
`--partial-order` follows, for proofs. Its repository records clause
ablations and corpus runs on SV-COMP's `Concurrency.set`, so each item below
starts from a number measured on CBMC, not on ESBMC. Each step measures the
ESBMC side first and drops the item if the prize is not there. In order:

1. **A static race-freedom check** (2–3 weeks). Before any unwinding, a pass
   on the GOTO program reports a program race-free when every pair of
   conflicting accesses from code that can run concurrently is ordered by
   create and join in `main`, holds a common mutex named by a constant
   address, or lies in atomic sections; anything else it cannot decide
   exactly is unknown. Iekkë's `--static-race-check` answers race-free on 561
   of 933 expected race-free `no-data-race` tasks and on none of 310 racy
   ones. Where a task's loops have no fixed bound, no amount of unwinding
   proves it, and ESBMC timed out on 838 of the 1227 `no-data-race` tasks at
   SV-COMP 2027. The pass needs no event encoding and can reuse the object
   analysis of `partial_order_scope.cpp`.
2. **Thread-private objects** (1 week). A global that one thread alone reads
   and writes is still an event under `--partial-order`, with reads-from
   choices that its thread's program order already fixes. On 76 hard
   `no-data-race` tasks Iekkë finds such objects in every one, 60.4% of the
   objects on average (thread-id arrays local to `main` among them), and
   moving them out of the event set cut one task's formula by 20.7%. It gates
   the change on the objects holding at least 1% of the shared accesses,
   since below that the renumbering only perturbed the solver (1.44x slower
   on `elimination_backoff_stack`). An object one thread touches cannot race,
   so the race check loses nothing.
3. **Reads-from by index for arrays** (2–3 weeks). An element write is an
   update of the whole array here, as in Iekkë's chain, and there arrays held
   64–90% of the clauses on the `pthread-ext` stacks and queues. Its
   `--array-rf` answers a read of `a[j]` by matching it against the writes at
   index `j` and keeps the array out of the value flow: 2.4x to 10.2x fewer
   clauses on those tasks and no verdict difference in 537 runs. Here the
   analogue restricts a read's reads-from choice and its from-read
   constraints to writes whose index may equal its own. Whether ESBMC pays
   the same cost through SMT array equalities is unmeasured; measure the
   share of the formula in array objects first. Its first version ordered
   the candidates wrongly and proved a reachable violation away, which no
   `no-data-race` sweep could see (§5).
4. **Shared pointers by fixpoint** (2–3 weeks). Symex runs the threads in a
   fixed order, so a thread run before the one that publishes a pointer never
   learns its target. That is why a global pointer is accepted only if every
   value is a global's address, and a thread argument that may reach a local
   is rejected. Iekkë repeats symex, topping up each shared pointer read with
   the value sets collected so far, until a pass adds nothing, and counts only
   a converged run as a proof. Seeding every pointer from the union instead
   widened them all and hid a real race (`per-thread-array-join-counter-race-4`).
   This would bring the 78 tasks the scope check rejected on 2026-11-28 into
   scope, as far as their pointers go.
5. **A bounded-round mode, `--partial-order --rounds K`** (4–6 weeks,
   go/no-go). The paper's encoding: threads run round-robin in spawn order
   for K rounds; per thread and round a context-switch point says which events
   run; per object, write and round one chain variable holds the object's
   latest value; a read is a K-way choice over the chain. Its size is linear in
   K and the number of events, against the quadratic reads-from and cubic
   from-read constraints of §1, and it needs no clocks. The events, guards,
   thread ids and atomic sections of phases 0 to 3 are its input; only the
   memory-model pass is new. Two parts of Iekkë make it more than a bug
   finder. `--infer-rounds` bounds the rounds any execution of the unwound
   program needs, 1 plus the most backward conflict edges on a happens-before
   path, so a run at that bound is complete; and one formula built for B
   rounds answers every R ≤ B under solver assumptions that switch rounds off.
   **Go** if it decides, within the bound the default's `--context-bound`
   would use, tasks that `--partial-order` times out on.

Done, item 1: `--static-race-check` (`goto-programs/static_race_check.cpp`)
decides race freedom on the GOTO program before unwinding and prints "no
data race" or "unknown" with a reason (`static_race_check*`, #11325). On
the 1227 SV-COMP 2027 `no-data-race` tasks it proves 459 of the 917
race-free ones, 357 of which ESBMC timed out on, and none of the 310 racy
ones. The wrapper asks it first on `no-data-race` tasks without a witness
to validate and answers TRUE only on its "no data race" line (#11328).

Done, item 2: an object whose reads and writes all come from one thread
gets no reads-from choice and no from-read constraint; each read takes the
latest earlier write that happens, as an if-then-else over its thread's
writes (`partial_order_private*`). Every global's initialiser is a write by
main, so only objects main alone uses qualify, such as a global array of
thread ids. On the §2 mutex counter with the ids in a global array (Z3
4.8.12, 2026-12-03), for 2 to 5 threads, the formula drops from 121, 236,
411 and 661 assignments to 97, 170, 271 and 406, and the time from 0.4, 0.8,
3.6 and 14.5 s to 0.4, 0.7, 1.8 and 10.5 s. On `esbmc-unix{,2}` (20 s each)
no `--partial-order` verdict changes, and the 14 slowest tests it decides
take the same time within noise. An object one spawned thread uses is
private to it too, if its spawner writes it only before the one spawn of
that thread, as an initialiser does, with no halt before the spawn
(`partial_order_private_spawned*`).

Done, item 3: a plain read of one element or field chooses only among the
writes that may touch it, as their footprints name them, and compares only
that part; its from-read constraints cover only those writes too. A write
to another part is an update, which carries the part over. This needs a
whole write first, which the initialiser is (`partial_order_array_rf*`,
`partial_order_struct_rf*`). On a program where T threads each write
`a[k]` and read `a[k+1]` of an 8-element array (Z3 4.8.12, 2026-12-03), for
2 to 6 threads, the formula drops from 117, 247, 459, 777 and 1225
assignments to 97, 175, 291, 457 and 685, and the time from 0.5, 0.5, 0.7,
3.1 and 21.0 s to 0.4, 0.4, 0.4, 0.5 and 0.6 s; the default times out at
120 s from 4 threads. On `esbmc-unix{,2}` (20 s each) no `--partial-order`
verdict changes on the 366 tests it does not reject, and the 291 it decides
take 115.9 s in total against 119.4 s.

Done, item 4, first part: a global pointer may be assigned any value
but a call's result. Symex records what the pointer points to after each
write, a read of it may see all of those targets, and if a write adds one
after a read missed it, symex runs again from the start. A target that is
not null or a shared global stops the run (`partial_order_pointer_copy*`).

Done, item 4, second part: a thread argument may
point to a local of main, or to an element or field of one. Its accesses
are events, named by the local, and a thread's access claims that the local
has not ended yet, as the default does once main's frame is gone
(`partial_order_thread_arg_local*`). A parameter is accepted: the call's
declaration starts its lifetime and the end of its function ends it
(`partial_order_thread_arg_param*`). A local declared again, in a loop or
by a second call, is a new object, as its level-1 instance in symex is:
its events and its liveness are named by that instance, so a thread that
points to an ended instance fails while another is live
(`partial_order_thread_arg_local_loop*`,
`partial_order_thread_arg_param_twice*`). A local of any function or
thread may be passed, and a thread's access after the function returns
fails, as after main's block ends (`partial_order_thread_arg_callee_local*`,
`partial_order_thread_arg_nested_local*`). `--data-races-check` claims races on a
scalar local, but not on the hidden object that marks its lifetime
(`partial_order_race_thread_arg_local*`). It claims them on an array or
struct local too: an access through a pointer names the element its offset
selects, or the field, so two accesses race only if those overlap. A
statement that reads two parts of one is one read event per part, as for a
global (`partial_order_race_thread_arg_local_{array,struct}*`,
`partial_order_race_thread_arg_local_two_parts*`).

Done, item 4, third part: a global pointer may
point to a heap object main allocates. Once a pointer's targets name the
object, its accesses are events and its allocation writes its nondet
contents; symex runs again so that earlier accesses count, and renumbers
heap objects on each pass so the names match. A heap object a spawned
thread allocates, and `free` of a shared one, are still rejected, since
symex runs main first and the operational model's heap state is not an
event (`partial_order_pointer_heap*`, `partial_order_reject_pointer_heap_*`).
A heap object may hold pointers, as a list node does: its pointer fields
are tracked as a global struct's are, and a read before any write to one
keeps its thread's own value set. A call's result stored in a shared
pointer, as `q.tail = fifo_node_init(...)`, may leave another of its
pointer fields unset (`partial_order_{,race_}heap_pointer_field*`,
`partial_order_call_result_pointer_field*`). The two `pthread-divine`
`divinefifo*` `no-data-race` runs (sv-benchmarks `eb5dbd4`, `--64 --unwind
3 --no-unwinding-assertions`, Z3 4.8.12) enter scope; `--partial-order`
runs out of memory on both, and `--context-bound 3` times out at 120 s.

Done, item 4, fourth part: a thread argument may be a pointer. At the spawn,
symex reads its value set: a heap object main allocates becomes an event
object, as a global pointer's does, and any target but null, a global or a
shared local stops the run (`partial_order_thread_arg_heap*`,
`partial_order_reject_thread_arg_heap_*`).
The argument may also be the address of an element or field of a pointer's
target, as `&p[i]` or `&p->f`; symex checks the pointer's targets in the same
way (`partial_order_thread_arg_heap_{element,member}*`,
`partial_order_race_thread_arg_heap_element*`). Of the 19 sv-benchmarks
`eb5dbd4` runs the scope check rejected for this, 8 enter scope; with Z3 all
8 verdicts are right, and the default times out at 60 s on 5. Bitwuzla stops
with "SMT solver failed" on `per-thread-array-init-race`, an equality over
the constant array `calloc` writes.

A thread argument may also be a pointer that holds a local's address, as
`d = &data->dev` where `data` is a parameter that main passed `&data`. The
scope check follows the address back through assignments to local pointers
and through parameters, and shares each local it reaches
(`partial_order_thread_arg_pointer_*`,
`partial_order_race_thread_arg_pointer_local*`,
`partial_order_c11_thread_arg_local`). The 14 `unreach-call` and
`no-data-race` runs of `ldv-races/race-2_*-container_of` enter scope (Z3
4.8.12, `--32 --unwind 3 --no-unwinding-assertions`, the wrapper's options,
60 s): every verdict is right, in 1.8 to 8.7 s, against 0.6 to 29 s for the
default at `--context-bound 3`.

A global pointer may hold a local's address too, as `my_dev = &data->dev`
in `ldv-races/race-3_*-container_of-global`: the scope check follows it back
in the same way, and the pointer's targets name the local's level-1
instance. A function's end now ends its shared locals as well as its
parameters, since one that ends in a return has no DEAD for them, and an
access through a shared pointer claims the local live with the value the
pointer is read at; both were missed before, also for thread arguments
(`partial_order_{,race_}global_pointer_local*`,
`partial_order_global_pointer_thread_local*`,
`partial_order_thread_arg_callee_return_local*`). The 5 `unreach-call` and
`no-data-race` runs of `race-3_*` enter scope (Z3 4.8.12, `--32 --unwind 3
--no-unwinding-assertions`, the wrapper's options): every verdict is right,
in 2.1 to 13.8 s, against 1.0 to 70.7 s for the default at
`--context-bound 3`.

A global pointer or a thread argument may also hold a `__thread` global's
address. Symex names each thread's instance by its level-1 name, as it names
a local's, so the instance is shared as a local is; it lives as long as its
thread, and no liveness is claimed on it, as the default claims none
(`partial_order_{,race_}thread_local_address*`,
`partial_order_thread_arg_thread_local*`). On
`pthread-race-challenges/thread-local-value-race` (sv-benchmarks `eb5dbd4`,
Z3 4.8.12, `--32 --unwind 3 --no-unwinding-assertions`), the one
`Concurrency.set` task that stopped there, `--partial-order` reports the
expected race in 1.3 s; the default at `--context-bound 3` reports
SUCCESSFUL in 37 s, as it does on `partial_order_race_thread_local_address_fail`.

A shared local may hold pointers, as a thread's argument struct points to
main's barrier in `pthread-divine` and `bounded_buffer`: a local whose
pointer is stored in a shared local is shared too, and a struct may hold
glibc's `pthread_cond_t`, a union (`partial_order_{,race_}thread_arg_local_pointer_field*`,
`partial_order_local_glibc_cond*`). The 8 `unreach-call` and `no-data-race`
runs of the 6 `pthread-divine` barrier tasks and `bounded_buffer` enter
scope (Z3 4.13.3, `--32 --unwind 3 --no-unwinding-assertions`, 60 s); each
gets the default's answer: 5 time out in both modes, and on the 3
`*_3t` tasks both report SUCCESSFUL in 0.6 s against an expected race the
bound does not reach.

Done, item 4, fifth part: a heap object that threads share may be freed.
Symex runs main, and so its free, before the threads, so the operational
model's valid bit cannot say when the object is live. Its allocation and
each free write a hidden liveness object as events instead, and the
validity check of an access or a free reads it, so a use or a free after
another thread's free fails (`partial_order_free_heap*`).
A thread that accessed a shared local of main only on one branch crashed
symex, which found no type for the liveness object where the paths merge
(`partial_order_thread_arg_local_branch*`).

Fixed: a read of a shared heap object's contents or liveness happens under
its thread's guard, not only where the pointer names the object, so with no
write before the allocation it forced the reading thread's access after the
allocation and hid violations. Main now writes nondet contents and "not
live" to each such object at its start (`partial_order_pointer_heap_before_alloc*`).

Fixed: with flattened tuples, as Bitwuzla encodes them, an array assignment
made its target share the source's elements, so an element read that the
memory model's constraints placed before the assignment was left free. A
join on `ts[0]->tid` then failed an alignment check on a null `ts[0]`. Such
an assignment is now an equality (`partial_order_join_array_flattened*`).

Fixed: under `--32`, an access of another type to a heap object's bytes
took its offset as a 64-bit value, which the solver encodes at the address
width, and Z3 rejected the formula, as on `thread-join-binomial`
(`partial_order_byte_view_32bit*`, #11730).

Fixed: an access through a pointer to a field of a shared heap struct, such
as `pthread_create`'s store through `&t->tid`, wrote the whole struct, and
raced with another thread's write to `t->data`. It now names the field its
value set's offset selects (`partial_order_race_heap_field_*`, #11730).
It still wrote the whole struct when the struct's pointer was an element of
a local array, as in `pthread_create(&ts[i]->tid, ...)`: the array's value
set holds an unknown target and every element's object, and a write through
a pointer with several targets had no footprint. Unknown targets are now
skipped, as the dereference skips them, and each target gets its own
footprint (`partial_order_race_heap_field_array*`,
`partial_order_heap_field_array_value*`).

Fixed: under `--data-races-check`, an access through a pointer with several
targets that was itself loaded through a pointer, such as `*ps[i]` or
`ts[i]->tid`, claimed `same_object` on the undereferenced load, and the
solver aborted on `per-thread-struct-tid`. The load is now dereferenced
first (`partial_order_race_pointer_loaded*`, #11730).

Fixed: a join on a thread id read through a pointer loaded from a byte
array, as `pthread_join(*ts[0], 0)` with `ts = malloc(1 * sizeof(*ts))`,
failed a dereference check. The JOIN constraint, which comes before the
allocations in the equation, converted the cast from bytes to a pointer
before the allocated object was known, so the cast could name the invalid
object. A symbolic id is now assigned to a hidden symbol at the join
(`partial_order_join_byte_array*`).

Fixed: a thread argument loaded through a pointer, as `ts[0]` with `ts`
malloc'd, had an unknown value set at the spawn, so the struct it points to
was not shared and a race on it was missed. And a field access through such
a pointer into a malloc'd struct, as `ts[i]->tid`, took the whole struct as
its footprint and raced with a write to another field
(`per-thread-struct-tid`). Both now dereference the load first, and the
field's offset is assigned to a hidden symbol at the access, as a join's id
is (`partial_order_race_heap_field_loaded*`).

Done, item 4, sixth part: a heap object that a spawned thread allocates may
be shared, through a global pointer or a thread argument. The operational
model's size of the object is in the allocating thread's state alone, so
the allocation also writes a hidden size object, which main writes nondet at
its start, and a bounds check that symex runs before the allocation reads
it as an event (`partial_order_*_heap_thread*`).

Fixed: a thread read the size of a heap object that main had allocated from
the operational model in main's final state. If main halted at its loop
bound after spawning the thread, that state merged away the allocation and
the bounds check failed, as on `per-thread-struct-tid`. Only the allocating
thread now reads that state; any other reads the hidden size object
(`partial_order_heap_size_halt*`, #11730).

Fixed: a join with a result pointer reads each thread's hidden end value,
and that object had no symbol, so merging two paths that had read it a
different number of times crashed symex. This happened on a symbolic id
joined again under a branch, as in the 4 `race-4_*-thread_local_vars` runs.
The end value is now a hidden object like the others
(`partial_order_join_result_branch*`). On them (Z3 4.8.12, `--32
--unwind 3 --no-unwinding-assertions`, 60 s), `race-4_1`
`unreach-call` is SUCCESSFUL in 3.0 s, where the default times out, and
`race-4_2` `no-data-race` is FAILED in 18.8 s, against 48.5 s; both are the
expected verdicts. `race-4_1` `no-data-race` times out in both modes.

The 14 tasks #11730 lists (`09-regions_03-list2_rc`,
`28-race_reach_8{1..5}`, `sssc12`, the four `per-thread-*`,
`thread-join-binomial`, `singleton` and `singleton_with-uninit-problems`)
were run again on master `5d0ada1c6` (Z3 4.8.12, `--32`, the wrapper's
`no-data-race` options, 2026-12-11). At `--unwind 2` and `--unwind 3
--no-unwinding-assertions` every verdict is right: `list2_rc` is FAILED and
the 13 race-free tasks SUCCESSFUL, in at most 60 s each. With
`--incremental-bmc`, the 11 tasks other than `list2_rc` and the two
`singleton` tasks reach no verdict in 120 s; none reports a race.

Done, item 4, seventh part: a global pointer may be assigned a call's
result. Symex records the pointer's targets at the call's return as at any
other write; a call without a body still stops the run, since its result
points nowhere symex knows (`partial_order_pointer_call*`,
`partial_order_pointer_initialiser*`,
`partial_order_reject_pointer_call_external`).

An extern pointer with no definition is initialised nondet, and its value
set holds an unknown target, which dereference turns into an invalid object.
That stopped the run, and a task preprocessed against glibc's `<stdio.h>`
has three, since its `stdin`, `stdout` and `stderr` conflict with the
operational model's. An assignment's unknown target is now recorded like any other; a
call without a body still stops the run (`partial_order_pointer_unknown*`).
Of the 90 runs of sv-benchmarks `eb5dbd4` rejected for this (Z3 4.8.12, the
wrapper's options, `--unwind 3 --no-unwinding-assertions`, 30 s),
`--partial-order` decides 51, 19 that the default does not, with no
disagreement on the 32 both decide. Its 8 wrong verdicts are violations
behind a loop the bound cuts; the default misses 4 of them and times out on
the other 4.
14 stop at a thread argument that may point to a local and 8 still at a
global pointer, and the 4 `race-4_*-thread_local_vars` runs
crashed symex in `merge_gotos`, which is fixed above.

A global struct may hold pointers, in its own fields or a nested struct's,
but not in an array. Symex tracks each pointer field by its path, as it
tracks a global pointer: a read of the struct, by name or through a
pointer, widens each field's value set to the targets any thread assigns
it, and a write, also through a pointer, adds the field's new targets
(`partial_order_pointer_field*`, `partial_order_race_pointer_field*`). No
task of sv-benchmarks `svcomp27-freeze` enters scope with it alone: of the
48 runs rejected for a struct with pointer fields (Z3 4.13.3, `--unwind 3
--no-unwinding-assertions`, 60 s, with the extern-pointer change above), 33
`pthread-driver-races` runs stop next at an external function's address in
a struct initialiser, 7 at a string literal in a pointer field, and 8 at a
union or an array of pointers.

The address of a function without a body, such as an extern callback in a
driver's struct of operations, is accepted: a call through a pointer skips
such a target in every mode, so it records no event
(`partial_order_function_address_field*`). A sync call's model has a body,
so its address is still rejected. On the 30 `unreach-call` tasks of
`pthread-driver-races` (sv-benchmarks master, Z3 4.8.12, `--32 --unwind 3
--no-unwinding-assertions`, 60 s), 23 now run, all to VERIFICATION
SUCCESSFUL in about 1 s, as the default gives at the same bound; the other 7 (`char_generic_nvram_*`) stop next at
a global pointer assigned other than a global's address.

A global pointer, or a pointer field, may hold a string literal's address,
as a driver's `miscdevice` names itself: the literal is read-only, so it is
a target like a global's address and records no event
(`partial_order_string_field*`, `partial_order_string_pointer*`). The 7
`char_generic_nvram_*` tasks now run (Z3 4.8.12, `--32 --unwind 3
--no-unwinding-assertions`, 60 s). On the 3 `unreach-call` ones each verdict
is right, in 1.5, 1.5 and 21.7 s against 3.8, 3.2 and 2.5 s for the default;
`read_nvram_write_nvram-race` under `--data-races-check-only` reports its
expected race in 41 s, where the default times out.

A global pointer's address may be taken, as `insert(p, &A)` adds to a list
whose head is the global `A`, also in an initialiser. A write through it
records the pointer's new targets, as a write to the pointer by name does
(`partial_order_pointer_address*`, `partial_order_race_pointer_address*`).
`goblint-regression/28-race_reach_94-alloc_region_racing`, the one
`unreach-call` task of sv-benchmarks `eb5dbd4` in the concurrency
directories that stopped there, enters scope (Z3 4.8.12, `--32 --unwind 3
--no-unwinding-assertions`, the wrapper's options): `unreach-call` is FAILED
in 4.8 s, as the default gives in 0.8 s, and `no-data-race` is SUCCESSFUL
in 52 s, where the default at `--context-bound 3` times out at 120 s. Both
are the expected verdicts.

A global array may hold pointers, as elements or in its structs' fields.
All of an array's elements share one name and one value set, as they do in
the value-set analysis: a read of any element may see every target any
thread assigns to any of them, and an initialiser gives each element's
targets (`partial_order_array_of_pointers*`,
`partial_order_race_array_of_pointers*`). Of the 11 `unreach-call` tasks
in 14 `c/pthread*`, `ldv-races`, `goblint-regression` and `weaver`
directories (sv-benchmarks master) that the scope check rejected for such a
global, 5 now run (Z3 4.8.12, `--unwind 3 --no-unwinding-assertions`, 60 s):
the 4 `28-race_reach_8{6,7}` and `workstealqueue_mutex-{1,2}` runs give the
default's verdict, SUCCESSFUL, in at most 8.8 s, and
`elimination_backoff_stack` times out in both modes. Two of the four are
expected FALSE, and both modes miss them: `lists_racing` spawns its threads
after a 256-iteration loop, so no bound here reaches them, and
`workstealqueue_mutex-1` times out in both modes at `--unwind 6` and 12
(90 s). The other 6 stop at a struct that holds an array of mutexes.

A global struct may hold an array of mutexes or condition variables, as it
already could one of each: a lock names the element, also at a symbolic
index, and the array is not data (`partial_order_struct_field_mutex_array*`,
`partial_order_struct_field_cond_array*`,
`partial_order_race_struct_field_mutex_array*`). The 6 tasks above that
stopped at such a struct were not measured with this change.

A global union may hold pointers, in its arms or their structs. Each
pointer field is tracked by its path, as a struct's is; the value set
already gives a pointer in one arm the targets written through an arm that
overlaps it (`partial_order_{,race_}union_pointer*`). The 12
`unreach-call` and `no-data-race` runs of the 6 `ldv-linux-3.14-races`
tasks stopped at a `struct mutex`, whose `spinlock_t` is such a union. They
now enter scope; neither mode reaches a verdict on any of them (Z3
4.8.12, `--unwind 3 --no-unwinding-assertions`, 60 s, 5 GB): each times
out or runs out of memory, as the default at `--context-bound 3` does.

A user function whose name starts as a thread call's does, as
`pthread-protocols/monitor-semaphore`'s `sem_wait_permit`, is an ordinary
call; it was rejected as an unsupported `sem_` call. A user function named
`pthread_*` stays rejected, since symex matches those names by prefix
(`partial_order_{,race_}user_sync_prefix*`,
`partial_order_reject_user_pthread_prefix`). The task enters scope and
times out at 120 s in both modes (Z3 4.8.12, `--32 --unwind 3
--no-unwinding-assertions`, `--data-races-check-only`).

The 362 `unreach-call` and `no-data-race` runs of the 194 `weaver` and
`weaver-mutants` tasks, which the last `Concurrency.set` scan did not
reach, all enter scope (sv-benchmarks `eb5dbd4`, Z3 4.13.3, `--32 --unwind
3 --no-unwinding-assertions`, the wrapper's check flags, 8 s, 2026-12-19).
On `unreach-call`, `--partial-order` decides 112 of 185 (median 1.1 s) and
the default at `--context-bound 3` decides 45 (median 1.7 s), all 45 among
the 112 and with the same verdicts. Its 9 wrong TRUEs are tasks whose
violation the bound cuts off: the default gives the same answer on the 6
`chl-*` ones it decides and, at 60 s, on 2 of the other 3. On `no-data-race`,
with `--data-races-check-only --no-assertions`, it proves 62 of the 176
race-free runs and times out on the rest, including the one racy run.
A local whose address is stored through a pointer, as a callee's `*slot = p`
or libvsync's `q->buf[i] = v` does, is shared too: the analysis that finds
the locals a thread may reach now follows such a store, which may land in a
shared global (`partial_order_{,race_}deref_pointer_store*`). This was the
last scope rejection on a scan of `Concurrency.set` (sv-benchmarks `eb5dbd4`,
Z3 4.8.12, `--unwind 3 --no-unwinding-assertions`, 8 s; 303 `weaver` runs
were not reached):
`libvsync/bounded_mpmc_check_full` now enters scope, and neither mode decides
it (ILP32, 5 GB, 60 s): `--partial-order` runs out of memory in the solver,
and the default at `--context-bound 3` times out.

Done, item 5, first part: `--partial-order --rounds K` replaces the
reads-from choices with round values. Threads take turns in thread-number
order; each event has a round, and its clock follows from that round, its
thread's place and its position, so spawns, joins, atomic sections and locks
keep the SC constraints. Per object, one value leaves each turn of a thread
that writes it, and a read takes its thread's latest earlier write in its
round or the value its turn began with. Only executions that finish within K
rounds count; `--data-races-check` and `--deadlock-check` are rejected
(`partial_order_rounds*`). On the §2 mutex counter (Z3 4.8.12, 2026-12-04),
for 3, 4 and 5 threads, `--rounds 3` takes 0.4 s each against 0.5, 3.1 and
15.5 s without it; the variants without the last join stay FAILED.

Done, item 5, second part: `--infer-rounds` runs the round model with
one round plus one per event that may follow an event of a later thread:
an access that conflicts with a later thread's, a lock or unlock of a mutex
a later thread uses, or a join on a later thread. An execution passes each
event once, so every execution of the unwound program fits, and the verdict
is the SC model's (`partial_order_infer_rounds*`). The bound counts events,
not Iekkë's backward edges per happens-before path, so it is looser: on
the §2 mutex counter (Z3 4.13.3, 2026-12-04) it gives 9, 14 and 19 rounds
for 2 to 4 threads, and takes 0.5, 3.2 and 64.9 s against 0.4, 0.4 and
2.1 s without it.

Item 5 go/no-go measurements (Bitwuzla 0.9.0, 30 s and 5 GB each, 3 jobs on
4 cores, 2026-12-04). On the 405 `unreach-call` tasks of the 12 `c/pthread*`
directories at sv-benchmarks `631007d`, plain `--partial-order` decides 288,
every verdict right (median 8.0 s, 275 of them in `pthread-wmm`); the scope
check rejects 49, 33 for a global pointer assigned other than a global's
address; 20 time out and 48 run out of memory. On those 68, `--rounds 3`,
the bound SV-COMP's `--falsify-context-bound` uses, reports 7 violations
(the `pthread-wmm` `mix006`, `mix008`, `mix014`, `mix018`, `mix023`,
`safe023` and `safe032` tasks, median 1.0 s) and proves 4 tasks safe up to
the bound, all 11 among the 20 timeouts. It misses the violations of
`triangular-longer-2` and `triangular-longest-2`, which need more rounds;
`--rounds 2` misses 9. The default at `--context-bound 3` decides the same
11 (median 2.9 s) and 5 more among the 48 out of memory (`lamport` and four
`pthread-ext` stacks), which the round model still runs out of memory on,
since symex unwinds the threads' loops without a bound. `--infer-rounds`
decides one of the 68 (`mix018`, 27.9 s). `--rounds` with Bitwuzla fails
with "SMT solver failed" on `pthread-deagle/circular_buffer_ok` (equality
over constant arrays); Z3 proves it. So the criterion as stated holds, 11
tasks `--partial-order` times out on are decided within the bound, but none
that the default at that bound does not decide. The maintainer
decided **no-go** on 2026-12-28: `--rounds` and `--infer-rounds` stay as they
are, since the default at the same bound decides the same tasks.

Fixed: the round model compared an array's value at the end of a turn as a
whole, and Bitwuzla answers unknown on such an equality over constant
arrays; it now compares a bounded array element by element, as the reads
do. With Bitwuzla, `--rounds 3` proves `circular_buffer_ok` (64-bit,
`--unwind 8 --no-unwinding-assertions`) in 11 s
(`partial_order_rounds_array_index*`).

Not worth porting, on Iekkë's measurements: thread symmetry (no verdict
change on the 176 tasks where it applies), `--refined-pointer-analysis`
against pointer fan-out (1.9x more clauses), and a write-chain prefix scan
(12x slower). Two are not measured there but cost little to try: cutting a
loop iteration that changes no shared write count and no local the loop
writes, so a wait loop unwinds fully (`--spin-loop-reduction`), and running
the compiled program under UBSan or AddressSanitizer before the wrapper
reports a TRUE, which caught 6 of the 8 deep wrong TRUEs Iekkë had.

Done: `--spin-loop-reduction` drops a loop iteration that writes no
shared global and leaves the loop's locals unchanged, by an assumption at
its end; an iteration that leaves the loop is kept. A loop may call functions
without loops that write only their own locals, such as `__atomic_load_n`, and
read `_Atomic` objects; one with another call, an inner loop or a write
through a pointer is left alone. ESBMC already
replaces a loop with an empty body by an assumption in every mode, so this
covers wait loops whose bodies write locals or check claims. The deadlock
check rejects it (`partial_order_spin_loop*`). The race check takes it: a race
in a dropped iteration is also one in the kept iteration, scheduled later.

Dropped: the sanitizer run before a TRUE has no wrong TRUE to catch. Five
master runs of all 41176 tasks (300 s, `svcomp27-freeze`, 2026-12-08 and
2026-12-09, latest
[48352320930](https://github.com/esbmc/esbmc/actions/runs/48352320930))
have 11 to 18 wrong answers each, all FALSE, and so have the 900 s
ConcurrencySafety runs of master and of #11141 with `--partial-order` on
`unreach-call` ([47919790627](https://github.com/esbmc/esbmc/actions/runs/47919790627),
[47919784505](https://github.com/esbmc/esbmc/actions/runs/47919784505)).
The one wrong TRUE in an earlier run, with `--partial-order` on
`no-data-race`, was #11730's false proof, which is fixed.

## 5. Tests

Every construct a phase adds gets a `VERIFICATION FAILED` /
`VERIFICATION SUCCESSFUL` pair under `regression/esbmc-unix/partial_order_*`,
and the same program run without `--partial-order` must give the same
verdict. The three `github_10296_*` programs are the first pairs. A Catch2 test
under `unit/goto-symex/` checks the constraints the memory-model pass emits for
a hand-built two-thread equation.

A change to how values flow (phase 5 items 2 to 5) is validated on
`unreach-call`, with a reachable violation among its tests: a race verdict
depends on which events happen, not on what they read, so a `no-data-race`
sweep cannot see a value bug. Iekkë's `--array-rf` passed an A/B on 76 such
tasks while proving a reachable violation away. An ablation checks that its
flag reached the run by the formula size, not by the verdict: Iekkë's
partial-order reduction is on by default with `--rounds`, which voided every
earlier ablation that only omitted `--por`.

## 6. Risks

- **Pointers and arrays.** A shared dereference expands to one event per
  object the pointer may reach, and a whole-array write multiplies them.
  Value-set precision decides whether phase 1 is affordable; CBMC has the same
  weakness. Phase 5 items 3 and 4 are Iekkë's answers on CBMC.
- **Loops.** Loops in threads grow the event count, and the reads-from choices
  grow quadratically with it.
- **Operational model.** The pthread model reads scheduler state such as
  `__ESBMC_num_threads_running`. Parts of it may need a `--partial-order`
  variant rather than a port (`docs/agents/cpp-standard.md` applies).
- **Symex guards.** The Θ(N²) symex guard cost still applies, now to one larger
  equation.

## 7. What this plan does not establish

- That the encoding beats the default exploration on any input. Phase 0 exists
  to measure that, and may end the plan.
- Weak memory models. TSO and PSO would add 2–3 weeks; the SV-COMP
  `pthread-wmm` tasks are already instrumented and do not need them.
- Effort figures beyond estimates; none has been checked against a prototype.
- That Iekkë's measurements (§8) carry over. They were taken on CBMC's SAT
  encoding; phase 5 measures each one on ESBMC before building it.

## 8. Iekkë

Sources: Di Biase, Fischer, La Torre, Schrammel and Parlato, *Iekkë: A
Bounded-Round Partial-Order Encoding Verification Tool for Concurrent C
Programs*, SPLASH Companion '26, pp. 150–155
([doi:10.1145/3837729.3840491](https://doi.org/10.1145/3837729.3840491));
the [repository](https://github.com/pac-lab00/Iekke) at `49edd4e4`
(2026-11-26), whose design notes are `src/goto-symex/lazy_po.md`,
`por_soundness.md` and `evaluation.md`; and the SV-COMP 2027 result files.

**The paper.** Iekkë keeps CBMC's parsing, unwinding, SSA and traces and
replaces only the concurrency constraints. Threads run round-robin for k
rounds; a chain variable per write and round carries each object's latest
value, and a read is a k-way choice over the chain, so every constraint class
is linear in k and in the shared events (its Table 1). It won bronze in the
Concurrency category of SV-COMP 2026 with 2689 correct answers of 3124, 44
spurious bugs, mostly from CBMC's points-to analysis, and 22 missed ones,
mostly from the fixed k = 3.

**Version 2.0, which entered SV-COMP 2027, is a portfolio.** The wrapper
deepens (unwind, rounds) from (2, 2) and reports FALSE only from that bounded
search. A TRUE needs a proof run: CBMC's partial order without rounds, or the
rounds at the `--infer-rounds` bound, with `--unwinding-assertions` at unwind 2
to 1024 and the shared pointers' value sets converged; for `no-data-race` the
static check of phase 5 comes first. Commit `daafdc82` attributes this rule to
the SV-COMP 2027 chairs. The 2027 rules page did not state it on 2026-12-01;
it requires a confirmed correctness witness for a TRUE in Concurrency
`unreach-call` and `no-overflow`. The partial-order proof runs needed one
change ESBMC already has: a race needs the two accesses to be adjacent
(phase 2), since requiring only that both happen reported lock-protected
pairs (commit `6f6bfbce`).

**SV-COMP 2027, C.Concurrency** (3152 tasks, 900 s; scores from the results
page, counts from the XML):

| tool | score | correct true | correct false | wrong | timeouts |
|---|---|---|---|---|---|
| Theta (gold) | 3368 | 1507 | 665 | 0 | |
| Iekkë (silver) | 3363 | 1507 | 771 | 7 | 6 |
| Deagle (bronze) | 3253 | 1491 | 695 | 2 | |
| ESBMC (8th) | 1942 | 681 | 585 | 4 | 1777 |

| property | Iekkë | ESBMC |
|---|---|---|
| `no-data-race` (1227) | 1784 | 461 |
| `no-overflow` (753) | 885 | 618 |
| `unreach-call` (789) | 732 | 619 |
| `valid-memsafety` (383) | 272 | 185 |

ESBMC ran `-s kinduction`, whose concurrency path does not use
`--partial-order`. Iekkë answers 1019 tasks correctly that ESBMC does not:
386 in `pthread-wmm`, 202 in `weaver`, 88 in `pthread`, 76 in
`goblint-regression`. ESBMC times out on 958 of them, and 1601 of its 1777
timeouts are on expected-true tasks. The gap is proofs, and `no-data-race`
most of all. ESBMC also lost 46 `no-data-race` FALSE answers whose witnesses
were not confirmed. That points phase 4's wrapper decision at these 1019
tasks, and phase 5 at items 1 and 2 before the bounded-round mode.
