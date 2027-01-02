---
title: Concurrency and Context-Bounded Model Checking
weight: 25
---

The "CB" in ESBMC stands for **context-bounded**: when verifying multi-threaded
programs, ESBMC explores thread interleavings up to a bounded number of context
switches [1]. This page explains how concurrent programs are modelled and which
properties are checked.

## Interleavings as symbolic schedules

ESBMC models a concurrent program (POSIX threads, and the language frontends
that lower onto them) as a set of threads whose instructions interleave.
Verification explores the reachable **schedules** — orderings of the threads'
visible operations — and for each schedule it builds the usual
[SSA / SMT encoding](/docs/theory/smt-formula-generation) and checks every
safety property. A property is violated if *some* interleaving reaches a bad
state.

A context switch can happen only between GOTO instructions, so each instruction
runs as one step. A C statement such as `x = x + 1` on a shared `x` is one
assignment that reads and writes `x`, and no other thread can run between the
read and the write. Two threads that each run `x = x + 1` on `x = 0` and are
joined before `assert(x == 2)` give `VERIFICATION SUCCESSFUL` by default, with
or without `--no-por`. The lost update is reported by `--atomicity-check`
(`atomicity violation on assignment to c:@x`) and by
[`--partial-order`](#partial-order-encoding), which treats the read and the
write as separate events.

The number of interleavings grows combinatorially with the number of threads
and operations — for *n* threads performing *k₁, …, kₙ* operations it is the
multinomial coefficient `(k₁ + … + kₙ)! / (k₁! ⋯ kₙ!)` — so ESBMC controls the
explosion in complementary ways: bounding context switches [2], partial-order
reduction [3], state hashing, and sleep sets.

At the end of a run ESBMC reports how many schedules the exploration visited
and what each reduction pruned, so a reduction's contribution can be measured
without re-running with each option toggled. For the two-thread lost-update
program above:

```
Schedule reduction: peak_threads 3, schedules_explored 174, pruned_by_mpor 141, pruned_by_hash 0, pruned_by_sleep 0, pruned_by_cs_bound 0
```

The line is omitted for sequential programs, which never have a schedule to
choose.

## Bounding the context switches

```sh
esbmc file.c --context-bound K
```

A *context switch* is a point where execution passes from one thread to another.
`--context-bound K` limits each thread to at most *K* switches, restricting the
search to schedules with few preemptions. This is the context-bounding idea [2]:
in practice, many concurrency bugs manifest within a small number of context
switches, so a small bound finds them cheaply while keeping the formula
tractable. The default is unbounded (`-1`). Leaving a thread that has already
ended does not count against the bound.

### Iterative deepening on the bound

```sh
esbmc file.c --incremental-context-bound
```

Unbounded exploration is a depth-first search: it runs one schedule to full
depth before backtracking, so a bug needing only a few context switches can sit
far away in search order. `--incremental-context-bound` re-explores with the
bound raised by one each round, visiting schedules in order of switch count —
the shallow bug is found first, without you having to guess `K`.

A violation at any bound is genuine, so the search stops there. Success is only
reported once a round completes without the bound having cut an available
switch, so a clean result is not relative to a bound the way a plain
`--context-bound K` result is. `--max-context-bound N` caps how far the
deepening goes (default 20).

Both flags are opt-in; the default search order is unchanged. Because the
deepening owns the outer verification loop, it is rejected with an error
alongside the unwinding strategies that drive an outer loop of their own —
`--termination`, `--incremental-bmc`, `--falsification`, `--k-induction`,
`--k-induction-parallel` and `--loop-invariant`, and alongside the
transition-system strategies `--ts-check`, `--ts-bmc` and `--ts-pdr`.

## Partial-order reduction

Many interleavings differ only in the order of operations that do not interact
(for example, two threads touching disjoint memory) and therefore lead to
equivalent states. **Partial-order reduction (POR)** [3] prunes such redundant
schedules, exploring one representative per equivalence class. POR is on by
default; disable it with `--no-por` (for example, to cross-check that the
reduction is not hiding a schedule).

`--context-bound K` turns POR off. The schedule that POR keeps can need more
context switches than an equivalent one it prunes, so with both on, a violation
that fits the bound could be missed
([#14415](https://github.com/esbmc/esbmc/issues/14415)).
`--incremental-context-bound` and `--falsify-context-bound` keep POR, as they
claim no proof from a round that the bound cut; they may find such a violation
only at a higher bound.

Shared state is keyed by object. Every **address-taken local** is keyed as a
global is, alongside static and heap-typed objects. Keying only the latter two
meant a mutex or a datum in `main`'s frame, handed to a worker through a pointer,
had no key in either thread, so MPOR pruned the only schedule reaching the bug —
and a write to such a local was not a context-switch point either, so `--no-por`
missed it too. `std::mutex` and `std::condition_variable` locals hit the same
case ([#7826](https://github.com/esbmc/esbmc/pull/7826)).

## Skipping switches on read-only globals

```sh
esbmc file.c --cswitch-skip-readonly-globals
```

A read of a global is a point where the search lets another thread run. When
no thread writes that global, switching there shows nothing new: every thread
reads the same value. `--cswitch-skip-readonly-globals` (off by default)
collects before the search the globals that some instruction may write, and
does not stop at a read of any other. A write is never skipped. When collecting:

- a write in the entry function before it can start its first thread does not
  count, as no other thread exists yet;
- a write through a pointer counts for every global whose address is taken,
  `const` objects aside;
- a local whose address is taken always counts as written.

`--sv-comp` turns the option on for a program that can start a thread, unless
`--termination` is set.

For example, take two threads that each run `worker`, joined by `main` before
`assert(count <= 2)`:

```c
int limit = 2; /* read by the threads, written by none */
int count = 0;

void *worker(void *arg)
{
  int l = limit;
  if (count < l)
    count++;
  return 0;
}
```

The `Schedule reduction` line goes from `schedules_explored 538` to
`schedules_explored 417` with the option, and the verdict stays the same. If
`main` sets `limit` before it creates the threads, the numbers are the same.
If a worker writes `limit`, the option changes nothing: the search explores the
same number of schedules with it as without it.

## State hashing

```sh
esbmc file.c --state-hashing
```

State hashing records a fingerprint of each explored state and skips
re-exploring states already seen, pruning duplicate work across interleavings.
The fingerprint includes which thread is active, so two states that differ only
in the scheduled thread are explored separately rather than conflated. It also
includes the assumptions made and the guard of each path a thread can continue
on, so a state that no execution reaches does not prune one that some execution
does, and it keeps the locals of threads that run the same function apart
([#14416](https://github.com/esbmc/esbmc/issues/14416)).

By default ESBMC stops at the first interleaving that violates a property; pass
`--all-runs` to keep checking the remaining interleavings even after a bug is
found.

## Sleep sets

```sh
esbmc file.c --sleep-sets --no-por
```

`--sleep-sets` (experimental, off by default) adds a classic sleep-set
reduction on top of the DFS: once a thread's subtree at a decision node is
exhausted, the thread is skipped at sibling nodes until something dependent on
it has run. It only fires where the search is exhaustive, so pair it with
`--no-por` and no context bound; it is ignored under
`--direct-interleavings`, `--interactive-ileaves` and
`--data-races-check-only`.

## Partial-order encoding (prototype) {#partial-order-encoding}

```sh
esbmc file.c --partial-order
```

`--partial-order` is a prototype, off by default, that explores no schedules.
Symbolic execution runs `main` and then each spawned thread once, to completion,
and records each access to a shared object as an event. Constraints added to the
formula give every event a clock, keep each thread's program order, order the
writes to each object and let each read choose the write it reads from, under
sequential consistency, so the solver chooses the interleaving
([#10996](https://github.com/esbmc/esbmc/pull/10996),
[#11000](https://github.com/esbmc/esbmc/pull/11000)). A read and a write in one
statement are separate events, so another thread's write can fall between
them. It sets no context bound, but loops and recursion are still unwound, so a
`VERIFICATION SUCCESSFUL` is relative to the unwinding bound as in any BMC run.
An assumption that fails halts only the thread that runs it. Despite the name,
the encoding is separate from the partial-order *reduction* above.

The shared objects are globals that are scalars or pointers, or arrays, structs
or unions of them; heap objects that threads share; and locals whose address
reaches another thread, through a thread argument, a global pointer or a store
through a pointer. A scope check runs first and stops with
`--partial-order does not support … yet, at <location>` at the first construct
it does not handle; symbolic execution stops with the same message for the
pointer and thread-argument cases it cannot resolve. The check accepts the
modelled mutexes (normal, recursive and error-checking), spinlocks, read/write
locks, condition variables, semaphores, barriers, thread-specific data,
cancellation and cleanup handlers, and calls through function pointers to user
functions or to functions without a body. It rejects thread API calls outside
the modelled set, taking the address of a function of the operational model,
reads of the scheduler's thread counters, and a few order-dependent uses such
as `pthread_key_create` outside `main`
(`src/goto-programs/partial_order_scope.cpp`). Under `--deadlock-check` it also
rejects `pthread_once`, semaphores, `pthread_barrier_wait`,
`pthread_cond_timedwait`, `mtx_timedlock`, `cnd_wait` and `cnd_timedwait`;
assumptions, read/write locks, trylocks and `pthread_exit` are accepted
([#11554](https://github.com/esbmc/esbmc/pull/11554),
[#12210](https://github.com/esbmc/esbmc/pull/12210)).

`--data-races-check` claims races between events, on scalars and on the
elements and fields of arrays and structs, including those of locals that
threads point to ([#11639](https://github.com/esbmc/esbmc/pull/11639));
`--data-races-check-only` runs as `--data-races-check`. `--atomicity-check`,
`--lock-order-check` and `--memory-leak-check` are accepted
([#11579](https://github.com/esbmc/esbmc/pull/11579),
[#11598](https://github.com/esbmc/esbmc/pull/11598),
[#11602](https://github.com/esbmc/esbmc/pull/11602)); the leak check cannot be
combined with `--no-reachable-memory-leak` or `--deadlock-check`.

`--partial-order` runs as a single BMC run or under `--incremental-bmc`,
`--falsification` ([#11125](https://github.com/esbmc/esbmc/pull/11125)),
`--k-induction` or `--k-induction-parallel`
([#11606](https://github.com/esbmc/esbmc/pull/11606),
[#11610](https://github.com/esbmc/esbmc/pull/11610)). As in the default mode,
a thread creation disables the inductive step, so k-induction proves a
concurrent program only through the forward condition. It is rejected with
`--incremental-context-bound`, `--state-hashing`,
`--termination`, `--ltl`, `--interactive-ileaves`, `--interval-symex-assert`,
`--slice-assumes` and `--falsify-context-bound`
(`src/esbmc/parseoptions/driver.cpp`, `bmc_strategy.cpp`). Because `--sv-comp` sets
`--falsify-context-bound` for a program that starts a thread, `--sv-comp
--partial-order` on such a program stops with that error unless
`--multi-property` or `--falsify-context-bound 0` is also given. Counterexample
steps are listed in the order of the solver's clocks
([#11065](https://github.com/esbmc/esbmc/pull/11065)):

```
$ esbmc main.c --partial-order --data-races-check
...
  FAILED       [reader.data-race.1]                     line   6  R/W data race on c:@g
...
VERIFICATION FAILED
```

### Bounded rounds {#rounds}

`--rounds K` replaces the sequentially consistent ordering with a round model
([#11441](https://github.com/esbmc/esbmc/pull/11441)). The threads take turns
in thread-number order (`main` first; a spawned thread comes after the thread
that spawned it), and a round is one turn of every thread; in its turn a thread runs any
number of its events. An event's clock follows from its round, its thread's
place in the turn order and its position, and a read takes the latest earlier
write of its own thread in the same round, or else the value the object had
when the turn began. The solver does not choose a write for each read, as plain `--partial-order` does, so the
formula grows linearly with *K* and the number of events
(`src/goto-symex/equation/memory_model_rounds.h`).

Executions that need more than *K* rounds are not in the formula, so `--rounds`
is an under-approximation: `VERIFICATION FAILED` comes from a real execution,
while `VERIFICATION SUCCESSFUL` covers only executions within *K* rounds.

`--infer-rounds` runs the same model with a bound every execution of the
unwound program fits in, and prints it as `--infer-rounds: N rounds`
([#11461](https://github.com/esbmc/esbmc/pull/11461)). An execution needs a
new round only where an event must follow an event of a thread later in the
turn order: an access, lock or unlock that conflicts with a later thread's
event on the same object, or a join of a later thread. ESBMC counts the events
that may do so, and the bound is one more than that count, so its verdicts
match plain `--partial-order`. The bound counts events rather than paths and can
be large: for the two-thread lost-update program above, `--rounds 2` gives
`VERIFICATION SUCCESSFUL`, `--rounds 3` gives `VERIFICATION FAILED`, and
`--infer-rounds` takes 7 rounds.

### Spin-loop reduction {#spin-loop-reduction}

`--spin-loop-reduction` targets wait loops such as
`while (ready == 0) seen = ready;`
([#11451](https://github.com/esbmc/esbmc/pull/11451)). For a loop whose body is
straight-line code (branches that stay inside the loop are allowed) and assigns
only scalar locals that no pointer reaches and shared scalar globals, ESBMC
ends each iteration that writes no shared global and leaves the loop's locals
as they were with an assumption that the iteration does not happen. The next
iteration would start from the same state, so the dropped iteration loses no
reachable state, and the loop needs no unwinding beyond its productive
iterations. An iteration that leaves the loop is kept. The body may call
functions that have no loop and write only their own locals, such as
`__atomic_load_n` and wrappers of it, and read `_Atomic` objects. Loops with
other calls, inner loops, writes through pointers, or a jump into the middle of
the body are left unchanged (`src/goto-programs/spin_loop_reduction.h`). ESBMC prints
`--spin-loop-reduction replaced N loops`.

Because a failed assumption halts its thread under `--partial-order`, a thread
that would wait forever halts instead. The reduction therefore cannot show
that a thread never gets past a wait, and the deadlock check, which would miss
the wait itself, rejects it. The race check accepts it: a dropped iteration
reads what the kept one would read if it ran that much later, so it has the same
races.

`--rounds`, `--infer-rounds` and `--spin-loop-reduction` each stop with an error
without `--partial-order` or with `--deadlock-check`. The first two also reject
`--data-races-check` and `--data-races-check-only`. The
[usage guide](/docs/usage#partial-order-encoding-options) lists the options
with a worked example.

## Atomic blocks

The modeling primitives `__ESBMC_atomic_begin()` / `__ESBMC_atomic_end()` mark a
region that executes without interruption from other threads, suppressing
context switches inside it (see
[Modeling with Non-determinism](/docs/theory/non-determinism)).

## Concurrency properties

Beyond the usual assertions and memory-safety checks (which apply per
interleaving), ESBMC offers concurrency-specific checks:

| Check | Flag |
|---|---|
| Data races (unsynchronised conflicting accesses to shared state) | `--data-races-check` |
| Deadlock (global and local, over mutexes, read/write locks, barriers and spinlocks) | `--deadlock-check` |
| Lock-acquisition ordering | `--lock-order-check` |
| Atomicity at visible assignments | `--atomicity-check` |

`--data-races-check-only` narrows the run to race checks to reduce overhead.

`--static-race-check` decides data-race freedom on the GOTO program before any
unwinding, prints the answer and exits without verifying anything else
([#11325](https://github.com/esbmc/esbmc/pull/11325)). It prints `Static race
check: no data race` (exit status 0) only when it can show that every pair of
conflicting accesses is ordered by thread creation and join in `main`, guarded
by a common mutex named by a constant address, or inside atomic sections on
both sides. Otherwise it prints `Static race check: unknown, <reason>` (exit
status 2); unknown does not mean a race exists. The no-race answer covers only
executions free of out-of-bounds accesses. The check handles C programs whose
threads `pthread_create` starts in `main` or in functions `main` calls, not in
another thread, and answers unknown for an entry function other than `main`.

Race instrumentation keeps a **callee outside** the atomic block guarding its
caller's own accesses. A call whose result is stored in shared memory
(`results[i] = f()`), or one made through a global function pointer, used to run
under that lock, so races inside the callee were never reported and racy
programs verified `SUCCESSFUL`
([#7768](https://github.com/esbmc/esbmc/issues/7768)). The result is now stored
through a thread-local after the call.

Every access a statement makes is checked: in `d[2] = d[0]`, both the write of
`d[2]` and the read of `d[0]`. An access behind `?:`, `&&` or `||` is checked
only when its condition holds, unless that condition can change without a
reported race, as an `_Atomic` one can
([#13837](https://github.com/esbmc/esbmc/pull/13837)). An access through a
cast or an offset, such as `*(char *)&x`, counts as an access to `x`, and a
thread-local object is checked once its address has escaped to another thread
([#13835](https://github.com/esbmc/esbmc/pull/13835)).

The memory that library calls access is checked too. `memcpy`, `memmove`,
`memset`, `memcmp` and string functions such as `strlen` and `strcpy` check
every byte they access. The others check less, so a race on the remaining bytes
is missed: `fwrite` checks the first and the last byte of its buffer, and
`memchr`, `puts` and the strings of the `printf` family only the first byte. A
`%s` with a precision is not checked
([#13948](https://github.com/esbmc/esbmc/pull/13948)).

A write inside an atomic block is still visible to the race check, so
`--data-races-check` reports a plain read of the same object in another thread.
An access to an `_Atomic` object, including an `_Atomic` member or array
element, is not a race, but a plain access to memory it overlaps still is, and
an `_Atomic` pointer does not exempt the object it points to.

## Modelled synchronisation primitives

The checks above reason over ESBMC's operational model of the threading API
rather than the host implementation. On the POSIX side that model covers:

| Primitive | Notes |
|---|---|
| Mutexes | `PTHREAD_MUTEX_NORMAL`, `PTHREAD_MUTEX_RECURSIVE` and `PTHREAD_MUTEX_ERRORCHECK`, selected through `pthread_mutexattr_settype`. A recursive re-lock by the owner is not a deadlock; an error-checking one returns `EDEADLK`. Unlocking a recursive mutex the caller does not hold returns `EPERM` and releases nothing ([#12746](https://github.com/esbmc/esbmc/pull/12746)). `pthread_mutex_timedlock` takes a free lock at once; on a held lock it either fails with `ETIMEDOUT` or waits and takes it, chosen nondeterministically, so the timeout value is not modelled |
| Read/write locks | `pthread_rwlock_rdlock` / `wrlock` participate in the wait graph, so a genuine rwlock deadlock is reported. The timed variants behave like `pthread_mutex_timedlock` ([#12738](https://github.com/esbmc/esbmc/pull/12738)) |
| Barriers | `pthread_barrier_init` / `wait` / `destroy`, with waiter accounting |
| Spinlocks | `pthread_spin_lock` / `trylock` / `unlock` |
| Condition variables, semaphores | `pthread_cond_*`, `sem_*`. `sem_trywait` fails with `EAGAIN` instead of blocking, and `sem_timedwait` may fail with `ETIMEDOUT`; the timeout value is not modelled. `sem_getvalue` stores the count, or 0 while threads wait ([#11306](https://github.com/esbmc/esbmc/pull/11306)) |
| Thread-specific data | `pthread_key_create`, `pthread_getspecific` and `pthread_setspecific` keep one value per thread and key. `pthread_exit` runs the cleanup handlers before the key destructors, and the destructors run before `pthread_join` returns, interleaved with other threads. `pthread_key_delete` (and `tss_delete`) removes the key's destructor ([#12738](https://github.com/esbmc/esbmc/pull/12738)) |

Every mutex, spinlock and read/write lock release, every read/write lock
acquire, and a thread that starts waiting at a barrier is a context switch
point, so another thread can run between the operation and the caller's next
access. A deadlock on a barrier or spinlock, as on a mutex, a read/write lock
or a condition variable, is asserted only under `--deadlock-check`; without it,
a schedule in which every thread is blocked is discarded rather than reported.

C11 `<threads.h>` (`thrd_*`, `mtx_*`, `cnd_*`, `tss_*`) is lowered onto the same
model, as are C++'s `<thread>`, `<mutex>`, `<shared_mutex>` and
`<condition_variable>`. Python lowers `threading.Thread` and `threading.Lock`
only, and its `Lock` is invisible to `--deadlock-check` — see
[Python Limitations](/docs/python/limitations#concurrency).

## Soundness note

The bounds above are search-space reductions, not approximations of the
semantics within the explored schedules: a counterexample ESBMC reports is a
real interleaving. A clean result, however, is relative to the chosen context
bound — increasing `--context-bound` (or removing it) explores deeper schedules
at higher cost. A clean `--partial-order` result is relative to the unwinding
bound, a clean `--rounds K` result covers only executions within *K* rounds,
and the no-race answer of `--static-race-check` assumes no out-of-bounds
access. `--interval-analysis` analyses each thread as if it ran alone, so ESBMC
ignores it on a program that may create a thread (see
[Interval Analysis](/docs/theory/interval-analysis#limitations)).

## References

[1] Lucas C. Cordeiro, Bernd Fischer: *Verifying multi-threaded software using
SMT-based context-bounded model checking.* ICSE 2011: 331–340.
[doi:10.1145/1985793.1985839](https://doi.org/10.1145/1985793.1985839)

[2] Shaz Qadeer, Jakob Rehof: *Context-Bounded Model Checking of Concurrent
Software.* TACAS 2005, LNCS 3440: 93–107.
[doi:10.1007/978-3-540-31980-1_7](https://doi.org/10.1007/978-3-540-31980-1_7)

[3] Cormac Flanagan, Patrice Godefroid: *Dynamic partial-order reduction for
model checking software.* POPL 2005: 110–121.
[doi:10.1145/1040305.1040315](https://doi.org/10.1145/1040305.1040315)
