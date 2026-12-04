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

The number of interleavings grows combinatorially with the number of threads
and operations — for *n* threads performing *k₁, …, kₙ* operations it is the
multinomial coefficient `(k₁ + … + kₙ)! / (k₁! ⋯ kₙ!)` — so ESBMC controls the
explosion in complementary ways: bounding context switches [2], partial-order
reduction [3], state hashing, and sleep sets.

At the end of a run ESBMC reports how the exploration spent its schedules and
what each reduction pruned, so a reduction's contribution can be measured
without re-running with each knob toggled:

```
Schedules explored: 940 (pruned by MPOR: 296, by state hashing: 0)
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

Shared state is keyed by object. Every **address-taken local** is keyed as a
global is, alongside static and heap-typed objects. Keying only the latter two
meant a mutex or a datum in `main`'s frame, handed to a worker through a pointer,
had no key in either thread, so MPOR pruned the only schedule reaching the bug —
and a write to such a local was not a context-switch point either, so `--no-por`
missed it too. `std::mutex` and `std::condition_variable` locals hit the same
case ([#7826](https://github.com/esbmc/esbmc/pull/7826)).

## State hashing

```sh
esbmc file.c --state-hashing
```

State hashing records a fingerprint of each explored state and skips
re-exploring states already seen, pruning duplicate work across interleavings.
The fingerprint includes which thread is active, so two states that differ only
in the scheduled thread are explored separately rather than conflated.
`--state-hashing` cannot be combined with `--schedule`, which encodes every
interleaving in one formula; ESBMC stops with an error instead
([#10989](https://github.com/esbmc/esbmc/pull/10989)).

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
`--no-por` and no context bound; it is ignored under `--schedule`,
`--direct-interleavings`, `--interactive-ileaves` and
`--data-races-check-only`.

## Partial-order encoding (prototype)

```sh
esbmc file.c --partial-order
```

`--partial-order` is a prototype, off by default, that explores no schedules.
Symbolic execution runs `main` and then each spawned thread once, to completion,
and records each access to a shared global as an event. Constraints added to the
formula give every event a clock, keep each thread's program order, order the
writes to each object and let each read choose the write it reads from, under
sequential consistency, so the solver chooses the interleaving
([#10996](https://github.com/esbmc/esbmc/pull/10996),
[#11000](https://github.com/esbmc/esbmc/pull/11000)). It sets no context bound,
but loops and recursion are still unwound, so a `VERIFICATION SUCCESSFUL` is
relative to the unwinding bound as in any BMC run. Despite the name, it is
separate from the partial-order *reduction* above.

A scope check runs first and stops with `--partial-order does not support …
yet, at <location>` at the first construct it does not handle. Shared globals
must be scalars, arrays or structs of them, or pointers whose every assigned
value is a global's address or null. Barriers, thread-specific data and
`sem_getvalue`, among others, are rejected. Under `--deadlock-check` the check
also rejects, among others, assumptions, `pthread_exit`, `pthread_once`,
trylocks, read/write locks, semaphores, condition waits and the C11
`<threads.h>` calls.

`--data-races-check` claims races between events, on scalars and on the
elements and fields of arrays and structs; `--data-races-check-only` runs as
`--data-races-check`. `--partial-order` runs as a single BMC run or under
`--incremental-bmc` or `--falsification`
([#11125](https://github.com/esbmc/esbmc/pull/11125)), and is rejected with
`--schedule`, `--incremental-context-bound`, `--state-hashing`,
`--k-induction`, `--termination`, `--lock-order-check`, `--atomicity-check`,
`--ltl`, `--interval-symex-assert`, `--k-induction-parallel`,
`--interactive-ileaves` and `--falsify-context-bound`. Because `--sv-comp` sets
`--falsify-context-bound` for a program that starts a thread, `--sv-comp
--partial-order` on such a program stops with that error unless
`--multi-property` or `--falsify-context-bound 0` is also given. Counterexample
steps are listed in the
order of the solver's clocks
([#11065](https://github.com/esbmc/esbmc/pull/11065)):

```
$ esbmc main.c --partial-order --data-races-check
...
  FAILED       [reader.data-race.1]                     line   6  R/W data race on c:@g
...
VERIFICATION FAILED
```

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
threads `pthread_create` starts in `main`'s own body, and answers unknown for
an entry function other than `main`.

Race instrumentation keeps a **callee outside** the atomic block guarding its
caller's own accesses. A call whose result is stored in shared memory
(`results[i] = f()`), or one made through a global function pointer, used to run
under that lock, so races inside the callee were never reported and racy
programs verified `SUCCESSFUL`
([#7768](https://github.com/esbmc/esbmc/issues/7768)). The result is now stored
through a thread-local after the call.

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
| Mutexes | `PTHREAD_MUTEX_NORMAL`, `PTHREAD_MUTEX_RECURSIVE` and `PTHREAD_MUTEX_ERRORCHECK`, selected through `pthread_mutexattr_settype`. A recursive re-lock by the owner is not a deadlock; an error-checking one returns `EDEADLK` |
| Read/write locks | `pthread_rwlock_rdlock` / `wrlock` participate in the wait graph, so a genuine rwlock deadlock is reported |
| Barriers | `pthread_barrier_init` / `wait` / `destroy`, with waiter accounting |
| Spinlocks | `pthread_spin_lock` / `trylock` / `unlock` |
| Condition variables, semaphores | `pthread_cond_*`, `sem_*`. `sem_trywait` fails with `EAGAIN` instead of blocking, and `sem_timedwait` may fail with `ETIMEDOUT`; the timeout value is not modelled. `sem_getvalue` stores the count, or 0 while threads wait ([#11306](https://github.com/esbmc/esbmc/pull/11306)) |
| Thread-specific data | `pthread_key_create`, `pthread_getspecific` and `pthread_setspecific` keep one value per thread and key. `pthread_exit` runs the cleanup handlers before the key destructors, and the destructors run before `pthread_join` returns, interleaved with other threads |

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
bound, and the no-race answer of `--static-race-check` assumes no out-of-bounds
access.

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
