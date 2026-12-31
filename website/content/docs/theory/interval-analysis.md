---
title: Interval Analysis
weight: 30
---

Interval analysis is an [abstract interpretation](https://en.wikipedia.org/wiki/Abstract_interpretation)
ESBMC can run *before* SMT solving [1]. It infers a conservative range for each
integer and floating-point variable at each program point and injects those
ranges back into the program as assumptions, shrinking the state space the
solver has to explore.

## How it works

```sh
esbmc file.c --interval-analysis
```

The analysis computes, for every variable, an interval `[lo, hi]` that
over-approximates the set of values the variable can hold at a given location.
For a single-threaded program the inferred bounds are sound: the real value lies
within the interval, though the interval may be wider than necessary. The
analysis does not model other threads, so ESBMC skips it on programs that may
create one (see [Limitations](#limitations)).

ESBMC then adds the discovered facts to the program as `__ESBMC_assume`
constraints. Within the limits listed under [Limitations](#limitations), these
assumptions cannot remove real behaviours (they only restate what the abstract
domain already proved), but they give the SMT backend tighter
bounds up front — often pruning infeasible paths and resolving some properties
without a full bit-precise search. Interval analysis composes with the
[verification algorithms](/docs/theory/verification-algorithms): the assumptions
it injects are present in the BMC, falsification, incremental-BMC, and
k-induction encodings alike, and tighter ranges can in particular help
k-induction's inductive step converge.

## Tuning the domain

The base analysis covers linear behaviour; several flags extend or instrument
it:

- `--interval-analysis-arithmetic`: track ranges through arithmetic operations
- `--interval-analysis-bitwise`: reason about bitwise operations
- `--interval-analysis-modular`: modular arithmetic for integer variables
- `--interval-analysis-wrapped`: use wrapped (modular) interval domains
- `--interval-analysis-simplify`: simplify assertions using the inferred
  intervals
- `--interval-analysis-extrapolate` / `--interval-analysis-narrowing`: widening
  and narrowing to make fixpoint computation over loops terminate and then
  recover precision; `--interval-analysis-extrapolate-limit N` (default 3) sets
  how many times a loop head may change before it is widened, and
  `--interval-analysis-extrapolate-return-limit N` (default 10000) does the same
  for the point where a call returns. Without
  `--interval-analysis-extrapolate` nothing is widened, so with
  `--interval-analysis-arithmetic` the analysis may not terminate
- `--interval-analysis-assume-asserts`: after an assertion that symbolic
  execution checks, narrow the state to the assertion's condition
- `--interval-analysis-eval-assumptions`, `--interval-analysis-no-contract` and
  `--interval-analysis-ibex-contractor`: control how assumptions, guards and
  contractors refine the abstract states

Under `--k-induction` the inductive step assumes the bounds this analysis
derives. `--check-interval-bounds` makes ESBMC prove them first: each bound
at a loop head must hold where the loop is entered and be preserved by one
iteration, each other bound must hold where it is assumed, and a bound without
such a proof is dropped. A bound that rests on one of the program's assertions
is dropped too, since that assertion is not proved yet. ESBMC then also stops
folding expressions to their intervals. The price is one more solver query, and
one for each bound dropped
([#13765](https://github.com/esbmc/esbmc/issues/13765)).

Use `--interval-analysis-dump` (or `--interval-analysis-csv-dump`) to print the
intervals the analysis inferred, which is useful for understanding why a path
was or was not pruned.

`--no-interval-symex-guard` and `--interval-symex-assert` control a separate,
interval-based pruning inside symbolic execution; see
[Interval-based pruning during symbolic
execution](/docs/usage#interval-based-pruning-during-symbolic-execution).

## Proving claims without unwinding {#static-reachability}

`--static-reachability-check` runs the interval fixpoint from the entry
function, drops the branches the ranges contradict, prints an answer and exits
without verifying anything else
([#13772](https://github.com/esbmc/esbmc/issues/13772)). It prints `Static
reachability check: no claim can fail` (exit status 0) when no assertion that
may fail and no call of `__ESBMC_unreachable` is left, and writes the
correctness witness the options ask for. Otherwise it prints `Static
reachability check: unknown, <reason>` (exit status 2); unknown does not mean a
claim fails. Loops need no bound.

- A call through a function pointer may enter any function whose address the
  program takes.
- The check needs `--no-pointer-check`, because symbolic execution adds the
  pointer checks later, and it assumes that memory accesses stay inside their
  object.
- It is unknown for a program that may create threads.

## Limitations {#limitations}

The soundness argument above holds only for what the analysis models:

- **One thread.** The analysis does not account for writes by other threads: an
  interval it infers for a shared variable can exclude values another thread
  writes, and the injected assumption would then remove real executions. ESBMC
  therefore ignores `--interval-analysis` on a program that may create a thread
  and prints `--interval-analysis is ignored: the program may create threads`
  ([#12027](https://github.com/esbmc/esbmc/pull/12027)).
- **`--interval-analysis-extrapolate-under-approximate`** assumes that integers
  do not overflow when widening. That is an assumption, not a derived fact, so
  the guarantee above does not cover it.

## Related: the goto contractor

```sh
esbmc file.c --goto-contractor
```

The goto contractor is a related, constraint-propagation technique: rather than
only forward-propagating ranges, it *contracts* variable domains against the
assertion condition at the GOTO level (using interval contractors), tightening
the values that could violate a property. It targets the assertions directly,
whereas `--interval-analysis` strengthens the whole program.

`--goto-contractor-condition` instead contracts against the conditions of `if`
statements and loops, starting from the ranges interval analysis finds. Both
need a build with IBEX (`-DENABLE_GOTO_CONTRACTOR=ON`); any other build stops
with an error.

## References

[1] Rafael Sá Menezes, Mohannad Aldughaim, Bruno Farias, Xianzhiyu Li, Edoardo
Manino, Fedor Shmarov, Kunjian Song, Franz Brauße, Mikhail R. Gadelha, Norbert
Tihanyi, Konstantin Korovin, Lucas C. Cordeiro: *ESBMC v7.4: Harnessing the
Power of Intervals (Competition Contribution).* TACAS 2024, LNCS 14572: 376–380.
[doi:10.1007/978-3-031-57256-2_24](https://doi.org/10.1007/978-3-031-57256-2_24)
