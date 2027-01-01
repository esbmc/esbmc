---
title: Verification Algorithms
weight: 20
---

ESBMC [1] implements several incremental verification strategies on top of its
symbolic execution engine. This page explains how each works; for the practical
flags and when to use them, see the [Usage](/docs/usage) guide.

## Bounded Model Checking {#bmc}

```sh
esbmc file.c --unwind K
```

Plain bounded model checking is the foundation the strategies below build on.
ESBMC symbolically executes the program, unrolling each loop at most *K* times,
encodes the resulting [SSA program and safety properties as a single SMT
formula](/docs/theory/smt-formula-generation) [2], and asks the solver whether
any property can be violated. A satisfiable formula yields a counterexample; an
unsatisfiable one means no property is violated *within the bound K*.

Without `--unwind`, ESBMC unrolls each loop until its condition is false on
every path, so a loop with no bound on its iteration count never finishes
unrolling.

Because a fixed bound can cut a loop short, ESBMC adds an **unwinding assertion**
at each loop that fails if the loop can run more than *K* iterations. A
`VERIFICATION SUCCESSFUL` under `--unwind K` therefore means that every loop
finished within *K* iterations on every path and that no property is violated:
the bound covered every execution. If an unwinding assertion fails, ESBMC
reports `VERIFICATION FAILED` on it, and you need a larger bound or one of the
strategies below.

`--no-unwinding-assertions` (drop the unwinding assertions) and
`--partial-loops` (let paths continue past a cut loop) remove that guarantee: a
`VERIFICATION SUCCESSFUL` then covers only the executions in which no loop runs
more than *K* iterations. For example, a loop that runs up to 10 times gives
`VERIFICATION FAILED` on its unwinding assertion under `--unwind 5`,
`VERIFICATION SUCCESSFUL` under `--unwind 5 --no-unwinding-assertions`, and
`VERIFICATION SUCCESSFUL` under `--unwind 11`; only the last result covers every
execution. Per-loop bounds can be set with `--unwindset L:nr`. The strategies
below remove the need to pick *K* by hand by iterating the bound automatically.

### What a verdict means {#verdicts}

| Strategy | `VERIFICATION FAILED` | `VERIFICATION SUCCESSFUL` |
|---|---|---|
| `--unwind K` | a real violation (or an unwinding assertion that needs a larger *K*) | every execution, if the unwinding assertions are on and hold |
| `--unwind K --no-unwinding-assertions` | a real violation | only executions within *K* iterations of each loop |
| `--unwind K --partial-loops` | may be spurious: paths continue past a cut loop with its condition still true | only executions within *K* iterations of each loop |
| `--falsification` | a real violation | never reported; the run ends `VERIFICATION UNKNOWN` |
| `--incremental-bmc` | a real violation | every execution: all unwinding assertions hold at some *k* |
| `--k-induction`, `--k-induction-parallel` | a real violation (base case) | every execution: forward condition or inductive step holds at some *k* |

A strategy that reaches `--max-k-step` without a verdict reports
`VERIFICATION UNKNOWN`. Every verdict is relative to the properties ESBMC
checks (the options that enable or disable checks) and to its models of the
library and the environment. For programs with threads, `--context-bound` also
limits a `VERIFICATION SUCCESSFUL` to the schedules within that bound.

## Falsification {#falsification}

```sh
esbmc file.c --falsification
```

The falsification approach uses an iterative technique and verifies the program
for each unwind bound up to a maximum default value of 50 (changeable via
`--max-k-step N`, or `--unlimited-k-steps` to run until it exhausts the time or
memory limit).
The goal is to find a counterexample with up to *k* loop unwindings; the
symbolic execution engine increasingly unwinds the loop after each iteration.

This approach replaces all unwinding assertions (e.g. assertions checking
whether a loop was completely unrolled) with unwinding assumptions. Normally
this would be unsound, but since falsification cannot provide a correctness
proof, it does not affect the search for bugs — it only cares whether the
current number of unwindings leads to a property violation.

Falsification can also change the granularity of the increment (default 1) via
`--k-step N`. A larger increment can slow verification and may not produce the
shortest counterexample. When no bound up to the maximum finds a violation, the
run ends `VERIFICATION UNKNOWN`.

## Incremental BMC {#incremental-bmc}

```sh
esbmc file.c --incremental-bmc
```

Incremental BMC also iterates over unwind bounds (default max 50, via
`--max-k-step N`, or `--unlimited-k-steps`). It either finds a counterexample
within *k* unwindings or fully unwinds all loops to provide a correctness
result.

The approach has two steps. When searching for a property violation it replaces
unwinding assertions with assumptions (reporting an unwinding-assertion failure
is not a real bug). It then checks whether all loops were fully unrolled, by
checking whether all unwinding assertions are unsatisfiable; the other
assertions need not be re-checked for the current *k*, as they were already
verified.

As with falsification, the increment granularity is configurable via
`--k-step N`.

## k-Induction proof rule {#k-induction}

```sh
esbmc file.c --k-induction
```

The original *k*-induction algorithm by Sheeran et al. [3] proved safety
properties in hardware verification; it was later refined by Donaldson et al.
[4] for general C programs. ESBMC combines both approaches, with an algorithm
tailored to handling loops in C [5]:

```
¬B(k)         → program contains a bug
B(k) ∧ F(k)   → program is correct
B(k) ∧ I(k)   → program is correct
```

Here *B(k)* is the base case, *F(k)* the forward condition and *I(k)* the
inductive step; *k* is the number of loop unwindings used for each step. The
base case uses plain BMC, so it can only find property violations; if its error
check is satisfiable, the algorithm reports a counterexample of length *k*. For
the forward condition and inductive step, the base case must be checked first
(a soundness requirement).

The forward condition proves that all loops were fully unrolled by adding
unwinding assertions after each loop (and only checks those, since program
assertions are already discharged by the base case for the current *k*). The
inductive step proves that if the property holds for *k* iterations it holds for
the next, by assigning non-deterministic values to all variables written in a
loop body, assuming *k-1* invariants and checking the invariant at the *k*th
iteration.

ESBMC's inductive step assumes a program claim on the first *k-1* unwindings of
a loop and asserts it only on the last when the base case at the same *k* has
already checked those iterations: the loop is the outermost one around the
claim in a function that runs once per execution, and the base case cut no
other loop at the bound. A memory check on an instruction the step itself
inserts, such as the one that records whether a loop is entered, never
qualifies, because the base case does not run it. Elsewhere, and under `--termination` or a depth limit,
the claim is asserted on every unwinding, so a property that is only
*k*-inductive can stay `UNKNOWN`
([#11191](https://github.com/esbmc/esbmc/pull/11191)). This applies to
`--k-induction-parallel` too: it records which loops the base case at *k* cuts
before running the inductive step at *k*, and reports the step's proof only
after the base case has checked *k*
([#11863](https://github.com/esbmc/esbmc/pull/11863)).

When the havoc cannot soundly stand for what earlier iterations did, ESBMC
prints a warning ending `Disabling inductive step`, and only the base case and
forward condition run: a violation is still found, but a correct program whose
loops cannot be fully unwound ends `VERIFICATION UNKNOWN` at the last k-step.
The cases are:

- recursion, a call through a function pointer, or a thread creation;
- a loop that may `free`, `delete` or `realloc` heap memory, unless
  `--no-pointer-check` is given
  ([#11400](https://github.com/esbmc/esbmc/pull/11400));
- a loop that writes through a pointer whose targets cannot be named, or that a
  jump enters past its head;
- a call to `__VERIFIER_nondet_memory`;
- under `--memory-leak-check`, a loop that allocates memory.

If the base case runs out of memory at some *k*, ESBMC prints `The base case
ran out of memory at k = N` and ends `VERIFICATION UNKNOWN` instead of trying
larger bounds ([#11593](https://github.com/esbmc/esbmc/pull/11593)).

The algorithm starts at *k = 1* and increases it, incrementally analysing the
program until it finds a bug (base case satisfiable), proves correctness (base
case unsatisfiable and either the forward condition or inductive step
unsatisfiable), reaches `--max-k-step` (default 50; `--unlimited-k-steps`
removes it), or exhausts the time or memory limit. `--k-induction` runs the
three checks one after another at each *k*; `--k-induction-parallel` runs them
in separate processes.

For loops whose termination matters as a property in its own right, the same
machinery is reused to prove (or refute) that loops halt — see
[Termination and Non-termination](/docs/theory/termination).

### Strengthening the inductive step {#strengthening-is}

The inductive step is where *k*-induction gets its power to prove unbounded
safety, and also where it is weakest. To model an *arbitrary* loop iteration it
**havocs** the loop-modified variables — assigns each a fresh non-deterministic
value — which erases everything symbolic execution had learned about them. The
havoc is sound, but imprecise: it admits states no real execution can reach, so
the inductive step often reports a *spurious* counterexample and fails to close
an otherwise-valid proof.

ESBMC recovers the lost precision without giving up soundness. The key
observation is that any *sound over-approximation* of the states reachable at the
loop head may be re-asserted as an inductive hypothesis immediately after the
havoc: doing so can only prune spurious havoc-induced states, never a real
inductive counterexample [6]. ESBMC supplies three such hypotheses:

- **Numeric bounds.** After the havoc is in place, the
  [interval analysis](/docs/theory/interval-analysis) is recomputed on the
  transformed program and the inferred range for each loop variable is injected
  as an assumption at the loop head. This re-establishes the variable bounds the
  havoc discarded, so the inductive step reasons over realistic values.
- **Pointer points-to sets.** Under value-set (points-to) analysis, a havoc'd
  pointer would otherwise range over every object. ESBMC pins it to the sound set
  of candidate objects the analysis already proved it may reference, recovering
  enough shape information to discharge traversal-style loops over linked
  structures.
- **Reachable states of an input loop.** For a `while (1)` loop in `main` that
  reads an input from a finite set of valid values and passes it to an update
  function over scalar globals, ESBMC runs the loop from the initial state on
  concrete values for every valid input and collects every global state the
  loop head can see. The disjunction of those states is assumed after the
  havoc, and it is also written as the `loop_invariant` of the correctness
  witness. ESBMC skips the loop when it finds more than 10,000 states, a global
  with more than 256 values, or code it does not model, and logs
  `assuming its N reachable states in the inductive step` when it applies.

All three hypotheses are tagged so that **only the inductive step sees them**: the
base case and forward condition are untouched, so bug-finding and the bounded
proof are unaffected. Each hypothesis is applied only where it provably
over-approximates the reachable loop-head states; where that cannot be
guaranteed, the inductive step falls back to the plain havoc (sound, if less
precise).

## Transition-system engines (experimental) {#transition-systems}

`--ts-bmc` and `--ts-pdr` extract a program whose `main` is one unbounded loop as
a transition system and check it directly. `--ts-bmc` only finds violations: a
run that reaches the last bound without one ends `VERIFICATION UNKNOWN`.
`--ts-pdr` runs IC3/PDR and reports `VERIFICATION SUCCESSFUL` only after the
inductive invariant it found passes a check in a separate solver, so that
verdict covers every execution. Both report `VERIFICATION UNKNOWN` for a program
that is not a transition system, unless `--ts-fallback` names another engine;
see [Extracting a transition
system](/docs/usage#extracting-a-transition-system-experimental).

## References

[1] Mikhail Y. R. Gadelha, Felipe R. Monteiro, Jeremy Morse, Lucas C. Cordeiro,
Bernd Fischer, Denis A. Nicole: *ESBMC 5.0: an industrial-strength C model
checker.* ASE 2018: 888–891. [doi:10.1145/3238147.3240481](https://doi.org/10.1145/3238147.3240481)

[2] Lucas C. Cordeiro, Bernd Fischer, João Marques-Silva: *SMT-Based Bounded
Model Checking for Embedded ANSI-C Software.* IEEE Trans. Software Eng.
38(4):957–974, 2012. [doi:10.1109/TSE.2011.59](https://doi.org/10.1109/TSE.2011.59)

[3] Mary Sheeran, Satnam Singh, Gunnar Stålmarck: *Checking Safety Properties
Using Induction and a SAT-Solver.* FMCAD 2000: 108–125

[4] Alastair F. Donaldson, Leopold Haller, Daniel Kroening, Philipp Rümmer:
*Software Verification Using k-Induction.* SAS 2011: 351–368

[5] Mikhail Y. R. Gadelha, Hussama Ibrahim Ismail, Lucas C. Cordeiro: *Handling
loops in bounded model checking of C programs via k-induction.* Int. J. Softw.
Tools Technol. Transf. 19(1):97–114, 2017. [doi:10.1007/s10009-015-0407-9](https://doi.org/10.1007/s10009-015-0407-9)

[6] Martin Brain, Saurabh Joshi, Daniel Kroening, Peter Schrammel: *Safety
Verification and Refutation by k-Invariants and k-Induction.* SAS 2015, LNCS
9291: 145–161. [doi:10.1007/978-3-662-48288-9_9](https://doi.org/10.1007/978-3-662-48288-9_9)
