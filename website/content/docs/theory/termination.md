---
title: Termination and Non-termination
weight: 22
---

Most ESBMC modes prove *safety* — that nothing bad happens within a bound. The
`--termination` mode proves a *liveness* property instead:

> for every input, every execution of the program eventually halts.

```sh
esbmc file.c --termination
```

A `VERIFICATION SUCCESSFUL` here means every loop in the program finishes on
every input; a `VERIFICATION FAILED` means ESBMC found an input under which some
loop runs forever, and reports the non-terminating execution as a
counterexample. Termination is undecidable in general [1], so the analysis is
incomplete: a run that settles neither way ends `VERIFICATION UNKNOWN`. Both
definite verdicts are relative to ESBMC's models of the library and the
environment, as in its other modes.

## Reduction to a safety property {#reduction}

ESBMC does not reason about termination directly. It rewrites the question into
a reachability problem it already knows how to solve. For each natural loop, a
GOTO-to-GOTO pass inserts an `assert(false)` *marker* on every edge that leaves
the loop body — the top-test fall-through, every `break`, and every jump to a
label outside the loop. The marker carries exactly one bit of information:
*control left the loop.* The same pass applies the
[k-induction](/docs/theory/verification-algorithms#k-induction) havoc [4] to the
loop head, so the marker is evaluated from an arbitrary in-loop state rather than
only the concrete one.

The two k-induction obligations then read directly as termination verdicts:

- **Forward condition unsatisfiable at *k*** — from the concrete initial state,
  every execution leaves every loop within *k* iterations: all unwinding
  assertions hold, for every input. **The program terminates.**
- **Inductive step unsatisfiable at *k*** — from a havoc'd in-loop state, no
  execution can leave the loop within *k* iterations. An adversary controlling
  the inputs can stay inside forever. **A non-terminating execution exists.**

Anything still open at the maximum *k* is reported as `UNKNOWN`.

The inductive step assumes that each loop of the user's program is entered.
Loops inside ESBMC's library models, such as the byte loop behind `memcpy` and
`memset`, are exempt: their exits count only when the loop is entered, so a
call that runs such a loop zero times, like `memset(NULL, 0, 0)`, is not
reported as non-termination
([#10863](https://github.com/esbmc/esbmc/pull/10863)).

## The three-pass pipeline {#pipeline}

The marker reduction above is the fallback. Two cheaper structural analyses run
first, because each settles a large class of loops without paying for full
symbolic execution. The passes run in order, and ESBMC stops as soon as one
returns a definite verdict:

1. **Recurrent-set non-termination.** Looks for a cheap witness that a loop can
   stay live forever: a reachable set of states the loop can re-enter
   indefinitely under some input. It targets `while (1)` controller loops in
   the entry function that read an input, check it against a finite set of
   valid values, and dispatch to a state-machine update. Starting from the
   globals' initial values, ESBMC runs the loop for every valid input, up to 24
   iterations, and looks for a state that repeats before the loop exits. It
   first runs the loop on concrete values and asks the solver only when that
   search is inconclusive. A repeated state is a lasso: the inputs can drive
   the loop around it forever. Because the search starts from the initial
   state, a state the program never reaches cannot produce a verdict. This pass
   only ever reports `FALSE` (non-terminating) or abstains.

2. **Ranking-function synthesis.** Tries to *prove* termination by exhibiting a
   **ranking function** — an integer measure of the loop state that is bounded
   below and strictly decreases on every iteration [2]. A measure that cannot
   decrease forever forces the loop to halt. ESBMC derives candidate measures
   from the loop guard, synthesises the supporting invariants the measure needs
   to hold [3], and discharges two SMT obligations per candidate: *bounded below*
   (the measure cannot drop under its floor while the guard holds) and *strict
   decrease* (every path through the body lowers it). When no single measure
   works, a lexicographic pair of measures is tried. If the guard yields no
   measure that works, as with `while (x > 0 || y > 0)`, ESBMC guesses the
   weights of a linear or lexicographic measure from sample transitions, checks
   the measure at the variables' bit widths, and refines the weights with each
   counterexample. A variable whose signed update can overflow is left out
   ([#13789](https://github.com/esbmc/esbmc/pull/13789)). This pass only ever
   reports `TRUE` (terminating) or abstains, and it abstains on a program that
   starts threads.

3. **k-induction on the markers.** If neither structural pass settles the loop,
   ESBMC falls back to the marker-and-havoc reduction of the previous section and
   lets the incremental [k-induction](/docs/theory/verification-algorithms#k-induction)
   loop discharge it as an ordinary safety property. At each *k*, between the
   forward condition and the inductive step, a base case on a copy of the
   program taken before the havoc also looks for a **recurrent state**: each
   loop head saves the loop's state on a nondeterministically chosen visit and
   asserts that no later visit repeats it. A loop that every jump from outside
   enters at one place past its head, as `goto test;` does before a loop tested
   at the bottom, is checked at that place instead
   ([#13322](https://github.com/esbmc/esbmc/issues/13322)). Of the loops that
   share a head, as a loop with two back edges does, the largest is checked
   ([#14474](https://github.com/esbmc/esbmc/issues/14474)). A reachable state
   that the loop returns to, such as that of a counter that resets, means the
   loop can run forever, and ESBMC reports `Recurrent state shows a
   non-terminating execution (k = N)`. Loops whose writes cannot be named
   (through a pointer, a function pointer or recursion, or into an array of
   non-constant size), loops entered at two places or
   past their head at another loop's head or entry, programs that create
   threads, and runs validating a violation witness are not checked this way
   ([#10865](https://github.com/esbmc/esbmc/pull/10865)).

The ordering is deliberate: the structural detectors are cheap and each covers a
distinct shape (live controller loops; loops with an obvious decreasing measure),
so the expensive symbolic pipeline only runs on what they leave behind.

## Soundness {#soundness}

The non-negotiable constraint is **no wrong `TRUE`**: ESBMC must never claim a
non-terminating program terminates. Two places need care.

- **Ranking arguments rest on their supporting invariants.** A measure derived
  from the guard only proves termination relative to facts the synthesiser can
  establish about the reachable loop-head states; ranking and reachability are
  proved together, not separately [3]. If the supporting invariant cannot be
  established, the candidate is rejected rather than trusted. Releases up to
  v9.0.1 could still report a loop that runs forever as terminating, for example
  when an unsigned counter wraps past its exit value; this is fixed after v9.0.1
  ([#13780](https://github.com/esbmc/esbmc/pull/13780)).
- **The havoc must cover the variables termination depends on.** The inductive
  step is only a valid non-termination witness if the loop-head havoc actually
  freed every variable the loop's exit condition reads. A loop that exits on the
  *contents* of a heap buffer, while only the pointer is in the modified set,
  would otherwise report non-termination spuriously. ESBMC detects these shapes
  and treats the inductive-step verdict as inconclusive for them, falling back to
  the forward condition or the recurrent-set witness.

## Command-line flags {#flags}

```sh
esbmc file.c --termination --max-inductive-step 3 --interval-analysis
```

- `--termination` — enable the reduction and the three-pass pipeline above.
  With `--k-induction-parallel` also given, `--termination` takes priority and
  the run uses the sequential termination strategy, since the parallel
  k-induction driver has no termination handling
  (`src/esbmc/parseoptions/driver.cpp`).
- `--max-inductive-step N` — cap how far the inductive step unwinds. The decisive
  non-termination proofs typically fire at small *k* (2 or 3), so a small cap is
  usually enough.
- `--interval-analysis` — supply the ranking and recurrent-set passes with
  per-loop numeric bounds (see [Interval Analysis](/docs/theory/interval-analysis));
  tighter ranges help the supporting-invariant synthesis converge.

## Witnesses {#witnesses}

With `--witness-output-yaml` (or `--witness-output`), a termination verdict
writes a witness whose specification is `F end` (`LTL(F end)` in GraphML):

- **Non-termination.** A verdict from the recurrent-set pass, the
  recurrent-state check or the inductive step writes a violation witness with
  one `cycle` waypoint at the head of the
  loop that can run forever or, from the recurrent-state check, at the place
  past its head where that loop is entered.
- **Termination by a ranking function.** The ranking pass writes a correctness
  witness. Each top-level loop of `main` gets a `loop_transition_invariant`
  stating that the measure decreases, e.g. `\at(x, AnyPrev) > x`, or one
  disjunct per measure for a lexicographic proof. Inner loops, loops in called
  functions, `do`-`while` loops and measures that read through a pointer get no
  invariant.

For the non-terminating loop `while (x > 0) x = 1;` on line 6:

```sh
esbmc file.c --termination --witness-output-yaml witness.yml
```

```yaml
      specification: "F end"
  ...
        - waypoint:
            type: "assumption"
            action: "cycle"
            constraint:
              value: "1"
              format: "c_expression"
            location:
              file_name: "file.c"
              line: 6
              column: 3
              function: "main"
```

## References

[1] Byron Cook, Andreas Podelski, Andrey Rybalchenko: *Proving Program
Termination.* Communications of the ACM 54(5):88–98, 2011.
[doi:10.1145/1941487.1941509](https://doi.org/10.1145/1941487.1941509)

[2] Andreas Podelski, Andrey Rybalchenko: *A Complete Method for the Synthesis of
Linear Ranking Functions.* VMCAI 2004, LNCS 2937: 239–251.
[doi:10.1007/978-3-540-24622-0_20](https://doi.org/10.1007/978-3-540-24622-0_20)

[3] Aaron R. Bradley, Zohar Manna, Henny B. Sipma: *Linear Ranking with
Reachability.* CAV 2005, LNCS 3576: 491–504.
[doi:10.1007/11513988_48](https://doi.org/10.1007/11513988_48)

[4] Mikhail Y. R. Gadelha, Hussama Ibrahim Ismail, Lucas C. Cordeiro: *Handling
loops in bounded model checking of C programs via k-induction.* Int. J. Softw.
Tools Technol. Transf. 19(1):97–114, 2017.
[doi:10.1007/s10009-015-0407-9](https://doi.org/10.1007/s10009-015-0407-9)
