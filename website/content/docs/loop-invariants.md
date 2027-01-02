---
title: Loop Invariants
weight: 6
---

```sh
esbmc file.c --loop-invariant
```

ESBMC supports user-provided loop invariants as an alternative to expensive loop
unwinding. This is particularly beneficial for programs with large loop bounds
or unbounded loops, where traditional k-induction may become computationally
prohibitive or hit iteration limits.

Like [function contracts](/docs/function-contracts), loop invariants are
expressed with built-in constructs placed in the source. The core construct is
`__ESBMC_loop_invariant(condition)`, placed **before the loop** as a statement
ending with `;`.

The annotation is read only under `--loop-invariant`, `--loop-invariant-check`
or `--synthesise-loop-invariants` (and `--goto2c`). Otherwise it is ignored,
and an invariant that calls a function is dropped before the call runs
([#11842](https://github.com/esbmc/esbmc/pull/11842)).

## Choosing a Mode

ESBMC provides **two distinct modes**. Both check the invariant inductively
(it holds on entry, and one iteration from any state satisfying it preserves
it), so a verdict that rests on the invariant is not limited to a number of
iterations. Both also use the negated loop condition at the exit, so an
invariant like `i <= N && sum == i * 10` proves `sum == N * 10` after the loop
in either mode. They differ in how the rest of the program is verified:

|                                  | `--loop-invariant`                          | `--loop-invariant-check`                        |
| -------------------------------- | ------------------------------------------- | ----------------------------------------------- |
| Strategy                         | k-induction, enabled implicitly             | one BMC run; the annotated loop is cut          |
| Unrolls the annotated loop       | yes, up to the current `k`                  | no                                              |
| Loops without an invariant       | handled by k-induction                      | unwound by BMC: set `--unwind`                  |
| Invariant too weak for the claim | k-induction falls back to unrolling         | claim reported `UNKNOWN`, unless the invariant refutes it |
| Cost in the loop bound           | independent once the inductive step closes  | independent for the cut loop                    |

`--loop-invariant` keeps k-induction's base case, which still finds a real
violation within the first `k` iterations, and its forward condition, which can
prove a short loop outright. `--loop-invariant-check` is a single BMC run in
which only the annotated loops are cut. Its `VERIFICATION SUCCESSFUL` holds for
unboundedly many iterations only if every loop is either cut by an invariant
whose base case and inductive step pass, or unwound with its unwinding
assertion passing. A loop the schema declines (see below) counts as a loop
without an invariant, and `--no-unwinding-assertions` makes the result bounded.

## Verification Modes

### `--loop-invariant` — Combined Mode

Integrates invariant checking with k-induction. The invariant is used as an
assumption that strengthens the inductive step, so whenever the property
follows from the invariant and the loop exit condition, verification closes at
a small `k` regardless of how large the loop bound is.

> **Note:** `--loop-invariant` implicitly enables k-induction. No extra
> flags are required.

This mode still unrolls the annotated loop, so an invariant with a quantifier
can make it run without end. ESBMC warns `loop invariant at <location> has a
quantifier: --loop-invariant still unwinds the loop and may not terminate;
check it with --loop-invariant-check, which cuts the loop`
([#12106](https://github.com/esbmc/esbmc/pull/12106)).

`do`-`while` loops are verified by this mode. A `do`-`while` head is the first
instruction of the body rather than a guard, so the verification branch used to
copy an empty body and discharge the inductive step against no iteration at all
— every invariant passed, including a plainly wrong one, and a false post-loop
assertion was proved ([#7497](https://github.com/esbmc/esbmc/pull/7497)).

**How it works — two-branch transformation:**

```
IF !nondet_bool() GOTO loop_head       // Non-deterministically skip to Branch 2

// --- Branch 1: Inductivity Check ---
ASSERT(INV)                            // Base case: invariant holds on entry
HAVOC(all the loop writes)
ASSUME(INV)
ASSUME(loop_entry_cond)
<one iteration of the body>
ASSERT(INV)                            // Inductive step: invariant still holds
ASSUME(false)                          // Terminate Branch 1

loop_head:
// --- Branch 2: K-Induction ---
ASSUME(INV)                            // Use invariant as a hint for k-induction
GOTO loop_head
```

**Expected outcomes:**

| Invariant Quality     | Branch 1 Result                                      | K-Induction Result                    |
| --------------------- | ---------------------------------------------------- | ------------------------------------- |
| Wrong (not inductive) | ASSERT fails — clear "invariant not inductive" error | —                                     |
| Correct but weak      | Passes                                               | Proves property via forward condition |
| Correct and strong    | Passes                                               | Closes at inductive step              |

The last row holds when the property follows from the invariant together with
the negated loop condition at the exit. If it does not, the inductive step
cannot close and k-induction falls back to unrolling, which reports
`VERIFICATION UNKNOWN` once the loop needs more iterations than the k-induction
step limit allows.

Branch 1 runs a copy of the loop body after the havoc, so a claim in the body
appears twice. A counterexample to the Branch 1 copy that runs through the
havoc is reported `UNKNOWN` (`loop invariant too weak`), while the same claim
on the k-induction branch is still reported `FAILED` when a real execution
violates it ([#10652](https://github.com/esbmc/esbmc/pull/10652)).

A loop that a jump from outside enters past its head gets neither branch: the
entry would bypass the base case while Branch 2 assumes the invariant at the
next head. ESBMC drops its invariants with `loop invariant at <location> not
used: a jump from outside the loop enters it past its head`, and the loop is
verified as if it were not annotated
([#11212](https://github.com/esbmc/esbmc/pull/11212)).

The havoc covers what the body writes through pointers and in callees, as under
`--loop-invariant-check`. A loop it cannot cover, because a written pointer does
not resolve, the loop may free memory or it calls its own function, is also
verified as if it were not annotated, with the warning `loop invariant at
<location> not used: <reason>`.

A pointer the body reassigns is havocked too, so the invariant has to say where it
points. After `p = p->next` the check can report a false alarm even for an exact
invariant, because the havocked pointer has lost its targets.

With `--no-pointer-check` or `--no-standard-checks` no claim would report a write
through a pointer that lost its targets. In both modes the invariant of a loop that
reassigns a pointer, other than one declared in its body, or writes an object that
holds one is then not used: `the havoc may lose what a pointer points to, which needs
pointer checks`.

### `--loop-invariant-check` — Havoc Abstraction Mode

Applies the classic Hoare rule, replacing the annotated loop with:

1. **Base-case assertion** — invariant holds on entry
2. **Havoc + Assume** — abstracts the loop body nondeterministically
3. **Inductive-step assertion** — invariant still holds after one iteration

The loop is then cut, so this mode **does not unroll the annotated loop** and
its cost does not grow with the loop bound. After the cut it continues from
`invariant && !condition`. Loops without an invariant are unwound as in plain
BMC, so they need an `--unwind` bound, and the unwinding assertions (on by
default) decide whether that bound was enough. The mode turns on
`--check-vacuity`: a claim discharged only because the path assumptions are
unsatisfiable is reported `UNKNOWN` instead of `SUCCESSFUL`
(`--no-vacuity-check` turns it off).

Caveats:

- A claim after the loop is checked against the abstraction, not against the
  program, so a **correct but too weak invariant admits states the program
  cannot reach**. Such a claim is reported `UNKNOWN` rather than `FAILED`, with
  the reason attached — an over-approximation can prove a claim, never refute
  it:

  ```
  ** Results:
  main.c, function main
    PASSED   [main.assertion.1]  line 11  loop invariant base case
    PASSED   [main.assertion.2]  line 11  loop invariant inductive step
    UNKNOWN  [main.assertion.3]  line 16  assertion s == 3 (loop invariant too
             weak to prove this claim: the counterexample is against the havoc
             abstraction, not a reachable state of the program)

  ** 0 of 3 properties failed, 2 passed, 1 unknown
  WARNING: every violated claim lies downstream of a loop invariant havoc, so
  its counterexample is against the abstraction rather than the program;
  strengthen the invariant to decide the claim

  VERIFICATION UNKNOWN
  ```

  Strengthen the invariant until it entails the property.

  The downgrade is not unconditional. Before reporting `UNKNOWN`, ESBMC asks the
  solver whether some feasible abstract state either satisfies the claim or
  does not reach it. If that probe is UNSAT, *every* abstract state reaches the
  claim and violates it; the concrete states are a subset of the abstract ones,
  so the violation is real and the claim is reported `FAILED`. An invariant
  strong enough to pin the counterexample — `sn == (i - 1) * a` over an
  accumulator loop — therefore refutes a false post-loop assertion in this
  mode, which it could not do before
  ([#7626](https://github.com/esbmc/esbmc/pull/7626)). What is downgraded is the
  case the probe leaves open: the abstraction admits a state that violates the
  claim *and* one that satisfies it or skips it, so the counterexample is the
  abstraction's and not the program's. A guarded claim, such as an
  `assert(0)` under an `if` the invariant does not force, is therefore
  `UNKNOWN` ([#10654](https://github.com/esbmc/esbmc/pull/10654)).

  What reports `FAILED` regardless of the probe is a claim *ahead* of every
  havoc, the invariant's own inductive step and its assigns-compliance check,
  and a loop the schema declined. An **outermost** loop's base case does too,
  since no havoc precedes it; an inner loop's base case sits inside the outer
  body, downstream of the outer havoc, so it is treated with everything else
  there.
- Storage a loop writes **through a dereference** has no symbol for the
  modified-variable analysis to name, so the pointee is havocked *through the
  pointer* and symex resolves it against its own value set. That covers a stack,
  heap or `__ESBMC_is_fresh` pointee alike, including one written by a callee
  ([#7518](https://github.com/esbmc/esbmc/pull/7518)). When the body points
  the pointer at another object (`p = &y`), the objects it assigns to the
  pointer are havocked too
  ([#12593](https://github.com/esbmc/esbmc/pull/12593)), and after the havoc the
  pointer can hold any of those objects (at most 16), so an invariant such as
  `p == &a || p == &b` is enough. If the invariant does not constrain the
  pointer, the result is `VERIFICATION UNKNOWN`
  ([#13928](https://github.com/esbmc/esbmc/pull/13928)). A write a callee makes
  to its own locals is not counted as a loop write
  ([#12522](https://github.com/esbmc/esbmc/pull/12522)).
- Where the havoc cannot cover such a write, the schema **declines the loop**
  instead of claiming a proof. This happens, for example, when the pointer
  cannot be resolved, when the loop assigns the pointer a value that cannot be
  resolved, or when the pointee is wider than 4096 bits
  ([#12082](https://github.com/esbmc/esbmc/pull/12082)). Such a loop is left to
  the unwinder, with a
  warning — `loop invariant at <location> not checked beyond its base case: the
  loop writes through a pointer the havoc cannot cover` — and its base case is
  still checked, since that runs from the concrete pre-loop state. A loop that a
  jump from outside enters past its head (a `goto` into the body, or a rotated
  loop entered at its test) is declined the same way, with a warning ending `a
  jump from outside the loop enters it past its head, bypassing the havoc`, and
  needs an `--unwind` bound that covers it
  ([#11199](https://github.com/esbmc/esbmc/pull/11199)).
- Cutting the loop establishes **partial correctness** only: termination is not
  proved unless the loop also has a
  [variant](#loop-variants-__esbmc_loop_decreases). `--termination` cannot be
  combined with this mode in one run
  (`--loop-invariant-check cannot be combined with --termination`), so check
  termination in a separate run.

### Checking where the loop writes (`--loop-write-check`)

```sh
esbmc file.c --loop-invariant-check --loop-write-check
```

By default, the havoc covers what the loop is seen to modify, including the
objects a written pointer targets at the loop head and the objects the loop
assigns to it (see the caveats above). `--loop-write-check` checks that
coverage instead of extending it. It does not add the objects the loop assigns
to a pointer; it marks the abstract iteration, records what the havoc
assigned, and adds a `loop write containment` claim at each write through a
pointer: the write must land in havocked storage, or in a local of a function
the iteration called
([#12553](https://github.com/esbmc/esbmc/pull/12553)). A write that escapes is
reported against the write itself:

```c
int main(void)
{
  int x = 0;
  int y = 0;
  int *p = &x;
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3);
  while (i < 3)
  {
    p = (i == 1) ? &y : &x;
    *p = 5;
    i++;
  }
  __ESBMC_assert(y == 0, "y is untouched");
  return 0;
}
```

```
  UNKNOWN      [main.assertion.4]  line 11  loop write containment: a write
               through a pointer reaches storage the loop-head havoc did not
               cover (loop invariant too weak to prove this claim: ...)

VERIFICATION UNKNOWN
```

Without the option, the same run havocs `y` as well, and the final assertion is
reported `UNKNOWN` instead. The option is off by default and takes effect only
with `--loop-invariant-check`; without it, no containment claims are added. A
write to a heap object the iteration allocates is not exempt yet, so such a
loop reports `UNKNOWN`.

#### Loop contracts in CBMC goto-binaries (`--loop-declared-assigns`)

A loop contract in a [CBMC goto-binary](/docs/usage#reading-a-cbmc-goto-binary),
such as one Kani or `goto-cc` emits, names what the loop may write with
`__CPROVER_assigns`. By default ESBMC drops that clause and havocs what it
infers. A pointer that is only set inside the loop then gets a checked havoc,
and the run fails with a false `NULL pointer` or `invalid pointer` alarm.
`--loop-declared-assigns` havocs what the clause names instead, as CBMC does:
its lvalues, the objects its `__CPROVER_object_upto` ranges reach, and the
loop's own variables. It implies `--loop-write-check`, so a write outside the
clause is an unmet claim and a wrong clause gives `UNKNOWN`; it is never
trusted ([#12555](https://github.com/esbmc/esbmc/pull/12555)).

```c
  while (i < n)
    __CPROVER_assigns(i, p, __CPROVER_object_upto(a, 4 * sizeof(unsigned)))
    __CPROVER_loop_invariant(i <= n)
  {
    p = &a[i];
    *p = 0;
    i++;
  }
```

```sh
esbmc main.goto --binary --loop-invariant-check --loop-declared-assigns
```

On this loop the default reports `VERIFICATION FAILED` on `p`; with the option,
every claim passes. If the body also wrote a second array the clause does not
name, its `loop write containment` claim would be `UNKNOWN`. A clause target
ESBMC cannot express is dropped, as by default. The option is off by default,
takes effect only with `--loop-invariant-check`, and does not support
`--loop-frame-rule`.

Under `--loop-frame-rule` instead, the clause is read as a
[frame](#loop-frame-rule---loop-frame-rule) when every target is an lvalue: a
loop that writes a variable the clause does not list fails `assigns
compliance: ... not in assigns clause`, as CBMC's `Check that s is assignable`
does. A clause with a target that is not an lvalue, such as a
`__CPROVER_object_upto` range, is dropped with `WARNING: CBMC adapter: ignoring
a loop assigns clause: a target is not an lvalue`
([#12504](https://github.com/esbmc/esbmc/pull/12504)).

## Example: Property Follows From the Invariant Alone

`x == y` is exactly what the assertion needs, so the inductive step closes at
`k = 2` and the loop bound is irrelevant — this verifies as quickly at `100000`
as at `10`.

```c
#include <assert.h>

int main(void) {
    unsigned int x = 0;
    unsigned int y = 0;

    __ESBMC_loop_invariant(x == y);
    while (x < 100000) {
        x++;
        y++;
    }

    assert(x == y);
    return 0;
}
```

```bash
esbmc file.c --loop-invariant
# VERIFICATION SUCCESSFUL: Solution found by the inductive step (k = 2)
```

## Example: Property Needs the Exit Condition

Here `sum == 10000` follows only from `sum == i * 10` *and* `i == 1000`, and
the latter needs `!(i < 1000)` at exit. Both modes prove it; with the weaker
invariant `i <= 1000` both report `VERIFICATION UNKNOWN`.

```c
#include <assert.h>

int main(void) {
    unsigned int i = 0;
    unsigned int sum = 0;

    __ESBMC_loop_invariant(i <= 1000 && sum == i * 10);
    while (i < 1000) {
        sum += 10;
        i++;
    }

    assert(sum == 10000);
    return 0;
}
```

```bash
esbmc file.c --loop-invariant-check
# VERIFICATION SUCCESSFUL
esbmc file.c --loop-invariant
# VERIFICATION SUCCESSFUL: Solution found by the inductive step (k = 2)
```

The same shape appears whenever a loop fills an array and the postcondition
quantifies over it, as in an array contract under `--enforce-contract`:

```c
__ESBMC_ensures(__ESBMC_forall(&i, !(i < N) || (a->e[i] >= 0 && a->e[i] < Q)));

__ESBMC_loop_invariant(i <= N && __ESBMC_forall(&j, !(j < i) ||
                       (a->e[j] >= 0 && a->e[j] < Q)));
for (i = 0; i < N; i++)
  a->e[i] = reduce(a->e[i]);
```

With `--loop-invariant-check` the loop is cut, so `--unwind` only has to cover
the rest of the function rather than the loop.

## Loop Variants (`__ESBMC_loop_decreases`)

Under `--loop-invariant-check`, `__ESBMC_loop_decreases(e)` next to the
invariant also proves that the loop terminates. `e` is an integer expression,
the loop's *variant*. ESBMC records its value where the havocked iteration
starts, and at the end of each iteration that goes on to the next one it checks
two claims (property `loop-variant`):

- `loop variant non-negative`: the recorded value was at least 0. This is
  checked only for a signed `e`, since an unsigned one cannot be negative.
- `loop variant decreases`: `e` is now smaller than the recorded value.

A value that is never negative and drops on every iteration cannot do so
forever, so the loop cannot run forever.

```c
int n = nondet_int();
__ESBMC_assume(n >= 0 && n < 100);
int i = 0;
__ESBMC_loop_invariant(i >= 0 && i <= n);
__ESBMC_loop_decreases(n - i);
while (i < n)
  i++;
```

```
** Results:
main.c, function main
  PASSED       [main.assertion.1]  line 8  loop invariant base case
  PASSED       [main.assertion.2]  line 8  loop invariant inductive step
  PASSED       [main.assertion.3]  line 8  loop variant decreases
  PASSED       [main.assertion.4]  line 8  loop variant non-negative

** 0 of 4 properties failed, 4 passed

VERIFICATION SUCCESSFUL
```

Without the `i++`, `loop variant decreases` fails.

- An iteration that leaves the loop, by its test or by `break`, is not
  checked. A `continue` reaches the end of the iteration and is checked.
- Like the inductive step, the claims are decided in the havoc abstraction, so
  they must follow from the invariant and the loop test. A violation is
  reported `FAILED`, not `UNKNOWN`.
- A loop with a variant and no invariant is checked with the invariant `1`.
- A variant that calls a function is ignored with a warning.
- `--loop-invariant` does not check variants and warns that the variant is
  checked only under `--loop-invariant-check`.
- Termination of recursion is not covered.

## Companion Options

`--interval-analysis` (intervals for integer variables) injects `ASSUME`
statements that can strengthen the inductive step of k-induction, and so of
`--loop-invariant`.

## Known Limitations

**Nested loops.** Each annotated loop is handled on its own, so nested
annotated loops are supported; `regression/loop-invariants/nested-*` pins them
under `--loop-invariant-check`.
An inner loop's base case is checked inside the outer loop's abstract
iteration, downstream of the outer havoc, so the inner invariant must follow
from the outer one (see the caveats of
[`--loop-invariant-check`](#--loop-invariant-check--havoc-abstraction-mode)).

**Loops without an invariant.** A loop never takes the invariant of an enclosing
or preceding loop ([#13964](https://github.com/esbmc/esbmc/pull/13964)).

**Calls in the loop.** A write in a called function is covered when it goes
through a pointer parameter, a local that only holds such parameters
([#13930](https://github.com/esbmc/esbmc/pull/13930)), or a pointer that a call returned ([#14225](https://github.com/esbmc/esbmc/pull/14225)). Otherwise ESBMC
warns and unwinds the loop, for example when the callee is recursive or has no
body.

**Writing the invariant.** Apart from
[`--synthesise-loop-invariants`](#synthesising-invariants-for-affine-loops),
which covers one loop shape, and
[`--llm-invariants`](#synthesising-invariants-with-a-language-model), which
needs an LLM build and a model command, you write the invariants and ESBMC
checks them. In both modes an invariant that does not hold on entry fails
`loop invariant base case`, and one that an iteration does not preserve fails
`loop invariant inductive step`.

> **Note:** `--loop-invariant-check` havocs every loop-modified variable, so an
> invariant that does not constrain them enough leaves the claims after the loop
> undecided (commonly an integer-overflow report), and they are reported
> `UNKNOWN`. Strengthen the invariant, or try `--loop-invariant`, where
> k-induction can still close a claim that the invariant does not entail.

## Synthesising Invariants for Affine Loops

```sh
esbmc file.c --synthesise-loop-invariants
```

k-induction cannot prove a property that needs a *relation* between a loop
counter and an accumulator. The interval domain is non-relational, so at the
loop head it knows the counter's range and nothing tying the accumulator to it.
`--synthesise-loop-invariants` recognises affine counter/accumulator loops and
emits the closed form as a `LOOP_INVARIANT`, which the existing
`--loop-invariant-check` schema then discharges.

```c
#include <stdint.h>
#include <assert.h>

int main(void) {
    uint64_t i = 1, sn = 0;
    uint32_t n;
    uint64_t a;
    __ESBMC_assume(n >= 1);

    while (i <= n) {
        sn = sn + a;
        i++;
    }

    assert(sn == (uint64_t)n * a);
    return 0;
}
```

The loop bound `n` is symbolic, so there is no `k` at which unwinding closes
this, and the inductive step has nothing relating `sn` to `i`.
`--k-induction` runs for over 300 s without reaching a verdict.
`--synthesise-loop-invariants` derives `sn == (i - 1) * a` and finishes in under
a second:

```
Synthesised loop invariants for 1 loop
...
** 0 of 3 properties failed, 3 passed
Solver: Bitwuzla 0.9.1 • Decision procedure total time: 0.007s
VERIFICATION SUCCESSFUL
```

At this width only Bitwuzla — ESBMC's default — discharges the exit obligation,
which is a multiplier-equivalence miter; the program above is pinned as
`regression/bitwuzla/synth_loop_invariant_sum64`, and
`regression/esbmc/synth_loop_invariant_sum` carries the same shape at narrower
widths so that every platform runs it.

**The synthesised invariant is checked, not assumed.** It goes through the same
assert / havoc-assume / assert schema a hand-written one does, so a wrong
candidate fails a claim rather than producing an unsound proof. The failure mode
of synthesis is a spurious failure or a useless invariant, never a false proof.

**It trades bug-finding for proving.** Cutting the loop removes the bounded
traces a plain BMC run would search. Measured over
`regression/{esbmc,esbmc-unix,k-induction,loop-invariants}`, synthesis fires on
87 of 2716 files, of which 9 (10%) lose a bug that bounded BMC finds; no file
gains a false proof or a false alarm. It is opt-in and off by default for that
reason.

The flag implies `--loop-invariant-check`, `--check-vacuity`, and
`--multi-property` unless a k-induction phase is selected. Because
`--check-vacuity` applies to the whole run rather than only to loops the
synthesis reached, a program with no loop at all can report `UNKNOWN` where it
reported `SUCCESSFUL`; `--no-vacuity-check` turns that back off.

### What it recognises, and what it declines

The recognised shape is a loop whose head is `IF !(i <op> B) GOTO exit` with a
straight-line body containing a unit-step counter `i = i + 1` and an accumulator
`s = s + e` whose addend `e` is free of loop-modified variables. From those it
emits the accumulator's closed form and a two- or three-disjunct counter bound.

Two regimes, and the restrictions follow from the cost of discharging the exit
obligation rather than from the recogniser:

| Addend | Counter | Why |
| --- | --- | --- |
| symbolic | unsigned, entering at 0 or 1 | The bound must stay at two disjuncts: a third arm leaves the solver proving two 64-bit multiplier circuits equivalent, which does not terminate. Two disjuncts discharge in ~1s; three do not finish in 120s. |
| literal | signed or unsigned, any literal entry | With no symbolic multiplier there is nothing to miter, so the extra arms are free and establishment is unconditional. |

Declined outright:

- **Any program that can reach `__ESBMC_spawn_thread`.** Cutting a loop deletes
  its interleaving points, so a claim only another thread could violate is no
  longer reachable in the cut program and would be reported passed.
- **A loop the user has already annotated**, and synthesis anywhere inside a
  function a user invariant's expression calls, transitively — otherwise the
  user's own marker reads a havoc-abstracted return value.
- **Every loop under `--unsigned-overflow-check`**, and a signed loop whose
  weaker bound is observable (a body that asserts, or signed overflow checking
  on). The synthesised guards are themselves instrumented by `goto_check`, so a
  closed form emitted at a watched type would draw overflow claims on arithmetic
  the user never wrote.

Decrementing loops and comparisons other than `<` / `<=` are not recognised. The
restrictions and the design constraint they follow from are documented in
`src/goto-programs/goto_invariant_synthesis.h`.

## Lockstep Invariants under k-Induction (`--lockstep-invariants`)

```sh
esbmc file.c --k-induction --lockstep-invariants
```

The inductive step starts a loop in an arbitrary state, so it does not know that
two variables advance together:

```c
unsigned j = 0, t = 0;
while (s[j] != 0)
{
  j++;
  t += 2;
}
assert(t == 2 * j);
```

With this option ESBMC looks for integers that every path through a loop body
moves by a constant, here `j` by 1 and `t` by 2. It proposes
`t - t0 == 2 * (j - j0)`, where `t0` and `j0` are the values on entry to the loop.
The equality is modulo the width of the variables, so it allows for wrapping.

**An equality is assumed only once it is proved.** Before the first base case the
solver checks that each one holds where the loop is entered and that one iteration
from an arbitrary state preserves it. One that fails is dropped and the others are
checked again without it. The assertions of the program play no part in this check,
and a dropped equality is not reported as a violation. The output has one line:

```
Lockstep invariants: 1 proved, 0 dropped
```

**The loop is not cut.** Only the inductive step uses the equalities. The base case
still unwinds the loop, so it finds the same bugs at the same `k`.

**Assumptions and limits**

- Both variables must be integers of the same width, and named: no pointers, array
  elements, structure members or floating-point variables.
- A loop is skipped when it is entered past its head, or when its body has more than
  1000 instructions.
- The line above counts loops in functions the program may call, which includes
  loops that no execution reaches.
- When the solver gives no answer, every equality is dropped and the run is plain
  k-induction. Bitwuzla and Z3 have 10 seconds for all checks together; other solvers
  have no limit. The symbolic execution before each check has none either.
- The check is at least one more symbolic execution and solver query, which a run
  near its time limit may not afford.
- Nothing is assumed in programs for which the inductive step is disabled, such as
  those that create threads.
- `--interval-analysis` needs `--check-interval-bounds` as well. The option is
  refused with `--k-induction-parallel` and with the options that add loop
  invariants in other ways.

## Synthesising Invariants with a Language Model

```sh
esbmc file.c --llm-invariants --llm-command "ollama run qwen2.5-coder"
```

The flag needs ESBMC built with `-DENABLE_LLM=On`.

`--llm-invariants` asks a language model for the invariants of every loop, not
only affine ones. ESBMC renders the GOTO program as C-like text, with each loop
labelled (`main L1`) and the variables it modifies listed, and asks the model
for one conjunct per line. Each conjunct is attached as its own invariant and
checked with the `--loop-invariant-check` schema: a conjunct that does not hold
when the loop is first reached, or is not preserved by one iteration, is dropped,
and the rest are checked again until all survivors are inductive. The model is
then told which conjuncts were dropped and why, with the loop-head values that
refute each one ([#11635](https://github.com/esbmc/esbmc/pull/11635)), which
are kept, and which assertions are still unproved, and is asked for more. The
rounds stop once no assertion is left unproved, when a real violation is found,
or after `--llm-max-rounds`. The survivors are then attached as loop
invariants, and the final run checks them again with the `--loop-invariant-check` schema and gives
the verdict, so a wrong answer can cost a proof but never fake one. The affine
synthesiser of the previous section does not run under `--llm-invariants`.

```c
#include <assert.h>

unsigned nondet_uint(void);

int main(void)
{
  unsigned n = nondet_uint();
  unsigned i = 0, x = 0, y = 0;

  while (i < n)
  {
    if (i % 2 == 0)
      x++;
    else
      y++;
    i++;
  }

  assert(x + y == n);
  return 0;
}
```

The branch in the body puts this loop out of reach of the affine synthesiser.
With a model that first answers `x + y == i`, a wrong `x == y` and an
unparsable `foo(i)`, the call is rejected before checking, `x == y` is dropped,
the feedback says the assertion is still unproved, and the model adds
`i <= n`:

```
LLM loop invariants: round 1, asking the model
LLM loop invariants: 1 of 2 candidate conjunct(s) are inductive
LLM loop invariants: round 2, asking the model
LLM loop invariants: 2 of 2 candidate conjunct(s) are inductive
Synthesised loop invariants for 1 loop
...
VERIFICATION SUCCESSFUL
```

This run is pinned as `regression/llm/llm_loop_invariant_cegis`, with a
scripted `model.py` standing in for the model.

**The model command.** ESBMC runs `--llm-command` once per round, writes the
conversation to its stdin as `system: ...`, `user: ...` lines ending in
`assistant: `, and reads the answer from its stdout. A non-zero exit, or no
answer within `--llm-timeout` seconds (default 120), skips the round with a
warning. The command is split on spaces without shell quoting, so wrap anything
more involved in a script:

```sh
#!/bin/sh
exec claude -p --model haiku --tools "" --no-session-persistence
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--llm-command cmd` | required | the model command |
| `--llm-timeout s` | 120 | seconds each model query may take |
| `--llm-max-rounds n` | 3 | model queries before the invariants found so far are kept |
| `--verbosity llm:9` | | print each raw model answer |

`--llm-invariants` implies `--synthesise-loop-invariants` and so inherits its
implied options and its conflicts. It synthesises nothing for a program that
can reach `__ESBMC_spawn_thread` or already carries a loop invariant, and
nothing under `--k-induction`, whose transform has already rewritten the loop
heads. Under `--ts-pdr` the surviving invariants are not cut into the program
but become loop-head assumptions that seed PDR
([#11630](https://github.com/esbmc/esbmc/pull/11630)); for PDR's own use of the
model see `--llm-pdr-cti` in [Verification Strategies](/docs/usage#extracting-a-transition-system-experimental).

**Limitation.** A loop the model is not shown, such as one in a hidden library
body or one formed by recursion, is unwound only once while the conjuncts are
checked. A conjunct can then pass that check and fail in the final run, which
reports `FAILED` on the invariant's claim rather than on a reachable bug.

## Loop Frame Rule (`--loop-frame-rule`)

A loop invariant says what stays true across iterations. The **loop frame rule**
adds the complementary claim: which variables the loop is allowed to change.
Variables not listed in `__ESBMC_loop_assigns` are guaranteed to be untouched —
and ESBMC checks this.

```c
int global[8];

int main(void) {
    int i = 0;
    global[5] = 9;

    __ESBMC_loop_invariant(i >= 0 && i <= 4);
    __ESBMC_loop_assigns(i, global[3]);
    while (i < 4) {
        global[3] = i;
        i++;
    }

    /* global[5] is not in loop_assigns: ESBMC can prove it is still 9 */
    __ESBMC_assert(global[5] == 9, "global[5] unchanged");
    return 0;
}
```

Run with:

```bash
esbmc file.c --loop-invariant-check --loop-frame-rule
```

Without `--loop-frame-rule`, the havoc covers the whole of `global`, because
the loop writes into it, so the assertion on `global[5]` is reported
`UNKNOWN`. With the flag, ESBMC snapshots what `__ESBMC_loop_assigns` does not
list before the havoc and assumes it is unchanged afterward, so the run reports
`VERIFICATION SUCCESSFUL`. The flag also checks the clause: a body that writes
a target the clause does not list, such as `global[6]` here, fails with
`assigns compliance: ... not in assigns clause`.

An index that the loop changes, as in `__ESBMC_loop_assigns(i, global[i])`,
names the element at the value `i` has when an iteration starts. Each iteration
may write only the element it names. An element stays unchanged over the loop if
the invariant and the loop condition rule out every iteration that names it:
with the invariant `i >= 0 && i <= 7` and the condition `i < 7`, `global[7]` does.
ESBMC assumes nothing about such an array if it has more than 256 elements, or
if the loop also writes through a pointer, so an assertion about one of its
elements cannot be proved. The check of each iteration still applies.

Both macros must be placed **before the loop**, as statements ending with `;`.
`__ESBMC_loop_assigns` takes one to sixteen targets. More than sixteen fail
with the static assertion `__ESBMC_loop_assigns takes at most 16 targets`. An
empty `__ESBMC_loop_assigns()` is rejected, as a parse error or with
`Function call to non-intrinsic prefixed with __ESBMC`.

> `__ESBMC_loop_assigns` is checked only when `--loop-frame-rule` and
> `--loop-invariant-check` are both given. With `--loop-frame-rule` alone, or
> with `--loop-invariant` (the combined k-induction mode), ESBMC accepts the
> flag without an error, but a write outside the clause is not reported.

## Invariants in correctness witnesses

When a run proves an `__ESBMC_loop_invariant`, discharging both its base case
and its inductive step, the YAML correctness witness written with
`--witness-output-yaml` records it as a `loop_invariant` entry at the loop head
([#10874](https://github.com/esbmc/esbmc/pull/10874)):

```bash
esbmc file.c --loop-invariant-check --witness-output-yaml witness.yml
```

An invariant is left out when either claim was not checked, when the run is
bounded (`--depth`, `--context-bound`, `--partial-loops` or no unwinding
assertions), starts outside `main`, uses `--ir`, or verifies a language other
than C. It is also left out when it is not plain C, that is, integer and Boolean
operators over program variables (floats, pointers and quantifiers are not), or
when it names a variable that another declaration shadows at the loop head.
