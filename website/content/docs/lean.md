---
title: Lean Translation (Experimental)
weight: 13
---

`--goto2lean` prints the GOTO program that ESBMC builds from your source file as
Lean 4 definitions, together with a theorem stating that no ESBMC assertion
fails. Lean can then prove or refute that theorem, with automation or with a
proof written by you or by an LLM, and its kernel checks the result.

The translation works on the GOTO program, so it serves every front end that
produces one; it has been tested with C, C++ and Python.

{{< callout type="warning" >}}
This is a prototype. It covers a small fragment of programs (see
[What is supported](#what-is-supported)) and rejects everything else with an
error rather than translating it approximately.
{{< /callout >}}

## Getting started

You need [Lean 4](https://lean-lang.org/) (tested with 4.35 and 4.37). The
generated file imports only Lean core, so no Lake project or Mathlib is
required.

```c
#include <assert.h>
unsigned nondet_uint(void);

unsigned mid(unsigned lo, unsigned hi) { return (lo + hi) / 2; }

int main(void) {
  unsigned lo = nondet_uint(), hi = nondet_uint();
  __ESBMC_assume(lo <= hi);
  unsigned m = mid(lo, hi);
  assert(lo <= m && m <= hi);
  return 0;
}
```

```bash
esbmc mid.c --goto2lean --output mid.lean
lean mid.lean
```

Lean reports a counterexample to the theorem, as ESBMC reports one to the
assertion (`lo + hi` wraps around). With Lean 4.37:

```
mid.lean:30:12: error: The prover found a counterexample, consider the following assignment:
hi✝ = 2147483648#32
lo✝ = 2147483648#32
```

(The `✝` marks names that Lean introduced itself. The values can differ
between Lean versions.)

With `return lo + (hi - lo) / 2;` instead, `lean mid.lean` prints nothing: the
theorem is proved.

Without `--output`, the translation goes to standard output. `--function name`
translates from another entry function; its parameters become universally
quantified in the theorem.

## What the translation means

Each function `f(args)` becomes `def f args (post : R → Prop) : Prop`: the
weakest precondition under which every assertion in `f` holds and `post` holds
of its result.

| GOTO instruction | Lean |
|---|---|
| nondeterministic value, uninitialised declaration | `∀ x : T, …` |
| `ASSUME c` | `c → …` |
| `ASSERT c` | `c ∧ …` |
| assignment | `let x := e; …` |
| call | `f args (fun r => …)` |
| branch | `(c → …) ∧ (¬c → …)`, with a shared join point |
| loop | a separate `coinductive_fixpoint` definition |

The generated theorem, `main_safe : Prog.main (fun _ => True)`, states
**partial correctness**: no assertion fails on any terminating execution.
Loops are greatest fixpoints, so the theorem says nothing about termination.

The assertions include ESBMC's own checks, which it inserts into the GOTO
program: array bounds, division by zero, and arithmetic overflow when you pass
`--overflow-check` or `--unsigned-overflow-check`. Fixed-width integers become
Lean `BitVec`s with C's wraparound, and `/` and `%` follow ESBMC's SMT encoding,
including the result for a zero divisor.

## Proving the theorem

For programs without loops, whose only quantifiers are asserted `∀`s, the
generated proof is automatic:
it unfolds the definitions and calls `bv_decide`, which either proves the
theorem or prints a counterexample.

For a program with a loop, the theorem ends in `sorry`: the proof needs a loop
invariant. Each loop definition comes with a coinduction principle; apply it
with the invariant and let `bv_decide` discharge the rest. For this program:

```c
#include <assert.h>
unsigned nondet_uint(void);

int main(void) {
  unsigned n = nondet_uint();
  unsigned s = 0, i = 0;
  while (i < n) {
    s++;
    i++;
  }
  assert(s == n);
  return 0;
}
```

the translation defines `Prog.main_loop1` over `n`, `s` and `i`. Replacing the
generated theorem with this one, which uses the invariant `s = i ∧ i ≤ n`,
makes `lean` accept the file:

```lean
theorem main_safe : Prog.main (fun _ => True) := by
  intro n
  simp only []
  apply Prog.main_loop1.coinduct n _ _ (fun s i => s = i ∧ i ≤ n)
  · intro s i h
    simp only [and_true] at *
    bv_decide
  · bv_decide
```

A wrong invariant is refuted with a concrete counterexample, which makes this a
natural place for an LLM to propose an invariant and for Lean to check it.
An asserted `∀` (`__ESBMC_forall`), alone or in a conjunction, is proved
automatically: the script introduces the bound variable and `bv_decide` decides
the rest. An `∃` (`__ESBMC_exists`) needs a witness, and a quantifier in an
assumption, a branch condition or under a negation needs an instantiation, so
those goals also end in `sorry`.

## Unbounded integers

With `--ir`, integers become Lean's unbounded `Int`, matching ESBMC's
integer encoding, and the generated proof uses `omega` instead of `bv_decide`.
This is the mode to use for Python, whose integers do not overflow:

```bash
esbmc mid.py --function check --ir --goto2lean --output mid.lean
```

In this mode bitwise operators, shifts and overflow checks are rejected, and
so is division by a variable when `--no-div-by-zero-check` is given.

## What is supported

- `_Bool` and fixed-width integers, assignments, structured `if`/`else`,
  loops (without nested loops or calls inside them), early returns and
  non-recursive calls.
- Quantifiers in assertions and assumptions. Only an asserted `∀` is proved
  automatically; the rest end in `sorry`.
- Calls to functions without a body: their result becomes nondeterministic.
- `sizeof`, translated to the size the front end computed (#10693).

Rejected with `ERROR: goto2lean: unsupported …`: arrays, pointers, structs,
floating point, global variables, recursion, `printf`, ESBMC intrinsics,
unstructured jumps, `--stack-limit` and `--total-stack-limit`, operators whose
operands have another width (as in a shifted `_BitInt`), and assertions,
dereferences, memory operations (`new`, `free`, `realloc`) or calls to
functions without a body in code that runs before or after the entry function
(C++ static constructors and destructors, Python module-level code). In Python, put the logic
in a function, select it with `--function`, and give the function a return
type other than `None`.

## Soundness proof

`src/goto2lean/lean` holds a GOTO semantics written in Lean, a weakest
precondition `wp` over it, and two theorems: a program whose `wp` holds fails no
assertion (`safe_of_wp`), and with forward jumps only, `wp` holds of every such
program (`safe_iff_wp`). Run `lake build` there to check them.

`not_safeFrom_iff_run` shows that an executable interpreter reaches a failure
under some choice of nondeterministic values exactly when there is one.

`lake exe conformance` writes the `regression/goto2lean/spec_*` programs, in
which ESBMC checks specified operator values on edge-case operands. With
constant operands (`spec_folded`) ESBMC's simplifier folds what it can and
leaves the rest to the solver; the other programs keep the operands unknown to
it. Implication and signed division overflow are not checked.

### Proving a program with it

Add `--goto2lean-program` to print the entry function as a `Goto.Program`, the
data type those theorems are about, instead of as Lean functions:

```bash
esbmc mid.c --goto2lean --goto2lean-program --output mid.lean
cd src/goto2lean/lean && lake build && lake env lean /path/to/mid.lean
```

The generated theorem is `Safe Prog.prog`: no execution under the Lean semantics
fails an assertion. Its proof applies `safe_of_wp` and leaves the rest to
`bv_decide`, so the translation from GOTO to a Lean proposition is itself proved.
What remains trusted is ESBMC's front end and GOTO passes, the inliner, the
printer (`goto2lean_program.cpp`), the semantics in `Goto/Semantics.lean`, and
what Lean itself trusts, which for `bv_decide` includes its compiler.

When an assertion can fail, Lean prints a counterexample or "The original goal
was reduced to False". A `(kernel) deterministic timeout` or `deep recursion
detected` means the program is too large for this proof, not that it is unsafe.

This form supports less than plain `--goto2lean`:

- Calls are inlined, so a call to a `noexcept` function is rejected.
- `--ir`, quantifiers and `!=` on `_Bool` operands are rejected.
- A program with a loop is printed, but its theorem ends in `sorry`: `wp` treats
  a loop as unprovable.
- The proof explores each path separately, so its cost grows exponentially with
  the number of consecutive branches. Eight `if`s in a row took about 10 seconds
  and ten ran out of time. Of straight-line programs, 40 additions took about 14
  seconds and 80 ran out of time.

What plain `--goto2lean` prints is still not covered by the proof. Neither form
says anything about termination.

## Exit status

| Status | Meaning |
|---|---|
| 0 | The Lean file was written. |
| 1 | The program is outside the supported fragment, or the output file could not be written. |
| 6 | ESBMC failed before translating (for example, a parse error). |

On any failure, an earlier file at the `--output` path is removed, so a stale
proof is never left behind.
