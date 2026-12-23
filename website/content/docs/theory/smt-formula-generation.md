---
title: SMT Formula Generation
weight: 10
---

## Overview

ESBMC works by encoding a program's safety properties as an SMT formula and
passing it to an SMT solver [1]. By default, solving happens internally and only the
verification verdict is reported. You can instead ask ESBMC to write the formula
to a file, which is useful for:

- Inspecting how ESBMC encodes a particular program or property
- Feeding the formula to an external SMT solver or analysis tool
- Debugging unexpected verification results

## From program to formula {#ssa}

Symbolic execution walks the GOTO program, inlining calls and unrolling loops
up to the bound, and renames every assignment to a fresh version of its
variable, so the result is in **static single assignment** (SSA) form. After a
branch, a guarded choice (`guard ? x#2 : x#4`) picks the version that reaches
the join point. Each assertion becomes a **verification condition**: the
assignments and assumptions on the paths to it (*C*) and the claim (*P*),
guarded by the condition under which execution reaches it. ESBMC asks the
solver whether *C* ∧ ¬(*P*₁ ∧ … ∧ *P*ₙ) is satisfiable; a model is a
counterexample, and unsatisfiability means no claim fails within the explored
bound. Before encoding, ESBMC simplifies the equation and slices away
assignments the claims do not depend on.

`--show-vcc` prints the result. For

```c
int nondet_int();
struct pt { int x, y; };
int main()
{
  int a = nondet_int();
  struct pt p = {0, 0};
  if (a > 0)
    p.x = a;
  else
    p.x = -a;
  assert(p.x >= 0);
  return 0;
}
```

ESBMC prints (Bitwuzla and Z3 give the same VCCs):

```
assertion p.x >= 0
{-1} main::$tmp::return_value$_nondet_int$1?1!0&0#1 == nondet_symbol(symex::nondet0)
{-2} a?1!0&0#1 == main::$tmp::return_value$_nondet_int$1?1!0&0#1
{-3} goto_symex::guard?0!0&0#1 == a?1!0&0#1 > 0
{-4} p::0?1!0&0#2 == a?1!0&0#1
{-5} p::0?1!0&0#4 == -a?1!0&0#1
{-6} p::0?1!0&0#5 == (goto_symex::guard?0!0&0#1 ? p::0?1!0&0#2 : p::0?1!0&0#4)
|--------------------------
{1} execution_statet::\guard_exec?0!0 => p::0?1!0&0#5 >= 0
```

Lines `{-N}` are the constraints and `{1}` is the claim; `#N` is the SSA
version. The claim fails for `a = -2147483648`, where `-a` overflows.

`p::0` is field `x` of `p` as a variable of its own. By default, symbolic
execution gives each field of a struct object its own SSA name when pointers
reach the object only as a whole or through one member (**field-sensitive
SSA**, [#11957](https://github.com/esbmc/esbmc/pull/11957)), so an update of
one field does not copy the whole struct. It is skipped for programs that may
create threads. With `--no-field-sensitive-ssa`, `p` stays one SSA variable and
each update assigns a whole struct value
(`p?1!0&0#4 == { .x=-a?1!0&0#1, .y=0 }`); the verdict is the same. See the
[usage guide](/docs/usage) for the other cases in which the split is not made.

## Generating a Formula

Use `--smtlib --smt-formula-only --output` to dump the formula in
[SMT-LIB v2](https://smtlib.cs.uiowa.edu/) format without running the solver:

```sh
esbmc file.c --smtlib --smt-formula-only --output formula.smt2
```

`--smtlib` selects the SMT-LIB text backend; `--smt-formula-only` stops ESBMC
after encoding, skipping the solve step.

### Simple programs

ESBMC's simplifier may discharge every property of a trivially safe program
before encoding. It then prints `No VCC remaining, no SMT formula will be
generated for this program` and writes no file. Add `--no-simplify` to keep the
properties in the formula:

```sh
esbmc file.c --smtlib --smt-formula-only --output formula.smt2 --no-simplify
```

For a program with loops, also pass `--unwind N` with a bound that matches its
loops; without it ESBMC unrolls each loop until it exits.

## Solver-Specific Formats

Replace `--smtlib` with a solver flag to get the formula in a format native to
that backend:

```sh
# Z3 native format
esbmc file.c --z3 --smt-formula-only --output formula.smt2

# Bitwuzla native format
esbmc file.c --bitwuzla --smt-formula-only --output formula.smt2

# Similarly: --boolector, --yices, --mathsat, --cvc4, --cvc5
```

The `--smtlib` output is the most portable option — it follows the SMT-LIB v2
standard and is accepted by any compliant solver, including external tools for
which ESBMC has no built-in backend.

## About Formula Size

The generated formula is typically larger than you might expect from the source
code alone. ESBMC models the full memory address space and the lifetimes of
dynamically allocated objects, so a significant portion of the formula captures
pointer-safety bookkeeping rather than program logic.

## Supported SMT Theories

The logic the `--smtlib` backend declares (`(set-logic ...)`) depends on the
arithmetic encoding, not on the program:

| Encoding                | Logic      | Description                                          |
|-------------------------|------------|------------------------------------------------------|
| Bit-vectors (default)   | QF_AUFBV   | Arrays + uninterpreted functions + bit-vectors       |
| Integer/real (`--ir`, `--ir-ieee`) | QF_AUFLIRA | Arrays + uninterpreted functions + integer/real arithmetic |

The `--smtlib` backend lowers floating-point operations to bit-vectors. The
backends with a native floating-point theory use it instead; see
[Supported SMT backends](/docs/usage#smt-backends).

## Integer and real encodings {#ir}

By default ESBMC encodes C integers as bit-vectors of their exact width and
floating-point values in the SMT floating-point theory (or as bit-vectors), so
the formula follows C's fixed-width and IEEE 754 semantics. `--ir` and
`--ir-ieee` encode them with the SMT `Int` and `Real` sorts instead. Both need a
solver with those sorts: ESBMC picks Z3 when no solver is named, rejects
Bitwuzla and Boolector, which are bit-vector-only
(`src/solvers/solve.cpp`, `src/esbmc/parseoptions/command_line_options.cpp`),
and also accepts CVC4, CVC5, Yices and MathSAT
([#11932](https://github.com/esbmc/esbmc/pull/11932) made MathSAT and Yices
sound under both options).

**`--ir`.** Integers are unbounded `Int` values and floating-point values are
`Real` values with exact arithmetic: no wrap-around, no rounding, no overflow to
infinity and no `-0.0`. A property that fails only because of one of these
effects is reported `VERIFICATION SUCCESSFUL`. With Z3, each of the following
gives `VERIFICATION FAILED` in the default encoding and `VERIFICATION
SUCCESSFUL` under `--ir`:

- `unsigned x` with `x > 0`, `assert(x + 1u > x)` (wrap-around);
- `double x` in `(1e16, 2e16)`, `assert(x + 1.0 != x)` (rounding);
- `double x > 1e300`, `assert(!isinf(x * 1e10))` (overflow);
- `a[0] = -0.0; assert(!signbit(a[0]))` (signed zero).

Nondeterministic inputs still start in range: a nondeterministic unsigned
value lies in `[0, 2^width)`, and each element of a nondeterministic array of
at most 1024 integers narrower than 32 bits lies in its type's range
([#12015](https://github.com/esbmc/esbmc/pull/12015),
[#12216](https://github.com/esbmc/esbmc/pull/12216)). Arithmetic results are
not reduced to their width.

A `VERIFICATION SUCCESSFUL` under `--ir` is therefore not a proof for the C
program. `--overflow-check` still adds its claims under `--ir`, so a signed
overflow is reported as a property violation.

**`--ir-ieee`.** Integers of 32 bits or more are unbounded as under `--ir`.
Integers narrower than 32 bits are kept in their type's range: a cast or an
arithmetic result that leaves it is reduced modulo 2^width, while
`--overflow-check` still reads the unreduced value
([#12747](https://github.com/esbmc/esbmc/pull/12747)). Floating-point results
stay `Real` values but follow IEEE 754 more closely
(`src/solvers/smt/fp/ir_ieee_conv.h`):

- each arithmetic result (and `sqrt`, `fma`, and narrowing or int-to-float
  casts, including casts to `_Float16` and `__bf16` and from `long double`) is
  a real inside a rounding enclosure of the exact result, of the same sign, and
  equal to it only when it is provably representable
  ([#11841](https://github.com/esbmc/esbmc/pull/11841),
  [#11846](https://github.com/esbmc/esbmc/pull/11846),
  [#11888](https://github.com/esbmc/esbmc/pull/11888),
  [#12768](https://github.com/esbmc/esbmc/pull/12768)). The rounded value is a
  function of the exact one, so two operations with the same exact result round
  the same way ([#12095](https://github.com/esbmc/esbmc/pull/12095)). Results
  ESBMC treats as representable include integer products and quotients within
  the significand range, `x + x`, scaling by a constant power of two, and sums
  of multiples of 2^-10
  ([#12338](https://github.com/esbmc/esbmc/pull/12338),
  [#12643](https://github.com/esbmc/esbmc/pull/12643),
  [#12372](https://github.com/esbmc/esbmc/pull/12372),
  [#12303](https://github.com/esbmc/esbmc/pull/12303),
  [#12088](https://github.com/esbmc/esbmc/pull/12088)). Single and double
  precision use a per-mode enclosure under a constant rounding mode, and under a
  symbolic one (`fesetround` on some paths) the hull of the round-down and
  round-up enclosures, with overflow and underflow allowed to go either way
  ([#11992](https://github.com/esbmc/esbmc/pull/11992)). Other formats use a
  wider enclosure that holds in every mode
  ([#11969](https://github.com/esbmc/esbmc/pull/11969));
- an exact zero sum or difference gets the sign IEEE 754-2019 6.3 gives it: `-0`
  under round-toward-negative and `+0` otherwise, except that `x + x` keeps the
  sign of a zero `x` ([#11992](https://github.com/esbmc/esbmc/pull/11992)).
  Unary operations, `/`, `sqrt` and `remainder` also give a zero result its
  IEEE 754 sign for `float` and `double`
  ([#12023](https://github.com/esbmc/esbmc/pull/12023),
  [#12745](https://github.com/esbmc/esbmc/pull/12745));
- a result past the largest finite value saturates to an infinity, represented
  by a sentinel magnitude above every finite value, and an infinite operand
  propagates ([#11953](https://github.com/esbmc/esbmc/pull/11953));
- NaN and `-0.0` are tracked by side predicates; comparisons with a NaN operand
  are false (`!=` is true). Stored in a struct member or an array element, they
  are kept through sentinel values
  ([#11960](https://github.com/esbmc/esbmc/pull/11960),
  [#11965](https://github.com/esbmc/esbmc/pull/11965)).

The three floating-point examples above give `VERIFICATION FAILED` under
`--ir-ieee`, as in the default encoding. The 32-bit `unsigned` one still gives
`VERIFICATION SUCCESSFUL`, because 32-bit and wider integers do not wrap; the
same check on an `unsigned char` (`c == 255`, `c = c + 1`, `assert(c != 0)`)
gives `VERIFICATION FAILED`, as in the default encoding. NaN and the sign of
zero are kept through heap stores, unions and `memcpy` (the
`regression/ir-ra/ra-nan-through-heap` and `ra-neg-zero-through-heap` tests
pass). The floating-point model is still not bit-exact: it is an enclosure of
the IEEE 754 result. A `VERIFICATION SUCCESSFUL` under `--ir-ieee` is therefore
not a proof for a C program that relies on wrap-around of integers 32 bits or
wider.

## References

[1] Lucas C. Cordeiro, Bernd Fischer, João Marques-Silva: *SMT-Based Bounded
Model Checking for Embedded ANSI-C Software.* IEEE Trans. Software Eng.
38(4):957–974, 2012. [doi:10.1109/TSE.2011.59](https://doi.org/10.1109/TSE.2011.59)
