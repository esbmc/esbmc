---
title: Intermediate Algorithms
---

Each phase of ESBMC produces an intermediate artifact that later phases, and
the algorithms on this page, work on:

- the GOTO program, produced by the frontend;
- the SSA steps, produced by symbolic execution;
- the SMT formula, produced from the SSA steps.

# GOTO Programs

## Abstract Interpretation (`goto-programs/abstract-interpretation/ai.h`)

- Interval Analysis
- Static Analysis (it is defined in the terms of AI).

## Static Analysis

- Value Set Analysis

## GOTO Functions Algorithm (`goto-programs/goto_functions_algorithm.h`)

![classgoto__functions__algorithm](https://user-images.githubusercontent.com/8601807/195880520-f4d333c4-a0f9-4fca-8645-c3d329f23d09.png)

Passes built on `goto_functions_algorithm` include:

- Goto Contractor (`goto_contractort`)
- Loop unrollers (`unsound_loop_unroller`, `bounded_loop_unroller`,
  `apply_intrinsic_unroller` in `loop_unroll.h`)
- Mark declarations or parameters as nondeterministic (`mark_decl_as_non_det`,
  `assign_params_as_non_det`)
- Common subexpression elimination (`goto_cse`, `--gcse`)
- Opt-in checks: dead stores, excessive allocation, unchecked return values and
  uninitialised variables (`goto_check_dead_store`,
  `goto_check_excessive_alloc`, `goto_check_unchecked_return`,
  `goto_check_uninit_vars`)

## Other GOTO algorithms

Several other passes are independent functions rather than
`goto_functions_algorithm` subclasses:

- Add Race Assertions (`add_race_assertions.h`)
- Goto Check (`goto_check.h`)
- Goto Inline (`goto_inline.h`)
- Goto K-Induction (`goto_k_induction.h`)
- Goto Loops (`goto_loops.h`)
- Remove No-ops (`remove_no_op.h`)
- Remove Unreachable (`remove_unreachable.h`)

# SSA Algorithms

ESBMC processes the SSA steps produced by symbolic execution with a sequence of
passes built on the `ssa_step_algorithm` base class
(`src/goto-symex/equation/ssa_step_algorithm.h`).

## Algorithm Architecture

1. **Base interface.** Every pass derives from `ssa_step_algorithm`, which
   provides:
   - virtual methods per SSA step type (`run_on_assignment`, `run_on_assert`,
     and so on);
   - `ignored()`, the number of steps the pass removed;
   - `run()`, which processes the SSA steps.

2. **Registration.** The `bmct` constructor (`src/esbmc/bmc.cpp`) adds the
   passes the options select, in this order:
   - the `--partial-order` memory model, under `--partial-order`;
   - `assertion_cache`, unless `--no-cache-asserts`, `--forward-condition`,
     `--k-induction` or `--ltl` is given;
   - `symex_slicet`, or `simple_slice` under `--no-slice`;
   - `symmetry_breakingt`, unless `--no-symmetry-breaking` is given;
   - `ssa_features`, under `--ssa-features-dump`.

## Key SSA Algorithms

### 1. Assertion caching

`assertion_cache` (`src/util/ssa/cache.h`) drops an assertion that an earlier
one in the same equation implies: the same claim under the same guard, or,
outside `--multi-property` and `--check-vacuity`, under a subset of its guard
conjuncts. The cache lasts for one equation only.

### 2. Program slicing

- `symex_slicet` removes assignments that no remaining assertion depends on.
- `simple_slice` is used under `--no-slice`: it removes only the steps after
  the last assertion (`src/goto-symex/equation/slice.cpp`).

### 3. Symmetry breaking

`symmetry_breakingt` (`src/goto-symex/equation/symex_symmetry.h`) recognises
`lhs = ite(cond, t, e)` maximum and minimum idioms and adds the bounds they
imply (`t <= lhs` and `e <= lhs` for a maximum) as assumptions. The bounds
follow from the definition, so they do not change satisfiability;
floating-point values are excluded because comparisons with NaN are not a
total order.

### 4. SSA feature analysis

`ssa_features` detects features such as non-linear operations, bitwise
operations, arrays and structs. It is not part of the standard pipeline and
runs only under `--ssa-features-dump`.

## Algorithm Execution

During verification, the passes run in sequence over the SSA steps, in the
order above.
