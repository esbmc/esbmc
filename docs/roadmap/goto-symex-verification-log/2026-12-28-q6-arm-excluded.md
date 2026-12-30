# The int-to-pointer fold, bounded by a value excluded in one arm

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a variable with an excluded
  value" (`2026-12-27-q6-excluded-relation.md`), whose first remaining shape this
  closes

Linux x86-64, Release, Bitwuzla and Z3, Ubuntu 24.04, LLVM 18, 4 cores, master
`3e11afdb5`.

`(int *)((uintptr_t)g + 4 * i)` under `(i <= 16 && i != 16) || i == 3` still
built the chain of casts: a value excluded in one arm of a disjunction did not
narrow the range that arm contributes. `narrow_by_arm` now cuts it off, also for
the test of a `?:`. An arm starts from the range found so far, so an arm can
exclude an end that a condition outside it gives.

Folding now: that shape with its arms in either order, negated or nested in an
arm; `(j != 0 && j <= 16) || j == 3` with the index `j - 1`; `k <= 16 && ((k !=
16 && c) || k == 3)`; and `m != 16 ? m <= 16 : 0`.

Probe: C blocks of `int i; if (i >= 0 && ((i <= 16 && i != 16) || i == 3)) s +=
*(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s !=
123456789 || nondet_int()` asserted, `--no-pointer-check --no-bounds-check
--no-align-check --no-slice`, "Runtime decision procedure", one run each, master
/ change; `VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.780 / 0.007 | 0.596 / 0.001 |
| 8 | 5.416 / 0.013 | 2.302 / 0.002 |
| 16 | 41.611 / 0.025 | 15.272 / 0.004 |

Where nothing folds, one ASSUME of 200 arms `i <= 1000 + k && i != 1000 + k && c
!= k` with five stores takes 0.052 to 0.053 s of symex on master and 0.054 to
0.056 s with the change, three runs each.

`q6_arm_excluded_formula` has `int_to_ptr` on master and none with the change,
and fails its regex on master; `q6_arm_excluded{,_fail}` pass both ways.
`q6_arm_excluded_{other,choice,outer}_fail` turn `SUCCESSFUL` when a value one
arm excludes is kept for the other arm, or when the first arm's upper bound is
applied outside it; `_choice_fail` also when the test of a `?:` counts in both
arms. All six give the same results under both solvers.

560 random programs over such conditions, half under each solver, give the same
verdict on both binaries, and the 349 whose index stays inside the array agree
with their value computed over every input; 60 newly fold and none loses its
fold.

The 1,114 unit tests pass, and the 294 `esbmc/` tests named `q5_`, `q6_` or
`path_guard` pass with `--z3` appended. `ctest -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 929, 7 skipped. `ctest -L
'^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 560 s: 2,679
pass and 10 fail. Seven need Boolector (not built here) and `github_12417_cone`
exceeds the cap on master too. `github_2335_1` and `github_9429` exceeded it under
that load only: they take 37 to 39 s on master, and the SMT-LIB text of their
first formula is the same with the change.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain: a value excluded by the negated test of a `?:`, `u == 16 ? 0 :
u <= 16`, since `collect_excluded` does not read a negation; a `?:` compared with
1, or with the zero on the left; and an index bounded inside a sum or a product,
`i + n < 16` with `n >= 0`. Next run: the first of these.
