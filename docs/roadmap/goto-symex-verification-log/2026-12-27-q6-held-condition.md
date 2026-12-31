# The int-to-pointer fold, bounded by a condition held in a variable

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a `?:` used as a condition"
  (`2026-12-25-q6-choice-bound.md`), whose first remaining shape this closes

Linux x86-64, Release, Bitwuzla and Z3, Ubuntu 24.04, LLVM 18, 4 cores, master
`5600be7cd`.

`(int *)((uintptr_t)g + 4 * i)` under `_Bool b = k ? i < 4 : i < 9; if (b)` still
built the chain of casts, and so did a plain `int in = i >= 0 && i < 16; if (in)`
and a helper that returns the condition. `is_stable_value` kept no definition of
a variable that holds a comparison, `!`, `&&` or `||`; it now does, so the path
conditions name the comparison. `narrow_by_condition` also reads the form an
`int` holder gives, `(int)c != 0`, and its negation.

Two folds that master has were lost by this alone, and are kept:

- A definition too large once its variables are expanded was dropped. The
  right-hand side is now recorded as it is, if that fits the same limit.
- `int n = b ? x : y` now stands for a `?:`, and `operand_bound` gave such an
  operand a bound only if it had both. It now also reads the conditions on it,
  as it does for a symbol.

Probe: C blocks of `int k, i; _Bool b = k ? i < 4 : i < 9; if (i >= 0 && b) s +=
*(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s !=
123456789 || nondet_int()` asserted, `--no-pointer-check --no-bounds-check
--no-align-check --no-slice`, "Runtime decision procedure", one run each, master
/ change; `VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.497 / 0.006 | 0.718 / 0.001 |
| 8 | 3.596 / 0.012 | 2.414 / 0.002 |
| 16 | 26.367 / 0.022 | 10.697 / 0.003 |

The cost where nothing folds, symex time, three runs each: 30 stores after 200
ASSUMEs of a held disjunction of two conjunctions take 0.12 s against 0.04 s on
master; 30 stores under all 435 `x_a <= x_b` of 30 variables `x = y * 3 + 1` take
14.1 to 14.8 s against 12.6 to 12.9 s.

`q6_held_condition_formula` has `int_to_ptr` on master and none with the change.
`q6_held_condition_kept_formula` passes on master and fails without the two
repairs above. `q6_held_condition_negated_fail` turns `SUCCESSFUL` when the
negation of a held condition is dropped. `q6_held_condition{,_fail}`,
`_arm_fail` and `_stale_fail` pin verdicts and pass both ways. All give the same
results under both solvers.

300 random programs over held conditions, half under each solver, give the same
verdict on both binaries, and the 295 whose verdict a run over every input
settles agree with it. 36 newly fold and seven lose their fold, all seven in code
no input reaches, where the range comes out empty. 480 more, run before the two
repairs, also agree.

The 1,112 unit tests pass. `ctest -R
'q6_|q5_|q1_|q3_|/assume|intptr|uintptr|github_9221|simplif|pointer_arith|path_guard|ternary|conditional|choice'`
less the Python, numpy, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 613. The 301 `esbmc/` tests
named `q1_`, `q3_`, `q5_`, `q6_`, `path_guard` or `intptr` pass under Z3. `ctest
-L '^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 585 s:
3,449 pass and 12 fail, all 12 on master too, because they need Boolector (not
built here). `ctest -L '^python/$'` in random order, cut after 400 s: 1,305 pass,
none fails.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain: a `?:` compared with 1, one with the zero on the left (`0 !=
(k ? ...)`), and `i < m || i < n` with `n <= m` and `m <= 16`, because a symbol is
followed once per query. Next run: the last of these.
