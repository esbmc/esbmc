# The int-to-pointer fold, bounded by a nested `?:` that differs from the constant

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a `?:` or a held condition
  compared with 1" (`2026-12-30-q6-choice-constant.md`), whose first remaining
  shape this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `df153f9ba`.

`(int *)((uintptr_t)g + 4 * i)` under `int code = i < 9 ? 5 : c ? 2 : -1; if (code
== 5)` still built the chain of casts: `arm_condition` found an arm false only
when it was a constant, so the second arm, a `?:` of constants that all differ
from 5, counted as one that may hold for any `i`. It is now false when no constant
in the nest satisfies the comparison.

Probe: C blocks of `int rc = i < 9 ? 5 : c ? 2 : -1; if (rc == 5) s += *(int
*)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789 ||
nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.569 / 0.007 | 0.829 / 0.001 |
| 8 | 4.676 / 0.013 | 2.718 / 0.002 |
| 16 | 46.956 / 0.024 | 16.332 / 0.003 |

The nest is walked again at each of its levels, so the cost is quadratic in the
depth when the match is last. For a `?:` of depth N written in the `if`, with five
stores and nothing that folds, symex takes, median of three, master / change:
N = 50 0.036 / 0.040 s; N = 100 0.062 / 0.081 s; N = 200 0.135 / 0.252 s. Building
the condition of each arm instead of walking its constants took 3.0 s at N = 200
and was not kept.

`q6_nested_choice_formula` has `int_to_ptr` on master and none with the change.
`q6_nested_choice{,_fail}` pin verdicts and pass both ways. `_leaf_fail` turns
`SUCCESSFUL` when one arm of the nest is enough to call it false, and
`_differs_fail` when the sense of the comparison is reversed. All five give the
same results under both solvers.

600 random programs over nested choices, half under each solver, give the same
verdict on both binaries, and all agree with the verdict computed over a set of
inputs that covers every constant used. 26 newly fold and 14 lose their fold, all
14 in code no input reaches, where the range comes out empty. Keeping the range
when both arms are false was tried on 500 more: it lost three folds in reachable
code and was not kept.

`ctest -R 'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 859, 2 skipped. The 1,025
unit tests pass (the Python frontend was not built), and the 316 `esbmc/` tests
named `q5_`, `q6_` or `path_guard` pass with `--z3` appended. `ctest -L '^esbmc/$'
-j4` in random order with a 45 s per-test cap, cut after 480 s: 2,209 pass and 12
fail, all 12 on master too. Six need Boolector (not built here); `github_302`,
`github_12417_cone` and `cbrtl_double_range` exceed the cap; and
`bundled_headers_from_vfs`, `irep2_only_va_binds_by_reference_c23` and
`shufflevector_nonconstant` were not investigated.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain, all on master too:

- A status code set by `if`/`else`, `if (i < 9) code = 5; else code = -1;`, with
  `if (code == 5)`. This is the most common way to write one.
- A cast or a sum of a `?:`, `long code = i < 9 ? 5 : -1`, also for `unsigned char`
  and an `enum`.
- Two values excluded at once, `out != 3 && out != 4`, and a nest with a held
  condition in it, `c ? d > 0 : -1`.
- An ordered held condition, `in > 0`; and an index bounded inside a sum or a
  product, `i + n < 16` with `n >= 0`.

Next run: the first of these.
