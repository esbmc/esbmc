# The int-to-pointer fold, bounded by a variable with an excluded value

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a `?:` used as a condition"
  (`2026-12-25-q6-choice-bound.md`), whose excluded-value shape this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4
cores, master `54f88c953`.

`(int *)((uintptr_t)g + 4 * i)` under `n <= 17 && n != 17 && i < n` still built
the chain of casts. `assumed_bound` cut the excluded values off the range of the
index only, not off that of a variable the index is compared with.
`narrow_by_assumptions`, which both use, now does it. `collect_excluded` also
reads a conjunction, which is how `narrow_by_arm` assumes an arm, so the shape
folds inside an arm of a disjunction too.

Folding now: that shape; `m >= -1 && m != -1 && i >= m`; two excluded values, `n
<= 18 && n != 17 && n != 18`; `(n <= 17 && n != 17 && i < n) || i == 3`; and `n
<= 17 && ((n != 17 && i < n) || i == 3)`.

Probe: C blocks of `int n, i; if (n <= 17 && n != 17 && i >= 0 && i < n) s +=
*(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s !=
123456789 || nondet_int()` asserted, `--no-pointer-check --no-bounds-check
--no-align-check --no-slice`, "Runtime decision procedure", one run each, master
/ change; `VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.935 / 0.009 | 0.516 / 0.002 |
| 8 | 3.659 / 0.016 | 2.108 / 0.002 |
| 16 | 55.716 / 0.022 | 19.813 / 0.003 |

Where nothing folds, 30 casts under 435 ASSUMEs `x_a <= x_b && x_a != k` take
0.029 to 0.044 s of symex on master and 0.026 to 0.028 s with the change, three
runs each.

`q6_excluded_relation_formula` has `int_to_ptr` on master and none with the
change, and fails its regex on master; `q6_excluded_relation{,_fail}` pass both
ways. Each of these turns `SUCCESSFUL` under one mutation, and no other test of
the group does: `q6_excluded_relation_either_fail` when a value excluded in one
arm of a disjunction counts, `_inside_fail` when any excluded value lowers the
upper bound, and `_low_fail` when any raises the lower one. All six give the same
results under both solvers.

160 random programs over such conditions, half under each solver, give the same
verdict on both binaries, and the 96 whose index stays inside the array agree
with their value computed over every input; 15 newly fold and none loses its
fold. A path whose condition contradicts itself can lose its fold, as `n <= 1 &&
n != 1 && i < n && i >= 0` over `int` does: the range of `i` comes out empty.

The 1,111 unit tests pass, and the 281 `esbmc/` tests named `q5_`, `q6_` or
`path_guard` pass with `--z3` appended. `ctest -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 1,021, 2 skipped. `ctest -L
'^esbmc/$' -j3` in random order with a 45 s per-test cap, cut after 570 s: 2,158
pass and seven fail, all seven on master too. Six need Boolector (not built
here); `shufflevector_nonconstant` is the exception §15 M9 (R154) records.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain: an index with a value excluded in one arm only, `(i <= 16 &&
i != 16) || i == 3`, since an arm's own exclusions do not narrow the range it
contributes; and `n <= m && m <= 16 && (i < m || i < n)`, because a symbol is
followed once per query. Next run: the first of these.
