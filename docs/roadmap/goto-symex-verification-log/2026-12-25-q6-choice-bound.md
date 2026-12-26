# The int-to-pointer fold, bounded by a `?:` used as a condition

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by the arm of a disjunction"
  (`2026-12-25-q6-arm-bound.md`), whose first remaining shape this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `6a566f929`.

`(int *)((uintptr_t)g + 4 * i)` under `n <= 16 ? i < n : i == 3` still built the
chain of casts, because `narrow_by_condition` skipped a `?:`. It now reads `c ? a
: b` as `(c && a) || (!c && b)`, with `c` or `!c` assumed in its arm, also when
negated and in the form C gives it, `(c ? (int)a : (int)b) != 0`. An arm that is
0 adds nothing to the range.

Folding now: that shape in a branch, an `else` and an ASSUME; `!(k ? i >= 4 : i
>= 9)`; `k ? i < 4 : 0`; `i > 15 ? 0 : m`; a `?:` in an arm; and the C++ `bool`
form.

Both arms read their test, so a first version took time exponential in the depth
of a `?:` nested in the test: 6.8 s of symex at depth 12 against 0.002 s on
master. A test that holds a `?:` is therefore not used, only its arms; depth 200
takes 0.07 s against 0.05 s.

Probe: C blocks of `int n, i; if (i >= 0 && (n <= 16 ? i < n : i == 3)) s +=
*(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s !=
123456789 || nondet_int()` asserted, `--no-pointer-check --no-bounds-check
--no-align-check --no-slice`, "Runtime decision procedure", one run each, master
/ change; `VERIFICATION SUCCESSFUL` all sixteen. The two master runs at C = 16
ran side by side, the others alone:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 2 | 0.135 / 0.005 | 0.045 / 0.001 |
| 4 | 0.511 / 0.006 | 0.447 / 0.001 |
| 8 | 3.337 / 0.010 | 1.752 / 0.002 |
| 16 | 31.711 / 0.021 | 8.117 / 0.003 |

The cost where nothing folds is quadratic: one ASSUME of a chain `n_0 <= 100 ? i
< n_0 : n_1 <= 101 ? i < n_1 : ... : i` of 100 / 200 tests, with five stores,
takes 0.32 / 1.22 to 1.27 s of symex against 0.016 / 0.03 s on master, three runs
each.

`q6_choice_bound_formula` has `int_to_ptr` on master and none with the change,
and fails its regex on master; `q6_choice_bound{,_fail}` pass both ways. Each of
these turns `SUCCESSFUL` under a mutation: `q6_choice_bound_test_fail` when `c`
is assumed in both arms, `_after_fail` when a test is still assumed after its
arm, `_negated_fail` when the negation is not passed to the arms,
`_true_arm_fail` when a nonzero arm counts as false, and `_value_fail` when a
comparison with 1 counts as one with 0. `q6_choice_bound_deep` gives no verdict
in 15 s with the exponential version. All nine give the same results under both
solvers, and with the `q6_disjunction_*` tests they reach every line the change
adds.

240 random programs over `?:` conditions, half under each solver, give the same
verdict on both binaries, and the 78 whose index stays inside the array agree
with their value computed over a range of inputs; 23 newly fold and none loses
its fold. One shape does lose it: `i <= 4 && (i != 7 ? 0 : k)` contradicts itself,
so the range comes out empty.

The 1,105 unit tests pass, and the 290 `esbmc/` tests named `q5_`, `q6_`,
`path_guard` or `intptr` pass with `--z3` appended. `ctest -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 1,012, 7 skipped.
`ctest -L '^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 570
s: 2,733 pass and 11 fail, all 11 on master too. Eight need Boolector (not built
here); `builtin_clzg_ctzg`, `bundled_headers_from_vfs` and
`irep2_only_va_binds_by_reference_c23` are failures earlier entries record.

Not done: SV-COMP, the full corpus, the Mode C proof. Still building the chain: a
`?:` held in a variable (`_Bool b = k ? i < 4 : i < 9; if (b)`), one compared
with 1, one with the zero on the left (`0 != (k ? ...)`), `i < n` with `n <= 17
&& n != 17`, since an excluded value narrows only the index itself, and `i < m ||
i < n` with `n <= m` and `m <= 16`, because a symbol is followed once per query.
Next run: the excluded value.
