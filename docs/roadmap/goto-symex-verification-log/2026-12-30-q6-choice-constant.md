# The int-to-pointer fold, bounded by a `?:` or a held condition compared with 1

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a value a negated test
  excludes" (`2026-12-29-q6-negated-test.md`), whose first remaining shape this
  closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, 4 cores,
master `a49885632`.

`(int *)((uintptr_t)g + 4 * i)` under `int in = i < 16; if (in == 1)` still built
the chain of casts: `tested_value` read a `?:`, or a condition held in an `int`,
only when it was compared with a zero on the right. It now reads a comparison by
`==` or `!=` with any constant, on either side.

Folding now, each with the chain on master: `(k ? i < 4 : i < 9) == 1` and `!= 1`,
the same held in an `int`, `1 ==` and `0 !=` on the left, and a status code, `int
rc = i < 9 ? 1 : -1; if (rc == 1)`.

Probe: C blocks of `int in = c ? i < 4 : i < 9; if (in == 1) s += *(int
*)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789 ||
nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.737 / 0.007 | 0.204 / 0.001 |
| 8 | 5.327 / 0.012 | 2.218 / 0.002 |
| 16 | 35.528 / 0.023 | 10.430 / 0.003 |

More tests now count as holding a `?:`, and `narrow_by_arm` ignored such a test
whole, so `t = c ? d : 3; v = (i < 4 && t == 5) ? 7 : 0; if (v)` lost the fold it
has on master. It now ignores only the conjuncts that hold a `?:`.

Where nothing folds, 200 ASSUMEs `(i == 1000 + k ? 2 : (i <= 1000 + k && c != k))
== 1 || c == k` with five stores take 0.053 s of symex against 0.025 s on master,
two runs each.

`q6_choice_constant_formula` has `int_to_ptr` on master and none with the change;
it also fails when a test is ignored whole. `q6_choice_constant{,_fail}` pin
verdicts and pass both ways. `_differs_fail`, `_held_fail` and `_arm_fail` each
turn `SUCCESSFUL` under one mutation: the comparison of a constant arm reversed,
the sense of a held condition reversed, and a held condition compared with 2 read
as the opposite of what it is. All six give the same results under both solvers.

300 random programs over such conditions, half under each solver, give the same
verdict on both binaries, and the 120 whose index stays inside the array agree
with their value computed over a set of inputs that covers every constant used. 51
newly fold and none loses its fold.

`ctest -R 'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 852, 7 skipped.

The 1,024 unit tests pass (the Python frontend was not built), and the 311
`esbmc/` tests named `q5_`, `q6_` or `path_guard` pass with `--z3` appended.
`ctest -L '^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 420
s: 2,175 pass and eight fail, all eight on master too. Six need Boolector (not
built here); `github_302` and `all_witnesses_vla_unsat_fail` exceed the cap.
Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain: a nested choice whose other arms all differ from the constant,
`i < 9 ? 5 : c ? 2 : -1` compared with 5, because only a constant arm counts as
false; a held condition that is ordered, `in > 0`; and an index bounded inside a
sum or a product, `i + n < 16` with `n >= 0`. Next run: the first of these.
