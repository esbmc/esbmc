# The int-to-pointer fold, bounded by a value a negated test excludes

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a value excluded in one
  arm" (`2026-12-28-q6-arm-excluded.md`), whose first remaining shape this closes

Linux x86-64, Release, Bitwuzla and Z3, Ubuntu 24.04, LLVM 22.1.6, 4 cores,
master `7e54bed2d`.

`(int *)((uintptr_t)g + 4 * i)` under `i == 16 ? 0 : i <= 16` still built the
chain of casts: the second arm holds under `!(i == 16)`, and `collect_excluded`
read neither a negation nor a condition held in an `int`, `(int)c == 0`. It now
reads both, with the helpers `narrow_by_condition` uses for them.

Folding now: that shape; `(i == 16 || i == 17) ? 0 : i <= 17`; `!(i == 16 ? 1 : i
> 16)`; `i == 0 ? 0 : i <= 16` with the index `i - 1`; and `int t = i == 16; if (i
<= 16 && !t)`.

Probe: C blocks of `unsigned i; if (i == 16 ? 0 : i <= 16) s += *(int
*)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789 ||
nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.302 / 0.005 | 0.201 / 0.001 |
| 8 | 2.762 / 0.010 | 1.841 / 0.001 |
| 16 | 29.506 / 0.016 | 16.651 / 0.002 |

Where nothing folds, one ASSUME of 200 arms `i == 1000 + k ? 0 : (i <= 1000 + k
&& c != k)` with five stores takes 0.059 to 0.060 s of symex on both, three runs
each.

`q6_negated_test_formula` has `int_to_ptr` on master and none with the change,
and fails its regex on master; `q6_negated_test{,_fail}` pass both ways. Each of
these turns `SUCCESSFUL` under one mutation: `_equal_fail` when the negation is
dropped, `_held_fail` when that of a held condition is, and `_either_fail` when a
disjunction is read as a conjunction. All six give the same results under both
solvers.

640 random programs over such conditions, half under each solver, give the same
verdict on both binaries, and the 266 whose index stays inside the array agree
with their value computed over every input. 16 newly fold and six lose their
fold, all six in code no input reaches, where the range comes out empty.

The 1,136 unit tests pass, and the 305 `esbmc/` tests named `q5_`, `q6_` or
`path_guard` pass with `--z3` appended. `ctest -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|cast|shl|pointer_arith|switch|path_guard|ternary|conditional|choice'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no regression test fails, 2 skipped.
`ctest -L '^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 440
s: 3,038 pass and 13 fail, all 13 on master too. Twelve need Boolector (not built
here) and `all_witnesses_vla_unsat_fail` exceeds the cap.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain: a `?:` compared with 1, or with the zero on the left; and, as
the earlier entries record, an index bounded inside a sum or a product, `i + n <
16` with `n >= 0`. Next run: the first of these.
