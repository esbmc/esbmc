# The int-to-pointer fold, bounded by an ordered test of a status code

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a cast or a sum of a status
  code" (`2027-01-01-q6-cast-choice.md`), whose first remaining shape this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `692975710`.

`(int *)((uintptr_t)g + 4 * i)` under `int code = i < 9 ? 5 : -1; if (code > 0)`
still built the chain of casts, while `if (code == 5)` folded. The simplifier reads
a `?:` compared for equality with a constant, not an ordered comparison.
`fold_choice_tests` turns one of `<`, `<=`, `>` and `>=` between a choice of
constants and a constant into the condition it amounts to. A held condition
(`in > 0`), a code set by `if`/`else`, a negated test and a test held in a `_Bool`
fold too.

`path_conditions` passes the folded condition in addition to the original. A first
version replaced it, and lost a fold that master has: after `int idx = c ? 5 : -1;
if (idx >= 0 && idx < 16)`, the test is what bounds `idx`. What
`path_guard_decides` compares is as on master.

Probe: C blocks of `int rc = i < 9 ? 5 : -1; if (rc > 0) s += *(int
*)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789 ||
nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.529 / 0.005 | 0.481 / 0.001 |
| 8 | 3.318 / 0.009 | 1.587 / 0.001 |
| 16 | 40.080 / 0.016 | 10.014 / 0.002 |

Where nothing folds, symex costs more only if a bound is asked for under such a
test: a loop with a cast of an unbounded index under `code > 0` takes, at 200, 400
and 800 iterations, median of three, 0.099 / 0.117 s, 0.204 / 0.241 s and 0.449 /
0.521 s. Without the cast the two are equal.

`q6_ordered_choice_formula` has `int_to_ptr` on master and none with the change; it
also fails with the first version. `q6_ordered_choice{,_fail}` pin verdicts and pass
both ways. `_arm_fail`, `_equal_fail` and `_unsigned_fail` turn `SUCCESSFUL` when
the arms are swapped, when `>=` is read as `>`, and when an unsigned code is compared
as signed. All six give the same results under both solvers.

700 random programs that compute codes of seven types and test them, half of them
casting an index, give the same verdict on both binaries: under each solver and under
Z3 with `--ir`, half with `--check-guard-subsumption`. Without `--ir`, the half
without a cast agrees with the verdict computed over a set of inputs. Of the formulas
of 200 with a cast, six newly have no `int_to_ptr` and one gains it, in code no input
reaches, where the range comes out empty.

The 1,043 unit tests pass (the Python frontend was not built). `ctest -L esbmc -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|path_guard|subsumption|ternary|conditional|choice|switch|enum|cast'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 738. The 337 `esbmc/` tests
named `q5_`, `q6_` or `path_guard` pass with `--z3` appended. Of the 237 `floats`
and `floats-regression` tests, two are skipped and none fails. `ctest -L '^esbmc/$'
-j4` in random order with a 45 s per-test cap, cut after 540 s: 2,975 pass, 28 are
skipped and five fail. `irep2_only_va_binds_by_reference_c23` and
`shufflevector_nonconstant` fail on master too. `github_12417_cone`, `github_302` and
`all_witnesses_vla_unsat_fail` exceed the cap on both and pass without it.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain, all on master too:

- Two tests that only bound the index together: `status >= 0 && status <= 3` with
  `status = i < 9 ? 2 : c ? 7 : -1`, and `out != 3 && out != 4`.
- A negated or complemented code, `int code = -a`: `is_stable_value` does not
  record either operator.
- An index bounded inside a sum or a product, `i + n < 16` with `n >= 0`.
- A phi whose definition exceeds `max_copy_definition_nodes`, as a long `else if`
  chain gives.

Next run: the first of these.
