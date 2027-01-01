# The int-to-pointer fold, bounded by a status code set by `if`/`else`

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a nested `?:` that differs
  from the constant" (`2026-12-31-q6-nested-choice.md`), whose first remaining
  shape this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, 4 cores,
master `2320047b9`.

`(int *)((uintptr_t)g + 4 * i)` under `if (i < 9) code = 5; else code = -1;` and
`if (code == 5)` still built the chain of casts, while `code = i < 9 ? 5 : -1`
folded. The two arms of the `if` merge in a phi, and only assignments were
recorded as copy definitions, so `code` was an opaque symbol. `phi_function` now
records a phi that is a condition or chooses between constants, with its guard
symbols expanded to the branch conditions. An `else if` chain, a value set before
the `if`, a `_Bool` flag and a code returned from a function fold too. The
definition also reaches `path_guard_decides`, so a later branch on such a code can
be decided by the path guard.

`c ? 0 : 1` is folded to `!(!guard)`, which `expand_guard_symbols` did not look
through; it does now.

Probe: C blocks of `int rc; if (i < 9) rc = 5; else rc = -1; if (rc == 5) s +=
*(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789
|| nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.403 / 0.005 | 0.524 / 0.001 |
| 8 | 2.702 / 0.011 | 1.712 / 0.002 |
| 16 | 44.034 / 0.026 | 16.134 / 0.004 |

Where nothing folds, symex time of loops of 200, 400 and 800 iterations that set a
sticky `int` or `_Bool` flag, a two-way code or an `else if` chain is inside noise
of master, three runs each, with the same number of assignments.

`q6_merged_choice_formula` has `int_to_ptr` on master and none with the change; it
also fails when a double negation is not expanded. `q6_merged_choice{,_fail}` pin
verdicts and pass both ways. `_arm_fail` turns `SUCCESSFUL` when the arms of the
phi are swapped, and `_update_fail` when the definition is that of an earlier
merge of the same variable. All five give the same results under both solvers.

350 random programs that set a code of one of five types through nested `if`s and cast an
index that may leave the object, half under each solver, the change with
`--check-guard-subsumption`: both binaries agree, and agree with the verdict
computed over a set of inputs that covers every constant used. 12 newly fold and
three lose their fold, all three in code no input reaches, where the range comes
out empty.

The 1,039 unit tests pass (the Python frontend was not built). `ctest -L esbmc -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|path_guard|subsumption|ternary|conditional|choice|switch'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 585. The 326 `esbmc/` tests
named `q5_`, `q6_` or `path_guard` pass with `--z3` appended. `ctest -L '^esbmc/$'
-j4` in random order with a 45 s per-test cap, cut after 560 s: 3,668 pass and one
fails, `github_302`, which exceeds the cap on master too (78 s, 81 s with the
change, run side by side).

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain, all on master too:

- A cast or a sum of a `?:`, `long code = i < 9 ? 5 : -1`, also for `unsigned char`
  and an `enum`.
- Two values excluded at once, `out != 3 && out != 4`.
- An ordered held condition, `in > 0`; and an index bounded inside a sum or a
  product, `i + n < 16` with `n >= 0`.
- A phi whose definition exceeds `max_copy_definition_nodes`, as a long `else if`
  chain gives: one of 12 arms folds and one of 16 does not.

Next run: the first of these.
