# The int-to-pointer fold, bounded by a cast or a sum of a status code

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by a status code set by
  `if`/`else`" (`2027-01-01-q6-merged-choice.md`), whose first remaining shape
  this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `4ba53c7fc`. No open PR works on Q6.

`(int *)((uintptr_t)g + 4 * i)` under `long code = i < 9 ? 5 : -1; if (code == 5)`
still built the chain of casts, while an `int code` folded. The simplifier reads a
bound from a `?:` of constants, not from a cast of one, and `long`, `unsigned char`
and `enum` codes all have that cast. `chase_copies` now turns a cast of such a
choice, or arithmetic on one and constants, into the choice of the results. Each
result is folded by the simplifier, so a narrowing cast wraps as it does in the
program. The rewritten form is used for comparison only and does not reach the
equation. A code copied, cast or computed from one that an `if`/`else` set folds
too, and so does a `switch` on a cast.

Probe: C blocks of `long rc = i < 9 ? 5 : -1; if (rc == 5) s += *(int
*)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789 ||
nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.495 / 0.006 | 0.565 / 0.001 |
| 8 | 2.823 / 0.012 | 1.863 / 0.002 |
| 16 | 28.196 / 0.036 | 11.963 / 0.003 |

Where nothing folds, symex takes, master / change: for a loop of 200, 400 and 800
iterations over a `long` code and a sum, three runs each, 0.036 to 0.037 / 0.043 to
0.058 s, 0.072 to 0.084 / 0.077 to 0.100 s and 0.153 to 0.156 / 0.156 to 0.259 s;
for five stores under a cast of a `?:` of depth 50, 100 and 200, median of five,
0.009 / 0.022, 0.013 / 0.032 and 0.018 / 0.059 s, linear in the depth.

`q6_cast_choice_formula` has `int_to_ptr` on master and none with the change.
`q6_cast_choice{,_fail}` pin verdicts and pass both ways. `_wrap_fail` turns
`SUCCESSFUL` when a narrowing cast keeps the value. The four give the same results
under both solvers. A true 1-bit signed field is -1, but 1 under `--ir`, so a first
version of the change let a path guard decide a branch against the formula there.
Such a field is now left alone, and `_signed_bit_ir` (Z3 only, as Bitwuzla has no
`--ir`) fails with that version; it passes on master.

654 random programs that compute a code from others through eight types, casts,
merges and arithmetic, give the same verdict on both binaries: 283 under Bitwuzla
and 371 under Z3, 87 of these with `--ir`, and 174 in all with
`--check-guard-subsumption`. 480 ran before the 1-bit exclusion. Without
`--ir` it agrees with the verdict computed over a set of inputs, except for one
program that the computation mistyped and where the index may be one past the end,
which it does not decide. Of the 494 checked for it, 18 lose their fold, all in
code no input reaches, where the range comes out empty.

The 1,040 unit tests pass (the Python frontend was not built). `ctest -L esbmc -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|path_guard|subsumption|ternary|conditional|choice|switch|enum|cast'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 722. The 330 `esbmc/` tests
named `q5_`, `q6_` or `path_guard` that name no solver of their own pass with `--z3`
appended. `ctest -L '^esbmc/$' -j4` over a random 3,000, cut after 400 s: 2,103
pass, 6 are skipped and none fails.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain, all on master too:

- An ordered test of a code or of a held condition, `code > 0` or `in > 0`.
- A negated or complemented code, `int code = -a`: `is_stable_value` does not
  record either operator.
- Two values excluded at once, `out != 3 && out != 4`.
- An index bounded inside a sum or a product, `i + n < 16` with `n >= 0`.
- A phi whose definition exceeds `max_copy_definition_nodes`, as a long `else if`
  chain gives.

Next run: the first of these. `fold_into_choice` could give a comparison with a
constant the same treatment.
