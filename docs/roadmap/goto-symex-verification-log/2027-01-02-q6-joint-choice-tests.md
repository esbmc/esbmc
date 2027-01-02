# The int-to-pointer fold, bounded by two tests of a status code together

- **Belongs to:** §16 Q6
- **Continues:** "The int-to-pointer fold, bounded by an ordered test of a status
  code" (`2027-01-02-q6-ordered-choice.md`), whose first remaining shape this
  closes

Linux x86-64, Release, Bitwuzla and Z3, LLVM 22.1.6, Ubuntu 24.04, 4 cores, master
`05089c897`. No open PR works on Q6.

`(int *)((uintptr_t)g + 4 * i)` under `int st = i < 9 ? 2 : c ? 7 : -1; if (st >= 0
&& st <= 3)` still built the chain of casts. Each test was read alone: `st >= 0`
says `i < 9 || c`, `st <= 3` says `i < 9 || !c`, and neither bounds `i`. The same
held for `out != 3 && out != 4`. `path_conditions` now collects the comparisons of
each choice of constants with constants among the path conditions, and passes what
two or more of them say together as one more condition: the choice with each of its
constants replaced by whether all the tests accept it. The tests can sit in one
condition, in nested `if`s, behind early returns (`if (rc == -1) return 1; if (rc ==
-2) return 2;`), or in a `_Bool` that is tested negated.

Probe: C blocks of `int st = i < 9 ? 2 : c ? 7 : -1; if (st >= 0 && st <= 3) s +=
*(int *)((uintptr_t)g_k + 4 * i)`, each over its own `int g_k[16]`, `s != 123456789
|| nondet_int()` asserted, `--no-pointer-check --no-bounds-check --no-align-check
--no-slice`, "Runtime decision procedure", one run each, master / change;
`VERIFICATION SUCCESSFUL` all twelve:

| C | Z3 (s) | Bitwuzla (s) |
|---|---|---|
| 4 | 0.577 / 0.006 | 0.504 / 0.000 |
| 8 | 3.249 / 0.010 | 1.697 / 0.002 |
| 16 | 32.997 / 0.018 | 12.504 / 0.003 |

With `st = i < 9 ? 0 : c ? 3 : 4; if (st != 3 && st != 4)`, C = 16 takes 41.116 /
0.018 s and 10.151 / 0.002 s.

Where nothing folds, symex of a loop of 200, 400 and 800 iterations with two tests
of a code and an address computed from an unbounded index takes, median of three,
0.060 / 0.055, 0.110 / 0.123 and 0.250 / 0.235 s, with the same assignments.

`q6_joint_tests_formula` has `int_to_ptr` on master and none with the change; it
also fails when a negation, or a disjunction under one, is not read.
`q6_joint_tests{,_fail}` pin verdicts and pass both ways. Each of these turns
`SUCCESSFUL` under one mutation: `_either_fail` when a disjunction is read as a
conjunction, `_negated_fail` when a negation is dropped, and `_other_fail` when the
tests of two choices are joined. All six give the same results under both solvers.

800 random programs over codes of eight types, half under each solver and half with
`--check-guard-subsumption`, give the same verdict on both binaries. It was compared
with the verdict computed natively over a set of inputs, which decides all but 51 of
them. Two differ, on master too: only `i == 17` reaches the cast there, 4 bytes past
the end of the object, where ESBMC places no other object, and the computation did
not allow for that. The later 500 use a wider stride and none differs. 60 of the 800
newly have no `int_to_ptr` in the formula, and none gains it.

The 1,045 unit tests pass (the Python frontend was not built). `ctest -L esbmc -R
'q6_|q5_|assume|intptr|uintptr|github_9221|simplif|path_guard|subsumption|ternary|conditional|choice|switch|enum|cast'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 745. The 343 `esbmc/` tests
named `q5_`, `q6_` or `path_guard` pass with `--z3` appended. `ctest -L '^esbmc/$'
-j4` in random order with a 45 s per-test cap, cut after 420 s: 2,588 pass, 32 are
skipped and two exceed the cap, `github_2335_1` and `github_12417_cone`. Without it
both are `SUCCESSFUL`, in 153 / 150 s and 85 / 87 s, master / change.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Still
building the chain, all on master too:

- Two tests inside an arm of a disjunction, `(st >= 0 && st <= 3) || i == 3`, or of a
  code and of a cast of it, `long w = st; if (st >= 0 && w <= 3)`, since these are
  two choices.
- A negated or complemented code, `int code = -a`: `is_stable_value` does not
  record either operator.
- An index bounded inside a sum or a product, `i + n < 16` with `n >= 0`.
- A phi whose definition exceeds `max_copy_definition_nodes`, as a long `else if`
  chain gives.

Next run: the second of these.
