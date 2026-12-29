# `--all-witnesses` repeated a witness for each value of a struct's padding

- **Belongs to:** WI-6 (§13.6), twenty-first step
- **Continues:** "M9 (WI-6, twentieth step)" (2026-12-25), whose padding repeat
  this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 (the versions the build
downloads), Ubuntu 24.04, LLVM 18, 4 cores, master `debe40132`. No Q step was
taken: #13859 and #13868 edit Q6's bound functions, Q5 item 2 needs a design, and
Q7 waits on SV-COMP. #13879 and #13927 hold the next steps of WI-4 and WI-5.

For `struct s { char x; int y; }`, `make_blocking_expr` blocked the three bytes
after `x` with the rest of the input, but the witness does not print them. With
`x` fixed and `y` 5 or 6, master prints the same two witnesses until
`--max-witnesses` stops it. The set now ends with `UNSAT after 2 witnesses`.

Padding cannot simply be left out: a run can depend on it, through `memcmp` or a
`char` pointer, and `UNSAT` would then come before the last witness.
`reads_padding` looks for that on the trace: a padding member, a member of a
union that holds padding, or an object with padding given to anything but a
selection, a copy or an address. If it finds one, all padding is blocked, as on
master. The test is for the whole trace, not per object.

Tests, under both solvers: `all_witnesses_padding_fail`, `_copy_fail` and
`_store_fail` fail on master. `_read_fail`, `_index_fail` and `_union_fail` pass
on master as well: each loses a witness when one of the three rules of
`reads_padding` is removed. Removing any one of the constructs it lets pass, or
the test that a step is on the trace, fails one of the first three.
`all_witnesses_padding` pins the `SUCCESSFUL` side.

`collect_enumeration_inputs` and `make_blocking_expr` have no caller outside
`--all-witnesses`, so the full corpus was not run. Of the 413 tests outside the
Python, Solidity, Jimple and Rust suites that ask for witnesses, test cases or
coverage, 408 pass, two are skipped and three fail, 45 s per test:
`github_10913{,_two_inputs}` need Boolector (not built here), and
`all_witnesses_vla_unsat_fail` finds its four witnesses in 51 s on master and 58
s here (one run each; it has no struct). Of the 65 with `--all-witnesses`, 61
pass with `--z3` appended; the other four fail on master too. The 1,114 unit
tests pass. A trace of 3,000 loop iterations with a padded input, two witnesses,
three runs each: 9.0 to 9.6 s on master, 8.5 to 9.0 s with the change.

Not done: SV-COMP, line coverage, the Mode C proof. Found and not fixed, all on
master too:

- Two witnesses that differ only in padding the run reads print the same text.
- An input copied into a `calloc` block that holds a struct with a nested struct
  still repeats its witness: `m->v = b` for a list node `m`.
- `--scalarize-structs`, off by default, gives `VERIFICATION SUCCESSFUL` for
  `all_witnesses_padding_read_fail/main.c`, which is FAILED without it.

Next run: the last of these, since it is a missed bug, or the contents of a
`malloc` block, which are not inputs (twentieth step).
