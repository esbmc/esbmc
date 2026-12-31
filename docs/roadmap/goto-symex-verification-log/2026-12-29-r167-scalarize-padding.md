# `--scalarize-structs` read a struct's padding as zero

- **Belongs to:** §15 M9
- **Finding:** R167, Medium (false SUCCESSFUL, only under `--scalarize-structs`,
  which is off by default), fixed

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4
cores, master `debe40132`. The entry in open PR #13936 names this bug. No Q step
was taken: #13859 and #13868 edit Q6's bound functions, Q5 item 2 needs a design,
and Q7 waits on SV-COMP.

The pass splits a struct whose address is never taken into one variable per
member, and gave padding none, "which nothing can read without the struct's
address". A copy can: after `b = a`, `((unsigned char *)&b)[1]` reads `a`'s
padding, and the pass rebuilt `a` with zeros there. So `assert(p[1] == 0)` was
VERIFICATION SUCCESSFUL, also through a by-value argument and for the padding of a
bit-field. A struct that is read whole now has a variable for its padding too.
One that is only accessed by member still has none.

`scalarize_structs_padding_fail` is SUCCESSFUL on master and FAILED with the
change. `scalarize_structs_padding` passes both ways: it pins that two copies of
one struct get the same padding and that a static struct's is zero, as without
the option. Both give the same results under both solvers.

120 random programs that copy structs and then read a byte or a member of one,
and five written by hand, each under both solvers, compared with the verdict
without the option: master differs in 42 of 250 runs, all SUCCESSFUL where the
answer is FAILED, and the change in none.

Symex time, three runs each, master / change: 200 iterations that write two
members of a struct of 512 `char` and `int` pairs, never read whole, 0.030 to
0.032 / 0.026 to 0.031 s, 3,687 assignments both. A struct of 128 such pairs
copied whole in 100 iterations: 0.023 to 0.024 / 0.029 to 0.031 s, 929 / 1,057
assignments, one more per padding member.

With the option added to `CORE` tests that name a struct or class, picked at
random, 15 s per run, both binaries give the same verdict: 400 of `esbmc/` (124
have a struct that is split, one timeout), 250 of `esbmc-cpp/cpp` (56) and, under
Z3, 150 of `esbmc/` (42, four timeouts). The 11 `scalarize_structs` tests pass,
the ten in `esbmc/` also with `--z3`, and so do the 1,114 unit tests. Without the
option the pass returns before the changed code.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Next run: a
Q6 shape once #13859 and #13868 merge, or the `level1t` driver of WI-4, which has
not been measured since the encoding wall was removed.
