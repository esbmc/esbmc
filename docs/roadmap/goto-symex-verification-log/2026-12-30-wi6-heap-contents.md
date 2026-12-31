# `--all-witnesses` left out what a `malloc` block holds

- **Belongs to:** WI-6 (§13.6), twenty-second step
- **Continues:** "M9 (WI-6, twentieth step)" (2026-12-25), whose heap block item
  this closes

Linux x86-64, Release, Bitwuzla and Z3 (the versions the build downloads and
Ubuntu's), Ubuntu 24.04, LLVM 18, 4 cores, master `ab7d91481`. No Q step was
taken: #14112 has Q6, Q5 item 2 needs a design, and Q7 waits on SV-COMP. #14173
and #14226 hold WI-4, and #14074 WI-5.

`char *a = malloc(n)` with `n` 4001 or 4002 and `a[4000]` 5 or 6 has four
witnesses. Master prints two and then `UNSAT after 2 witnesses`, which means a
complete set: the contents of the block are not a nondet symbol, so they were
neither shown nor blocked. The same held for `alloca`, `realloc` and `new T[n]`.

Blocking the whole block would repeat a witness for each value of an element the
run never reads. `uninitialised_heap_reads` (`witness/heap_reads.cpp`) walks the
equation back from the assumptions and assertions of the run, with the model
deciding each index and each `?:`, and returns the elements, members or bytes of
a block that the run reads before a write. Only those are inputs. Under a
quantifier, or for a union, the whole object counts.

Oracle: 505 random programs of stores, loads and copies over a `malloc`,
`alloca`, struct or variable-sized block, about half under each solver, with an
interpreter that counts the violating runs by nondets and cells read. No count
differs. 295 ran on the version before the last rewrite of the walk and 210, with
more witnesses each, on the final one; master differs in 25 of 46 of the second
kind. 43 programs over `new int[n]` agree only with the first bug below fixed as
well.

Tests, under both solvers: the five `all_witnesses_heap*_fail` tests fail on
master, and `all_witnesses_heap` pins the `SUCCESSFUL` side. Visiting both arms
of a `?:`, reading an element that was overwritten, counting a word whole when
some bytes are written, and counting an array whole each fail at least one.

Wall time where the walk is worst, N stores into a block and N reads of it, two
witnesses, three runs each, Bitwuzla, master / change: N = 200 1.79 to 1.87 /
2.11 to 2.13 s; N = 400 5.67 to 5.76 / 7.18 to 7.22 s. Without a heap block, 0.04%
more instructions (callgrind, a VLA with four witnesses).

`collect_enumeration_inputs` has no caller outside `--all-witnesses`, so the full
corpus was not run. Of the 166 tests that ask for witnesses or test cases, less
Rust, 162 pass; `github_10913{,_two_inputs}` and `cvc/github_10917` need solvers
not built here, and `all_witnesses_vla_unsat_fail` takes 45 s on master and 50 s
here, at the 45 s cap. The 70 with `--all-witnesses`, less Python and Rust, give
the same four with `--z3` appended. The 1,141 unit tests pass. The build used the
`uio.c` change of #14247, without which master's libc model does not build here.

Not done: SV-COMP, line coverage, the Mode C proof. Found and not fixed, on
master too:

- **A false SUCCESSFUL in the default configuration, both solvers:** `int *p =
  new int[3]; if (nondet_int()) p[0] = 1; assert(p[0] == 1);`. `symex_cpp_new`
  does not declare the object at level 2 as `symex_mem` does since #6798, so the
  merge makes no phi and the store applies on both paths. Adding those four lines
  gives FAILED; no tests were run with it.
- **Another:** `int *p = new int; assert(*p == 0);`. The value is indeterminate
  ([dcl.init]); `new int[n]` and a class with an `int` member are right.
- A pointer in an input prints as 0 and repeats its witness, for a local as well.

Next run: the first of these.
