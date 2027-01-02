# Each store into an aggregate walked its whole carried value again

- **Belongs to:** §13.6 WI-4
- **Continues:** "`std::unique_ptr` had no member types, so `irep2_expr.cpp` did
  not parse" (`2027-01-02-wi4-unique-ptr-types.md`), whose next step this is

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, 15 GB, master `9f26b97de`. No Q step was taken: Q5 item 2 needs a design,
#14677 has Q6, and Q7 waits on SV-COMP.

`goto_symex_statet::assignment` keeps the value that reads of an object fold to,
and `carry_foreign_reads` marks the other objects this value reads. It walked the
whole value at each store, so N stores into one array cost Θ(N²). It now walks the
new value beside the one the object held before and stops where they share a node:
that part was walked when the earlier value was stored, and no mark is ever
removed. Three loops over a `with` chain in the same path also copied each node
they passed, through a non-const `expr2tc`. They now use a pointer.

Probe: `struct p { struct { char b[16]; int n; } a[N]; int k; } g;` in `main`, `for
(i < N) g.a[i].n = i;`, `--unwind 4100 --no-unwinding-assertions
--smt-formula-only`, "Symex completed", three runs each, same assignments on both:

| N | master (s) | change (s) |
|---|---|---|
| 1024 | 0.45 to 0.47 | 0.11 to 0.19 |
| 2048 | 1.89 to 1.91 | 0.45 to 0.90 |
| 4096 | 8.42 to 10.66 | 2.42 to 2.46 |

With the struct in a `malloc` block, N = 4096 takes 8.34 to 8.86 s on master and
2.90 to 3.12 s with the change. Callgrind, inclusive instructions in millions,
master / change:

| Function | N = 1024 | N = 2048 |
|---|---|---|
| `carry_foreign_reads` | 1,419 / 5 | 5,949 / 10 |
| `constant_propagation` | 1,217 / 761 | 4,855 / 3,038 |
| `symex_step` | 3,991 / 1,459 | 15,559 / 5,238 |

The walk is linear now. Symex on this probe is not: `constant_propagation` still
asks for a verdict on every update of the chain at each store.

**The driver.** That of the earlier entry, with `--unwind 3 --unwindset 211:80
--no-unwinding-assertions` (loop 209 is now 211, the `std::string` constructor),
both binaries side by side for 100 s: master stays at iteration 11 of loop 211, and
the change reaches `delete_deep` of immer, 2,488 loop iterations against 1,865. It
has no verdict yet: it runs out of memory in the release path, at 7.5 and at 9 GB,
with the assertion expecting 2 and with the mutant that expects 3. The WI-4 gate is
not met.

A check that the walk loses no mark: a build that walks the whole value again after
each store, and aborts if that marks anything new, ran 1,327 random regression
programs of the C and C++ suites without an abort (one timeout). It does abort
when the new element is left out of the walk. A node that the earlier walk left
unmarked, because its generation had a set of its own, could need a mark later if a
merge dropped that set; 48 programs that store an address in one branch, half of
them into an uninitialised array, do not abort either and give the verdicts of
master under both solvers. The SMT-LIB text is the same on both
binaries for 322 random programs; one more, under `--k-induction-parallel`, differs
between two runs of master too.

No test can see the speed-up without a clock. `wi4_carried_element_fail`,
`_twice_fail` and `_literal_fail` pin what a wrong walk would lose and pass on
master too. Each turns `SUCCESSFUL`, under both solvers, for one mutation: the new
element not walked, a second store into the same element not walked, and the
operands of a literal not walked. `wi4_carried_element` pins the passing side and
changes under none of them: with the nondeterministic address the other three use,
the passing side is a false alarm on master.

The 1,042 unit tests pass. 488 related tests pass with the solver each names, one of
them skipped, and 310 `esbmc/` tests of these with `--z3` appended. `ctest -L
'^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 420 s: 2,476
pass. `github_2335_1`, `github_302` and `cbrtl_double_range` exceed the cap, the
first two on master too; `cbrtl_double_range` takes 37 s on master and 40 s with the
change when run with less load. Four more failed on files that the sweeps above had
left in their directories, and pass on both binaries without them.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof, and the Python
and Rust frontends, which were not built.

Next run: what fills memory after `delete_deep` in the driver, or the verdicts of
`constant_propagation` on a chain it has already accepted.
