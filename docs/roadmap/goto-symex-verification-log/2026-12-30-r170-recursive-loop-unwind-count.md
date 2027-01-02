# A recursive call changed its caller's unwind count of the same loop

- **Belongs to:** §13.6 WI-4 and §15 M9
- **Finding:** R170, High (false SUCCESSFUL with `--no-unwinding-assertions`,
  false FAILED and non-termination, `--unwind N`), fixed
- **Continues:** "M9 (WI-4, the encoding wall)" (2026-12-21), whose `level1t`
  driver this measures

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4
cores, master `d72042ef6`. No Q step was taken: #14112 has the open Q6 shape, Q5
item 2 needs a design, and Q7 waits on SV-COMP.

The `level1t` driver ran out of memory at `--unwind 3` in immer's `delete_deep`,
a function with a loop that calls itself in the body. The log repeats "iteration
1" of that loop 4,149 times. `goto_symex_statet::loop_iterations` held one count
per loop for the whole thread, so:

- A call that left the loop set the count to 0, also for its caller, which then
  never reached its bound. `for (int i = 0; i < nondet_int(); ++i) f(d + 1);` in
  `f` does not end under `--unwind 3`.
- A call started from its caller's count, so its loop was cut early. A loop of
  three iterations fails its unwinding assertion under `--unwind 4`, and with
  `--no-unwinding-assertions` a violation in its last iteration is missed.

`framet::unwinds` already held the count per call. The bound now uses it, and
`loop_iterations` is gone. A claim in a function called from the loop asks
`loop_unwinds`, which reads the innermost call that is inside the loop.

`recursion_loop_count` is FAILED on master and `recursion_loop_count_fail`
SUCCESSFUL. `recursion_loop_bound{,_fail}` give no verdict on master in 15 s. All
four pass with the change, under both solvers.

53 random programs with a recursive call in a `for`, `while` or `do` loop, half
under each solver, each with and without unwinding assertions, compared with the
native run: master is wrong in 28 of 106 runs (12 SUCCESSFUL, 16 FAILED), the
change in none.

The driver, `renaming::level1t l1;` and a `name_record` of a default `irep_idt`,
with the shadow `string_pool.h` of 2026-12-12 and `string_pool.cpp` included,
`--std c++23 --unwind 3 --no-unwinding-assertions`, one run each:

| Driver | Master | Change |
|---|---|---|
| `find` on the empty map, and its mutant | right verdicts, 19 and 21 s (Bitwuzla) | right verdicts, 38 s each (Z3, under load) |
| `set` twice, then `find` | out of memory at 5 GB, in symex | symex 1.4 s, 34,972 assignments, then the encoder aborts |

So a read of `level1t` now meets WI-4's 60 s gate, with the small pool. A write
does not: the encoder compares two arrays of different index width. Z3 reports
`(Array (_ BitVec 5) (_ BitVec 8))` against `(Array (_ BitVec 64) (_ BitVec 8))`,
Bitwuzla "terms with mismatching sort". It is on master too, without `level1t`:
`persistent_map<unsigned, unsigned, H> m; m.set(5u, 1u); m.set(5u, 2u);` and a
`find`, at `--unwind 1`. One `set` and a `find` of that map give right verdicts
in under 2 s on master.

The 762 regression tests, in all suites, whose name has `recurs`, `unwind`,
`induction` or a known recursive function pass, 45 s per test. `ctest -L
'^esbmc/$' -j3` in random order, cut after 560 s: 2,356 pass and 15 fail. Nine
need Boolector (not built here), three exceed the cap on master too, and
`bundled_headers_from_vfs`, `irep2_only_va_binds_by_reference_c23` and
`shufflevector_nonconstant` fail on master too. Of 454 recursion and k-induction
tests with `--z3` appended, 451 pass. `cpp_priority_queue_size_bug` and
`dma_field_havoc` exceed 45 s on master too, and `dma_field_havoc_fail` passes
when run again (27 s, 28 s on master). Of 1,139 unit tests one fails, on master
too: "a merge both arms agree on needs no pinning".

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. A program
that recurses inside a loop can now take longer, since its inner loops are no
longer cut early. Next run: the array index width mismatch.
