# A counterexample named the wrong member for a pointer into a struct

- **Belongs to:** WI-6 (§13.6), twenty-fourth step
- **Continues:** "`--all-witnesses` repeated a witness whose input holds a
  pointer" (`2027-01-01-wi6-pointer-input.md`), whose first open item this closes

Linux x86-64, Release, Bitwuzla and Z3, Ubuntu 24.04, LLVM 18, 4 cores, master
`d65a84ca9`. No Q step was taken: Q5 item 2 needs a design, #14677 has Q6, and Q7
waits on SV-COMP. #14745 holds WI-4. WI-5's next step, a reference that follows its
element through a swap, needs another layout of the container model.

With `struct s { int a; int b; int row[3]; } x;`, a pointer to `x.b` was printed as
`&x.a` and one to `x.row[1]` as `&x.row[0]`. `pointer_logict::object_rec`, which
turns the model's object and offset into an expression, started the members at
offset 1 rather than 0, and laid the members of a union one after the other. The
offset 0 is still the object itself. It now takes each member's place from
`member_offset_bits`, as the encoder does, so bit-fields and members of size zero
count too. An offset below or past the members gives the object.

`pointer_member_address_fail` and `pointer_union_member_address_fail` pin the
printed members and fail on master; `pointer_member_address` is the passing side and
passes on both, as verdicts do not change. `all_witnesses_pointer_member_fail` now
expects `&x.b` where a witness had to print `(signed char *)(&x) + 4`. The four
pass under both solvers. All three sections of
`unit/solvers/pointer_member_offset.test.cpp` fail with the old code.

Both binaries were compared on the 922 tests that expect `FAILED` and use a pointer
and a struct, union or class, in 13 C and C++ suites. Of the 905 that finished
within 8 s on both, eleven differ, three of them the tests named above. Ten differ
only in how a pointer's target is named. The last, `cpp_sum_class_bug`, runs
`--k-induction-parallel` and its output varies on master.

`ctest -L '^esbmc/$' -j4` in random order with a 45 s per-test cap, cut after 540 s:
2,945 pass, 31 are skipped and four fail. `irep2_only_va_binds_by_reference_c23` and
`builtin_clzg_ctzg` fail on master too. `github_2335_1` and `github_12417_cone`
exceed the cap on both: the first gives no verdict in 112 s, the second is
`SUCCESSFUL` in 69 s with the change. Of 144 `esbmc/` tests named `all_witnesses` or
`pointer_`, or with an `&` in the expected output, all but the first of these four
pass with `--z3` appended; `all_witnesses_vla_unsat_fail`, 63 s on master and 65 s
here, was left out. The 1,043 unit tests pass.

Not done: SV-COMP, the full corpus, the Mode C proof, and the Python frontend, which
was not built. Found and not fixed, on master too:

- A flexible array member has size zero in the type, so `&f.d[0]` is printed as
  `&f`, where master printed `&f.n`.
- A pointer into the middle of a scalar, or past the end of an object, is printed as
  the scalar or the object. `--all-witnesses` prints the offset for its inputs
  (`printed_pointer`), a trace does not.

Next run: the second of these, since a pointer one past an object reads as valid.
