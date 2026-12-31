# `new T` without an initializer gave a scalar the value zero

- **Belongs to:** §15 M9
- **Finding:** R172, High (false SUCCESSFUL, default configuration), fixed
- **Continues:** "A write to `new[]` storage inside a branch applied on both
  paths" (`2026-12-30-r171-cpp-new-branch-write.md`), whose first "found and not
  fixed" item this closes. The change needs that one's SSA record for the new
  object.

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu
24.04, LLVM 18, 4 cores, master `a5cc740dc`. No Q step was taken: #14112 has Q6,
Q5 item 2 needs a design, and Q7 waits on SV-COMP.

`int *p = new int; assert(*p == 0);` was VERIFICATION SUCCESSFUL. The value is
indeterminate: `new T` without an initializer default-initialises, which does
nothing for a scalar ([expr.new], [dcl.init.general]). `do_cpp_new` stored a zero
when the new-expression had no initializer. It no longer does, so the object
keeps a free value, as `new int[3]`, `malloc` and a local do. `new T()` and `new
T{}` still give zero, since the frontend passes them an initializer.

Wrong on master, under both solvers: `new T` for `int`, `double`, `bool` and a
pointer, also with `std::nothrow`; and `operator new(n)` with a constant `n`,
read as an `int` or as a class.

The zero was also the first write to the object, which gave it an SSA record
before any branch. Without the record that R171 adds,
`new_scalar_branch_write_fail` turns SUCCESSFUL.

The other three `_fail` tests are SUCCESSFUL on master and FAILED with the
change. `new_scalar_value_init` pins the SUCCESSFUL side. All five give the same
results under both solvers.

Two tests asserted the zero, and now write the storage before they read it:
`esbmc-cpp/cpp/operator_new` and `esbmc/github_4715_irep2_bodies_opnew_01`.

400 random programs of writes, copies, branches and new allocations over three
pointers, half under each solver, against an interpreter that enumerates every
path: master gives 116 false SUCCESSFUL, the change no wrong verdict.

Of the 483 tests outside the CHERI suites whose sources use `new` or
`memory_resource`, 45 s per test, `ch8_5` and `github_839` fail under both
solvers, on master too. Under Z3, `ch14_3`, `ch14_4`, `ch9_7` and
`23_picosat-846_01` exceed the cap; at 90 s `ch14_4` and `ch9_7` fail on master
too, and the other two pass. Of 700 more tests of the C++ and k-induction suites,
picked at random (4,323 in all), `github_7433_fail` and
`github_8698_array_uncaught_fail` fail, on master too. The 1,023 unit tests pass.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof for the
removed branch. The Python and Solidity frontends were not built. A program that
relied on the zero now fails, which is what the standard asks for.

Next run: the reused slot of an `unordered_*` container
(`2026-12-29-wi5-unordered-insert-rehash.md`), since it makes an erased iterator
valid again.
