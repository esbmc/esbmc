# A write to `new[]` storage inside a branch applied on both paths

- **Belongs to:** §15 M9
- **Finding:** R171, High (false SUCCESSFUL, default configuration), fixed

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, 4 cores,
master `2717f6ab0`. The entry in open PR #14250 names this bug and its cause. No Q
step was taken: #14112 has Q6, Q5 item 2 needs a design, and Q7 waits on SV-COMP.
#14226, #14074 and #14250 hold the current steps of WI-4, WI-5 and WI-6.

`int *p = new int[3]; if (nondet_int()) p[0] = 1; assert(p[0] == 1);` was
VERIFICATION SUCCESSFUL. `phi_function` merges only names that have an SSA record
on both paths. `symex_cpp_new` gave the new object none, so its first write in a
branch made no phi, and the path that skipped the write read it too. `symex_mem`
had the same bug for `malloc` (#6798). Its fix is now `declare_dynamic_object`,
which `symex_cpp_new` calls as well.

Wrong on master, under both solvers: `new T[n]` for a constant and a symbolic
`n`, for `int`, `double` and a class whose constructor leaves a member unset;
`operator new(n)` with a symbolic `n`; the same with the write in a callee, or in
a loop that a `return` can leave before the write. Right on master, because
something writes the object before the branch: `new T`, and `realloc`.

The four `_fail` tests are SUCCESSFUL on master and FAILED with the change.
`new_array_branch_write` pins the SUCCESSFUL side and passes both ways. All give
the same results under both solvers.

400 random programs of nested branches, copies and early exits over four kinds
of `new` storage, half under each solver, against an interpreter that enumerates
every path: master gives 30 false SUCCESSFUL, the change no wrong verdict.

The 465 tests outside the CHERI suites whose sources use `new` pass under
Bitwuzla, 45 s per test. Under Z3, 462 pass, and `ch14_3`, `ch14_4` and `ch9_7`
exceed 90 s on master too, with the same number of assignments. Of 969 more
tests of the C++ and k-induction suites, picked at random (4,290 in all),
one fails, `github_7797_flat_map_update`, which exceeds 100 s on master too with
the same number of assignments, and three are skipped. The 76 `esbmc/` tests named
after `malloc`, `alloca`, `realloc` or #6798 and the 1,144 unit tests pass. Two
`new int[64]` written under 800 branches cost 3,648 assignments against 3,646.

Not done: SV-COMP, the full corpus, line coverage. The change adds no branch, so
no Mode C proof is due. Found and not fixed:

- `int *p = new int; assert(*p == 0);` is VERIFICATION SUCCESSFUL. The value is
  indeterminate ([dcl.init]); `new int[2]` is right.
- `symex_mem_inf` and `__ESBMC_new_object`, both used by the Python models, do not
  declare their object either. Three probes found no wrong verdict, which does
  not settle it, so they were left alone.

Next run: the first of these, since it is a missed bug.
