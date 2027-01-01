# `--all-witnesses` repeated a witness whose input holds a pointer

- **Belongs to:** WI-6 (§13.6), twenty-third step
- **Continues:** "`--all-witnesses` left out what a `malloc` block holds"
  (`2026-12-30-wi6-heap-contents.md`), whose pointer item this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3, Ubuntu 24.04, LLVM 18, 4 cores,
master `70bf7b7f8`. No Q step was taken: #14413 has Q6, Q5 item 2 needs a design,
and Q7 waits on SV-COMP. #14518 holds WI-4 and #14469 WI-5.

`int *p; assert(p != &x && p != &y);` has two witnesses. Master prints `[0] = 0`
16 times and stops at `--max-witnesses`. `model_value` turns a value that is not a
constant into zero, and an address is not one, so each witness blocked only
`p == NULL`. The same held for a pointer in a struct, an array, a VLA or a
`malloc` block.

`read_pointers` now takes each pointer of an input from the model and blocks its
object and its offset. The printed address cannot serve for that, since the model's
value names a whole object or element: a pointer one byte into an `int` prints as
`(signed char *)(&x) + 1`. The test generators still get zero, as a harness cannot
reproduce an address.

`smt_solver_baset` could not read the object or offset of a pointer that the
formula does not ask for, nor a struct or pointer in an array that is read only at a
symbolic index. `term_of` now projects the one, and takes the other from the array
(`element_in_model`), which adds no constraint while the model is read. Under
Bitwuzla an array of more than 1,024 elements has no term for an element the formula
never reads; that element counts as NULL, as an `int` counts as 0.

Oracle: 500 random programs over two pointers held in locals, a struct, an array, a
VLA, an array of structs, a flattened array or a `malloc` block, half under each
solver. The violating inputs were counted by enumeration. No count differs, and no
two witnesses of a program print alike. On master 23 of 40 differ.

Tests, under both solvers: seven of the eight `all_witnesses_pointer*_fail` tests
fail on master, and `all_witnesses_pointer` pins the `SUCCESSFUL` side.
`all_witnesses_pointer_large_fail` passes on master as well: it guards against an
unread element dropping out of the blocking clause, which ended the set early in a
draft of this change. Leaving the offset out of the blocking clause, printing the
model's value as it is, and not reading array elements each fail two tests.

The model reader serves every counterexample, so the output of both binaries was
compared on 600 randomly picked tests that expect `FAILED`: no difference apart
from times. `ctest -L '^esbmc/$' -j4` in random order with a 45 s per-test cap, cut
after 240 s: 1,571 pass, 15 are skipped and `all_witnesses_vla_unsat_fail` exceeds
the cap. It takes 60 s on master and 63 s here, one run each. Of the 315 tests
outside the Python, Solidity, Jimple, Rust and CHERI suites that ask for witnesses,
test cases or reports, 26 fail: that one, 22 that need the Python frontend, and
`github_10913{,_two_inputs}` and `cvc/github_10917`, which need solvers; none of
these is built here. Those with `--all-witnesses` give the same four failures with
`--z3` appended. The 1,028 unit tests pass.

Two witnesses of an uninitialised `int *a[1000]`, three runs each: 12.0 to 12.9 s
on master, 17.2 to 18.0 s with the change. The time goes to the blocking clause, one
chain of conjuncts that is superlinear on master too and is now longer. With one
witness both take 1.1 s. `int a[100000]` is unchanged, at 16 to 17 s.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. The CHERI
branch, which also blocks the capability, was not built. Found and not fixed:

- `pointer_logict::object_rec` starts the members of a struct at offset 1, so a
  counterexample prints `&s.b` as `&s.a`, on master too.
- A pointer in a union, or in an untyped block such as `malloc(3 * sizeof(int *))`,
  is an input by its bytes, so each address the object can have is one more witness.
- With `--tuple-sym-flattener`, a pointer no longer repeats but still prints as 0,
  now with an error message. An array of pointers throws, on master too.

Next run: the first of these, since it is in every counterexample.
