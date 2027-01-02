# `std::unique_ptr` had no member types, so `irep2_expr.cpp` did not parse

- **Belongs to:** §13.6 WI-4
- **Continues:** "A pointer stored in a byte buffer was not known when read back"
  (`2026-12-31-wi4-pointer-bytes.md`), whose next step, a driver that calls
  `level1t::rename` itself, this starts

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `491840668`. No Q step was taken: Q5 item 2 needs a design, #14677
has Q6, and Q7 waits on SV-COMP.

The driver makes a `symbol2t` and calls `l1.rename(sym, 1u)` and `l1.rename(sym,
2u)`, with the shadow `string_pool.h` of the earlier entries. With the headers
alone it gives no verdict in 75 s: the functions that build a type have no body, so
the symbol's type is arbitrary. Including `irep2_type.cpp` and `irep2_expr.cpp`
gives a `PARSING ERROR` from two gaps in the library models:

- `std::unique_ptr` has no `element_type`, which `cmp_memoised` names. **Fixed
  here**: both forms now have `pointer`, `element_type` and `deleter_type`
  ([unique.ptr.single.general]). `pointer` is the deleter's own `pointer` type
  where it has one, and the model stores and returns that type, where it took
  `T *` before.
- `std::string::append(const char *, const char *)` is rejected. #14472 is open
  for it, so it is not fixed here. The runs below use a copy of `irep2_expr.cpp`
  with that one call replaced.

`unique_ptr_member_types{,_fail}` are a `PARSING ERROR` on master and give the
expected verdict with the change, under both solvers. Both agree with a native
build against libstdc++; the passing one was also compared in C++17, 20 and 23.

**The driver has no result yet.** With both files parsed it reports `VERIFICATION
SUCCESSFUL` in 35 s under both solvers, and that verdict is vacuous: it stays
`SUCCESSFUL` when the assertion expects 3 for 2, and when `rename` stores `frame +
1`. `--unwind 3 --no-unwinding-assertions` cuts the `std::string` constructor from a
literal (loop 209, `cpp/string:1253`), which a file-scope string runs before `main`.
With `--unwindset 209:80` a failing assertion at the start of `main` is reported,
and the driver then gives no verdict in 110 s, nor in 90 s with a nil type or an
`empty_type2t` for the symbol. One gdb sample of each of three such runs is in
`carry_foreign_reads` (`state/goto_symex_state.cpp`), which walks the whole stored
value again at each assignment.

The 106 C++ regression tests that include `<memory>` or name a smart pointer pass
under Bitwuzla, and with `--z3` appended where a test names no solver. `ctest -L
esbmc-cpp -j3` in random order with a 60 s per-test cap, cut after 420 s: 1,138
pass and none fails. The 1,041 unit tests pass (the Python frontend was not built).
The `--z3`, `esbmc-cpp` and unit runs came before a local copy of `void_t` in the
model was replaced by the library's own; the 106 were run again under Bitwuzla and
the two new tests under both solvers after that.

Not done: SV-COMP, the full corpus. Still missing from the model: comparisons of a
`unique_ptr` with a custom `pointer` against a raw pointer of that type.

Next run: `carry_foreign_reads` on this driver. Check a probe at the start of `main`
before reading any verdict of a driver that includes ESBMC's own `.cpp` files.
