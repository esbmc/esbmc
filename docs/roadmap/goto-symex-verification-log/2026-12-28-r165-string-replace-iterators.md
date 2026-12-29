# `std::string` `replace` with four iterators did nothing

- **Belongs to:** §15 M9, WI-4
- **Finding:** R165, High (false SUCCESSFUL, and false FAILEDs, default
  configuration), fixed
- **Continues:** "§15 M9 (R164)" (2026-12-24), whose three "found and not
  fixed" items this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4
cores, master `0486a02fa`. No Q step was taken: #13770 and #13809 edit Q6's
bound functions, Q5 item 2 needs a design, and Q7 waits on SV-COMP.

- `replace(i1, i2, i3, i4)` returned the string unchanged, so
  `string_replace_iterator_range_fail` is VERIFICATION SUCCESSFUL on master. It
  now calls the pointer-and-count form, which copies its source first, and
  asserts that `[i3, i4)` is a live range of one string.
- `append(x, 1, npos)` reported `basic_string overflow`. [string.append] clamps
  the count to `min(n, size() - pos)` and throws `std::out_of_range` only for a
  position past the end, as `assign` and `insert` already did in the model. A
  result above the model's 128-byte buffer reports `String capacity exceeded`.
- `insert(pos, x)` with a const `x` was a `PARSING ERROR`, and so was a
  temporary. The string sources of `assign`, `append`, `insert` and `replace`
  are now const references.
- With const references alone, `append({'d', 'e'})` would have compiled as 100
  copies of `'e'`, through `basic_string(size_t, char)`. `std::string a{'d',
  'e'}` already did on master. The model now has the `initializer_list`
  constructor of [string.cons].

`string_replace_10` and `string_replace_final` assert the result of the
four-iterator form and pass on master, because `--unwind 25
--no-unwinding-assertions` assumes those paths away. With `--unwind 130`,
`string_replace_10` fails on master and passes with the change.

Of the 15 new tests, 14 fail on master and all pass with the change, under both
solvers. `string_replace_pointer_range_fail` passes on master as well: it pins a
wrong count, taken from `pos`, in a first version of this change. The six that
expect SUCCESSFUL also run clean with libstdc++. `ctest -R
'esbmc-cpp/string/|string_view|stringstream|github_.*string|3387'`: 383 of 384
pass. The other 1,411 `esbmc-cpp*` tests that include `<string>`, `<iostream>`,
`<map>` or a like header, 45 s per test: 1,409 pass. The three failures,
`github_8698_string_view_uncaught_fail`, `ch8_5` and `github_7433_library_fail`,
are on master too. Under Z3, 322 of the 329 tests in these suites that call one
of the four functions, new ones included, pass; the other seven exceed 45 s on
master too. The 993 unit tests pass.

Not done: SV-COMP, the full corpus, the `irep_idt` and `level1t` drivers. Found
and not fixed, all on master, each valid with libstdc++: `append(0, c)`,
`insert(end(), c)`, `insert(p, first, last)` with a whole source range, and
`copy(b, n, pos)` with `n` above the length are reported as overflows;
`append(2, '\0')` leaves the length unchanged; `append(x, pos)` without a count and
`replace(i1, i2, p, q)` with `const char *` are `PARSING ERROR`s. `insert(pos, s, n)`
still rejects a range with an embedded NUL (R162). Next run: the `level1t`
driver, which has not been measured since the encoding wall was removed, or
these calls.
