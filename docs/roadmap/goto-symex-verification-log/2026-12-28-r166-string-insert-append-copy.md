# `std::string` `insert`, `append` and `copy` wrote the wrong characters

- **Belongs to:** §15 M9, WI-4
- **Finding:** R166, High (false SUCCESSFUL, and false FAILEDs, default
  configuration), fixed
- **Continues:** "`std::string` `replace` with four iterators did nothing"
  (`2026-12-28-r165-string-replace-iterators.md`), whose "found and not fixed"
  items this closes, except the embedded NUL one

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `d68a0257c`. No Q step was taken: #13859 and #13868 edit Q6's
bound functions, Q5 item 2 needs a design, and Q7 waits on SV-COMP.

False SUCCESSFUL on master, each pinned by a `_fail` test:

- `insert(p, first, last)` with pointers did nothing: the template was declared
  and never defined.
- `insert(p, c)` returned an iterator that read the first character of the
  string, whatever `p` was.
- `append(2, '\0')` left the length unchanged.
- `copy(b, n, pos)` wrote `n + pos` characters, so `b[n]` changed.

False alarms on master: `insert(end(), c)`; `insert(p, first, last)` with string
iterators, which also took the count from the position of `last`;
`append(0, c)`; `copy` with a count above `size() - pos`, with `pos == size()`
or with a count of 0. `copy` into a buffer of exactly `n` bytes was reported as an
overflow when `pos > 0`. It now clamps the count and throws `std::out_of_range`
past the end, as `substr` does.

`PARSING ERROR` on master: `append`, `assign`, `insert` and `replace` of a string
with a position and no count; `replace(i1, i2, p, n)` with a `const char *`; and
the iterator that `insert(p, n, c)` returns.

The iterator forms of `insert` now call the index forms, which removes 160 lines
net from the model. The range form is one template for every iterator, and like
the standard's takes no part in overload resolution for integers. An insert at an
iterator outside the string reports `insert at an invalid iterator`; the old
message was `overflow`.

Of the 18 new tests, 17 fail on master and all pass with the change, under both
solvers. `string_copy_overrun_fail` passes on master as well: it pins that a
`copy` into a buffer that is too small is still reported. libstdc++ with ASan,
UBSan and `_GLIBCXX_DEBUG`, in C++11 and C++17, agrees with all but the two
`_capacity_fail` tests, which pin the model's 128-byte buffer.

`ctest -R 'esbmc-cpp/string/'`: 331 of 331 pass. The other 1,454 `esbmc-cpp*`
tests that include `<string>`, `<iostream>`, `<map>` or a like header, 45 s per
test: 1,449 pass and 5 are skipped here. The 132 tests of these suites that call
one of the four functions pass under Z3. The 114 of them that are not new take
89.6 s in all on master and 90.2 s with the change (Bitwuzla, one run each).

Not done: SV-COMP, the full corpus, the unit tests, the `irep_idt` and `level1t`
drivers. Found and not fixed: `replace(i1, i2, p, q)` with two `const char *` is
still a `PARSING ERROR`, and `assign(s, n)`, `append(s, n)` and `insert(pos, s,
n)` still reject a range with an embedded NUL (R162). Next run: the `level1t`
driver, which has not been measured since the encoding wall was removed.
