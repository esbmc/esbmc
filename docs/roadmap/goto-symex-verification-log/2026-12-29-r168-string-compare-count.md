# `std::string` `compare` with a position and a count gave a wrong result

- **Belongs to:** §15 M9, WI-4
- **Finding:** R168, High (false SUCCESSFUL, and false FAILEDs, default
  configuration), fixed
- **Continues:** "`std::string` `insert`, `append` and `copy` wrote the wrong
  characters" (`2026-12-28-r166-string-insert-append-copy.md`), whose
  `replace(i1, i2, p, q)` item this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `964de7b23`. No Q step was taken: #13859 edits Q6's bound
functions, Q5 item 2 needs a design, and Q7 waits on SV-COMP.

[string.compare] clamps the counts to `min(n, size() - pos)` and throws
`std::out_of_range` only for a position past the end. The model asserted `pos +
n <= length()` and compared `n` characters. With `n == npos` the sum wrapped, the
assertion passed, and the strings were compared as if one had `npos` characters:
for `s` = "abc", `assert(s.compare(1, std::string::npos, "bc") != 0)` is
VERIFICATION SUCCESSFUL on master. A count past the end, `pos == size()` and a
second count of 0 were reported as `overflow`, and a position past the end did
not throw.

These were `PARSING ERROR`s: `compare(pos, n, s, n2)` with a pointer and a count,
`compare(pos, n, t, pos2)` without the second count, and `replace(i1, i2, p, q)`
with two `const char *`. `compare` with a pointer and a count accepts an embedded
NUL or a missing terminator, and reads the last character of the range, so that
a range that is too long is reported also where the comparison ends early.

The 11 new tests fail on master and pass with the change, under both solvers;
`string_compare_npos{,_string}_fail` are SUCCESSFUL on master.
`string_compare_pointer_count_past_end_fail` fails its regex when that read is
dropped. The assertions of the four tests that expect SUCCESSFUL hold with
libstdc++ under ASan, UBSan and `_GLIBCXX_DEBUG`.

The 57 other `esbmc-cpp*` tests that include `<string>` and call `compare` or
`replace` pass on both binaries under both solvers. Of the 1,889 `esbmc-cpp*`
tests that include `<string>`, `<iostream>`, `<map>` or a like header, 45 s per
test, 1,886 pass; `github_8698_string_view_uncaught_fail`, `ch8_5` and
`github_7433_library_fail` fail on master too. The 1,130 unit tests pass.

Not done: SV-COMP, the full corpus, the `irep_idt` and `level1t` drivers. Found
and not fixed, all on master, under both solvers:

- `substr` stops at an embedded NUL: for `t("a\0c", 3)`,
  `assert(t.substr(0, 3).size() != 3)` is VERIFICATION SUCCESSFUL.
- `+=` and `swap` do too, and so does the constructor `string(t, pos, n)`. They
  leave the later characters open, which gives false alarms.
- `string(t, pos, npos)` gives a false alarm, and so does `string(t, size())`.

`assign(s, n)`, `append(s, n)` and `insert(pos, s, n)` still reject a range with
an embedded NUL (R162). Next run: `substr` and the substring constructors, then
the `level1t` driver.
