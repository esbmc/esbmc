# `std::string` `substr`, `+=` and `swap` stopped at an embedded NUL

- **Belongs to:** §15 M9, WI-4
- **Finding:** R169, High (false SUCCESSFUL, and false FAILEDs, default
  configuration), fixed
- **Continues:** "`std::string` `compare` with a position and a count gave a wrong
  result" (`2026-12-29-r168-string-compare-count.md`), whose three "found and not
  fixed" items this closes

Linux x86-64, Release, Bitwuzla 0.9 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4 cores,
master `f3311ad85`. No Q step was taken: #14112 has the open Q6 shape, Q5 item 2
needs a design, and Q7 waits on SV-COMP.

A `std::string` may hold NUL characters, but these members copied up to the first:

- `substr` built its result from a C string. For `t("a\0c", 3)`,
  `assert(t.substr(0, 3).size() != 3)` was VERIFICATION SUCCESSFUL.
- `swap` copied each string up to its first NUL and swapped the full sizes. The
  characters after the NUL kept their old values: after `a("a\0b", 3)` is swapped
  with `b("wxyz")`, `assert(b[2] != 'b')` was VERIFICATION SUCCESSFUL.
- The three forms of `+=` set the right size, but ended with a `strcpy`, so the
  characters after the NUL were open. That gave false alarms.

All now copy by size. `+=` of a string or a character calls `append`, which already
did. A result above the model's 128-byte buffer is still reported, now as `String
capacity exceeded` instead of an array bound in `strcpy`.

The third item, `string(t, pos, n)`, gives no false alarm on this master for `n`
inside the string, `n == npos` and `pos == size()`. `string_embedded_nul_substr`
pins the first and the default count.

Of the six new tests, five fail on master and all pass with the change, under both
solvers. `string_embedded_nul_concat_fail` passes on master as well, since an open
character can be any. The three that expect SUCCESSFUL run clean with libstdc++
under ASan, UBSan and `_GLIBCXX_DEBUG`.

The cost where the length is symbolic: `std::string s("abcdef", n)` with nondet `n
<= 6`, `--unwind 130`, "Runtime decision procedure", three runs each, master /
change, all SUCCESSFUL:

| Program | Bitwuzla (s) | Z3 (s) |
|---|---|---|
| `r += s` | 0.24 to 0.31 / 0.05 to 0.06 | 4.5 to 5.0 / 1.3 to 1.5 |
| `s += 'z'` | 0.24 to 0.39 / 0.03 to 0.06 | 15.8 to 20.5 / 0.25 to 0.30 |
| `r.swap(s)` | 0.06 to 0.11 / 0.04 to 0.06 | 0.23 to 0.60 / 0.10 to 0.12 |
| `s.substr(p, 3)`, size only | 0.25 to 0.27 / 0.20 to 0.47 | 0.36 to 0.39 / 0.37 to 0.45 |
| `s.substr(p)`, size and first character | 0.43 to 0.58 / 0.54 to 0.69 | 6.0 to 7.6 / 5.8 to 6.5 |
| `s.substr(p, 2) != "cd"` | 0.44 to 0.53 / 0.49 to 0.61 | 9.3 to 13.5 / 5.9 to 7.7 |

A `substr` that calls the substring constructor is shorter, but took 3.9 to 4.5 s
under Z3 on the fourth row, so it was not kept.

Of the 2,190 tests of the C++ suites that include `<string>`, `<iostream>`, `<map>`
or a like header, Bitwuzla, 45 s per test, nine do not match their expected output,
and all nine are the same on master: seven are KNOWNBUG and two need a CHERI build.
The 104 of them that name a string and `substr`, `+=`, `swap`, `push_back` or
`getline` have the same results on both binaries under both solvers; summed time,
one run each, master / change: Bitwuzla 152.2 / 147.3 s, Z3 226.4 / 203.5 s.
`list_sort_bug` and `template_sort_string_bug` exceed 45 s under Z3 on both.
`ctest -R 'esbmc-cpp/string/|string_view|stringstream|3387'`: 404 of 404. The 1,017
unit tests pass; the Python frontend was not built.

Not done: SV-COMP, the full corpus, the `irep_idt` and `level1t` drivers.
`assign(s, n)`, `append(s, n)` and `insert(pos, s, n)` still reject a range with an
embedded NUL, by the choice R162 records. Next run: the `level1t` driver, which has
not been measured since the encoding wall was removed.
