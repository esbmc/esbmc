# An `insert` broke the `unordered_*` iterators made before it

- **Belongs to:** WI-5 (§13.6), thirty-fourth step
- **Continues:** "`++` of an invalid `unordered_*` iterator was not checked"
  (`2026-12-28-wi5-unordered-increment.md`), whose stored element count this
  closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4
cores, master `debe40132`. No Q step was taken: #13859 and #13868 have the two
open Q6 shapes, Q5 item 2 needs a design, and Q7 waits on SV-COMP.

An iterator copied the number of slots in use when it was made. After
`c.reserve(10); c.insert(1); auto it = c.begin(); c.insert(2);` it still held 1,
so `for (; it != c.end(); ++it)` walked past the new `end()` and a valid program
was VERIFICATION FAILED. An `end()` made before the insert also compared unequal
to one made after it.

An iterator now points at the container's count. That alone would turn an old
`end()` into an iterator to the new element, so past-the-end is a fixed position,
`END`, which `++` sets on reaching the end.

Of the 17 new tests, named `insert_{keeps,old_end,advanced_end}*`, 11 fail on
master and all pass with the change, under both solvers. The six that expect
SUCCESSFUL run clean with libstdc++ under `_GLIBCXX_DEBUG`, ASan and UBSan. The
other six are the `_deref_fail` ones, which guard the change: the `old_end` ones
turn SUCCESSFUL when the constructor does not set `END`, and the `advanced_end`
ones when `++` does not, under both solvers.

The 133 other C++ tests that name an `unordered_*` container pass on both
binaries under both solvers. Their summed time, one run each, four at a time,
master / change: Bitwuzla 237.8 / 233.8 s, Z3 200.0 / 198.8 s.

The cost where the element count is symbolic, N nondet `insert`s and then a loop
over the container, `--unwind 8`, "Runtime decision procedure", one run each, two
at a time, master / change. 80 more VCCs are left after simplification in each:

| Program | Bitwuzla (s) | Z3 (s) |
|---|---|---|
| set, N = 3 | 0.046 / 0.053 | 5.3 / 4.9 |
| set, N = 5 | 0.127 / 0.157 | 6.1 / 15.1 |
| set, N = 3, nondet erase | 0.154 / 0.268 | 8.3 / 9.7 |
| map, N = 3 | 0.229 / 0.244 | 24.6 / 14.3 |
| map, N = 5 | 0.502 / 0.525 | over 60 / over 60 |

Keeping the position and adding a past-the-end flag leaves as many VCCs and was
not better overall under Z3 (6.1 s on the second row, 49.5 s on the fourth).

Not done: SV-COMP, the full corpus, the unit tests, line coverage, the Mode C
proof. No other bundled header includes these two. Not covered, on master too:

- The rehash an `insert` may cause. Without a `reserve`, `++it` after an insert
  is now accepted, as `*it` already was. Master rejected it, for the wrong reason.
- The order of the elements. The model visits them in slot order, so
  `assert(n == 2)` on the elements from an old `begin()` holds, though the
  standard does not say where the new one goes. Master always gave 1.
- An iterator into a container that is then assigned to or swapped. An old
  `end()` equals the new one; master told them apart only if the counts differed.

Next run: the rehash an `insert` may cause, since it hides bugs.
