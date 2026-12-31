# An erased `unordered_*` iterator became valid when an `insert` reused its slot

- **Belongs to:** WI-5 (§13.6), thirty-sixth step
- **Continues:** "The rehash an `insert` may cause in an `unordered_*` container
  was not checked" (`2026-12-29-wi5-unordered-insert-rehash.md`), whose reused
  slot this closes, up to the count below

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `176cbd4a3`. No Q step was taken: #14320 has Q6,
Q5 item 2 needs a design, and Q7 waits on SV-COMP. #14346 and #14250 hold the
current steps of WI-4 and WI-6.

`c.insert(1); auto it = c.begin(); c.erase(1); c.insert(2); *it` verified
SUCCESSFUL in all four `unordered_*` containers, and read 2. It is undefined:
`erase` invalidates the iterators to the erased element ([unord.req.general]). An
iterator was checked against the bit that marks its slot erased, and the second
`insert` takes the same slot and clears the bit. `++it` and `c.erase(it)` were
accepted too, as was `*it` after `clear` and an `insert`.

The container now counts, for each slot, how often an insert has reused it. An
iterator keeps the counts of the moment it reached its slot, and is invalid once
the count of its slot differs. The counts are modulo 4, in two 64-bit masks
(`slot_reuses.h`). So a bug is still missed when a slot was reused exactly 4, 8,
... times since the iterator was made. The check cannot reject a valid program.

Exact counts were built first, in an array of 64 counts or of the last reuse of
each slot. With the counts, `++` at a symbolic index took symex from 0.15 s to 5.9
s on the first row below. With the last reuse, symex was fast, but the array made
Z3 slower, even when no iterator read it: none of the six variants of `set, N =
3, nondet erase` described below finished in 50 s.

Of the 14 new tests, named `reused_slot_*`, the ten `_fail` ones are SUCCESSFUL on
master and FAILED with the change, and the four `reused_slot_valid` pass both
ways, all under both solvers. With libstdc++ under `_GLIBCXX_DEBUG`, ASan and
UBSan, the valid ones run clean and the others abort on the iterator. Each of
these mutations turns at least one test: dropping the high bits, not refreshing
the counts in `++`, and dropping them when a `const_iterator` is made from an
`iterator`.

399 random programs of up to ten inserts, erases, lookups, `clear` and `reserve`
calls over the four containers, half under each solver, were compared with the
rules written in Python: the change agrees on all, and master misses 12 of the 137
invalid ones.

The 172 other C++ tests that name an `unordered_*` container pass on both binaries
under both solvers. Time summed over them and the new ones, one run each, four at a
time, master / change: Bitwuzla 199.8 / 202.8 s, Z3 185.9 / 187.4 s. The 1,024
unit tests pass (the Python frontend was not built). No other bundled header
includes these two.

The cost where the element count is symbolic, `reserve(8)`, N nondet `insert`s
and then a loop over the container, `--unwind 8`, Bitwuzla, one run each, master /
change:

| Program | Symex (s) | "Runtime decision procedure" (s) |
|---|---|---|
| map, N = 3 | 0.154 / 0.189 | 0.120 / 0.097 |
| map, N = 5 | 0.181 / 0.229 | 0.258 / 0.216 |
| map, N = 3, nondet erase | 0.163 / 0.203 | 0.233 / 0.226 |
| set, N = 3 | 0.130 / 0.164 | 0.036 / 0.034 |
| set, N = 5 | 0.162 / 0.206 | 0.100 / 0.090 |
| set, N = 3, nondet erase | 0.122 / 0.155 | 0.112 / 0.095 |

Z3 is slower on such programs. Six variants of each of two of them, with keys
below 6, 7, 8, 9, 11 and 12, 50 s cap, four at a time: `set, N = 3, nondet erase`
takes 3.9 to 6.0 s on master and 6.5 to 9.2 s with the change; `set, N = 3` takes
13.2 to 32.1 s on master, and with the change one finishes, in 30.3 s, and five
exceed the cap.

Not done: SV-COMP, the full corpus, the Mode C proof. Not covered:

- A reference or pointer to an erased element, which is as invalid as the iterator.
- An iterator into a container that is then assigned to or swapped.
- The first insert into an empty container, and the bucket count of a copy, as the
  previous entry records.

Next run: the assignment, since `copy_elements` can make an erased iterator valid
again.
