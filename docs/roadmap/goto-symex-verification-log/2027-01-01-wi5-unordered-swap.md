# An `unordered_*` iterator did not follow its element through a swap

- **Belongs to:** WI-5 (§13.6), thirty-eighth step
- **Continues:** "An assignment to an `unordered_*` container left its old
  iterators valid" (`2026-12-31-wi5-unordered-assignment.md`), whose first
  uncovered case this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 22.1.6, 4
cores, master `17eeed681`. No Q step was taken: Q5 item 2 needs a design, #14413
has Q6, and Q7 waits on SV-COMP. #14518 and #14532 hold WI-4 and WI-6.

After `auto it = c.begin(); c.swap(d);`, `*it` read the element that `c` got from
`d`, in all four `unordered_*` containers. That failed valid programs, and
`c.erase(1); c.swap(d); *it` verified SUCCESSFUL although `it` is invalid. A swap
keeps iterators valid, and they refer to the same elements in the other container
([container.reqmts]).

The model keeps the elements inside the container, so a swap copies them. A
container now gets a number for its elements at its first swap, the numbers move
with the elements, and a table gives the container that holds each number. An
iterator looks its number up. Without a swap it reads no shared state. The three
iterator classes share a base for this, `slot_cursor.h`, and hold one pointer
where they held five.

Two designs were built and dropped. Reading the table's counter in every iterator
gave a false data race and took a program of two threads, without a swap, from 31
to 81 s. Starting the numbers in the constructor alone failed valid programs:
`<map>` and `<list>` assign to raw storage, so the numbers were arbitrary there. An
assignment now resets numbers that the table does not confirm.

Of the 19 new tests, 18 fail on master and all pass with the change, under both
solvers; `assign_in_list` passes on both and guards the raw storage. Each of these
mutations turns at least one: not swapping the rehash or the reuse counts, using
only the first or only the current number, numbering again at each swap, not
checking the numbers in an assignment, always resetting them there, and
`std::swap` on the numbers, which gives `--data-races-check` a false race that was
not investigated further.

300 random programs of inserts, erases, lookups, `clear`, assignments and swaps,
also with a temporary, over the four containers, half under each solver, were
compared with libstdc++ under `_GLIBCXX_DEBUG`, ASan and UBSan: the change agrees
on all. Master is wrong on 104, with 3 missed bugs and 101 false alarms.

The 198 other C++ tests that name an `unordered_*` container pass on both
binaries under Bitwuzla, and with `--z3` appended, less two that name a solver.
Time summed over them, one run each, four at a time, master / change: Bitwuzla
265.1 / 275.8 s, Z3 245.2 / 261.1 s. `ctest -L esbmc-cpp -j4` in random order with
a 45 s per-test cap, cut after 480 s: 1,811 of 4,470 pass and none fails. The 1,034
unit tests passed before the check in an assignment was added, which changes only
the headers of the model (the Python frontend was not built).

What costs more:

- Two sets in a `std::vector`, without a swap: 4.0 to 4.1 s on master, 6.0 to 6.3
  s with the change (Bitwuzla), since their numbers do not fold.
- The same with `v[0].swap(v[1])` and then `*v[1].begin()`: 1.1 to 1.3 s
  (Bitwuzla), but Z3 goes from 1.1 s to no verdict in 50 s.
- Two threads with a set each, `--context-bound 2`, no swap: 3,080 to 3,736
  interleavings, 32.9 to 51.6 s.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Not covered:

- An iterator made before the first swap of its container, once that container is
  destroyed: `{ set t; it = t.begin(); t.swap(c); } *it` is rejected. As on master.
- A reference or pointer to an element stays with the old container. As on master.
- After `d = std::move(c)`, an old iterator into `c` is rejected, as before.

Next run: the reference after a swap, or Q6 once #14413 is merged.
