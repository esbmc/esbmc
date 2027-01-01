# An assignment to an `unordered_*` container left its old iterators valid

- **Belongs to:** WI-5 (§13.6), thirty-seventh step
- **Continues:** "An erased `unordered_*` iterator became valid when an `insert`
  reused its slot" (`2026-12-31-wi5-unordered-reused-slot.md`), whose second
  uncovered case this closes for the assignment, not for the swap

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.8.12, Ubuntu 24.04, LLVM 18, 4
cores, master `a47b24b95`. No Q step was taken: #14434 has Q5, #14413 has Q6, and
Q7 waits on SV-COMP.

`auto it = c.begin(); c.erase(1); c = d; *it` verified SUCCESSFUL in all four
`unordered_*` containers, and read an element of `d`. An assignment replaces the
elements, so it invalidates every iterator into the container, but the model
copied the slots and their erased bits over and left the iterators alone. Copy
and move assignment, and so `c = {2, 3}`, now count as a rehash, which
invalidates iterators.

A swap must not do that, since it keeps iterators valid ([container.reqmts]), and
both `swap` members and the generic `std::swap` were built on assignment. The
members now copy without counting. `unordered_set` and `unordered_map` had no
`swap` member, so `c.swap(d)` did not parse; they have one now, and `std::swap`
calls the member for all four.

Of the 12 new tests, named `assign_*`, the eight `_fail` ones are SUCCESSFUL on
master and FAILED with the change, under both solvers. `assign_valid` passes on
master for the two multi containers and does not parse there for the other two.
All four fail if `swap` counts as an assignment. With libstdc++ under
`_GLIBCXX_DEBUG`, ASan and UBSan, the valid ones run clean and the others abort.

160 random programs of inserts, erases, lookups, `clear` and copy, move and list
assignments over the four containers, half under each solver, were compared with
libstdc++ under `_GLIBCXX_DEBUG`: the change agrees on all, and master misses 29
of the 112 invalid ones.

The 186 other C++ tests that name an `unordered_*` container pass on both binaries
under Bitwuzla, and with `--z3` appended, less two that name a solver themselves.
Time summed over them, one run each, four at a time, master / change: Bitwuzla
329.6 / 342.5 s, Z3 362.6 / 336.4 s. The 1,027 unit tests pass (the Python
frontend was not built). `ctest -L esbmc-cpp -j4` in random order with a 45 s
per-test cap, cut after 290 s: 1,008 of 4,437 pass and four fail, all four on
master too: `github_7433{_fail,_throw_site_fail}`,
`github_8698_array_uncaught_fail` and `ch8_5`, which were not investigated.

Not done: SV-COMP, the full corpus, the Mode C proof. Not covered:

- A swap. An iterator does not follow its element into the other container, so
  `*it` after `c.swap(d)` reads the wrong element, and an iterator erased before
  the swap can become valid. As on master.
- An assignment of a container to itself keeps iterators valid here. libstdc++'s
  debug mode rejects them.
- After `d = std::move(c)`, an old iterator into `c` is rejected, where libstdc++
  lets it follow into `d`. As on master; the standard does not promise it.
- A reference or pointer to an element that was assigned over.

Next run: the swap.
