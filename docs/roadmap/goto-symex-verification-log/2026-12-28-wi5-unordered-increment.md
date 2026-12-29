# `++` of an invalid `unordered_*` iterator was not checked

- **Belongs to:** WI-5 (§13.6), thirty-third step
- **Continues:** "M9 (WI-5, thirty-second step)" (2026-12-24), whose first
  uncovered case this closes

Linux x86-64, Release, Bitwuzla and Z3 (the versions the build downloads),
Ubuntu 24.04, LLVM 22.1.6, 4 cores, master `a76993dee`.

`it = c.find(1); c.erase(it); ++it` verified SUCCESSFUL in all four
`unordered_*` containers, and so did `++` after a `rehash` and `++c.end()`.
Each is undefined: `++` needs a dereferenceable iterator
([iterator.iterators]). `operator++` of the three iterator classes now asserts
`is_valid()`, the check `*` and `->` already make. The postfix form goes
through the prefix one. `c.erase(it++)` stays valid, because the increment
happens before the erase.

Eleven tests named `increment_*` under `regression/esbmc-cpp/unordered_*`: the
nine `_fail` ones are SUCCESSFUL on master and FAILED with the change, and the
two `increment_iterator_valid` pass both ways, all under both solvers. Each of
the three classes has a `_fail` test. The 122 other tests that name an
`unordered_*` container pass on both binaries under both solvers. Their summed
time, one run each, four at a time, master / change: Bitwuzla 216.6 / 216.0 s,
Z3 179.1 / 175.5 s. `ctest -R 'esbmc-cpp/unordered'`: 112 of 112. No other
bundled header includes these two, so the C suites were not run.

Found and not fixed, on master too: an iterator keeps the element count of the
moment it was made, so a valid program gets a false alarm. After `c.reserve(10);
c.insert(1); auto it = c.begin(); c.insert(2);` the element `++it` reaches is
reported as "dereference of an invalidated unordered_set iterator", and a loop
`for (; it != c.end(); ++it)` fails too: with an unwinding assertion on master,
with the new check now.

Not covered: an iterator into a container that is then assigned to, the rehash
an `insert` may cause, an erased slot that a later `insert` reuses, and
`erase(iterator)` of `unordered_multiset` and `unordered_multimap`, which they
do not have. Not done: SV-COMP, the full corpus. Next run: the stored element
count, since it is a wrong verdict on a valid program.
