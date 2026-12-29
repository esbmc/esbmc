# The rehash an `insert` may cause in an `unordered_*` container was not checked

- **Belongs to:** WI-5 (§13.6), thirty-fifth step
- **Continues:** "An `insert` broke the `unordered_*` iterators made before it"
  (`2026-12-28-wi5-unordered-insert-iterator.md`), whose first uncovered case
  this closes

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 18, 4
cores, master `78960e7a0`. No Q step was taken: #13859 has Q6, Q5 item 2 needs a
design, and Q7 waits on SV-COMP. #14015 and #13982 hold the next steps of WI-4
and WI-6.

`c.insert(1); auto it = c.begin(); c.insert(2); *it` verified SUCCESSFUL in all
four `unordered_*` containers. It is undefined: an insert leaves iterators valid
only while the elements number at most `max_load_factor() * bucket_count()`
([unord.req.general]), and nothing here asks for two buckets. An insert past
that point now counts as a rehash, which invalidates iterators and keeps
references.

The number of buckets is the last count given to `reserve`, `rehash` or the
constructor, or the most elements held so far if that is larger. The second needs
no new member: a slot is added only when none is erased, so `size_` is that
number. The rehash is not a nondet choice. An implementation may rehash there, so
a use of the old iterator is undefined on every such path, and the count stays a
constant.

Of the 13 new tests, named `insert_rehash_*`, the nine `_fail` ones are SUCCESSFUL
on master and FAILED with the change, and the four `insert_rehash_valid` pass both
ways, all under both solvers. The valid ones run clean with libstdc++ under
`_GLIBCXX_DEBUG`, ASan and UBSan. Each of these mutations turns at least one
test: `>` for `>=` in the limit, a rehash on every new slot, and dropping the
constructor's count, the count a copy takes over, or the lowering by `rehash`.

110 random programs of up to nine inserts, erases, lookups, `reserve` and
`rehash` calls over the four containers, half under each solver, were compared
with the rule above written in Python: the change agrees on all, and master
misses 12 of the 51 invalid ones.

The 150 other C++ tests that name an `unordered_*` container pass on both
binaries under both solvers. Their summed time, one run each, four at a time,
master / change: Bitwuzla 233.6 / 228.1 s, Z3 200.2 / 197.8 s. `ctest -R
'esbmc-cpp/unordered'`: 142 of 142, and the
1,015 unit tests pass. No other bundled header includes these two.

The cost where the element count is symbolic, N nondet `insert`s and then a loop
over the container, `--unwind 8`, "Runtime decision procedure", one run each. The
number of VCCs does not change:

| Program | Bitwuzla (s), master / change | Z3 (s), master / change |
|---|---|---|
| set, N = 3 | 0.034 / 0.031 | 1.3 / 5.9 |
| set, N = 5 | 0.089 / 0.072 | 7.3 / 9.3 |
| map, N = 3 | 0.255 / 0.299 | over 40 / 23.8 |
| map, N = 5 | 0.459 / 0.389 | not run |

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. Not covered:

- The first insert into an empty container. `bucket_count()` is 1 in the model, so
  it cannot rehash, but the standard lets a new container start with none.
- A copy takes over the bucket count, which the standard does not promise.
- `bucket_count()` stays 1 after a `reserve`; #14062 changes that, and edits
  the same lines of `rehash`.
- An iterator into a container that is then assigned to or swapped, and an erased
  slot that a later `insert` reuses.

Next run: the reused slot, since it makes an erased iterator valid again.
