# The encoder scanned a struct's member names for each member it read

- **Belongs to:** §16 Q5, item 1
- **Continues:** "A store through an integer-derived pointer compared each member
  with every other" (`2026-12-31-q5-member-arm-scans.md`), whose next step this is

Linux x86-64, Release, Bitwuzla and Z3, Ubuntu 24.04, LLVM 18, 4 cores, master
`899bbe28e`.

`get_member_name_field` copied the names of all members and scanned them for each
member read or updated, so encoding all M members of a struct cost Θ(M²). The
solver now keeps the position of each name in a table per struct type. A second
map finds the table by type node, because a lookup by type compares every member
when equal types are distinct nodes: of 53 regression programs that reach this
code, 14 have more nodes than types, up to 49 nodes for one type.

Callgrind of `scripts/perf/s9785_probe.py`, eight stores, `--no-pointer-check
--no-bounds-check --no-align-check --no-slice --unwind 1 --smt-formula-only`,
inclusive instructions in millions, master / change:

| Probe | `get_member_name_field` | whole run |
|---|---|---|
| `int`, M = 512 | 19.7 / 0.6 | 7,511 / 7,491 |
| `int`, M = 1024 | 73.0 / 1.3 | 12,594 / 12,522 |
| `int`, M = 2048 | 280.2 / 2.5 | 22,922 / 22,644 |
| `arr`, M = 512 | 35.7 / 0.6 | 27,697 / 27,673 |

The growth per doubling goes from x3.8 to x2. The whole run gains 1.2% at M =
2048, which the clock does not show: "Encoding to solver time" at M = 4096 is 5.52
to 5.74 s on master and 5.42 to 5.56 s with the change, three runs each.

The SMT-LIB text is the same on both binaries for `int` at M = 128 and 512, for
`arr` at M = 128, and for all 727 `esbmc/` and `esbmc-unix/` programs with a
struct, of 957 tried, that write a whole formula within 8 s.

`unit/solvers/member_positions.test.cpp` is the gate without a clock: equal types
must share one table, by address. It fails when each node has its own table, when
all types share one, and when a repeated name takes its last position.
`q5_member_index{,_fail}` pass on master too; both change their verdict, under
both solvers, when all types share one table.

The 1,027 unit tests pass (the Python frontend was not built). `ctest -R
'q5_|struct|intptr|github_9221|github_9831|github_10045|github_10087|github_9785|byte_update|union|bitfield|straddl|tuple'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: of 882, four fail, which need Boolector
(not built here), and 2 are skipped. 118 `esbmc/` tests of these pass with `--z3`
appended. `ctest -L '^esbmc/$' -j2` in random order with a 45 s per-test cap, cut
after 560 s: 1,607 pass and eight fail. Seven need Boolector, and
`proof_cache_incremental` found a proof store left by an earlier run; it passes
without one.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. What still
grows x4 on this probe, exclusive, at M = 2048: copying and destroying the operand
vector of a size-M expression in `expr2t::clone`, 60 M and 64 M, and
`struct_union_get_component_number` under `member2t::do_simplify`, 25 M. All are
small next to the 22,644 M of the run, so item 1 has little left; item 2 still
needs a design.
