# A store through an integer-derived pointer compared each member with every other

- **Belongs to:** §16 Q5, item 1
- **Continues:** "The record-size cache compared every member on a hit"
  (2026-12-11)

Linux x86-64, Release, Bitwuzla 0.9.0 and Z3 4.13.3, Ubuntu 24.04, LLVM 22.1.6, 4
cores, master `176cbd4a3`. Item 2 still needs a design; #14320 has the open Q6
shape and Q7 waits on SV-COMP.

Callgrind of the `int` probe (`scripts/perf/s9785_probe.py`, eight stores,
`--no-pointer-check --no-bounds-check --no-align-check --no-slice --unwind 1
--smt-formula-only`) at M = 1024 and 2048 shows two costs that still grow x4 per
doubling in symex:

- `merge_member_stores` read every recorded store for each member. It now groups
  the stores by member once per struct.
- `symex_assign_exclusive_if` compared the ranges of an arm with those of every
  outer arm. Each outer arm now also keeps a hull, ranges that hold for it and
  every arm before it. The scan goes from the nearest arm outwards and stops at
  the first hull disjoint from the arm. A condition that bounds nothing empties
  the hull, so arms inside it are still compared one by one.

Instructions, inclusive, in millions, master / change:

| Function | M = 1024 | M = 2048 |
|---|---|---|
| `arm_ranges_disjoint` and `arm_ranges_hull` | 314 / 9 | 1,258 / 18 |
| `merge_member_stores` | 225 / 16 | 879 / 30 |
| whole run | 13,127 / 12,604 | 25,096 / 22,945 |

"Symex completed", three runs each, 40 assignments throughout:

| M | master (s) | change (s) |
|---|---|---|
| 1024 | 1.73 to 1.89 | 1.74 to 1.80 |
| 2048 | 4.06 to 4.24 | 3.88 to 4.17 |
| 4096 | 9.81 to 10.05 | 9.03 to 9.37 |

So the gain is about 8% at M = 4096 and inside noise below that. For `arr` at M =
512 the whole run goes from 27,833 M to 27,711 M instructions.

The SMT-LIB text is the same on both binaries for `int` at M = 128 and 512, for
`arr` at M = 128, and for the 409 of 461 `esbmc/` and `esbmc-unix/` programs with
a cast to a pointer or an integer that reach a formula within 8 s. The other 52
write none on either.

No test here can see the speed-up without a clock, since the formula does not
change. The new tests pin what a wrong scan would lose, and pass on master too:

- `q5_arm_scan_choice{,_fail}`: an outer condition that bounds no offset, behind
  nearer arms that are disjoint. Both change their verdict if the hull is that of
  the nearest arm alone, or if no negation is kept.
- `q5_nested_arm_stores{,_fail}`: one store into two `short` members, also in a
  nested struct. Both fail if the stores inside a nested struct are dropped.

The four give the same results under both solvers. The 1,024 unit tests pass (the
Python frontend was not built). `ctest -R
'q5_|struct_arm|intptr_struct|github_9221|github_9831|github_10045|github_10087|github_9785|byte_update|union|bitfield|straddl'`
less the Python, Solidity, Jimple, Rust and `ir-ra` suites and
`github_9785_int_base_stores{,_fail}`: no failure in 297, 2 skipped. 115 of these
and the new tests pass with `--z3` appended. `ctest -L '^esbmc/$' -j3` in random
order with a 45 s per-test cap, cut after 560 s: 2,430 pass and 11 fail, all 11 on
master too. Five need Boolector (not built here), `github_12417_cone` exceeds the
cap, and five `static_reachability_check_pointer_*` were not investigated.

Not done: SV-COMP, the full corpus, line coverage, the Mode C proof. What still
grows x4 on this probe is `get_member_name_field` in the encoder, 280 M
instructions at M = 2048: `convert_member` copies and scans the names of all
members for each member read. Next run: that.
