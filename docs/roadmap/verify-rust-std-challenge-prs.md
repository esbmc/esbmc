# ESBMC on the open verify-rust-std challenge PRs

**Measured 2026-12-03** with ESBMC master `73f30f95ca`; the #804 row was
re-measured on 2026-12-04, after esbmc#11442 and esbmc#11450. Master moves daily,
so treat the counts as a snapshot and re-measure before acting on one.

**Related:** [`verify-rust-std-challenge-28-plan.md`](verify-rust-std-challenge-28-plan.md)
and [`cprover-support-roadmap.md`](cprover-support-roadmap.md) (how ESBMC reads
Kani's CBMC goto-binaries). Bare `#N` numbers are verify-rust-std PRs; ESBMC ones
are written `esbmc#N`.

## Question

Which open challenge PR is ESBMC most likely to verify today, judged by how
often it reaches the verdict CBMC reaches on the same harness?

## Method

- **Harnesses:** the ones each PR adds, plus main harnesses whose lines the PR
  touches (only #744 has any: 44).
- **Pipeline:** Kani `53cb531`'s post-codegen steps (`goto-cc`, the DFCC
  instrumentation, `--add-library`, generated bodies), then CBMC 6.11 or ESBMC
  `--binary` on the same goto-binary. CBMC stands in for Kani; this is not a run
  of the pinned Kani itself.
- **Limits:** 900 s CPU and 15 GB per run, 3,976 runs in all.
- **Not measured:** #621 (Ch21). Kani panics while compiling core
  (`body.rs:680: Kani can only insert instructions after terminators that have
  a target field`).

## Ranking

"Same verdict" counts harnesses where both tools report SUCCESSFUL or both report
FAILED. "Different verdict" means one reports SUCCESSFUL and the other FAILED.

| Rank | PR (challenge) | Same verdict as CBMC | Different verdict | ESBMC timeout or out of memory |
|---|---|---|---|---|
| 1 | #684 (Ch4, BTree node) | 34 of 48 (71%) | 4: invalid pointer, `node.rs:652` | 3 timeouts, 7 out of memory |
| 2 | #804 (Ch23, Vec part 1) | 141 of 213 (66%) | 1: misaligned pointer in `Vec::insert_mut` (`vec/mod.rs:2349`, `check_insert_large`) | 71 timeouts |
| 3 | #802 (Ch24, Vec part 2) | 179 of 283 (63%) | 9: invalid pointer at `ptr/mod.rs:1801`, misaligned reference casts | 95 timeouts |
| 4 | #752 (Ch8, SmallSort) | 129 of 247 (52%) | 10: `memcpy`/`memmove` unwinding assertion at the harness bound, incompatible base type | 48 timeouts, 60 out of memory |
| 5 | #725 (Ch10) | 4 of 6 | 0 | 1 timeout, 1 out of memory |
| 6 | #807 (Ch16) | 77 of 292 (26%) | 195, of which 184 are the `r_ok` false alarm | 8 timeouts, 12 out of memory |
| 7 | #744 (Ch18) | 85 of 843 (10%) | 719, of which 642 are the `r_ok` false alarm | 35 timeouts, 2 crashes |
| 8 | #741 (Ch22) | 5 of 30 | 17, all the `r_ok` false alarm | 5 timeouts, 1 out of memory, 2 crashes |
| 9 | #764 (Ch22) | 4 of 26 | 20, all an array-bounds alarm in `__memmove_impl` | 1 timeout, 1 out of memory |

CBMC's FAILED verdicts on #744 (35), #804 (15) and #725 (3) are `should_panic`
harnesses, where FAILED is the expected result; ESBMC now reports FAILED on all
15 of #804's. #804's 205 refusals on 2026-12-03 were esbmc#11424; CBMC solves the
71 harnesses ESBMC still times out on in a median of 9.5 s, and they fall in
families of three or four element types each (`push`, `insert`, `append`,
`split_off`, `extend_trusted`, `extract_if`). Of #744's 35 shared FAILED
verdicts, 12 agree by coincidence: ESBMC fails a different property.

## What would move the ranking

| Cause | Harnesses | Tracked | Fixed by |
|---|---|---|---|
| `__CPROVER_r_ok` in a goto-binary raises its own "invalidated dynamic object" claim, even inside an `\|\|` that is already true | about 840 (#744, #807, #741) | esbmc#11421 | esbmc#11442 |
| `__CPROVER_array_set` on a heap buffer is refused on the `--binary` path | 205 (#804) | esbmc#11424 | esbmc#11450 |
| A VLA in a goto-binary gets no dynamic size, so a read through a pointer into it fails the bounds check (reached via `__CPROVER_havoc_slice`, reported in `__memmove_impl`) | 20 (#764) | esbmc#11426 | esbmc#11438 |
| `posix_memalign` keeps CBMC's unaligned library body, so `data.is_aligned()` fails (`slice/iter.rs:4207`); CBMC passes only through its object encoding | 74 (#744) | esbmc#11427 | esbmc#11444 |

All four fixes were merged on 2026-12-04. Only #804 has been re-measured since;
the rows of #725, #741, #744, #764 and #807 still show the 2026-12-03 counts.

The measured harness lists, per-harness verdicts and logs are kept outside the
repository, in the benchmark run directory
`20261203-prs_esbmc-73f30f95ca_vs_cbmc-6.11_T900`.

## Competing solutions per open challenge

**Counted 2026-12-04** from the open verify-rust-std PRs, each assigned to the
challenge its title names. Solutions are reviewed first come, first served
(`doc/src/general-rules.md`), and every tool a solution uses must already be
approved and integrated.

Every open challenge already has at least one open, non-draft solution PR, so
none is uncontested. Fewest first:

| Challenge | Reward (USD) | Open solution PRs, oldest first | Drafts |
|---|---|---|---|
| Ch2, raw-pointer intrinsics | 10,000 | #668 | #775, #777 (maintainer harness fixes) |
| Ch13, `CStr` | 10,000 | #670 | #798 |
| Ch4, BTree node | 10,000 | #577, #684 | |
| Ch7, atomics | 10,000 | #578, #683 | #803 |
| Ch18, slice iter | 10,000 | #651, #744 | |
| Ch26, `Rc` | 10,000 | #582, #661 | |
| Ch27, `Arc` | 10,000 | #587, #817 | |
| Ch30, integer logarithms | TBD | #749, #750 | #788 |
| Ch31, `BinaryHeap` | TBD | #754, #758 | |
| Ch10, `String` | 10,000 | #558, #702, #725 | |
| Ch21, substring `str::pattern` | 25,000 | #538, #621, #721 | #664, #761 |
| Ch25, `VecDeque` | 10,000 | #564, #605, #681 | |
| Ch29, boxed | 15,000 | #589, #669, #795 | |
| Ch16, iterators | 10,000 | #549, #602, #632, #807 | |
| Ch17, slice | 10,000 | #603, #657, #703, #742 | |
| Ch20, char `str::pattern` | 25,000 | #537, #620, #722, #740 | |
| Ch23, `Vec` part 1 | 15,000 | #569, #598, #692, #804 | #561 |
| Ch24, `Vec` part 2 | 15,000 | #570, #599, #689, #802 | #562 |
| Ch22, `str` iter | 10,000 | #557, #706, #741, #763, #764 | |
| Ch28, flt2dec | 5,000 | #596, #601, #606, #760, #819 | |
| Ch8, SmallSort | 10,000 | #576, #678, #694, #701, #752, #762 | |

None of the PRs measured above is the oldest solution for its challenge: #684
and #744 are second of two, #725 is third of three, and #804 and #807 are fourth
of four. Their harnesses remain useful as benchmarks of ESBMC against CBMC
whichever solution is merged.
