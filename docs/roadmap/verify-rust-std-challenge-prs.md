# ESBMC on the open verify-rust-std challenge PRs

**Measured 2026-12-03** with ESBMC master `73f30f95ca`. Master moves daily, so
treat the counts as a snapshot and re-measure before acting on one.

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
| 2 | #802 (Ch24, Vec part 2) | 179 of 283 (63%) | 9: invalid pointer at `ptr/mod.rs:1801`, misaligned reference casts | 95 timeouts |
| 3 | #752 (Ch8, SmallSort) | 129 of 247 (52%) | 10: `memcpy`/`memmove` unwinding assertion at the harness bound, incompatible base type | 48 timeouts, 60 out of memory |
| 4 | #725 (Ch10) | 4 of 6 | 0 | 1 timeout, 1 out of memory |
| 5 | #807 (Ch16) | 77 of 292 (26%) | 195, of which 184 are the `r_ok` false alarm | 8 timeouts, 12 out of memory |
| 6 | #744 (Ch18) | 85 of 843 (10%) | 719, of which 642 are the `r_ok` false alarm | 35 timeouts, 2 crashes |
| 7 | #741 (Ch22) | 5 of 30 | 17, all the `r_ok` false alarm | 5 timeouts, 1 out of memory, 2 crashes |
| 8 | #764 (Ch22) | 4 of 26 | 20, all an array-bounds alarm in `__memmove_impl` | 1 timeout, 1 out of memory |
| 9 | #804 (Ch23) | 8 of 213 | 0 | 205 refused |

CBMC's FAILED verdicts on #744 (35), #804 (15) and #725 (3) are `should_panic`
harnesses, where FAILED is the expected result. Of #744's 35 shared FAILED
verdicts, 12 agree by coincidence: ESBMC fails a different property.

## What would move the ranking

| Cause | Harnesses | Tracked |
|---|---|---|
| `__CPROVER_r_ok` in a goto-binary raises its own "invalidated dynamic object" claim, even inside an `\|\|` that is already true | about 840 (#744, #807, #741) | esbmc#11421 |
| `__CPROVER_array_set` on a heap buffer is refused on the `--binary` path | 205 (#804) | esbmc#11424 |
| A VLA in a goto-binary gets no dynamic size, so a read through a pointer into it fails the bounds check (reached via `__CPROVER_havoc_slice`, reported in `__memmove_impl`) | 20 (#764) | esbmc#11426 |
| `posix_memalign` keeps CBMC's unaligned library body, so `data.is_aligned()` fails (`slice/iter.rs:4207`); CBMC passes only through its object encoding | 74 (#744) | esbmc#11427 |

Fixing esbmc#11421 alone would bring #807 and #744 close to the top three.

The measured harness lists, per-harness verdicts and logs are kept outside the
repository, in the benchmark run directory
`20261203-prs_esbmc-73f30f95ca_vs_cbmc-6.11_T900`.
