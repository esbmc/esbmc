# ESBMC on the open verify-rust-std challenge PRs

**Measured 2026-12-03** with ESBMC master `73f30f95ca`; the #804 row was
re-measured on 2026-12-04, after esbmc#11442 and esbmc#11450, and the other
rows on 2026-12-05 (see "Re-measured 2026-12-05"). Master moves daily,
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

All four fixes were merged on 2026-12-04; the re-measurement below includes
them.

## Re-measured 2026-12-05

ESBMC master `522f37dcb8`, 3,600 s CPU and 24 GB per harness (against 900 s and
15 GB above), on goto-binaries regenerated from the same PR heads with the same
Kani commits. The CBMC verdicts are the 2026-12-03 ones, matched by harness
name.

| PR (challenge) | Same verdict as CBMC | 2026-12-03 | Different verdict | ESBMC timeout, out of memory or other |
|---|---|---|---|---|
| #744 (Ch18) | 681 of 843 (81%) | 85 | 34 | 124 timeouts, 2 crashes, 2 where CBMC timed out |
| #741 (Ch22) | 25 of 30 (83%) | 5 | 0 | 2 timeouts, 1 out of memory, 2 refused |
| #725 (Ch10) | 5 of 6 | 4 | 0 | 1 timeout (`harness_string_remove`) |
| #807 (Ch16) | 160 of 292 (55%) | 77 | 32 | 89 timeouts, 11 out of memory |
| #764 (Ch22) | 4 of 26 | 4 | 0 | 21 timeouts, 1 out of memory |

#764's false alarms are gone (esbmc#11438), but those harnesses now time out
where CBMC proves them. Of the remaining different verdicts:

- 8 of #807's (`zip`) are esbmc#11477: `close_ptr_eq_sites()`
  (`src/solvers/smt/smt_memspace.cpp`) lets any pointer whose object is INVALID
  compare equal to another by address once any integer-to-pointer conversion
  in the formula may name INVALID, so a havocked slice pointer satisfies the
  loop invariant without pointing into the slice.
- 8 of #807's (`map_windows`) are the `MaybeUninit<[T; N]>` window store of
  esbmc#11474, which esbmc#11480 fixed for flat arrays but not for this one.
- #741's 2 refusals are the quantifier crash of esbmc#11476, fixed by
  esbmc#11502 after this run; #807's write to the dummy const slot is
  esbmc#11475, fixed by esbmc#11486.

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

## Native Rust frontend

Measured 2026-12-15 with the native Rust frontend (`src/rust-frontend/`) on
ESBMC master `52c4cd1d1` plus the PR below, Rust `nightly-2026-05-01`,
verify-rust-std `a53917f2dabe` (main at that date). The PR heads
(`pr749` `cfb89b1f20`, `pr750` `41aaba456a`) were fetched for their harness
lists. No `--binary` goto-binary is involved.

**Method.** One harness crate per harness, generated by
`scripts/vrs/ch30_harnesses.py`. A harness calls the public `core` method
(`ilog2`, `ilog10`, `checked_ilog2`, `checked_ilog10`) on `esbmc::any_<T>()`
and states the specification in safe Rust (a table of powers, no loop).
The five internal helpers are `pub(in crate::num)`, so `u8_impl`,
`less_than_5`, `u16_impl`, `u32_impl` and `u64_impl` are copied verbatim from
`library/core/src/num/imp/int_log10.rs` at the pinned commit; the only edit is
dropping `const`. A copy is not the standard library. Kani's `#[requires]` and
`#[ensures]` become `esbmc::assume` and `assert!`.

**Environment limit.** The runs below use Z3 only. Bitwuzla could not be built
in this run's container: Bitwuzla's build downloads CaDiCaL from `github.com`,
which the network policy refuses (HTTP 403). The Bitwuzla column is therefore
empty, and the PR stays a draft (the validation gates require both solvers).
Re-checked 2026-12-15: `github.com/arminbiere/cadical/archive/rel-2.1.2.tar.gz`
and `codeload.github.com` still return HTTP 403 through the session proxy.

**Choice.** Challenge 30 (integer logarithms, #749 and #750): pure integer
code, no `unsafe` beyond intrinsics core already wraps, inputs of at most 128
bits for every public method, so a harness covers every input. The other challenges were not
measured natively; the choice rests on the code's shape, not on a comparison.
Re-select only on evidence.

### Challenge 30: harnesses measured

CBMC verdicts for #749/#750 are not in the 2026-12-05 ranking; CBMC was not
run, so the "CBMC" column is the expected verdict from the challenge text
(`ilog2`/`ilog10` panic on zero or negative input, checked variants return
`None`, the result is the greatest `r` with `b^r <= n`).

Re-measured 2026-12-16 with esbmc#12184 (`vrs/int128`) merged with ESBMC master
`42536a0d02`, macOS arm64, `esbmc main.rs` (Bitwuzla) and `esbmc --z3 main.rs`
(default 64-bit, no other flag), 4 jobs at a time, 300 s each.

| Group | Harnesses | Expected | Bitwuzla | Z3 | Time (Bitwuzla) | Time (Z3) |
|---|---|---|---|---|---|---|
| `ilog2_<T>`, `ilog10_<T>` (`T` in `u8..u128`, `i8..i128`): result is the exact logarithm, `checked_*` returns `Some` | 20 | SUCCESSFUL | 20 SUCCESSFUL | 20 SUCCESSFUL | 0.1 to 3.7 s | 0.1 to 55 s (`ilog10_u128`) |
| `*_nonpos`: `checked_*` is `None` for `x <= 0` | 20 | SUCCESSFUL | 20 SUCCESSFUL | 20 SUCCESSFUL | 0.1 s | 0.1 s |
| `*_panic_fail`: `ilog*` panics for `x <= 0` | 20 | FAILED | 20 FAILED | 20 FAILED | 0.1 s | 0.1 s |
| `check_u8_impl`, `check_less_than_5`, `check_u16_impl`, `check_u32_impl`, `check_u64_impl`, `check_u128_impl` (contract `is_ilog`, overflow checks on) | 6 | SUCCESSFUL | 6 SUCCESSFUL | 6 SUCCESSFUL | 0.1 to 3.2 s | 0.3 to 12.5 s |
| `check_wrap_<T>`: the `int_log10` wrappers (`NonZero` argument, `assert_unchecked` result bound, `NonZero::new_unchecked` in `usize`), `T` in `u8..u128`, `usize`, `i8..i128` | 11 | SUCCESSFUL | 11 SUCCESSFUL | 11 SUCCESSFUL | 0.1 to 3.9 s | 0.3 to 13.7 s |

77 of 77 harnesses give the expected verdict under both Bitwuzla and Z3
(100%); 66 of 66 before esbmc#12184. Negating the specification in
`check_wrap_u32` and `ilog10_u64` makes both FAILED under both solvers. The
wrappers' `unsafe` blocks are lowered with their checks: the
`assert_unchecked` result bound and the `new_unchecked` non-zero argument are
asserted, so these runs prove them for every input.

**Added 2026-12-16 (Z3 only, Linux x86_64, ESBMC master `f46478500`, `esbmc --z3 main.rs`,
4 jobs at a time, 300 s each; Bitwuzla not built in this container).** 24
harnesses from `scripts/vrs/ch30_harnesses.py`, all with the expected verdict:

| Group | Harnesses | Expected | Z3 | Time (Z3) | Bitwuzla | Time (Bitwuzla) |
|---|---|---|---|---|---|---|
| `NonZero<T>::ilog2/ilog10` (`T` in `u8..u128`, `usize`): exact logarithm, equal to `T::ilog*` | 12 | SUCCESSFUL | 12 SUCCESSFUL | 0.1 to 129 s (`nonzero_ilog10_u128`) | 12 SUCCESSFUL | 0.1 to 3.3 s (`nonzero_ilog10_u128`) |
| `ilog2_<T>`, `ilog10_<T>`, `T` in `usize`, `isize` | 4 | SUCCESSFUL | 4 SUCCESSFUL | 0.1 to 23 s | 4 SUCCESSFUL | 0.1 to 0.5 s |
| `*_nonpos`, `T` in `usize`, `isize` | 4 | SUCCESSFUL | 4 SUCCESSFUL | 0.1 to 0.3 s | 4 SUCCESSFUL | 0.1 s |
| `*_panic_fail`, `T` in `usize`, `isize` | 4 | FAILED | 4 FAILED | 0.1 to 0.3 s | 4 FAILED | 0.1 s |

The Bitwuzla column: macOS arm64, ESBMC master `85a1428057`, `esbmc main.rs`,
one job, 300 s each. On the same build all 101 harnesses of the generator at
that commit give the expected verdict under both Bitwuzla and Z3.

`NonZero<T>::ilog2/ilog10` have no signed variants. Replacing the
specification's base in `nonzero_ilog10_u32`, `nonzero_ilog2_usize`,
`ilog10_isize` and `ilog2_usize` makes each FAILED. Native `rustc` agrees on the
power-of-two and power-of-ten boundaries of every unsigned type and on
`isize`/`usize` `MAX`, zero and negative inputs. Kani not run.

**Not covered.** The rest of Ch30's `nonzero.rs` harnesses (other `NonZero` methods);
Kani's `#[requires]`/`#[ensures]` contracts as such (they became `assume` and
`assert!`). The helpers and the wrappers are copied verbatim from
`library/core/src/num/imp/int_log10.rs` (the wrappers' `pub(in crate::num)`
widened to `pub` and `crate::hint` spelled `core::hint`); a copy is not the
standard library. These are all-input proofs for the types listed, not bounded
ones.

**First rejection per stopping construct** (before the PRs):

| Construct | Harnesses blocked | Fixed by |
|---|---|---|
| `int_log10::panic_for_nonpositive_argument` (no exported MIR) | 40 (`ilog2`/`ilog10`, panicking) | esbmc#12177 |
| `NonZero::new`: transmute of `T` to `Option<NonZero<T>>` | 40 (every `checked_ilog*`) | esbmc#12177 |
| `ctlz_nonzero` on integers | 40 (`ilog2`, `checked_ilog2`) | esbmc#12177 |
| `u128`/`i128` locals | 13 (`ilog2`/`ilog10`, `_nonpos`, `_panic_fail`, `check_u128_impl`) | esbmc#12181 |
| unsafe code (`assert_unchecked`, `NonZero::new_unchecked`) in the `int_log10` wrappers | 11 | esbmc#12184 |

**What a submission would need.** ESBMC is an approved verify-rust-std tool
(`doc/src/tools.md`, "Approved tools"), integrated as the ESBMC workflow
(`.github/workflows/esbmc.yml`). That workflow runs `esbmc --binary` on the
GOTO binaries Kani builds for the `#[kani::proof_for_contract]` harnesses in
the `core` sources (`scripts/run-esbmc.sh`); it does not use the native Rust
frontend. A solution through ESBMC would therefore add the contracts and
harnesses to `core` and pass that workflow. The harnesses above use
`esbmc::any_<T>()` and copies of the helpers, so they would not run there.
Nothing was opened there.

### Challenge 30: status against the success criteria

Not solved (status 2026-12-16). The 103 harnesses above cover the public
methods on all twelve integer types, `NonZero<T>::ilog*`, and copies of the six
helpers and the eleven wrappers (the `usize` one also at 16 and 32 bits), under
Bitwuzla and Z3, for every input.

| Criterion | Status |
|---|---|
| `ilog2`/`ilog10` give the greatest `r` with `b^r <= n`; `checked_*` return `Some` | proved for `u8..u128`, `i8..i128`, `isize`, `usize` under Bitwuzla and Z3, every input |
| `checked_*` return `None` and `ilog*` panic for `n <= 0` | proved, same types |
| no overflow or underflow | Rust's overflow checks are on in every harness; same scope |
| helpers `u8_impl`..`u128_impl`, `less_than_5` on their documented domains | proved on verbatim copies; the in-tree functions are `pub(in crate::num)` and not reached |
| safety of the unsafe operations (`assert_unchecked` result bounds, `NonZero::new_unchecked` in the `usize` wrapper) | proved on verbatim copies of the 11 wrappers (`check_wrap_*`), 64-bit `usize` only |
| `NonZero<T>::ilog2`, `NonZero<T>::ilog10` | proved for `u8..u128`, `usize` under Bitwuzla and Z3, every input |
| `isize`, `usize` public methods | proved under Bitwuzla and Z3, every input (64-bit) |
| `NonZero::new_unchecked` in the `usize` wrapper on 16- and 32-bit targets (the challenge's pointer-width assumption) | proved under Z3 on the verbatim wrapper body with `usize` aliased to `u16` / `u32` (`check_wrap_usize_16`, `check_wrap_usize_32`), every input, under Bitwuzla and Z3; see the note below |
| intrinsic UB, invalid values | `ctlz_nonzero` asserts its nonzero input on every path the harnesses reach; invalid values are not checked separately |

Even with every row proved, this is not a solution: the helpers and wrappers
are `pub(in crate::num)`, so the harnesses check copies, not the `core`
sources; and they are native-frontend harnesses, not the Kani contract
harnesses that verify-rust-std's ESBMC workflow checks (see "What a submission
would need"). Remaining work, in order:

1. ~~The new `NonZero`/`isize`/`usize` harnesses under Bitwuzla.~~ Done 2026-12-16.
2. ~~The 16- and 32-bit argument for the `usize` wrapper.~~ Done 2026-12-16, both solvers.
3. The proof as Kani `#[kani::proof_for_contract]` harnesses and contracts in
   verify-rust-std's `core`, passing its ESBMC workflow. That PR is opened on
   verify-rust-std only with the user's approval.

**Unsafe code admitted in the crate.** The driver no longer passes
`--forbid=unsafe_code`. In the crate's own bodies the lowering accepts only
calls to `NonZero::new_unchecked` and `hint::assert_unchecked` (both assert
their documented safety condition through core's `assert_unsafe_precondition!`)
and to functions of the crate, a transmute to `char` (validity asserted), of a
pointer to its address, or of a type to itself. It rejects raw pointer
dereferences, every other unsafe call (`unwrap_unchecked`, `ptr::read`,
`copy`, ...), other transmutes, `static mut` and union reads, each with a
diagnostic (`unsupported_unsafe_*`). Core's own bodies are lowered as before.

**16- and 32-bit `usize` wrapper (2026-12-16, Z3 only, ESBMC master `d13771cd2`,
Linux x86_64, `esbmc --z3 main.rs`, 4 s each).** The frontend has one target
(64-bit), so the `target_pointer_width` branch cannot be selected by flag.
`check_wrap_usize_16` and `check_wrap_usize_32` copy the `usize` wrapper body
verbatim from the pinned commit into a module with `type usize = u16` (`u32`)
and the branch of that width kept: `impl_fn(unsafe { NonZero::new_unchecked(val.get() as _) })`.
The argument is for every nonzero `NonZero<usize>` of that width, with the
`new_unchecked` precondition and the result bound asserted: both SUCCESSFUL.
Mutants fail: `val.get() >> 1` as the argument (FAILED in `new_unchecked`, both
widths) and base 2 in the specification (FAILED, both widths). Native `rustc`
agrees on every `u16` input and on a stride of `u32` inputs plus the powers of
ten. Kani not run. This models the target's `usize` by an alias; it is not
ESBMC checking a 16- or 32-bit build of `core`. Bitwuzla (macOS arm64, ESBMC
master `5c3182039d`, `esbmc main.rs`): both SUCCESSFUL (1.5 s and 0.1 s), and
the `val.get() >> 1` mutant FAILED at both widths.

### Next increment by the ranking

1. `ptr::copy`/`copy_nonoverlapping`, `get_unchecked` and `offset_from` in the
   crate, with bounds, alignment and non-overlap checks (blocks the
   unsafe-heavy challenges: Ch2, Ch3, Ch13). Raw pointer dereference (#12202)
   and in-bounds arithmetic with `ptr::read`/`write` (#12214) are done.
2. `NonZero<T>::ilog2/ilog10` and the rest of Ch30's `nonzero.rs` harnesses.

### PRs

| PR | Branch | Status |
|---|---|---|
| esbmc#12226 | `vrs/copy-nonoverlapping` | this PR: `ptr::copy_nonoverlapping` called from the crate's unsafe code, lowered at the call site with a non-overlap assert and a per-element copy through `dereference2t` (null, dangling, bounds and alignment come from symex). core's own copy statement stays unmodelled (lowering it made `vec_grow_pass` time out). 7 `unsafe_copy_nonoverlapping_*` fixtures (Z3 only: CaDiCaL download from github.com returns HTTP 403, so Bitwuzla could not be built). Miri confirms the 6 `_fail` fixtures as UB. Finding: struct padding is missing (esbmc#12227) |
| esbmc#12177 | `vrs/core-int-log-panic` | merged 2026-12-15: `NonZero::new`, `ctlz`/`ctlz_nonzero`, the `ilog` panic function, `step_by` over ranges |
| esbmc#12181 | `vrs/rust-int128` | merged 2026-12-16, Z3 only (Bitwuzla gate unmet): 128-bit integers, `u128_impl` harness (13 more Ch30 harnesses) |
| esbmc#12184 | `vrs/int128` | merged 2026-12-16: the `int_log10` wrappers, `unsafe` admission (`new_unchecked`, `assert_unchecked`) |
| esbmc#12202 | `vrs/unsafe-raw-deref` | in progress (this PR): raw pointer dereference in the crate (read, write, field); null and alignment asserts from rustc, validity and bounds from ESBMC, `StorageDead` lowered so a pointer to a dead local is dangling. Z3 only (Bitwuzla not buildable in this container) |
| esbmc#12214 | `vrs/unsafe-ptr-offset-read-write` | in progress (this PR): in-bounds `ptr::add`/`sub`/`offset` and `ptr::read`/`write` in the crate; start and result must lie in one allocation or one past its end, asserted for every caller (core's bodies too). Z3 only (Bitwuzla not buildable in this container: CaDiCaL download returns HTTP 403) |
