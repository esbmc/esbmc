# ESBMC on the open verify-rust-std challenge PRs

**Measured 2026-12-03** with ESBMC master `73f30f95ca`; the #804 row was
re-measured on 2026-12-04, after esbmc#11442 and esbmc#11450, and the other
rows on 2026-12-05 (see "Re-measured 2026-12-05"). Master moves daily,
so treat the counts as a snapshot and re-measure before acting on one.

**Related:** [`cprover-support-roadmap.md`](cprover-support-roadmap.md) (how ESBMC reads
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

### Challenge 12 (NonZero): harnesses measured

Measured 2026-12-16 with this PR on ESBMC master `b1b9aa2e3` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab` (main at 2026-12-14),
Linux x86_64, `esbmc --z3 main.rs` (default 64-bit), 3 jobs at a time, 4 GB
address-space cap and 300 s per harness (60 s for the full-domain 32-bit and
wider multiplications run last). Bitwuzla could not be built (CaDiCaL download
refused, HTTP 403), so the Bitwuzla column is empty and the PR stays a draft.

Challenge 12 is resolved upstream (#637), but its Kani harnesses are in `core`
(`library/core/src/num/nonzero.rs`, `mod verify`) and call public `NonZero<T>`
methods, so the native frontend runs them against the real library with no
copy. Chosen over the other challenges because it needs no `Vec`, `String` or
raw-pointer code beyond `from_mut`. `scripts/vrs/ch12_harnesses.py` writes 545 crates over the twelve integer
types. Adaptation: `kani::any::<NonZero<T>>()` is a nondet value assumed
nonzero and passed to `NonZero::new(..).unwrap()`; each `#[ensures]` is an
assertion against the primitive integer method (or a wider-integer product for
the multiplications); the interval harnesses for 32-bit and wider
multiplications follow Kani's endpoints. These are not Kani's contracts and the
set is not Kani's 600 harnesses; CBMC was not run, so "expected" is the
verdict the challenge text gives (`_fail`: a violated precondition or panic).

| Group (harnesses) | Expected | Z3 result | Time |
|---|---|---|---|
| `new`, `new_unchecked`, `cmp`, `max`, `min`, `clamp`, `bitor` (3 forms), `neg`, `abs`, `checked_add`, `saturating_add`, `midpoint`, `unsigned_abs`, `wrapping_*`, `saturating_abs`, `overflowing_abs` (204, 36 of them `_fail`) | as expected | 204 match | 0.1 to 1.2 s |
| `count_ones`, `swap_bytes`, `reverse_bits`, `rotate_left/right`, `to_be`, `from_be`, `checked_next_power_of_two` (90) | SUCCESSFUL | 90 match | 0.1 to 21.5 s |
| `unchecked_add`, `unchecked_mul` incl. `_fail` and intervals (68, 18 of them `_fail`) | as expected | 62 match, 6 timeouts (`unchecked_mul` `i128`, and the `i64`/`isize` negative and `isize` positive edge intervals) | 0.1 to 171 s |
| `checked_mul`, `saturating_mul` incl. intervals (88) | SUCCESSFUL | 83 match; `checked_mul_{i32,i64,isize}` and `saturating_mul_{i128,u128}` time out | 0.1 to 87 s |
| `isqrt` (5) | SUCCESSFUL | `u8`, `u16` match; `u32`, `u64`, `usize` time out | 8 to 96 s |
| `checked_abs`, `checked_neg`, `overflowing_neg` (18) | SUCCESSFUL | 15 match; the three `i128` stop at a `switch` on a 128-bit value (`unsupported Rust switch on a value of more than 64 bits`, `intrinsics/mod.rs`) | |
| `to_le`, `from_le` (24) | SUCCESSFUL | rejected at `NonZero::new` (`nonzero.rs:407`) before esbmc#12231; 24 match with it (Z3, 0.1 to 0.3 s each, 2026-12-16, ESBMC master `8f1fbe1dd` plus this PR) | |
| `checked_pow`, `saturating_pow` (24, nondet `u32` exponent) | SUCCESSFUL | no verdict: plain BMC does not terminate on the exponent loop (out of memory at the 4 GB cap or 300 s); `--incremental-bmc` did not finish `checked_pow_u8` in 200 s | |
| `from_mut`, `from_mut_unchecked` (24) | SUCCESSFUL | rejected by rustc: `nonzero_from_mut` is not an allowed feature | |

Total: 456 of 545 harnesses give the expected verdict (83.7%), including all
54 expected-FAILED ones; none gives the opposite verdict; 89 do not: 14
timeouts, 24 pow loops, 24 `NonZero::new`, 24 `from_mut`, 3 `i128` switches.
Without this PR (same crates, same flags) the 152 bit-manipulation, next-power-of-two and
`unchecked_*` harnesses with a verdict above were rejected by rustc
(`nonzero_bitwise`, `nonzero_ops`) or at the `bswap`, `bitreverse` and
`rotate_*` intrinsics, so 304 of 545 (55.8%) had the expected verdict.

Native check: all 545 crates compile with the pinned rustc against
`oracle/esbmc.rs`; the 491 expected-SUCCESSFUL harnesses run 8 seeded inputs
each without a panic, and 40 of the 54 expected-FAILED ones panic under the
seeded inputs (the other 14 need `MIN`, which the seeds do not draw). Kani was
not run.

**Obstacle: `NonZero::from_mut`.** With `nonzero_from_mut` admitted for one
build, `from_mut_u8` read FAILED (`dereference failure: Access to object out of
bounds` and `Incorrect alignment`, inside core's `from_mut`), which is wrong:
the harness holds natively. Core casts `&mut T` to `&mut NonZero<T>` and reads
through it; the frontend represents `NonZero<T>` as a struct and the pointee as
the scalar. The feature is therefore not admitted, and the 24 harnesses stay
rejected rather than reporting a false alarm. Not filed: it is not reachable
on master (user code cannot dereference a raw pointer there; esbmc#12202
adds that).

**What this PR changes in the frontend.** The `bswap`, `bitreverse`,
`rotate_left` and `rotate_right` intrinsics are lowered (byte and bit reversal,
rotation; `ctpop` came with esbmc#12209) for 8- to 128-bit integers; `-Zallow-features` now
lists `nonzero_bitwise` and `nonzero_ops`; `unsafe` in the crate may call
`unchecked_add`, `unchecked_sub` and `unchecked_mul` of `core`, whose bodies
assert their `assert_unsafe_precondition!` (`<int>::unchecked_<op> cannot
overflow`). A `_fail` fixture pins each.

**What a submission would need.** The challenge is resolved upstream and its
winning solution (#637) is in `core`; these harnesses are evidence about the
native frontend, not a submission.

### Challenge 3 (raw pointer arithmetic): harnesses measured

Measured 2026-12-16 with this PR on ESBMC master `90b1b58d1`, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64,
`esbmc main.rs` (Bitwuzla) and `esbmc --z3 main.rs`, 3 jobs at a time, 120 s
each. Challenge 3 is resolved upstream (#76); its success criteria list `add`,
`sub`, `offset`, `offset_from`, `byte_add`, `byte_sub`, `byte_offset` and
`byte_offset_from` on `*const T` and `*mut T`. Chosen because `add`, `sub`,
`offset` and `offset_from` were already lowered, so the byte forms were the
only missing construct. `scripts/vrs/ch3_harnesses.py` writes 214 crates: the
eight operations over `u8..u128`, `i8..i128`, `isize`, `usize` and a
padding-free struct, and the first six also over `()`. The pointer is in bounds
of an 8-element array at a nondeterministic index, the count is
nondeterministic and, in a pass crate, assumed to satisfy the contract's
precondition; the result is checked with `offset_from`/`byte_offset_from`
against the expected index. A `_fail` crate drops the precondition (or points
the two pointers at different arrays). CBMC was not run: "expected" is the
contract's verdict. These are not Kani's `proof_for_contract` harnesses, they
use no `PointerGenerator`, and only `*const T` is covered.

| Group | Crates | Expected | Bitwuzla | Z3 | Time |
|---|---|---|---|---|---|
| pass crates (`add`, `sub`, `offset`, `offset_from`, byte forms) | 110 | SUCCESSFUL | 110 SUCCESSFUL | 110 SUCCESSFUL | 0.1 to 0.5 s |
| `_fail` crates | 104 | FAILED | 104 FAILED | 104 FAILED | 0.1 to 0.5 s |

214 of 214 give the expected verdict under both solvers (100%). Before this PR
the 107 `byte_*` crates stopped at `unsupported Rust unsafe call`
(first stopping construct), so 107 of 214 (50%) had a verdict. Not covered:
`*mut T` (the frontend lowers the same `core` bodies), pointee `dyn Trait`
and slices (fat pointers are rejected by `with_metadata_of`), a struct with
padding (esbmc#12227: `offset` on `S { u8, u32, u16 }` reports a false
`ptr::offset requires the address calculation to not overflow`), the contracts
as such, and `byte_*` on `()`: `byte_add` past the end of a zero-sized
allocation is not flagged (esbmc#12258, reproducer in the issue: the
CI loop over `rust-frontend` fixtures runs only `CORE` and would fail on a
`KNOWNBUG` one; the challenge comments those harnesses out).

**What a submission would need.** The challenge is resolved upstream; these
harnesses are evidence about the native frontend, not a submission.

### Challenge 6 (NonNull): first probe

Probed 2026-12-16 with this PR's parent (ESBMC master `92d1ce2cc`), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, Bitwuzla and
Z3. Nine scratch crates, one construct each, not the Ch6 harnesses (CBMC was
not run). The ranking of the first stopping construct:

| Crate | Result (both solvers) | Stops at |
|---|---|---|
| `NonNull::new`, `as_ptr` | SUCCESSFUL | |
| `NonNull::new_unchecked`, `read`, `write` | SUCCESSFUL | |
| `NonNull::add`, `offset_from` | SUCCESSFUL | |
| `NonNull::as_ref`, `as_mut` | rejected | `unsupported Rust unsafe call`; admitted by this PR |
| `NonNull::cast`, `addr`, `is_aligned` | rejected | `NonZero::new` at `nonzero.rs:407` (transmute to `Option<NonZero<usize>>`, esbmc#12231) |
| `ptr::swap`, `ptr::replace` | rejected | `unsupported Rust unsafe call` |
| `slice::from_raw_parts`, `from_raw_parts_mut` | rejected | `unsupported Rust unsafe call` |
| `ptr::read_volatile`, `write_volatile` | rejected | `unsupported Rust unsafe call` |
| `ptr::drop_in_place` | rejected | `unsupported Rust unsafe call` |

Struct field references through a raw pointer to a struct with fields of
different alignment still fail alignment on use: the missing padding of
esbmc#12227 (`&(*q).b` for `struct { a: u8, b: u32 }`, then `*r`).

### Challenge 2 (memory intrinsics): harnesses measured

Measured 2026-12-16 on ESBMC master `290fb48cb` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, `esbmc main.rs
--incremental-bmc` (Bitwuzla 0.9.0) and `--z3`, 3 jobs at a time, 120 s each.
Chosen because `copy`, `copy_nonoverlapping`, `write_bytes`, `arith_offset` and
`offset_from` were already lowered, so the other intrinsics of the challenge's
table were the stopping constructs. Challenge 2 is open (tracking issue #16).
`scripts/vrs/ch2_harnesses.py` writes 51 crates modelled on the `verify` module
of `library/core/src/intrinsics/mod.rs`: `copy_nonoverlapping`, `copy` and
`write_bytes` over `u8`, `char`, `u32` (100-element buffers, byte-granular
nondeterministic offsets and a nondeterministic count, as Kani's harnesses),
`typed_swap_nonoverlapping` over `u8`, `char`, `NonZeroI32`, `size_of_val` and
`align_of_val` of sized, slice and `dyn Debug` values, and `vtable_size` and
`vtable_align`. A `_fail` crate drops one precondition clause (non-overlap, the
in-bounds count, distinct pointers). CBMC was not run: "expected" is the
contract's verdict. These are not Kani's `proof_for_contract` harnesses: the
intrinsics are reached through their stable wrappers (`ptr::copy`, `mem::swap`,
`mem::size_of_val`, ...), `#[requires]` is `esbmc::assume` over the same clauses
for a stack buffer, `#[ensures]` is an assertion on one nondeterministic element
and one nondeterministic byte outside the written range, and the buffers are
initialised (the per-byte init clause of `check_copy_untyped` is not modelled).

| Group | Crates | Expected | Before this PR | With this PR, Bitwuzla | With this PR, Z3 | First stopping construct |
|---|---|---|---|---|---|---|
| `size_of_val`, `align_of_val`: sized (10) and slice (6) | 16 | SUCCESSFUL | 0 | 16 SUCCESSFUL | 16 SUCCESSFUL | `size_of_val` / `align_of_val` intrinsic (`mem/mod.rs:403`, `:550`) |
| `typed_swap` over `u8`, `char`, `NonZeroI32`, pass and `_fail` | 6 | 3 SUCCESSFUL, 3 FAILED | 0 | 6 as expected | 6 as expected | `typed_swap_nonoverlapping` intrinsic (`mem/mod.rs:788`) |
| `size_of_val`, `align_of_val` of `&dyn Debug` | 6 | SUCCESSFUL | 0 | 0, rejected | 0, rejected | `unsupported Rust local type` (`&dyn Debug`) |
| `vtable_size`, `vtable_align` | 8 | SUCCESSFUL | 0 | 0, rejected | 0, rejected | `core_intrinsics` is not an allowed feature |
| `copy_nonoverlapping`, `copy`, `write_bytes` pass crates | 9 | SUCCESSFUL | 0 | 1 SUCCESSFUL (`write_bytes_u8`, 85 s), 8 time out | not run | none: all 9 lower, the buffers are too large for the solver |
| `copy_nonoverlapping`, `write_bytes` `_fail` crates | 6 | FAILED | 6 | 5 FAILED (5 to 26 s), 1 times out (`copy_nonoverlapping_u32_fail`) | not run | none |

Bitwuzla: 28 of 51 crates (55%) have the expected verdict (22 of the 36 that
need the new lowering, and 6 of the 15 buffer harnesses, which did not depend on
it); none has the opposite verdict. Z3, on the 36 crates that need the new
lowering: the same 22. Before this PR the 36 had no verdict, so the PR moves 22
crates from rejected to the expected verdict. The 15 buffer crates run with
`--incremental-bmc --max-k-step 110 --k-step 5`, 150 s each, concurrently with a
build, so their timings are loose; `copy_u8` alone reached `k = 101` after 280 s
without a verdict. Proving the `copy` family needs a faster strategy for the
100-iteration copy loop under a symbolic count; it is not a frontend construct
and is not attempted here.

Mutants fail: dropping the multiplication in the slice size (`size_of_val_fail`,
`unsafe_size_of_val_overflow_fail` read SUCCESSFUL), returning the size for the
alignment (`size_of_val_pass` FAILED), skipping the swap (`mem_swap_fail` and the
two unsafe fixtures read SUCCESSFUL, the three pass fixtures FAILED) and
dropping the overlap assert (`unsafe_mem_swap_alias_fail` reads SUCCESSFUL).
The 10 new fixtures pass under Bitwuzla and Z3 (528 of 528 `rust-frontend`
fixtures); the native oracle agrees on the 7 that run natively (the pass fixtures
replay 10,000 or more inputs, or all of them for 8-bit ones) and Kani 0.68.0
agrees on those 7. For the three unsafe `_fail` fixtures the program does not panic natively;
Kani reports FAILED at its own check for two of them (message differs) and
SUCCESSFUL for `unsafe_mem_swap_alias_fail` (it does not model `&mut`
aliasing). Miri confirms the three unsafe `_fail` fixtures as undefined behaviour
(`mem::swap` through two `&mut` to one place: borrow stack violation; a dangling
pointer; a slice longer than the largest object).

**What this PR changes in the frontend.** `size_of_val` and `align_of_val`
(`min_align_of_val`) of a sized, slice or `str` pointee: the size and alignment
come from rustc's layout; a slice or `str` size is the fat pointer's length
times the element size, as an unchecked multiply, so a length whose product
overflows `usize` is reported (`unsafe_size_of_val_overflow_fail`), but one in
`(isize::MAX, usize::MAX]` is not. `typed_swap_nonoverlapping` (so `mem::swap`):
asserts the pointees are in different objects or do not overlap, then moves
`*x` through a scratch local with three dereferences, so symex checks null,
dangling, bounds and alignment. `dyn` pointees and the `vtable_*` intrinsics
stay unsupported.

**What a submission would need.** Challenge 2 is open. Its contracts would live
in `core::intrinsics` (Kani's `verify` module above) and run through the ESBMC
workflow on goto-binaries (`--binary`), not through the native frontend, so
these harnesses are evidence, not a submission. The wrapper pattern the module
uses (a `#[requires]`/`#[ensures]` wrapper per body-less intrinsic) is not
replicated here.

### Challenge 6 (NonNull): harnesses measured

Measured 2026-12-17 on ESBMC master `066b5d7538` and this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, `esbmc main.rs`
(Bitwuzla 0.9.0) and `esbmc --z3 main.rs`, 120 s each. Challenge 6 is resolved
upstream (#53); its 48 functions include unstable ones. `scripts/vrs/ch6_harnesses.py`
writes 198 crates for the stable ones: 33 operations over `NonNull<T>` with `T`
in `u8`, `u32`, `u64` (the pointee is an 8-element array, the index is
nondeterministic and, in a pass crate, assumed to satisfy the precondition),
and `slice_from_raw_parts`, `len`, `is_empty` on `NonNull<[T]>`. A `_fail`
crate violates the documented precondition (null, out of bounds, overlap, a
dangling pointee). The copy functions use a concrete count and offsets: a
symbolic count over one buffer does not finish in 100 s (`ptr::copy` shows the
same). CBMC was not run; "expected" is the contract's verdict. These are not
Kani's `proof_for_contract` harnesses. Native check: the 114 pass crates run 149
seeded inputs each without a panic; Miri confirms the three new `_fail`
fixtures as UB.

| Result | Master | This PR (both solvers, identical) |
|---|---|---|
| expected verdict | 69 of 198 (34.8%) | 108 of 198 (54.5%) |
| rejected | 109 | 66 |
| wrong verdict | 15 | 18 |
| timeout | 5 | 6 |

Stopping construct per family (crates, `T` over three types, pass and `_fail`):

| Family | Crates | Result with this PR | First stop |
|---|---|---|---|
| `as_ptr`, `cast`, `byte_add`, `byte_sub`, `byte_offset`, `byte_offset_from`, `is_aligned`, `add`, `sub`, `offset`, `offset_from`, `slice_from_raw_parts`, `len`, `is_empty`, `new_unchecked`; `read`, `write`, `as_ref`, `as_mut` (pass); `write_unaligned` (`_fail`) | 84 | as expected | `ptr as usize` (21 crates, fixed here) |
| `copy_to`, `copy_from`, `copy_to_nonoverlapping`, `copy_from_nonoverlapping` | 24 | as expected, 0.1 s | `unsupported Rust unsafe call` (fixed here) |
| `swap`, `replace`, `read_volatile`, `write_volatile`, `drop_in_place`, `offset_from_unsigned` | 36 | rejected | `unsupported Rust unsafe call` (not admitted by name) |
| `new`, `new_unchecked` (`_fail`) | 9 | rejected | `ptr::null_mut()` constant (`unsupported Rust constant at no-location`) |
| `addr`, `map_addr`, `with_addr` | 9 | rejected | `NonZero::new` at `nonzero.rs:407` (transmute of a pointer) |
| `read_unaligned` | 6 | rejected | `unsupported Rust aggregate` at `maybe_uninit.rs:430` |
| `align_offset` | 6 | rejected | `unsupported Rust call` at `ptr/mod.rs:2309` |
| `write_bytes` | 6 | timeout | symbolic count over a buffer |
| `read`, `write`, `as_ref`, `as_mut` `_fail` (dereference of `NonNull::dangling()`) | 12 | SUCCESSFUL, expected FAILED | esbmc#12313 |
| `dangling` pass (address equals the alignment) | 3 | FAILED | esbmc#12313 (the pointer is a temporary, not the alignment) |
| `write_unaligned` pass | 3 | FAILED | `copy_nonoverlapping is not modelled` (core's body; a fail-closed false alarm) |

No wrong verdict hides a false proof except the 12 dangling ones, filed as
esbmc#12313 (Miri confirms UB). The `as_ref`/`as_mut` pass crates still hold. Not
covered: the unstable functions (`as_uninit_*`, `as_non_null_ptr`, `from_raw_parts`,
`to_raw_parts`, `get_unchecked_mut`, `is_aligned_to`, `as_mut_ptr`), fat pointers,
`*mut`-only contracts, Kani's contracts as such.

**What this PR changes in the frontend.** `ptr as usize` of a thin raw pointer
(`PointerExposeProvenance`; before, only a transmute was lowered), and
`copy_to`, `copy_from`, `copy_to_nonoverlapping`, `copy_from_nonoverlapping` on a
raw pointer or `NonNull`, lowered at the call site as `ptr::copy` and
`ptr::copy_nonoverlapping` are. 9 fixtures: 581 of 581 `rust-frontend`
fixtures pass under Bitwuzla and `--z3`; unit tests 973 of 973.

**Re-measured 2026-12-17 with esbmc#12328** (ESBMC master `97a531939b` plus the PR, same 198 crates, `esbmc main.rs` and `--z3`, 120 s each, 3 jobs): 120 of 198
(60.6%) have the expected verdict under both solvers (before: 108, 54.5%); wrong verdicts 18 to 6, rejected 66, timeout 6. The 12 false proofs
(`read`, `write`, `as_ref`, `as_mut` of `NonNull::dangling()`) now read FAILED. The 6 wrong verdicts left are the `dangling` pass crates (3: the pointer is a
distinct object, not the alignment's address; no integer-to-pointer cast exists) and the `write_unaligned` pass crates (3: `copy_nonoverlapping is not modelled`
in core's body, a fail-closed false alarm).

**Re-measured 2026-12-17 with esbmc#12333** (ESBMC master `cb7d33839` plus the PR, same 198 crates, `esbmc main.rs` and `--z3`, 120 s each, 3 jobs, Linux x86_64): 129 of 198
(65.2%) have the expected verdict under both solvers, identical per crate (before: 120, 60.6%, with esbmc#12328 only); passing crates take 0.05 to 1.0 s (Bitwuzla) and 0.07 to 0.6 s (Z3). The 9 `new` and
`new_unchecked` `_fail` crates were rejected at the `ptr::null_mut()` constant and now read FAILED, as does every `new` and `new_unchecked` pass crate (12 of 12 as expected). Wrong verdicts 6 (the `dangling` and
`write_unaligned` pass crates, unchanged), rejected 57 (36 `unsafe` calls for `swap`, `replace`, volatile, `drop_in_place`, `offset_from_unsigned`; 9 `NonZero::new` at `nonzero.rs:407` for `addr`/`with_addr`/`map_addr`; 6 `align_offset`; 6
`read_unaligned`), timeouts 6 (`write_bytes`). CBMC was not run.

**Re-measured 2026-12-17 with esbmc#12374** (ESBMC master `6fe266acc` plus the PR, same 198 crates, `esbmc main.rs` and `--z3`, 120 s each, 4 jobs, Linux x86_64, Bitwuzla 0.9.0, Z3 4.13.3): 183 of 198 (92.4%)
have the expected verdict, identical per crate under both solvers. Earlier figure: 129 of 198 (esbmc#12333); the merges of esbmc#12339, #12345, #12360 and #12369 and this PR moved it (a run of this PR's
parent, before esbmc#12369, gave 174 with `read_unaligned` and `write_unaligned` still failing). The six `drop_in_place` crates (0.05 to 0.07 s each) were rejected at `unsupported Rust unsafe call` and now read as expected.
Left: 3 wrong verdicts (the `dangling` pass crates: no integer-to-pointer cast), 6 rejected (`align_offset`, `ptr/mod.rs:2309`), 6 timeouts (`write_bytes`, symbolic count). CBMC was not run.

**What a submission would need.** Challenge 6 is resolved upstream; these
harnesses are evidence about the native frontend, not a submission.

### Challenge 6 (NonNull): follow-up, `swap`, `replace`, volatile, `offset_from_unsigned`

Re-measured 2026-12-17 with this PR on ESBMC master `bb6a992b1`, Rust
`nightly-2026-05-01`, the 36 crates of `scripts/vrs/ch6_harnesses.py` for these
six families (`T` over `u8`, `u32`, `u64`, pass and `_fail`), `esbmc main.rs`
(Bitwuzla 0.9.0) and `esbmc --z3 main.rs`, 120 s each. CBMC was not run;
"expected" is the contract's verdict (as above).

| Family | Crates | Before (2026-12-17, esbmc#12310) | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|---|
| `swap` | 6 | rejected: `unsupported Rust unsafe call` | 6 as expected | 6 as expected |
| `replace` | 6 | rejected: same | 6 as expected | 6 as expected |
| `read_volatile`, `write_volatile` | 12 | rejected: same | 12 as expected | 12 as expected |
| `offset_from_unsigned` | 6 | rejected: same | 6 as expected | 6 as expected |
| `drop_in_place` | 6 | rejected: same | rejected: same | rejected: same |

30 of 36 crates move from rejected to the expected verdict under both solvers;
with esbmc#12328's 120 of 198 the Ch6 total is 150 of 198 (75.8%) by the
arithmetic of the two tables (the 198 were not re-run in full). No wrong
verdict. `drop_in_place` stays rejected: its glue for a type without drop glue
is a no-op, and the unsafe call is not admitted until a drop-glue body is
lowered for the pointee.

**What this PR changes in the frontend.** `ptr::swap`, `<*mut T>::swap` and
`NonNull::swap` are lowered at the call site (core inlines `ptr::swap` into
`NonNull::swap`, and its body copies through `copy_nonoverlapping`, which stays
unmodelled in core): the pointees are exchanged through a scratch local with
three checked dereferences, so overlap and `x == y` are allowed as the
documentation says and null, dangling, out-of-bounds and misaligned pointers
fail. `ptr::replace` and `offset_from_unsigned` are admitted by name: core's
bodies assert alignment and `self >= origin`, and the frontend asserts the
pointers share an object. `read_volatile` and `write_volatile` are admitted and
their `volatile_load` and `volatile_store` intrinsics lowered as a plain read
and write of `*p` after core's alignment precondition; no threads or devices
are modelled, so a volatile access has no other effect.

### Challenge 6 (NonNull): `addr`, `with_addr`, `map_addr`

Re-measured 2026-12-17 on ESBMC master `189d366f7` plus esbmc#12360, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, the same 198 crates of
`scripts/vrs/ch6_harnesses.py`, `esbmc main.rs` (Bitwuzla 0.9.0) and
`esbmc --z3 main.rs`, 120 s each, 4 jobs, Linux x86_64. CBMC was not run;
"expected" is the contract's verdict (as above).

| Result | Master `189d366f7` (Bitwuzla) | With esbmc#12360 (Bitwuzla and Z3, identical per crate) |
|---|---|---|
| expected verdict | 159 of 198 (80.3%) | 168 of 198 (84.8%) |
| rejected | 27 | 18 |
| wrong verdict | 6 | 6 |
| timeout | 6 | 6 |

The 9 crates that move are `addr`, `with_addr` and `map_addr` over `u8`, `u32`,
`u64` (all expected SUCCESSFUL). Stopping construct before: core's `NonNull::addr`
transmutes the raw `*mut ()` to `Option<NonZero<usize>>`, and the frontend
accepted only integer and `NonZero` sources (`nonzero.rs:407`). Left, by crates:
`drop_in_place` 12 (`unsupported Rust unsafe call`), `align_offset` 6
(`ptr/mod.rs:2309`), `read_unaligned` 6 (`unsupported Rust aggregate`,
`maybe_uninit.rs:430`); wrong verdicts: the 3 `dangling` pass crates and the 3
`write_unaligned` pass crates (unchanged); timeouts: the 6 `write_bytes` crates.
One run of the `-P4` measurement was hit by an out-of-memory kill while the
build ran; the counts above equal the first run's per solver.

**What this PR changes in the frontend.** A thin raw pointer transmuted to
`Option<NonZero<usize>>` is cast to its address, then lowered as the integer
case: `None` for a zero address, `Some` otherwise. Every bit pattern of the
source is valid for the destination, so no assertion is added. The address is
ESBMC's object address plus offset (as for `ptr as usize`); provenance is not
carried in the result. For `NonNull::addr` the `None` arm is unreachable by the
type's invariant, so the mutation that swaps it is not observable there; the
payload is.

### Challenge 6 (NonNull): re-measured on master, `dangling` harness corrected

Measured 2026-12-18 on ESBMC master `6fe266acc9` (version 8.9.0), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, Bitwuzla
0.9.0 and Z3 4.13.3, `esbmc main.rs` and `esbmc --z3 main.rs`, 120 s and a 6 GB
address-space cap per crate, 4 jobs. CBMC was not run; "expected" is the
contract's verdict. Open PRs esbmc#12374 (`drop_in_place`) and esbmc#12377
(`align_offset`) claim two of the remaining stopping constructs and are not
included.

| Result (198 crates) | Before the harness fix | After |
|---|---|---|
| expected verdict | 177 (89.4%) | 180 (90.9%) |
| rejected by the frontend | 12 | 12 |
| wrong verdict | 3 | 0 |
| timeout or out of memory | 6 | 6 |

Bitwuzla and Z3 agree on every crate. The 12 rejected: `drop_in_place` 6
(`unsupported Rust unsafe call`, esbmc#12374), `align_offset` 6
(`ptr/mod.rs:2309`, esbmc#12377). The 6 resource-limited: `write_bytes` (4
timeouts at 120 s, `u8` out of memory at the cap).

**The 3 wrong verdicts were a harness error.** The `dangling` pass crates
asserted `d.as_ptr() as usize == align_of::<T>()`. The challenge's contract for
`NonNull::dangling` is `!result.as_ptr().is_null() && result.as_ptr().is_aligned()`
(`non_null.rs:138` at the pinned commit); the address equal to the alignment is
an implementation detail the documentation does not promise. Since esbmc#12328
`dangling()` points at an empty static object whose address is not `align`, so
the stronger assertion reads FAILED. The crates now assert the contract and read
SUCCESSFUL under both solvers. Negating `!is_null` makes `dangling_u32` FAILED
under both solvers. Native `rustc` agrees on the contract for `u8`, `u32`, `u64`.
Kani not run.

**`write_bytes` cause.** The frontend lowers `ptr::write_bytes` to a loop over
`count` elements. With a concrete count and a symbolic start index the crate
reads SUCCESSFUL in 0.1 s under both solvers (`NonNull<u8>::write_bytes(0, 4)`
on an 8-element array, `k <= 4`). With the harness's symbolic count `c <= 8 - k`
the loop guard is symbolic, symex cannot bound the unwinding, and the run does
not finish (`--unwind` is rejected by the frontend: `Rust does not support this
unwind bound`). The same applies to `copy` and `copy_nonoverlapping` with a
symbolic count (see esbmc#12238). A fix needs a loop bound symex can see, for
example the pointee object's size, with the range validity asserted first; it
changes the lowering of three intrinsics and is the next frontend increment.

### Challenge 9 (Duration): harnesses measured

Measured 2026-12-18 on ESBMC master `c4b004a70` (version 8.9.0), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, `esbmc
main.rs` (Bitwuzla 0.9.0) and `esbmc --z3 main.rs` (Z3 4.13.3), 4 jobs at a
time, 120 s each. Bitwuzla was built outside CMake: its source and a `git
clone --branch rel-2.1.2` of CaDiCaL into `subprojects/` (the tarball URL
returns HTTP 403), `meson install` into `build/_deps/bitwuzla-build`, then
`cmake -DENABLE_BITWUZLA=ON`. Chosen because Ch9 is integer arithmetic over
`core::time::Duration` with no raw pointers, and no earlier run measured it.
`scripts/vrs/ch9_harnesses.py` writes 31 crates for the 16 functions of the
success criteria. A valid `Duration` is `Duration::new(any_u64, any_u32)` with
`nanos < 10^9` assumed (the type invariant, so it relies on `new`, which has
its own harness). No code is copied from core: every harness calls the public
method. The specification is stated in three forms: `total` (exact `u128`
arithmetic over `secs * 10^9 + nanos`), `_alt` (the same without `u128`
division) and `_pair` (schoolbook arithmetic on the (seconds, nanoseconds)
pair, no multiplication by 10^9). CBMC was not run: "expected" is the
verdict of the challenge text. These are not Kani's `proof_for_contract`
harnesses and no type invariant is written in Rust (`#[kani::invariant]` has
no counterpart).

| Group | Crates | Expected | Bitwuzla | Z3 | Time |
|---|---|---|---|---|---|
| `new`, `from_secs`, `from_millis`, `from_micros`, `from_nanos`, `as_secs`, `as_nanos`, `subsec_millis`, `subsec_micros`, `subsec_nanos` | 10 | SUCCESSFUL | 10 | 7 (`from_millis`, `from_micros`, `from_nanos` time out) | 0.0 to 0.2 s |
| `as_millis_pair`, `as_micros_pair`, `checked_add_pair`, `checked_sub_pair` | 4 | SUCCESSFUL | 4 | 4 | 0.1 to 0.6 s (Bitwuzla), 0.1 to 1.7 s (Z3) |
| `as_millis`, `as_micros`, `checked_add`, `checked_sub`, `checked_mul`, `checked_div` (`total` form) and `_alt` of the first five | 11 | SUCCESSFUL | 0, all time out | 0, all time out | 120 s |
| `checked_mul_pair`, `checked_div_pair` | 2 | SUCCESSFUL | 0, time out | 0, time out | 120 s |
| `new_overflow_fail`, `mut_checked_sub_fail`, `mut_checked_div_fail`, `mut_from_millis_fail` | 4 | FAILED | 4 | 4 | 0.1 to 1.3 s |

Of the 31 crates, 18 have the expected verdict under Bitwuzla (58%) and 15
under Z3 (48%); 13 (Bitwuzla) and 16 (Z3) time out (the 6 `total` and 5 `_alt` forms, the two
`_pair` forms of `checked_mul` and `checked_div`, and under Z3 also `from_millis`, `from_micros`, `from_nanos`). None is rejected by the
frontend, none has a wrong verdict, and Bitwuzla and Z3 agree wherever both
decide. The 13 are solver cost, not frontend limits: the bit-vector
equivalence of two multiplicative encodings of the same total (`secs * 10^9 +
nanos` against core's separate seconds and nanoseconds) or a symbolic 64-bit
division (`checked_div`) or multiplication by a symbolic `u32`
(`checked_mul`). Even `x / 1000 * 1000 + x % 1000 == x` on a `u64` does not
finish in 120 s under Z3; Bitwuzla decides the `from_millis` family in 0.1 s.
The `_pair` form decides `checked_add` and `checked_sub` in under 2 s where the
`total` form does not finish.

Mutants fail under both solvers: `checked_add_pair` with `>` for `>=`,
`checked_sub_pair` with `<=` for `<`, `as_millis_pair` with a factor of 100,
`as_micros_pair` reading `subsec_millis`. Native `rustc` agrees on all 31 crates
(4000 seeded runs each, `oracle/esbmc.rs`): the 27 pass crates never panic and
the 4 `_fail` crates panic. Kani not run.

**Not covered.** `checked_mul` and `checked_div` have no verdict; the safety
condition of the `unsafe { Nanoseconds(nanos) }` constructions inside
`Duration::new` and the checked methods is not examined separately (the
frontend checks the arithmetic panics of core's body, as for any call into
`core`); the type invariant and contracts as such; `Duration` methods beyond
the 16 listed. These are all-input results for the 14 functions decided under Bitwuzla
(`new`, `from_*`, `as_*`, `subsec_*`, `checked_add`, `checked_sub`; 11 under Z3), not bounded
ones.

**What a submission would need.** Challenge 9 is resolved upstream; its
contracts are in `core::time` and run through the ESBMC workflow on
goto-binaries, not through the native frontend, so these harnesses are
evidence, not a submission.

### Challenge 14 (convert::num): harnesses measured

Measured 2026-12-18 on ESBMC master `2950cc22fe` (this PR changes no frontend
code), Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64,
LLVM 18, `esbmc main.rs --z3` (Z3 4.13.3, default 64-bit), 4 jobs at a time,
120 s each. **Bitwuzla was not measured:** its build needs CaDiCaL from
`github.com`, which the session proxy refuses (HTTP 403), so the PR stays a
draft. Challenge 14 is resolved upstream. `scripts/vrs/ch14_harnesses.py`
writes 337 crates. No code is copied from core: each harness calls the public
`From`/`TryFrom` impl of `NonZero<T>` or `f32`/`f64::to_int_unchecked`.

Adaptation: Kani's arbitrary `NonZero<S>` is a nondet `S` assumed nonzero and
passed to `NonZero::new(..).unwrap()`. `from_S_T`: the result equals the
source value. `try_S_T`: `Ok` exactly when the value is in range of `T`
(round trip through `as` plus a sign check) and then equals it. `try_S_T_fail`:
the value is assumed out of range and `unwrap()` must panic; not generated for
the 11 pairs where every value fits on the 64-bit target (`u32` to `usize`,
`i64` to `isize`, ...), where the assumption is infeasible (the first run
generated them and read SUCCESSFUL vacuously; that was the harness, not
ESBMC). `float_F_T`: `x` not NaN, not infinite, truncation in range of `T`;
`to_int_unchecked` must equal `x as T`. `float_F_T_no{nan,inf,lo,hi}_fail` drop
one precondition. `f16` and `f128` are rejected by the frontend and not
generated. These are not Kani's contracts; CBMC was not run, so "expected" is
the challenge text's verdict.

| Group | Crates | Expected | Z3 | Time |
|---|---|---|---|---|
| `from_S_T` (35 pairs) | 35 | SUCCESSFUL | 35 SUCCESSFUL | 0.1 to 0.3 s |
| `try_S_T` (97 pairs) | 97 | SUCCESSFUL | 97 SUCCESSFUL | 0.1 to 0.2 s |
| `try_S_T_fail` | 86 | FAILED | 86 FAILED | 0.1 to 0.2 s |
| `float_F_T`, `F` in `f32`, `f64`, `T` in the 12 integer types | 24 | SUCCESSFUL | 24 rejected | |
| `float_F_T_no*_fail` | 95 | FAILED | 95 rejected | |

218 of 337 crates (64.7%) have the expected verdict, none the opposite; the
other 119 (all the `to_int_unchecked` ones) stop at the same construct:
`unsupported Rust unsafe call` at the `x.to_int_unchecked::<T>()` call. The
unsafe call is not admitted and `float_to_int_unchecked` is not lowered, so the
challenge's second half (float to int) is untouched.

Native check (pinned rustc against `oracle/esbmc.rs`, 300 seeded runs per
crate): all 35 + 97 pass crates compile and never panic; 80 of the 86
`try_*_fail` crates panic under the seeds and the other six (all 128-bit
sources, whose out-of-range values the seeded generator does not draw) panic on
an explicit out-of-range input. The float crates are not evidence either way
natively (`to_int_unchecked` out of range is UB, not a panic). Mutants (spec off by
one in `from_u8_u16`, result `^ 1` in `try_u32_u8`, `Err` arm asserting `fits`
in `try_i64_u16`) read FAILED. Kani not run (not attempted this run).

Bounded or all-input: every NonZero result is for every input of the type, not
a bounded one. What is unproved: the type invariant as a Kani invariant (here an
assumption), and the float-to-int safety obligations.

**What a submission would need.** Challenge 14 is resolved upstream; its
contracts live in `core::convert::num` and run through the ESBMC workflow on
goto-binaries, so these harnesses are evidence, not a submission.

### Challenge 14 (convert::num): `to_int_unchecked` and Bitwuzla

Measured 2026-12-18 on ESBMC master `350698a8d` plus esbmc#12452, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, `esbmc
main.rs` (Bitwuzla 0.9.0, built here: CaDiCaL cloned through git, as in the
Ch6 note) and `esbmc main.rs --z3` (Z3 4.13.3), 3 jobs at a time, 120 s each.
`scripts/vrs/ch14_harnesses.py` writes the 337 crates (generator fix below).

| Group | Crates | Expected | Bitwuzla | Z3 | Time |
|---|---|---|---|---|---|
| `from_S_T`, `try_S_T` (NonZero conversions) | 132 | SUCCESSFUL | 132 | 132 | 0.1 s |
| `try_S_T_fail` | 86 | FAILED | 86 | 86 | 0.1 s |
| `float_F_T`, `T` of at most 64 bits | 20 | SUCCESSFUL | 20 | 20 | 0.1 s |
| `float_F_T`, `T` in `u128`, `i128` | 4 | SUCCESSFUL | 4 rejected | 4 rejected | |
| `float_F_T_no{nan,inf,lo,hi}_fail`, `T` of at most 64 bits | 80 | FAILED | 80 | 80 | 0.1 s |
| same, `T` in `u128`, `i128` | 15 | FAILED | 15 rejected | 15 rejected | |

318 of 337 crates (94.4%) have the expected verdict under both solvers; none has
the opposite verdict. The other 19 stop at the same construct: a float to
128-bit integer conversion (`unsupported Rust call` at `convert/num.rs:30`, in
core's `to_int_unchecked`). This also gives the Bitwuzla column the 2026-12-18
measurement above lacked: 218 of 218 NonZero crates agree with Z3.

**Harness error found and fixed.** In the first run 40 `float_F_T_nonan_fail` and
`_noinf_fail` crates read SUCCESSFUL, where the challenge expects FAILED. The
generator dropped the `!x.is_nan()` or `x.is_finite()` assumption but kept the
range bounds `x >= MIN` and `x < 2^w`, which are ordered comparisons and already
exclude NaN and the infinities, so the precondition still held and the
assertion was unreachable. That is a harness error, not an ESBMC verdict. The
generator now assumes the violation (`x.is_nan()`, `x.is_infinite()`); the 80
crates above are the fixed ones. Bounded or all-input: every result is for every
float of the type, not a bounded one. What is unproved: the 128-bit targets, and
`f16`/`f128`. CBMC was not run; Kani 0.68.0 agrees with the native frontend on
the 4 pass fixtures that cover the same bounds.

**What this PR changes in the frontend.** `float_to_int_unchecked` is an
intrinsic that rustc exports to MIR as a call; the lowering is the saturating
cast of the operand preceded by an assertion of the condition (not NaN, not
infinite, truncation fits), then an assumption of it. `to_int_unchecked` is
admitted by name in the crate's unsafe code, as the unchecked integer methods
are. Core's body (`convert/num.rs`) has no precondition check of its own, so
before this the call was rejected at the unsafe call; now every caller's
precondition is asserted.

### Fn pointer constants (Ch16 `Filter::next_chunk`)

Measured 2026-12-19 on ESBMC master `949e5008d` plus this PR (esbmc#12534), Rust
`nightly-2026-05-01`, Linux x86_64, Bitwuzla 0.9.0 (CaDiCaL 2.1.3 from crates.io:
the pinned 2.1.2 tarball returns HTTP 403 from `github.com`, and Ubuntu's 1.7.4
lacks the tracer API Bitwuzla 0.9.0 needs) and Z3 4.13.3.

**Change.** A constant of `fn` pointer type is a `GlobalAlloc::Function`
pointer (`const F: fn(u8) -> u8 = inc;`, `const { if needs_drop::<T>() { one }
else { two } }`, `fn` pointers inside constant arrays and structs). `materialize`
lowered it to nothing (`unsupported Rust constant`); it now builds
`FunctionAddress` of the instance, as a fn item coerced to a `fn` pointer does,
through `instance_address`, which `function_address` shares, so the lowerable
and `DefKind` checks are the same. The constant has no source location, so a
rejected callee reports `no-location`. Comparing two `fn` pointers stays rejected.

| Check | Result |
|---|---|
| 5 new fixtures (`fn_pointer_const_{pass,table_fail,overflow_fail,select_pass,select_fail}`) | pass under Bitwuzla and `--z3` |
| all `rust-frontend` fixtures | 847 of 847 under Bitwuzla, 847 of 847 under `--z3` |
| mutation: function index forced to 0 | all 5 fixtures fail |
| native oracle (`run_oracle.py`) | 5 agree (the pass fixtures run exhaustively over the 8-bit input) |
| Kani 0.68.0 | 5 agree (same check and line for the three `_fail`) |

**Ch16 `next_chunk_probe` is not unblocked by this change.** The Ch16 section of
esbmc#12524 named the `fn` pointer constant of `filter.rs:106` as the first
stopping construct. With `iter_next_chunk`, `iter_array_chunks` and
`iter_map_windows` added to `-Zallow-features` in a scratch build (not
committed), `next_chunk_probe_4` stops earlier: `unsupported Rust constant` at
`filter.rs:41:53`, the `MaybeUninit<&u8>` constant (`ConstValue::Indirect`, an
uninitialised allocation) of `[const { MaybeUninit::uninit() }; N]`. The `fn`
pointer constant is behind it and is not reached yet, so this PR is a
feature the harness needs, not yet one it demonstrates. `array_chunks_probe_4`
stops at the same `MaybeUninit<&u8>` constant (`no-location`) and
`map_windows_probe_4` at `maybe_uninit.rs:1549:18`, as recorded. The three
features are not admitted by this PR: the lowering is not ready for them.

**Next increment by the ranking.** A `MaybeUninit<&T>` (pointer-containing,
fully uninitialised) constant, lowered as `MaybeUninit::uninit()` is: a
nondeterministic value of the struct; then `iter_next_chunk` is admitted if
`Filter::next_chunk` lowers.

### Next increment by the ranking

-14. Ch16 after esbmc#12524 (71 of 80 Bitwuzla): fn-pointer constants (`GlobalAlloc::Function` in `materialize`, which unblocks `Filter::next_chunk` once `iter_next_chunk` is allowed), then `MaybeUninit<&T>` constants and `maybe_uninit.rs:1549` for `array_chunks` and `map_windows`; the non-terminating `find`/`nth` re-entry (merged iterator pointer) has no frontend fix short of a loop bound symex can see.

-4. Ch6 after esbmc#12408 (180 of 198): `write_bytes` with a symbolic count (6 crates; the loop has no bound symex can see, shared with `copy` and `copy_nonoverlapping`), then the 12 crates of esbmc#12374 and esbmc#12377.

-3. Ch6 after esbmc#12360: `drop_in_place` (12 crates, glue for the pointee), `align_offset` (6), `read_unaligned` of a non-integer pointee (6), the `write_bytes` solver cost (6), and the 6 wrong verdicts (`dangling` pass: no integer-to-pointer cast; `write_unaligned` pass: `copy_nonoverlapping` in core's body).
### Challenge 6 (NonNull): `align_offset`

Re-measured 2026-12-18 on ESBMC master `fc1ed5ee8f` plus esbmc#12377, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, the 6
`align_offset` crates of `scripts/vrs/ch6_harnesses.py` (`T` over `u8`, `u32`,
`u64`, pass and `_fail`), `esbmc main.rs` (Bitwuzla 0.9.0) and `esbmc --z3
main.rs` (Z3 4.8.12), 120 s each. CBMC was not run; "expected" is the
contract's verdict (as above).

| Family | Crates | Before | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|---|
| `align_offset` (pass: the pointer is aligned for `T`, offset 0; `_fail`: alignment 3 is not a power of two) | 6 | rejected: `unsupported Rust call` at `ptr/mod.rs:2309` (`unchecked_rem`) | 6 as expected, 0.1 s | 6 as expected, 0.1 to 0.5 s |

Ch6 total by the arithmetic of the esbmc#12360 table (the 198 were not re-run
in full): 168 + 6 = 174 of 198 (87.9%) have the expected verdict. The harness uses a concrete alignment: with a nondeterministic
one symbolic execution does not terminate (esbmc#12380).

**What this PR changes in the frontend.** The `exact_div`, `unchecked_div` and
`unchecked_rem` intrinsics (core's `align_offset` calls them directly) and the
unchecked shifts (`BinOp::ShlUnchecked`, `ShrUnchecked`, and the `unchecked_shl`
and `unchecked_shr` methods, now admitted in the crate's unsafe code) are
lowered as division, remainder and shift, preceded by an assertion of their
documented condition: a nonzero divisor, no signed `MIN / -1`, a zero remainder
for `exact_div`, a shift amount below the width. `<*const T>::align_offset`,
`<*mut T>::align_offset` and `NonNull::align_offset` are safe functions and
needed nothing else. Address alignment follows ESBMC's object model (the
fixtures check `(addr + stride * o) % align == 0` and the offset bound), not a
real allocator's addresses.

### Challenge 6 (NonNull): `write_bytes` with a nondeterministic count

Measured 2026-12-18 on ESBMC master `392abd1a1` (before) and plus esbmc#12414
(after), Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux
x86_64, `esbmc main.rs` (Bitwuzla 0.9.0, built from source: the CaDiCaL
tarball is refused with HTTP 403 but a `git clone` of it works) and `esbmc
--z3 main.rs`, the 198 crates of `scripts/vrs/ch6_harnesses.py`, 4 jobs at a
time, 120 s each. CBMC was not run; "expected" is the contract's verdict.

| Family | Crates | Before, both solvers | After, Bitwuzla | After, Z3 |
|---|---|---|---|---|
| `write_bytes` over `u8`, `u32`, `u64` (nondeterministic offset and count in an 8-element array), pass and `_fail` | 6 | no verdict in 120 s (the per-element loop has no bound symex can see) | 6 as expected, 0.08 to 0.17 s | 6 as expected, 0.10 to 0.19 s |
| all 198 | 198 | 189 | 195 | 195 |

The 3 `dangling` pass crates differ in both columns: their assertion
(`addr == align_of`) is the one esbmc#12408 corrects. `drop_in_place` (12) and
`align_offset` (6) already give the expected verdict on master. 195 of 198
(98.5%) have the expected verdict under both solvers; none has the opposite
verdict except the 3 above.

**What this PR changes in the frontend.** `ptr::write_bytes` of an integer
pointee is one call of the `__ESBMC_memset` intrinsic for `count * size_of::<T>()`
bytes, after core's own aligned-and-non-null precondition. Symex sets the whole
range in one assignment and claims `memset length exceeds object bounds`. When
it declines (a pointer that may point to several objects, an object over 1024
bytes with a symbolic count) it calls `__memset_impl`, which the frontend emits
as a byte loop; that case does not terminate for a symbolic count, as before.
Mutation: dropping the element size from the byte count makes the `i64`, `u32`
and `u8` pass fixtures FAILED and the `bounds` fixture SUCCESSFUL. Native
`rustc` agrees on the pass fixtures (10 000 to 38 000 runs each). The `bounds`
and `dangling` fixtures are undefined behaviour with no native panic. Kani not
run. Shared code (`src/goto-symex`) is unchanged.

### Challenge 14 (convert::num): casts between floats and 128-bit integers

Measured 2026-12-18 on ESBMC master `fa631425f` plus esbmc#12462, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab` (unchanged), Linux x86_64,
LLVM 18, `esbmc main.rs` (Bitwuzla 0.9.0, built from a `git clone` of CaDiCaL
as in the Ch6 note) and `esbmc main.rs --z3` (Z3 4.8.12), 120 s each, the 19
128-bit crates of `scripts/vrs/ch14_harnesses.py`. CBMC was not run; "expected"
is the challenge text's verdict.

| Group | Crates | Expected | Before, both solvers | Bitwuzla | Z3 |
|---|---|---|---|---|---|
| `float_F_T`, `F` in `f32`, `f64`, `T` in `u128`, `i128` | 4 | SUCCESSFUL | rejected | 4 | 4 |
| `float_F_T_no{nan,inf,lo,hi}_fail` (`f32_u128` has no `hi` crate: every finite `f32` is below 2^128) | 15 | FAILED | rejected | 15 | 15 |

With esbmc#12452, 318 of 337 crates (94.4%) had the expected verdict; with this
PR 337 of 337 (100%) do under both solvers, 0.0 to 0.1 s each, none with the
opposite verdict. Bounded or all-input: every result is for every float of the
type. Unproved: `f16` and `f128` (rejected by the frontend, not generated),
the type invariants as Kani invariants (here assumptions), and the contracts
as such.

**What this PR changes in the frontend.** The rejection of `as` between a float
and a 128-bit integer, and of `to_int_unchecked::<u128>`/`<i128>` and the
`float_to_int_unchecked` intrinsic to a 128-bit target, is removed. The
lowering is the existing one at 128 bits: `typecast2t` with round-to-nearest-even
for int to float (`u128::MAX as f32` is infinity), the `if2t` saturation for
float to int, and for `to_int_unchecked` an assert then an assume of
`x < 2^w && x > MIN - 1`. For `f32` and `u128` the bound 2^128 is not an `f32`
and the constant is `+INFINITY`; every finite `f32` is below it, so the
precondition and the saturation are still exact. GOTO excerpt (`f32` to
`u128`): `ASSERT self < +INFINITY && self > -1.000000f // float_to_int_unchecked: NaN, infinity or out of range`, then
`_0=isnan(self) ? 0 : self <= 0.000000f ? 0 : self >= +INFINITY ? 0xFFFF...FFFF : (unsigned _ExtInt(128))self`.
19 new fixtures (`float_i128_*`, `float_u128_*`, `float_f64_to_i128_pass`,
`float_f32_to_u128_pass`, `unsafe_float_to_int_*128*`) replace
`unsupported_float_u128` and `unsupported_float_to_int_unchecked_u128`: 781 of
781 `rust-frontend` fixtures pass under Bitwuzla and Z3. Mutation: rounding
toward zero fails `float_i128_cast_pass`, `float_u128_round_fail` and
`float_u128_inf_fail`; an off-by-one saturation limit and an inexact lower
bound fail `float_i128_cast_pass`, `float_i128_saturate_fail`,
`unsafe_float_to_int_u128_pass` and `unsafe_float_to_int_symbolic_u128_pass`.
Native `rustc` (oracle) agrees on the 13 fixtures that run natively; Kani 0.68.0
agrees on the 7 it was run on (`float_i128_cast_fail`, `float_i128_saturate_fail`,
`float_u128_inf_fail`, `float_u128_round_fail`, `unsafe_float_to_int_u128_pass`,
`float_i128_sign_pass`, `float_i128_cast_pass`); Miri confirms the six
`unsafe_float_to_int_*_fail` fixtures as undefined behaviour (`float_to_int_unchecked`
called on a value that cannot be represented). Symbolic 128-bit conversions cost
Z3 up to 18 s, so the symbolic fixtures hold one property each.

### Next increment by the ranking

-13. Ch13 after esbmc#12482 (38 of 46 crates): the extern `strlen` behind `CStr::from_ptr` and `Bytes::count` (a checked byte loop, as `write_bytes` is lowered), the call-site precondition of `from_bytes_with_nul_unchecked`, `CloneToUninit`, and `CStr::to_str` of nondeterministic bytes (memory). Next unmeasured by shape: Ch1 (transmutation).

-12. Ch7 after this PR (268 of 268, no frontend gap on x86_64): `AtomicPtr` `compare_exchange` and `fetch_*` (rejected); weak-memory orderings need threads. Next unmeasured by shape: Ch13 (`CStr`), then Ch1 (transmutation).

-11. Ch11 after esbmc#12471 (134 of 138 Bitwuzla, 137 of 138 Z3): the five solver-cost crates (a multiplier-equivalence miter; a different specification or `--ir`-style encoding is a solver question, not a frontend one); `f16` and `f128` `to_int_unchecked`. Next unmeasured by shape: Ch1 (transmutation), Ch13 (`CStr`), Ch7 (atomics).

-10. Ch14 after esbmc#12462: all 337 crates have the expected verdict; what is left is `f16`/`f128` (rejected) and a submission through the ESBMC `--binary` workflow. Next by shape: Ch1 (transmutation), unmeasured.

-9. ~~Ch14 after esbmc#12452 (318 of 337): float to 128-bit integer conversions (19 crates)~~ (esbmc#12462), then `f16` and `f128`. ~~`to_int_unchecked`~~ and ~~Bitwuzla for the NonZero crates~~ are done.

-8. ~~Ch14: `f32`/`f64::to_int_unchecked`~~ (esbmc#12452).

-7. Ch9 after esbmc#12441: `checked_mul` and `checked_div` need a decision procedure for a symbolic 64-bit multiplication or division (solver cost, no frontend construct stops); the next unmeasured challenge by shape is Ch14 (`convert::num`) or Ch1 (transmutation).

-8. Ch6 after esbmc#12425: `align_offset` with a nondeterministic alignment (esbmc#12380 was its blocker; re-measure), then the byte-loop fallback of `write_bytes` for a pointer to several objects. esbmc#12227 (struct padding) is fixed on master (`struct_padding_*` fixtures; its reproducer is SUCCESSFUL under both solvers) and can be closed; esbmc#12258 (byte offset into a zero-sized allocation, false proof) is open and unclaimed.

-4. Ch6 after esbmc#12374: ~~`align_offset`~~ (esbmc#12377), the `write_bytes` solver cost (6), the `dangling` pass crates (3 wrong verdicts: address equals the alignment), `read_unaligned` of a pointee that is not an integer.

-6. Ch6 after esbmc#12414: the 3 `dangling` pass crates (esbmc#12408), then a pointer to several objects or a large object with a symbolic `write_bytes` count (the byte-loop fallback does not terminate).

-5. esbmc#12380 (a loop on a constant multiplication's overflow flag does not terminate under symbolic execution; fix in `overflow2t::do_simplify`, shared code, needs `needs-svcomp-run`), then `align_offset` with a nondeterministic alignment.

-3. Ch6 after esbmc#12360: `drop_in_place` (12 crates, glue for the pointee; esbmc#12374), ~~`align_offset` (6)~~ (esbmc#12377), `read_unaligned` of a non-integer pointee (6), the `write_bytes` solver cost (6), and the 6 wrong verdicts (`dangling` pass: no integer-to-pointer cast; `write_unaligned` pass: `copy_nonoverlapping` in core's body).

-2. Ch6 stopping constructs left after esbmc#12333 (null pointer constant, done): the 36 `unsafe` calls (esbmc#12331 claims `swap`, `replace`, volatile and `offset_from_unsigned`), the 9 `NonZero::new` transmute of a pointer for `addr`/`with_addr`/`map_addr` (`nonzero.rs:407`), `align_offset` (6), `read_unaligned` of a non-integer pointee (6).

-1. Ch6 stopping constructs left after esbmc#12331, by crates: `drop_in_place` admitted in
   the crate's unsafe code (6); `NonZero::new` for
   `addr`/`with_addr`/`map_addr` (9); esbmc#12313 (fixed by esbmc#12328; the `dangling` pass crates and `write_unaligned` pass crates remain wrong).

0. Ch2 stopping constructs left after this PR: `dyn` pointees for `size_of_val`
   and `align_of_val` (6 crates), the `vtable_size` and `vtable_align` intrinsics
   (8; `core_intrinsics` and `ptr_metadata` are not allowed features), and the
   solver cost of the 100-element buffer harnesses (9 timeouts).

1. ~~`ptr::copy`/`copy_nonoverlapping`~~ (esbmc#12226, esbmc#12238), ~~`write_bytes`~~ (esbmc#12244), `get_unchecked`
   and `read_unaligned` in the crate, with bounds, alignment
   and initialisation checks (blocks the unsafe-heavy challenges: Ch2, Ch3, Ch13). Raw pointer dereference (#12202),
   in-bounds arithmetic with `ptr::read`/`write` (#12214) and `offset_from` are done.
2. `NonZero<T>::ilog2/ilog10` and the rest of Ch30's `nonzero.rs` harnesses.
3. ~~`NonZero::new` in core's `to_le`/`from_le` (24 Ch12 harnesses)~~ (esbmc#12231), `switch`
   on 128-bit values (3), the `&mut T` to `&mut NonZero<T>` cast behind
   `from_mut` (24), and a strategy for the exponent loop of `pow` (24).

### Challenge 11 (numeric primitives): harnesses measured

Measured 2026-12-18 on ESBMC master `c13dab2a3` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, `esbmc
main.rs` (Bitwuzla 0.9.0) and `esbmc main.rs --z3` (Z3 4.13.3), 4 jobs at a
time, 120 s each. Challenge 11 is resolved upstream. Chosen because it was
unmeasured and every method is pure integer code. `scripts/vrs/ch11_harnesses.py`
writes 138 crates; no code is copied from core. Part 3 (`to_int_unchecked`) is
the Ch14 measurement; `f16` and `f128` are rejected by the frontend. CBMC and
Kani were not run on these crates, so "expected" is the challenge text's
verdict: a pass crate assumes the documented precondition and asserts the
result against an independent specification (arithmetic redone in `i128`, a
shift redone with `<<`); a `_fail` crate assumes the precondition is violated.

| Family (crates) | Expected | Before this PR | Bitwuzla | Z3 |
|---|---|---|---|---|
| `unchecked_{add,sub}`, pass and `_fail` (40) | SUCCESSFUL / FAILED | 40 | 40, at most 0.3 s | 40, at most 0.2 s |
| `unchecked_mul` pass (10) | SUCCESSFUL | 8 Bitwuzla, 6 Z3 (first run, `i128` specification: `i32`, `i64` time out, Z3 also `i16`, `u64`) | 10 (`i16`: 31 s) | 9 (`i16` times out) |
| `unchecked_mul` `_fail` (10) | FAILED | 10 | 10 | 10 |
| `unchecked_{shl,shr}`, pass and `_fail` (40) | SUCCESSFUL / FAILED | 40 | 40 | 40 |
| `wrapping_{shl,shr}` (20) | SUCCESSFUL | 20 | 20 | 20 |
| `unchecked_neg`, pass and `_fail` (10) | SUCCESSFUL / FAILED | 0 rejected: `unsupported Rust unsafe call` | 10 | 10 |
| `widening_mul` (4) | SUCCESSFUL | 0 rejected: feature not allowed | 2 (`u32`, `u64` time out) | 4, at most 0.4 s |
| `carrying_mul` (4) | SUCCESSFUL | 0 rejected: feature not allowed | 2 (`u32`, `u64` time out) | 4, at most 0.8 s |

Before this PR 118 of 138 (Bitwuzla) and 116 of 138 (Z3) crates had the
expected verdict. After it, 134 of 138 (97.1%) under Bitwuzla and 137 of 138
(99.3%) under Z3; no crate has the opposite verdict. The five misses are solver
cost, not a rejected construct: Bitwuzla does not finish the equality of a 32 or
64-bit product with its double-width form (`widening_mul_u32`, `_u64`,
`carrying_mul_u32`, `_u64`; re-run alone, unloaded, still 120 s), and Z3 does
not finish `unchecked_mul_i16` against its `i128` product. The generator
compares `unchecked_mul` above 16 bits with `wrapping_mul` for the same reason:
two different multiplier circuits do not finish in 120 s (the first run's
`unchecked_mul_i32` and `_i64`). The property the challenge asks for, absence of
overflow and undefined behaviour, is the method's own precondition check and is
the same in both specifications. Bounded or all-input: every result is for every
input of the type. Not covered: `u128` `widening_mul` and `carrying_mul` (a
256-bit intermediate; the challenge lists `u8` to `u64`), and the signed forms
(unstable, not listed).

Native check (pinned rustc against `oracle/esbmc.rs`): the 6 new fixtures agree.
Kani 0.68.0 agrees on `unsafe_unchecked_neg_pass`, `carrying_mul_pass` and
`carrying_mul_fail`. It also reads FAILED on `unsafe_unchecked_neg_fail`, at the
inner `unchecked_sub` overflow check, where ESBMC reports core's
`i64::unchecked_neg cannot overflow` precondition check (same verdict, different
property). Kani's own nightly (2026-08-21) changed `widening_mul` to return the
double-width integer, so the two `widening_mul` fixtures do not compile there:
Kani not run on them.

**What this PR changes in the frontend.** `unchecked_neg` is admitted by name in
the crate's unsafe code: core's body is `unchecked_sub(0, x)` behind
`assert_unsafe_precondition!`, both already lowered. `-Zallow-features` gains
`widening_mul`, which gates `widening_mul` and `carrying_mul` on this nightly.
Both call the `carrying_mul_add` intrinsic, which has a fallback body in core
(`CarryingMulAdd`, plain Rust that widens, multiplies, adds and splits); the
driver lowers a call to it as a call to that body instead of rejecting the
intrinsic. No C++ changed. `--goto-functions-only` for `u8` shows the widening to
`unsigned short int`, the multiply and two adds, and the split with a shift by 8.

**What a submission would need.** Challenge 11 is resolved upstream; its
contracts live in `core::num` and run through the ESBMC workflow on
goto-binaries, so these harnesses are evidence, not a submission.

### Challenge 7 (atomic types): harnesses measured

Measured 2026-12-18 on ESBMC master `5e0c303633` (version 8.9.0, built with the
Rust frontend, LLVM 18), Rust `nightly-2026-05-01`, verify-rust-std
`a53917f2dab`, Linux x86_64, `esbmc main.rs` (Bitwuzla 0.9.0) and
`esbmc --z3 main.rs` (Z3 4.13.3), 4 jobs at a time, 120 s and a 6 GB
address-space cap each. Challenge 7 is open. Chosen because it was unmeasured
and the frontend already lowers single-threaded atomics and `from_ptr`.
`scripts/vrs/ch7_harnesses.py` writes 268 crates; no code is copied from core.
CBMC and Kani were not run, so "expected" is the challenge text's verdict.

- Part 1: `from_ptr` on `AtomicBool`, the ten integer atomics (`u8` to `u64`,
  `usize`, `i8` to `i64`, `isize`) and `AtomicPtr<T>` for pointees of size 0, 1,
  2, 4 and 12. A pass crate passes a valid pointer, reads and writes through the
  atomic and checks the pointee. A `_fail` crate passes a null, misaligned,
  one-past-the-end or dangling pointer, and uses the result (`load`) or does not
  (`_unused`: the precondition of `from_ptr` itself).
- Part 2 and 3: `store`, `load`, `swap`, `fetch_add`, `fetch_sub`, `fetch_and`,
  `fetch_nand`, `fetch_or`, `fetch_xor`, `fetch_max`, `fetch_min`,
  `compare_exchange`, `compare_exchange_weak` on the ten integer types, and the
  `AtomicBool` forms. The ordering is a nondeterministic choice among the
  orderings the method accepts, so one crate reaches the `_relaxed`, `_acquire`,
  `_release`, `_acqrel` and `_seqcst` intrinsics of Part 3. The result and the
  final value are compared with plain arithmetic on the initial value
  (`wrapping_add`, `&`, `max`, ...). The invalid orderings of `store`, `load`
  and the failure ordering of `compare_exchange` are `_fail` crates (the ordering
  is chosen nondeterministically among the invalid ones: rustc's
  `invalid_atomic_ordering` lint rejects a literal one).

| Group | Crates | Expected | Bitwuzla | Z3 | Time |
|---|---|---|---|---|---|
| `store`, `load`, `swap`, `fetch_*` (11 methods) over 10 integer types | 110 | SUCCESSFUL | 110 | 110 | at most 0.3 s |
| `compare_exchange`, `compare_exchange_weak` over 10 integer types | 20 | SUCCESSFUL | 20 | 20 | at most 0.3 s |
| `AtomicBool` `store`, `swap`, `fetch_and`, `fetch_nand`, `fetch_or`, `fetch_xor`, `fetch_not`, `compare_exchange` | 8 | SUCCESSFUL | 8 | 8 | at most 0.1 s |
| `from_ptr` pass: 10 integer types, `AtomicBool`, `AtomicPtr<T>` over 5 pointees | 16 | SUCCESSFUL | 16 | 16 | at most 0.2 s |
| invalid ordering: `store` (Acquire, AcqRel), `load` (Release, AcqRel), `compare_exchange` failure (Release, AcqRel) | 30 | FAILED | 30 | 30 | at most 0.2 s |
| `from_ptr` null, one past the end, dangling, used and `_unused` (10 integer types; `AtomicBool` used only) | 63 | FAILED | 63 | 63 | at most 0.2 s |
| `from_ptr` misaligned, used and `_unused` (the 8 integer types wider than a byte) | 16 | FAILED | 16 | 16 | at most 0.2 s |
| `AtomicPtr::from_ptr` of a null pointer, 5 pointees | 5 | FAILED | 5 | 5 | at most 0.1 s |

268 of 268 crates give the expected verdict under both solvers (100%); none
gives the opposite verdict; none is rejected. Each failing crate reports the
property one would expect: `dereference failure: NULL pointer`, `array bounds
violated`, `accessed expired variable pointer`, `Incorrect alignment when
accessing data object` (all inside `Atomic::<T>::from_ptr`, also for the
`_unused` forms), and core's `there is no such thing as an acquire-release
store` / `load` / `failure ordering` for the ordering crates.

Mutations of the harnesses fail as they should, under both solvers: each of
the five orderings is reachable in `swap` (an `assert!(o != Ordering::X)` fails
for every `X`), as are the three of `load` and of `store`; changing the
specification of `fetch_add`, `fetch_sub`, `fetch_nand`, `fetch_and`,
`fetch_or`, `fetch_xor`, `fetch_max`, `fetch_min`, `swap`, `store`,
`compare_exchange`, `compare_exchange_weak`, the `AtomicBool` `fetch_nand`,
`fetch_xor` and `compare_exchange`, `from_ptr` and `AtomicPtr::from_ptr` makes
each FAILED.

Native check (pinned rustc against `oracle/esbmc.rs`): all 268 crates compile;
each of the 154 pass crates runs 60 seeded inputs without a panic; each of the
30 ordering crates panics with core's message on 20 of 20 seeded runs. The 84
`from_ptr` `_fail` crates are undefined behaviour and do not panic natively
(Miri and Kani not run).

**Not covered, and why.** `AtomicU128` and `AtomicI128` (Part 1 lists their
`from_ptr`): rustc's `x86_64-unknown-linux-gnu` has no
`target_has_atomic = "128"`, so the types do not exist there; they would need a
macOS arm64 run and admitting `integer_atomics` in the driver, which cannot be
tested here and is not done. Data races and weaker-than-`SeqCst` behaviour
(threads are rejected; Part 3's per-ordering intrinsics are all lowered as a
sequentially consistent read and write), `AtomicPtr` `compare_exchange` and
`fetch_*` (rejected, COVERAGE.md), `AtomicPtr::from_ptr` of a misaligned,
dangling or out-of-bounds slot, a `from_ptr` pointee reached through
`*mut T` of arbitrary address (the harness points at objects: an arbitrary
integer address has no pointer to cast from), `fetch_update`, Kani's contracts
as such. The `from_ptr` check is for the pointee's size, not for the lifetime
`'a`.

**What this PR changes.** The frontend: nothing. `COVERAGE.md`'s limitation
for `AtomicU128`/`AtomicI128` now says they are unreachable on this target.

**What a submission would need.** Challenge 7 is open and its contracts would
live in `core::sync::atomic` and `core::intrinsics`, run through the ESBMC
workflow on goto-binaries (`--binary`), not through the native frontend, so
these harnesses are evidence, not a submission.

### Challenge 1 (core transmuting methods): harnesses measured

Measured 2026-12-19 with ESBMC master `353500c21` (the frontend change below
applies to two harnesses only; the rest ran on master), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64,
`esbmc main.rs` (Bitwuzla 0.9.0) and `esbmc --z3 main.rs` (Z3 4.8.12), 300 s
per crate. Bitwuzla builds in this container when CaDiCaL is cloned with
`git clone --branch rel-2.1.2 https://github.com/arminbiere/cadical` into
`build/_deps/bitwuzla-src/subprojects/cadical-rel-2.1.2` (with the overlay from
`subprojects/packagefiles/cadical` copied in) before CMake runs; the tarball
download is refused (HTTP 403), `git clone` is not. Built with LLVM 18.

Challenge 1 is resolved upstream. Its Kani harnesses are contracts on the
functions in the challenge's table; the frontend cannot reach the unstable
ones (`AsciiChar`, `Alignment`, `MaybeUninit::{array_assume_init, transpose,
copy_from_slice}`, `next_chunk`, `try_from_fn`, `as_simd`, `is_aligned_to`
by name) because the driver passes `-Zallow-features=` with three names, so
rustc rejects them before the frontend runs. `scripts/vrs/ch1_harnesses.py`
writes 76 crates for the stable ones: `char::from_u32`, `TryFrom<u32>`,
`from_u32_unchecked`, `from_digit`, `encode_utf8`/`encode_utf16`, `Chars`,
`str::as_bytes`, `make_ascii_*`, `Layout::from_size_align` (and `_unchecked`),
`Ipv6Addr::new`/`segments`, `[T; N]::into_iter`, `align_to`, `memchr`/`memrchr`
through `contains`/`rposition`, `char` ranges, `is_aligned`, and `transmute`
of integers to `char`, `bool`, an enum and arrays. Scalar crates cover every
input; slice and string crates use arrays of at most 16 bytes and are
**bounded**. They are not Kani's contracts; CBMC and Kani were not run, so
"expected" is the verdict the documented behaviour gives. No code is copied
from core.

| Group | Crates | Bitwuzla | Z3 |
|---|---|---|---|
| expected verdict | 37 of 76 (49%) | 37 | 37 |
| different verdict | 0 | 0 | 0 |
| rejected by the frontend | 39 | 39 | 39 |
| resource limit | 0 | 0 | 0 |

The 37: `char::from_u32`, `try_from`, `from_u8`, `from_digit` (and its radix
panic), `len_utf8`/`len_utf16`, `encode_utf16` (and its short-buffer panic),
ASCII case on `char` and `u8`, `char` ranges (`Step`), `Chars::next_back`
(4 strings), `str::as_bytes` (4), `Layout::from_size_align` and `array`,
`Ipv6Addr` (3), `is_aligned` (2), `[u8]::contains` (2), `rposition`,
`slice::make_ascii_lowercase`, `transmute` of `u32` to `char` (valid and
invalid), of `u32` to `[u8; 4]` and between `u16` and `i16`. All times are
0.0 to 0.3 s except `layout_from_size_align` (0.3 s Bitwuzla, 3.4 s Z3).
Native `rustc` runs (300 seeds each, `oracle/esbmc.rs`) never panic on a pass
crate, and 17 of the 22 `_fail` crates panic natively.
`char_from_u32_unchecked_surrogate_fail` panics on input 55300 (core's unsafe
precondition check) though not on random inputs. The other four
(`transmute_u32_char_invalid_fail`, `transmute_u8_bool_invalid_fail`,
`maybe_uninit_uninit_read_fail`, `maybe_uninit_array_partial_fail`) are
undefined behaviour that a native run does not detect without Miri (not run);
ESBMC reports FAILED only for the first. Kani not run.

**First rejection per stopping construct** (39 crates):

| Construct | Crates | Where |
|---|---|---|
| unsafe call not admitted in the crate: `slice::align_to`/`align_to_mut` | 7 | `align_to` |
| `Layout::from_size_align_unchecked` | 4 | |
| `char::from_u32_unchecked` | 3 | |
| `MaybeUninit::{write, assume_init}`, `mem::transmute_copy` | 3 | |
| `&mut str` to `*mut [u8]` pointer cast (`from_utf8_mut`, `str::as_bytes_mut`) | 6 | `str/converts.rs:213`, `str/mod.rs:548` |
| `char_count_general_case` call from `str::count` | 5 | `str/count.rs:33` |
| `transmute_unchecked` of `[T; N]` to `[MaybeUninit<T>; N]` (`array::IntoIter`) | 3 | `array/iter.rs:68` |
| `transmute` of `u8` to `bool` | 2 | crate |
| `transmute` of `[MaybeUninit<u8>; N]` to `[u8; N]` | 2 | crate |
| `transmute` of `&T` to `*const T` | 1 | crate |
| `[const { MaybeUninit::uninit() }; N]` (`array::from_fn`) | 1 | `array/mod.rs:153` |
| assertion on a transmuted enum (`unsupported Rust assertion`) | 2 | crate |

**Frontend bug found: esbmc#12500.** `slice_make_ascii_lowercase` and
`u8_rposition` (as first written) ran out of memory under both solvers. The
second was a harness error (a loop whose bound is symbolic cannot terminate
without `--unwind`, which the frontend rejects) and is fixed in the generator.
The first is a frontend bug: MIR blocks were emitted in index order, so core's
inlined `to_ascii_lowercase` put a join block before its two arms, the arms
ended in a backward `GOTO`, and symbolic execution unwound the loop without
end (120000 `Unwinding loop` lines on two nondet bytes). Emitting the blocks of
a function that has a loop in reverse post-order fixes it: the crate gives
SUCCESSFUL in 0.1 s under both solvers. The change exposed `symex_realloc`
copying nothing from an old object whose element type differs from the first
listed object's only in signedness (core's dangling `u8` slice and the
`i8` heap object of `Vec`), so `Vec` growth lost its contents; integers of the
same width are now copied through a cast.

**Gate not met, so the PR stays a draft.** Under Bitwuzla all 797 fixtures
pass (4 new). Under Z3 `string_from_pass`, `string_push_str_pass`,
`vec_grow_pass`, `vec_into_iter_u32_pass` and `vec_macro_float_pass` exceed the
120 s CI limit (with MIR block order they take 83, 46, 19, 20 s and the rest
pass): merging states at joins in core's allocation code is several times
slower under Z3 even when only functions with a loop are reordered. The next
step is a narrower condition than "the function has a loop" (reorder only the
loop's own blocks) or a cheaper realloc path; neither was tried. The Ch1 table
does not depend on it.

**Cause of the Z3 slowdown, fixed.** `block_order` took the `target` field of
every terminator as a jump, but `Return`, `Unreachable`, `Panic` and
`SliceIndexFail` leave it at its default of 0. Each of them added an edge to
block 0, which is always open in the depth-first search, so nearly every function
counted as having a loop and was reordered, not only those with one. Those
terminators no longer contribute a successor. Under Z3 on one machine, with the
fix: `string_from_pass` 93 s (94 s with no reordering, over 110 s before),
`string_push_str_pass` 18 s, `string_push_char_pass` 8 s, `vec_grow_pass` 11 s,
`vec_into_iter_u32_pass` 4 s, `vec_macro_float_pass` 2 s; the four `block_order_*`
fixtures still pass under both solvers.

**Not covered.** Parts I to IV as contracts; the unstable functions above; any
UB check of a transmute other than to `char`.

**Next increment by the ranking.** Ch1 after this PR: ~~admit `char::from_u32_unchecked`
and `Layout::from_size_align_unchecked`~~ (done, below), the `&mut str` to `*mut [u8]` cast (6), `transmute` of `u8` to `bool` (2),
then `align_to` (7).

### Challenge 1: `char::from_u32_unchecked` and `Layout::from_size_align_unchecked`

Re-measured 2026-12-19 on ESBMC master `ad5c268d6` plus this PR (the claim
commit of esbmc#12509 merged without the implementation), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, LLVM 18,
the 76 crates of `scripts/vrs/ch1_harnesses.py` above, `esbmc main.rs`
(Bitwuzla 0.9.0) and `esbmc main.rs --z3` (Z3 4.13.3), 3 jobs, 120 s each. The
slice and string crates are bounded, as above; the scalar ones cover every
input. CBMC and Kani were not run on the harnesses.

| Group | Before (2026-12-19, esbmc#12501) | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 37 of 76 (49%) | 44 (58%) | 44 (58%) |
| different verdict | 0 | 0 | 0 |
| rejected by the frontend | 39 | 32 | 32 |
| resource limit | 0 | 0 | 0 |

The two solvers agree on every crate; times are 0.1 to 0.4 s (Bitwuzla) and
0.1 to 7.3 s (Z3). The 7 crates that move are the 4 `layout_from_size_align_unchecked`
and 3 `char_from_u32_unchecked` crates of the table above. First stopping
construct of the 32 left: `unsafe` call not admitted 10 (`align_to`,
`align_to_mut`, `MaybeUninit::{write, assume_init}`, `transmute_copy`),
`transmute` in the crate 5, `char_count_general_case` at `str/count.rs:33` 5,
`str/mod.rs:548` 3 and `str/converts.rs` 3 (`&mut str` to `*mut [u8]`),
`array/iter.rs` 3, assertion on a transmuted enum 2, `array/mod.rs:153` 1.

Mutants fail: reverting the admission leaves all 12 fixture runs (6 fixtures,
2 solvers) failing; `c as u32 == x + 1`, `l.size() == size + 1` and
`l.align() == 1` in the pass fixtures read FAILED under both solvers.

**What this PR changes in the frontend.** `unsafe` calls to
`char::from_u32_unchecked` and `Layout::from_size_align_unchecked` in the crate
are lowered as core's bodies are (they were rejected as `unsafe` calls). Core's
`assert_unsafe_precondition!` reports an invalid `char` (above `0x10FFFF` or a
surrogate) and an alignment that is not a power of two or a rounded-up size
above `isize::MAX`; the `char` transmute in core's body also asserts validity.
`unsupported_unsafe_layout_unchecked` is removed: its
`from_size_align_unchecked(8, 3)` is now a violated precondition
(`unsafe_layout_unchecked_align_fail`). Six fixtures: 2 pass, 4 `_fail`, one per
condition.

**Oracle and Kani.** The native oracle agrees on the six fixtures' verdicts and
inputs; for the two `char` `_fail` fixtures it reports the panic at a line
inside core's `from_u32_unchecked` where ESBMC reports the call site in
`main.rs` (same message, same inputs). Kani 0.68.0 agrees on the two pass
fixtures and reports SUCCESSFUL on all four `_fail` fixtures: it does not check
core's `assert_unsafe_precondition!` here (as for `null_ptr_new_unchecked_fail`
in COVERAGE.md). Miri not run (not installed).

**Fixture gate on master.** `string_from_pass` and `string_push_str_pass` do not
finish under `--z3` within 120 s on master without this PR either (checked with
the driver reverted: `string_from_pass` was killed at 200 s); filed as
esbmc#12514. Under Bitwuzla all 832 fixtures pass; under Z3 830 of 832.

**What a submission would need.** Challenge 1 is resolved upstream; its
contracts live in `core` and run through the ESBMC workflow on goto-binaries,
so these harnesses are evidence about the native frontend, not a submission.

### Challenge 2: `copy` and `copy_nonoverlapping` with a symbolic count

Measured 2026-12-19 on ESBMC master `353500c21` and esbmc#12486, Rust
`nightly-2026-05-01`, Linux x86_64, `esbmc --z3 main.rs` (Z3 4.13.3 only:
Bitwuzla could not be built, its CaDiCaL download from `github.com` returns
HTTP 403, and `github.com/model-checking/verify-rust-std` cannot be cloned
either, so the pinned `a53917f2dab` harness sources were not re-read; the Ch2
crates come from `scripts/vrs/ch2_harnesses.py`). The previous ledger entry
named this the next increment: `write_bytes` already calls `__ESBMC_memset`
(esbmc#12414), while `copy` and `copy_nonoverlapping` unrolled one
dereference per element and needed a bound symex could see.

**Change.** For an integer pointee, the lowering asserts non-overlap
(`copy_nonoverlapping`), dereferences the first and last element of both ranges
when the count is nonzero (null, dangling, out of bounds, misaligned), and
calls `__ESBMC_memmove` or `__ESBMC_memcpy` with `count * size_of::<T>()`
bytes; symex then copies the range in one assignment, or calls the byte loop
`__memmove_impl`/`__memcpy_impl` when it cannot. Other pointees keep the loop.

| Case | Master | This PR |
|---|---|---|
| `unsafe_copy_symbolic_pass` (`copy`, count `<= 64`, `[u8; 64]`) | no verdict in 60 s | SUCCESSFUL, 0.2 s |
| `unsafe_copy_nonoverlapping_symbolic_pass` (`[u32; 64]`, count `<= 64`) | no verdict in 60 s | SUCCESSFUL, 0.5 s |
| Ch2 `copy_u8` with constant offsets, no `m` assertion (scratch) | no verdict in 40 s | SUCCESSFUL, 1.1 s |
| the 9 Ch2 `copy`/`copy_nonoverlapping` pass crates (symbolic offsets into two buffers) | 0 of 9 | 0 of 9: Z3 out of memory at a 6 GB cap or 120 s |
| the 6 Ch2 crates with constant offsets and the `m` assertion (scratch) | 0 of 6 | 0 of 6 |

**Left.** A symbolic source or destination offset (`d.rs`/`e.rs` scratch
variants: 40 s without verdict, 20 s) and a destination that may point into
two objects (`dst_in_1`) are costs of symex's `memcpy` model and of the
formula, not of the frontend; they need a change in shared code
(`src/goto-symex/engine/builtin_functions/memory_ops.cpp`) and are not
attempted here. Ch2 stays at the 28 of 51 crates of the previous
measurement.

**Validation.** 7 fixtures (`unsafe_copy_symbolic_pass`,
`unsafe_copy_symbolic_distance_pass`, `unsafe_copy_nonoverlapping_symbolic_pass`,
and four `_fail`: count past the buffer, wrong result, overlap, misalignment).
The `rust-frontend` suite passes 800 of 800 under Z3; unit tests 967 of 967.
Mutations (rebuilt, files copied): dropping the two range reads and the
non-overlap assert flips `unsafe_copy_symbolic_count_bounds_fail`,
`unsafe_copy_nonoverlapping_symbolic_overlap_fail`, `unsafe_copy_nonoverlapping_overlap_fail`,
`unsafe_copy_nonoverlapping_dst_bounds_fail` and `unsafe_copy_align_fail`;
dropping the call flips the 5 pass fixtures; dropping the reads and the call
flips `unsafe_copy_symbolic_result_fail`, `unsafe_copy_symbolic_align_fail` and
`unsafe_copy_symbolic_count_bounds_fail`. Native oracle: agrees on the 4
fixtures that run to a verdict natively (10,000 or more inputs each, or all of
them for 8-bit ones); for the 3 `_fail` fixtures that are UB without a panic or
that panic at core's own precondition check (a different message), Miri
reports undefined behaviour in each (out-of-bounds 65-byte copy, overlapping
`copy_nonoverlapping`, 4-byte access at alignment 1). Kani not run
(`github.com` refused), Bitwuzla not run, coverage unmeasured.
The memmove direction is not observable through symex's intrinsic (it reads
both ranges before it assigns), so only the byte-loop fallback carries it; the
fallback is exercised by the pre-existing `unsafe_copy_*` fixtures on
non-integer pointees.

**What a submission would need.** Unchanged: Ch2 is open and its contracts
would live in `core::intrinsics`, checked by the ESBMC workflow on goto-binaries.

**Next increment by the ranking.** Symex's memcpy/memset with a symbolic
offset into a 100-element buffer (Ch2 `copy_*`, `write_bytes_{char,u32}`, Ch6
`write_bytes`); then Ch1 (transmutation), unmeasured.
### Challenge 13 (`CStr`): harnesses measured

Measured 2026-12-18 on ESBMC master `490cc39b1` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64,
`esbmc main.rs` (Bitwuzla 0.9.0) and `esbmc main.rs --z3` (Z3 4.13.3), 2 jobs
at a time, 120 s and 6 GB of address space each. Challenge 13 is open (no
solution merged), and its text allows bounded harnesses ("Harnesses may be
bounded"). Chosen because the criteria are byte-slice code (9 safe methods, 3
unsafe functions, 2 trait impls) and `core` already carries Kani harnesses for
it (`library/core/src/ffi/c_str.rs`, `mod verify`). `scripts/vrs/ch13_harnesses.py`
writes 46 crates: for arrays of N = 4 and 8 nondeterministic bytes and a slice
of nondeterministic length 0..=N, each method is checked against a safe-Rust
specification of the invariant ("the last byte is the only nul"), plus a `_fail`
crate that states a wrong property. No code is copied from core. CBMC and Kani
were not run: "expected" is the challenge text's verdict. **Every result is
bounded** (slices of at most 8 bytes); it is not a proof for slices of any
length.

First stopping construct on `CStr::from_bytes_with_nul`: `unsupported Rust local
type` (`c_str.rs:416`): `&CStr` points to a struct whose only field is
`[c_char]`.

| Group (crates) | Expected | Before this PR | Bitwuzla | Z3 |
|---|---|---|---|---|
| `from_bytes_with_nul`, `from_bytes_until_nul`, `invariant`, `count_bytes`, `is_empty`, `to_bytes`, `to_bytes_with_nul`, `bytes`, `as_ptr`, `Index<RangeFrom>` (20) | SUCCESSFUL | 0 rejected: local type of `&CStr` | 20 SUCCESSFUL, 0.1 to 0.4 s | 20 SUCCESSFUL, 0.1 to 0.4 s |
| the same methods with a wrong property, `_fail` (18) | FAILED | 0 rejected | 18 FAILED | 18 FAILED |
| `to_str` pass and `_fail` (4) | SUCCESSFUL / FAILED | 0 rejected | 4 out of memory (6 GB cap, 50 to 70 s) | 4 out of memory |
| `from_bytes_with_nul_unchecked` (2) | SUCCESSFUL | 0 rejected | 2 rejected: `unsupported Rust unsafe call` | 2 rejected |
| `from_ptr` (2) | SUCCESSFUL | 0 rejected | 2 rejected: extern `strlen` (`c_str.rs:767`) | 2 rejected |

38 of 46 crates (82.6%) have the expected verdict under both solvers; none has
the opposite verdict. Before this PR every crate stopped at the same local type: it was checked on `from_bytes_with_nul` and `from_bytes_until_nul`, which every crate calls, and the 46 were not re-run on the old binary. `--incremental-bmc` does not
rescue `to_str`: `str::from_utf8` of one array of two nondeterministic bytes
finishes (3.4 s), `CStr::to_str` of the same bytes does not in 100 s.

Not covered: `CloneToUninit for CStr` and the safety contracts as such (Kani's
`#[requires]`/`#[ensures]` became assertions in the harness); `CStr::bytes().count()`
and `len` (extern `strlen`); `c"..."` literals (`unsupported Rust constant`).

**Harness note.** A loop bounded by a slice's symbolic length does not
terminate under symbolic execution (the unwinder cannot decide `i < len`), and
`Bytes::next` over nondeterministic bytes unrolls until `k` overflows. The
specification helpers loop to the constant N and test `i < len` inside; the
`bytes` crates index `s[k]`, whose bounds check ends the path. Without that,
`while let Some(x) = it.next() { k += 1 }` runs out of memory. `--unwind` is
not accepted by the Rust frontend.

**What this PR changes in the frontend.** A struct whose only field is a slice
(`CStr`, `OsStr`, `Path`) has that slice's type, and a `Field` projection of it
is the identity; a raw slice pointer cast (`*const [u8]` as `*const CStr` or
`*const [i8]`) keeps `len` and casts `data` (it was rejected as an
`unsupported Rust expression`); `cstr_bytes` is an allowed feature. A `str`
newtype and `*const str` casts stay rejected. `--goto-functions-only` of
`Wrapper::new(b: &[u8]) -> &Wrapper` shows
`_3={ .data=(unsigned char *)_4.data, .len=_4.len }`, and the `[u8]` struct tag
for `Wrapper`.

**Why `from_bytes_with_nul_unchecked` is not admitted.** Its safety condition
(nul-terminated, no interior nul) is checked in core by `assert!`s on the
`const` branch of `const_eval_select` and by a `debug_assert!` on the runtime
branch, which core compiles out, so the frontend lowers a body with no check:
`unsafe { from_bytes_with_nul_unchecked(&[1, 2]) }` would read SUCCESSFUL. It
stays rejected until the precondition is asserted at the call site.

**What a submission would need.** The challenge is open. Its `core` sources already
hold Kani contracts and harnesses (`mod verify`), which the ESBMC workflow
(`scripts/run-esbmc.sh`) checks on goto-binaries; these native crates are
evidence about the frontend, not a submission. Nothing was opened on
verify-rust-std.

### Challenge 16 (iterator adapters): harnesses measured

Measured 2026-12-19 on ESBMC master `fcd76e0a4` (version 8.9.0), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, Bitwuzla
0.9.0 and Z3 4.8.12, `esbmc main.rs` and `esbmc --z3 main.rs`, 3 jobs at a time,
120 s and a 6 GB address-space cap per crate (150 s for the reruns below). Bitwuzla was built in this
container by cloning `github.com/arminbiere/cadical` at tag `rel-2.1.2` (git is
allowed through the proxy, the tarball is not) into
`build/_deps/bitwuzla-src/subprojects/cadical-rel-2.1.2` and copying
`subprojects/packagefiles/cadical` over it; LLVM 18 from the
Ubuntu archive (`libclang-18-dev`, `gcc-multilib` for `clib32`).

Challenge 16 is open (tracking issue #280) and requires unbounded
verification for generic `T`. **Every result here is bounded** (arrays of 4 and 8
`u8`, every slice length `0..=N`) and monomorphic: it is evidence about the
frontend, not a solution. Chosen because it was unmeasured and its safe
abstractions (`Zip`, `Take`, `StepBy`, `Filter`, `Enumerate`, `Skip`, `Map`,
`Copied`, `Cloned`, `Fuse`) are core generics the frontend already lowers.

`scripts/vrs/ch16_harnesses.py` writes 80 crates: 25 behaviours at N = 4 and 8
plus three probes of the unstable adapters (`array_chunks`, `map_windows`,
`next_chunk`). Each calls the public adapter on `esbmc::any_u8()` data and
asserts the result against a specification written with indexing in safe Rust;
the unsafe functions of the challenge's first table (`__iterator_get_unchecked`,
`get_unchecked` of `Zip`, `next_unchecked`) are reached through `Zip::next`,
`nth`, `fold` and `Map`/`Copied`/`Cloned` over slice iterators, not called
directly. No code is copied from core. The slice length is a loop counter, so
each length is checked separately and every loop unrolls (a symbolic length
does not: see below). A `_fail` crate negates one specification (24 of them).
CBMC and Kani were not run: "expected" is the verdict of the specification.

| Result (80 crates) | Bitwuzla | Z3 |
|---|---|---|
| expected verdict, plain BMC | 66 (82.5%) | 59 (73.8%) |
| expected verdict, with `--incremental-bmc` for the crates that had none | 71 (88.8%) | 61 (76.3%) |
| wrong verdict | 0 | 0 |
| rejected by rustc (feature not allowed) | 6 | 6 |
| no verdict, plain BMC | 8 out of memory | 8 out of memory, 7 timeouts |
| no verdict after `--incremental-bmc` (150 s) | 3 timeouts | 11 timeouts, 2 `VERIFICATION UNKNOWN` |

Times with the expected verdict: 0.1 to 22 s (Bitwuzla), 0.1 to 44 s (Z3). All 24
`_fail` crates read FAILED where a verdict exists; native `rustc` against
`oracle/esbmc.rs` runs the 50 pass crates on 300 seeded inputs each without a
panic and panics on all 24 `_fail` crates (23 on seeded inputs, `step_by_fail`
on the input `st = 2`). Kani not run.

**Stopping construct 1: plain BMC does not terminate (8 crates per solver
without a verdict).** `Filter::next` (`filter_next`, `filter_map_next`) and
`Zip::nth` (`zip_nth`, `zip_nth_fail`), each at N = 4 and 8, run out of memory. Reproducer (4-element array, no outer loop):

    let a: [u8; 4] = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut it = a.iter().filter(|x| **x > 2);
    let mut c = 0;
    while let Some(_) = it.next() { c += 1; }
    assert!(c <= 4);

`Unwinding loop 1 iteration 13021 ... Iterator::find` forever; with a constant
array, a constant predicate or a single `a.iter().find(..)` it finishes. Cause:
`find` returns from inside its loop on a symbolic condition, so after the call the
slice iterator's pointer is a merge of the per-path values; the next call's
`ptr == end` test is not decidable by symex and the loop never exits. This is
the merged-state behaviour COVERAGE.md describes for nondeterministic loop
bounds, not a translation error; `--unwind` is rejected by the frontend, so
`--incremental-bmc` is the only strategy. It decides `filter_next_4`,
`filter_map_next_4` and `zip_nth_4` under Bitwuzla (19 to 56 s) and the two
`zip_nth_fail` crates under both solvers in 0.1 s (plain BMC reports no
verdict on a crate that has a bug, so it also finds no counterexample). The 8-element ones and most Z3 runs time out.

**Stopping construct 2: Z3 and large multiplications.** Z3 plain times out at 120
to 150 s on `skip_next`, `take_next_8`, `take_fold_8`, `step_by_next_8`,
`map_fold_8`, `zip_fold_8` that Bitwuzla decides in 0.1 to 22 s (solver cost, no
frontend construct).

**Stopping construct 3: unstable adapters (6 crates per solver).** rustc rejects
`#![feature(iter_array_chunks)]`, `iter_map_windows` and `iter_next_chunk`:
not in `-Zallow-features`. With the three names added in a scratch build of
`driver.rs` (not committed) the next stops are:

| Crate | Next stopping construct |
|---|---|
| `next_chunk_probe` (`Filter::next_chunk`) | `unsupported Rust constant`: the inline `const { if needs_drop::<T>() { iter_next_chunk::<T, N> } else { next_chunk_dropless::<N> } }` of `filter.rs:106` is a `fn` pointer constant (`GlobalAlloc::Function`), which `materialize` does not lower |
| `array_chunks_probe` | `unsupported Rust constant`: `MaybeUninit<&u8>` (an uninitialised `Indirect` allocation, from `[const { MaybeUninit::uninit() }; N]`) |
| `map_windows_probe` | `unsupported Rust expression` at `maybe_uninit.rs:1549` |

The challenge's second table (`next_chunk_dropless`, `array_chunks`,
`map_windows`, `spec_next_chunk`) needs these three. Not covered: the generic `T`
requirement, `Rev`/`Chain`/`Flatten`-style adapters that are not in the
challenge's tables, `ArrayChunks::fold` and `next_back_remainder`, and the
contracts as such.

**What a submission would need.** The challenge is open. Its functions are
`unsafe fn`s and safe abstractions in `core::iter::adapters` that need Kani
contracts (`#[requires]`, `#[ensures]`) and `proof_for_contract` harnesses for
arbitrary `T` and unbounded length; the ESBMC workflow checks them on
goto-binaries (`--binary`). These native crates are evidence only. Nothing was
opened on verify-rust-std.

### Challenge 17 (`slice`): first probe and `split_at_unchecked`, `as_chunks_unchecked`

Measured 2026-12-19 on ESBMC master `fcd76e0a4c` (before) and plus esbmc#12520
(after), Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux
x86_64, LLVM 18, `esbmc main.rs` (Bitwuzla 0.9.0, built here: CaDiCaL cloned
through git, then packed into the wrap) and `esbmc main.rs --z3` (Z3 4.13.3),
4 jobs, 60 s and a 6 GB address-space cap each. Challenge 17 is open and asks
for unbounded proofs for a generic `T`. `scripts/vrs/ch17_harnesses.py` writes
122 crates, 61 per size: for an array of N nondeterministic `u8` (N in 4 and 8)
and a slice of nondeterministic length 0..=N, each function of the two tables
except `as_simd`, `as_simd_mut` and `partition_dedup_by` (unstable) is called
and checked against a safe-Rust specification; a `_fail` crate drops a
precondition of an unsafe function or states a wrong property of a safe one.
**Every result is bounded and monomorphic (`u8`, `[u8; 2]`), so none solves the
challenge.** No code is copied from core. CBMC and Kani were not run: "expected"
is the challenge text's verdict. These are not Kani's contracts.

| Result (61 crates per size) | N = 4 before | N = 4 after (Bitwuzla, Z3 identical) | N = 8 after (Bitwuzla, Z3 identical) |
|---|---|---|---|
| expected verdict | 37 (60.7%) | 44 (72.1%) | 44 (72.1%) |
| wrong verdict | 1 | 1 | 1 |
| rejected: `unsafe` call not admitted | 11 | 4 | 4 |
| rejected: unsupported core call | 8 | 8 | 8 |
| rejected: unstable feature | 2 | 2 | 2 |
| no verdict (`reverse`, out of memory at 6 GB) | 2 | 2 | 2 |

Stopping construct per family (crates per size):

| Family | Crates | Result after | First stop |
|---|---|---|---|
| `get_unchecked`, `get_unchecked_mut` (also ranges), `first_chunk`, `last_chunk`, `split_first_chunk`, `split_last_chunk` and `_mut` forms, `split_at_checked`, `split_at_mut_checked`, `as_chunks`, `as_chunks_mut`, `as_rchunks`, `as_flattened`, `as_flattened_mut`, `get_disjoint_mut`, `swap_with_slice` | 36 | as expected | |
| `split_at_unchecked`, `split_at_mut_unchecked`, `as_chunks_unchecked`, `as_chunks_unchecked_mut` (pass and `_fail`) | 7 | as expected (this PR) | `unsupported Rust unsafe call` |
| `copy_from_slice` | 2 | pass crate wrong (FAILED), `_fail` crate FAILED for the wrong reason | `copy_nonoverlapping is not modelled` in core's body (esbmc#12521) |
| `rotate_left`, `rotate_right`, `copy_within` | 6 | rejected | `ptr::copy` in core, `ptr/mod.rs:642` (esbmc#12521) |
| `binary_search_by` | 2 | rejected | `unsupported Rust call` at `hint.rs:862` (`select_unpredictable`) |
| `align_to`, `align_to_mut` | 2 | rejected | `unsupported Rust unsafe call` |
| `get_disjoint_unchecked_mut` | 2 | rejected | `unsupported Rust unsafe call`; core's body asserts each index but not disjointness, so it is not admitted |
| `swap_unchecked` | 2 | rejected by rustc | `slice_swap_unchecked` is not an allowed feature |
| `reverse` | 2 | no verdict | the swap loop runs to the slice's symbolic length: unwinding does not terminate, then out of memory |

The `copy_from_slice` pass crate reads FAILED where the harness holds natively:
core's body ends in `ptr::copy_nonoverlapping`, which the frontend lowers only
from the crate's `unsafe` code, so core's own copy asserts false. It is a
fail-closed false alarm, not a false proof; esbmc#12521 tracks it with
`rotate_*` and `copy_within`, which stop at core's `ptr::copy`. The
`copy_from_slice_fail` crate is counted as expected but fails for that same
reason, not for the length mismatch it states. Bitwuzla and Z3 agree on every
crate. Not covered: `as_simd`, `as_simd_mut`, `partition_dedup_by`, other `T`,
any unbounded length, the contracts as such.

**What this PR changes in the frontend.** `split_at_unchecked`,
`split_at_mut_unchecked`, `as_chunks_unchecked` and `as_chunks_unchecked_mut`
are admitted by name in the crate's `unsafe` code. Core's bodies assert their
documented safety conditions through `assert_unsafe_precondition!`
(`mid <= len`; `N != 0` and the length is a multiple of `N`), and the checks
are present in the lowered program for every caller: 8 fixtures
(`unsafe_split_at_*`, `unsafe_as_chunks_*`), each `_fail` one reporting the
core message. Mutation: without the four names every one of the 8 fixtures
fails (rejected as an unsafe call). Native `rustc` (oracle) agrees on all 8;
Kani not run (not attempted). The `rust-frontend` suite passes 835 of 835 under
Bitwuzla and 833 of 835 under Z3 (`string_from_pass`, `string_push_str_pass`
exceed 120 s on master too, esbmc#12514); unit tests 977 of 977. Coverage
unmeasured (no C++ changed).

**What a submission would need.** Challenge 17 is open and unbounded; its
contracts would live in `core::slice` and run through the ESBMC workflow on
goto-binaries, not through the native frontend, so these are evidence, not a
submission.

**Next increment by the ranking.** esbmc#12521 (core's `ptr::copy` and
`copy_nonoverlapping` of integer pointees through `__ESBMC_memmove` and
`__ESBMC_memcpy`: 8 Ch17 crates per size, and Vec growth), then
`select_unpredictable` (`binary_search_by`), `align_to`, and a bound for
`reverse`'s symbolic-length loop.

### Challenge 17: core's own integer copies (esbmc#12521)

Measured 2026-12-19 on ESBMC master `949e5008d` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, LLVM 18,
`esbmc --z3 main.rs`, 60 s per crate, one crate at a time, crates from
`scripts/vrs/ch17_harnesses.py` (N = 4 and 8). **Z3 only: Bitwuzla could not be
built in this container (the CaDiCaL archive download from `github.com` returns
HTTP 403), so the Bitwuzla column is empty and the PR stays a draft.** Every
result is bounded and monomorphic (`u8`); none solves the challenge.

`ptr::copy` and `ptr::copy_nonoverlapping` of integer pointees are now lowered
in `core` bodies as well (before: only in the crate's `unsafe` code), through
the single `__ESBMC_memcpy`/`__ESBMC_memmove` call of esbmc#12486, after the
non-overlap assert and the first and last element reads. Pointees that are not
integers, and bodies outside `core` (alloc's `Vec` growth copies a symbolic
size from another alignment: `vec_grow_pass` does not terminate if it is
lowered), keep the unmodelled statement.

| Crates (Ch17) | Expected | Before (esbmc#12521) | After (Z3) |
|---|---|---|---|
| `copy_from_slice_{4,8}` | SUCCESSFUL | FAILED (false alarm: `copy_nonoverlapping is not modelled`) | 2 SUCCESSFUL, 0.2 and 0.3 s |
| `copy_from_slice_fail_{4,8}` | FAILED | FAILED, for the wrong reason | 2 FAILED (length mismatch), 0.1 s |
| `copy_within_{4,8}` | SUCCESSFUL | rejected (`unsupported Rust call`, `ptr/mod.rs:642`) | 2 SUCCESSFUL, 0.3 and 1.2 s |
| `copy_within_fail_{4,8}` | FAILED | rejected | 2 FAILED, 0.1 and 0.2 s |
| `rotate_left_*`, `rotate_right_*` (8 incl. `_fail`) | as named | rejected (same call) | no verdict in 60 s: the body reaches `ptr_rotate` with a symbolic `mid` and slice length and the unwinding does not finish |

8 of the 16 crates have the expected verdict (before: 0 with a correct reason);
none gives the opposite verdict and the other 8 have no verdict. The `rotate_*` crates are the next stopping construct: a bound for
`ptr_rotate`'s loops under a symbolic length.

Fixtures: 10 `core_integer_*` (`copy_from_slice`, `rotate_left`, `rotate_right`,
`copy_within`; pass, `_fail`, panic cases): 20 of 20 under the default solver
and `--z3` (both resolved to Z3 here) and the whole `rust-frontend` suite
passes (853 of 853 fixtures; run with `--z3`, 3 jobs, 120 s). Mutation: with
`driver.rs` from master, 9 of the 10 fail (the length-mismatch one panics
before the copy and passes either way). The native oracle agrees on all 10
(inputs replayed; Kani not run). `copy_within_pass` asserts memmove semantics
on overlapping ranges (`[1, 2, 3, 4].copy_within(0..3, 1)` is `[1, 1, 2, 3]`,
not `[1, 1, 1, 1]`), so a forward memcpy would read FAILED.

### Challenge 18 (`slice` iterators): harnesses measured

Measured 2026-12-20 on ESBMC master `7b4fa9868` (no frontend change in this
PR), Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64,
LLVM 22.1.6 bundled, `esbmc main.rs` (Bitwuzla 0.9.0, built here with CaDiCaL
cloned through git into the wrap) and `esbmc main.rs --z3` (Z3), 3 jobs at a
time, 60 s and a 6 GB address-space cap each (the `split*` crates: 120 s with
`--incremental-bmc`). Challenge 18 is open and asks for unbounded proofs for a
generic `T`. `scripts/vrs/ch18_harnesses.py` writes 176 crates, 88 per size: an
array of N nondeterministic `u8` (N in 4 and 8), every slice length 0..=N as a
loop counter (a constant in each iteration, so every loop unrolls), the
iterator under test called through the public API and checked against a
specification in safe Rust; a `_fail` crate states a wrong property. **Every
result is bounded and monomorphic (`u8`), so none solves the challenge.** No
code is copied from core. CBMC and Kani were not run: "expected" is the
specification's verdict. These are not Kani's contracts.

| Result (176 crates) | Bitwuzla | Z3 |
|---|---|---|
| expected verdict | 158 (89.8%) | 152 (86.4%) |
| wrong verdict | 0 | 0 |
| rejected by rustc: unstable feature | 6 | 6 |
| no verdict at the limit | 12 | 18 |

| Group (crates, both sizes) | Expected | Bitwuzla | Z3 | Time (Bitwuzla / Z3) |
|---|---|---|---|---|
| `Iter`: `as_slice` (`make_slice`), `len`, `next`, `next_back`, mixed ends, `size_hint`, `count`, `nth`, `nth_back`, `last`, `fold`, `for_each`, `position`, `rposition` (28) | SUCCESSFUL | 28 | 26 (`iter_mixed_ends`, nondet ends, no verdict in 60 s) | 0.1 to 11.2 s / 0.1 to 1.6 s |
| `IterMut`: `next` (writes), `next_back`, `nth`, `nth_back`, `len`, `as_slice`, `into_slice`, `fold`, `for_each`, `position`, `rposition`, `last` (22) | SUCCESSFUL | 22 | 22 | 0.1 to 0.9 s / 0.1 to 1.2 s |
| `Windows`: `next`, `nth`, `next_back`, `nth_back` for every window size (8) | SUCCESSFUL | 8 | 8 | 0.1 to 1.4 s / 0.2 to 1.5 s |
| `Chunks`, `ChunksMut`, `ChunksExact`, `ChunksExactMut`, `RChunks`, `RChunksMut`, `RChunksExact`, `RChunksExactMut`: `next`, `nth`, `next_back`, `nth_back`, `last`, `remainder`, `into_remainder`, every chunk size (78) | SUCCESSFUL | 78 | 78 | 0.1 to 3.1 s / 0.1 to 4.4 s |
| `Split`, `SplitMut`: `next`, `next_back` over a nondeterministic separator (8) | SUCCESSFUL | 0 | 0 | no verdict in 120 s with `--incremental-bmc` |
| `SplitN`, `RSplitN`, `SplitNMut`, `RSplitNMut` (`splitn(2, ..)`): both pieces and exhaustion (8) | SUCCESSFUL | 4 (N = 4: 21 to 50 s; N = 8 no verdict) | 0 | |
| `_fail` crates: wrong `len`, `next`, `nth`, `position`, `IterMut` write, window size, chunk size, split length (16) | FAILED | 16 (each at its own assertion) | 16 | 0.0 to 0.6 s / 0.1 to 1.1 s |
| `array_windows::<2>().next()` (a probe with no property, 2) | SUCCESSFUL | 2 | 2 | 0.1 s |
| `advance_by`, `advance_back_by` (`iter_advance_by`), `IterMut::as_mut_slice` (`slice_iter_mut_as_mut_slice`) (6) | not an allowed feature | 6 rejected by rustc | 6 | |

Bitwuzla and Z3 never disagree on a verdict; they differ only in which crates
finish inside the limit (`iter_mixed_ends_*` and the four `splitn`/`rsplitn`
crates at N = 4 finish under Bitwuzla only). Plain BMC does not terminate on
`Split::next` called twice: the second call's `position` loop runs over the
rest of the slice, whose length is symbolic after the first split. With
`--incremental-bmc` the `splitn` crates finish and the draining `split` loops
do not. Every `_fail` crate reports FAILED at the assertion it states, not at a
core precondition.

Native check (`oracle/esbmc.rs`, 1500 seeded runs of each of the 176 crates
compiled with the pinned rustc): the 154 expected-SUCCESSFUL crates that
compile never panic, the 16 `_fail` crates panic at the stated assertion, and
the 6 unstable crates do not compile. Kani not run.

**Frontend gaps found.** None. Every function of Part 1 that a stable API
reaches, and the `next`, `nth`, `next_back` and `nth_back` of Part 2's chunk,
window and split iterators, are lowered from core's own MIR, so the
`assert_unsafe_precondition!` checks of `from_raw_parts`, `split_at_unchecked`,
`get_unchecked` and the `NonNull` arithmetic inside run on every path (a
violation would read FAILED). The stopping points are rustc's feature gate for
the unstable functions and symbolic-length loops, which are a resource limit,
not a translation bug.

**Not covered.** `ExactSizeIterator::is_empty` (`exact_size_is_empty`),
`advance_by`, `advance_back_by`, `IterMut::as_mut_slice` and `array_windows`
beyond `next` (unstable); `__iterator_get_unchecked` of `Windows`, `Chunks*`
and `RChunks*` (reached only through `Zip`, see the Ch16 section); `Iter::new`
and `IterMut::new` directly (private); zero-sized `T` (core's `T::IS_ZST`
branches are not lowered for `u8`, so the ZST arms of `next`, `len` and
`nth` are unmeasured); other `T`; any unbounded length; the contracts as such.

**What a submission would need.** Challenge 18 is open and unbounded; its
contracts would live in `core::slice::iter` and run through the ESBMC workflow
on goto-binaries, not through the native frontend, so these are evidence, not a
submission. Nothing was opened on verify-rust-std.

**Next increment by the ranking.** No Ch18 construct is blocked in the
frontend, so the next increments are other challenges by shape: a ZST probe of
`slice::Iter` (`[(); N]`), `get_disjoint_unchecked_mut` and `copy_from_slice`
from the Ch17 table, and a bound for the `Split` drain loops.

### Native frontend: copies of `()` elements (esbmc#12914)

Status: done in this PR (`vrs/fix-12914-unit-copy`, esbmc#12962). Chosen by the
rule that a wrong verdict outranks a missing feature: `append`, `insert`,
`remove` and `swap_remove` are Ch23 (`Vec` part 1) targets, and that challenge
asks for a generic `T`, which includes zero-sized types.

Measured 2026-12-22 on ESBMC master `6ce00a736` plus this PR (version 8.9.0,
Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3).
`scripts/vrs/ch23_harnesses.py` gains 32 crates over `Vec<()>`: 16 functions,
each with a `_fail` twin. The harnesses run alloc's MIR; nothing is copied. The
reference is Kani 0.68.0 (`#[kani::unwind(6)]`), which gives the expected verdict
on 32 of 32.

| Result (32 crates), against Kani | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| same verdict, plain BMC | 15 (46.9%) | 22 (68.8%) | 22 (68.8%) |
| same verdict, only with `--incremental-bmc --max-k-step 8` | 4 (12.5%) | 4 (12.5%) | 4 (12.5%) |
| different verdict | 1 (3.1%, `append`) | 0 | 0 |
| rejected by the frontend | 12 (37.5%) | 6 (18.8%) | 6 (18.8%) |

On master `append_unit_fail` reads FAILED for the wrong reason, the false alarm.
Left (2 crates each): `extend_from_within` and `into_iter` stop at a raw pointer
cast of a type that holds a `()`, `split_off` at its `assert_failed` helper
(`vec/mod.rs:3093`), as for `u8`.

`push`, `pop`, `append`, `truncate`, `clear`, `insert`, `remove`, `swap_remove`,
`deref` and `leak` are proved for `Vec<()>` of **every** length: no element
occupies memory, so there is no loop and no bound. `extend_trusted`, `retain_mut`
and `dedup_by` are bounded to 3 elements. This is one `T`; the challenge requires a
generic one, so nothing here solves it.

**What this PR changes.** A copy (`ptr::copy`, `ptr::copy_nonoverlapping`, their
method forms and the MIR intrinsic) of elements of size 0 and alignment 1 gets
the count 0. An access of size zero is valid at every address (`core::ptr`,
"Safety"), but the frontend gives `()` one byte. Alignment is required even for
size zero, so an element of a larger alignment keeps its count and its checks.
Copies of such elements in core and alloc bodies are now lowered, not rejected.

**Found on the way, not fixed (esbmc#12964).** `append` of a zero-sized type of
alignment above 1 is a false alarm on master and here: the vector's dangling
pointer is not aligned, so core's precondition fails. Kani accepts the program.

Fixtures (9): `vec_unit_append_{pass,fail}`, `vec_unit_shift_{pass,fail}`,
`vec_unit_shift_drop_{pass,fail}` (elements with a destructor),
`unsafe_unit_copy_{pass,end_fail,misaligned_fail}`. Mutation, both solvers: with
master's driver the first seven fail; without the alignment condition
`unsafe_unit_copy_misaligned_fail` reads SUCCESSFUL; with "holds a `()`" in place
of "has size 0" `unsafe_unit_copy_end_fail` reads SUCCESSFUL. All 1267
`rust-frontend` fixtures pass under Bitwuzla and under `--z3` (120 s, `CORE` and
`THOROUGH`).
The native oracle agrees with seven. Natively and in Kani the other two fail too,
with another message: core's precondition, or Kani's `memcpy source region
readable` and `` `src` must be properly aligned ``. Kani gives the expected verdict
on all nine. No C++ changed, so there are no C++ lines to cover.

**What a submission would need.** As for Challenge 23 above.

Next: the false alarm esbmc#12964, then by the ranking `split_off` (6 crates with
the `u8` and `u32` ones), `Vec::from_raw_parts` with its allocation contract
asserted, and `drain`.

### PRs

| PR | Branch | Status |
|---|---|---|
| esbmc#14461 | `vrs/fix-14439-box-clone-one` | this PR (fixes esbmc#14439): `Box::clone`, `Rc::make_mut` and `Arc::make_mut` of `Copy` types that are not integers; Ch29 has the expected verdict on 289 of 290 crates under Bitwuzla and Z3 (277 on master, 12 wrong). 10 fixtures |
| esbmc#13483 | `vrs/fix-13446-dangling-box` | this PR (fixes esbmc#13446): a read of a dangling or misaligned `Box` fails; 24 of 28 new crates with the expected verdict under both solvers (12 on master, which proves 12 wrongly). 16 fixtures |
| esbmc#13342 | `vrs/fix-13310-stale-pointer-havoc` | this PR (fixes esbmc#13310, esbmc#13349): the loop-invariant havoc follows the pointers a loop assigns, and `--llm-invariants` reports the violations its own check finds; `for` over an integer range proved for any length with a stand-in model. 16 fixtures in `loop-invariants` and `llm` |
| esbmc#12805 | `vrs/fix-12794-pointer-newtype-read` | merged 2026-12-24 (fixes esbmc#12794): a pointer read or written through a one-field struct keeps its target; solver, dereference and MPOR changes in shared code; 14 fixtures |
| esbmc#13161 | `vrs/fix-13054-element-copies` | this PR (fixes esbmc#13054): `slice::swap`, `Vec::insert`, `remove` and `swap_remove` of elements that are not integers; the 24 rejected crates of `niche_element_harnesses.py` give the expected verdict under Bitwuzla and Z3, and 4 of the 6 rejected `aligned` ones of Ch23. 14 fixtures |
| esbmc#13095 | `vrs/ch10-string-insert-remove` | this PR: `String::insert`, `insert_str`, `remove` and `remove_matches` lowered; Ch10 (`String`) measured with the native frontend (60 crates, bounded; 4 to 12 with the expected verdict under Bitwuzla and Z3, none wrong), `scripts/vrs/ch10_harnesses.py`. 10 fixtures |
| esbmc#13028 | `vrs/fix-12851-niche-tags` | this PR (part of esbmc#12851): enums with a niche tag laid out as rustc does; `scripts/vrs/niche_element_harnesses.py` (88 crates, bounded): 32 wrong verdicts on master, 0 with it, 24 rejected. 17 fixtures |
| esbmc#13029 | `vrs/fix-12964-repr-align` | this PR (fixes esbmc#12964): objects, allocations and dangling pointers are aligned as rustc aligns them; 32 crates over a zero-sized type of alignment 4 added to Ch23 (18 with Kani's verdict before, 19 after under both solvers; 2 false alarms before, none after). 9 fixtures |
| esbmc#12946 | `vrs/fix-12851-rust-layout` | merged 2026-12-23 (part of esbmc#12851): structs and enums with a tag of their own laid out at rustc's offsets, raw pointer casts of the other types rejected; 26 `layout_*` and `unsupported_layout_*` fixtures |
| esbmc#12962 | `vrs/fix-12914-unit-copy` | this PR (fixes esbmc#12914): copies of zero-sized elements copy no bytes, `Vec<()>::append`, `insert`, `remove` and `swap_remove`; 32 `Vec<()>` crates added to Ch23 (26 with Kani's verdict under both solvers, 19 before; 6 rejected; none wrong) |
| esbmc#12807 | `vrs/fix-12779-vec-spare-capacity` | this PR (fixes esbmc#12779): `Vec::spare_capacity_mut`, `extend_from_within`, `retain_mut`, `retain`, `dedup_by` and `dedup` lowered; Ch23 (`Vec` part 1) measured with the native frontend (112 crates, bounded; 72 to 88 with the expected verdict under Bitwuzla and Z3, none wrong, 24 rejected), `scripts/vrs/ch23_harnesses.py`. 14 fixtures |
| esbmc#12632 | `vrs/ch22-str-iter-harnesses` | this PR (fixes esbmc#12635): Ch22 (`str` iterators) measured with the native frontend (56 crates, bounded; 26 to 45 with the expected verdict under Bitwuzla, 15 under Z3, none wrong), `scripts/vrs/ch22_harnesses.py`; `*mut [u8]` to `*mut str` casts and closure constants of closures lowered (`str[a..b]`, `str::from_utf8_mut`, `char::encode_utf8`, `split` and `match_indices` with a `char` pattern, `Chars::nth`). 12 fixtures replace 2 `unsupported_*` ones: 955 of 955 `rust-frontend` fixtures under Bitwuzla, 954 of 955 under `--z3` |
| esbmc#12608 | `vrs/cstr-from-bytes-with-nul-unchecked` | this PR: `CStr::from_bytes_with_nul_unchecked` in the crate's unsafe code with its safety contract (nonempty, last byte nul, no other nul) asserted at the call site; 4 `unsafe_cstr_unchecked_*` fixtures; Ch13 38 to 40 of 46 crates with the expected verdict |
| esbmc#12579 | `vrs/ch8-smallsort-harnesses` | this PR: Ch8 (SmallSort) measured with the native frontend (47 crates, bounded, `u8`/`u32`; 45 of 47 with the expected verdict under Bitwuzla, 42 of 47 under Z3, none wrong, none rejected), `scripts/vrs/ch8_harnesses.py`. No frontend change, no fixture |
| esbmc#12572 | `vrs/unsafe-get-disjoint-unchecked-mut` | this PR (draft until Bitwuzla is run): `<[T]>::get_disjoint_unchecked_mut` of `usize` indices in the crate's unsafe code, with an assertion that the indices are pairwise distinct (Ch17); 6 fixtures, 885 of 885 `rust-frontend` fixtures under Z3 |
| esbmc#12565 | `vrs/ch18-slice-iter-harnesses` | this PR: Ch18 (slice iterators) measured with the native frontend (176 crates; 158 with the expected verdict under Bitwuzla, 152 under Z3; none wrong; all bounded), `scripts/vrs/ch18_harnesses.py`. No frontend change, no fixture |
| esbmc#12550 | `vrs/unsafe-align-to` | this PR (draft until Bitwuzla is run): `<[T]>::align_to` and `align_to_mut` between integer types in the crate's unsafe code (Ch17); 5 fixtures, 874 of 874 `rust-frontend` fixtures under Z3 |
| esbmc#12521 | `vrs/fix-12521-core-integer-copy` | this PR (fixes esbmc#12521): core's own `ptr::copy` and `copy_nonoverlapping` of integer pointees lowered through `__ESBMC_memmove`/`__ESBMC_memcpy` (Ch17 `copy_from_slice`, `rotate_left`, `rotate_right`, `copy_within`) |
| esbmc#12524 | `vrs/ch16-iter-harnesses` | this PR: Ch16 (iterator adapters) measured with the native frontend (80 crates; 66 with the expected verdict under Bitwuzla, 59 under Z3 with plain BMC; 71 and 61 with `--incremental-bmc`; none wrong; all bounded), `scripts/vrs/ch16_harnesses.py`. No frontend change, no fixture |
| esbmc#12501 | `vrs/fix-12500-rust-block-order` | draft (this PR, fixes esbmc#12500): reverse post-order block emission for functions with a loop, and `symex_realloc` copying integers of the same width and the other signedness; Ch1 (core transmuting methods) measured with the native frontend (76 crates, 37 with the expected verdict under Bitwuzla and Z3, none wrong, 39 rejected), `scripts/vrs/ch1_harnesses.py`. Blocked on the Z3 slowdown of five `Vec`/`String` fixtures (see the Ch1 section) |
| esbmc#12486 | `vrs/copy-memcpy-intrinsic` | this PR: `ptr::copy` and `ptr::copy_nonoverlapping` of integer pointees lowered to `__ESBMC_memmove`/`__ESBMC_memcpy` after first and last element checks, so a symbolic count needs no unwinding; 7 fixtures. Ch2 `copy_*` crates unchanged (symbolic offsets) |
| esbmc#12482 | `vrs/ch13-cstr-slice-newtype` | this PR: `&CStr` and single-field slice newtypes lowered, Ch13 measured (38 of 46 crates with the expected verdict under Bitwuzla and Z3, none wrong, all bounded), `scripts/vrs/ch13_harnesses.py`. 14 fixtures |
| esbmc#12477 | `vrs/ch7-atomic-int128` | this PR: Ch7 (atomic types) measured with the native frontend (268 crates; 268 with the expected verdict under Bitwuzla and Z3, none wrong, none rejected), `scripts/vrs/ch7_harnesses.py`. No frontend change, no fixture; `AtomicU128`/`AtomicI128` do not exist on the x86_64 Linux target |
| esbmc#12471 | `vrs/ch11-numeric-harnesses` | this PR: Ch11 (`core::num` unsafe integer methods) measured with the native frontend (138 crates; 134 of 138 with the expected verdict under Bitwuzla, 137 of 138 under Z3, none wrong), `scripts/vrs/ch11_harnesses.py`; `unchecked_neg` admitted and `widening_mul`/`carrying_mul` lowered through core's `carrying_mul_add` fallback body. 6 fixtures |
| esbmc#12462 | `vrs/float-128bit-cast` | this PR: `as` between `f32`/`f64` and `i128`/`u128`, and `to_int_unchecked` to a 128-bit target, no longer rejected (Ch14: 318 to 337 of 337 crates with the expected verdict under Bitwuzla and Z3). 19 fixtures replace 2 `unsupported_*` ones: 781 of 781 `rust-frontend` fixtures pass under both solvers |
| esbmc#12452 | `vrs/float-to-int-unchecked` | this PR: `f32`/`f64::to_int_unchecked` and the `float_to_int_unchecked` intrinsic in the crate's unsafe code (targets up to 64 bits), with NaN, infinity and an unrepresentable truncation asserted. 12 `unsafe_float_to_int_*` fixtures and `unsupported_float_to_int_unchecked_u128`: 756 of 756 `rust-frontend` fixtures pass under Bitwuzla 0.9.0; under `--z3` 755 of 756 within the 45 s fixture budget (`string_from_pass`, unrelated to this change, takes 75 s under Z3 on this 4-core container, verdict SUCCESSFUL). Miri confirms the 8 `_fail` fixtures as UB; the native oracle and Kani 0.68.0 agree on the 4 pass fixtures and Kani fails the 8 `_fail` fixtures at its own check (messages differ). Mutations: assertion dropped flips 8, closed lower bound flips 4, `<=` upper bound flips 1, admission removed flips all 12. Ch14 re-measured below: 318 of 337 crates. Coverage unmeasured |
| esbmc#12444 | `vrs/ch14-convert-num-harnesses` | this PR: Ch14 (`core::convert::num`) measured with the native frontend (337 crates; 218 with the expected verdict under Z3, 119 `to_int_unchecked` crates rejected, none wrong; Bitwuzla not built), `scripts/vrs/ch14_harnesses.py`. No frontend change, no fixture |
| esbmc#12441 | `vrs/ch9-duration-harnesses` | this PR: Ch9 (`core::time::Duration`) measured with the native frontend (31 crates; 18 with the expected verdict under Bitwuzla, 15 under Z3, 13 time out under Bitwuzla and 16 under Z3, none rejected or wrong), `scripts/vrs/ch9_harnesses.py`. No frontend change, no fixture |
| esbmc#12425 | `vrs/fix-12380-constant-overflow-fold` | this PR (fixes esbmc#12380): `overflow2t::do_simplify` folds an add, subtract or multiply of two constants of the operand's type to the exact range test, so a loop that exits on `overflowing_mul` of constants (core's `mod_inv`, reached by `align_offset` with a nondeterministic alignment) terminates (before: no verdict in 30 s, after: SUCCESSFUL in under 1 s, both solvers). 3 fixtures `overflow_const_{loop_pass,flags_pass,flag_fail}` and 2 unit tests: 714 of 714 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `2f5ace934b`+, LLVM 18); unit tests 975 of 975; native oracle agrees on all 3; Kani not run (github.com refused). Mutation (flag inverted) flips `flags_pass` and `flag_fail` under both solvers; `loop_pass` is pinned by the pre-fix hang. Shared code (`src/util/expr`), `needs-svcomp-run`. The `esbmc` regression label did not fit the 10-minute cap; the 910 tests matching overflow, simplif, mul, arith and bounds pass except `overflow_10_fir` and `overflow_16_fir_new`, which need `--boolector` (not built here). Coverage unmeasured |
| esbmc#12408 | `vrs/ch6-remeasure-dangling` | this PR: Ch6 re-measured on ESBMC master `6fe266acc9` (177 to 180 of 198 crates with the expected verdict, Bitwuzla and Z3 identical); the `dangling` harness asserts the contract (`!is_null`, `is_aligned`) instead of the implementation detail `addr == align_of`; the three wrong verdicts were a harness error, not a frontend bug. No frontend change, no fixture |
| esbmc#12377 | `vrs/ptr-align-offset` | this PR: `align_offset` on raw pointers and `NonNull` (core's body; the `exact_div`, `unchecked_div`, `unchecked_rem` intrinsics and `BinOp::ShlUnchecked`/`ShrUnchecked` lowered with their preconditions asserted), `unchecked_shl`/`unchecked_shr` admitted in the crate. 8 fixtures (`unsafe_align_offset_*`, `unsafe_unchecked_sh*`): 684 of 684 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `fc1ed5ee8f`+, Z3 4.8.12); unit tests 973 of 973. Native oracle agrees on 7 of 8 (the eighth, `unsafe_align_offset_not_pow2_fail`, agrees on the panic and message; natively the location is core's `const_ptr.rs:1299`, ESBMC reports the call site); Kani not run (github.com is refused here, so `cargo kani setup` cannot download). Mutations: unchecked_rem as div flips 1, shifts swapped flips 1, `exact_div` as rem flips 2. The preconditions of the new intrinsics are not reachable from user code (core checks first), so no fixture pins them. esbmc#12380 filed: a loop on the overflow flag of a constant multiplication never terminates (core's `mod_inv`), which blocks `align_offset` with a nondeterministic alignment |
| esbmc#12374 | `vrs/unsafe-drop-in-place` | this PR: `ptr::drop_in_place` and `NonNull::drop_in_place` in the crate's unsafe code, thin sized pointees: the pointee is read and written back through checked dereferences (null, dangling, bounds, alignment), then the drop glue shim runs. 7 `unsafe_drop_in_place_*` fixtures: 683 of 683 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `6fe266acc`+, LLVM 22 clang from the dependency download). Miri confirms the 4 UB `_fail` fixtures and the pass fixture as clean; the native oracle agrees on the pass and glue fixtures and cannot replay UB; Kani 0.68.0 agrees on all 6 (messages differ). Mutations: validity statements dropped flips 4, glue call dropped flips 2, admission removed flips 6. Coverage unmeasured |
| esbmc#12369 | `vrs/fix-12368-core-unaligned` | this PR (fixes esbmc#12368): `NonNull::read_unaligned` and `NonNull::write_unaligned` of an integer called from the crate's unsafe code use the byte-wise lowering of the raw-pointer forms (before: `write_unaligned` reported `copy_nonoverlapping is not modelled`, `read_unaligned` was rejected). 6 `unsafe_nonnull_*unaligned*` fixtures: 644 of 644 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `189d366f7`+); unit tests 973 of 973. Miri confirms the 4 UB `_fail` fixtures and the pass fixture; Kani 0.68.0 agrees on all 6 (messages differ; run with `use std::`). Mutation (lowering limited to raw pointers) flips 5 of 6; the sixth's pattern was then tightened. Ch6 crates affected: `read_unaligned` 6 rejected and `write_unaligned` pass 3 wrong, not re-run in full |
| esbmc#12360 | `vrs/nonzero-new-ptr-transmute` | this PR: transmute of a thin raw pointer to `Option<NonZero<usize>>` (`NonNull::addr`, `with_addr`, `map_addr`; the 9 Ch6 crates that stopped at `NonZero::new`, `nonzero.rs:407`). 5 fixtures (`nonzero_ptr_addr_{pass,fail,distinct_fail}`, `nonzero_ptr_with_addr_{pass,fail}`): 643 of 643 `rust-frontend` fixtures and 973 of 973 unit tests pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `189d366f7`+). Native oracle agrees on all five; Kani 0.68.0 agrees on four and fails `nonzero_ptr_with_addr_pass` (CBMC's object-and-offset pointer model; see COVERAGE.md). Mutation (cast dropped, so the address is nondeterministic) flips `nonzero_ptr_addr_pass` to FAILED under both solvers. Coverage unmeasured |
| esbmc#12331 | `vrs/unsafe-ptr-swap-replace-volatile` | this PR: `ptr::swap`, `<*mut T>::swap`, `NonNull::swap`, `ptr::replace`, `read_volatile`, `write_volatile`, `offset_from_unsigned` in the crate's unsafe code (a Ch6 follow-up). 17 `unsafe_ptr_swap_*`, `unsafe_nonnull_swap_*`, `unsafe_ptr_replace_*`, `unsafe_volatile_*`, `unsafe_offset_from_unsigned_*` fixtures; the `unsupported_ptr_swap` rejection fixture is replaced by `unsupported_ptr_swap_nonoverlapping`. 612 of 612 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `bb6a992b1`+). Miri confirms the 7 UB `_fail` fixtures and the 5 pass fixtures as clean; the native oracle agrees on every value fixture; Kani 0.68.0 gives the same verdict on all 17 (messages differ). Mutations: swap's second write dropped fails 2, volatile store dropped fails 1, admission removed fails 15 of 15 |
| esbmc#12333 | `vrs/null-pointer-constant` | this PR: the null pointer constant of thin raw pointers (`ptr::null`, `null_mut`, `0 as *const T`) lowered to `NULL`, and the same-object guard of a raw pointer comparison accepts a null operand (a valid pointer compared with null is defined). 12 `null_ptr_*` fixtures: 613 of 613 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `80a48d42b`+); unit tests 973 of 973. Miri confirms the 4 UB `_fail` fixtures that do not panic natively and the pass fixture as clean; Kani 0.68.0 fails each `_fail` fixture at its own check except `null_ptr_new_unchecked_fail` (Kani SUCCESSFUL: it does not check core's precondition). Mutations: a non-null "null" flips 5 fixtures, no null tolerance in the comparison flips 1. Ch6 re-measured below |
| esbmc#12328 | `vrs/fix-12313-nonnull-dangling` | this PR (fixes esbmc#12313): `NonNull::dangling()` and `Layout::dangling_ptr` point at an empty array for a non-zero-sized pointee, so a read, write or `as_ref` through it fails with `array bounds violated` (before: SUCCESSFUL, a false proof). 4 `unsafe_nonnull_dangling_*` fixtures: 595 of 595 `rust-frontend` fixtures pass under Bitwuzla 0.9.0 and `--z3` (Linux x86_64, ESBMC master `97a531939b`+); unit tests 973 of 973. Miri confirms the 3 `_fail` fixtures as UB and the pass fixture as clean; Kani 0.68.0 agrees on the pass fixture and fails the 3 `_fail` fixtures at its own check (messages differ). Mutation (always the pointee's type) flips the 3 `_fail` fixtures to SUCCESSFUL |
| esbmc#12310 | `vrs/ch6-nonnull-harnesses` | this PR: Ch6 measurement (198 crates; 69 to 108 with the expected verdict), `ptr as usize`, `copy_to`/`copy_from` and the `_nonoverlapping` forms, 9 fixtures; esbmc#12313 filed (`NonNull::dangling()` is a valid object) |
| esbmc#12279 | `vrs/unsafe-read-unaligned` | this PR: `ptr::read_unaligned`/`write_unaligned` on integer pointees in the crate's unsafe code (byte-wise, bounds and dangling checked by symex; Ch2, Ch3, Ch13 use them), 5 `unsafe_*unaligned*` fixtures. 528 of 528 `rust-frontend` fixtures and 964 of 964 unit tests pass under Z3 (Linux x86_64; the default solver resolved to Z3 because Bitwuzla is not built here: CaDiCaL download from github.com returns HTTP 403). Miri agrees on all 5; the native oracle agrees on the two value fixtures and cannot replay the UB ones (as for `unsafe_write_bytes_*`). Mutations: reversed byte order fails 2, reading one byte fails 2. |
| esbmc#12244 | `vrs/unsafe-write-bytes` | this PR: `ptr::write_bytes` called from the crate's unsafe code, and the intrinsic for integer pointees of 8 to 128 bits (before, only 8-bit ones; Ch2, Ch3, Ch13 use it). 6 `unsafe_write_bytes_*` fixtures; `rust-frontend` suite 479 of 479 and unit tests 964 of 964 under Z3 (Bitwuzla not built: CaDiCaL download from github.com returns HTTP 403). Mutation (byte not repeated) fails 3 fixtures. Kani 0.68.0 agrees except on a symbolic count (its symbolic-size memset model: concrete counts agree). No challenge harness re-measured: feature increment |
| esbmc#12238 | `vrs/ptr-copy` | this PR: `ptr::copy` (memmove, overlap allowed) called from the crate's unsafe code, lowered at the call site: a backward element loop when the ranges share an object and the destination is above the source, else forward; each element is a `dereference2t`, so symex checks null, dangling, bounds and alignment. 9 `unsafe_copy_*` fixtures, all pass under Z3 (Bitwuzla not built: CaDiCaL download from github.com returns HTTP 403; the `rust-frontend` suite is 471 of 471 under Z3 with them). Native oracle agrees on `unsafe_copy_pass` (10067 runs) and the two direction fixtures; the other `_fail` fixtures are UB natively (no panic except align). Kani 0.68.0 agrees on the concrete-count overlap block of `unsafe_copy_pass` and on the two direction fixtures, and fails each other `_fail` fixture at its own precondition check (verdict agrees, message differs). Kani reports FAILED on the symbolic-count block (counterexample n=1, value 2^31): that holds natively and under ESBMC, and Kani fails the same way for `copy_nonoverlapping`, so it is Kani's symbolic-size memmove model, not the fixture. No Ch2/3/13 harness was re-measured: this is a feature increment |
| esbmc#12226 | `vrs/copy-nonoverlapping` | this PR: `ptr::copy_nonoverlapping` called from the crate's unsafe code, lowered at the call site with a non-overlap assert and a per-element copy through `dereference2t` (null, dangling, bounds and alignment come from symex). core's own copy statement stays unmodelled (lowering it made `vec_grow_pass` time out). 7 `unsafe_copy_nonoverlapping_*` fixtures (Z3 only: CaDiCaL download from github.com returns HTTP 403, so Bitwuzla could not be built). Miri confirms the 6 `_fail` fixtures as UB. Finding: struct padding is missing (esbmc#12227) |
| esbmc#12177 | `vrs/core-int-log-panic` | merged 2026-12-15: `NonZero::new`, `ctlz`/`ctlz_nonzero`, the `ilog` panic function, `step_by` over ranges |
| esbmc#12181 | `vrs/rust-int128` | merged 2026-12-16, Z3 only (Bitwuzla gate unmet): 128-bit integers, `u128_impl` harness (13 more Ch30 harnesses) |
| esbmc#12184 | `vrs/int128` | merged 2026-12-16: the `int_log10` wrappers, `unsafe` admission (`new_unchecked`, `assert_unchecked`) |
| esbmc#12202 | `vrs/unsafe-raw-deref` | in progress (this PR): raw pointer dereference in the crate (read, write, field); null and alignment asserts from rustc, validity and bounds from ESBMC, `StorageDead` lowered so a pointer to a dead local is dangling. Z3 only (Bitwuzla not buildable in this container) |
| esbmc#12208 | `vrs/ch12-nonzero-harnesses` | draft: Ch12 measurement, `bswap`/`bitreverse`/`rotate_*` intrinsics, `nonzero_bitwise`/`nonzero_ops`, `unchecked_*` in unsafe crate code |
| esbmc#12214 | `vrs/unsafe-ptr-offset-read-write` | in progress (this PR): in-bounds `ptr::add`/`sub`/`offset` and `ptr::read`/`write` in the crate; start and result must lie in one allocation or one past its end, asserted for every caller (core's bodies too). Z3 only (Bitwuzla not buildable in this container: CaDiCaL download returns HTTP 403) |
| esbmc#12231 | `vrs/nonzero-transmute-option` | draft: transmute of `NonZero<T>` to `Option<NonZero<T>>` (core's inlined `new_unchecked` in `NonZero::to_le`/`from_le`); the 24 Ch12 `to_le`/`from_le` harnesses stopped there and now give SUCCESSFUL under Z3 (Bitwuzla not built: CaDiCaL download refused). Ch12 total with it: 480 of 545 (88.1%) have the expected verdict; none the opposite |
| esbmc#12250 | `vrs/switch-128bit` | this PR: `match` on `u128`/`i128` values above 64 bits (`SwitchInt` targets carry a high word). `checked_abs_i128`, `checked_neg_i128`, `overflowing_neg_i128` (Ch12) stopped at `unsupported Rust switch on a value of more than 64 bits` and now give SUCCESSFUL under Bitwuzla and Z3 (0.1 s; Linux x86_64, Bitwuzla 0.9.0 built from source with CaDiCaL fetched through git, `esbmc main.rs [--z3]`, ESBMC master `f69f410fb` plus this PR). Ch12 total with this PR and esbmc#12231: 483 of 545 (88.6%) by the arithmetic of the table above (not re-run in full); none opposite. 4 `switch_{u128,i128}_{pass,fail}` fixtures: 482 of 482 `rust-frontend` fixtures pass under both solvers; oracle and Kani 0.68.0 agree on all four |
| esbmc#12255 | `vrs/unsafe-byte-offset` | this PR: `byte_add`, `byte_sub`, `byte_offset`, `byte_offset_from` in the crate (core's bodies; `ptr::metadata` and `aggregate_raw_ptr` of a thin pointer lowered), 6 `unsafe_byte_*` fixtures (esbmc#12258 filed for the zero-sized case). Both solvers (Linux x86_64, Bitwuzla 0.9.0 and Z3 4.13.3): `rust-frontend` suite passes in full. Miri confirms the `_fail` fixtures as UB and the pass fixture as clean; Kani 0.68.0 agrees on every verdict (messages differ). Ch3 measurement above: 214 of 214 crates as expected |
| esbmc#12254 | `vrs/unsafe-get-unchecked` | this PR: `get_unchecked`/`get_unchecked_mut` (usize and `Range` index) in the crate's unsafe code, admitted by name; core's index/range precondition is asserted for every caller. 4 `unsafe_get_unchecked_*` fixtures: 501 of 501 `rust-frontend` fixtures pass under Bitwuzla and `--z3` (Linux x86_64, ESBMC master `f69f410fb`+); native oracle agrees on all 4; Kani 0.68.0 agrees on the pass fixture and fails the 3 `_fail` fixtures at its own check. Admission removed: all 4 fixtures fail. No Ch2/3/13 harness re-measured: a feature increment |
| esbmc#12288 | `vrs/fix-12288-ref-raw-pointer-validity` | this PR: a reference taken through a raw pointer (`&*p`, `&mut *p`, `&(*p).f`) in a crate with `unsafe` code, in the crate or in core, reads the place first so symex checks null, dangling, bounds and alignment at the borrow (before: `&*p` of a dangling `p` read SUCCESSFUL, esbmc#12288); `NonNull::as_ref` and `as_mut` of a sized pointee admitted (Ch6). 8 `unsafe_ref_*` and `unsafe_nonnull_*` fixtures: 531 of 531 `rust-frontend` fixtures pass under Bitwuzla and `--z3` (Linux x86_64, ESBMC master `92d1ce2cc`+, Bitwuzla 0.9.0 with CaDiCaL fetched through git); unit tests 972 of 972. Miri confirms the 7 `_fail` fixtures as UB and the pass fixture as clean; Kani 0.68.0 agrees on the pass fixture and fails 6 of the 7 `_fail` fixtures at their own check (messages differ); on `unsafe_ref_field_bounds_fail` Kani reports SUCCESSFUL, Miri reports UB. Mutation: the check disabled flips 5 fixtures, the admission removed flips 3. A feature increment: no challenge harness re-measured |
| esbmc#12273 | `vrs/mem-intrinsics-size-of-val-swap` | this PR: `size_of_val`, `align_of_val` and `typed_swap_nonoverlapping` (`mem::swap`), 10 fixtures; `rust-frontend` suite 528 of 528 under Bitwuzla and Z3 (Linux x86_64, Bitwuzla 0.9.0 and Z3 built here). Ch2 measurement above: 22 of 36 crates that need it go from rejected to the expected verdict |
| esbmc#12520 | `vrs/slice-unchecked-split-chunks` | this PR: `split_at_unchecked`, `split_at_mut_unchecked`, `as_chunks_unchecked`, `as_chunks_unchecked_mut` in the crate's unsafe code, 8 fixtures; Ch17 first probe, 44 of 61 crates per size with the expected verdict (37 before) |
| esbmc#12534 | `vrs/fn-pointer-constants` | this PR: `fn` pointer constants (`GlobalAlloc::Function` in `materialize`); 5 fixtures, 847 of 847 `rust-frontend` fixtures under Bitwuzla and `--z3`; Ch16 `next_chunk_probe` re-probed (stops earlier, at a `MaybeUninit<&u8>` constant) |
| esbmc#12542 | `vrs/select-unpredictable` | this PR: `hint::select_unpredictable` and its intrinsic for scalars and thin pointers (`binary_search`, `binary_search_by`, `partition_point`); 6 fixtures, 869 of 869 `rust-frontend` fixtures under `--z3` (Bitwuzla not built); Ch17 `binary_search_by` 4 of 4 crates with the expected verdict (bounded, `--incremental-bmc`) |

### Challenge 17: `select_unpredictable` (esbmc#12542)

Measured 2026-12-19 on ESBMC master `1afef2a0d` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, LLVM 18,
Z3 only: Bitwuzla could not be built here (the CaDiCaL archive from
`github.com` returns HTTP 403), so the PR stays a draft. The 4
`binary_search_by` crates of `scripts/vrs/ch17_harnesses.py` (N = 4 and 8,
two each), 120 s per crate. CBMC was not run; "expected" is the challenge
text's verdict.

| Crates | Before | `esbmc --z3` | `esbmc --z3 --incremental-bmc` |
|---|---|---|---|
| `binary_search_by_{4,8}` (expected SUCCESSFUL) | rejected: `unsupported Rust call` at `hint.rs:862` | no verdict in 120 s | 2 SUCCESSFUL, 0 to 2 s |
| `binary_search_by_fail_{4,8}` (expected FAILED) | rejected, same | no verdict in 120 s | 2 FAILED, 0 to 1 s |

4 of 4 crates have the expected verdict with `--incremental-bmc` (before: 0 of 4),
none the opposite one. Plain BMC does not finish: the loop of core's
`binary_search_by` runs while `size > 1` with a symbolic slice length, so symex
sees no bound (the same limit as `rotate_*`). The results are bounded: slices
of at most N bytes, `u8` elements.

**What this PR changes in the frontend.** `hint::select_unpredictable` and the
intrinsic of that name are lowered as `if2t(condition, true_val, false_val)`
when the value is a scalar or a thin raw pointer. Core's own body is not used:
it moves both values into `MaybeUninit`, selects pointers and calls
`drop_in_place` on the unselected one, which has no effect for a type without
drop glue. Other types stay rejected (`unsupported_select_unpredictable_tuple`).
GOTO excerpt (`binary_search_pass`): `ASSIGN _16=_17 ? base : self;`.
Mutation: with `driver.rs` from master the 5 verdict fixtures fail; swapping
the two arms of the select fails 3 of the 4 pass fixtures. The native oracle
agrees on the 5 verdict fixtures (10,000 or more replayed inputs, or all of them
for 8-bit ones); Kani not run. Unit tests 969 of 969.

**Next increment by the ranking.** A bound for loops under a symbolic length
(`binary_search_by`, `ptr_rotate`, `reverse`), then `align_to`.

### Challenge 17: `align_to`, `align_to_mut` and `reverse` (esbmc#12550)

Measured 2026-12-19 on ESBMC master `8790a0daa9` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, LLVM 18,
`esbmc --z3 main.rs`, 60 s per crate, crates from
`scripts/vrs/ch17_harnesses.py` (N = 4 and 8). **Z3 only: Bitwuzla could not be
built here (the CaDiCaL archive from `github.com` returns HTTP 403), so the PR
stays a draft.** CBMC was not run; "expected" is the challenge text's verdict.
All results are bounded (slices of at most N bytes, `u8` to `u16`) and none
solves the challenge.

| Crates | Before | After |
|---|---|---|
| `align_to_{4,8}`, `align_to_mut_{4,8}` (expected SUCCESSFUL) | rejected: `unsupported Rust unsafe call` | 4 SUCCESSFUL, 0.7 to 0.9 s |
| `reverse_{4,8}` (SUCCESSFUL), `reverse_fail_{4,8}` (FAILED), `--incremental-bmc` | plain BMC: no verdict (symbolic-length swap loop) | 4 of 4 as expected, 0.2 to 0.6 s (forward condition at k = 5 for N = 4) |

Ch17 first-probe crates with the expected verdict per size: 44 of 61 before,
46 of 61 after (`align_to`, `align_to_mut`); `reverse` gives its verdict with
`--incremental-bmc`, which was not counted before.

**What this PR changes in the frontend.** `align_to` and `align_to_mut` are
admitted in the crate's `unsafe` code when every type argument is an integer
type. Their contract is that the transmute of the aligned middle is valid, which
holds for any bit pattern between integers and is not modelled for other types
(`unsupported_align_to_bool` stays rejected). Core's body runs: `align_offset`,
`split_at(_mut)_unchecked` and `from_raw_parts(_mut)` each keep their
`assert_unsafe_precondition!`; GOTO excerpt (`unsafe_align_to_mut_pass`):
`offset=rust::std::ptr::align_offset::<u8>(ptr, 4)` followed by
`rust::std::slice::from_raw_parts_mut::precondition_check(_30, 4, 4, len)`.
5 fixtures (2 pass, 2 `_fail`, 1 rejection). Mutations: with `driver.rs` from
master the 4 verdict fixtures are rejected; dropping the integer restriction
makes `unsupported_align_to_bool` SUCCESSFUL. The native oracle agrees on the 4
verdict fixtures (10,000 or more replayed inputs). Kani not run. `rust-frontend`
suite 874 of 874 under Z3 (Bitwuzla not built); unit tests 969 of 969;
`rustfmt` clean; no C++ changed, so coverage and `clang-format` do not apply.

**Next increment by the ranking.** `get_disjoint_unchecked_mut` (needs its own
disjointness assertion, as core's body has none), `copy_from_slice` and the
unsupported core calls of the Ch17 table (8 crates per size), then another
challenge by shape.

### Challenge 8 (SmallSort): harnesses measured

Measured 2026-12-20 on ESBMC master `7b4fa9868` (version 8.9.0), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, LLVM 18,
Bitwuzla 0.9.0 (built here: CaDiCaL and symfpu cloned through git into the
wrap) and Z3 4.8.12, `esbmc main.rs` and `esbmc --z3 main.rs`, one 6 GB
address-space cap per crate, 60 to 280 s each (stated per row). Challenge 8
(open, #56) asks for memory safety of `smallsort.rs` and sorting contracts for
arbitrary `T` and length. Chosen by shape: the functions are integer-and-pointer
code with no `Vec`, `String` or `alloc`, and every construct they use was
already lowered. `scripts/vrs/ch8_harnesses.py <smallsort.rs> <dir>` writes 47
crates. CBMC and Kani were not run: "expected" is the challenge text's verdict.
**Every result is bounded (arrays of at most 9 elements, slice length 0..=N for
N in 4 and 8) and monomorphic (`u8`, `u32`); none solves the challenge.**

**Copies.** The functions are `pub(crate)` or private in core, so each crate
carries verbatim copies cut from `library/core/src/slice/sort/shared/smallsort.rs`
at the pinned commit: `CopyOnDrop`, `swap_if_less`, `insert_tail`,
`insertion_sort_shift_left`, `sort4_stable`, `sort9_optimal`, `sort8_stable`,
`merge_up`, `merge_down`, `bidirectional_merge`, `panic_on_ord_violation`,
`has_efficient_in_place_swap`. Edits, all in the generator: `pub(crate)`/private
becomes `pub`; `intrinsics::abort_immediate()` becomes `panic!("abort")`;
`intrinsics::assume(c)` becomes `hint::assert_unchecked(c)` (stable, same
safety condition, and checked); `size_of::<T>()` is `mem::size_of::<T>()`;
`FreezeMarker` (core's private auto trait) is a local trait implemented for
every type, which holds for the integers used here. A copy is not the standard
library. Not copied: the three `small_sort` trait impls (they use
`min_specialization` `default fn`), `small_sort_general(_with_scratch)`,
`small_sort_network` and `sort13_optimal`.

**Harnesses.** An array of nondeterministic elements whose low nibble tags the
input position; `is_less` compares the high bits. The postcondition is ordered
by key, stable where the function is stable (`insertion_sort_shift_left`,
`sort4_stable`, `sort8_stable`; `sort9_optimal` is a network and is not), and a
bit set proves every tag appears once (a permutation). A `_fail` crate violates
a documented safety condition (offset 0 or above the length, `swap_if_less`
index one past the array, a destination one element short) or asserts the
reverse order. A first version of the permutation check (a quadratic count per
element) made `sort8_stable` and `sort9_optimal` time out under both solvers at
250 s; the sortedness-only crates of that version gave SUCCESSFUL in 2.2 s and
4.0 s, so the cost was the specification, not the code.

| Group (crates) | Expected | Bitwuzla | Z3 |
|---|---|---|---|
| `has_efficient_in_place_swap` (1) | SUCCESSFUL | 1, 0.1 s | 1, 0.1 s |
| `swap_if_less` (4: `u8`/`u32`, N = 4, 8) and `_oob_fail` (4) | SUCCESSFUL / FAILED | 8 as expected, 0.1 to 0.2 s | 8 as expected, 0.1 to 0.2 s |
| `sort4_stable`, `sort4_stable_keys` (8) | SUCCESSFUL | 8, 0.5 to 3.2 s | 8, 0.2 to 9.9 s |
| `sort4_stable` `_short_dst_fail`, `_wrong_order_fail` (8) | FAILED | 8, 0.2 s | 8, 0.2 s |
| `sort8_stable` (2) | SUCCESSFUL | 2: `u8` 1.4 s, `u32` 11.3 s | `u8` 140 s, `u32` no verdict at 280 s |
| `sort9_optimal` (2) | SUCCESSFUL | 2: `u8` 1.3 s, `u32` 11.3 s | no verdict at 280 s, both |
| `sort8_stable`, `sort9_optimal` `_short_dst_fail`, `_short_fail`, `_wrong_order_fail` (6) | FAILED | 6, 0.1 to 0.8 s | 6, 0.1 to 2.5 s |
| `insertion_sort_shift_left`, N = 4 (2), `--incremental-bmc` | SUCCESSFUL | 2: 2.7 s, 4.2 s | 2: 6.7 s, 94 s |
| `insertion_sort_shift_left`, N = 8 (2), `--incremental-bmc`, 150 s | SUCCESSFUL | no verdict | no verdict |
| `insertion_sort_shift_left` `_offset0_fail`, `_offset_gt_len_fail` (8), `--incremental-bmc` | FAILED | 8, 0.1 to 0.2 s | 8, 0.1 to 0.3 s |

Bitwuzla: 45 of 47 crates (95.7%) have the expected verdict; Z3: 42 of 47
(89.4%). None has the opposite verdict, none is rejected by the frontend (this is
the first challenge measured here with no rejection), and every `_fail` crate
reads FAILED under both solvers (26 of 26). The crates without a
verdict are solver cost: `sort9_optimal` is 25 `swap_if_less` calls on pointers
chosen by `select_unpredictable`, which Bitwuzla solves in a second and Z3 does
not in 280 s; `insertion_sort_shift_left` runs a loop whose bound is the
symbolic slice length, so plain BMC does not terminate (the crates time out at
60 s) and `--incremental-bmc` is needed, as for `reverse` in Ch17.

Mutants fail (Bitwuzla, 0.1 to 0.6 s): the stability comparison reversed in
`sort4_stable_keys`, the swap specification negated in `swap_if_less`, the
permutation mask one bit short in `sort8_stable` and `sort9_optimal`, the tie
comparison reversed in `insertion_sort_shift_left`, and removing the
`sift == begin` exit from the copied `insert_tail` (an out-of-bounds read).
Native `rustc` against `oracle/esbmc.rlib`: the 21 pass crates compile and no
feasible run panics (300 seeded runs for the sorting networks; 1,500 runs of
`insertion_sort_shift_left` with a random length and offset, 674 and 819 of
them feasible for `u8`/N = 8 and `u32`/N = 4); `sort8_stable_wrong_order_fail`
panics in 210 of 300 runs. The `_fail` crates that violate a safety condition
(`swap_if_less_oob`, `*_short_dst`, `*_short_fail`) do not panic natively
(undefined behaviour, silent in a release-like run); Miri and Kani were not
run. `sort4_stable_u8_4` lowered: each pointer read and each
`ptr::copy_nonoverlapping` element is a dereference with `ASSERT _161 // misaligned pointer
dereference` and `ASSERT _166 // null pointer dereference occurred`, and the
bounds of `dst` and `src` come from symex (the short-destination crate reads
FAILED).

**What this PR changes in the frontend.** Nothing: no fixture, no C++. It adds
the generator and this measurement.

**Not covered.** The seven functions' unbounded, generic-`T` proofs; non-`Copy`
element types and a panicking `is_less` (the `CopyOnDrop` guard is exercised
only on the normal path); `MaybeUninit` scratch slices; the `small_sort` trait
impls (`default fn`, so `min_specialization` would have to be allowed);
`small_sort_general_with_scratch`, `small_sort_network`, `sort13_optimal`;
Kani's contracts as such.

**What a submission would need.** Challenge 8 is open and asks for unbounded
proofs for arbitrary `T`. Contracts would live in `core::slice::sort` and run
through the ESBMC workflow on goto-binaries, not through the native frontend,
so these crates are evidence on copies, not a submission.

**Next increment by the ranking.** `small_sort_general_with_scratch` and
`small_sort_network` (a `MaybeUninit` scratch slice and `copy_nonoverlapping`
with a symbolic count, which lowers to `__ESBMC_memcpy` since esbmc#12486),
then a strategy for the symbolic-length insertion loop (N = 8) that is not
plain BMC.

### Challenge 17: `get_disjoint_unchecked_mut`

Measured 2026-12-20 on ESBMC master `7b4fa9868` plus this PR, Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Linux x86_64, LLVM 18,
`esbmc --z3 main.rs`, 60 s per crate, crates from
`scripts/vrs/ch17_harnesses.py` (N = 4 and 8). **Z3 only: Bitwuzla could not be
built here (the CaDiCaL archive from `github.com` is not reachable), so the PR
stays a draft.** CBMC was not run; "expected" is the challenge text's verdict.
All results are bounded (slices of at most N bytes, `u8`) and none solves the
challenge.

| Crates | Before | After (Z3) |
|---|---|---|
| `get_disjoint_unchecked_mut_{4,8}` (expected SUCCESSFUL) | rejected: `unsupported Rust unsafe call` | 2 SUCCESSFUL, 0.1 s |
| `get_disjoint_unchecked_mut_fail_{4,8}` (expected FAILED: duplicate index) | rejected | 2 FAILED at `indices overlap`, 0.1 s |

4 of 4 crates have the expected verdict (before: 0 of 4), none the opposite one.
Ch17 first-probe crates with the expected verdict per size: 46 of 61 before,
47 of 61 after (arithmetic from the earlier table, not re-run in full).

**What this PR changes in the frontend.** `<[T]>::get_disjoint_unchecked_mut`
with `usize` indices is admitted in the crate's `unsafe` code. Core's body
asserts every index is in bounds (`get_unchecked_mut`'s
`assert_unsafe_precondition!`) but not that the indices differ, which is the
documented safety condition: two `&mut` to one element are undefined behaviour.
The driver emits a `distinct_indices` statement before the call and
`rust_mir.cpp` lowers it to one assertion per pair, `indices[i] != indices[j]`.
GOTO excerpt (`unsafe_get_disjoint_unchecked_mut_last_pair_fail`):
`ASSERT _8[0] != _8[1]`, `ASSERT _8[0] != _8[2]`, `ASSERT _8[1] != _8[2]`, each
commented `get_disjoint_unchecked_mut: indices overlap`. `Range` and
`RangeInclusive` indices stay rejected (`unsupported_get_disjoint_unchecked_mut_range`):
their overlap rule is not asserted. The frontend does not model Stacked Borrows,
so without the assertion a duplicate index would read SUCCESSFUL.

6 fixtures (2 pass, 3 `_fail`, 1 rejection); `rust-frontend` suite 885 of 885
under `--z3` (the default solver resolves to Z3 here). Mutation: with the
`distinct_indices` statement not emitted, `_dup_fail` and `_last_pair_fail` fail
(they read SUCCESSFUL, a false proof); with `driver.rs` from master all five
verdict fixtures are rejected. Native oracle: agrees on the 2 pass fixtures
(10,169 runs and 1); a duplicate index does not panic natively, so it cannot
replay the 2 overlap fixtures, and the `oob_fail` panic is at core's line
(1918 of `mut_ptr.rs`) with ESBMC's message, as for the earlier core-precondition
fixtures. Miri (`nightly-2026-05-01`) agrees on all five: clean on the pass
program, `Undefined Behavior: trying to retag ... Unique permission` on a
duplicate index, an aborting precondition check on an out-of-bounds one. Kani
not run. `rustfmt` clean; `clang-format` clean; coverage unmeasured.

**Next increment by the ranking.** `Range` indices for
`get_disjoint_unchecked_mut` (needs core's overlap rule asserted), `rotate_*`
(`ptr_rotate` under a symbolic length) and the other unsupported core calls of
the Ch17 table, then another challenge by shape.

### Challenge 17: `get_disjoint_unchecked_mut` with range indices

Measured 2026-12-20 on ESBMC master `2aa499d40e` plus this PR, Rust
`nightly-2026-05-01`, Linux x86_64, LLVM 18, Bitwuzla 0.9.0 (built with CaDiCaL
2.1.2 cloned through git: the release tarball returns HTTP 403) and Z3 4.13.3.
Not a challenge measurement: no Ch17 harness crate was regenerated. CBMC was
not run. All results are on `[u8; 4]` and are bounded by that array.

**What this PR changes in the frontend.** `<[T]>::get_disjoint_unchecked_mut`
with `Range<usize>` and `RangeInclusive<usize>` indices is admitted in the
crate's `unsafe` code, as `usize` indices were. Core's body asserts each range
is in bounds (`get_unchecked_mut`'s `assert_unsafe_precondition!`) but not that
the ranges are disjoint. The driver's `distinct_indices` statement now carries
the index kind in `variant` (0 `usize`, 1 `Range`, 2 `RangeInclusive`) and
`rust_mir.cpp` asserts, per pair, the negation of core's
`GetDisjointMutIndex::is_overlapping` (`library/core/src/slice/mod.rs`):
`a.start < b.end && b.start < a.end`, with `<=` for `RangeInclusive`. An empty
range inside another overlaps it (core's comment); at either end it does not.
GOTO excerpt (`unsafe_get_disjoint_range_overlap_fail`, `--goto-functions-only`):
`ASSERT !(_7[0].start < _7[1].end && _7[1].start < _7[0].end) // get_disjoint_unchecked_mut: indices overlap`;
`unsafe_get_disjoint_inclusive_adjacent_fail`: the same with `<=`.

| Fixtures (8 new, 1 removed) | Expected | Bitwuzla | Z3 |
|---|---|---|---|
| `range_pass` (symbolic `s <= m <= e <= 4`), `range_edge_pass` (`[2..2, 0..2, 2..4]`), `inclusive_pass` | SUCCESSFUL | 3 | 3 |
| `range_overlap_fail`, `range_symbolic_fail`, `range_empty_middle_fail`, `inclusive_adjacent_fail` | FAILED at `indices overlap` | 4 | 4 |
| `range_oob_fail` (`2..5` of 4) | FAILED at core's precondition | 1 | 1 |

All 13 `unsafe_get_disjoint_*` fixtures pass under both solvers; the whole
`rust-frontend` directory passes under Bitwuzla (898 of 898 after fixing the
`oob_fail` pattern) and under `--z3` except `string_from_pass`, which takes 85 s
under Z3 here against a 60 s cap and reads SUCCESSFUL (the change does not reach
it). Unit tests 979 of 979. Mutation (build per mutant): no assertion emitted,
6 `_fail` fixtures read SUCCESSFUL; `<=` for `Range`, `range_pass` and
`range_edge_pass` read FAILED; `<` for `RangeInclusive`,
`inclusive_adjacent_fail` reads SUCCESSFUL. The removed
`unsupported_get_disjoint_unchecked_mut_range` fixture pinned the rejection.

Independent evidence. Native oracle: agrees on the 3 pass fixtures (12,197,
1 and 10,013 runs); a duplicate or overlapping range does not panic natively,
so it cannot replay the `_fail` fixtures, and `range_oob_fail` panics at core's
line with ESBMC's message. Kani 0.68.0: agrees on the 3 pass fixtures, reads
SUCCESSFUL on the 4 overlap fixtures (it does not model `&mut` aliasing) and
FAILED at a different check on `range_oob_fail`. Miri (`nightly-2026-05-01`)
reports `Undefined Behavior: trying to retag ... Unique permission` for
`range_overlap_fail`, `inclusive_adjacent_fail` and the symbolic counterexample
(`s=2, m=3, e=3`), the precondition panic for `range_oob_fail`, and is clean on
`range_edge_pass`. **Miri does not flag `range_empty_middle_fail`**: a
zero-length `&mut` inside another range retags no bytes. The assertion follows
core's documented rule (the checked `get_disjoint_mut` returns
`OverlappingIndices` there), which is the contract a verify-rust-std harness
would use, so it is stricter than Miri's UB model, not a false alarm against
the library's contract. `clang-format`, `rustfmt` clean; coverage unmeasured.

Not covered: `core::range::Range` and `RangeInclusive` (the new range types),
`usize`-sized arrays of more than the pairwise-assert cost allows (the
assertion count is N(N-1)/2), the Ch17 harness crates (not regenerated), Kani's
contracts as such.

**Next increment by the ranking.** `rotate_*` (`ptr_rotate` under a symbolic
length), the other unsupported core calls of the Ch17 table, then
`small_sort_general_with_scratch` for Ch8.

### Challenge 8 (SmallSort): `sort13_optimal`, `small_sort_general_with_scratch`, `small_sort_network`

Measured 2026-12-20 on ESBMC master `2aa499d40` (Linux x86_64, LLVM 18), Rust
`nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Bitwuzla 0.9.0 (built here
from a git clone of CaDiCaL 2.1.2 in place of the refused `github.com` archive)
and Z3 4.8.12, `esbmc main.rs` and `esbmc --z3 main.rs`, 6 GB address-space cap,
280 s per crate (one to three at a time; the out-of-memory rows were run with
three at a time). Chosen as the "next increment" of the Challenge 8 table above.
`scripts/vrs/ch8_harnesses.py` now also cuts `sort13_optimal`,
`small_sort_general_with_scratch` and `small_sort_network` verbatim from
`smallsort.rs` (edits as before, plus the two scratch-length constants and
`MaybeUninit` in the `use` line) and writes 28 more crates. CBMC and Kani were
not run: "expected" is the challenge text's verdict. **Every result is bounded
(13 to 20 elements, `u8`/`u32`, slice length 0..=N) and monomorphic; none
solves the challenge.**

| Group (crates) | Expected | Bitwuzla | Z3 |
|---|---|---|---|
| `sort13_optimal` `u8` (1): sorted, permutation of 13 tags | SUCCESSFUL | SUCCESSFUL, 3.4 s | no verdict at 280 s |
| `sort13_optimal` `u32` (1) | SUCCESSFUL | no verdict at 280 s | not run |
| `sort13_optimal_short_fail` (12-element slice, `abort`), `_wrong_order_fail` (4) | FAILED | 4 FAILED, 0.1 to 3.7 s | `short_fail` 2 FAILED, 0.1 s; `wrong_order_fail_u32` no verdict at 280 s |
| `small_sort_network` (5: N = 8, 13, 20, symbolic length) and `_wrong_order_fail` (5) | SUCCESSFUL / FAILED | 10 out of memory at 6 GB (also with `--incremental-bmc`, except `wrong_order_fail_u8_8`: FAILED, 17 s) | `u8_8` pass and fail: out of memory |
| `small_sort_general_with_scratch` (12: N = 8, 16; pass, `_short_scratch_fail`, `_wrong_order_fail`) | SUCCESSFUL / FAILED | 12 rejected | 12 rejected |

Bitwuzla: 7 of 28 crates (25%) have the expected verdict (6 FAILED, 1
SUCCESSFUL), none the opposite one, 12 are rejected by the frontend, 9 hit a
resource limit. The rejection is one construct for all 12: core's
`array::IntoIter::new` (reached by `for offset in [0, len_div_2]` in
`small_sort_general_with_scratch`) transmutes `[T; N]` to `[MaybeUninit<T>; N]`,
`unsupported Rust expression at core/src/array/iter.rs:68:50` (esbmc#12589,
reproducer inline in the issue). `small_sort_network` is solver cost: the loop
over the symbolic length with `insertion_sort_shift_left`, `sort9_optimal`,
`sort13_optimal` and `bidirectional_merge` in one formula; as for Ch8
`insertion_sort_shift_left` N = 8, plain BMC and `--incremental-bmc` do not
finish within 6 GB.

Mutant (Bitwuzla): removing both `swap_if_less(v_base, 5, 6, ...)` calls from
the `sort13_optimal` copy makes the `u8` crate FAILED (0.6 s). Native `rustc`
against `oracle/esbmc.rlib`: all 28 crates compile; the 13 pass crates run 200
seeded inputs each without a panic; every `_fail` crate panics for some seeded
inputs (`sort13_optimal_short_fail`: all 200). Kani not run.

**What this PR changes in the frontend.** Nothing: no fixture, no C++. It adds
the generator extension and this measurement.

**Not covered.** `small_sort_general_with_scratch` and `small_sort_general` (a
`MaybeUninit` scratch, blocked by esbmc#12589), proofs for `sort13_optimal` on
`u32` and for any length of `small_sort_network` (Z3 or Bitwuzla), the
`small_sort` trait impls, non-`Copy` elements, Kani's contracts as such.

**What a submission would need.** As for the earlier Challenge 8 rows: the
challenge is open and asks for unbounded proofs for arbitrary `T`; contracts
would live in `core::slice::sort` and run through the ESBMC workflow on
goto-binaries, so these are evidence on copies, not a submission.

**Next increment by the ranking.** esbmc#12589 (by-value array iteration: the
`[T; N]` to `[MaybeUninit<T>; N]` transmute, then `assume_init_read` and the
iterator's `Drop`), which blocks 12 of the 28 crates; then a strategy for the
symbolic-length insertion loop that is not plain BMC.

### Native frontend: `[T; N]` to `[MaybeUninit<T>; N]` transmute (esbmc#12589)

Status: partly done (esbmc#12597). Chosen as the "next increment" of the
Challenge 8 section above: it was the first stopping construct of 12 of the 28
crates of that run (`small_sort_general_with_scratch`,
`for offset in [0, len_div_2]`).

Measured 2026-12-20 on ESBMC master `8622c0b7f` plus this PR (Linux x86_64,
LLVM 18), Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Bitwuzla
0.9.0 and Z3 4.13.3 (the build's own), no flag but `--z3`.

| Item | Result |
|---|---|
| `for o in [0, n]` reproducer of esbmc#12589 | still rejected: after the transmute, `unsupported Rust unsize coercion` at `core/src/array/iter.rs:31:9` (esbmc#12599) |
| Ch8 `small_sort_general_short_scratch_fail_*` (4 of the 12 scratch crates run; same generator) | the same rejection; none has a verdict |
| fixtures `array_maybe_uninit_pass`, `_fail`, `_wrong_fail`, `unsupported_array_maybe_uninit_unwrap` | expected verdict under Bitwuzla and Z3; native oracle agrees on the three verdict fixtures (pass: 10121 runs) |
| `regression/rust-frontend/` | all fixtures pass under Bitwuzla; under Z3 all but `string_from_pass`, which takes 103 s here against the runner's 45 s (it never reaches the new op: no `MaybeUninitArray` in its GOTO) |

Ch8 coverage is unchanged by this PR: 7 of 28 crates (25%) with the expected
verdict under Bitwuzla; the 12 `small_sort_general_with_scratch` crates move
from one rejection to the next. **Obstacle (esbmc#12599).** This core's
`array::IntoIter` wraps `PolymorphicIter<[MaybeUninit<T>; N]>` and `next`
unsizes it to `PolymorphicIter<[MaybeUninit<T>]>` (fields `alive: IndexRange`
and a slice tail), which the slice-newtype representation (one field) does not
cover. Next increment by the ranking: that struct-tail unsizing, then `next`'s
`get_unchecked(..).assume_init_read()` and the iterator's `Drop`.
Kani not run. Not a solution to any challenge: these are copies, bounded.

### Challenge 13: `CStr::from_bytes_with_nul_unchecked` (esbmc#12608)

Measured 2026-12-20 on ESBMC master `cff9d2f74` plus this PR (Linux x86_64,
LLVM 18), Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Bitwuzla
0.9.0 (built from a git clone of CaDiCaL 2.1.2, the `github.com` archive being
refused) and Z3 4.8.12, `esbmc main.rs` and `esbmc --z3 main.rs`. Chosen
because the Ch13 table above left `from_bytes_with_nul_unchecked` (2 crates)
rejected at `unsupported Rust unsafe call`, with a reason stated there: core
compiles its precondition out of the runtime body.

The call site now asserts the documented safety contract: the slice is
nonempty, its last byte is nul, and no other byte is. The last clause is an
assertion on a nondeterministic index below the last one, so there is no loop
over a symbolic length. Core's own calls (for example inside
`from_bytes_with_nul`) are not given the check.

| Item | Result |
|---|---|
| Ch13 `from_bytes_with_nul_unchecked_4`, `_8` (bounded, N = 4, 8) | SUCCESSFUL under Bitwuzla and Z3, under 1 s; before: rejected |
| Ch13 total | 40 of 46 crates (87.0%) with the expected verdict, none opposite (before: 38); `to_str` (4) out of memory and `from_ptr` (2) unchanged |
| fixtures `unsafe_cstr_unchecked_{pass,empty_fail,no_nul_fail,interior_fail}` | expected verdict under both solvers; `rust-frontend` suite 918 of 918 under Bitwuzla and under `--z3` |
| mutations | interior-nul assertion dropped: `interior_fail` SUCCESSFUL (both solvers); the other two assertions dropped: `empty_fail` and `no_nul_fail` SUCCESSFUL |
| native oracle | agrees on `unsafe_cstr_unchecked_pass`; the three `_fail` fixtures are undefined behaviour that does not panic natively (the runtime `debug_assert!` is compiled out), as for the other `unsafe_*_fail` fixtures |

Kani not run. Unit tests were not built in this run (only the `esbmc`
target), coverage unmeasured. The harness is bounded and runs on `core`'s real
function, no copy. Not a solution to Challenge 13.

### Native frontend: struct-tail unsizing of `array::IntoIter` (esbmc#12599)

Status: done in this PR (`vrs/array-into-iter-tail-unsize`, esbmc#12605), draft:
Bitwuzla could not be built (see below). Chosen as the "next increment by the
ranking" of the section above: the first stopping construct of the 12
`small_sort_general_with_scratch` crates of Challenge 8 and of every
`for x in [a, b]` loop.

Measured 2026-12-20 on ESBMC master `cff9d2f74` plus this PR (version 8.9.0),
Rust `nightly-2026-05-01`, Linux x86_64, LLVM 20, Z3 4.13.3 only. **Bitwuzla
was not built: its build downloads CaDiCaL from `github.com` (HTTP 403 through
the proxy) and Ubuntu's `libcadical-dev` is 1.7.4, which lacks
`cadical/tracer.hpp`, so the PR stays a draft.** verify-rust-std `a53917f2dab`
(for the Ch8 crates).

| Item | Before | After (`esbmc --z3`) |
|---|---|---|
| reproducer of esbmc#12599 (`for o in [0, n]`) | `unsupported Rust unsize coercion` at `array/iter.rs:31` | SUCCESSFUL, 7 properties |
| `into_iter` with `next`, `next_back`, `len`, `fold`, `for` over `[u8; 3]` | rejected | SUCCESSFUL (65 properties, one fixture) |
| Ch8 `small_sort_general_*` crates (12, `scripts/vrs/ch8_harnesses.py`, N = 8, 16) | rejected at the unsize | convert; no verdict in 90 s (plain BMC, 4 jobs, some killed for memory); `--incremental-bmc` none in 150 s on one crate. Resource limit, not a rejection |

Fixtures `array_into_iter_pass`, `array_into_iter_fail` (`next_back` is `c`, not
`a`), `array_into_iter_len_fail`: expected verdict under Z3 (the default solver
here, since Bitwuzla is absent); native oracle agrees on all three (pass: 20000
runs). Whole `rust-frontend` suite 917 of 917 under Z3; unit tests 971 of 971.
Mutations: reading the tail from element 1 and taking `N - 1` as its length each
make `array_into_iter_pass` FAILED. Kani not run.

**What this PR changes.** A struct whose last field is a slice is a new type
kind (`tail_struct`): a struct of one pointer per sized field plus the tail
slice `{data, len}`; a reference to it and the place are that same value, as for
`[T]`. A sized field is read and written through its pointer; the tail is the
slice. The unsize `&S<[T; N]>` to `&S<[T]>` (`rust_opt::unsize_tail_struct`)
points each field at the original object and takes the array's first element
and `N`, so writes through the unsized reference reach the original and symex
checks bounds and alignment on each access. GOTO excerpt (`array_into_iter_pass`):
`ASSIGN _2={ .alive=&_3->alive, .data={ .data=&_3->data[0], .len=3 } };`, then
`_10=&(*self.alive)` in `PolymorphicIter::<[MaybeUninit<u8>]>::next`. The whole
unsized object, a raw pointer to it, `size_of_val` and drop glue of it are not
modelled and stay rejected.

**Next increment by the ranking.** A strategy for the Ch8 sort crates, which
now convert but exhaust the solver under plain BMC: `--incremental-bmc` or a
smaller N, then loop bounds as in Ch17. Not a frontend construct.

### Native frontend: byte offsets on `()`-sized pointees (esbmc#12258)

Status: done in this PR (`vrs/fix-12258-zst-byte-offset`, esbmc#12621), draft
until the Bitwuzla column is run. Chosen by the rule that a wrong verdict (false
proof) outranks a missing feature.

Measured 2026-12-20 on ESBMC master `b838b789d` plus this PR (Linux x86_64,
LLVM 18, Rust `nightly-2026-05-01`, Z3 4.13.3 only: Bitwuzla was not built, its
CaDiCaL download from `github.com` is refused).

| Program | Before (`--z3`) | After | Miri |
|---|---|---|---|
| `[(); 8]`, `p.add(3).byte_add(1)` (esbmc#12258) | SUCCESSFUL | rejected: `unsupported Rust unsafe call` | UB (allocation of size 0) |
| `[(7u8, ()); 4]` as `*const (u8, ())`, `byte_add(5)` | SUCCESSFUL | rejected, same diagnostic | UB |
| `[(7u8, ()); 4]` as `*const u8`, `add(5)` and read (esbmc#12622) | SUCCESSFUL | SUCCESSFUL (unchanged) | UB (4 bytes) |

The first two were false proofs. The driver now admits `byte_add`, `byte_sub`,
`byte_offset` and `byte_offset_from` in the crate's unsafe code only when no
type argument is, or contains (tuple, array, struct, enum or union field,
depth 8), a zero-sized type; every other use is rejected. This is a rejection,
not the verdict FAILED: lowering `()` as zero-sized is esbmc#12622, the third
row, which a type-based guard cannot see (the pointer is cast to `*const u8`).
Fixtures `unsupported_unsafe_byte_add_{zst,unit_field}`; the six `unsafe_byte_*`
fixtures and the rest of `regression/rust-frontend` are unchanged. Mutation
(guard always admits) makes both new fixtures fail under both solvers. Kani
not run.

### Native frontend: raw pointer casts of objects that hold a `()` (esbmc#12622)

Status: done in this PR (`vrs/fix-12622-unit-pointer-cast`, esbmc#12627).
Chosen by the rule that a wrong verdict (false proof) outranks a missing
feature: esbmc#12621 rejected byte offsets on such pointees, but a pointer cast
to another type still gave SUCCESSFUL for an access past Rust's end of the
object. No other open `vrs/`, `feat/rust-*` or `lean/*` PR claimed it.

Measured 2026-12-20 on ESBMC master `462b5567a` plus this PR (version 8.9.0,
Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 built outside
CMake from `git clone` of Bitwuzla 0.9.0 and CaDiCaL rel-2.1.2, Z3 4.13.3).

| Program | Before | After (Bitwuzla and Z3) | Miri |
|---|---|---|---|
| `[(7u8, ()); 4]` as `*const u8`, `add(5)`, read (esbmc#12622) | SUCCESSFUL | rejected: `raw pointer cast of a type that holds a ()` | UB (4-byte allocation) |
| `[(); 4].as_ptr() as *const u8` | accepted | rejected, same diagnostic | |
| `a.as_ptr().add(3)` read, `[(u8, ()); 4]` (same pointee type) | SUCCESSFUL | SUCCESSFUL | clean |
| the same with `add(4)` | FAILED | FAILED | UB |

The driver now rejects a thin raw pointer cast (`PtrToPtr` or transmute between
raw pointers; a slice pointer counts as its element) whose source and target
pointees differ and either is, or holds as a tuple, array or struct member, a
`()`. A union's `()` field is not counted (the frontend omits it, so
`MaybeUninit` is unaffected), and a cast to `*const ()` is allowed: rustc's
alignment check at a dereference casts to it and reads only the address. This
is a rejection, not a layout fix: laying `()` out as zero-sized (esbmc#12622's
proposed fix) is not done, so the issue stays open. A round trip through `usize`
(`ptr as usize as *const u8`) is not caught. Fixtures:
`unsupported_unsafe_ptr_cast_unit_{field,array}`, `unit_field_ptr_same_type_{pass,fail}`;
`unsupported_unsafe_byte_add_unit_field` now builds its pointer with `as_ptr()`
(the decay cast stops first) and `unsupported_vec_into_iter_zst` pins the new
diagnostic (its first stop moved from `mut_ptr.rs` to `const_ptr.rs`). All 945
`rust-frontend` fixtures pass under Bitwuzla and under `--z3`. Mutations: guard
disabled makes the three rejection fixtures fail (the reproducer reads
SUCCESSFUL); dropping the `*const ()` exemption makes both same-type fixtures
and `unsupported_vec_into_iter_zst` fail. Native oracle agrees on
`unit_field_ptr_same_type_pass` (and Kani 0.68.0 reports SUCCESSFUL); the `_fail`
fixture is undefined behaviour that does not panic natively, and Kani reports
SUCCESSFUL for it (it does not flag the read), so neither confirms it; Miri
does. Unit tests were not built (no C++ changed); coverage unmeasured.

### Challenge 20 (char `str::pattern`): harnesses measured

Status: done in this PR (`vrs/ch20-char-searcher-harnesses`): measurement only,
no frontend change and no fixture. Chosen by evidence: Ch20 is `core`-only with
no `alloc` and no open PR, and its searchers are byte scans and `char_indices`.
The harness list was read from verify-rust-std PRs #537, #620, #722 and #740
(fetched as `pull/N/head`, verify-rust-std `d515b96d0bfd`).

Measured 2026-12-20 and 2026-12-21 on Linux x86_64, LLVM 18, Rust
`nightly-2026-05-01`, `esbmc --incremental-bmc main.rs` (Bitwuzla 0.9.0, built
outside CMake: CaDiCaL rel-2.1.2 from `git clone`, the tarball URL is refused)
and `esbmc --incremental-bmc --z3 main.rs` (Z3 4.13.3), 3 jobs at a time, 240 s
and 6 GB each. `--incremental-bmc` is required: plain BMC does not terminate on
`core::str::from_utf8` of a symbolic-length slice (`run_utf8_validation`, over
150000 unwindings in 300 s) and `--unwind` is rejected by the frontend.

**Method.** `scripts/vrs/ch20_harnesses.py` writes 100 crates. The searchers
(`CharSearcher`; `MultiCharEqSearcher` behind `[char; 2]`, `&[char; 2]`,
`&[char]` and a closure) are private and `Pattern` is unstable, so a harness
calls the stable `str` method that builds and consumes one (`find`, `rfind`,
`contains`, `starts_with`, `ends_with`, `split_once`, `rsplit_once`,
`strip_prefix`, `strip_suffix`, `trim_start_matches`, `trim_end_matches`,
`trim_matches`, `matches`, `rmatches`, `match_indices`, `split`) on a
`&str` of 0 to 5 bytes (`from_utf8` of 5 nondeterministic bytes and a
nondeterministic length, assumed `Ok`) with one or two nondeterministic chars as
the pattern. The code under test is core's own: nothing is copied. Each harness
asserts the result against a naive reference over `char_indices` (so a returned
index must be the exact first, last or counted match, hence on a char boundary)
and `is_char_boundary` of every index returned. 80 crates expect SUCCESSFUL; 20
`_fail` crates state a wrong specification (4 shapes x 5 pattern kinds) and
expect FAILED. Kani's harnesses state a type invariant on the private searcher
fields (`Invariant::is_safe`) and call `next_match` and the other five methods
on arbitrary invariant-satisfying states; that needs a verbatim copy of
`CharSearcher` and `MultiCharEqSearcher` and is not done here. CBMC and Kani were
not run: "expected" is the challenge text's verdict. **Every result is bounded**
(haystacks of at most 5 bytes). The challenge says "The verification must be
unbounded", so none of this solves it, and a submission would also need the
type-invariant criteria on the private state.

**On ESBMC master `c4b542e348`** (includes esbmc#12632, the `*mut [u8]` to
`*mut str` cast and `char::encode_utf8`), Bitwuzla:

| Result (100 crates) | Crates |
|---|---|
| expected verdict | 78 (78%): 58 SUCCESSFUL, 20 FAILED, 1 to 189 s (3159 s in all) |
| different verdict | 0 |
| no verdict in 240 s | 18: `matches`, `rmatches` (4 kinds each, not `char`), `match_indices` (5 kinds), `split` (5 kinds) |
| rejected by the frontend | 4: `pattern.rs:507` `memchr::memrchr` has no exported MIR (`rfind_char`, `rmatches_char`, `rsplit_once_char`), `pattern.rs:976` `StrSearcher::new` called from `char::is_contained_in` (`contains_char`) |

The 18 timeouts are the methods that loop over every match; the single-match
methods all finish. On master before esbmc#12632 (`3de37148d9`, 100 crates)
Bitwuzla gave the expected verdict on 24 and the frontend rejected 76: 62 at the
`*const str` to `*const [u8]` cast in `str/traits.rs:190` and `:528`
(`get_unchecked` of a range) and 14 at `from_utf8_unchecked_mut`
(`converts.rs:213`, reached from `char::encode_utf8`). No run on either master
gave a wrong verdict. Z3 was run only on `3de37148d9`: 0 of the 24 crates
Bitwuzla decided finished in 240 s, including `find_none_array_5_fail`
(Bitwuzla 1.1 s), where Z3 stays in the solver at k = 3 (864 VCCs, 302 after
simplification). That is solver cost on the UTF-8 validation constraints, as for
Ch22's 33 Z3 timeouts, and not a frontend difference; Z3 was not re-run on
`c4b542e348`.

Negating the specification (`find_none_*_fail`) and mutating the reference
(`find_array`: `Some(i + 1)`; `starts_with_array`: `!=`) read FAILED. A native
run of every crate against the oracle's `esbmc.rs` (300 random seeds each) gives
no panic for the 80 expected-SUCCESSFUL crates; only 10 of the 20 `_fail` crates
panic natively, because random chars rarely match the haystack, so this is a
sanity check and not confirmation. Kani not run. The forward condition closes
every SUCCESSFUL run ("solution found by the forward condition", k = 6 on the
runs inspected): the result is complete for haystacks of at most 5 bytes.

**Next increment by the ranking.** `memchr::memrchr` (a checked byte loop; 3
crates and Ch22's `CharSearcher::next_match_back`), `StrSearcher::new` for
`char::is_contained_in` (1 crate, and every `&str` pattern of Ch21), a strategy
for the looping methods (18 timeouts; a smaller haystack or loop-bound
invariants), a Z3 strategy for `from_utf8`-built haystacks, then verbatim copies
of the two searchers for the type-invariant criteria.

### Challenge 22 (`str` iterators): harnesses measured

Measured 2026-12-20 on ESBMC master `7254788f5` plus esbmc#12632 (version 8.9.0,
Linux x86_64, Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Bitwuzla
0.9.0 built outside CMake with CaDiCaL fetched through git, Z3 4.13.3),
`esbmc main.rs --incremental-bmc` (Bitwuzla) and `--z3`, 150 s and a 6 GB
address-space cap per crate, 3 jobs. Challenge 22 is open (tracking issue #279);
its criteria are `Chars::{next, advance_by, next_back, as_str}`,
`SplitInternal`, `MatchIndicesInternal`, `MatchesInternal` and
`SplitAsciiWhitespace::remainder` over `str` of arbitrary length. Chosen because
it is `core::str::iter` only (no `alloc`) and `chars` and `from_utf8` were
already lowered. `scripts/vrs/ch22_harnesses.py` writes 56 crates (28 per bound
`N` in 4 and 8): a nondeterministic prefix of an `N`-byte array assumed valid
UTF-8 through `core::str::from_utf8`, passed to `Chars`, `CharIndices`, `Bytes`,
`Lines`, `split`, `split_inclusive`, `matches`, `match_indices` (`char` pattern),
`split_ascii_whitespace`; the specification is safe Rust over the bytes (the
`char` re-encodes to the bytes consumed, `as_str` is the unconsumed bytes). A
`_fail` crate asserts something false. CBMC was not run; "expected" is the
challenge text's verdict. These are not Kani's contracts, the harnesses call the
public iterators (`SplitInternal`, `MatchIndicesInternal` and `advance_by` are
reached through them; `get_end`, `remainder` and `__iterator_get_unchecked` are
not called), and **every result is bounded to strings of at most `N` bytes: the
challenge requires arbitrary length, so none of this solves it**. `Chars::nth`
stands in for `advance_by` (unstable).

| Result (56 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 26 (46.4%) | 45 (80.4%) | 15 (26.8%) |
| rejected by the frontend | 30 | 8 | 8 |
| timeout (150 s) | 0 | 3 | 33 |
| wrong verdict | 0 | 0 | 0 |

Stopping constructs on master, by crates: `*mut [u8] as *mut str` in
`from_utf8_unchecked_mut` (`converts.rs:213`, reached by `char::encode_utf8`,
so every `char`-pattern `split`, `matches`, `match_indices`, `lines`, and by
`Chars::next_back`) 24; `Chars::nth` 2 (`invalid Rust MIR: aggregate does not
match the type`, esbmc#12635: a closure constant that captures closures,
`map_fold`'s, reached by `Chars::advance_by`'s `sum` over `[bool; 32]`);
`str::chars().count()` (`count.rs:33`, `do_count_chars`/`char_count_general_case`
have no exported MIR) 4. This PR lowers the first two. Left: `chars().count()` 4,
`CharSearcher::next_match_back` (`pattern.rs:507`, `memchr::memrchr` has no
exported MIR; `rsplit`, `split(..).next_back()`, `match_indices(..).next_back()`)
4, and Bitwuzla timeouts `chars_nth_8`, `chars_rev_8`, `matches_next_8`. Z3 times
out on 33 crates that Bitwuzla finishes in 3 to 150 s: the solver cost of
`run_utf8_validation` over symbolic bytes, not a frontend construct. Bitwuzla
times for the 45: 0.3 to 94 s.

Mutations: reverting the closure-constant fix makes `chars_nth_{pass,fail}`
report `invalid Rust MIR`; reverting the cast makes the four
`char_encode_utf8` and `str_split_char` fixtures stop at `converts.rs:213`.
`unsupported_str_range` and `unsupported_str_from_utf8_mut` now verify and are
replaced by `str_range_*` and `str_from_utf8_mut_pass`. 976 of 976 (after merging master with esbmc#12630)
`rust-frontend` fixtures pass under Bitwuzla; 975 of 976 under `--z3` within the
45 s budget (`string_from_pass`, esbmc#12514). Native oracle agrees on 10 of the
12 new fixtures; on `str_range_boundary_fail` and `str_range_bounds_fail` the
verdict and line agree and the text differs (core's constant-evaluation arm
says `failed to slice string`). Kani not run.

**What this PR changes in the frontend.** A raw pointer cast between `*mut [u8]`
and `*mut str` keeps address and length (a `str` is a `[u8]`); a closure
constant lowers each upvar as a closure constant. `str[a..b]`, `get` with a
range, `str::from_utf8_mut` and `char::encode_utf8` now verify.

**What a submission would need.** Challenge 22 is open and unbounded. Its
contracts would live in `core::str::iter` and run through the ESBMC workflow on
goto-binaries (`--binary`); an unbounded proof over `str` of any length needs
loop invariants over the UTF-8 decoding loops, which this frontend does not
read. These harnesses are evidence, not a submission.

Next by the ranking: `memchr::memrchr` and `do_count_chars` (a checked byte
loop, as `write_bytes` is lowered; unblocks 8 crates), then Z3 cost of the
validation loop.

### Challenge 20: re-measured on master, `memrchr`

Status: done in this PR (`vrs/memrchr`, esbmc#12647). Challenge 20's open measurement PR
(esbmc#12639) was taken on master `3de37148d9`, before esbmc#12632 lowered the
`*const str` and `*const [u8]` casts. Re-measured 2026-12-21 on master
`c4b542e348` (version 8.9.0, Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`),
`esbmc --incremental-bmc main.rs` (Bitwuzla 0.9.0 through CMake, CaDiCaL cloned
with git), 3 jobs at a time, 240 s and 6 GB each, same 100 crates as
`scripts/vrs/ch20_harnesses.py` of that PR. Bounded to haystacks of at most 5
bytes; not a solution to the challenge.

| Result (100 crates) | #12639 on `3de37148d9` | master `c4b542e348` |
|---|---|---|
| expected verdict | 24 | 78 (58 SUCCESSFUL, 20 FAILED of the `_fail` crates) |
| rejected by the frontend | 76 | 4 |
| no verdict at 240 s | 0 (Z3 not counted) | 18 |
| wrong verdict | 0 | 0 |

The 4 rejected crates stop at `core::slice::memchr::memrchr` (`rfind_char`,
`rmatches_char`, `rsplit_once_char`, through `CharSearcher::next_match_back`) and
at `StrSearcher::new` (`contains_char`, `str/pattern.rs:976`). The 18 timeouts are
`matches_*`, `rmatches_*`, `match_indices_*` and `split_*` crates (Bitwuzla).

**This PR.** `core::slice::memchr::memrchr` is lowered (`rust_opt::memrchr`, a
byte loop from the end of the slice with a checked dereference per byte; `Some(i)`
for the greatest `i` with `text[i] == x`, else `None`). The three `memrchr`
crates now verify under Bitwuzla (`--incremental-bmc`, same flags): `rfind_char_5`
54 s, `rsplit_once_char_5` 69 s, `rmatches_char_5` 183 s, all SUCCESSFUL, so 81 of
100 crates give the expected verdict on this branch; `contains_char_5` stays
rejected (`StrSearcher::new` has no exported MIR). Z3 was not re-run on the
crates (the Ch20 PR found it decides none of them within 240 s). Bounded: haystacks
of at most 5 bytes.

Fixtures: `memrchr_rfind_pass` (concrete haystacks, multi-byte chars, `rsplit_once`,
`rmatches`), `memrchr_rfind_nondet_pass` (a 2-byte ASCII haystack against a
reference loop, every input), and the `_fail` pair (a wrong index; a first-match
reference). All four verify as expected under Bitwuzla and Z3; the 980 fixtures of
`regression/rust-frontend` pass under both. Mutation: comparing with `!=` instead
of `==` in the loop makes both `_pass` fixtures FAILED. Native oracle agrees on all
four (`memrchr_rfind_nondet_pass`: 65536 runs, exhaustive). Kani not run.

GOTO excerpt (`rfind('b')` in `memrchr_rfind_pass`, `--goto-functions-only`):

```
ASSIGN const#83=val.len;
7: IF const#83 == 0 THEN GOTO 9
   ASSIGN const#83=const#83 - 1;
   IF !(val.data[const#83] == last_byte) THEN GOTO 8
   ASSIGN _14={ .discriminant=1, .None={}, .Some={ .0=const#83 } };
   GOTO 10
8: GOTO 7
9: ASSIGN _14={ .discriminant = 0 };
```

Soundness: the loop reads only indices below `len`; an invalid `text` pointer fails
the dereference check. The result is the function's exact specification (core's
documentation: "the last index matching the byte `x` in `text`"), not an
enclosure. Coverage unmeasured. Not covered: `do_count_chars`, `StrSearcher::new`,
and the 18 crates that time out at 240 s under Bitwuzla.

### Challenge 22: `str::chars().count()` (`count_chars`)

Measured 2026-12-21 on ESBMC master `c4b542e34` plus this PR (Linux x86_64,
Rust `nightly-2026-05-01`, verify-rust-std `a53917f2dab`, Bitwuzla 0.9.0 and
Z3 4.13.3 built in this run; CaDiCaL 2.1.2 for Bitwuzla came from `git clone`
because the archive URL returns HTTP 403 through the proxy),
`esbmc main.rs --incremental-bmc` (Bitwuzla), 150 s and a 6 GB address-space
cap per crate, 3 jobs, the 56 crates of `scripts/vrs/ch22_harnesses.py`.
Bounded to strings of at most `N` bytes (4 and 8): **this does not solve
Challenge 22, which requires arbitrary length.**

`Chars::count` reaches `core::str::count::{do_count_chars,
char_count_general_case}` from the inline `count_chars`; neither is inline, so
rustc exports no MIR. `rust_opt::count_chars` lowers both to one checked byte
loop that counts the bytes outside `0x80..=0xBF`; core's word-at-a-time
`do_count_chars` (`align_to`, `sum_bytes_in_usize`) is not reproduced, and the
two compute the same count.

| Result (56 crates) | Before (esbmc#12632) | This PR, Bitwuzla |
|---|---|---|
| expected verdict | 45 (80.4%) | 49 (87.5%) |
| rejected by the frontend | 8 | 4 |
| timeout (150 s) | 3 | 3 |
| wrong verdict | 0 | 0 |

Bitwuzla: `chars_count_4` 12 s, `chars_count_8` 128 s, the two `_fail`
crates 1 s. Z3 on the four `chars_count` crates (150 s): the `_fail` crates
FAILED in 54 s and 36 s; the two passing crates time out, the validation-loop
cost already recorded above (33 of 56 crates time out under Z3). Left, unchanged:
`CharSearcher::next_match_back` (`pattern.rs:507`, `memrchr`; esbmc#12647
claims it) for `split_char_next_back_{4,8}` and
`match_indices_next_back_{4,8}`, and the Bitwuzla timeouts `chars_nth_8`,
`chars_rev_8`, `matches_next_8`.

Fixtures: `chars_count_{pass,fail,long_fail,nondet_pass,nondet_fail}` (literal
strings of 8 and 64 bytes, so both callees run, and a three-byte nondeterministic
UTF-8 string). 980 of 980 `rust-frontend` fixtures pass under Bitwuzla and under
`--z3` (120 s budget here instead of 45 s). The native oracle agrees on all five;
Kani not run. Reversing the continuation test (`0xC0` to `0x80`) fails all five.
`unsupported_str_chars_count` is removed: the construct now verifies.

**What a submission would need.** As for the rest of Challenge 22: contracts in
`core::str::iter` through the ESBMC `--binary` workflow, and an unbounded proof
of the UTF-8 decoding loops, which needs loop invariants this frontend does not
read. These harnesses are bounded evidence.

After merging master (esbmc#12647, `memrchr`) into this branch, the four
`next_back` crates verify under Bitwuzla (`split_char_next_back_4` 18 s, `_8`
138 s, `match_indices_next_back_4` 6 s, `_8` 39 s): 53 of 56 (94.6%) have the
expected verdict, the 3 timeouts remain, none is rejected. 984 of 984
`rust-frontend` fixtures pass under Bitwuzla and `--z3` on the merged head.

Next by the ranking: the three Bitwuzla timeouts and the Z3 and Bitwuzla cost of `run_utf8_validation` over symbolic bytes (6 crates), which is
a solver question, not a frontend construct.

### Challenge 31 (`BinaryHeap`): harnesses measured

Status: draft, `vrs/binary-heap` (esbmc#12665). Measured 2026-12-21 on ESBMC master
`276220675` plus this PR (version 8.9.0, Linux x86_64, Rust `nightly-2026-05-01`,
verify-rust-std `a53917f2dab`, Bitwuzla 0.9.0 and Z3 built in this run; CaDiCaL
2.1.2 for Bitwuzla came from `git clone`, the archive URL returns HTTP 403),
`esbmc --incremental-bmc main.rs`, 3 jobs at a time, 180 s and 6 GB per crate.
Challenge 31 is open (tracking issue #746); CBMC was not run, "expected" is the
verdict the specification gives.

**Choice.** Chosen by evidence: the first probe (`BinaryHeap::new()`) stopped at
the frontend's allow-list for `alloc` (`lowerable`), not at a missing construct.
alloc's own MIR for `BinaryHeap`, `PeekMut` and `Hole` is exported (generic
code), so `push`, `pop`, the sifts, `rebuild`, `append` and `into_sorted_vec`
run unmodified. Nothing is copied from alloc.

**Harnesses.** `scripts/vrs/ch31_harnesses.py` writes 20 crates per size over
`BinaryHeap<u8>` with N nondeterministic elements (N in 2 and 3), and a user
`Bad(u8)` whose `Ord` is nondeterministic (the challenge requires safety for
any `Ord`). They reach the target functions only through the public API (`Hole::*`,
`sift_*`, `rebuild*` are private). Bounded to N elements and to `u8`: **this does
not solve Challenge 31, which requires arbitrary length and generic `T`.**

| Result (Bitwuzla) | N = 2 | N = 3 |
|---|---|---|
| `push_peek`, `pop_order` (descending, sum preserved), `into_sorted_vec`, `from_vec`, `append`, `extend`, `peek_mut_deref_mut`, `peek_mut_pop`, `peek_mut_forget` (leaked guard leaves length 1), `bad_ord_push_pop`, `bad_ord_from_vec`, `retain` | expected SUCCESSFUL, 12 of 12 (5 to 38 s) | 11 of 12 (12 to 94 s); `retain_3` no verdict at 180 s |
| `_fail` crates (`push_peek`, `pop_order`, `into_sorted_vec`, `peek_mut_deref_mut`) | 3 of 3 FAILED (4 to 6 s; `push_peek_fail_2` not run) | 4 of 4 FAILED (12 to 20 s) |
| `bad_ord_peek_mut`, `clear_into_vec` | rejected | rejected |
| `drain_sorted`, `into_iter_sorted` | rejected by rustc: the features are not in `-Zallow-features` | same |

No wrong verdict. Before this PR every crate stopped at `BinaryHeap::new` (the
`alloc` allow-list). Remaining stops: `bad_ord_peek_mut` (`into_sorted_vec` of
the struct `Bad`, core `ptr/mod.rs:642`), `clear_into_vec` (`BinaryHeap::clear`
drains through `vec::Drain`, whose drop is not lowered; unlowered `Drop::drop`),
and the two unstable sorted iterators.

**Z3.** The same crates were not decided under Z3 within 290 s, N = 2 included:
only `bad_ord_from_vec` finished (66 s) of the nondeterministic crates tried
(`bad_ord_from_vec`, `push_peek`, `pop_order`, `pop_order_fail`, `into_sorted_vec`,
`into_sorted_vec_fail`, `peek_mut_deref_mut`, `peek_mut_deref_mut_fail`). The `rust-frontend` CI job runs every fixture under Z3 with a 45 s budget,
so the nondeterministic crates are not fixtures. The two fixtures in this PR
(`binary_heap_concrete_{pass,fail}`: three concrete pushes and pops) run in 22 s
and 10 s under Bitwuzla; under Z3 neither finished in 100 s. This is the Z3
cost of Vec growth and validation already recorded for Challenge 22, not a
verdict difference. **Gate not met: the fixtures do not pass under `--z3` in
the CI budget.**

**Z3 re-measured** (esbmc#12719, fixed by esbmc#12715; fixtures restored to `CORE`
by esbmc#12735). esbmc#12721 had moved both fixtures to `THOROUGH`, which the CI
job's `--modes CORE` runner reports as exit 10, so the job failed on every PR and
no CI job ran them. Since esbmc#12715 (allocation-failure paths are no longer
explored for `.rs` inputs) Z3 decides both. 2026-12-21, master `343337630`,
`--z3 --incremental-bmc`, 3 to 4 runs at a time:

| Z3 | `binary_heap_concrete_pass` | `binary_heap_concrete_fail` |
|---|---|---|
| 4.8.12 (the CI job's) | SUCCESSFUL, 43 to 46 s (4 runs) | FAILED, 1 s |
| 4.13.3 | SUCCESSFUL, 5 s | FAILED, 1 s |
| 4.16.0 | SUCCESSFUL, 16 s | FAILED, 1 s |

Under Bitwuzla 0.9.0 they take 9 s and 1 s. The N = 2 and N = 3 crates above were
not re-measured under Z3.

**What this PR changes.** `binary_heap_item` admits alloc's `BinaryHeap`,
`PeekMut`, `Hole` and the iterators of that module (and their closures, through
`typeck_root_def_id`). `Hole::drop`'s `copy_nonoverlapping` is lowered like the
crate's own: a non-overlap assertion, bounds and alignment through dereferences,
then one `memcpy`. Before, it was an assertion `copy_nonoverlapping is not modelled`
(a FAILED verdict on every push, no false proof). GOTO excerpt, `Hole::drop`
(`--goto-functions-only`):

```
ASSERT !(SAME-OBJECT(src, dst)) || POINTER_OFFSET(src) + 1 * 1 <= POINTER_OFFSET(dst)
       || POINTER_OFFSET(dst) + 1 * 1 <= POINTER_OFFSET(src) // copy_nonoverlapping ranges overlap
OTHER *src;  OTHER *dst;
FUNCTION_CALL: memcpy((void *)dst, (void *)src, 1 * 1)
```

Mutation: dropping the `modelled` clause makes `binary_heap_concrete_pass` read
FAILED (`copy_nonoverlapping is not modelled`); dropping the allow-list entry
makes it stop at `unsupported Rust call`. The 998 `rust-frontend` fixtures pass
under Bitwuzla. The native oracle agrees on both committed fixtures (the `_fail` panics at the
same assertion) and, with a 3000-run cap, on the 8 N = 2 crates tried as
fixtures earlier (8 of 8). Kani not run. Coverage unmeasured (Rust code only).

**What a submission would need.** Contracts on `Hole::*`, `sift_*` and the safe
abstractions in `alloc::collections::binary_heap` as Kani `proof_for_contract`
harnesses passing verify-rust-std's ESBMC `--binary` workflow, with unbounded
proofs over generic `T` and any `Ord`. The harnesses here are bounded evidence.

Next by the ranking: Z3 cost of the heap fixtures; `vec::Drain` drop (`clear`);
`into_sorted_vec` of a struct element; `retain_3`.
### Challenge 26 (`Rc`): `from_raw` family (PR vrs/rc-raw-pointers)

Measured 2026-12-21 on ESBMC master `f2c5caa9c` plus this PR (Linux x86_64,
Rust `nightly-2026-05-01`, verify-rust-std `3211836afd7`, Bitwuzla 0.9.1 and Z3
4.13 built in this run; CaDiCaL for Bitwuzla came from `git clone`, as the
archive URL returns HTTP 403), `esbmc main.rs` and `esbmc --z3 main.rs`, 3 jobs,
120 s and 6 GB per crate. `scripts/vrs/ch26_harnesses.py` writes 61 crates over
`Rc` and `Weak` for three payload types (`u8`, `u32`, `i64`): `new`, `clone`,
`try_unwrap`, `into_inner`, `get_mut`, `downgrade`/`upgrade`, `as_ptr`,
`into_raw`/`from_raw`, `increment`/`decrement_strong_count`,
`Weak::into_raw`/`from_raw`, `default`, `pin`, `ptr_eq`, `new_uninit`, plus
`from(&[T])`, `from(Vec)`, `from(Box)`, `new_cyclic`, `downcast`, `make_mut`
and `unwrap_or_clone` on `u8`. The harnesses call alloc's functions; no code is
copied. They are not Kani's `proof_for_contract` harnesses and carry no
contracts; CBMC was not run, so "expected" is the method's documented
behaviour (a `_fail` crate violates a precondition or asserts a wrong value).
These are all-input proofs for the payloads listed, for one allocation.

| Result (61 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 40 (65.6%) | 52 (85.2%) | 52 (85.2%) |
| wrong verdict | 0 | 0 | 0 |
| rejected by the frontend | 21 | 9 | 9 |

Times: 0.1 to 1 s each. First stopping constructs left (9): `Rc::assume_init`
after `new_uninit` (3, `unsupported Rust unsafe call`), `Rc<[T]>` from a slice or
`Vec` (2) and `Rc<dyn Any>` (1) as locals, `Rc::from(Box)` (core `ptr/mod.rs`
call, 1), `new_cyclic` (local type, 1), `make_mut` (alloc `rc.rs:2246`, 1).

**What this PR changes.** The crate's `unsafe` code may call `Rc::from_raw`,
`increment_strong_count`, `decrement_strong_count` and `rc::Weak::from_raw` of a
sized `T`. alloc's bodies run, preceded by a check that the pointer is the data
pointer of an `RcInner<T>` heap allocation (size 24 for `u32`, offset 16;
`Weak::new`'s `usize::MAX` accepted). Without it a pointer into an array
verified SUCCESSFUL (alloc's `byte_sub` landed inside the array and the count
read its bytes); with it that program is FAILED. Not checked: that the heap
object is an `Rc` and not another object of the same size and layout, and the
challenge's assumption that a strong count is not decremented below one.
Fixtures: `unsafe_rc_*` (13, pass and `_fail` pairs for each method, a
dangling `Weak`, a pointer to a stack object, to an array element, two leaks, a
use-after-free). 1009 of 1009 `rust-frontend` fixtures pass under Bitwuzla and
under `--z3`. Reverting the driver change makes all 13 fail; disabling
only the check makes `unsafe_rc_from_raw_interior_fail` and
`unsafe_rc_from_raw_foreign_fail` fail. The native oracle agrees on 10 of 13:
`unsafe_rc_from_raw_foreign_fail` crashes natively with SIGSEGV (the oracle
expects a property message), and `unsafe_rc_from_raw_interior_fail` and
`unsafe_rc_decrement_strong_count_uaf_fail` are undefined behaviour with no
native symptom. Kani not run.

**What a submission would need.** As for Challenge 30: contracts on the
functions in `alloc::rc` passing the ESBMC `--binary` workflow; these are
native-frontend harnesses on the real library, evidence and not a submission.

Next by the ranking: `Rc::new_uninit` with `assume_init` (3), `Rc<[T]>`
from slices (2), then Challenge 27 (`Arc`), which shares the shape.

### Challenge 27 (`Arc`): `from_raw` family (PR vrs/arc-raw-pointers)

Measured 2026-12-21 on ESBMC master `986e17c24a` plus this PR (Linux x86_64,
Rust `nightly-2026-05-01`, Z3 4.13 from Ubuntu 24.04 packages, LLVM 18),
`esbmc --z3 main.rs`, one job, 100 to 120 s per crate. **Z3 only**: Bitwuzla was
not built in this run (CaDiCaL archive HTTP 403), so the PR stays a draft.
`scripts/vrs/ch27_harnesses.py` is `ch26_harnesses.py` over `Arc` and
`sync::Weak` (61 crates, payloads `u8`, `u32`, `i64`); alloc's bodies run, no
code is copied. They are not Kani's `proof_for_contract` harnesses and carry no
contracts; CBMC was not run, so "expected" is the method's documented behaviour
(a `_fail` crate violates a precondition or asserts a wrong value). All-input
proofs for one allocation.

| Result (61 crates) | Master | This PR, Z3 |
|---|---|---|
| expected verdict | 37 (60.7%) | 46 (75.4%) |
| wrong verdict | 0 | 0 |
| rejected by the frontend | 24 | 15 |

First stopping constructs left (15): `Arc::downgrade` (3) and `sync::Weak::upgrade`
and the `Weak` round trip (3), which are deliberately not lowered (a weak
compare-exchange retry loop, COVERAGE.md); `Arc::new_uninit` with `assume_init`
(3, `unsupported Rust unsafe call`); `Arc<[T]>` from a slice or `Vec` (2) and
`Arc<dyn Any + Send + Sync>` (1) as local types; `Arc::from(Box)` and `make_mut`
(alloc `sync.rs:2183`, 2); `new_cyclic` (local type, 1).

**What this PR changes.** `Arc::from_raw`, `increment_strong_count`,
`decrement_strong_count` and `sync::Weak::from_raw` of a sized `T` are admitted
in the crate's `unsafe` code, with the `rc_raw` check of the `Rc` PR:
`ArcInner<T>` is `repr(C)` with two counts before the value, as `RcInner<T>`.
The path filter for alloc items now accepts `alloc::sync::` (alloc's private
`sync::data_offset` prints so; `rc::data_offset` prints as `std::rc::`), without
which `from_raw` stopped at `data_offset`. The assertion text is "Rc or Arc
allocation" and the two `unsafe_rc_*` descriptors follow. GOTO excerpt
(`unsafe_arc_from_raw_pass`): `ASSERT DYNAMIC_SIZE(_10) == 24 &&
POINTER_OFFSET(_10) == 16 || (unsigned long)_10 == 0xFFFF...FFFF` before
`FUNCTION_CALL a = Arc::<u32>::from_raw(_10)`.

Fixtures: 12 `unsafe_arc_*` (the `unsafe_rc_*` set ported, minus the two that
need `downgrade`, plus `unsafe_arc_weak_from_raw_foreign_fail`). Z3: all 12 and
the 13 `unsafe_rc_*` pass; the full `rust-frontend` directory (1033 fixtures)
passes except `binary_heap_concrete_{pass,fail}`, which exceed 120 s under Z3 in
this container (the ledger already lists the Z3 cost of the heap fixtures;
they are not touched by this change, not re-run on master). Bitwuzla: not run.
Mutation: replacing the assertion by `true` makes `unsafe_arc_from_raw_foreign_fail`,
`unsafe_arc_from_raw_interior_fail` and `unsafe_arc_weak_from_raw_foreign_fail`
fail; reverting the driver change makes every `Arc::from_raw` fixture stop at
the unsafe-call rejection. Native oracle: 8 of 12 agree; the four others
(`foreign` SIGSEGV natively, `interior`, `uaf`, `weak foreign`) are undefined
behaviour with no native-panic symptom, as for the `Rc` fixtures. Kani not run.
Not checked: that the heap object is an `Arc` and not another object of the
same size and layout; the strong count's lower bound.

**What a submission would need.** As for Challenge 26: contracts on the
functions in `alloc::sync` passing the ESBMC `--binary` workflow; these are
native-frontend harnesses on the real library, evidence and not a submission.
Nothing was opened on verify-rust-std.

Next by the ranking: `new_uninit`/`assume_init` for `Rc` and `Arc` (6),
`Rc<[T]>`/`Arc<[T]>` from slices (4), then `Arc::downgrade`/`upgrade`
(6 crates in each of Ch26 and Ch27) if a sound retry-free lowering of the weak
compare-exchange exists.

### Challenge 29 (`Box`): `into_raw` and `from_raw` (PR vrs/box-raw-pointers)

Measured 2026-12-21 on ESBMC master `986e17c24` plus this PR (version 8.9.0,
Linux x86_64, Rust `nightly-2026-05-01`, verify-rust-std `3211836afd7`,
Bitwuzla 0.9.0 and Z3 built in this run; CaDiCaL for Bitwuzla came from
`git clone`, the archive URL returns HTTP 403), `esbmc main.rs` and
`esbmc --z3 main.rs`, 3 jobs, 120 s per crate. Chosen by evidence: of the
challenges not yet measured natively, Ch29 needed the fewest new constructs
(`Box` is already lowered); the first probe stopped at the `alloc` allow-list
(`lowerable`), not at a missing construct. `scripts/vrs/ch29_harnesses.py`
writes 65 crates over `Box` (payloads `u8`, `u32`, `i64`; slices on `u8` and
`u32`): `new`, `into_raw`/`from_raw`, `from_non_null`, `leak`, `default`,
`clone`, `pin`/`into_pin`, `new_uninit`/`new_zeroed` (and the slice forms),
`write`, `assume_init`, `from(&[T])`, `into_array`, `Box<str>`, `downcast`,
`ThinBox`. alloc's bodies run; nothing is copied. They are not Kani's
`proof_for_contract` harnesses and carry no contracts; CBMC was not run, so
"expected" is the documented behaviour (a `_fail` crate violates a
precondition or asserts a wrong value). All-input proofs for one allocation.

| Result (65 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 6 (9.2%) | 24 (36.9%) | 24 (36.9%) |
| wrong verdict | 0 | 0 | 0 |
| rejected by the frontend | 59 | 41 | 41 |

Times 0.1 to 1 s each. New: `into_raw`/`from_raw` (3 payloads), the
`from_raw` of a stack object, of a pointer into an array and of an already
freed box (`_fail`, 3 payloads each pair), `leak` (3), `Box::pin` and
`into_pin` (6). First stopping constructs left (41): `Box::new_zeroed`,
`new_uninit` + `write` (the `Box<MaybeUninit<T>>` methods, 6 plus 2 unsafe
`assume_init` calls), `Box::default` (3), `clone` (3), `from(&[T])` (2),
`Box<[T]>::clone` (2), `Box<str>` (4), `new_uninit_slice` and
`new_zeroed_slice` (4), `Box::from(T)` (1), `Box<[T]>::try_into` array (4, core
`convert/mod.rs:820`), `downcast` (2, `Box<dyn Any>` local), `from_non_null`
(3, unstable feature `box_vec_non_null` not in `-Zallow-features`),
`into_boxed_slice` (3, the harness is wrong: no such method on `Box<T>` in this
toolchain) and `ThinBox` (1, feature `thin_box` not allowed).

**What this PR changes.** `Box::into_raw`, `into_raw_with_allocator`,
`from_raw_in`, `leak`, `into_pin`, `Box::pin`, `Deref`/`DerefMut` of a box and
`From<Box<T>> for Pin<Box<T>>` are admitted from alloc (global allocator; their
bodies run). The crate's `unsafe` code may call `Box::from_raw` of a sized `T`,
preceded by a new `box_raw` statement that asserts, per the function's safety
contract (the pointer came from the global allocator with `T`'s layout and is
not freed): the pointer is in a dynamic object (`__ESBMC_is_dynamic`), the
object is live (`VALID_OBJECT`), its size is `size_of::<T>()` and the offset is
zero. A zero-sized `T` is not checked. In the crate's own body rustc emits a
null-pointer check on `*box` that transmutes the `NonNull` inside the box to a
raw pointer; that retyping of a single-field wrapper to its field is now
allowed under `unsafe` (it was rejected as `transmute in the crate`). GOTO
excerpt (`unsafe_box_into_raw_from_raw_pass`, `--goto-functions-only`):

```
ASSERT is_dynamic[POINTER_OBJECT(_6)] && VALID_OBJECT(_6)
       && (unsigned long int)(DYNAMIC_SIZE(_6)) == 4
       && (unsigned long int)(POINTER_OFFSET(_6)) == 0 // the pointer is not the start of a heap allocation of the box's size
FUNCTION_CALL:  b=rust::std::boxed::Box::<u32>::from_raw(_6)
```

A first version without the `is_dynamic` conjunct read SUCCESSFUL for a pointer
to a stack `u32` passed to `from_raw` and then `mem::forget`: `DYNAMIC_SIZE` of a
named object is its size, so size and offset alone accept it. Fixtures:
`unsafe_box_*` (12: pass and `_fail` pairs for `into_raw`/`from_raw`, `leak`,
`pin`, and `_fail` for a stack pointer, a pointer into an array, an array of
the wrong size, a freed box, a double `from_raw`, an unreleased `into_raw`).
All 1033 `rust-frontend` directories were run under Bitwuzla and Z3 with
4 jobs: 1029 pass under each; not passing: `oracle` (not a fixture),
`binary_heap_concrete_{pass,fail}` under Z3 (over the 45 s budget, 100 s without
verdict; known, see Challenge 31), `memrchr_rfind_pass` and `string_from_pass`
(time out only under 4-job load, 44 s and 3 s to 88 s when run alone).
**Gate not met: those two heap fixtures do not pass under `--z3` in the CI
budget; they do not use the code this PR changes.** Mutation: making `box_raw`
a no-op makes `unsafe_box_from_raw_{stack,interior,size,freed}_fail` fail and
the other eight fixtures still pass; before this PR all 12 stopped at the
allow-list. The native oracle agrees on 7 of 12: the four pointer-check
fixtures are undefined behaviour with no native symptom (the process exits
normally) and `unsafe_box_from_raw_twice_fail` aborts natively with a double
free (SIGABRT) where the oracle expects a panic. Kani not run. Coverage
unmeasured (Rust and 24 lines of C++ added).

**Not checked.** The layout's alignment (dynamic objects are aligned) and that
the heap object was allocated by `Box` and not by another allocation of the same
size; `from_raw_in` of another allocator, `from_non_null` (unstable feature) and
the `MaybeUninit` methods (`assume_init` needs initialisation checking, which the
frontend does not model) stay rejected.

**What a submission would need.** As for Challenge 30: contracts on the
functions in `alloc::boxed` passing the ESBMC `--binary` workflow; these are
native-frontend harnesses on the real library, evidence and not a submission.

Next by the ranking: `Box::default` and `clone` (6), the `Box<MaybeUninit<T>>`
`write`/`new_uninit` forms (6), `Box<str>` and `Box<[T]>` constructors (10).

### Challenge 25 (`VecDeque`): harnesses measured (PR vrs/vecdeque-methods)

Measured 2026-12-21 on ESBMC master `77c0f879f` plus this PR (version 8.9.0,
Linux x86_64, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3,
verify-rust-std `670550ea1d32` for the challenge text only: the harnesses run
alloc's MIR from the pinned toolchain, nothing is copied), `esbmc main.rs` and
`esbmc --z3 main.rs`, 120 s per crate, 3 jobs. Challenge 25 is open (tracking
issue #286). Chosen by evidence: `VecDeque` is already lowered from alloc's MIR
and the challenge's second table is public methods, so a probe shows which
constructs stand in the way. `scripts/vrs/ch25_harnesses.py` writes 70 crates
(35 per queue layout: built with `push_back`, and with `push_front` so the ring
wraps) over a `VecDeque<u8>` of 3 nondeterministic elements: `get`, `get_mut`,
`swap`, `truncate`, `make_contiguous`, `as_slices`, `as_mut_slices`,
`rotate_left`, `rotate_right`, `insert`, `remove`, `split_off`, `append`,
`retain_mut`, `resize_with`, `reserve`, `reserve_exact`, `try_reserve`,
`shrink_to`, `drain`, `range`, `iter`, `pop_*` and growth from capacity 1; each
has a pass crate and, for most, a `_fail` crate (wrong value, or a violated
precondition such as an index past the end). The challenge's unsafe helpers
(`push_unchecked`, `buffer_read`, `buffer_write`, `copy`, `wrap_copy`,
`copy_slice`, `write_iter`, `handle_capacity_increase`, ...) are private; they
run when these methods call them, with their `assert_unsafe_precondition!` and
the frontend's pointer checks, but they are not harnessed separately. These are
not Kani's `proof_for_contract` harnesses and carry no contracts; CBMC was not
run, so "expected" is the documented behaviour. **Bounded evidence:** the
challenge requires unbounded verification for a generic `T`; every crate has 3
elements of `u8`, so no result solves the challenge.

| Result (70 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 64 (91.4%) | 70 (100%) | 70 (100%) |
| wrong verdict | 0 | 0 | 0 |
| rejected by the frontend | 2 (`drain`, `drain_pf`) | 0 | 0 |
| no verdict in 120 s | 4 (`retain_mut` family) | 0 (with `--incremental-bmc`) | 0 (with `--incremental-bmc`) |

On master 64 of 70 read as expected, 2 are rejected and 4 do not finish. Times: 0.2 to 0.8 s per crate for the 66 plain
crates under both solvers. The four `retain_mut` crates do not terminate under
plain BMC: the first loop of `retain_mut` leaves `cur` symbolic, so the second
loop's bound is unknown to symex and it unwinds without limit (the `Vec` of a
nondet length limitation in COVERAGE.md). With `--incremental-bmc --max-k-step
10` they finish through the forward condition at k = 4: 1.1 to 3.2 s
(Bitwuzla) and 1.9 to 13.5 s (Z3); the forward condition means all paths were
unwound, so the result holds for these 3 elements.

**Stopping construct.** `VecDeque::drain`'s drop calls
`join_head_and_tail_wrapping`, a function nested in the body of `DropGuard::drop`
(`drain.rs:189`). The allow-list admitted the methods of `VecDeque` and
`BinaryHeap` by their impl's type, so a free `fn` item inside such a method was
rejected (`unsupported Rust call ... in alloc code`). It is now admitted when
its path is inside those modules and its parent is a function.

Native check: all 70 crates compile with the pinned rustc against
`oracle/esbmc.rs`; each pass crate ran 8 to 20 seeded inputs without a panic and
each `_fail` crate panics on its seeds (`retain_mut_fail`: 18 of 20, the rest
draw only elements above 100). The four new fixtures agree with the oracle (14096 runs
each for the pass fixtures) and with Kani 0.68.0 (4 of 4 agree, `oracle/run_oracle.py --kani`).

Re-run after merging master (`343337630`): 70 of 70 crates again as expected
under Bitwuzla (at most 3.2 s) and Z3 (at most 16.8 s; the `retain_mut` family
with the flags above); 1067 of 1069 fixtures pass under each solver with
`--modes CORE` (4 jobs, 120 s), the other two being the `THOROUGH`
`binary_heap_concrete_{pass,fail}`, which give the expected verdict under both
solvers when run on their own. With master's `driver.rs` the four new fixtures
fail (rejected).

**Not covered.** `VecDeque` of a type with drop glue or of a generic `T`, more
than 3 elements, `extend`, `iter_mut`, `range_mut`, `try_reserve_exact`,
`rotate_*_inner`, `from_contiguous_raw_parts_in` (private), `abort_shrink`
(private), Kani's contracts as such.

**What a submission would need.** As for Challenge 30: contracts on the
functions in `alloc::collections::vec_deque` passing the ESBMC `--binary`
workflow, unbounded and generic in `T`. These crates are native-frontend
harnesses on the real library; evidence, not a submission.

Next by the ranking: `Vec` (Ch23, Ch24) and `RawVec` (Ch19), unmeasured natively; `String` (Ch10) with the frontend's `Vec`/`String` support.

### Challenge 29 (`Box`): `default`, `clone` and `Box::write` (PR vrs/box-uninit-default-clone)

Measured 2026-12-21 on ESBMC master `a18345653` plus this PR (version 8.9.0,
Linux x86_64, Rust `nightly-2026-05-01`, verify-rust-std `3211836afd7`,
Bitwuzla 0.9.0 and Z3 built in this run; CaDiCaL for Bitwuzla came from `git
clone`, the archive URL returns HTTP 403), `esbmc main.rs` and `esbmc --z3
main.rs`, 2 jobs, 120 s per crate. `scripts/vrs/ch29_harnesses.py` now writes 74
crates (65 as before; the `clone` crates check distinctness by writing through
the clone, because `ptr::eq` of two objects fails the different-object
comparison assertion, and `default`, `clone` and `new_uninit` + `Box::write`
gained `_fail` crates). alloc's bodies run; nothing is copied. Not Kani's
harnesses, no contracts, CBMC not run: "expected" is the documented behaviour.
All-input proofs for one allocation.

| Result (74 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 24 (32.4%) | 42 (56.8%) | 42 (56.8%) |
| wrong verdict | 0 | 0 | 0 |
| rejected by the frontend | 50 | 32 | 32 |

Times 0.1 to 1 s each. New: `Box::default` (3 payloads, pass and `_fail`),
`Box::clone` (3, pass and `_fail`), `Box::write` after `new_uninit` (3, pass and
`_fail`). Left (32), by first stopping construct: `assume_init` called from the
crate (3 `new_uninit_assume_init`), `new_zeroed` (3), `new_zeroed_slice` and
`new_uninit_slice` (4), `Box<[T]>`/`Box<str>` clone, default, from and
`into_bytes` (7), `try_into`/`into_array` (4), `from_non_null` (3),
`into_boxed_slice` (3, the harness is wrong: no such method on `Box<T>`),
`downcast` (2), `Box::from(T)` (1), `ThinBox` (1).

**What this PR changes.** `Box::write` (on `Box<MaybeUninit<T>>`),
`<Box<T> as Default>::default`, `<Box<T, A> as Clone>::clone`, `new_uninit_in`
and `try_new_uninit_in` are admitted from alloc for a sized `T` and the global
allocator. Each initialises the box before alloc's `assume_init`, so no
uninitialised read follows. GOTO excerpt (`box_clone_user_pass`,
`--goto-functions-only`): `b=<Box<Counter> as Clone>::clone(_9)` calls
`boxed=Box::<Counter>::new_uninit_in(_3)` and `<Counter as CopySpec>::clone_one(_6, self)`,
whose body is `src=<Counter as Clone>::clone(..); ASSIGN *dst=src;` (the user's
`clone` runs, then a write through the new allocation, with the dereference
checks). Fixtures (17): `box_default_{pass,fail,user_pass,user_fail,leak_pass,leak_fail}`,
`box_clone_{pass,fail,alias_fail,user_pass,user_fail,leak_pass,leak_fail}`,
`box_init_write_{pass,fail}` and the two `unsupported_box_*` that pin what stays
rejected. All 1061 `rust-frontend` directories, after merging master (`b5ce3ac01`),
under Bitwuzla and under `--z3` (4 jobs): 1059 pass under each; the other two are
`binary_heap_concrete_{pass,fail}`, which the `--modes CORE` runner skips (their
`test.desc` is `THOROUGH`; exit 10 in 0.06 s; unchanged). Before the merge,
`string_from_pass` timed out under `--z3` with 4 jobs and passed alone (3 s
Bitwuzla, 85 s Z3). Mutation: removing `box_init_item` from
`lowerable` makes the nine tested pass and `_fail` fixtures fail (rejected). The
native oracle agrees on all 15 run-time fixtures; `box_default_leak_fail` needed a
non-inlined `leak()` followed by a stack-scribbling call before LeakSanitizer
saw the leak natively (a constant-folded or stack-reachable pointer reads as no
leak). Kani 0.68.0 (`--kani` oracle) agrees on the 13 fixtures it can check (the
two leak `_fail` fixtures have no Kani leak check). No C++ added: coverage not
applicable.

**Not admitted, and why.** `Box::assume_init` called from the crate: the
frontend does not track initialisation, so `Box::<u32>::new_uninit()` followed by
`assume_init` and a read would verify with a nondeterministic value instead of
failing as undefined behaviour. `new_zeroed` would need the same call. Both stay
rejected (`unsupported_box_assume_init`, `unsupported_box_new_zeroed`). Superseded
2026-12-30: PR vrs/box-rc-assume-init, last entry, admits both.

**What a submission would need.** As for Challenge 30: contracts on the
functions in `alloc::boxed` passing the ESBMC `--binary` workflow; these are
native-frontend harnesses on the real library, evidence and not a submission.

Next by the ranking: `Box<[T]>`/`Box<str>` clone, default and `from` (7), the
`new_uninit_slice` and `new_zeroed_slice` forms (4), then initialisation
tracking for `assume_init` (6 crates).

### Challenge 24 (`Vec` part 2): harnesses measured (PR vrs/fix-12755-vec-collect)

Measured 2026-12-21 on ESBMC master `adcc597a9` plus this PR (version 8.9.0,
Linux x86_64, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3,
verify-rust-std `e7675c71520` for the challenge text only: the harnesses run
alloc's MIR from the pinned toolchain, nothing is copied), 4 jobs.
Challenge 24 is open (tracking issue #285). Chosen by evidence: Ch10, Ch23 and
Ch24 were the open challenges the last entry left unmeasured with `Vec` already
lowered, and esbmc#12731 claims `Vec::remove` and `swap_remove`, which Ch23 needs.

`scripts/vrs/ch24_harnesses.py` writes 94 crates over a `Vec` of 3
nondeterministic elements (`u8` and `u32`; `from_elem` on `u8`, `i8` and `()`):
47 pass crates, each with a `_fail` twin. The listed functions are reached
through the public API that calls them (`nth` for `advance_by`, `zip` for
`__iterator_get_unchecked`, in-place `collect` for
`forget_allocation_drop_remaining`). They are not Kani's `proof_for_contract`
harnesses and carry no contracts. **Bounded evidence:** the challenge requires
arbitrary length and a generic `T`, so no result solves it. Reference verdicts:
Kani 0.68.0 (CBMC, `#[kani::unwind(6)]`) on the same crates gives the expected verdict
on 94 of 94.

| Result (94 crates), against Kani | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| same verdict, plain BMC | 62 (66.0%) | 78 (83.0%) | 78 (83.0%) |
| same verdict, only with `--incremental-bmc` | 8 (8.5%) | 16 (17.0%) | 16 (17.0%) |
| different verdict | 0 | 0 | 0 |
| rejected or crashed | 24 (25.5%) | 0 | 0 |

First stopping construct on master (24): the crash esbmc#12755 on a closure of an
alloc body (`extend_map`, `from_iter_range_map`, 8), the overlapping `ptr::copy` in
`from_iter` (`from_iter_into_iter`, `from_iter_advanced`, 8), `ExtractIf` (4), and
the fn pointer constant naming `from_iter_in_place` (`collect_in_place`, 4). Plain
runs take at most 0.8 s. The 16 crates of the second row (`fold`,
`try_fold`, `collect_in_place`, `from_iter_advanced`) do not terminate under plain
BMC; with `--incremental-bmc --max-k-step 8` they take at most 2.4 s, and the
passing ones are decided by the forward condition, so the result holds for these 3
elements.

**Fixtures.** 13 with a verdict and one rejection (COVERAGE.md, "Vec from iterators
increment"). All 1082 `rust-frontend` fixtures pass under Bitwuzla and under Z3
(120 s, 4 jobs, `CORE` and `THOROUGH`); `chars_count_nondet_fail` and `memrchr_rfind_pass` exceeded
the cap under Z3 while a build was running and pass in 57 s and 56 s without it.

**Cause of the 16.** The exit test of a `vec::IntoIter` loop compares
`(usize)p` with `(usize)(p + n)`. For a buffer from `vec![]`, `p` sits behind
nested pointer casts and the expression simplifier does not fold the comparison, so
symex unwinds without bound. `for x in vec![1u8, 2, 3]` is enough to show it.

**Found on the way.** `Vec::<()>::push` is reported as an out-of-bounds access on
master (esbmc#12758, a false alarm, not fixed here).

**Not covered.** `next_chunk` (unstable `iter_next_chunk`, not in
`-Zallow-features`), `into_vecdeque` beyond `collect::<VecDeque<_>>()`, elements
with drop glue, `extract_if` and partly consumed `collect` of non-integer
elements (rejected).

**What a submission would need.** As for Challenge 30: contracts on the
functions in `alloc::vec` passing the ESBMC `--binary` workflow, unbounded and
generic in `T`. These crates are evidence, not a submission.

Next by the ranking: fold the pointer comparison above (16 crates here, and every
`for` loop over a `Vec`; shared code, so it needs an SV-COMP run); then `Vec`
part 1 (Ch23) once esbmc#12731 lands, and `String` (Ch10), both unmeasured.

### Challenge 23 (`Vec` part 1): harnesses measured (PR vrs/fix-12779-vec-spare-capacity)

Measured 2026-12-22 on ESBMC master `f88674af3` plus this PR (version 8.9.0,
Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3,
verify-rust-std `04af94553731` for the challenge text only: the harnesses run
alloc's MIR from the pinned toolchain, nothing is copied; the commit moved from
`e7675c71520` because the checkout is a fresh clone of main). 4 jobs, 30 s each.
Challenge 23 is open (tracking issue #284). Chosen as the next increment of the
Ch24 entry: `Vec::remove` and `swap_remove` have landed.

`scripts/vrs/ch23_harnesses.py` writes 112 crates over a `Vec` of 3
nondeterministic elements (`u8` and `u32`): 56 pass crates, each with a `_fail`
twin. Private functions are reached through the public API that calls them
(`append` for `append_elements`, `extend_from_within` for
`spec_extend_from_within` and `split_at_spare_mut_with_len`, `resize` for
`extend_with`). They are not Kani's `proof_for_contract` harnesses and carry no
contracts. **Bounded evidence:** the challenge requires arbitrary length and a
generic `T`, so no result solves it. Reference verdicts: Kani 0.68.0 (CBMC
6.11.0, `#[kani::unwind(6)]`) on the same crates gives the expected verdict on
112 of 112.

| Result (112 crates), against Kani | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| same verdict, plain BMC | 72 (64.3%) | 80 (71.4%) | 80 (71.4%) |
| same verdict, only with `--incremental-bmc --max-k-step 8` | 0 | 8 (7.1%) | 8 (7.1%) |
| different verdict | 0 | 0 | 0 |
| unmodelled copy (fails closed at `copy_nonoverlapping is not modelled`) | 8 (7.1%) | 0 | 0 |
| rejected by the frontend | 32 (28.6%) | 24 (21.4%) | 24 (21.4%) |

Plain runs take at most 1.8 s, the 8 incremental ones (`retain_mut`, `dedup_by`)
at most 4.3 s; those 8 do not terminate under plain BMC. The passing ones are
decided by the forward condition, so they hold for these 3 elements.

First stopping construct, 4 crates each:

| Function | Stops at |
|---|---|
| `spare_capacity_mut`, `extend_from_within` (fixed here) | `raw pointer aggregate type mismatch` (esbmc#12779) |
| `insert` | `ptr::copy` in `insert_mut` (claimed by esbmc#12793) |
| `drain` | call to `Vec::drain` in the crate |
| `split_off` | call to its `assert_failed` helper (`vec/mod.rs:3093`) |
| `into_boxed_slice` | `transmute` of a wide pointer in `NonNull::<[T]>::new_unchecked` (`non_null.rs:238`) |
| `try_from` | call to `<[T; N]>::try_from(Vec<T>)` in the crate |
| `from_raw_parts` | `unsafe` call to `Vec::from_raw_parts` in the crate |

**Not covered.** `from_nonnull` and `from_nonnull_in` (`from_parts` and
`from_parts_in` in the pinned toolchain), `into_raw_parts_with_alloc`,
`push_within_capacity` and the public `split_at_spare_mut` need unstable features
that are not in `-Zallow-features`; elements with drop glue.

**Limits found.** `extend_from_within(..n)` with a nondeterministic `n` does not
terminate under plain BMC: the reallocated buffer has a symbolic size, so
`memcpy` runs its byte loop. `--incremental-bmc` decides it; with `n <= 2` and an
assertion on both copied bytes Z3 gives no verdict in 120 s (Bitwuzla does), so
the fixture uses `n <= 1`.

**Found on the way, both on master too and not fixed here.** A read of an
uninitialised `Vec` element is not reported (esbmc#12850), so no SUCCESSFUL above
excludes uninitialised reads, which the challenge requires. A valid read from a
`Vec` of an enum with payloads is a false alarm (esbmc#12851).

**What a submission would need.** As for Challenge 24: contracts on the functions
in `alloc::vec` passing the ESBMC `--binary` workflow, unbounded and generic in
`T`. These crates are evidence, not a submission.

Next by the ranking (each blocks 4 crates): `split_off` (its helper has the shape
of `remove`'s, and its copy the shape of `append_elements`'), then
`Vec::from_raw_parts` with its allocation contract asserted, then `drain`.

### Native frontend: accesses of `()` through a pointer (esbmc#12758)

Status: done in this PR (`vrs/fix-12758-vec-unit-push`, esbmc#12765). Chosen by
the rule that a wrong verdict outranks a missing feature: `push`, `pop` and
indexing are Ch23 (`Vec` part 1) targets and that challenge asks for a generic
`T`, which includes zero-sized types.

Measured 2026-12-22 on ESBMC master `b28599600` plus this PR (version 8.9.0,
Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Z3 4.13.3, Bitwuzla 0.9.0 built
outside CMake from `git clone` of Bitwuzla 0.9.0 and CaDiCaL rel-2.1.2), `esbmc
main.rs` and `esbmc --z3 main.rs`. Kani 0.68.0 is the reference verdict.

| Program | Kani | Before (both solvers) | After (both solvers) |
|---|---|---|---|
| `Vec<()>`: `push`, `pop`, indexing, `v[0] = ()` | SUCCESSFUL | FAILED (`array bounds violated`) | SUCCESSFUL |
| `Vec` of `((), ())`, `[(); 2]`, `struct W(())`: `push`, `pop` | SUCCESSFUL | FAILED, same claim | SUCCESSFUL |
| `ptr::null_mut::<()>()`: `write`, `read` | SUCCESSFUL | FAILED (`NULL pointer`) | SUCCESSFUL |
| `Vec<()>`: index equal to the length | FAILED (index) | FAILED (wrong claim) | FAILED (`index out of bounds`) |
| `&*p` of a null `*mut ()` | FAILED | FAILED | FAILED |
| `*r` and `*r = ()` through a null `&()` or `&mut ()` (made by a pointer cast) | FAILED with `-Z valid-value-checks`, SUCCESSFUL without | FAILED | FAILED (`null reference or box`) |
| write one past the end of `[(u8, ()); 2]` | FAILED | FAILED | FAILED |
| `vec![(); 4]`; `VecDeque<()>` `push_*` and `pop_front` | SUCCESSFUL | rejected | rejected |
| `<*mut ()>::as_ref` of null, asserted `Some` | FAILED | rejected | rejected |

Every address is valid for an access of size zero (`core::ptr`, "Safety"), but
the frontend gives `()` one byte. The driver now reads such a pointee, or a field
of it, as its zero-sized constant and writes it to a local, when the whole pointee
has size 0, alignment 1, holds a `()` and is inhabited. A reference or a box is
never null, so an access through one first asserts that (new `non_null` op;
without it a null `&()` read SUCCESSFUL). `()` still occupies a byte inside larger
types (esbmc#12622 stays open).

Ten fixtures: `vec_unit_{pass,len_fail,index_fail,collect_pass,collect_fail}`,
`unsafe_unit_{ptr_pass,ref_null_fail,field_ptr_end_fail,null_ref_fail,null_mut_ref_fail}`.
Mutation, both solvers: without the driver change `vec_unit_*`,
`unsafe_unit_ptr_pass` and `unsafe_unit_null_*` fail; without the size-0 condition
`unsafe_unit_field_ptr_end_fail` fails; without rustc's null assertion
`unsafe_unit_ref_null_fail` fails; without `non_null` both `unsafe_unit_null_*`
fail. The native oracle agrees with six; the two `unsafe_unit_null_*` are
undefined behaviour with no native symptom, which Kani 0.68.0 reports only with
`-Z valid-value-checks`. Kani agrees with the verdict of the other six (it words
three of the failing checks differently). Coverage of the 9 added
C++ lines: unmeasured. No challenge harness set was re-measured.

Re-run after merging master `446302405` (esbmc#12756, esbmc#12731 and esbmc#12748):
1136 of 1136 `rust-frontend` fixtures pass under Bitwuzla and under `--z3` (120 s,
`CORE` and `THOROUGH`), unit tests 982 of 982. `collect` and `extend` of a
`Vec<()>` now verify; `vec_unit_collect_{pass,fail}` pin that, fail with master's
driver under both solvers, and agree with the native oracle and Kani.
`Vec::<()>::remove` and `swap_remove` are rejected.

Re-run after merging master `d1597d7ef` (esbmc#12806 and esbmc#12807): 1178 of
1178 `rust-frontend` fixtures pass under Bitwuzla and under `--z3` (120 s, `CORE`;
`memrchr_rfind_pass` and, under Z3, `chars_count_nondet_fail` timed out while the
build shared the machine and pass alone in 55 to 64 s), unit tests 984 of 984.
With master's `src/rust-frontend` 8 of the 10 fixtures fail under both solvers, as
listed above. The native oracle agrees with 8 of 10; the other two are
`unsafe_unit_null_*`. `retain` and `dedup` of a `Vec<()>` now verify;
`spare_capacity_mut` and `extend_from_within` are rejected.
`Vec::<()>::append` of a non-empty vector is a false alarm (`array bounds
violated` in `append_elements`, both solvers, on master too; Kani and native
execution accept it): its `copy_nonoverlapping` copies a byte per `()`
(esbmc#12914).

**Limits.** Reading `[(); N]` through a pointer builds an `N`-element constant
(1 s for N = 100,000; N = 10,000,000 runs out of memory). A zero-sized type of
alignment above 1 that holds a `()` still gives the false alarm. The null check
of a `Box<()>` has no fixture: the program that forms a null box stops at the
crash below.

**Found on the way, not fixed (esbmc#12794).** ESBMC crashes on a read of a
pointer through a one-field struct, on master too: Bitwuzla SIGSEGV in
`bitwuzla_convt::mk_eq`, `--z3` `Sorts (_ BitVec 64) and struct_type_tag-W are
incompatible`. Native execution and Kani accept the program; the C equivalent
verifies.

```rust
#[repr(transparent)]
struct W(*mut u8);
fn main() {
    let mut x = 5u8;
    let p: *mut u8 = &raw mut x;
    let w = unsafe { (&p as *const *mut u8 as *const W).read() };
    assert!(unsafe { *w.0 } == 5);
}
```

Next by priority: the crash esbmc#12794 (esbmc#12805 is open for it), then the
`append` false alarm esbmc#12914, then `vec![(); n]` and `VecDeque<()>`.

### Native frontend: rustc's layout for structs and enums (esbmc#12851)

Status: merged 2026-12-23 (`vrs/fix-12851-rust-layout`, esbmc#12946) except for
the types COVERAGE.md excludes, mainly enums with a niche tag or a single variant,
so esbmc#12851 stays open. Chosen by the rule that a wrong
verdict outranks a missing feature: esbmc#12851 is a false proof, and Ch23 and Ch24
ask for a generic `T`, which includes enums and reordered structs. esbmc#12850
(reads of uninitialised memory) remains. After merging master `f32a1fe71`
(2026-12-23, LLVM 22.1.6, Z3 4.13.3) all 1308 `rust-frontend` fixtures pass under
Bitwuzla and under Z3 (120 s; `memrchr_rfind_pass` exceeded it once under Z3 on a
loaded machine and takes 67 s otherwise).

Measured 2026-12-22 on ESBMC 8.9.0, master `400349d15` plus this PR, Linux x86_64,
LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std
`a53917f2dab` (nothing is copied from it here). Kani 0.68.0 (CBMC 6.11.0) is the
reference.

| Program | Kani | Before (both solvers) | After (both solvers) |
|---|---|---|---|
| `enum { A(u32), B(u32) }`, `Option<u32>`: raw read past the end | FAILED | SUCCESSFUL | FAILED |
| `struct { a: u8, b: u32, c: u8 }`: raw read at byte 8 of 8 | FAILED | SUCCESSFUL | FAILED |
| `vec![E::C, E::B(b), E::A(a)]`, payloads `u8` and `u32`: indexing | SUCCESSFUL | FAILED (`array bounds violated`) | SUCCESSFUL |
| `struct { a: u8, b: u16, c: u8 }` transmuted to `[u8; 4]` and back | SUCCESSFUL | FAILED | SUCCESSFUL |
| `Option<&u32>` cast to `*const u64`, read past the end | FAILED | SUCCESSFUL | rejected |
| `vec![None, Some(I::B(2))]`, `I` an enum with a tag (niche) | not run | FAILED (false alarm) | FAILED (false alarm) |
| `Vec::push` of `enum One { Only }` (one variant, zero-sized in Rust) | not run | not run | FAILED (false alarm) |

Challenge harnesses: the 2950 crates of the 22 generators in `scripts/vrs/` for
Ch1, 2, 3, 6, 7, 9, 11, 12, 13, 14, 16, 17, 18, 20, 22, 23, 24, 25, 26, 27, 29 and 31,
plain `esbmc main.rs`, Bitwuzla, 12 s each, 4 jobs. This run
used commit `043bd6666` and its master `83354e930`, before the later fixes for
references to structs ending in a slice and for `dyn` tails:

| Result (2950 crates) | Master | This PR |
|---|---|---|
| expected verdict | 2499 (84.7%) | 2502 (84.8%) |
| wrong verdict | 0 | 0 |
| rejected | 156 (5.3%) | 156 (5.3%) |
| no verdict in 12 s | 295 (10.0%) | 292 (9.9%) |

The three crates that differ were over the limit on master; alone, both builds
decide them: `ch31/pop_order_3` in 22.0 s before and 1.6 s after,
`ch31/into_sorted_vec_3` in 9.9 s and 1.4 s, `ch2/write_bytes_u8` in 3.6 s and
3.9 s. Under Z3 commit `9496b6080` gives the same verdict as Bitwuzla on 526 of the
529 crates of Ch1, 2, 23, 24, 26, 27 and 29; three `ch2/write_bytes_*` exceed 12 s.
Many crates need `--incremental-bmc`, which this comparison did not use, so the
counts are below those of the challenges' own sections. Bounded evidence, as
stated there; no challenge is solved.

With it merged, the 238 crates of Ch23 and Ch24 give the verdicts of master's
frontend under Bitwuzla (12 s each), and the same ones under Z3: 200 (84.0%) as
expected, 26 (10.9%) rejected, 12 (5.0%) with no verdict in 12 s, none wrong. The
12 are `retain_mut` and `dedup_by`, which give the expected verdict under both
solvers with `--incremental-bmc --max-k-step 8`.

### Native frontend: a pointer accessed through a one-field struct (esbmc#12794)

Status: done in this PR (`vrs/fix-12794-pointer-newtype-read`, esbmc#12805).
Chosen by the rule that a crash, and above it a wrong verdict, outranks a
missing feature. `NonNull`, `Unique` and other `repr(transparent)` pointer
wrappers are one-field structs.

Measured 2026-12-22 on ESBMC master `f88674af3` plus this PR (version 8.9.0,
Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 from `git
clone`, Z3 4.13.3), `esbmc FILE` and `esbmc FILE --z3`. The two solvers agree on
every row; "crash" is a SIGSEGV or a sort error.

| Program, `p` a pointer, `W` a struct of one pointer | Native | Master | This PR |
|---|---|---|---|
| Rust: `(&raw const p as *const W).read()`, then `*w.0` | value of the pointee (Kani agrees) | crash | as native |
| Rust: `(&raw mut p as *mut W).write(W(&raw mut y))`, `*p = 7`, `assert!(y == old)` | fails (Kani agrees) | SUCCESSFUL | FAILED |
| Rust: the same write, then `*p.wrapping_add(i)` past the object | undefined behaviour (Kani fails the line) | SUCCESSFUL | FAILED (`array bounds violated`) |
| C: `struct { unsigned lo, hi; }` read from a pointer | runs | crash | SUCCESSFUL |
| C: struct of one `unsigned long` written over a pointer, stale-value assertion | fails | SUCCESSFUL | FAILED |
| C, two threads: `*(int **)&p = &y` against `seen = p` | can fail | SUCCESSFUL | FAILED |

Three causes, one commit each, all in shared code. (1) The solver layer did not
take a pointer apart when bitcasting it to a struct. (2) `reinterpret_scalar`
turned the written pointer into a bitcast of the struct, and the value set lost
its targets; accesses through it then had no check and no effect. (3) MPOR
recorded a shared pointer only under the object it points to, so a thread
redirecting it looked independent of one reading it. Fix (2) alone turned the
struct form of the race from FAILED into SUCCESSFUL; (3) is needed with it.

Fixtures: `unsafe_ptr_newtype_{read,write}_{pass,fail}`,
`unsafe_ptr_newtype_write_oob_fail`; `regression/esbmc/github_12794*` (6);
`regression/esbmc-unix/github_12794-race*` (3). Mutation: all read fixtures
crash without (1); all write fixtures change verdict without (2); `race_fail`
without (3), `race_cast_fail` on master. The native oracle and Kani 0.68.0 agree
on four of the five Rust fixtures; the fifth is undefined behaviour with no
native panic.

**Suites.** `rust-frontend`: 1131 of 1131 under Bitwuzla and under `--z3` (`CORE`
and `THOROUGH`, 120 s). Unit tests: 982 of 982. `esbmc-unix` (1472, Bitwuzla): no
verdict differs from master except the new fixtures. `esbmc` (4330) and
`esbmc-unix2` (188), Bitwuzla: no test passes on master and fails here; 19 `esbmc`
tests fail on both in this build and 44 are skipped. The three C suites were not
run under Z3; the new C fixtures were. Challenge 6 crates
(`scripts/vrs/ch6_harnesses.py`): 198 of 198 as expected on master and here,
both solvers. Coverage unmeasured.

Re-run after merging master `62c771e4b` (which includes esbmc#12866 and
esbmc#12793), Bitwuzla 0.9.0 and Z3: `rust-frontend` 1227 of 1227 under each
solver (120 s, 4 jobs), unit tests 985 of 985, the 14 new and 2 changed fixtures
under both. `esbmc-unix` (1496): all pass under Bitwuzla; under `--z3` 1493 pass,
one is skipped, and `github_2513_1` and `github_595` exceed 100 s (both also exceed
60 s with master's sources). About half of the Z3 run, 871 tests, used the previous
merge, `9ca12d2f0`. `esbmc` (4363) and `esbmc-unix2` (188) were run at `9ca12d2f0`
under Bitwuzla only: 15 `esbmc` tests fail, all because this build has no
Boolector, and fail the same way with master's sources. Mutation, both solvers:
with master's three source files every new or changed fixture tried fails except
`race_fail`, which guards against fix (2) without (3); `01_malloc_20` was not
tried. The native oracle agrees with the same four of the five Rust fixtures;
Kani was not re-run.

**Cost.** Cause (3) adds schedules when threads read a shared pointer that `main`
initialised: 362 to 603 in `github_6831_schedule_count` and 1312 to 2062 in
`01_malloc_20`, whose pinned counts change. Summed time over `esbmc-unix`, both
binaries run side by side: 1684 s to 1709 s. The effect on SV-COMP is not
measured; the PR carries `needs-svcomp-run`.

**Not fixed.** A pointer overwritten through a struct holding a union, an array or
two halves still loses its target, a false proof (esbmc#12813).

Re-run 2026-12-23 after merging master `a69eefc1d` (which includes esbmc#12946),
LLVM 22.1.6, Bitwuzla 0.9.0 and Z3 4.13.3: `rust-frontend` 1313 of 1313 under each
solver (120 s, 4 jobs), unit tests 985 of 985, the 9 new and 2 changed C fixtures
under both. Bitwuzla only: `esbmc-unix` 1496 of 1496; of `esbmc` (4385) 44 are skipped and 16 fail, 15
because this build has no Boolector and `github_11014_signed` at the 100 s limit
(alone 116 s, and 115 s without this PR's changes, SUCCESSFUL in both).

Re-run 2026-12-23 after merging master `bbd45d933` (which includes esbmc#13029),
LLVM 22.1.6, Bitwuzla 0.9.0 and Z3 4.13.3: `rust-frontend` 1341 of
1341 under each solver (120 s; `memrchr_rfind_pass` under Bitwuzla and
`chars_count_nondet_fail` under Z3 timed out while the build shared the machine and
pass in 46 s and 36 s without it), unit tests 985 of 985, the 9 new and 2 changed C
fixtures under both. Bitwuzla only: of `esbmc`, `esbmc-unix` and `function_contract`
(6408) 6348 pass, 44 are skipped, 15 `esbmc` tests fail because this build has no
Boolector, and the `FUTURE` test `github_4435` was stopped without a verdict. The 198
Ch6 crates give the expected verdict (Bitwuzla, 8 s). With master `ed7b98fee` every new
or changed fixture fails under both solvers except `race_fail`, as above. Kani 0.69.0
and the native oracle agree on the same four of the five Rust fixtures; on the fifth
Kani fails the same line with another message.
Next by priority: the false proof esbmc#12813, then niche tags (esbmc#13028) and
initialisation tracking (esbmc#12850), which Ch23 requires, and copies of elements
that are not integers (esbmc#13054: `slice::swap`, `Vec::insert`, `remove`).

Merged 2026-12-24 as esbmc#12805. Re-run that day on its branch with master `9f6942ad1`
merged in, LLVM 22.1.6, Bitwuzla 0.9.0 and Z3 4.13.3: `rust-frontend` 1598 of 1598 under
each solver (120 s), unit tests 987 of 987, the 9 new and 2 changed C fixtures under both.
With master's three source files all but `race_fail` fail under both solvers, as above.
Bitwuzla only: `esbmc-unix` 1497 of 1497; `esbmc` was stopped at 10 minutes after 2459 of
4456 tests, with 7 failures for want of Boolector and `github_11014_signed` over 100 s.
CI failed only `goto2lean/program_midpoint`, which fails on Linux with master's sources too.

### Native frontend: the alignment of objects and pointers (esbmc#12964)

Status: done in this PR (`vrs/fix-12964-repr-align`, esbmc#13029). Chosen by the
rule that a wrong verdict outranks a missing feature: `Vec::append` is a Ch23
(`Vec` part 1) target and that challenge asks for a generic `T`, which includes
over-aligned types.

Measured 2026-12-23 on ESBMC master `ed7b98fee` plus this PR (version 8.9.0,
Linux x86_64, LLVM 22, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3).
`scripts/vrs/ch23_harnesses.py` gains 32 crates: the 16 functions of the `Vec<()>`
ones over a zero-sized type of alignment 4, each with a `_fail` twin. The harnesses
run alloc's MIR; nothing is copied. Kani 0.69.0 (`#[kani::unwind(6)]`) gives the
expected verdict on 32 of 32.

| Result (32 crates), against Kani | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| same verdict, plain BMC | 13 (40.6%) | 14 (43.8%) | 14 (43.8%) |
| same verdict, only with `--incremental-bmc --max-k-step 8` | 5 (15.6%) | 5 (15.6%) | 5 (15.6%) |
| different verdict (`leak`, `append`: false alarms) | 2 (6.3%) | 0 | 0 |
| no verdict (`append`) | 0 | 1 (3.1%) | 1 (3.1%) |
| rejected by the frontend | 12 (37.5%) | 12 (37.5%) | 12 (37.5%) |

`append` of vectors of any length is UNKNOWN: a copy of elements of alignment above
1 keeps its count, so its loop has no bound symex can see. With concrete lengths it
verifies (`repr_align_zst_append_pass`). Rejected (2 crates each): `insert`,
`remove` and `swap_remove` at a copy in alloc's body, `extend_from_within` and
`into_iter` at an expression in `core::ptr`, `split_off` at its `assert_failed`
helper.

Cause: the frontend did not pass on the alignment rustc gives a type, so three
kinds of address were too weakly aligned, each a false alarm on master.

| Address | Master | This PR |
|---|---|---|
| a local, static or constant whose type has `repr(align(N))` | natural alignment of its fields | N |
| a heap object with a layout alignment above 16 | 16 | the layout's |
| the buffer of an empty `Vec<T>`, also `Vec<u32>`; `Layout::dangling_ptr` | 1 | the layout's |

A dangling pointer addresses one empty static per alignment. A first version
assumed the alignment on one static per call site; a site that runs twice with
different alignments then gave the first pointer the second's alignment, a false
proof that `dangling_align_shared_fail` pins.

Crates of the Ch6, 23, 24, 25, 26, 27, 29 and 31 generators, plain `esbmc main.rs`,
Bitwuzla, 8 s each:

| Result (774 crates) | Master | This PR |
|---|---|---|
| expected verdict | 647 (83.6%) | 648 (83.7%) |
| wrong verdict (`ch23/leak_aligned`) | 1 (0.1%) | 0 |
| rejected by the frontend or by rustc | 98 (12.7%) | 98 (12.7%) |
| no verdict in 8 s | 28 (3.6%) | 28 (3.6%) |

Fixtures (9): `repr_align_{object,heap,zst_append}_{pass,fail}`,
`vec_empty_align_{pass,fail}`, `dangling_align_shared_fail`. All 1336
`rust-frontend` fixtures pass under Bitwuzla and under `--z3` (120 s, `CORE` and
`THOROUGH`).

**Found on the way, not fixed; all three are false proofs on master too.**
`[u8; 16]` is taken to be 16-aligned (esbmc#13032), a `repr(packed)` struct to be
aligned for its fields (esbmc#13033), and `dealloc` or `realloc` with another
alignment than the allocation's is not reported (esbmc#13034).

**What a submission would need.** As for Challenge 23 above.

Next: esbmc#13033 and esbmc#13034 (both in the frontend), initialisation tracking
(esbmc#12850), then by the ranking `split_off` (8 crates over the four element
types), `Vec::from_raw_parts` and `drain`.

### Native frontend: enums with a niche tag (esbmc#12851)

Status: done in this PR (`vrs/fix-12851-niche-tags`, esbmc#13028). Chosen by the rule
that a wrong verdict outranks a missing feature, as the entry above ranked it: Ch23 and
Ch24 ask for a generic `T`, which includes `Option<&T>`, `Option<Box<T>>`,
`Option<NonZero<T>>` and `Option<char>`.

Measured 2026-12-23 on ESBMC 8.9.0, master `d8696ec7f` plus this PR, Linux x86_64, LLVM
22.1.6, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `04af9455373`
(unchanged from the Ch23 entry; nothing is copied from it). CBMC was not run on these
crates: "expected" is the native verdict (5 seeded runs per crate).

`scripts/vrs/niche_element_harnesses.py` writes 88 crates: 11 `Vec` operations over 3
nondeterministic elements of `Option<&u16>`, `Option<NonZeroU16>`, `Option<char>` and
`Option` of an enum with a tag, each with a `_fail` twin. **Bounded evidence.** Plain
`esbmc main.rs` with 12 s each; the 8 `dedup` crates do not terminate that way and were
run with `--incremental-bmc --max-k-step 8`, 60 s.

| Result (88 crates) | Master, Bitwuzla and Z3 | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 32 (36.4%) | 64 (72.7%) | 63 (71.6%) |
| wrong verdict (FAILED, expected SUCCESSFUL) | 32 (36.4%) | 0 | 0 |
| rejected: `insert`, `remove`, `swap_remove` | 24 (27.3%) | 24 (27.3%) | 24 (27.3%) |
| no verdict (`dedup_ref`) | 0 | 0 | 1 (1.1%) |

`insert` first stops at its `ptr::copy` (`ptr/mod.rs:642`), modelled only for integers
and zero-sized elements.

The 998 existing crates of Ch6, 16, 18, 23, 24, 25, 26, 27, 29 and 31 give the same result
on master and with this PR, crate by crate (Bitwuzla, plain `esbmc main.rs`, 12 s): 852 expected
(85.4%), 0 wrong, 98 rejected (9.8%), 48 without a verdict (4.8%). They were not re-run
under Z3. No challenge is solved.

After merging master `37ad04cec` (esbmc#13029 and esbmc#13043) the 88 crates give the same
counts under both solvers. Of the 176 crates of `scripts/vrs/ch23_harnesses.py`
(Bitwuzla, 8 s each, plain `esbmc main.rs`) 120 give the expected verdict, none a wrong one,
38 are rejected and 18 give no verdict. The merge adds `layout_niche_align_{pass,fail}`:
a niche tag in an over-aligned payload.

**Open in esbmc#12851.** `Option<bool>` (IREP2's `bool` holds no third value), and an
enum with a niche tag and data in a second variant.

Next by priority: initialisation tracking (esbmc#12850, a false proof that Ch23 requires),
then `Vec::insert`, `remove` and `swap_remove` of elements that are not integers (24
crates above).

### Native frontend: the alignment given to `dealloc` and `realloc` (esbmc#13034)

Status: done in this PR (`vrs/fix-13034-dealloc-alignment`, esbmc#13079). Chosen by
the rule that a wrong verdict outranks a missing feature: esbmc#13034 is a false
proof, and `Vec::from_raw_parts` (Ch23) needs the same check for its allocation
contract.

Measured 2026-12-23 on ESBMC master `3557f221f` plus this PR (version 8.9.0, Linux
x86_64, LLVM 22, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3,
verify-rust-std `04af9455373`; nothing is copied from it). Miri from the same
toolchain is the reference: Kani 0.69.0 does not compare the alignment and reports
SUCCESSFUL for every program below but the wrong size.

| Program | Miri | Master (both solvers) | This PR (both solvers) |
|---|---|---|---|
| `dealloc` or `realloc` with another alignment | undefined | SUCCESSFUL | FAILED |
| `dealloc` with another alignment for one of six inputs | undefined | SUCCESSFUL | FAILED |
| `dealloc` of a `Box<u32>` with alignment 1 | undefined | SUCCESSFUL | FAILED |
| `Box::<u64>::from_raw` of an allocation of alignment 16 | undefined | SUCCESSFUL | FAILED |
| drop of a `Box<u64>` whose pointer was overwritten with an allocation of alignment 32, or of size 16 | undefined | SUCCESSFUL | FAILED |
| `Rc::<u64>::from_raw` into a hand-made allocation of alignment 16 | undefined | SUCCESSFUL | FAILED |
| matching layouts from `alloc`, `alloc_zeroed`, `realloc`, `Box::new` | no error | SUCCESSFUL | SUCCESSFUL |

Crates of the Ch6, 23, 24, 25, 26, 27, 29 and 31 generators, plain `esbmc main.rs`,
8 s each, 4 jobs. No crate changes verdict, and the two solvers agree on all:

| Result (774 crates) | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 648 (83.7%) | 648 (83.7%) | 648 (83.7%) |
| wrong verdict | 0 | 0 | 0 |
| rejected by the frontend or by rustc | 98 (12.7%) | 98 (12.7%) | 98 (12.7%) |
| no verdict in 8 s | 28 (3.6%) | 28 (3.6%) | 28 (3.6%) |

Bounded evidence, as stated in the challenges' own sections; no challenge is solved.

**Not covered.** The drop of a box of an unsized type (`Box<[T]>`, `Box<dyn Trait>`),
or of a type whose size in the frontend is not rustc's, asserts no layout.

Next: esbmc#13033 (`repr(packed)`), initialisation tracking (esbmc#12850), then by the
ranking `split_off`, `Vec::from_raw_parts` with its allocation contract (the alignment
half can use `__ESBMC_alloc_align`) and `drain`.

### Challenge 10 (`String`): harnesses measured (esbmc#13095)

Measured 2026-12-23 on ESBMC 8.9.0, master `66347b7fd` plus this PR (the "Master"
column: `83b4be528`), Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0,
Z3 4.13.3, verify-rust-std `04af9455373` (unchanged, for the challenge text only: alloc's
MIR runs, nothing is copied). Challenge 10 is open (tracking issue #61). Chosen because
the Ch24 entry named it next and it had not been measured natively.

`scripts/vrs/ch10_harnesses.py` writes 60 crates over the 15 listed functions, each with a
`_fail` twin: `ascii` (3 nondeterministic ASCII chars), `wide` ("a\u{e9}\u{20ac}", index
at any char boundary) and `surrogate` (UTF-16). **Bounded evidence:** the challenge asks
for unbounded strings for 9 of the 15, so no result solves it. All 60 agree with
native runs on feasible inputs. Kani 0.69.0 (CBMC 6.11.0, 7 GB, 150 s,
`#[kani::unwind(8)]`, 4 for UTF-16) gives the expected verdict on 52; the other 8 have no
verdict (5 timeouts, 2 out of memory, `replace_range_ascii` ends with no failed check).

| Result (60 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict, plain BMC, 10 s (20 s for `insert`, `remove`) | 4 (6.7%) | 8 (13.3%) |
| expected verdict, only with `--incremental-bmc --max-k-step 8`, 60 s | 0 | 4 (6.7%) |
| wrong verdict | 0 | 0 |
| no verdict | 4 (6.7%) | 12 (20.0%) |
| rejected | 52 (86.7%) | 36 (60.0%) |

The 12 with the expected verdict are the `wide` crates of `pop`, `leak`, `insert`,
`insert_str`, `remove` and `remove_matches`. The 12 without are the `ascii` crates of the
same functions: a `push` of a nondeterministic char has a symbolic length. On master
Bitwuzla decides the 4 of `pop` and `leak` in 24 s or more; Z3 gives them no verdict in 70 s
to 100 s.

First stopping construct of the 36 rejected crates:

| Construct | Crates |
|---|---|
| `from_utf16{le,be}{,_lossy}`: feature `str_from_utf16_endian` not allowed; with it allowed, the call in the crate is rejected | 16 |
| `retain`, `replace_range`: `drop_in_place` (`ptr/mod.rs:809`) | 8 |
| `split_off`: its `assert_failed` helper (`vec/mod.rs:3093`), as in Ch23 | 4 |
| `drain`: the call in the crate, as in Ch23 | 4 |
| `into_boxed_str`: `transmute` of a wide pointer (`non_null.rs:238`), as in Ch23 | 4 |

**What a submission would need.** As for Challenge 23 above: contracts passing the ESBMC
`--binary` workflow, for strings of any length. Reads of uninitialised memory, which the
challenge requires to exclude, are not reported (esbmc#12850).

Next: initialisation tracking (esbmc#12850) stays first by priority; then, by the
ranking, `from_utf16*` (16 crates), the `drop_in_place` of `retain` and `replace_range` (8),
and `split_off` (4 here, 8 in Ch23).

### Native frontend: copies of elements that are not integers (esbmc#13054)

Status: done in this PR (`vrs/fix-13054-element-copies`, esbmc#13161). Initialisation
tracking (esbmc#12850), a false proof, ranks first but instruments the pointer reads
that the open esbmc#13120 changes, so it waits for that PR. Of the missing features this
one blocked the most measured crates of Ch23 and Ch24: 30.

Measured 2026-12-24 on ESBMC 8.9.0, master `422d7e9ce` plus this PR, Linux x86_64, LLVM
18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3; alloc's MIR runs, nothing is
copied from verify-rust-std (`04af9455373`, unchanged). "Expected" is the native verdict,
as in the niche-tag entry; CBMC was not run on these crates. **Bounded evidence.**

| Crates that master rejects, the same under Bitwuzla and Z3 | Expected | Wrong | No verdict |
|---|---|---|---|
| `insert`, `remove`, `swap_remove` of `niche_element_harnesses.py` (24), plain BMC, 12 s | 24 | 0 | 0 |
| `swap_remove_aligned{,_fail}` of Ch23 (2), plain BMC, 8 s | 2 | 0 | 0 |
| `{insert,remove}_aligned{,_fail}` of Ch23 (4), `--incremental-bmc --max-k-step 8` | 2 | 0 | 2 (UNKNOWN) |

The two UNKNOWN crates hold a vector of any length, so the element loop has no bound
symex can see, as for `append`. The other 52 crates of the Ch6, 7, 23 and 25 generators
that call `insert`, `remove`, `swap_remove` or `swap` keep master's verdict under both solvers.
No challenge is solved.

**Found on the way, not fixed.** Bitwuzla aborts on a program that takes the bit patterns
of a NaN `f32` and a NaN `f64`, also on master and in C (esbmc#13162).

Next: esbmc#12850 once esbmc#13120 is merged; then, by the ranking, `split_off`,
`Vec::from_raw_parts` with its allocation contract, and `drain`.

### Native frontend: `offset_from` of a partial element (esbmc#13178)

Status: done in this PR (`vrs/fix-13178-offset-from-multiple`, esbmc#13197). Chosen by
the rule that a wrong verdict outranks a missing feature: `offset_from` is a target of
Ch3 and Ch6, and master proved programs that break its safety contract ("the distance
between the pointers, in bytes, must be an exact multiple of the size of `T`").

Measured 2026-12-24 on ESBMC 8.9.0, master `d2af5e3e9` with and without this PR, Linux
x86_64, LLVM 22.1.6, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3; core's and
alloc's MIR runs, nothing is copied from verify-rust-std (`04af9455373`, unchanged).
"Expected" is the contract's verdict; CBMC was not run on these crates.

`scripts/vrs/ch3_harnesses.py` gains 22 crates, `offset_from_bytes_*`: one pointer moves by
a nondeterministic number of bytes within an 8-element array, over the 11 pointees larger than
a byte. Plain `esbmc main.rs`, 60 s:

| Result (22 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 11 (50%) | 22 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 11 (50%) | 0 |

All 1072 crates of the Ch3, 6, 17, 18, 23, 24 and 25 generators, plain `esbmc main.rs`, 8 s,
to look for false alarms in core's own uses (slice and `Vec` iterators). Only the 11 crates
above change:

| Result (1072 crates) | Master, Bitwuzla | This PR, Bitwuzla | Master, Z3 | This PR, Z3 |
|---|---|---|---|---|
| expected verdict | 957 (89.3%) | 968 (90.3%) | 956 (89.2%) | 967 (90.2%) |
| wrong verdict | 11 (1.0%) | 0 | 11 (1.0%) | 0 |
| rejected | 45 (4.2%) | 45 (4.2%) | 45 (4.2%) | 45 (4.2%) |
| no verdict in 8 s | 59 (5.5%) | 59 (5.5%) | 60 (5.6%) | 60 (5.6%) |

**After merging master `723a16229`** (2026-12-24, LLVM 18.1.3, same solvers, plain
`esbmc main.rs`, 60 s). Master now gives `==` and `!=` their own rule for pointers to two
live objects (esbmc#13199); like the ordered comparisons, they are exempt from the
whole-element check, and `unsafe_offset_from_whole_pass` pins that. Of the 236 Ch3 crates
233 (98.7%) give the expected verdict under each solver, none a wrong one; `byte_add`,
`byte_sub` and `byte_offset` on `()` are rejected (`unsupported Rust unsafe call`). The 1072
crates above were not run again. All 1567 Rust fixtures pass under both solvers;
`memrchr_rfind_pass` (both) and `chars_count_nondet_fail` (Z3) exceeded 120 s while a build
ran beside them and pass alone in 42 to 60 s, the same time as without the check.

Bounded evidence, as stated in the challenges' own sections; no challenge is solved.

**Found on the way, not fixed.** `offset_from` of pointers outside their allocation, or made
from two integers, reads SUCCESSFUL (esbmc#13201). For a struct with a `()` field the
frontend's size is not rustc's (esbmc#12622), so the check uses the wrong divisor there: a
false alarm at one element, a wrong quotient at two.

Next: esbmc#13201 and esbmc#13179 (`ptr::copy` of 0 elements through a misaligned pointer,
Ch2), both false proofs on challenge targets, and initialisation tracking (esbmc#12850), which
no longer waits for esbmc#13120; then, by the ranking, `split_off`, `Vec::from_raw_parts` and
`drain`.

### Native frontend: `offset_from` outside the allocation (esbmc#13201)

Status: done in this PR (`vrs/fix-13201-offset-from-bounds`, esbmc#13251). Chosen by the
rule that a wrong verdict outranks a missing feature: `offset_from` is a target of Ch3 and
Ch6, and master proved programs that break its safety contract ("the memory range between
the two pointers must be in bounds of that object").

Measured 2026-12-24 on ESBMC 8.9.0, master `9f6942ad1` with and without this PR, Linux
x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla and Z3; core's and alloc's MIR
runs, nothing is copied from verify-rust-std (pin `04af9455373`, unchanged). "Expected" is
the contract's verdict; CBMC was not run on these crates.

`scripts/vrs/ch3_harnesses.py` gains 26 crates, `offset_from_bounds_*`: one pointer moves by
a nondeterministic `wrapping_add` from an 8-element array, over the 13 pointees that are not
`()`. All 262 Ch3 crates, plain `esbmc main.rs`, 60 s, the same under Bitwuzla and Z3:

| Result (262 crates) | Master | This PR |
|---|---|---|
| expected verdict | 246 (93.9%) | 259 (98.9%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 13 (5.0%) | 0 |
| rejected (`byte_add`, `byte_sub`, `byte_offset` on `()`) | 3 (1.1%) | 3 (1.1%) |

The 836 crates of the Ch6, 17, 18, 23, 24 and 25 generators, 8 s, to look for false alarms in
core's own uses (slice and `Vec` iterators):

| Result (836 crates), the same on master and with this PR | Bitwuzla | Z3 |
|---|---|---|
| expected verdict | 735 (87.9%) | 732 (87.6%) |
| wrong verdict | 0 | 0 |
| rejected | 42 (5.0%) | 42 (5.0%) |
| no verdict in 8 s | 59 (7.1%) | 62 (7.4%) |

Under Z3 `align_to_4` and `align_to_mut_8` cross the 8 s cap in opposite directions; both are
SUCCESSFUL in 6 to 11 s with and without this PR.

Cost: `chars_count_nondet_fail` under Z3 takes 63 s instead of 41 s (two runs each, 2 jobs);
`memrchr_rfind_pass` and `float_log_pass`, the other slow fixtures, do not change.

Bounded evidence (8-element arrays); no challenge is solved.

**Found on the way, not fixed.** `(p + k) - p` is simplified to `k` even when `k` elements
wrap the address space, so `offset_from` after such a `wrapping_add` gives a wrong distance:
a false proof and a false alarm (esbmc#13253, in the shared simplifier). An object that holds
a `()` is larger than in Rust (esbmc#12622), so the bound is too wide there.

Next: esbmc#13253, a write through a pointer to an immutable static (esbmc#13180) and
initialisation tracking (esbmc#12850), all false proofs; then, by the ranking, `split_off`,
`Vec::from_raw_parts` and `drain`.
### Native frontend: alignment of a copy of 0 elements (esbmc#13179)

Status: done in this PR (`vrs/fix-13179-zero-count-alignment`, esbmc#13236). Chosen by the
rule that a wrong verdict outranks a missing feature: `ptr::copy` and
`ptr::copy_nonoverlapping` are targets of Ch2, and master proved programs that pass them a
misaligned pointer and a count of 0 ("even if the effectively copied size is 0, the pointers
must be properly aligned"). The Ch2 crates assume `count > 0`, so they did not show it.

Measured 2026-12-24 on ESBMC 8.9.0, master `404313c4e` with and without this PR, Linux
x86_64, LLVM 22.1.6, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3; nothing is copied
from verify-rust-std (`04af9455373`, unchanged). "Expected" is the contract's verdict; CBMC
was not run on these crates. **Bounded evidence** (4-element arrays, counts 0 to 2).

`scripts/vrs/ch2_harnesses.py` gains 16 crates, `zero_count_*`: both functions on `char`,
`u32`, `struct(u8, u16)` and a `repr(align(8))` struct, at nondeterministic byte offsets; a
`_fail` crate drops the alignment clause for a count of 0 only. `--incremental-bmc
--max-k-step 16`, 60 s; each takes under 3 s:

| Result (16 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 8 (50%), 2 of them for another reason | 14 (87.5%) |
| SUCCESSFUL, expected FAILED | 6 (37.5%) | 0 |
| FAILED, expected SUCCESSFUL (esbmc#13242) | 2 (12.5%) | 2 (12.5%) |

False alarms: of the 873 other crates of the Ch2, 6, 17, 23, 24, 25, 29 and niche-element
generators, 66 contain the new assertion. Plain `esbmc main.rs`, 8 s, gives the same verdict
with and without this PR on all 66, under each solver: 56 expected, 10 without a verdict.
The layout fix below can reach the other 807: under
Bitwuzla, 6 s, none changes its verdict either. All 1601 Rust fixtures pass under both solvers.

**Fixed on the way.** A zero-sized field (`[u64; 0]`) had no padding before it, so its address
could be misaligned: `&raw const s.b as usize % 4 == 0` failed for `repr(C) {u8, [u32; 0], u8}`,
and the new assertion would have rejected a valid empty copy to such a field. It now lies at
rustc's offset (`struct_zero_sized_field_offset_*`).

**Found on the way, not fixed.** A copy of a struct that starts in the middle of an array
element is valid Rust but fails as `incompatible base type` (esbmc#13242): the two crates above.

No challenge is solved. Next: esbmc#13201 (`offset_from` outside the allocation, Ch3 and Ch6)
and esbmc#13180 (a write to an immutable static), both false proofs, and initialisation
tracking (esbmc#12850); then, by the ranking, `split_off`, `Vec::from_raw_parts` and `drain`.

### Native frontend: distances after a wrapping offset (esbmc#13253)

Status: done in this PR (`vrs/fix-13253-wrapping-distance`, esbmc#13302). Chosen by the rule
that a wrong verdict outranks a missing feature: `offset_from` is a target of Ch3 and Ch6. The
other open false proofs are claimed (esbmc#13180, esbmc#13280), depend on esbmc#13275
(esbmc#13276) or are larger (esbmc#12850).

Cause: the simplifier's folds for the distance between two addresses keep a constant step as
the distance, also when the step scales past 2^64 bytes. A pointer plus such a step is now
rewritten to the signed step that moves it by as many bytes. The code is shared with C, where
`int *q = p + (size_t)-1` gave `p - q != 1`. A step that is not constant is still kept as the
distance if symex sees `(p + k) - p` as one expression; the frontend's one statement per
operation does not produce that (24 programs with nondeterministic values, no wrong verdict).

Measured 2026-12-24 on ESBMC 8.9.0, master `acfbfff2b` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3; nothing is copied from
verify-rust-std (`04af9455373`, unchanged). "Expected" is the contract's verdict; CBMC was not
run on these crates.

`scripts/vrs/ch3_harnesses.py` gains 22 crates, `offset_from_wrap_*`: one pointer moves by
2^64 bytes and three elements, over the 11 pointees larger than a byte. Plain `esbmc main.rs`,
60 s, the same under Bitwuzla and Z3:

| Result | Master, 22 new crates | This PR, 22 new crates | This PR, all 284 crates |
|---|---|---|---|
| expected verdict | 0 | 22 (100%) | 281 (98.9%) |
| SUCCESSFUL, expected FAILED | 11 (50%) | 0 | 0 |
| FAILED, expected SUCCESSFUL | 11 (50%) | 0 | 0 |
| rejected (`byte_add`, `byte_sub`, `byte_offset` on `()`) | 0 | 0 | 3 (1.1%) |

All 1691 Rust fixtures pass under both solvers; the four new ones agree with native runs and
with Kani 0.69.0. Each of them, and the C pair `regression/esbmc/github_13253_*`, gives the
opposite verdict on master.

Bounded evidence (8-element arrays, one constant count per pointee); no challenge is solved.

Next: esbmc#13276 (a write through a pointer to an immutable binding) once esbmc#13275 is
merged, and initialisation tracking (esbmc#12850), both false proofs; then esbmc#13242, and by
the ranking `split_off`, `Vec::from_raw_parts` and `drain`.
### Native frontend: writes to immutable statics (esbmc#13180)

Status: done in this PR (`vrs/fix-13180-immutable-static-write`, esbmc#13275). Chosen by
the rule that a wrong verdict outranks a missing feature: 24 of the 31 files in
`doc/src/challenges` list "Mutating immutable bytes" among the behaviours a proof must
exclude, and master proves programs that do it.

Measured 2026-12-24 on ESBMC 8.9.0, master `3e4b997e68` with and without this PR, Linux
x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3; core's MIR runs,
nothing is copied from verify-rust-std (read at `583ec8f9c776`, for the challenge texts
only). "Expected" is Miri's result at one input per crate; CBMC was not run.

`scripts/vrs/immutable_static_harnesses.py` writes 168 crates: 12 functions that write
through a pointer (targets of Ch2, 3 and 6) over 7 integer types, on a nondeterministic
element of a 4-element static, once `static mut` (valid) and once immutable (undefined).
Plain `esbmc main.rs`, 60 s:

| Result (168 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 84 (50%) | 168 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 84 (50%) | 0 |

All 1700 Rust fixtures pass under both solvers after merging master `7dde347850`. Kani 0.69.0
has no check for these writes: it reads the 10 new `_fail` fixtures SUCCESSFUL, where Miri
reports undefined behaviour and the native program ends with SIGSEGV. A Kani or CBMC verdict
is therefore no reference for this behaviour. Bounded evidence; no challenge is solved.

**Found on the way, not fixed.** A write through a pointer to an immutable `let` binding
reads SUCCESSFUL (esbmc#13276). An assignment `*p = []` through a misaligned pointer is
valid in Miri and reads FAILED, also on master.

Next: initialisation tracking (esbmc#12850) and esbmc#13253 (a wrong `offset_from` distance in
the simplifier), both false proofs on challenge targets; then, by the ranking, `split_off`,
`Vec::from_raw_parts` and `drain`.

### Native frontend: zero-sized accesses through raw pointers (esbmc#13280)

Status: done in this PR (`vrs/fix-13280-zst-access`, esbmc#13293), with esbmc#13281. Chosen by the
rule that a wrong verdict outranks a missing feature: `read`, `write` and `swap` are targets of Ch6,
and master proved programs that break their safety contract ("even if `T` has size `0`, the pointer
must be properly aligned").

Measured 2026-12-24 on ESBMC 8.9.0, master `bf318e01e` with and without this PR,
Linux x86_64, LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla and Z3 4.13.3; core's MIR runs, nothing
is copied from verify-rust-std. "Expected" is the contract's verdict; CBMC was not run on these
crates.

`scripts/vrs/ch6_harnesses.py` gains 28 crates, `zst_*`: `NonNull::read`, `write` and `swap` (either
argument) of `()`, `[u32; 0]`, `[u64; 0]` and a `repr(align(16))` struct, at a nondeterministic byte
offset of a 32-byte buffer or one past its end. Plain `esbmc main.rs`, 8 s:

| Result, the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| `zst_*` (28 crates): expected verdict | 14 (50%) | 28 (100%) |
| `zst_*`: wrong verdict (2 FAILED, 12 SUCCESSFUL) | 14 (50%) | 0 |
| other Ch6 crates (198): expected verdict | 198 (100%) | 198 (100%) |

No verdict changes on the 1251 crates of the Ch2, 3, 17, 18, 23, 24, 25, 26, 27, 29 and niche-element
generators, 8 s: 1046 (83.6%) as expected under Bitwuzla and 1042 (83.3%) under Z3, 111 (8.9%)
rejected, 94 and 98 without a verdict, none wrong. No challenge is solved.

### Loop invariants for unbounded loops: first probe

The user asked on 2026-12-24 for the challenges to be attacked with inferred loop invariants, as in
"LLM Generated Invariants for Bounded Model Checking Without Loop Unrolling" (ASE 2024,
doi 10.1145/3691620.3695512). It addresses the main reason no challenge is solved: bounded results
where arbitrary length is required. ESBMC has the method for C: `--llm-invariants` asks a model for
invariants and `--loop-invariant-check` proves each one, so a wrong answer is dropped.

Probed 2026-12-24 on master `acfbfff2b` plus this PR, `-DENABLE_LLM=On`, Z3 only, with a script
standing in for the model (invariants written by hand) and a scratch change to the answer parser
(esbmc#13311), which on master drops every Rust invariant:

| Loop | Result |
|---|---|
| two counters, `n < 1000000` | SUCCESSFUL, 0.13 s, no unwinding; false assertion FAILED; wrong invariant dropped |
| `while i < n` reading `a[i]`, `n <= 100000` | SUCCESSFUL, 0.17 s, no unwinding |
| `while i < n` writing `p[i]` in a callee, `n <= 1000` | SUCCESSFUL, 0.09 s, no unwinding |
| `for` over `slice::Iter`, 3 elements, `assert!(c <= 1)` | **SUCCESSFUL, wrong**: esbmc#13310 |

`--synthesise-loop-invariants` finds no invariant for the first loop: MIR computes the guard into a
temporary at the loop head. The frontend has no way to write an invariant in the source.

Order of work: esbmc#13310 first, since core's `for` loops all have that shape and the result is a
false proof; then esbmc#13311, with names of generic and trait functions; then an
`esbmc::loop_invariant` for the crate's own loops; then the Ch17, 18, 20 and 22 crates that have no
verdict because a loop has a symbolic bound. An invariant covers any length up to the size of the
harness's object, so arbitrary length also needs an object of symbolic size, and generic `T` stays
open.

Next: the above; the open false proofs esbmc#13180 (esbmc#13275), esbmc#13276, esbmc#13253 and
esbmc#12850 keep their priority over missing features.

### Loop invariants: a pointer the loop assigns before it writes (esbmc#13310)

Status: done in this PR (`vrs/fix-13310-stale-pointer-havoc`, esbmc#13342), with esbmc#13349. First in
the order of work above: MIR gives every `for` loop this shape (`_13 = &iter; _12 = &*_13; next(_12)`),
and the result was a false proof.

Two causes. The havoc at the loop head used the value the pointer has before the loop, so it missed the
object the loop writes; C programs with that shape had the same false proof. And `--llm-invariants` hid
the failure: a dereference its own check finds violated was reported PASSED (esbmc#13349), also for a
null dereference that has nothing to do with the loop.

Measured 2026-12-25 on ESBMC 8.9.0, master `647855411` with and without this PR, `-DENABLE_LLM=On`,
Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, `esbmc main.rs
--llm-invariants --llm-max-rounds 1 --llm-command <script>`. A script with invariants written by hand
stands in for the model, and both builds accept `rust::main` as a function name (esbmc#13311, a scratch
change). "Expected" is the native result. Nothing is copied from verify-rust-std and no challenge crate
was run. All 1717 Rust fixtures pass under both solvers.

| Loop, the same under Bitwuzla and Z3 | Expected | Master | This PR |
|---|---|---|---|
| `for _i in 0..n { c += 1 }`, any `n < 1000000`, `assert!(c == n)` | SUCCESSFUL | SUCCESSFUL, the loop's exit was never reached | SUCCESSFUL, no unwinding, under 0.2 s |
| the same, `assert!(c != n)` | FAILED | **SUCCESSFUL, wrong** | FAILED |
| `for` over `slice::Iter`, 3 elements, `assert!(c <= 1)`, invariant `c <= 1` | FAILED | **SUCCESSFUL, wrong** | FAILED, the invariant is dropped |
| `for` over `slice::Iter`, 3 elements, `assert!(c == s)`, invariants `c == s`, `s <= 3` | SUCCESSFUL | SUCCESSFUL, the loop's exit was never reached | UNKNOWN |

So a loop over an integer range can be proved for any length. A loop over `slice::Iter` cannot yet: the
havoc covers the iterator's two pointers, and an invariant that keeps them in the slice (same object,
`ptr <= end`) cannot be written in the form the model answers in. The pointers a loop loads from memory
that the loop also stores pointers to leave the loop to the unwinder, with a warning.

**Found on the way, not fixed.** A loop that changes a pointer through an integer member of a union
reads SUCCESSFUL on a false assertion, also on master (esbmc#13354).

`regression/llm/llm_loop_invariant_wrong_answer` expects UNKNOWN and reads FAILED here, with and without
this PR; the program does violate its assertion.

Next: esbmc#13311, so that invariants of Rust functions are accepted; then an invariant for
`slice::Iter`, which the Ch17, 18, 20 and 22 loops need. The open false proofs esbmc#13323, esbmc#13276
and esbmc#12850 keep their priority over missing features.

### Native frontend: writes to immutable bindings (esbmc#13276)

Status: done in this PR (`vrs/fix-13276-immutable-binding-write`, esbmc#13371). Chosen by the rule
that a wrong verdict outranks a missing feature: "Mutating immutable bytes" is among the behaviours
24 of the 31 files in `doc/src/challenges` exclude, and the bytes of a binding without `mut` are
immutable. Of the other open false proofs, esbmc#13323 and esbmc#13310 are claimed and esbmc#12850
is larger.

Measured 2026-12-25 on ESBMC 8.9.0, master `647855411` with and without this PR, Linux x86_64,
LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla and Z3 4.13.3; nothing is copied from verify-rust-std
(`583ec8f9c776`, unchanged). CBMC was not run on these crates: Kani 0.69.0 has no check for such
writes, so it is no reference here. "Expected" was checked with Miri on the 48 new `u16` crates.

`scripts/vrs/immutable_static_harnesses.py` gains 336 crates: the 12 writing functions over 7 integer
types, on a nondeterministic element of a 4-element array held by a `let` binding (`let_*`) or a
parameter (`param_*`), with and without `mut`. Plain `esbmc main.rs`, 30 s:

| Result (336 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 168 (50%) | 336 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 168 (50%) | 0 |

The 168 crates on statics keep their verdicts. False alarms: none found. The new failure appears in
none of the 1301 crates of the other generators that contain `unsafe`, 8 s, under either solver. All
1730 `CORE` Rust fixtures pass under both.

Bounded evidence (4 elements); no challenge is solved.

**Not covered, both false proofs.** A variable captured by value in a closure (esbmc#13373) and a
binding of a type with a destructor (esbmc#13374). A type with an `UnsafeCell` in it is skipped as a
whole.

Next: esbmc#13373 and esbmc#13374, initialisation tracking (esbmc#12850) and esbmc#13361, all false
proofs; then `MaybeUninit::assume_init`, `split_off`, `Vec::from_raw_parts` and `drain`.

### Native frontend: reads of locals that hold an invalid value (esbmc#13323)

Status: done in this PR (`vrs/fix-13323-invalid-local-read`, esbmc#13359). Chosen by the rule that a
wrong verdict outranks a missing feature: 28 of the 31 files in `doc/src/challenges` list "Producing
an invalid value" among the behaviours a proof must exclude. The other open false proofs are claimed
(esbmc#13310) or larger (esbmc#12850, esbmc#13276).

Measured 2026-12-25 on ESBMC 8.9.0, master `647855411` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla and Z3; nothing is copied from verify-rust-std (read
at `583ec8f9c776`). "Expected" follows from the bits rustc accepts for the type; CBMC was not run.

`scripts/vrs/invalid_local_harnesses.py` writes 112 crates: 7 types (`char`, an enum,
`Option<char>`, three `NonZero`s, a struct) whose bits are written through a pointer, read in 8 ways.
Plain `esbmc main.rs`, 60 s:

| Result (112 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 56 (50%) | 98 (87.5%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 42 (37.5%) | 0 |
| rejected (`MaybeUninit::assume_init`) | 14 (12.5%) | 14 (12.5%) |

False alarms: none found. 1301 crates of the other generators contain `unsafe`; 12 of them (Ch6, 7, 13
and 23) gain the assertion, and all 12 give the expected verdict with and without this PR, 20 s,
under each solver. All 1732 Rust fixtures pass under both solvers.

Bounded evidence (arrays of 3 elements); no challenge is solved.

**Found on the way, not fixed.** A `bool` object that holds a 2 reads SUCCESSFUL (esbmc#13361):
IREP2's `bool` keeps one bit.

Next: esbmc#13276 (a write through a pointer to an immutable binding), initialisation tracking
(esbmc#12850) and esbmc#13361, all false proofs; then `MaybeUninit::assume_init`, `split_off`,
`Vec::from_raw_parts` and `drain`.

### Native frontend: writes to immutable captured variables (esbmc#13373)

Status: done in this PR (`vrs/fix-13373-captured-binding-write`, esbmc#13405). Chosen by the rule
that a wrong verdict outranks a missing feature; it is the first entry of the ledger's previous
"Next". It completes "Mutating immutable bytes" for closures, not for destructors (esbmc#13374).

Measured 2026-12-25 on ESBMC 8.9.0, master `a046a722c` with and without this PR, Linux x86_64,
LLVM 22.1.6, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged). CBMC was not run: Kani has no check for such writes.

`scripts/vrs/immutable_static_harnesses.py` gains 168 crates (`capture_*`): the 12 writing functions
over 7 integer types, on a nondeterministic element of a 4-element array that a `move` closure
captures, with and without `mut`. Plain `esbmc main.rs`, 30 s:

| Result (168 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 84 (50%) | 168 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 84 (50%) | 0 |

The 504 crates on statics, bindings and parameters keep the expected verdicts. False alarms: none
found. The new failure appears in none of the 98 crates of the other generators with `unsafe` and a
closure, 20 s, under either solver; 58 of them reached a verdict under Bitwuzla and 53 under Z3. All
1794 `CORE` Rust fixtures pass under both.

Bounded evidence (4 elements); no challenge is solved.

**Not covered, false proofs.** An environment in a `Box` or another value, and one that also captures
a `mut` variable by value (both `KNOWNBUG` fixtures); esbmc#13374.

Next: esbmc#13374, initialisation tracking (esbmc#12850) and esbmc#13361, all false proofs; then
`MaybeUninit::assume_init`, `Vec::from_raw_parts` and `drain`.

### Native frontend: null and misaligned references and null `NonNull`s (esbmc#13387)

Status: done in this PR (`vrs/fix-13387-null-reference`, esbmc#13424). Chosen by the rule that a
wrong verdict outranks a missing feature: 28 of the 31 files in `doc/src/challenges` list "Producing
an invalid value" among the behaviours a proof must exclude, and Challenge 6 is about `NonNull`. The
other open false proofs are claimed (esbmc#13310), larger (esbmc#12850) or about a rarer case
(esbmc#13374, esbmc#13361).

Measured 2026-12-25 on ESBMC 8.9.0, master `43700b8b7` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged) except the Ch8 crates' sorting code. CBMC was not run on
these crates.

`scripts/vrs/invalid_local_harnesses.py` gains 48 crates: `NonNull<u32>`, `&u32` and `Option<&u32>`,
whose bits are written through a pointer, read in 8 ways. Miri agrees with the 48 expected verdicts.
Plain `esbmc main.rs`, 20 s:

| Result (48 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 21 (43.8%) | 42 (87.5%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 21 (43.8%) | 0 |
| rejected (`MaybeUninit::assume_init`, esbmc#13400) | 6 (12.5%) | 6 (12.5%) |

False alarms: none found. Of the 1448 crates of the generators with `unsafe` (without
`immutable_static_harnesses.py`), 183 gain or change an assertion: these 42, and 141 of Ch6, 8, 17, 23,
26 and 27. These 141 keep their
verdicts under both solvers, 20 s each. After merging master
`b8ba68da8`, all 1863 Rust fixtures pass under both.

Bounded evidence; no challenge is solved.

**Not covered, a false proof.** A dangling reference to an aligned address (esbmc#13430). `COVERAGE.md`
lists the smaller gaps: `dyn` and slice-tailed pointees, `Box` alignment, `repr(align)`, `fn` pointers.

Next: esbmc#13430, esbmc#13374, initialisation tracking (esbmc#12850) and esbmc#13361, all false
proofs; then `MaybeUninit::assume_init` (esbmc#13400) and `Vec::from_raw_parts`.

### Native frontend: dangling references (esbmc#13430)

Status: done in this PR (`vrs/fix-13430-dangling-reference`, esbmc#13440). Chosen by the rule that a
wrong verdict outranks a missing feature; it is the first entry of the ledger's previous "Next".

Measured 2026-12-25 on ESBMC 8.9.0, master `5a577a8e9` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.8.12; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged) except the Ch8 crates' sorting code. CBMC was not run on
these crates.

`scripts/vrs/invalid_local_harnesses.py` gains 32 crates: `&u32` and `Option<&u32>`, whose bits are
the address of a static or, in the `_fail` ones, possibly the one after its end, read in 8 ways. Miri
agrees with the 28 that are not rejected. Plain `esbmc main.rs`, 20 s:

| Result (32 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 14 (43.8%) | 28 (87.5%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 14 (43.8%) | 0 |
| rejected (`MaybeUninit::assume_init`, esbmc#13400) | 4 (12.5%) | 4 (12.5%) |

False alarms: none found. Of the 1461 crates of the generators with `unsafe` (without
`immutable_static_harnesses.py`), 67 are lowered differently: 28 of this script's older ones and 39
of Ch8, 17, 23 and 26. None of the 67 changes its verdict under either solver, 20 s each; 4 have none
under Bitwuzla and 7 none under Z3, with and without this PR.

Bounded evidence; no challenge is solved.

**Not covered, false proofs.** A dangling `Box` (esbmc#13446), and the two smaller gaps in the `COVERAGE.md`
row.

Next: esbmc#13446, esbmc#13374, initialisation tracking (esbmc#12850) and esbmc#13361, all false proofs; then
`MaybeUninit::assume_init` (esbmc#13400) and `Vec::from_raw_parts`.

### Native frontend: writes to immutable bindings with a destructor (esbmc#13374)

Status: done in this PR (`vrs/fix-13374-immutable-binding-drop`, esbmc#13452). Chosen by the rule that a
wrong verdict outranks a missing feature: "Mutating immutable bytes" is among the behaviours 24 of the
31 files in `doc/src/challenges` exclude, and `Vec`, `Box`, `Rc` and `Arc` (Ch23, 24, 26, 27 and 29) all
have destructors. Of the other open false proofs, esbmc#13430 was claimed (esbmc#13440), esbmc#13446
builds on it and esbmc#12850 is larger.

Measured 2026-12-25 on ESBMC 8.9.0, master `c2b22196c`, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from verify-rust-std
(`583ec8f9c776`, unchanged) except the Ch8 crates' sorting code. The "Master" column is master's driver
under this PR's binary: without the driver's marker the shared code behaves as before. CBMC was not run.

`scripts/vrs/immutable_static_harnesses.py` gains 168 crates (`drop_*`): the 12 writing functions over 7
integer types, on a nondeterministic element of a 4-element array in a struct whose destructor writes
the array, with and without `mut`. Miri agrees with the expected verdict of the 24 `u16` ones. Plain
`esbmc main.rs`, 30 s:

| Result (168 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 84 (50%) | 168 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 84 (50%) | 0 |

False alarms: none found. Of 2133 other crates (the older ones of this script and those of the other
generators with `unsafe`), 52 of Ch8, 23, 26, 27 and 29 are lowered differently. They keep their
verdicts under both solvers, 20 s: 38 as expected, 14 without a verdict before and after. After
merging master `64565e95d`, the 220 crates give the same verdicts and all 1920 Rust fixtures pass under
both.

Bounded evidence (4 elements); no challenge is solved.

**Not covered, false proofs.** A type with an `UnsafeCell` in it, and the two `KNOWNBUG` closures of
esbmc#13373.

Next: esbmc#13446, initialisation tracking (esbmc#12850) and esbmc#13361, all
false proofs; then `MaybeUninit::assume_init` (esbmc#13400) and `Vec::from_raw_parts`.

### Native frontend: dangling and misaligned `Box`es (esbmc#13446)

Status: done in this PR (`vrs/fix-13446-dangling-box`, esbmc#13483). Chosen by the rule that a wrong
verdict outranks a missing feature; it is the first open entry of the ledger's "Next". 28 of the
31 files in `doc/src/challenges` exclude "Producing an invalid value".

Measured 2026-12-25 on ESBMC 8.9.0, master `abf0997e9` with and without this PR, Linux x86_64,
LLVM 18, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged). CBMC is no reference here: Kani 0.69.0 has no check for a
dangling `Box` and reports SUCCESSFUL for the 8 `_fail` fixtures.

`scripts/vrs/invalid_local_harnesses.py` gains 28 crates: `Box<u32>` and `Option<Box<u32>>`, whose
bits are the address of a heap `u32` or, in the `_fail` ones, possibly 8, read in 7 ways and then
forgotten. Miri agrees with the 28 expected verdicts. Plain `esbmc main.rs`, 20 s:

| Result (28 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 12 (42.9%) | 24 (85.7%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 12 (42.9%) | 0 |
| rejected (`MaybeUninit::assume_init`, esbmc#13400) | 4 (14.3%) | 4 (14.3%) |

False alarms: none found. Of the 1493 other crates of the generators with `unsafe` (without
`immutable_static_harnesses.py`), none is lowered differently, so none reads a `Box` where the check
applies. The 192 older crates of this script keep their results under both solvers (168 expected,
24 rejected).

Bounded evidence; no challenge is solved.

**Not covered, false proofs.** A dangling `Box<dyn Trait>`, and a `Box` of or a reference to an
uninhabited type (Miri reports both).

**Found on the way, not fixed.** Dropping a `Box` of a zero-sized value made from an address reads
FAILED (`invalid pointer freed`), also on master: a false alarm. `*b` of a `Box<[T]>` or
`Box<dyn Trait>` is rejected in a function with `unsafe` code.

Next: initialisation tracking (esbmc#12850) and esbmc#13361, both false proofs; then
`MaybeUninit::assume_init` (esbmc#13400) and `Vec::from_raw_parts`.

### Native frontend: reads of uninitialised heap memory (esbmc#12850)

Status: done in this PR (`vrs/fix-12850-uninit-heap-read`, esbmc#13497). Chosen by the rule that a wrong
verdict outranks a missing feature: Challenge 23 requires that no uninitialised memory is read, and its
entry above says that no SUCCESSFUL there excludes it.

The lowering follows one arbitrary heap byte, as Kani's `-Z uninit-checks` does, and asserts at each read
through a pointer that it is not an uninitialised byte of the value read.

Measured 2026-12-25 on ESBMC 8.9.0, master `c79b2301c` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3; nothing is copied from verify-rust-std
(`583ec8f9c776`, unchanged). CBMC was run only through Kani 0.69.0 on the fixtures.

`scripts/vrs/uninit_vec_harnesses.py` writes 224 crates: 4 element types, 4 ways to write the first `n` of
at most 3 elements of a `Vec`, `set_len`, and 7 ways to read an element at a nondeterministic position; a
`_fail` twin sets the length to `n + 1`. Miri agrees with the 224 expected verdicts on 4 inputs each. Plain
`esbmc main.rs`, 20 s:

| Result (224 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 112 (50%) | 224 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 112 (50%) | 0 |

False alarms: none found. Of the 2333 crates of the other generators with `unsafe`, 28 are lowered
differently, all of Ch23 (`set_len`, `spare_capacity_mut` and those of zero-sized elements). They keep their
verdicts under both solvers: 22 as expected, 6 (`append`, `insert` and `split_off` of `aligned` elements)
without a verdict in 20 s before and after. The time for all 252 crates is the same within 7%.

51 new fixtures, two of them `KNOWNBUG`: Miri agrees with the 51 expected verdicts on the inputs tried.
Kani 0.69.0 with `-Z uninit-checks` agrees on 37; it alarms on 10 programs that Miri accepts, stops at an
unsupported construct in 3 and gives no verdict on one in 100 s. After merging master `bc108fd23`, the 252
crates keep these verdicts and all 2015 Rust fixtures pass under both solvers.

Bounded evidence (3 elements); no challenge is solved.

**Not covered, false proofs.** Uninitialised stack memory, also when copied there from the heap
(esbmc#13501, fixed below); an uninitialised payload of an enum; padding of a `Box::new`
value, and padding that a typed write makes uninitialised again.

Next: esbmc#13501, a false proof whose fix `MaybeUninit::assume_init` (esbmc#13400) needs; then
esbmc#13400 and `Vec::from_raw_parts`. esbmc#13361 is claimed (esbmc#13503).

### Native frontend: invalid values in `bool` objects (esbmc#13361)

Status: done in this PR (`vrs/fix-13361-invalid-bool`, esbmc#13503). Chosen by the rule that a wrong
verdict outranks a missing feature: 28 of the 31 files in `doc/src/challenges` exclude "Producing an
invalid value". The other entry of the previous "Next", esbmc#12850, is claimed (esbmc#13497).

Measured 2026-12-25 on ESBMC 8.9.0, master `bc108fd23` with and without this PR, Linux x86_64,
LLVM 22.1.6, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged) except the Ch8 and Ch30 crates' code. CBMC was not run on
these crates.

`scripts/vrs/invalid_local_harnesses.py` gains 32 crates: `bool` and `(bool,)`, whose byte is written
through a pointer, read in 8 ways. Miri agrees with the 32 expected verdicts. Plain `esbmc main.rs`,
20 s:

| Result (32 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 14 (43.8%) | 28 (87.5%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 14 (43.8%) | 0 |
| rejected (`MaybeUninit::assume_init`, esbmc#13400) | 4 (12.5%) | 4 (12.5%) |

False alarms: none found. The 1521 other crates of the generators with `unsafe` (without
`immutable_static_harnesses.py`), 10 s each: no verdict changes under either solver. Without a verdict
in 10 s are 80 on master and 79 with this PR under Bitwuzla, 103 and 101 under Z3; 101 are rejected.
Five Ch3 `_fail` crates report another of their violated properties first under Bitwuzla.

Bounded evidence (arrays of 3 elements); no challenge is solved.

**Found on the way, not fixed, false proofs, also on master.** A write to the `bool` niche of an
`Option<bool>` (esbmc#13508), and a read of the discriminant of an enum with an invalid niche tag
(esbmc#13509).

Next: initialisation tracking on the stack (esbmc#13501), esbmc#13509 and esbmc#13508, all false
proofs; then `MaybeUninit::assume_init` (esbmc#13400), which needs esbmc#13501
to be sound, and `Vec::from_raw_parts`.

### Native frontend: reads of uninitialised stack memory (esbmc#13501)

Status: done in this PR (`vrs/fix-13501-uninit-stack`, esbmc#13529). Chosen by the rule that a wrong verdict
outranks a missing feature; `MaybeUninit::assume_init` (esbmc#13400) also needs it to be sound.

The byte that esbmc#12850 follows may now also be one of a `MaybeUninit::uninit()`. It moves with copies by
value, arguments, results and `Box::new`, and writes to a local by name initialise it.

Measured 2026-12-26 on ESBMC 8.9.0, master `cc025a420` with and without this PR, Linux x86_64, LLVM 18.1.3,
Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from verify-rust-std
(`583ec8f9c776`, unchanged) except the Ch8 and Ch30 crates' code. CBMC was run only through Kani 0.69.0 on
the fixtures.

52 fixtures, 49 of them new: master fails the 25 that read uninitialised memory, this PR passes all under
both solvers, and Miri agrees with all.

False alarms: none found. Of the 1745 crates of the generators with `unsafe` (without
`immutable_static_harnesses.py`), 280 are lowered differently. Plain `esbmc main.rs`, 20 s:

| Crates lowered differently | Bitwuzla and Z3, the same on master and with this PR |
|---|---|
| `uninit_vec` (224) | 224 as expected |
| Ch23 (30) | 24 as expected, 6 without a verdict |
| Ch17 `get_disjoint_unchecked_mut` (4) | 4 as expected |
| Ch8 (22) | no verdict in the 12 (Bitwuzla) and 9 (Z3) measured before the last change; the others were not run |

The time for the first three rows grows by 5% under Z3 and by less than 1% under Bitwuzla.

Bounded evidence; no challenge is solved.

**Not covered, false proofs.** Bytes of a union outside the field it was built with (esbmc#13531, found on
the way), an uninitialised payload of an enum, and padding, as for the heap.

Next: `MaybeUninit::assume_init` (esbmc#13400), then `Vec::from_raw_parts`.

### Native frontend: discriminant reads of an invalid niche tag (esbmc#13509)

Status: done in this PR (`vrs/fix-13509-niche-tag-range`, esbmc#13511). Chosen by the rule that a wrong
verdict outranks a missing feature: 28 of the 31 files in `doc/src/challenges` exclude "Producing an
invalid value". Of the other open false proofs, esbmc#12850 (esbmc#13497) and esbmc#13361
(esbmc#13503) are claimed, and esbmc#13501 and esbmc#13508 build on those PRs.

Measured 2026-12-25 on ESBMC 8.9.0, master `bc108fd23` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla and Z3 4.13.3; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged) except the Ch8 and Ch30 crates' code. CBMC was not run on
these crates: Kani 0.69.0 does not support the check for `Option<char>`.

`scripts/vrs/niche_tag_harnesses.py` writes 70 crates: 5 enums (`Option<char>`,
`Option<Option<char>>`, three variants over a `char`, `Option` of an enum with a gap between its
discriminants, `Option<Ordering>`) whose bits are nondeterministic and whose discriminant alone is read
in 7 ways. Miri agrees with the 70 expected verdicts on 6 to 9 boundary inputs each. Plain
`esbmc main.rs`, 60 s:

| Result (70 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 42 (60%) | 70 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 21 (30%) | 0 |
| wrong verdict (FAILED, expected SUCCESSFUL) | 7 (10%) | 0 |

The false alarms were the `Option` of the enum with a gap: rustc reads its tag anywhere in the range of
the inner discriminants. None found in the other generators' crates: of the 1521 with `unsafe` (without
`immutable_static_harnesses.py`), none is lowered differently.

Bounded evidence; no challenge is solved.

**Not covered, false proofs.** An enum that has a niche in Rust but a tag of its own here, which the write
does not reach (esbmc#13508): `Option<bool>`, `Option<(char, ())>`, an enum with an uninhabited variant.

Next: esbmc#13501 and esbmc#13508 once esbmc#13497 and esbmc#13503 are merged, both false proofs; then
`MaybeUninit::assume_init` (esbmc#13400, 28 crates of `invalid_local_harnesses.py`) and
`Vec::from_raw_parts`.

### Native frontend: the niche of a `bool` (esbmc#13508)

Status: done in this PR (`vrs/fix-13508-bool-niche`, esbmc#13539). Chosen by the rule that a wrong
verdict outranks a missing feature: it was the last false proof under "Next" of the previous entries.

Measured 2026-12-26 on ESBMC 8.9.0, master `28c55810f` with and without this PR, Linux x86_64,
LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from
verify-rust-std (`583ec8f9c776`, unchanged) except the Ch8 and Ch30 crates' code. CBMC was not run on
these crates.

`scripts/vrs/niche_tag_harnesses.py` gains 56 crates: `Option<bool>`, `Option<Option<bool>>`, `Option`
of a struct with a `bool`, and `ControlFlow<bool>`, whose byte is nondeterministic and whose
discriminant alone is read in 7 ways. Plain `esbmc main.rs`, 60 s:

| Result (56 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 0 | 56 (100%) |
| rejected (raw pointer cast of a type whose layout differs from Rust's) | 56 (100%) | 0 |

Miri agrees with the 56 expected verdicts on 6 boundary inputs each. On master the wrong verdicts need
a write through a pointer to the payload, as in esbmc#13508.

None of the 1777 other generated crates with `unsafe` (without `immutable_static_harnesses.py`) is lowered
differently (`--goto-functions-only`), so no verdict on them can change.

Bounded evidence; no challenge is solved.

**Found on the way, not fixed, a false proof, also on master.** An enum with an uninhabited variant
beside its niche keeps a tag of its own, which a write to the niche does not reach (esbmc#13541).

Next: esbmc#13541; then `MaybeUninit::assume_init` (esbmc#13400) and `Vec::from_raw_parts`.

### Challenge 23 (`Vec` part 1): `<[T; N]>::try_from(Vec<T>)` (PR vrs/vec-try-into-array)

Status: done in this PR (`vrs/vec-try-into-array`, esbmc#13563). Chosen from the entry below: with `into_iter`
of a zero-sized `T` (esbmc#13556, open), it blocks the most Ch23 crates, 4.

The driver now admits alloc's own body, which needs nothing new: `set_len(0)`, a `ptr::read` of the array
from the buffer, and the drop of the emptied vector.

Measured 2026-12-26 on ESBMC 8.9.0, master `0fa7b1b09` with this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, the crates and flags of the entry below; its column is
repeated as "before", not run again:

| Result (180 crates), the same under Bitwuzla and Z3 | Before | This PR |
|---|---|---|
| expected verdict | 166 (92.2%) | 170 (94.4%) |
| wrong verdict | 0 | 0 |
| UNKNOWN at bound 8 | 4 (2.2%) | 4 (2.2%) |
| rejected by the frontend | 10 (5.6%) | 6 (3.3%) |

The 4 `try_from` crates change; Kani 0.69.0 (CBMC 6.11.0) gives the same verdict on them. Still rejected:
`into_iter` of a zero-sized `T` (4) and `extend_from_within` of a zero-sized `T` of alignment 4 (2).

**Bounded evidence**: 3 elements of `u8` and `u32`. The challenge requires arbitrary length and a generic
`T`, so it is not solved.

**Found on the way, not fixed, a false alarm, also on master.** Pointers copied out of a `Vec` buffer inside
an array or struct lose their target (esbmc#13564, `github_13564_pass`), so `try_from` of a `Vec<Box<T>>` or
`Vec<&T>` can read an invalid object. Dereferences of such a pointer are not proved: a read is
nondeterministic, a write reports `invalid pointer`.

Next: esbmc#13564, then `extend_from_within` of a zero-sized `T` of alignment 4.

### Challenge 23 (`Vec` part 1): `Vec::from_raw_parts` (PR vrs/vec-from-raw-parts)

Status: done in this PR (`vrs/vec-from-raw-parts`, esbmc#13551). Chosen as the next item of the entry
above: esbmc#13541 and `MaybeUninit::assume_init` are merged, and `from_raw_parts` is a Ch23 target.

The call asserts the contract of "Memory layout" in `std::vec` that alloc's body does not check: an
aligned pointer that, unless the size of `T` or the capacity is zero, is the start of a live heap
allocation of exactly `capacity` elements made with `T`'s alignment. alloc's own body then runs, with its
checks of the length and of null.

Measured 2026-12-26 on ESBMC 8.9.0, master `a863a85a4` with and without this PR, Linux x86_64, LLVM
18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged,
nothing is copied). `scripts/vrs/ch23_harnesses.py` gains 4 crates (`from_raw_parts` of `()` and of a
zero-sized type of alignment 4). 156 crates run with plain `esbmc main.rs`, 20 s; the 24 that do not
terminate so (`append`, `insert`, `remove`, `split_off` of the aligned type, `retain_mut`, `dedup_by`)
with `--incremental-bmc --max-k-step 8`:

| Result (180 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 158 (87.8%) | 166 (92.2%) |
| wrong verdict | 0 | 0 |
| UNKNOWN at bound 8 (`append`, `insert`, `remove`, `split_off` of the aligned type) | 4 (2.2%) | 4 (2.2%) |
| rejected by the frontend | 18 (10.0%) | 10 (5.6%) |

The 8 crates that change are those of `from_raw_parts`, at most 0.5 s each. Kani 0.69.0 (CBMC 6.11.0)
gives the same verdict on those 8. First stopping construct of the 10 still rejected:

| Function | Crates | Stops at |
|---|---|---|
| `try_from` | 4 | call to `<[T; N]>::try_from(Vec<T>)` in the crate |
| `into_iter` of a zero-sized `T` | 4 | expression in `ptr/mut_ptr.rs:150` |
| `extend_from_within` of a zero-sized `T` of alignment 4 | 2 | expression in `ptr/mod.rs:889` |

**Bounded evidence**: the `u8` and `u32` crates have 3 elements; `from_raw_parts` of a zero-sized type is
checked for every length.
The challenge requires arbitrary length and a generic `T`, so it is not solved. That the first `length`
elements hold valid values is not asserted, only a read of one that does not is reported.

Next: `into_iter` of a zero-sized `T`, then `<[T; N]>::try_from(Vec<T>)`, 4 crates each.

### Challenge 23 (`Vec` part 1): `into_iter` of zero-sized elements (PR vrs/iterate-zero-sized)

Status: done in this PR (`vrs/iterate-zero-sized`, esbmc#13556). Chosen as the next item of the entry for
`Vec::from_raw_parts` (esbmc#13551).

`vec::IntoIter` counts elements of size zero by the distance between two pointers, one of them a `NonNull`
transmuted to `usize`, where the frontend stopped. It now lowers to the address, as for a raw pointer.
Such a transmute written in the crate stays rejected.

Measured 2026-12-26 on ESBMC 8.9.0, master `b85037e14` with and without this PR, Linux x86_64, LLVM 18.1.3,
Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12 (the version CI uses). Nothing is copied from
verify-rust-std. The 4 `into_iter` crates of `scripts/vrs/ch23_harnesses.py` for zero-sized types now take
any length instead of at most 3. Without the 4 crates that esbmc#13551 adds:

| Result (176 crates) | Master | This PR |
|---|---|---|
| rejected by the frontend | 14 (8.0%) | 10 (5.7%) |
| lowered | 162 (92.0%) | 166 (94.3%) |

The 162 crates master lowers have the same lowered MIR with this PR, so they were not run again. The 4 new
ones (`into_iter_unit`, `into_iter_aligned` and their `_fail` twins) give the expected verdict under Bitwuzla
and Z3 with plain `esbmc main.rs`, in at most 0.8 s of solving. Kani 0.69.0 (CBMC 6.11.0) agrees on the 4 for
fewer than 2^46 elements. For any length it fails both passing crates, a false alarm: native runs and Miri
pass at `usize::MAX` elements, and Kani's threshold moves with CBMC's `--object-bits`.

**Evidence.** `into_iter`, `next` and `len` of a zero-sized `T` are checked for every length, for two types.
The challenge asks for a generic `T`, and the `u8` and `u32` crates have 3 elements, so it is not solved.

**Not covered.** Iterators over slices of zero-sized elements (`iter`, `drain`) store the length in a pointer
and stay rejected. A loop over a `vec::IntoIter`, or its drop when elements with drop glue remain, needs
`--incremental-bmc`.

**CI.** `vec_option_bool_mixed_pass` exceeds 120 s under Z3 4.8.12 on master, which fails the Rust job of
esbmc#13551; esbmc#13553 changes the fixture, and this PR takes that commit. Earlier entries measured with Z3 4.13.3.

Next: `<[T; N]>::try_from(Vec<T>)` (4 crates), then `extend_from_within` of a zero-sized `T` of alignment 4 (2).

### Native frontend: pointers copied out of a `Vec` of structs (esbmc#13564)

Status: done in this PR (`vrs/fix-13564-struct-element-pointers`, esbmc#13578). Chosen as the next item of the
entry for `<[T; N]>::try_from(Vec<T>)`, a Ch23 target.

The issue reports a false alarm. It is also a false proof: master (`c4628c084`) reports SUCCESSFUL under
Bitwuzla and Z3 for an out-of-bounds read through such a pointer (`github_13564_oob_fail`), for one with
no `Vec` (`struct_pointer_array_copy_oob_fail`), and in C (`value_set_struct_element_packed_fail`). Kani
0.69.0 and Miri report the two Rust ones. Entries above that copy arrays of pointers were measured with this gap.

Three causes in `src/pointer-analysis/value_set.cpp` (shared code, so the PR carries `needs-svcomp-run`): the
addresses in an array of pointers were lost when its bytes were stored, when the bytes were read back as an
array, and when a propagated value still named an array that had left scope.

Measured 2026-12-26 on ESBMC 9.0.0, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0,
Z3 4.13.3. Crates of `scripts/vrs/ch23_harnesses.py` and `ch24_harnesses.py`, plain for 20 s, then
`--incremental-bmc --max-k-step 8` for 60 s; nothing is copied from verify-rust-std:

| Result, the same under Bitwuzla and Z3 | Ch23 (180), master | Ch23, this PR | Ch24 (94), master | Ch24, this PR |
|---|---|---|---|---|
| expected verdict | 174 (96.7%) | 174 (96.7%) | 94 (100%) | 94 (100%) |
| wrong verdict | 0 | 0 | 0 | 0 |
| UNKNOWN at bound 8 | 4 (2.2%) | 4 (2.2%) | 0 | 0 |
| rejected by the frontend | 2 (1.1%) | 2 (1.1%) | 0 | 0 |

No crate has an array of pointers, so none changes; the fixtures show the effect.

**Bounded evidence**, as in the entries for Ch23 and Ch24: neither is solved.

**Cost.** Symex of a struct with an array of 512 pointers copied through the heap: 2.3 s to 4.1 s; 1024: 11.5 s to
16.1 s; 1024 integers: 13.4 s to 17.6 s (one noisy run each).

**Not covered.** The `HashMap` growth case (`hash_map_growth_dangling_fail`); esbmc#13595 has since fixed it.

Next: the 4 UNKNOWN Ch23 crates of the aligned type. esbmc#13597 has since lowered the 2 rejected ones.

### Challenges 18 and 23: iterators over slices of zero-sized elements (PR vrs/iterate-zero-sized-slices)

Status: done in this PR (`vrs/iterate-zero-sized-slices`, esbmc#13597). Chosen from the entry for
`<[T; N]>::try_from(Vec<T>)`: esbmc#13564 is claimed by esbmc#13578, and `extend_from_within` of a zero-sized `T`
of alignment 4 was the last construct Ch23 crates stopped at. It stops where `slice::Iter` stores the number of
elements left in a pointer (`ptr::without_provenance`), which also blocked the zero-sized arms of Ch18's Part 1.

Measured 2026-12-26 on ESBMC 9.0.0, master `6602829f0` with and without this PR, Linux x86_64, LLVM 18.1.3,
Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776` (unchanged, for the
challenge text only: nothing is copied).

`scripts/vrs/ch18_harnesses.py` gains 80 crates: 20 methods over `()` and a zero-sized type of alignment 4, each
with a `_fail` twin. 14 are methods of `Iter`, with `next`, `next_back` and `into_slice` of `IterMut` and one call
each of `Chunks`, `ChunksMut`, `RChunks` and `Windows`. The slice has any length up to `usize::MAX`, except for
`fold`, `for_each`, `position` and `rposition`, which loop and take at most 3 elements.

| Ch18, zero-sized `T` (80 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict, plain BMC | 16 (20.0%) | 72 (90.0%) | 68 (85.0%) |
| expected verdict, only with `--incremental-bmc --max-k-step 8` (`fold`, `for_each`) | 0 | 8 (10.0%) | 8 (10.0%) |
| wrong verdict | 0 | 0 | 0 |
| no verdict | 0 | 0 | 4 (5.0%): `nth`, `nth_back`, 300 s |
| rejected by the frontend | 64 (80.0%) | 0 | 0 |

Kani 0.69.0 (`#[kani::unwind(5)]`) gives the expected verdict on 80 of 80.

| Ch23 (180 crates) | Master | This PR |
|---|---|---|
| rejected by the frontend | 2 (1.1%) | 0 |
| lowered | 178 (98.9%) | 180 (100%) |

The 178 crates have the same GOTO program with this PR, so they were not run again. The 2 new ones
(`extend_from_within_aligned` and its `_fail` twin) give the expected verdict with `--incremental-bmc --max-k-step 8`
in at most 4 s (Bitwuzla) and 19 s (Z3), not with plain BMC in 60 s; Kani agrees on both.

**Evidence.** For two zero-sized types, 16 of the 20 methods are checked for every length (`nth` and `nth_back`
under Bitwuzla only). The challenges ask for a generic `T`; for a `T` with bytes the lengths stay bounded (8
elements in Ch18, 3 in Ch23). Neither is solved.

**Not covered.** `advance_by` and `advance_back_by` (unstable), and Part 2 for zero-sized `T` beyond the four calls
above. A loop over `next_back` or `nth` needs `--incremental-bmc`: they write the number through a `&mut usize`,
which symex does not fold. `ptr::without_provenance` called from the crate stays rejected.

Next: no Ch23 crate is rejected any more. By the ranking of the Ch10 entry, `from_utf16{le,be}{,_lossy}` (16 crates),
to be re-measured first; then a fold of a constant read through a pointer cast, for the loops above.

### Challenge 10 (`String`): `from_utf16le`, `from_utf16be` and their `_lossy` forms (PR vrs/string-from-utf16)

Status: done in this PR (`vrs/string-from-utf16`, esbmc#13606). Chosen by the ranking of the Ch10 entry, measured
again: of the 60 Ch10 crates master `86dfb2e2d` rejects 24 (36 in that entry), these 16 and the 8 of `retain` and
`replace_range`, still at `drop_in_place`.

rustc exports no MIR for these functions, nor for `String::from_utf16`, which two of them call. The driver takes
their bodies from `src/rust-frontend/runtime.rs`, copied from alloc of the pinned toolchain (`string.rs`, rustc
`f53b654a8`), `align_to` included. The edits: the error comes from a function the driver fills, as its field is
private; the two byte orders share a macro; the bodies are `#[inline]`, so that rustc exports them; one `let` names
its type. What they call (`decode_utf16`, `align_to`, `push`, `collect`) is
rustc's MIR. A copy is not the standard library.

**Gap to the challenge.** verify-rust-std `583ec8f9c776` is newer than the pinned toolchain. There the strict forms
call a private `from_utf16_units`, and `FromUtf16Error` tells a lone surrogate from an odd length. That code was
not run.

Measured 2026-12-26 on ESBMC 9.0.0, master `86dfb2e2d` with this PR, Linux x86_64, LLVM 22.1.6, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, 4 jobs, 15 GB. The crates of `scripts/vrs/ch10_harnesses.py` are
unchanged:

| Result (16 crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict, plain BMC, 10 s | 0 | 4 (25.0%) | 4 (25.0%) |
| expected verdict, only with `--incremental-bmc --max-k-step 8`, 60 s | 0 | 4 (25.0%) | 0 |
| wrong verdict | 0 | 0 | 0 |
| no verdict (time, or memory for `from_utf16le_lossy_ascii_fail`) | 0 | 8 (50.0%) | 12 (75.0%) |
| rejected by the frontend | 16 (100%) | 0 | 0 |

The 4 of plain BMC are the `surrogate` crates of `from_utf16be` and `from_utf16be_lossy`. Bitwuzla adds
`from_utf16be_ascii`, both `from_utf16be_lossy_ascii` crates and `from_utf16le_surrogate_fail`.

**Bounded evidence**: 2 code units. The challenge asks for any length, so it is not solved.

**Little-endian.** 7 of the 8 `from_utf16le*` crates have no verdict under either solver, and no fixture gives
`from_utf16le_lossy` one: `align_to` branches on the address of the slice, which symex does not fold even for an
object aligned to 2, so the length of the `u16` slice is symbolic and the loop has no constant bound.

Next: `retain` and `replace_range` (8 crates, the last Ch10 rejections), or folding the low bits of the address of
an object whose alignment is known, for `align_to` here and in Challenge 17.

### Native frontend: writes to immutable captured variables of any environment (esbmc#13630)

Status: done in this PR (`vrs/fix-13630-captured-write`, esbmc#13644). Chosen by the rule that a wrong verdict outranks a
missing feature: "Mutating immutable bytes" is among the behaviours 24 of the 31 files in `doc/src/challenges` exclude. The
other open false proofs are claimed (esbmc#13564, esbmc#13622, esbmc#13631, esbmc#13632).

Measured 2026-12-27 on ESBMC 9.0.0, master `b790b0945` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0 and Z3 4.13.3; nothing is copied from verify-rust-std (`583ec8f9c776`, unchanged) except
the Ch8 and Ch30 crates' code. CBMC was not run: Kani has no check for such writes.

`scripts/vrs/immutable_static_harnesses.py` gains 336 crates: the 12 writing functions over 7 integer types, on a
nondeterministic element of a 4-element array captured by a boxed closure (`box_*`) or by one that also changes another
captured variable (`mixed_*`), with and without `mut`. Miri agrees with the 48 `u16` ones. Plain `esbmc main.rs`, 30 s:

| Result (336 new crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict | 168 (50%) | 336 (100%) |
| wrong verdict (SUCCESSFUL, expected FAILED) | 168 (50%) | 0 |

False alarms: none found. None of the 1987 crates of the other generators with `unsafe` gets the new assertion: their
closures capture only `mut` variables by value.

Bounded evidence (4 elements); no challenge is solved.

**Not covered, false proofs, all `KNOWNBUG` fixtures.** A write between two calls of the closure, one to a captured
variable with a destructor in a closure called by value, and one to a variable that an `async` block captured.

Next: `from_utf16{le,be}{,_lossy}` of Ch10 is claimed (esbmc#13606); then a fold of a constant read through a pointer cast, for
the `next_back` and `nth` loops of Ch18.

### Challenge 10 (`String`): `retain` and `replace_range` (PR vrs/string-retain-replace-range)

Status: done in this PR (`vrs/string-retain-replace-range`, esbmc#13686). Chosen by the ranking of the `from_utf16` entry: these
two functions block the last 8 of the 60 Ch10 crates the frontend rejects.

The driver admits alloc's module `vec::splice`, which `replace_range` calls, and builds the `drop` of the guard in `retain`,
for which rustc exports no MIR: `self.s.vec.set_len(self.idx - self.del_bytes)`, without its `debug_assert!`, as in the
distributed alloc. `Vec::splice` is supported with it.

Measured 2026-12-27 on ESBMC 9.0.0, master `9fa69a314` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.8.12, 4 jobs, 15 GB. Nothing is copied from verify-rust-std (`583ec8f9c776`, unchanged). The crates of
`scripts/vrs/ch10_harnesses.py` are unchanged:

| Result (8 crates), the same under Bitwuzla and Z3 | Master | This PR |
|---|---|---|
| expected verdict, plain BMC, at most 0.9 s (`retain_wide`, `replace_range_wide` and their `_fail` twins) | 0 | 4 (50%) |
| no verdict: plain BMC 10 s, and `--incremental-bmc --max-k-step 8` 60 s, which reaches bound 2 (the `ascii` crates) | 0 | 4 (50%) |
| wrong verdict | 0 | 0 |
| rejected by the frontend | 8 (100%) | 0 |

Kani 0.69.0 (CBMC 6.11.0, `#[kani::unwind(8)]`) gives the same verdict on the 4 `wide` crates. It has none on the `ascii`
ones: out of memory (15 GB, beside other jobs) or 100 s.

The other 52 Ch10 crates have the same lowered MIR as on master, so they were not run again. None of the 60 is rejected any more.

**Bounded evidence**: one string of 3 chars. The challenge asks for any length, so it is not solved.

**The `ascii` crates.** The string is built with `push` of nondeterministic chars, so its length, and with it the bound of
every loop, is symbolic.

**Fixed on the way, a false proof on master.** The driver matched two functions of core (`simd_contains`, `StrSearcher::new`)
by path alone, so a crate's own function in a module `std::str::pattern` got core's model (`user_simd_contains_fail`).

Next: no Ch10 crate is rejected any more, so the obstacle is the symbolic length: folding the low bits of the address of an
object whose alignment is known (`align_to`, 7 crates here, and Challenge 17), then a fold of a constant read through a pointer
cast, for the `next_back` and `nth` loops of Ch18.

### Challenge 4 (`btree::node`): harnesses measured, ranges across leaf nodes (esbmc#13657)

Status: done in this PR (`vrs/fix-13657-btree-range-nodes`, esbmc#13702). Chosen by the rule that a wrong verdict outranks a
missing feature: esbmc#13657 was a false alarm in `alloc::collections::btree`, the module of Challenge 4 (open, tracking issue
#77), first in the ranking by goto-binaries and not measured with this frontend before.

`BTreeMap::range` compares the pointers to two leaf nodes to find its end. The frontend accepted `==` of pointers to two objects
only for a call from the crate. It now does for two nodes, both live and at their start, and symex folds the comparison, without
which a loop over the range did not end.

Measured 2026-12-27 on ESBMC 9.0.0, master `b589456d2` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776` (unchanged, for the challenge text only: alloc's
MIR runs, nothing is copied). `scripts/vrs/ch4_harnesses.py` writes 100 crates: 25 uses of a `BTreeMap<u8, V>`, `V` being `u8` and
`u32`, each with a `_fail` twin. The keys are concrete, 4 to 19 of them, and the values depend on a nondeterministic one. They
split, merge and rebalance nodes and walk the tree from both ends. Plain `esbmc main.rs`, 60 s, 7 GB, 4 jobs:

| Result (100 crates) | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 76 (76%) | 96 (96%) | 96 (96%) |
| wrong verdict, a false alarm | 10 (10%) | 0 | 0 |
| FAILED as expected, but by the same false alarm | 10 (10%) | 0 | 0 |
| no verdict (`values_mut`) | 4 (4%) | 4 (4%) | 4 (4%) |
| rejected by the frontend | 0 | 0 | 0 |

The 20 crates that change are those of `range` and `range_mut` over two or three leaves. Native runs on 12 seeds agree with the
expected verdict on all 100. CBMC was not run
on them: Kani 0.69.0 has no verdict in 150 s on `range_next_u8` (`unwind(21)`).

**Bounded evidence.** The challenge asks for loops of any length and a generic `K` and `V`, so it is not solved.

**Gap to the challenge.** Its functions are private, so the crates reach them only through the public API, not one by one or
with contracts, as the Kani harnesses of its PR #684 do inside `node.rs`. A submission needs those harnesses there, run by
the ESBMC `--binary` workflow. The crates have no `unsafe` code, so reads of uninitialised memory in a node are not reported.

**Found on the way.** Comparing two maps whose values are raw pointers crashes the driver, on master too (esbmc#13705).

Next: esbmc#13705, then the 4 `values_mut` crates, then symbolic keys, which need `--incremental-bmc` and run out of 4 GB.

### Native frontend: raw pointers compared by std's `==` (esbmc#13705)

Status: done in this PR (`vrs/fix-13705-library-pointer-eq`, esbmc#13771). Next item of the entry above: a crash in the module
of Challenge 4.

The crash was wider than the issue says. The frontend asked for the name of every caller of a pointer comparison, and closures
have none, so `contains`, `dedup`, `Iterator::eq` and `==` of `LinkedList`s of raw pointers crashed too. `==` of `Vec`s, arrays
and `VecDeque`s of them was a false alarm. It now asks only for the name of the function that compares.

Measured 2026-12-27 on ESBMC 9.0.0, master `8c321d7bc` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12; nothing is copied from verify-rust-std (`583ec8f9c776`, unchanged).
`scripts/vrs/ch4_harnesses.py` gains 4 crates, which compare two maps of 12 raw pointers. Plain `esbmc main.rs`, 60 s, 7 GB:

| Result (4 new crates) | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 0 | 4 (100%), 8 to 29 s | 4 (100%), 7 to 39 s |
| internal compiler error | 4 (100%) | 0 | 0 |

Native runs agree with the 4 expected verdicts. CBMC was not run on them.

The other 100 Ch4 crates, and the 5316 of the other generators, have the same lowered MIR as on master, so they were not run
again.

Bounded evidence (12 keys, concrete); no challenge is solved.

Next: the 4 `values_mut` crates of Ch4, then symbolic keys, which need `--incremental-bmc` and run out of 4 GB.

### Challenge 4 (`btree::node`): writes through `values_mut` and `iter_mut` (PR vrs/pin-nested-updates)

Status: done in this PR (`vrs/pin-nested-updates`, esbmc#13796). Next item of the entry above: the 4 `values_mut` crates of
Ch4, the only ones of the 104 without a verdict.

The cause is in symex, not in the frontend, and C has it too. `*v ^= x` writes a value that symex does not propagate. Symex then
replaced the whole member of the object that holds it by a read, and dropped the constants in that member. A node is two one-field
structs below its allocation, so its length and parent were lost and `next_kv` had no last iteration. `*v = x` was not affected,
nor was an object whose constants are direct members. The updates inside the member are now pinned one by one, and an update that
a newer one of the same field hides is dropped, without which symex time was cubic in the number of writes.

Measured 2026-12-27 and 28 on ESBMC 9.0.0, master `0486a02fa` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). Plain
`esbmc main.rs`, 60 s, 4 jobs, 4.5 GB:

| Result (104 crates of `scripts/vrs/ch4_harnesses.py`) | Master (entries above) | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 100 (96%) | 104 (100%) | 104 (100%) |
| wrong verdict | 0 | 0 | 0 |
| no verdict | 4 (4%) | 0 | 0 |

The 4 crates take 2 to 4 s. `ne_pointers` under Z3 counts from runs with 7 GB (6 of 6): with 4.5 GB it sometimes ends in
`SMT solver failed`, on master too.

The 897 crates of Ch10, Ch16, Ch18 and Ch22 to Ch26 and Ch31 have the same result with and without this PR (Bitwuzla, 10 s,
4.5 GB): 702 a verdict, 172 none, 23 rejected by rustc or the driver. So the `ascii` crates of Ch10 and the `next_back` loops of
Ch18 have another cause.

CBMC was not run: Kani 0.69.0 had no verdict on a smaller map (`range_next_u8`, above).

**Cost.** Symex keeps more constants. The worst case found, writes that rotate over 32 slots four aggregates deep, takes 2.5 s
of symex for 600 writes, against 0.3 s on master. It is linear in the number of writes.

Bounded evidence (4 to 19 keys, concrete); the challenge asks for any length and a generic `K` and `V`, so it is not solved.

Next: symbolic keys in Ch4, which need `--incremental-bmc` and run out of 4 GB; then folding the low bits of the address of an
object whose alignment is known (`align_to`, Ch10 and Ch17).

### Challenges 10 and 17: the low bits of an address of known alignment (PR vrs/fold-address-low-bits)

Status: done in this PR (`vrs/fold-address-low-bits`, esbmc#13828). Next item of the entry for `retain` and `replace_range`.

`align_offset`, and with it `align_to`, computes `((p + a - 1) & -a) - p` and `p % size` on the integer of an address. Symex folded
the mask only under a cast back to a pointer, so the lengths of the parts were symbolic and a loop over one had no end, even for
an object whose alignment is known. C has the same gap. The integer itself is folded now, if the alignment that the address model
gives the object covers the mask. For an object of alignment 1, such as a `[u8; 4]`, nothing is folded.

Measured 2026-12-28 on ESBMC 9.0.0, master `0486a02fa` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged; only `runtime.rs`'s copies of alloc's
`from_utf16le*` are not the library itself). The generators gain 48 crates whose data starts at each distance from an aligned
address: `from_utf16le{,_lossy}` at an even and an odd address (Ch10, 16) and `align_to{,_mut}::<u32>` over 8 and 16 bytes at
distances 0 to 3 (Ch17, 32), each with a `_fail` twin. Plain `esbmc main.rs`, 20 s, 7 GB, 4 jobs:

| Result (48 new crates) | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 0 | 40 (83%) | 40 (83%) |
| wrong verdict | 0 | 0 | 0 |
| no verdict | 48 (100%) | 8 (17%): the `ascii` ones of Ch10 | the same 8 |

The 8 have a nondeterministic char, so the length of the string is symbolic, as for the other `ascii` crates of Ch10. CBMC was not
run on the crates; Kani agrees on 5 of the 7 new Rust fixtures (COVERAGE.md).

Measured again on 2026-12-30 on master `4845db6e5` with this PR (ESBMC 9.0.2, LLVM 20.1.2, Z3 4.8.12): the same 40 and 8 under
both solvers.

No verdict changes on the 517 existing crates of Ch1, 2, 6, 10, 16, 17 and 18 that use addresses, offsets or alignments (Bitwuzla, 6 s).

**Z3 time.** Z3 needs over 200 s for the fixture `format_debug_hash_map_order_pass` with the fold, and 40 s without it. Its formula
is smaller with the fold (324 claims left, not 364), and Z3's random seeds 1 to 5 take 17 to 42 s, against 30 to 84 s on master, so
only the default seed is unlucky there. CI has Z3 4.8.12, where seed 1 takes 127 and 139 s of CPU, over the 120 s limit, seed 2
24 s and the default 36 s. The fixture sets seed 2, which takes 33 s on 4.13.3.

**All crates on master.** The 3554 crates of `ch*_harnesses.py`, Bitwuzla, 6 s, 4 jobs beside a build, so the time limit hides some
verdicts of the entries above: 2890 (81.3%) the expected verdict, 0 wrong, 547 (15.4%) none, 117 (3.3%) rejected. The rejections by
construct:

| Construct | Crates |
|---|---|
| a library feature the driver does not admit: `nonzero_from_mut` | 24 |
| the same: `core_intrinsics` 8, `slice_swap_unchecked` 4, nine others 20 | 32 |
| `Box`, `Rc` and `Arc` of `MaybeUninit`: `assume_init` 9, `new_zeroed` 3, `new_uninit_slice` and `new_zeroed_slice` 4 | 16 |
| `Arc`'s `Weak`: `downgrade` 6, `new_cyclic` 1 | 7 |
| `dyn Debug` for `size_of_val` and `align_of_val` | 6 |
| a call in `Rc::from` 4, `Arc::from` 4 and `Box::from` 4 of slices | 12 |

**Bounded evidence** (4 to 16 bytes, one element type); no challenge is solved.

Next: admit `nonzero_from_mut` (Ch12, 24 crates), then `Box`, `Rc` and `Arc` of `MaybeUninit` (Ch29, Ch26, Ch27, 16 crates).

### Loop invariants written in the source: `esbmc::loop_invariant` (PR vrs/loop-invariant)

Status: done in this PR (`vrs/loop-invariant`, esbmc#13814). Third in the order of work of "Loop invariants for unbounded
loops": bounded loops are why no challenge is solved, and no other open PR works on them. It also fixes esbmc#13817, false
proofs of the shared pass, in C too.

`esbmc::loop_invariant(|| condition)` right before a loop of the crate is checked and then used in place of unwinding with
`--loop-invariant-check`. The closure may call functions but not write memory.

Measured 2026-12-28 on ESBMC 9.0.0, master `0486a02fa` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.8.12, 300 s, 7 GB. `scripts/vrs/loop_invariant_harnesses.py` writes 21 crates over `u8`, `u32` and `u64`
for three functions of Ch17, copied from `library/core/src/slice/mod.rs` of verify-rust-std `583ec8f9c776`; its first lines list
the edits. `esbmc main.rs --loop-invariant-check`:

| Crates | Length | Expected | Bitwuzla | Z3 |
|---|---|---|---|---|
| `binary_search_*` (3) | **any**, 1 to `isize::MAX` bytes | SUCCESSFUL | 3, 14 to 21 s | 3, 118 to 229 s |
| their `_fail` twins and `binary_search_index_*_fail` (6) | any | FAILED | 6 | 6 |
| `dedup_*`, `revswap_*` (6) | 4 and 8 elements, unwound | SUCCESSFUL | 6 | 6 |
| their `_fail` twins (6) | 4 and 8 elements | FAILED | 6 | 6 |

Without the option `binary_search_u32` has no verdict in 60 s, after more than 2600 unwindings. CBMC was not run on the crates;
Kani 0.69.0 verifies the fixture `loop_invariant_binary_search_pass` by unwinding (at most 16 elements).

**What is proved.** For the copy of `binary_search_by`, three element types, every nonempty length and a comparator that returns
anything: no undefined behaviour ESBMC checks, no panic, and an index in range. It is the first result here for any length in a
loop over a slice. **What is not:** a generic `T`, core's own function (a copy is not the standard library) and the rest of
Ch17, so the challenge is not solved.

**`dedup` and `revswap` stay bounded.** ESBMC checks their invariants on entry only, warns and unwinds: the pass cannot tell what
`mem::swap` writes through the references it is given.

**Limitations.** A loop is unwound, with a warning, if it may free memory (so `Vec::push` and a `Box` dropped in it), copies
uninitialised memory or calls through a function pointer. A slice reference or an enum that the loop reassigns gives a false
alarm. core's own loops cannot be annotated.

Next: the writes of a callee through a reference to a slice element (`mem::swap`), which `partition_dedup_by`, `reverse`,
`rotate_*` and Ch8's sorts need; then an invariant for `slice::Iter`, for the loops of Ch18, 20 and 22.

### Loop invariants: a loop that calls an annotated function (esbmc#13860)

Status: done in this PR (`vrs/fix-13860-callee-loop-invariant`). `--loop-invariant-check` aborted when a loop called a function whose
own loop has an invariant. No crate of the entry above has that shape, so no measurement changes and no challenge is solved.
Next: as in that entry.

### Challenge 12 (`NonZero`): `from_mut` and `from_mut_unchecked` (PR vrs/nonzero-from-mut)

Status: done in this PR (`vrs/nonzero-from-mut`, esbmc#14219). First in the ranking of rejected crates in the entry of esbmc#13828:
`nonzero_from_mut`, 24 crates of `scripts/vrs/ch12_harnesses.py`.

`from_mut` casts `&mut T` to `&mut Option<NonZero<T>>` and calls `as_mut`. The Ch12 entry above kept the feature out because reading
through that cast was a false alarm. The niche layout of esbmc#13028 removed the cause, so the PR only admits the feature and the
`unsafe` call of `from_mut_unchecked`, whose body in core asserts that the value is not zero.

Measured 2026-12-30 on ESBMC 9.0.2, master `d72042ef6` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust
`nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generator gains 36 crates:
a zero passed to `from_mut_unchecked`, and a write through the reference with a `_fail` twin, for the twelve integer types. CBMC's
verdict is that of Kani 0.69.0 (CBMC 6.11.0) on a mechanical copy of each crate. Plain `esbmc main.rs`, 60 s, 4 jobs:

| Result (60 `from_mut*` crates) | Master, both solvers | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| CBMC's verdict (36 SUCCESSFUL, 24 FAILED) | 0 | 60 (100%), at most 0.9 s | 60 (100%), at most 0.2 s |
| another verdict | 0 | 0 | 0 |
| rejected by rustc | 60 (100%; run under Bitwuzla, before a solver is used) | 0 | 0 |

The 12 `from_mut_<T>` crates have the body of the challenge's `nonzero_check_from_mut` harnesses, over every input of the type. The
`from_mut_unchecked` ones assume the contract's precondition instead of using `proof_for_contract`.

All 581 crates, plain, 10 s, 4 jobs, so the limit hides some verdicts of the Ch12 entry above:

| Result (581 crates) | Bitwuzla | Z3 |
|---|---|---|
| expected verdict | 543 (93.5%) | 523 (90.0%) |
| wrong verdict | 0 | 0 |
| rejected | 0 | 0 |
| no verdict | 38 (6.5%): `*_pow` 24, multiplications 11, `isqrt` 3 | 58 (10.0%): `*_pow` 24, multiplications 21, `count_ones` 8, `isqrt` 4, `checked_next_power_of_two` 1 |

**What is proved.** `from_mut` and `from_mut_unchecked` of core itself, for the twelve types and every input; no loop, so no bound.
**What is not:** the `*_pow` crates have an exponent loop without a bound that plain BMC finds. The challenge is resolved upstream, so
these crates are evidence about the frontend, not a submission.

Next: `Box`, `Rc` and `Arc` of `MaybeUninit` (Ch29, Ch26, Ch27, 16 crates), or `assume_init_ref` and `assume_init_mut` of slices
(esbmc#14129), which all 12 functions of the open Ch28 need but no crate measures yet.

### Challenges 26, 27 and 29: `assume_init` of `Box`, `Rc` and `Arc` (PR vrs/box-rc-assume-init)

Status: done in this PR (`vrs/box-rc-assume-init`, esbmc#14309). First by the ranking of the entry above: 16 crates stopped at
`assume_init`, `new_zeroed` or `new_uninit_slice`. Their entries above kept them out because initialisation was not tracked; it now is.

alloc's bodies only cast the pointer, so the contents are checked to be initialised where the crate calls `assume_init`. rustc exports
no MIR for the function that computes the layout of an `Rc` or `Arc` allocation; with a body for it `make_mut` and `from` a `Box` lower too.

Measured 2026-12-30 on ESBMC 9.0.2, master `a5cc740dc` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generators gain 17 crates: a box that nobody
wrote or that is partly written (`_fail`), and `new_zeroed` of `Rc` and `Arc`. Plain `esbmc main.rs`, 60 s, 4 jobs, 7 GB:

| Expected verdict | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| Ch26, 67 crates | 54 (80.6%) | 65 (97.0%) | 65 (97.0%) |
| Ch27, 67 crates | 47 (70.1%) | 58 (86.6%) | 58 (86.6%) |
| Ch29, 79 crates | 46 (58.2%) | 61 (77.2%) | 61 (77.2%) |

All others are rejected; none has a wrong verdict or runs out of time. With master `44c754c88c` merged, which has `Arc::downgrade`
(esbmc#14300), Ch27 has 65 (97.0%) under both solvers and the others are unchanged.

CBMC (Kani 0.69.0, `-Z uninit-checks`, unwind 20) gives the same verdict for 35 of the 37 crates that change. The other 2, `from` a `Box`, it fails
at a read inside alloc that Miri accepts, and without that option it agrees on them.

First construct of the 22 that are then left: `Box<[T]>` or `Box<str>` from a slice, cloned,
`default` or `into` 6, `Box<[T]>::try_into` an array 4, the cast to an `RcInner<[T]>` 4, `Box::from(T)` 1. The other 7 of Ch29 do not
compile: `from_non_null` 3 and `ThinBox` 1 are unstable, and `into_boxed_slice` 3 is not a method of `Box<T>`.

**What is proved.** For one allocation and every value of `u8`, `u32` and `i64`: the functions of alloc itself keep the value and have no
undefined behaviour that ESBMC checks. **Bounded evidence:** the slices have 2 or 3 elements, and Ch29 asks for any length and a generic `T`.
No challenge is solved. A submission needs contracts in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

**Limitations.** An invalid value in a slice, such as a `bool` of 2, is reported when it is read, not at `assume_init`.

Next: `Rc<[T]>` and `Arc<[T]>` from slices and their `new_uninit_slice` (4 crates here), `Box<[T]>` from a slice (6), or esbmc#14255, which
keeps the Dragon functions of Ch28 from a verdict.

### Challenge 28 (`flt2dec`): harnesses measured, zeroed allocations of any length (PR vrs/ch28-flt2dec)

Status: done in this PR (`vrs/ch28-flt2dec`, esbmc#14325). Chosen because the challenge is open and its text has no "unbounded" clause, and
because the last obstacles that the frontend had there (esbmc#14127, #14128, #14129, #14130, #14255) were fixed on 2026-12-30.

**The copy.** rustc exports no MIR for `digits_to_dec_str`, `digits_to_exp_str` or any function of Grisu and Dragon, which are neither generic nor
inline, so none of the 12 functions can be lowered from core. `scripts/vrs/ch28_harnesses.py` copies the module from verify-rust-std
`583ec8f9c776` (unchanged); its first lines list the edits. The copy and core's own functions (feature `flt2dec`, run natively) give the same
digits on 39910 floats, `format_exact` for 4 buffer lengths and 4 limits. A copy is not the standard library.

**The obstacle fixed here.** A slice of any length whose bytes are initialised could not be built: `alloc_zeroed` wrote its zeros in a loop.
It now fills the object in one assignment.

Measured 2026-12-30 on ESBMC 9.0.2, master `7cbe3589e` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0,
Z3 4.13.3, 2 jobs, 7 GB, some beside a build. A `_fail` crate counts only if it fails at `read of uninitialised memory`.

The six functions of `flt2dec/mod.rs`, for every `f32` and `f64`, every argument, digits and buffer of **any length**, at most 8 parts. The digit
generator is a closure that returns whatever its contract allows, as in verify-rust-std#760, whose buffers have at most 1024 bytes. Plain
`esbmc main.rs`, 300 s:

| 20 crates | Bitwuzla | Z3 |
|---|---|---|
| 10, expected SUCCESSFUL | 10, 0.7 to 10.3 s | 10, 2 to 51 s |
| 10 `_fail` twins | 10 | 10 |

CBMC (Kani 0.69.0, mechanical copy) verifies the 10 too. It also verifies the 10 twins: `-Z uninit-checks` does not support `MaybeUninit<Part>`, so it
cannot check the property the challenge is about. Miri (`-Zmiri-recursive-validation`) reports 9 of the twins; the random inputs did not reach the
edit in `any_to_shortest_exp_str_f64_fail`. It accepts the 10 on 4 inputs each.

The generators, without a stub or an assumption on the digits. `format_shortest` has a buffer of 17 bytes, the least it accepts, `format_exact` one of 5:

| Crates | Input | Bitwuzla | Z3 |
|---|---|---|---|
| 30 `_const` | one float each, 5 floats | 29, at most 11 s; `dragon_shortest` of `f64::MAX` out of memory | 29, at most 47 s; the same one no verdict |
| 6 `_limit_const` | one float, any `limit` | 3: `grisu_exact_opt` 2, 0.5 and 2.4 s\*; `dragon_exact` of 9.5, 114 s\*; none for the others | 2: `grisu_exact_opt`, 0.9 and 5.6 s\* |
| `grisu_exact_opt_f32`, `_f64` | **every finite float but 0** | 2, 116 and 169 s\* | none in 900 s (`_f32`; `_f64` not run) |
| `grisu_exact_opt_u8`, `grisu_shortest_opt_u8` | 1.0 to 255.0 | 2, 38 s each\* | 2, 166 and 428 s\* |
| `grisu_shortest_opt_f32`, `_f64` | every finite float but 0 | none in 900 and 120 s\* | none in 900 s (`_f32`; `_f64` not run) |
| `grisu_exact`, `grisu_shortest`, `dragon_exact`, `dragon_shortest`: `_u8`, `_f32`, `_f64` (12) | as named | none in 120 s\* | not run |
| 4 `_const_1e23f64_fail` | 1e23 | 3; `dragon_exact` none | 2 without `--incremental-bmc` |
| 12 `_u8_fail`, `_f32_fail`, `_f64_fail` | as named | 5 of 6 for Grisu\*, the sixth fails at the overflow that the unwritten digit causes; none for Dragon | 4 of the 4 `_u8` and `_f32` ones of `grisu_*_opt`\*; others not run |

\* with `--incremental-bmc`, 120 s, or 900 s where stated. No crate has a wrong verdict. CBMC was not run on these crates. Miri accepts the 30 `_const`
crates and reports the 4 twins of them.

With master `3b049310c` merged, the 20 crates of the first table (both solvers) and `grisu_exact_opt_f32` and `_f64` (Bitwuzla) have the same verdicts.

**What is proved.** For the copy: the six functions of `flt2dec/mod.rs`, given a generator that keeps its contract, have no panic and no undefined
behaviour that ESBMC checks, for every `f32` and `f64`, every argument, and digits and scratch buffers of any length. `grisu::format_exact_opt`,
with its own digit loops and arithmetic, has none for every finite `f32` and `f64` and a buffer of 5 bytes (Bitwuzla only).
**Bounded evidence:** everything else in the second table; at most 8 parts, of which the functions read the first 6, in the first.
**What is not.** The first table assumes that a generator returns a first digit other than `0`, and no digit only if the exponent is at most
`limit`; the second proves that only for the inputs in it. No challenge is solved. A submission needs harnesses in `core` run by the ESBMC
`--binary` workflow, as for Challenge 30.

**First obstacle of the rest.** The loops of `Big64x20::is_zero` and `mul_pow2`, and of `round_up`, run over a part of a fixed array whose length is
symbolic, so plain BMC unwinds them without end; `--incremental-bmc` bounds them, but gives no verdict within the limit.

Next: `grisu::format_exact_opt` with longer buffers and any `limit` (its result here is for 5 bytes and `i16::MIN`), then `format_shortest_opt`.
For Dragon, a bound that symex can see on the loops over `base[..size]` comes before the solver.

### Challenges 26, 27 and 29: `Rc<[T]>`, `Arc<[T]>` and `Box<[T]>` from slices (PR vrs/rc-arc-from-slice)

Status: done in this PR (`vrs/rc-arc-from-slice`, esbmc#14342). First by the ranking of the entry above: all 15 crates that were left
and compile stopped at a slice, a string or `Box::from`.

alloc allocates bytes and casts the pointer to an `RcInner<[T]>` or `ArcInner<[T]>`, which keeps the address and the length. That cast, the
copies of the elements and `Box::clone_from_ref` lower now, and `assume_init` of an `Rc` or `Arc` slice asserts that every element is
initialised. The slice must be at offset 16, so elements that `repr(align)` aligns to more are rejected.

Measured 2026-12-30 on ESBMC 9.0.2, master `67f8aac21` with and without this PR's driver, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generators gain 34 crates, 17 each for Ch26
and Ch27: a `Box<[T]>`, elements with drop glue, an array, a `str`, `collect`, `make_mut`, `new_uninit_slice` and `new_zeroed_slice`, each with a
`_fail` twin, and a slice that is partly written. Plain `esbmc main.rs`, 60 s, 7 GB:

| Expected verdict | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| Ch26, 84 crates | 67 (79.8%) | 84 (100%) | 84 (100%) |
| Ch27, 84 crates | 67 (79.8%) | 84 (100%) | 84 (100%) |
| Ch29, 79 crates | 61 (77.2%) | 72 (91.1%) | 72 (91.1%) |

None has a wrong verdict or runs out of time. The frontend rejects none, against 45 on master. With master `176cbd4a3` merged the
numbers of this PR are the same. With `cf73517df` merged they are too, except
`arc_new_cyclic` under Z3, which takes 100 s and exceeds 60 s with that master's driver as well. The other 7 of Ch29 do not compile (entry above).

CBMC (Kani 0.69.0, CBMC 6.11.0, unwind 20) gives the same verdict for 43 of the 45 crates that change. The other 2 are
`*_new_uninit_slice_partial_fail`, as it does not check initialisation by default; Miri reports the fixtures of that shape. With `-Z uninit-checks`
Kani fails the `Rc` and `Arc` crates because it does not support an `RcInner<[T]>`.

**What is proved.** For one allocation and every value of the elements that are nondeterministic: the functions of alloc itself keep the
elements and have no undefined behaviour that ESBMC checks. **Bounded evidence:** the slices have 2 or 3 elements, and the challenges ask for any
length and a generic `T`. No challenge is solved. A submission needs contracts in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: these three challenges have no rejected crate left, so the next gain is length: a copy of integers has no loop, so `from_slice` of any
length may be provable; `collect` and elements with a `Clone` need an invariant in alloc's loops. Otherwise esbmc#14255 (Ch28).

### Challenge 28 (`flt2dec`): harnesses measured, pointers in an enum assigned to an array element (esbmc#14317)

Status: done in this PR (`vrs/fix-14317-value-set-element-member`, esbmc#14318). Chosen because Ch28 is open, no crate measured it, and
`assume_init_ref` of slices, which its 12 functions need, is now supported. The measurement exposed a false proof, which outranks a
missing feature.

**The bug.** `let mut p = [None; 2]; p[1] = Some(&a);`, read at a symbolic index, gave a pointer to no object. A write through it was lost
(`github_14317_fail` was proved) and a read gave any value. The cause is in `value_set.cpp`, and C has it too: a pointer in a nested
struct assigned to an array element (`regression/esbmc/github_14317_fail` was proved).

**Harnesses.** `scripts/vrs/ch28_value_set_harnesses.py` writes 88 crates. `flt2dec` is behind a feature the driver does not admit (`E0725`), so the
module is copied from `library/core/src/num/imp` of verify-rust-std `583ec8f9c776` (unchanged); the script lists the edits. The six
functions that build strings take any float and a digit generator that returns any digits, as in verify-rust-std#760.

Measured 2026-12-30 on ESBMC 9.0.2, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, plain
`esbmc main.rs`, 4 jobs, 3.5 GB. "Before" is this PR on master `edc086e40d`, 20 s. "After" is this PR with master `2a2c93fa40` merged,
which brings esbmc#14167 and esbmc#14291, 60 s. Crates with the expected verdict; no crate has a wrong one, the others run out of time or
memory:

| Crates | Before, Bitwuzla | Before, Z3 | After, Bitwuzla | After, Z3 |
|---|---|---|---|---|
| string functions, any float (12) | 12 | 8 | 12 | 11 |
| their `_fail` twins (10) | 10 | 8 | 10 | 9 |
| one `assume_init_ref` too long, must fail (8) | 8 | 7 | 8 | 7 |
| string functions, each part also read, `_inspect` (10) | 0 | 0 | 2 | 0 |
| grisu and dragon on constants (42) | 0 | 0 | 40 | 38 |
| grisu and dragon on any `f32` (6) | 0 | 0 | 0 | 0 |
| total (88) | 30 (34%) | 23 (26%) | 72 (82%) | 65 (74%) |

Natively, the 42 constant crates agree with the expected verdict. CBMC was not run on these crates. For the constants `1.0`
(`grisu::format_exact_opt`) and `1e23` (`grisu::format_shortest_opt`) the function returns `None`, so those two check less.

**What is proved,** for the copy: `digits_to_dec_str`, `digits_to_exp_str`, `to_shortest_str`, `to_shortest_exp_str`, `to_exact_exp_str`
and `to_exact_fixed_str` read no part that nobody wrote and do not panic, for every `f32` or `f64`, sign and precision within the bound.
**Bounds:** at most 17 digits; `to_exact_exp_str` with a precision below 17 (below 134 in one crate); `to_exact_fixed_str` only for
floats whose buffer needs at most 40 digits (134, which covers every `f32`, in one crate, Bitwuzla only). **Not proved:** the six grisu and dragon functions for any input but the constants, `f16`,
core's own functions, and digits of any number. The challenge is not solved.

**What stops the rest** under Bitwuzla (16): a read of an enum through a `MaybeUninit` slice costs symex 3 to 5 s (esbmc#14328), 8; the
digit loops, on a symbolic length or value, have no bound that plain BMC finds, 6; `dragon::format_shortest` on `f64::MAX` and `1/3` as `f32`,
memory and time, 2. The 42 constant crates had no verdict before esbmc#14167 (esbmc#14128) and esbmc#14291 (esbmc#14255).

**Limitation.** A pointer written to one member of a union and read through another, nested one is not followed to its object, before and after this PR.
A review found no program whose verdict this PR makes worse.

Next: esbmc#14328, then admitting `flt2dec` in the driver so that core's own functions run, then `esbmc::loop_invariant` for the
loops of `grisu` on any float.

### Challenge 29 (`Box`): the functions behind unstable features (PR vrs/box-allocator-api)

Status: done in this PR (`vrs/box-allocator-api`, esbmc#14426). Chosen because Ch29 has the fewest features left: it is open, has no
"unbounded" clause, accepts primitive types for `T`, and the crates so far called only 15 of the 46 safe functions it lists. Most of the
others are unstable, and rustc rejected a crate that names them.

The driver now allows the features `allocator_api`, `box_vec_non_null`, `box_into_boxed_slice` and `alloc_slice_into_array`. alloc's own bodies run.
`from_raw_in`, `from_non_null` and `from_non_null_in` get the check of `from_raw`: the pointer is the start of a live heap allocation of the size and
alignment of `T`. An allocator other than `Global` is rejected, as every allocation is lowered as `malloc`.

Measured 2026-12-31 on ESBMC 9.0.2, master `fd99e9359` with and without this PR's driver, Linux x86_64, LLVM 22.1.6, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). `scripts/vrs/ch29_harnesses.py` gains 183 crates, and the six
`from_non_null` and `into_boxed_slice` ones that did not compile are corrected. Plain `esbmc main.rs`, 60 s, 7 GB, 2 jobs beside other work:

| 262 crates | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 72 (27.5%) | 261 (99.6%), at most 3 s | 261 (99.6%), at most 14 s |
| wrong verdict, or none in 60 s | 0 | 0 | 0 |
| rejected | 190, by rustc | 1, by rustc (`thin_box`) | 1 |

CBMC (Kani 0.69.0, mechanical copy, unwind 6; `-Z uninit-checks` for the 23 crates that read uninitialised memory) gives the expected verdict for 225. It
verifies 18 `_fail` crates that ESBMC refutes: a box made from a stack address or from an allocation of another layout and then forgotten, which breaks
the documented contract of `from_raw` and has no check in Kani. 19 do not compile with its newer std.

**What is proved.** With the allocator `Global` and `T` in `u8`, `u32`, `i64`, for every value: the functions of alloc itself keep the value and have no
undefined behaviour that ESBMC checks. `new_uninit_slice_in`, `new_zeroed_slice_in` and their `try_` forms are proved for **any length** up to
`isize::MAX` bytes, and to return an error above it. **Bounded evidence:** `into_array` and the conversions of slices, for 1 to 3 elements.

**What is not.** The crates call 30 of the 46 safe functions (65%; the challenge asks for 75%) and 6 of the 9 unsafe ones. Missing: the 9
of `ThinBox` and `WithHeader`, `into_unique`, `try_from` listed for a `Box<T>`, `downcast` of `dyn Any + Send`, of `dyn Any + Send + Sync` and of `dyn Error` in its three forms, and the
three `downcast_unchecked`. `clone` and `default` of a `Box<str>` run a body of the frontend's `runtime.rs`, not alloc's. Allocation never fails here, so
the error path of `try_*` is reached only through the length, and a user's allocator is not covered. No challenge is solved. A submission
needs contracts in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: `ThinBox` (9 functions, which would pass 75%): with its feature and module admitted in a scratch build, the driver lowers `thin_box`; its header
arithmetic, its drop and its layouts still need checks and fixtures. Then the `downcast` forms.

### Challenge 29 (`Box`): `clone` of a `Box` of an array, tuple or other `Copy` type (esbmc#14439)

Status: done in this PR (`vrs/fix-14439-box-clone-one`, esbmc#14461). Chosen because a wrong verdict outranks the entry above's next item,
`ThinBox`: `Box::clone` is a safe function the challenge lists, and it failed the verification of valid programs for every `T` with a trivial
`Clone` that is neither an integer nor of size 0 and alignment 1.

core clones such a value with one `ptr::copy_nonoverlapping` in `CopySpec::clone_one`, which was `copy_nonoverlapping is not modelled`. It is now the
checked copy that `clone_slice` had. `Rc::make_mut` and `Arc::make_mut` (Ch26, Ch27) call the same function.

Measured 2026-12-31 on ESBMC 9.0.2, master `5f8e33c26` with and without this PR's driver, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). `scripts/vrs/ch29_harnesses.py` gains 28 crates, `clone`
of 14 types and a `_fail` twin of each. Plain `esbmc main.rs`, 60 s, 7 GB, 2 jobs beside other work:

| 290 crates | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 277 (95.5%) | 289 (99.7%), at most 10 s | 289 (99.7%), at most 32 s |
| wrong verdict | 12 (4.1%) | 0 | 0 |
| rejected, by rustc | 1 (`thin_box`) | 1 | 1 |

12 of the 14 new `_fail` crates read FAILED on master too, but at the unmodelled copy and not at their assertion.

CBMC (Kani 0.69.0, mechanical copy, unwind 6) gives the expected verdict for the 34 `clone` crates; `clone_array` needs unwind 10, for the 8 bytes
that `==` compares.

**What is proved.** With the allocator `Global`, for the values each crate builds from any `u32`: `clone` of a `bool`, `char`, `f64`, `u128`, `()`, array,
tuple, reference, raw pointer, struct or enum keeps the value in a separate allocation, with no undefined behaviour that ESBMC checks. **Bounded
evidence:** the arrays have 0 or 2 elements. The clone of uninitialised memory stays uninitialised.

**Limitations.** The clone of a `[u8; 256]` with a symbolic index has no verdict from Z3 in 60 s (Bitwuzla has one; with 32 elements Z3 needs 0.5 s). The
functions covered are those of the entry above, 30 of the 46 safe ones (65%; the challenge asks for 75%). No challenge is solved.

Next: `ThinBox`, as in the entry above.

### Challenge 29 (`Box`): `ThinBox` (PR vrs/thin-box)

Status: done in this PR (`vrs/thin-box`, esbmc#14483). Named next by the entries above: 9 of the 46 safe functions that Ch29 lists are those of `ThinBox` and
`WithHeader`, and rustc rejected a crate that names the first.

The driver allows the feature `thin_box` and runs alloc's own bodies. A `ThinBox<[T]>` or `ThinBox<dyn Trait>` keeps the metadata of its pointer in the
allocation, before the value. The metadata of a `dyn` is a tag here and not an address, so a `ThinBox` of a `dyn` is rejected in a crate whose `unsafe` code
has raw pointers, which could read it. `new_unsize` of a zero-sized value aligned to more than 8 is rejected too. That a `&dyn` in memory exposes the same tag is an older false proof, found here and filed as esbmc#14493.

Measured 2026-12-31 on ESBMC 9.0.2, master `816cb966a` with this PR and with that master's driver, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). `scripts/vrs/ch29_harnesses.py` gains 62 crates: 52 for `ThinBox`
and 10 for the `downcast` forms that no crate called. Plain `esbmc main.rs`, 60 s, 3 jobs beside other work:

| 352 crates | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 299 (84.9%) | 352 (100%), at most 10.5 s | 352 (100%), at most 14.5 s |
| wrong verdict, or none in 60 s | 0 | 0 | 0 |
| rejected, by rustc | 53 (feature `thin_box`) | 0 | 0 |

The column for master joins this run of the 65 crates for `ThinBox` and `downcast` with the 287 others of the entry above.

CBMC (Kani 0.69.0, mechanical copy, unwind 6) gives the expected verdict for 64 of those 65
crates. It fails `thin_dyn_zero_sized`, as it has no code for the vtable of a coercion made only in a constant; Miri accepts the fixture of that shape.

**What is proved.** With the allocator `Global`, for every value of a `u8`, `u32` or `i64`: `ThinBox::new`, `try_new`, `new_unsize`, `deref`, `deref_mut` and drop,
and through them the private `meta`, `with_header`, `WithHeader::new`, `try_new`, `new_unsize_zst` and `header`, keep the value and have no undefined
behaviour that ESBMC checks. The crates now call 44 of the 46 safe functions (96%; the challenge asks for 75%).
**Bounded evidence:** the slices in a `ThinBox` have 0, 2 or 3 elements; the bounds of the other crates are in the entries above.

**What is not.** `into_unique` and the `try_from` listed for a `Box<T>` have no crate. Of the 9 unsafe functions, 6 are called; the three `downcast_unchecked` are
listed for `dyn Error`, which has none at the pinned commit (those of `dyn Any` are behind a feature the driver does not admit). Allocation never fails, so
`try_new` never returns an error. The unsafe functions have no contract annotations, which the challenge requires. No challenge is solved: a submission
needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: esbmc#14493, as a false proof outranks a feature. Then the feature `downcast_unchecked`, for the three functions of `dyn Any`.

### Challenge 21 (`StrSearcher`): harnesses measured, enum tags under `--incremental-bmc` (esbmc#14367)

Status: done in this PR (`vrs/fix-14367-rust-enum-tag-incremental`, esbmc#14406). The fix makes Z3 slower on three existing
fixtures, see below. Chosen because Ch21 is the last open challenge that was not measured with this frontend, and because one cause,
esbmc#14367, stops most of its crates.

**The obstacle fixed here.** A search in a symbolic text needs `--incremental-bmc`, as plain BMC finds no bound for its loops. That option
(and `--k-induction`) made symex drop every constant of a struct once one field was written with a symbolic value. A Rust enum is such a
struct, so its tag was lost, and symex unwound the loops of variants the program never has, such as core's `StrSearcherImpl::Empty`. Structs
of Rust programs now keep their constants, as they do without the option; arrays, unions and other languages are unchanged.

**Harnesses.** `scripts/vrs/ch21_harnesses.py` writes 66 crates: 16 stable `str` methods that run core's `next`, `next_match`,
`next_reject`, `next_back`, `next_match_back` and `next_reject_back`, on three pairs of text and pattern, and 18 `_fail` twins. A crate compares
the result with a naive search. Run natively over an alphabet of 11 bytes, each crate has the expected verdict.

Measured 2026-12-31 on ESBMC 9.0.2, master `df153f9ba` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`,
Bitwuzla 0.9.0, Z3 4.13.3, `esbmc main.rs --incremental-bmc`, 20 s, 4 jobs, 3.5 GB:

| Expected verdict (66 crates) | Master | This PR |
|---|---|---|
| Bitwuzla | 29 (44%) | 66 (100%), at most 3.4 s |
| Z3 | 23 (35%) | 25 (38%) |

No crate has a wrong verdict, is rejected or loses its verdict; the others run out of time. CBMC and Kani were not run on the crates.

**Bounded evidence:** a text of 3 bytes, either ASCII or one 2-byte char and an ASCII byte, and the constant patterns `a`, `ab` and `\u{e9}`. For these,
core's six methods return the matches of a naive search, all on char boundaries, without undefined behaviour that ESBMC checks.
**What is not proved:** a text of any length, which the challenge requires, a symbolic or an empty pattern, and `StrSearcher::new` and
`TwoWaySearcher::new`: rustc exports no MIR for them, so the driver builds a state that tries every position. The skips of core's critical
factorization are therefore not checked. The challenge is not solved. A submission needs a type invariant and contracts in `core`, run by
the ESBMC `--binary` workflow, as for Challenge 30.

**First obstacle of the rest.** The 41 crates without a verdict under Z3 are the 33 that go through the pieces or the matches, and 8 of the 12 that
trim.

**What it costs Z3.** Of the existing Rust fixtures with `--incremental-bmc` or `--k-induction`, Bitwuzla decides all as before, in less
time. Z3 decides `chars_count_nondet_pass`, `chars_count_nondet_fail` and `string_remove_matches_shift_fail` in 14, 43 and 35 s on master, and
in 127, 243 and 147 s with this PR. The first and the third now have the limit of 300 s of `THOROUGH`; the second is pinned to Bitwuzla. For `chars_count_nondet_pass` the claims are the same and the formula has 2 assignments fewer, but Z3 needs 18.3 s instead of 1.6 s
at the forward condition of k = 2. Rules tried, Bitwuzla on the 66 crates, and Z3 on `chars_count_nondet_*`:

| Structs that keep their constants | Bitwuzla | Z3, 45 to 110 s |
|---|---|---|
| all (this PR) | 66 | none |
| those that hold an enum | 46 (20 s) | none |
| those without a pointer | 25 (8 s) | none |
| either of the two | 66 | no verdict after k = 2 in 50 s (`_pass` only) |
| either of the two, only constants carried, with or without addresses | 66 | none |

The maintainer accepted this cost. To fold only the guards of branches with the constants would leave the formula as it is; that was not tried.

Next: a copy of `TwoWaySearcher::new` and its `maximal_suffix`, so that core's own factorization is checked; then `esbmc::loop_invariant` on
that copy for a text of any length.

### Challenges 26, 27 and 29: `downcast_unchecked` (PR vrs/any-downcast-unchecked)

Status: done in this PR (`vrs/any-downcast-unchecked`, esbmc#14509). Named next by the `ThinBox` entry above; esbmc#14493, which that entry puts first, is
claimed by esbmc#14506. `downcast_unchecked` is in the lists of unsafe functions of Ch26 (`Rc`) and Ch27 (`Arc`). Ch29 lists it for `dyn Error`, which has
none at the pinned commit; `Box<dyn Any>` has it, and the safe `downcast` calls it.

The driver allows the feature `downcast_unchecked` and runs std's own bodies. Where the crate calls one, ESBMC asserts the documented contract, that the
value has the type `T`. std's `debug_assert!` of it is not in its release build, and `Rc` and `Arc` have none.

Measured 2026-12-31 on ESBMC 9.0.2, master `5db6ecbe8` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12,
verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generators gain 45 crates, 9 each for Ch26 and Ch27 and 27 for Ch29: `u8`, `u32` and
`i64`, each with a wrong value and with another type of the same layout. Plain `esbmc main.rs`, 60 s, 2 jobs beside the fixtures:

| Expected verdict | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|
| Ch26, 93 crates | 93 (100%) | 92 (98.9%) |
| Ch27, 93 crates | 93 (100%) | 92 (98.9%) |
| Ch29, 379 crates | 379 (100%), at most 4.4 s | 379 (100%), at most 13.2 s |

None has a wrong verdict or is rejected. The two without a verdict from Z3 are `rc_new_cyclic` and `arc_new_cyclic`, which take 97 and 104 s, on master's
driver too. That driver rejects the 45 new crates (`E0725`).

CBMC (Kani 0.69.0, mechanical copy, unwind 3) gives the expected verdict for 30 of the 45. It verifies the 15 with another type of the same layout: Kani
does not check the contract. A std built with debug assertions panics at its own `debug_assert!` on the fixtures of that shape for `Box` and `dyn Any`, and
Miri reports those for `Rc` and `Arc`.

**What is proved.** With the allocator `Global`, for every value of a `u8`, `u32` or `i64`: `downcast_unchecked` of a `Box`, `Rc` or `Arc` of `dyn Any` to the
type of the value keeps the value (and the count is 1), with no undefined behaviour that ESBMC checks. No loop, so no bound.
**What is not.** Other types `T`, and other allocators. The functions have no contract annotations. No challenge is solved: a submission needs contracts
and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: the unsafe functions of Ch26 and Ch27 that take an allocator (`from_raw_in`, `increment_strong_count_in`, `decrement_strong_count_in`) and
`get_mut_unchecked`, which no crate calls; then `Box::into_unique` (Ch29).

### Challenges 26 and 27: the `Rc` and `Arc` functions that take an allocator, `get_mut_unchecked` (PR vrs/rc-arc-allocator-api)

Status: done in this PR (`vrs/rc-arc-allocator-api`, esbmc#14521). Named next by the entry of esbmc#14509: `from_raw_in` of `Rc`, `Arc` and their `Weak`,
`increment_strong_count_in`, `decrement_strong_count_in` and `get_mut_unchecked` are in the lists of unsafe functions of both challenges and no crate called them.

alloc's own bodies run. The crate's calls get the check of the forms without an allocator: the pointer is the data pointer of an allocation of the size and
alignment of an `RcInner<T>`. New, also for those forms: `from_raw` and the functions that change the strong count assert that it is not zero. A `Weak` keeps the
allocation after the last `Rc`, and a second `drop(Rc::from_raw(p))` was proved on master; std's debug build panics at it. The driver allows the feature
`get_mut_unchecked`, for a sized `T`.

Measured 2027-01-01 on ESBMC 9.0.2, master `70bf7b7f8` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3
4.8.12, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generators gain 228 crates, 114 each: these functions, the safe ones that take
`Global`, the `try_new` forms and `into_array`, for `u8`, `u32` and `i64`, each with a `_fail` twin. Plain `esbmc main.rs`, 60 s, 7 GB, 3 jobs beside the fixtures:

| 396 crates | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| Ch26, expected verdict (198) | not run to a verdict | 198 (100%), at most 2.4 s | 197 (99.5%) |
| Ch27, expected verdict (198) | not run to a verdict | 198 (100%), at most 2 s | 197 (99.5%) |
| wrong verdict | | 0 | 0 |
| rejected | 72 (18.2%): `unsafe` call 48, feature `get_mut_unchecked` 24 | 0 | 0 |

The two without a verdict from Z3 are `rc_new_cyclic` and `arc_new_cyclic`, which are older and do not call these functions.

CBMC (Kani 0.69.0, mechanical copy, unwind 6, 20 for `into_array`; `-Z uninit-checks` for the crates that must fail at uninitialised memory) gives the expected
verdict for 222 of the 228. It verifies the 6 of `Arc` that change a strong count of zero: that breaks the documented contract, but the atomic counter wraps
without undefined behaviour, and Miri accepts the fixtures of that shape too.

**What is proved.** With the allocator `Global`, for every value of a `u8`, `u32` or `i64`: these functions of alloc itself keep the value and the counts and have
no undefined behaviour that ESBMC checks. **Bounded evidence:** the slices have 2 or 3 elements. With `downcast_unchecked` (esbmc#14509) the crates call all 12
unsafe functions of each list.

**What is not.** That `T` has the size of the value is checked only through the rounded size of the allocation, so an `Rc<u8>` passes as an `Rc<u64>`. That no
other borrow is active during `get_mut_unchecked`, and that a `Weak` still owns its count at `Weak::from_raw`, is not checked. The allocator `System`, which the
challenges also name, and unsized `T` are rejected. The functions have no contract annotations. No challenge is solved: a submission needs contracts and harnesses
in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: the safe functions in both lists that no crate calls, such as `UniqueRc` (feature `unique_rc_arc`), then slices of any length.

### Challenges 26 and 27: `UniqueRc` and `UniqueArc` (PR vrs/unique-rc-arc)

Status: done in this PR (`vrs/unique-rc-arc`, esbmc#14561). Named next by the entry above: `into_rc` or `into_arc`, `downgrade`, `deref`, `deref_mut` and the drop of
these types are in the lists of safe functions of both challenges, and rustc rejected a crate that names the types.

The driver allows the feature `unique_rc_arc` and runs alloc's own bodies. The strong count is 0 until `into_rc`, so the check of esbmc#14521 refutes
`Rc::from_raw` of a pointer that a `Weak` of a `UniqueRc` gives. An allocator other than `Global` is rejected.

Measured 2027-01-01 on ESBMC 9.0.3, master `43b3491a6` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3
4.8.12, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generators gain 132 crates, 66 each, for `u8`, `u32` and `i64`, each with a `_fail`
twin. Plain `esbmc main.rs`, 60 s, 9 GB, 4 jobs:

| 132 new crates | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 0 | 132 (100%), at most 1.8 s | 132 (100%), at most 4.8 s |
| wrong verdict, or none in 60 s | 0 | 0 | 0 |
| rejected, by rustc (feature) | 132 | 0 | 0 |

For the 414 older crates of the two challenges the driver writes the same bytes as master's, so they were not verified again.

CBMC (Kani 0.69.0, mechanical copy, unwind 6) gives the expected verdict for 126 of the 132. It verifies the 6 `from_raw` `_fail` crates, which make an `Rc` while
the strong count is 0 and forget it: that breaks the documented contract of `from_raw` and has no check in Kani.

**What is proved.** With the allocator `Global`, for every value of a `u8`, `u32` or `i64`: these functions of alloc itself keep the value and the counts, a `Weak`
cannot be upgraded before `into_rc`, and there is no undefined behaviour that ESBMC checks. No loop, so no bound, but for the slice of 2 elements (**bounded
evidence**).

**What is not.** `map` and `try_map` (feature `smart_pointer_try_map`), which neither list names, other allocators, and the cleanup of `UniqueRcUninit` after a panic, as unwinding is not
modelled. The functions have no contract annotations. No challenge is solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC
`--binary` workflow, as for Challenge 30.

Next: `Default` of `Arc<str>`, `Arc<CStr>` and `Arc<[T]>` (Ch27), which a probe found rejected at one constant of alloc (`unsupported Rust constant`). The
same probe verifies the listed functions that no crate calls yet: `try_from` of a slice, `try_pin`, `try_pin_in` and the `default` of `Rc<str>`.

### Challenge 27: `Default` of `Arc<str>`, `Arc<CStr>` and `Arc<[T]>` (PR vrs/arc-default-static)

Status: done in this PR (`vrs/arc-default-static`, esbmc#14573). Named next by the entry of esbmc#14561: the three are in the list of safe functions of
Ch27, and the driver rejected each at one constant of alloc (`unsupported Rust constant`).

alloc's own bodies run. The empty values share the static `STATIC_INNER_SLICE`, which has interior mutability: it is now a global, initialised once at entry.
The check of `Arc::from_raw`, `increment_strong_count`, `decrement_strong_count` and `Weak::from_raw` also accepts a pointer into it for a zero-sized `T`.

Measured 2027-01-01 on ESBMC 9.0.3, master `17eeed681` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3
4.8.12, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). The generator gains 10 crates: `[u8]`, `[u32]`, `[i64]`, `str` and `CStr`, each with a
`_fail` twin. Plain `esbmc main.rs`, 60 s, 1 job beside the fixtures:

| Ch27, 217 crates | Master | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict, 10 new | 0 | 10 | 10 |
| expected verdict, all | older 207 not run | 217 (100%), at most 1.2 s | 217 (100%), at most 49.8 s |
| wrong verdict, or none in 60 s | 0 of the 10 | 0 | 0 |
| rejected | 10 of the 10 | 0 | 0 |

CBMC (Kani 0.69.0, mechanical copy, unwind 4) gives the expected verdict for the 10 new crates; it was not run on the others.

**What is proved.** For these types, by alloc's own code: the value is empty, two of them share the allocation, the strong count is 2 after the second is dropped, and there is
no undefined behaviour that ESBMC checks. The crates have no input and no loop over one, so no bound.
**What is not.** Elements that `repr(align)` aligns to more than 16 bytes are rejected. That `Arc::from_raw` of an empty `Arc` names a type of the original
alignment, and a read of the padding of a static (esbmc#14574, a false proof on master too), are not checked. The functions have no contract annotations.
The challenge is not solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: esbmc#14574, as a false proof outranks a feature; then `from_slice` of any length for `Rc` and `Arc` (Ch26, Ch27), whose crates have 2 or 3 elements.

### Native Rust frontend: the padding of statics (esbmc#14574)

Status: done in this PR (`vrs/fix-14574-static-padding`, esbmc#14578). Named next by the entry above: a read of the padding of a static verified, a false proof.

The check of uninitialised memory followed a static only in functions that borrow it. The entry function assigns a `static mut` or a static with interior mutability
without a borrow, so its padding counted as initialised. It is now followed wherever it is named. This is also the static behind `Arc::<[T]>::default()` (Ch27).

Measured 2027-01-01 on ESBMC 9.0.3, master `21579692f` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12,
verify-rust-std `583ec8f9c776` (unchanged, nothing is copied). Plain `esbmc main.rs`, 60 s, 12 GB, 4 jobs:

| Expected verdict | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|
| Ch7 (atomic types), 268 crates | 268 (100%), at most 0.3 s | 268 (100%), at most 0.2 s |
| Ch27 (`Arc`), 283 crates | 283 (100%), at most 0.6 s | 283 (100%), at most 36.4 s |

None has a wrong verdict or is rejected. Their GOTO programs are the same as master's, so no earlier result of these two challenges rested on the false proof. The other
challenges' crates were not compared, and CBMC was not run on the crates again.

**What is not proved.** Nothing new of any challenge: this makes the check of uninitialised memory sound for statics. A static that is a union is still rejected.

Next: `from_slice` of any length for `Rc` and `Arc` (Ch26, Ch27), whose crates have 2 or 3 elements.

### Native Rust frontend: the alignment of heap allocations (esbmc#14659)

Status: done in this PR (`vrs/fix-14659-heap-alignment`). Chosen by the rule that a wrong verdict outranks a missing feature: a heap object was taken to be
aligned to 16 whatever its `Layout` asks, so a misaligned access to a buffer of the `Box`, `Rc`, `Arc`, `Vec` and `String` challenges read SUCCESSFUL.

The allocation now carries the alignment of its layout to symex, which gives the object that and no more (`GlobalAlloc::alloc`). A whole packed struct
read from or written to bytes of no alignment was reported as misaligned, also in C; that is fixed too, as a `Vec` of packed structs needs it.

Measured 2027-01-01 on ESBMC 9.0.3, master `4ba53c7fc` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0,
Z3 4.8.12, verify-rust-std `583ec8f9c776` (unchanged; the crates of Ch8 copy it). The 1580 crates of Ch1 to 4, 6 to 8, 10, 13, 16 to 18 and 20 to 31 that name a
heap type, plain `esbmc main.rs`, 5 s, 7 GB, 4 jobs:

| Result (1580 crates) | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| expected verdict | 1436 (90.9%) | 1432 (90.6%) | 1382 (87.5%) |
| wrong verdict | 0 | 0 | 0 |
| no verdict in 5 s | 140 (8.9%) | 144 (9.1%) | 194 (12.3%) |
| rejected | 4 (0.3%) | 4 (0.3%) | 4 (0.3%) |

The 6 crates of Ch4 and Ch31 that have a verdict with only one of the two ESBMCs under Bitwuzla have the same one with both in 30 s (2 to 10 s each).
So no Bitwuzla verdict of these crates rested on the false proof; master was not run under Z3. CBMC was not run on the crates again; "expected" is
the verdict the generators give. Kani has the same gap (model-checking/kani#5129), so it is no reference here; Miri is.

**Time.** With free low bits in the address of a byte buffer, core's check that the ranges of `copy_nonoverlapping` are disjoint, a distance of two addresses,
became slow to solve: 4 fixtures ran out of time in CI under Z3. Ranges in two objects are now disjoint without it, as a pointer that is dangling or leaves
its object is reported by the accesses of the copy. `string_write_user_error_pass` takes 1 s under Z3, against 14 s on master and 46 s without this. The table was measured before this change.

**Bounded evidence, and what is not proved.** The crates are bounded as their entries say; no challenge is solved. In a crate without `unsafe` code an
allocation is still over-aligned if the element of some `Vec` is lowered with more alignment than rustc gives it (`Option<bool>`: 8), and so is a `Box` of such
a value.

Found on the way: a `Vec` of an enum with one variant is a false alarm in a crate with `unsafe` code, on master too (esbmc#14665).

Next: esbmc#14665, then the list of the next entry.

### Challenges 26, 27 and 29: slices of any length, copies of floats (PR vrs/float-copies-any-length)

Status: done in this PR (`vrs/float-copies-any-length`, esbmc#14614), which also fixes esbmc#14633 and esbmc#14634. Named next by the entry above. The crates of these
challenges had slices of 2 or 3 elements, and the challenges ask for any length, with `T` a primitive type.

alloc copies the elements of a `Copy` type with one `copy_nonoverlapping`, so no loop invariant is needed. Integers, `bool` and `char` were one `memcpy` already; `f32` and `f64`
were a loop over the elements, which symex unwound without bound. They are one `memcpy` now. Where symex cannot model it, whole floats are copied, as a float array cannot hold a
partly copied NaN.

**Found on the way, in shared code.** A `memmove` whose destination may be one of two objects copied twice if symex could model only one of them: a false proof, in C too
(esbmc#14633). A copy of a part of an `f64` to another aborted in the solver (esbmc#14634).

`scripts/vrs/any_length_slice_harnesses.py` writes 108 crates, 36 for each of `Rc`, `Arc` and `Box`: `from` a slice of each of 16 primitive types, `from` a `Vec<u32>` and
`new_uninit_slice`, each with a `_fail` twin. The length is any from 1 to the largest that fits in an allocation; the source holds zeros and one nondeterministic value at a
nondeterministic index, and the assertion is on a nondeterministic index.

Measured 2027-01-01 on ESBMC 9.0.3, master `44e3a29b9` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std
`583ec8f9c776` (unchanged, nothing is copied). Plain `esbmc main.rs`, 7 GB, 4 jobs:

| Expected verdict | Bitwuzla, 60 s | Z3, 60 s |
|---|---|---|
| Ch26 `Rc`, 36 crates | 36 (100%), at most 29.3 s | 1 (2.8%) |
| Ch27 `Arc`, 36 crates | 36 (100%), at most 23.4 s | 1 (2.8%) |
| Ch29 `Box`, 36 crates | 36 (100%), at most 3.7 s | 21 (58.3%), at most 53.5 s |

None has a wrong verdict or is rejected. The 85 without a verdict under Z3 run out of time, so those results rest on Bitwuzla alone; given more time Z3 proves the fixture
`rc_from_slice_float_symbolic_length_pass` in 151 s.

On master the 12 crates of `f32` and `f64` have no verdict in 8 s under Bitwuzla, and the loop never ends. The other 96 do not depend on this PR.

Kani 0.69.0 was not run on the crates: CBMC's `memcpy` of a symbolic count loses elements that are not bytes. It denies `b[3] == 3` after `copy_nonoverlapping(a, b, n)` of
`[u32; 4]` with `n == 4`, so it also gives the opposite verdict on the fixtures `unsafe_copy_float_symbolic_*`, where the native run agrees with ESBMC on every count.

**Validation.** 22 Rust fixtures and 4 in C. The native run agrees with the 16 that it can decide. Miri reports undefined behaviour in the other 6 (`unsafe_copy_float_{align,bounds,dangling,null,overlap,uninit}_fail`),
where the run does not stop at the same place. Kani agrees with the fixtures that panic and with the passing ones, but for the two above and the `rc_*` ones, where it had no verdict when it was stopped; of
the 6 it fails 5 at core's own copy and has no default check for the uninitialised read.

**What is proved.** With the allocator `Global`, for a slice of any length from 1, of every primitive number type, `bool` and `char`: alloc's own `RcFromSlice<T: Copy>::from_slice`,
its `Arc` form and `Box::from` keep the length and the elements and have no undefined behaviour that ESBMC checks; so do `From<Vec<u32>>` and `new_uninit_slice` of `u32`. **No bound.**
**What is not.** A source with more than one value that is not zero, `()`, pointers and references as `T`, elements with a `Clone` (`from_iter_exact` is a loop in alloc), `make_mut` and
`to_rc_slice` of any length, and the payload of a copied NaN. The functions have no contract annotations. No challenge is solved: a submission needs contracts and harnesses in
`alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: `make_mut`, `try_from` and `str` of any length, which copy bytes as well; then `collect` and elements with a `Clone`, which need an invariant in alloc's loops.

### Challenges 23 and 24: enums laid out as one variant (esbmc#14665)

Status: done in this PR (`vrs/fix-14665-single-variant-enum`, esbmc#14683). Chosen by the rule that a wrong verdict outranks a missing feature: Ch23 and Ch24 ask for a
generic `T`, and a valid `Vec` of an enum with one variant was reported as `array bounds violated` in a crate with `unsafe` code. This closes one of the types that the
entry on esbmc#12851 excludes.

rustc gives such an enum, and one whose other variants have no values (`Result<T, Infallible>`), no tag. The frontend kept a tag, so the value was larger than in Rust. It is
now a struct of that variant's fields, also for the checks of uninitialised memory and invalid values, and raw pointer casts of it are accepted.

`scripts/vrs/niche_element_harnesses.py` gains 88 crates: its 11 `Vec` operations over `enum { A(u8, u32) }`, `enum { Only }`, `Option` of `enum { A(u8, &u16) }` and
`Result<u8, Infallible>`, each with a `_fail` twin and one read in `unsafe` code. **Bounded evidence:** 3 elements.

Measured 2027-01-01 on ESBMC 9.0.3, master `9dd4a8810` with and without this PR, Linux x86_64, LLVM 22.1.6, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std
`583ec8f9c776` (unchanged, nothing is copied). Plain `esbmc main.rs`, `dedup` with `--incremental-bmc --max-k-step 8`, 60 s, 7 GB, at most 4 jobs:

| 88 new crates | Master, Bitwuzla | Master, Z3 | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|---|
| expected verdict | 55 (62.5%) | 54 (61.4%) | 88 (100%), at most 40.7 s | 86 (97.7%), at most 21.7 s |
| wrong verdict (false alarms) | 33 (37.5%) | 32 (36.4%) | 0 | 0 |
| none in 60 s (`dedup_single_ref`, `_fail`) | 0 | 2 (2.3%) | 0 | 2 (2.3%) |

CBMC (Kani 0.69.0, mechanical copy, unwind 6) gives the expected verdict for the 88. `dedup_single_ref` needs 40 s under Bitwuzla and ran out of time once beside other jobs.

The 362 older crates of Ch23 (180), Ch24 (94) and this generator (88) under Bitwuzla, 20 s: 352 (97.2%) expected, 0 wrong, 10 without a verdict, which have none on
master either (`append`, `extend_from_within`, `insert`, `remove` and `split_off` of the over-aligned element). They were not run under Z3.

**What is proved.** For 3 elements of these four types, with any `u8` in them: the 11 operations of alloc itself give the expected result and have no undefined behaviour that
ESBMC checks. **What is not.** Any length, and other types. No challenge is solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow,
as for Challenge 30. Still laid out differently from Rust: enums with a pointer in one of several payloads (esbmc#13622), and types that hold one.

Next: esbmc#14390, the copy of a symbolic length through a pointer with two targets, which esbmc#14645 ranks first for Ch17, Ch23, Ch24 and Ch25 (at most 36 of its 180 crates).

### Challenges 26 and 27: `from_raw` and the count functions of `Rc<[T]>`, `Arc<[T]>` and their `str` forms (PR vrs/rc-arc-slice-from-raw)

Status: done in this PR (`vrs/rc-arc-slice-from-raw`, esbmc#14723). Chosen by a survey of the functions that take or return a raw pointer in Challenges 26, 27 and 29, each on a sized value, a
slice, a `str` and a `dyn` (116 crates, plain `esbmc main.rs`, Bitwuzla, 40 s). Every crate that is not rejected has the expected verdict:

| Accepted, of 116 crates | Master | This PR |
|---|---|---|
| sized (29) | 29 | 29 |
| slice (29) | 7 | 25 |
| `str` (29) | 7 | 25 |
| `dyn` (29) | 5 | 5 |

Each challenge lists 12 unsafe functions. 8 of them (`from_raw`, `increment_strong_count`, `decrement_strong_count`, their `_in` forms, and `Weak::from_raw` and `from_raw_in`) take a
pointer to a `T: ?Sized` and were rejected for a slice or a `str`. alloc's own bodies run now, after a check that the pointer is the data pointer of an allocation of the size and
alignment that the length of the pointer gives, and that the strong count is not zero.

`scripts/vrs/any_length_slice_harnesses.py` gains 80 crates: `from_raw`, the two count functions and `Weak::from_raw` of `Rc<[T]>` and `Arc<[T]>`, for `u8` to `u128`, each with a `_fail`
twin. As in the older crates the length is any from 1 to the largest that fits in an allocation, and the slice holds zeros and one nondeterministic value at a nondeterministic index.

Measured 2027-01-02 on ESBMC 9.0.3, master `dde356d02` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776`
(unchanged, nothing is copied). Plain `esbmc main.rs`, 7 GB, 2 or 3 jobs beside other runs:

| Expected verdict (80 new crates) | Master | This PR, Bitwuzla, 120 s | This PR, Z3, 20 s |
|---|---|---|---|
| Ch26 `Rc`, 40 crates | 0, rejected | 40 (100%), at most 24.1 s | 0, out of time |
| Ch27 `Arc`, 40 crates | 0, rejected | 40 (100%), at most 43.0 s | 0, out of time |

None has a wrong verdict. The results for any length rest on Bitwuzla alone. CBMC was not run on these crates; on 30 of the 34 new fixtures Kani 0.69.0 gives the expected verdict for 23 (see
`COVERAGE.md`).

**What is proved**, with the allocator `Global`, **with no bound on the length**, for the unsigned integers and a pointer that `into_raw` or `as_ptr` returned: these functions keep the length, the
elements and the counts, and have no undefined behaviour that ESBMC checks. The `_in` forms and `str` are checked for 2 elements only. **What is not.** `T: ?Sized` in general (`dyn`,
structs with a slice tail), the strong count overflowing, a source with more than one value that is not zero, and `get_mut_unchecked` of a slice, which stays rejected. The functions have no
contract annotations. No challenge is solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Found on the way: a false proof on master, fixed here. The padding after a value that `Rc::new` or `Arc::new` moved in counted as initialised, so a read of it through `from_raw` of a
larger type verified. The same read through the raw pointer alone is still missed (esbmc#14742). `vec_sort_by_cached_key_string_fail` has no verdict under Z3 4.8.12 on master too (esbmc#14740).

Next: esbmc#14742, a wrong verdict. Then, by the survey: `Box<[T]>::from_raw` and `Box<str>::from_raw` (Ch29, 4 crates), then `get_mut_unchecked` of a slice or `str` (4) and the `dyn` forms (24).

### Challenges 26, 27 and 29: slice operations and strings of any length, `from_utf8_unchecked` (PR vrs/any-length-slice-operations)

Status: done in this PR (`vrs/any-length-slice-operations`, esbmc#14739). Named next by the entry of esbmc#14614. The string crates need a `str` of any length, which a crate can only make
with `str::from_utf8_unchecked`, and the driver rejected that call.

The crate's calls of `str::from_utf8_unchecked`, its `_mut` form and `String::from_utf8_unchecked` now assert that the bytes are UTF-8, at one arbitrary index instead of in a loop. **Found on
the way:** `str::get_unchecked` of a range that cuts a character was verified, though its documented contract excludes it. core does not check that and the result is no undefined behaviour of the
language, so this is a missed contract violation, not a missed memory error. It is asserted now.

`scripts/vrs/any_length_slice_harnesses.py` gains 130 crates, 48 for each of `Rc` and `Arc` and 34 for `Box`, for `u8`, `u32` and `i64`, each with a `_fail` twin: `make_mut` of a shared, a unique and a
`Weak`-referenced slice, `downgrade` with `upgrade`, `from` a `Box`, `try_from` to an array of 4, `new_zeroed_slice`, `clone` and `into_vec` of a `Box`, and the conversions of `str`. The length is any from 1 to the
largest that fits in an allocation. Run natively on 200 seeds with lengths up to 6, all 130 have the expected verdict.

Measured 2027-01-02 on ESBMC 9.0.3, master `9f26b97de` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776` (unchanged,
nothing is copied). Plain `esbmc main.rs`, 60 s, 7 GB, 4 jobs:

| 130 new crates | Bitwuzla | Z3 |
|---|---|---|
| expected verdict: `Rc`, 48 | 41 (85.4%), at most 56.2 s | 1 (2.1%) |
| expected verdict: `Arc`, 48 | 30 (62.5%), at most 25.0 s | 1 (2.1%) |
| expected verdict: `Box`, 34 | 32 (94.1%), at most 19.0 s | 21 (61.8%), at most 52.9 s |
| expected verdict, all | 103 (79.2%) | 23 (17.7%) |
| wrong verdict | 0 | 0 |
| none in 60 s | 25 (19.2%) | 105 (80.8%) |
| rejected | 2 (1.5%) | 2 (1.5%) |

Without this PR the 22 string crates are rejected at `from_utf8_unchecked`; 20 of them have their verdict now under Bitwuzla. The other 108 do not use what changed. So these results rest mostly on
Bitwuzla alone. CBMC (Kani) was not run on the crates, for the reason in the entry of esbmc#14614: its `memcpy` of a symbolic count loses elements that are not bytes.

**What stops the 27 under Bitwuzla.** In the 18 `make_mut` crates of `Arc` a copy falls back to the byte loop, which symex unwinds without bound. The 7 of `Rc` (`make_mut`, shared and with a `Weak`)
have no verdict in 60 s; one of that kind was traced, and it reaches the solver. 2 are rejected at `From<String> for Box<str>`, for which rustc exports no MIR; `into_boxed_str` does the same.

**What is proved** (Bitwuzla), **with no bound on the length**, for slices of zeros and one arbitrary value: `try_from`, `new_zeroed_slice`, `from` a `Box`, a `&str` and a `String`, `Rc<str>` to
`Rc<[u8]>`, `upgrade` and the drop of one owner, each for `Rc` and `Arc`; `make_mut` of a unique `Rc`; `clone`, `into_vec`, `into_string` of a `Box`. They keep the length and the elements and have no undefined behaviour
that ESBMC checks. **What is not.** Slices with more values that are not zero, other types, text with more than one byte that is not zero, and the crates in the table without a verdict. The functions have no contract annotations. No challenge is solved: a
submission needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: the copy in `Arc::make_mut` that falls back to the byte loop (18 crates), which may be the copy through a pointer with several targets of esbmc#14390, ranked first by esbmc#14645.

### Challenges 17, 23, 24 and 25: `Vec`, slices and `VecDeque` of any length (PR vrs/realloc-any-length)

Status: done in this PR (`vrs/realloc-any-length`, esbmc#14645). Chosen because these challenges ask for any length and their crates have 3 elements; `from_slice` of any length for
`Rc` and `Arc`, named next above, is claimed by esbmc#14614.

**The obstacle fixed here, in shared code.** A `realloc` whose size is not a constant copied the first 128 bytes and left the others nondeterministic: a false alarm for each
`Vec` of any length that grows, and in C. The bytes are now copied by one array lambda. Solvers other than Bitwuzla, Z3 and cvc5, and `--array-flattener`, keep the old copy.

`scripts/vrs/any_length_vec_harnesses.py` writes 180 crates: 45 public functions or uses of them, for `u8` and `u32`, each with a `_fail` twin. The length is any from 1 to a quarter of the
largest that fits in an allocation; the `Vec` holds zeros and one nondeterministic value at a nondeterministic index, and the assertions are on a nondeterministic index. They
call alloc's and core's own functions. Run natively on 300 seeds with lengths up to 6, all 180 have the expected verdict.

Measured 2027-01-01 on ESBMC 9.0.3, master `71f590846` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std
`583ec8f9c776` (unchanged, nothing is copied). Plain `esbmc main.rs`, 4 GB, 3 or 4 jobs beside other runs:

| 180 crates | Master, Bitwuzla, 30 s | This PR, Bitwuzla, 30 s | This PR, Z3, 60 s |
|---|---|---|---|
| expected verdict | 119 (66.1%) | 129 (71.7%) | 108 (60.0%) |
| wrong verdict | 10 (5.6%), false alarms | 0 | 0 |
| none: out of time or memory | 51 (28.3%) | 51 (28.3%) | 72 (40.0%) |
| rejected | 0 | 0 | 0 |

The 10 are `push`, `reserve`, `reserve_exact`, `shrink_to_fit` and `spare_capacity_mut`. For them and their twins, CBMC (Kani 0.69.0, mechanical copy, lengths up to 65536) gives the
expected verdict on 20 of 20. With the full range CBMC stops with `vector::reserve` while it reports, so there is no verdict to compare. It was not run on the other 160.

**What stops the 51 under Bitwuzla**, by crates:

| First obstacle | Crates |
|---|---|
| a copy falls back to the byte loop, as its destination may be any of 2 or 4 heap arrays after a growth (esbmc#14390): `insert`, `append`, `extend_from_slice`, `extend_from_within`; `push_front`, `push_back`, `insert`, `append` of `VecDeque` | 32 |
| a copy falls back to the byte loop, as its source is the stack buffer of core's `ptr_rotate_memmove`, a struct: `make_contiguous` of `VecDeque` | 4 |
| `extend_with`, a loop in alloc: `resize` to a shorter length | 4 |
| the solver, after symex: `remove`, `split_off`, `drain` of a middle range; `remove`, `rotate_left`, `split_off` of `VecDeque` | 11 |

**What is proved** (Bitwuzla), **with no bound on the loops and any length in that range**, for `u8` and `u32`: the functions whose two crates have their verdict keep the length and
the elements and have no undefined behaviour that ESBMC checks. Of Ch23's list: `from_raw_parts`, `into_boxed_slice`, `truncate`, `set_len`, `swap_remove`, `push`, `pop`, `clear`, `leak`,
`spare_capacity_mut`, `deref`, `deref_mut`, `into_iter`, and `drain` of a prefix.
**What is not.** A `Vec` with more than one value that is not zero, a generic `T`, elements with drop glue, and the crates in the table above. The functions have no contract annotations. No
challenge is solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

The cause was traced 2027-01-02 in `memcpy_dynamic`, for the 34 crates without `_fail` that had no verdict in 10 s, on this PR merged with esbmc#14661 and esbmc#14683; a `_fail` twin is the same program but for its assertion.

**Z3 4.8.12.** The CI job has it, not the 4.13.3 of the table. With it `format_debug_binary_heap_fail` lost its verdict (`unknown: incomplete`): the buffer of `format!` grows by a symbolic size, and the
lambda was a quantified axiom. Z3 now gets its own array lambda, which has no quantifier, and the test is FAILED in 3 s. With it all Rust fixtures have their verdict under Z3 4.8.12 (120 s, 300 s for
`THOROUGH`, 4 jobs) but `rc_from_slice_float_symbolic_length_pass`, which has none with master's copy either. The table was measured before this change.

**Z3 from 4.8.15.** It gives up on that lambda (`incomplete (theory array)`) when a violation exists and the lambda is under a condition: `vec_sort_by_fail` lost its verdict under Z3 4.13.3, and so did a conditional
`memmove` in C. 4.8.15, 4.8.16, 4.8.17, 4.12.2, 4.13.3 and 4.15.3 give up on the formula of that fixture; 4.8.10, 4.8.12, 4.8.14, 4.9.1 and 4.11.2 do not. These versions get the quantified axiom again, which
the table was measured with. Measured 2027-01-02 on this PR merged with master `55f391029`: the 4555 Rust fixtures have their expected verdict under Z3 4.13.3, but for the 31 pinned to Bitwuzla, which were not run with it.

Next: the copy of a symbolic length whose pointer has several possible targets (esbmc#14390). A prototype with one lambda for each target takes all 32 crates to the solver: Bitwuzla gives 23 the expected
verdict and 9 none, Z3 4.8.12 gives none to any (25 out of time, 7 `SMT solver failed`; 30 s, 2 or 3 jobs beside other runs). It was not checked further and is not in this PR.

### Native Rust frontend: padding read through a pointer that was not cast (esbmc#14742)

Status: done in this PR (`vrs/fix-14742-padding-without-cast`, esbmc#14790). Chosen by the rule that a wrong verdict outranks a missing feature, and named next by the entry of esbmc#14723.
Challenges 6, 23, 26, 27 and 29 ask for the absence of reads of uninitialised memory in code that steps raw pointers, so a proof of theirs depends on this check.

A read of padding was reported only in a crate that casts a pointer to or from the padded type. `(&raw const s.b).add(1)`, `s.bytes.as_ptr().add(3)` and `Rc::into_raw(r).add(1)` reach it without a cast and
were verified: a false proof. A borrow of a part of a value now turns the check on for that value too. So does a cast of a `dyn` pointer for the types behind it, which was missed as well.

Measured 2027-01-02 on ESBMC 9.0.3, master `445bb93d0` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.8.12, verify-rust-std `583ec8f9c776`
(unchanged, nothing is copied). The crates of five generators whose source has `unsafe`, plain `esbmc main.rs`, 20 s, 7 GB, 4 jobs:

| Expected verdict | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| Ch6 `NonNull`, 226 crates | 226 | 226 | 226 |
| Ch23 `Vec`, 80 crates | 62 | 62 | 62 |
| Ch26 `Rc`, 131 crates | 131 | 131 | 131 |
| Ch27 `Arc`, 131 crates | 131 | 131 | 131 |
| Ch29 `Box`, 186 crates | 186 | 186 | 186 |
| all, 754 crates | 736 (97.6%) | 736 (97.6%) | 736 (97.6%) |

The other 18 have no verdict in 20 s in any column; none has a wrong one. So no earlier verdict on these crates rested on the missing check, and it costs them hardly any time (555 s and 564 s in all).
CBMC was not run on them again. **Bounded evidence**, with the bounds of each crate. No challenge is solved.

Next: esbmc#14390, the copy of a symbolic length through a pointer with several targets (32 crates of Ch17, Ch23, Ch24 and Ch25, by the entry of esbmc#14645), if no other PR claims it; else
`Box<[T]>::from_raw` and `Box<str>::from_raw` (Ch29, 4 crates).

### Challenge 29 (`Box`): `from_raw` of slices and `str` (PR vrs/box-slice-from-raw)

Status: done in this PR (`vrs/box-slice-from-raw`, esbmc#14808). Named next by the entries of esbmc#14723 and esbmc#14790; esbmc#14390, ranked first, is claimed by esbmc#14797.

Four of the nine unsafe functions of the challenge, `Box::from_raw`, `from_raw_in`, `from_non_null` and `from_non_null_in`, take a pointer to a `T: ?Sized` and were rejected for a slice or a `str`. alloc's own bodies
run now, after a check that the pointer is the start of a live heap allocation of the size and alignment that its length gives or, for a value of no bytes, aligned. The bodies check that it is not null.

`scripts/vrs/any_length_slice_harnesses.py` gains 48 crates: each function on `[u8]` to `[u128]` and on `str`, each with a `_fail` twin. As in the older crates the length is any from 1 to the largest that fits in an
allocation, and the value holds zeros and one nondeterministic value at a nondeterministic index.

Measured 2027-01-02 on ESBMC 9.0.3, master `9982eccd9` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied).
Plain `esbmc main.rs`, 7 GB, 2 jobs beside a build:

| 48 new crates | Master | This PR, Bitwuzla, 60 s | This PR, Z3, 20 s |
|---|---|---|---|
| expected verdict | 0, rejected | 48 (100%), at most 4.9 s | 41 (85.4%) |
| wrong verdict | 0 | 0 | 0 |
| out of time | 0 | 0 | 7 (14.6%): `u128` (3), `str` (4) |

CBMC was not run on these crates, for the reason in the entry of esbmc#14614. Kani 0.69.0 gives the expected verdict for 19 of the 24 new fixtures given to it (all but the leak); it has no check for the other 5 (see `COVERAGE.md`), in
which Miri reports undefined behaviour.

**What is proved**, with the allocator `Global`, **with no bound on the length**, for the unsigned integers and a pointer that `into_raw`, `into_non_null` or their `_with_allocator` forms returned: the four functions
keep the length and the elements and have no undefined behaviour that ESBMC checks. The 7 crates without a verdict under Z3 rest on Bitwuzla alone. **What is not.** A `dyn` and a struct with a slice tail, which stay rejected, a value with
more than one element that is not zero, that the bytes of a `str` are UTF-8, and that no second box is
made from the pointer: that is reported only if both are dropped (esbmc#14657). The functions have no contract annotations. No challenge is solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC
`--binary` workflow, as for Challenge 30.

Next: esbmc#14390 if esbmc#14797 does not land; then, by the survey of esbmc#14723, `get_mut_unchecked` of a slice or `str` (Ch26 and Ch27, 4 crates) and the `dyn` forms of the raw-pointer functions (24).

### Challenges 23, 25 and 27: copies of a symbolic length with several targets (PR vrs/copy-several-targets)

Status: done in this PR (`vrs/copy-several-targets`, esbmc#14797). Ranked first by the entry of esbmc#14645: 32 of the 180 crates of `scripts/vrs/any_length_vec_harnesses.py` stopped at a copy whose
destination may be one of several heap arrays (esbmc#14390). The entry of esbmc#14739 names the same fallback for the 18 `make_mut` crates of `Arc`.

**The obstacle fixed here, in shared code.** symex modelled a copy of a symbolic length only if each pointer had one target, and otherwise unwound a loop over the bytes. It now assigns each destination under
its own guard, and the byte comes from the source that the pointer refers to. The buffer of a grown `Vec` was a dangling address first, so its value set also has a target without a name; a
copy through such a pointer fails the bounds check unless it refers to one of the arrays.

Measured 2027-01-02 on ESBMC 9.0.3, master `692975710` with and without this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged,
nothing is copied). `esbmc main.rs --bitwuzla` or `--z3`, 7 GB, 4 jobs (2 for Z3):

| Crates, limit | Master, Bitwuzla | This PR, Bitwuzla | This PR, Z3 |
|---|---|---|---|
| all 180 of Ch17, 23, 24, 25, 30 s: expected verdict | 132 (73.3%) | 158 (87.8%) | not run |
| the 32 that stopped at the copy, 30 s: expected verdict | 0 | 25 (78.1%) | 2 (6.3%) |
| `Arc::make_mut` of `u8` (Ch27), 6 crates, 120 s | not run | 6 (100%), at most 70.3 s | not run |
| wrong verdict or rejected | 0 | 0 | 0 |

The other crates have no verdict in the limit. No crate that had a verdict on master lost it. The results for any length rest on Bitwuzla alone. CBMC was not run on these crates: its `memcpy` of a symbolic count
loses elements that are not bytes (see the entry of esbmc#14614). The 12 `make_mut` crates of `Arc` for `u32` and `i64` have none in 25 s and were not run longer.

**What stops the 22 under Bitwuzla.** `make_contiguous` of `VecDeque` (4) and `resize` to a shorter length (4) as in the entry of esbmc#14645. For the other 14 the copy is no longer the obstacle:
`insert`, `remove` and `rotate_left` of `VecDeque`, `insert` and `remove` of `Vec`, `drain` of a middle range and `extend_from_within`. One of `extend_from_within` and one of `VecDeque::insert` were traced, and both reach the solver.

**What is proved** (Bitwuzla), **with no bound on the loops and any length up to a quarter of the largest allocation**, for slices of zeros and one arbitrary value: `append` and `extend_from_slice` of `Vec`, and
`append`, `push_back` and `push_front` of `VecDeque`, for `u8` and `u32`; `Vec::insert` and `Arc::make_mut` for `u8`. They keep the length and the elements and have no undefined behaviour that ESBMC checks.
**What is not.** A `Vec` with more than one value that is not zero, a generic `T`, elements with drop glue, and the 22. The functions have no contract annotations. No challenge is solved: a submission needs
contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

**Found on the way.** A `memcpy` through a pointer with one named target, or of a constant length, is proved wrongly where the pointer refers to an object that the value set does not name (esbmc#14800, on master
too, and in C). Still open from esbmc#14390: a struct as the destination, and `memset` with two targets.

Next: esbmc#14800, a wrong verdict. Then the copy out of the struct buffer in `ptr_rotate_memmove` (`make_contiguous`, 4 crates), which is the struct case of esbmc#14390, and the loop of `extend_with` (`resize`, 4).

### Challenges 26 and 27: `get_mut_unchecked` of slices and `str` (PR vrs/rc-arc-get-mut-unchecked-slice)

Status: done in this PR (`vrs/rc-arc-get-mut-unchecked-slice`, esbmc#14821). Named next by the entry of esbmc#14808. esbmc#14390, ranked first there, was addressed in part by esbmc#14797, which found esbmc#14800.

`Rc::get_mut_unchecked` and `Arc::get_mut_unchecked` are in the lists of unsafe functions of the two challenges. They take a `T: ?Sized` and were rejected for a slice or a `str`; alloc's own bodies run now. Their
contract wants every other pointer to the value to have its exact type, and std's example of a breach is a write of bytes to an `Rc<[u8]>` made from an `Rc<str>`. ESBMC does not check that a `str` is UTF-8 when it is
read, so a program that calls the function and has an `Rc`, `Arc` or `Weak` of another type that is a `str` or `CStr` is rejected. Master proves such a program if the bytes are written through a sized type; that is rejected too.

`scripts/vrs/any_length_slice_harnesses.py` gains 24 crates: a write through one of two pointers to `[u8]` to `[u128]` or a `str`, read through the other, each with a `_fail` twin. As in the older crates the length is
any from 1 to the largest that fits in an allocation, and the value holds zeros and one nondeterministic value at a nondeterministic index.

Measured 2027-01-02 on ESBMC 9.0.3, master `05089c897` with this PR, Linux x86_64, LLVM 18.1.3, Rust `nightly-2026-05-01`, Bitwuzla 0.9.0, Z3 4.13.3, verify-rust-std `583ec8f9c776` (unchanged, nothing is copied).
Plain `esbmc main.rs`, 7 GB, 2 jobs beside other runs (Bitwuzla), 3 jobs (Z3):

| Expected verdict (24 new crates) | Master | This PR, Bitwuzla, 60 s | This PR, Z3, 20 s |
|---|---|---|---|
| Ch26 `Rc`, 12 crates | 0, rejected | 12 (100%), at most 25.2 s | 0, out of time |
| Ch27 `Arc`, 12 crates | 0, rejected | 12 (100%), at most 17.7 s | 0, out of time |

None has a wrong verdict. In 120 s (2 jobs) Z3 decides 1 of 4 tried, `Arc` of `u32`, as expected. But for that one the results for any length rest on Bitwuzla alone. CBMC was not run on these crates, for the reason in the entry of esbmc#14614. Kani 0.69.0 agrees with 11 of the 18 new fixtures
that have a verdict (see `COVERAGE.md`).

**What is proved**, with the allocator `Global`, **with no bound on the length**, for the unsigned integers and two pointers to one value: the write is seen through both, the other elements, the length and the strong
count stay, and there is no undefined behaviour that ESBMC checks. **What is not.** That no other borrow is active, a `dyn` and a struct with a slice tail, which stay rejected, and a value with more than
one element that is not zero. The functions have no contract annotations. No challenge is solved: a submission needs contracts and harnesses in `alloc`, run by the ESBMC `--binary` workflow, as for Challenge 30.

Next: esbmc#14800, a wrong verdict; then, by the survey of esbmc#14723, the `dyn` forms of the raw-pointer functions (Ch26, Ch27 and Ch29, 24 crates).
