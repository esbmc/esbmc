# Rust frontend coverage

Feature coverage of the experimental Rust frontend, measured against Kani's
`tests/kani/` suite. Each feature PR updates its row(s) and the Kani table.

## Features

| Feature | IREP2 lowering | Status | Fixtures | Soundness notes |
|---|---|---|---|---|
| `()`, `bool`, `u8`-`u64` locals | `unsignedbv_type2t`, `bool_type2t` | supported | all | `()` is an 8-bit zero |
| `i8`-`i64` locals and constants | `signedbv_type2t`; MIR constant bits sign-extended | supported | `signed_*` | |
| `usize`, `isize` | 64-bit `unsignedbv`/`signedbv` | supported | `signed_cast_pass` | exact on the two supported 64-bit hosts |
| `i128`, `u128`, floats, `char` | none | rejected | `unsupported_i128` | |
| `+` `-` `*` with overflow panic | `add2t`/`sub2t`/`mul2t` and `overflow2t` | supported | `add_overflow_fail`, `mul_*` | |
| `/` `%` | `div2t`, `modulus2t` (truncating) | supported | `signed_div_rem_*`, `div_*`, `rem_*` | rustc emits the zero and `MIN / -1` assertions |
| unary `-`, `!` | `neg2t`, `bitnot2t`, `not2t` | supported | `neg_overflow_fail`, `bitwise_*` | |
| `&` `\|` `^` | `bitand2t`/`bitor2t`/`bitxor2t`; `and2t`/`or2t`/`xor2t` on `bool` | supported | `bitwise_*` | |
| `<<` `>>` | `shl2t`; `ashr2t` signed, `lshr2t` unsigned; amount masked to width | supported | `shift_*` | the mask is MIR semantics; rustc's range assertion runs first, so no fixture can observe it |
| comparisons, `as` int casts | relational `2t`, `typecast2t` | supported | `signed_cast_*` | |
| `if`, `while`, `loop`, integer `match` | `code_goto2t`, labels | supported | `match_*`, `signed_match_*`, `scalar_loop_*` | |
| `assert!`, `debug_assert!`, literal `panic!` | `code_assert2t` + `code_assume2t` | supported | | formatted messages rejected |
| nondet `esbmc::any_<int\|bool>()`, `esbmc::assume` | `gen_nondet`, `code_assume2t` | supported | | |
| user function calls | none | rejected | `reject_*` | next |
| references, tuples, structs, arrays, enums, unsafe | none | rejected | `unsupported_tuple` | |

## Kani tests

Directories examined: ArithOperators, ArithEqualOperators,
BitwiseArithOperators, BitwiseEqualOperators, BitwiseShiftOperators,
Bool-BoolOperators, LT-GT-LE-GE, EQ-NE, Parenths, Assume, Assert,
IfElseifElse_NonReturning, IfElseifElse_Returning, Cast,
LoopWhile_NonReturning, LoopLoop_NonReturning, Never, Panic, Match (19).
Each `#[kani::proof]` harness became `fn main`, `kani::any()` on a scalar
became `esbmc::any_<type>()`, `kani::assume` became `esbmc::assume` and
`kani::assert(c, "m")` became `assert!(c)`. Loop
harnesses, which Kani bounds with `#[kani::unwind]`, ran with
`--incremental-bmc`. Bitwuzla and Z3 gave the same outcome on every harness.

| Outcome | Harnesses | % of 79 |
|---|---|---|
| expected verdict | 21 | 26.6 |
| wrong verdict | 0 | 0.0 |
| frontend rejects a construct (local type 14, float cast 9, call 2) | 25 | 31.6 |
| other Kani API (`kani::cover`, `any_where`, `slice`, untyped `any`) | 15 | 19.0 |
| `unsafe` code | 8 | 10.1 |
| other compile errors (lints, unstable features, `libc`, harness in a module, a compile-fail test) | 10 | 12.7 |

The 21: ArithOperators main/div_fail/div_zero_fail/rem_fail/rem_zero_fail,
ArithEqualOperators, BitwiseArithOperators main/bool, BitwiseEqualOperators,
BitwiseShiftOperators main, Bool-BoolOperators, EQ-NE, LT-GT-LE-GE, Parenths,
IfElseifElse (2), Match match_bool, LoopWhile (2), LoopLoop (2).
Each uses an operator or an `any_*` type added in the signed-arithmetic
increment.

## Record

1. Signed integers, `usize`/`isize`, `*` `/` `%`, bit operations, shifts and
   unary operators, with Rust's overflow, division-by-zero and shift panics.
   No IREP2 extension. Next: user-defined function calls; most remaining
   rejections need floats or non-scalar locals, which in turn need calls to
   be useful.
2. `mul_pass` read FAILED under `--z3` in the Rust CI job, which links
   Ubuntu 24.04's Z3 4.8.12 (other jobs download 4.13.3). Z3 before 4.8.15
   folds `bvsmul_no_overflow` on numerals as unsigned, so `-3i16 * 5`
   overflowed. Over all 8-bit pairs 4.8.12 and 4.8.14 give 1669 false alarms
   and no misses; 4.8.15 and 4.13.3 give none. `z3_convt::overflow_arith` now
   uses the generic check for signed `*` on older Z3. Not Rust-specific:
   `int i = -3; i * 5` with `--overflow-check --z3` failed the same way
   (`regression/esbmc/z3_smul_const_overflow`).
