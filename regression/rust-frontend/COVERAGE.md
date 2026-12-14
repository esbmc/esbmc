# Rust frontend coverage

Feature matrix and development record for the experimental Rust frontend.
Every feature PR updates the rows it touches, the Kani numbers and the open
limitations.

## Feature matrix

| Feature | IREP2 lowering | Status | Fixtures | Soundness notes |
|---|---|---|---|---|
| `()`, `bool`, `u8`-`u64` locals | `unsignedbv_type2t`, `bool_type2t` | supported | `scalar_loop_*`, `match_switch_*` | `()` is an 8-bit zero |
| `+`, `-` with overflow checks | `add2t`/`sub2t`, `overflow2t` on the `*WithOverflow` pair | supported | `add_overflow_fail`, `subtract_assume_*` | |
| comparisons, `as` between integers | `equality2t`, `lessthan2t`, ..., `typecast2t` | supported | `symbolic_sum_fail` | |
| `if`/`while`/`loop`, integer `match` | `code_goto2t`, `code_ifthenelse2t` per MIR block | supported | `scalar_loop_*`, `match_switch_*` | |
| `assert!`, `debug_assert!`, constant `panic!` | `code_assert2t` + `code_assume2t` | supported | `debug_assert_line_fail` | formatted panics rejected |
| `esbmc::any_u8()`, `esbmc::assume` | nondet `sideeffect2t`, `code_assume2t` | supported | most | |
| calls to non-generic free functions of the crate, recursion | one `code_type2t` symbol per function; `code_function_call2t`, `code_return2t` of MIR `_0` | supported | `call_*`, `recursion_*` | parameters are bound by symex, not declared in the body; same-named nested fns get a `#<index>` suffix (`call_nested_same_name_*`); unbounded recursion needs `--incremental-bmc` or `--k-induction` (`recursion_bound_unknown`) |
| generic or associated function calls | none | rejected | `unsupported_generic_call` | `unsupported Rust generic or associated call` |
| diverging user calls (`-> !`) | none | rejected | `unsupported_diverging_call` | |
| signed integers, `*`, `/`, `%`, shifts, bit operations | none | rejected | | open PRs #12034 and #12035 |
| references, raw pointers, `unsafe` | none | rejected | | `--forbid=unsafe_code` |
| tuples, structs, enums, arrays, slices, strings | none | rejected | `unsupported_tuple` | |
| closures, function pointers, traits, `dyn` | none | rejected | | |
| core/std library calls (`wrapping_add`, ...) | none | rejected | | `unsupported Rust call` |

## Kani suite

Snapshot of `model-checking/kani` `tests/kani` (main, cloned 2026-12-14;
702 `.rs` files). A file with exactly one `#[kani::proof]` harness is adapted:
the harness is renamed to `main`, Kani attributes are dropped,
`let x: u8 = kani::any()` becomes `esbmc::any_u8()` and `kani::assume` becomes
`esbmc::assume`. Any other `kani::` use leaves the file unadapted. Each
adapted file runs once with default options (Bitwuzla), 60 s limit.

| Outcome (per file) | master | this PR |
|---|---|---|
| adapted | 321 | 321 |
| VERIFICATION SUCCESSFUL | 1 (0.3%) | 2 (0.6%) |
| VERIFICATION FAILED | 0 | 0 |
| rejected by the frontend: local type | 132 (41.1%) | 135 (42.1%) |
| rejected by the frontend: call | 8 (2.5%) | 1 (0.3%) |
| rejected by the frontend: constant, assertion | 0 | 3 (0.9%) |
| rejected by rustc (unstable features, `unsafe`, lints, `any_*` missing) | 180 (56.1%) | 180 (56.1%) |
| timeout / resource limit | 0 | 0 |
| not adapted (other Kani APIs, non-`u8` `any`, zero or several harnesses) | 381 | 381 |

Both successful files match Kani's expected verdict:
`FunctionCall_ImplicitReturn` (new) and `TargetFeatures` (empty harness).
Of the 8 files master rejected at a user call, `FunctionCall_ImplicitReturn`
now verifies; 6 stop at a later construct: a local type (`Closure/main`,
`Print/no_semicolon`, `Strings/main`), a `u128` or float constant
(`CodegenConstValue/u128`, `FunctionCall_NoRet-NoParam`) or the `%` assertion
(`FunctionCall_NoRet-Param`); `ForbidUnstableFeatures` stops at the core call
`u8::wrapping_add` inside the user function.

## Development record

1. Initial slice (#12025): unsigned scalars, `+`/`-`, comparisons, casts,
   control flow, assert/assume/panic, `any_u8`.
2. User-defined function calls: the driver lowers the entry point and every
   non-generic crate-local `fn` reachable from it; each becomes a function
   symbol with typed parameters, called through `code_function_call2t`.
   No IREP2 extension.

## Open limitations

- Only `u8`-`u64` and `bool` scalars; signed integers and the remaining
  integer operators are in open PRs.
- Generic, associated (`impl`) and diverging user functions, closures and
  function pointers are rejected.
- Library calls other than the `esbmc` runtime and constant-message panics
  are rejected.
- Plain BMC (no `--incremental-bmc`/`--k-induction`) unwinds recursion on a
  nondet argument without bound and never terminates; `--unwind` is rejected
  for Rust in that mode, so there is no way to bound it there.
- The driver relies on parameters and `_0` never being split checked-arithmetic
  tuples (they are scalars); the C++ side rejects a mismatch as an argument or
  result type mismatch.
- `--symbol-table-only` is rejected for Rust, so lowered symbols are checked
  through `--goto-functions-only` only.
