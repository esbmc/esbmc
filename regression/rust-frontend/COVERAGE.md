# Rust frontend coverage

Feature matrix and development record for the experimental Rust frontend.
Every feature PR updates the rows it touches, the Kani numbers and the open
limitations.

## Feature matrix

| Feature | IREP2 lowering | Status | Fixtures | Soundness notes |
|---|---|---|---|---|
| `()`, `bool`, `u8`-`u64` locals | `struct_type2t` without members, `bool_type2t`, `unsignedbv_type2t` | supported | `scalar_loop_*`, `match_switch_*` | |
| `i8`-`i64` locals | `signedbv_type2t` | supported | `signed_*`, `cast_signed_*` | constants arrive as two's-complement bits and are sign-extended |
| `usize`, `isize` | 64-bit `unsignedbv_type2t`/`signedbv_type2t` | supported | `mul_pass` | driver asserts a 64-bit host; rustc targets the host |
| `char` locals, parameters, fields, constants, `esbmc::any_char()`, comparisons, `match` on literals and ranges, `as` casts (`u8 as char`, `char as` any integer), `Ord`/`max`, `char::from_u32`, `is_ascii_*` | `unsignedbv_type2t(32)`; constants are `constant_int2t` and are rejected unless a scalar value; `any_char()` is a nondet `u32` followed by `code_assume2t`(`c <= 0x10FFFF && (c < 0xD800 \|\| c > 0xDFFF)`); casts are `typecast2t`; core's `transmute::<u32, char>` (MIR `CastKind::Transmute`, only this pair) is a `typecast2t` preceded by `code_assert2t` of the same validity condition | supported | `char_*` | a char is unsigned, so `char as i8` truncates and `char as u64` zero-extends (`char_cast_pass`); nondet values exclude the surrogate gap and stop at `U+10FFFF` (`char_nondet_fail`, `char_nondet_max_fail`); safe code cannot transmute, and core transmutes only after its range check, so no fixture reaches the transmute assertion; k-induction havocs a char local without the validity assumption, which can only add spurious counterexamples |
| `char::to_digit`, `char::from_digit` | core's MIR; its inlined `Arguments::from_str` panic becomes a literal message (see the literal panics row) | supported | `char_to_digit_*` | |
| `char::is_alphabetic`, `is_numeric`, `is_alphanumeric`, `is_lowercase`, `is_uppercase` and `is_whitespace`, also as a pattern (`str::find`, `trim_matches`, `split`), as the closure of an iterator adaptor and as a `fn` pointer | core's MIR, except its lookups in the tables of letters, numeric characters and the two cases. `classes.rs` lists the ranges of each, lowered to `and2t`/`or2t` of unsigned `lessthanequal2t`, without a branch or an array. rustc exports neither MIR nor tables for the first two; the lookups of the cases have MIR, but its bit sets are slow with Z3 for a symbolic `char`. No irep2 extension | supported (this PR; the cases and `is_whitespace` lowered before, without a fixture) | `char_is_*`, `char_case_alphabetic_*`, `char_class_*`, `str_class_*` | exact: `oracle/char_classes.rs` compares every `char` with std. Each call in the crate adds a copy of the ranges, about 0.5 s for `is_alphabetic` |
| `char::to_uppercase` and `to_lowercase`, called or as a `fn` value, and the methods of the iterators they return (`next`, `next_back`, `nth`, `len`, `count`, `last`, `rev`, `zip`, `==` by `eq`, `collect` into a `String`, `to_string`, `format!`, as `dyn Iterator`) | core's MIR, except its table lookups `to_lower` and `to_upper` and the iterator methods that only call the same one of their field, for which rustc exports no MIR. `classes.rs` lists the mappings as ranges with an offset and, for a `char` that maps to several, the second and third one: `lessthanequal2t`, `and2t` and `if2t`, then one `add2t`, without a branch or an array. The sum is checked to be a `char`. No irep2 extension | supported (this PR) | `char_to_uppercase_*`, `char_to_lowercase_*`, `char_case_*` | exact: `oracle/char_classes.rs` compares every `char` with std. Each call in the crate adds a copy of the ranges. Calling `next` twice, or `clone` and `last`, on the mapping of a symbolic `char` is slow (over 30 s with Z3 for the first, over 100 s on a loaded machine for the second); `len` is fast. `to_titlecase` is unstable and rejected by rustc |
| `str::to_uppercase` and `to_lowercase`, `escape_unicode` called by the crate | none | rejected | `unsupported_str_to_uppercase` | `unsupported Rust call` |
| `i128`, `u128` locals, constants (two 64-bit words across the FFI), `esbmc::any_i128()`/`any_u128()`, arithmetic with overflow checks, shifts, comparisons, `as` casts to and from other integers, `ctlz`, `ilog2`/`ilog10` and their `checked_` forms | `signedbv_type2t(128)` / `unsignedbv_type2t(128)`; a constant is `high * 2^64 + value`, sign-extended for `i128` | supported (PR vrs/rust-int128) | `int128_*`, `ilog128_pass` | every operation is width-generic IREP2, so the checks match the narrower types (`int128_add_overflow_fail`, `int128_mul_overflow_fail`, `int128_shift_fail`, `int128_div_zero_fail`); a constant above 64 bits that the high word dropped would read SUCCESSFUL (`int128_const_high_fail`, `int128_signed_const_fail`); casts between a float and a 128-bit integer are supported (PR vrs/float-128bit-cast; `float_i128_*`); a `match` on a 128-bit integer with arms above 64 bits is supported (`switch_u128_*`, `switch_i128_*`: each `SwitchTarget` carries a high word, compared as a 128-bit constant; `switch_u128_fail` and `switch_i128_fail` read SUCCESSFUL if the high word is dropped); as are enum discriminants that do not fit in 64 bits |
| `f16`, `f128` | none | rejected | | `unsupported Rust local type` |
| `f32`, `f64` locals, constants, `esbmc::any_f32()`/`any_f64()`, `+ - * /`, unary `-`, comparisons, `as` between floats and integers | `floatbv_type2t` (23/8, 52/11), `constant_floatbv2t` from the IEEE encoding, `ieee_add2t`/`ieee_sub2t`/`ieee_mul2t`/`ieee_div2t` and int/float `typecast2t` with a constant round-to-nearest-even mode, `neg2t`; float to int is `if2t`(`isnan2t` → 0, `<= MIN` → MIN, `>= 2^w` → MAX, else `typecast2t`) | supported | `float_*` | Rust has no rounding-mode control, so the mode is the constant 0, not `__ESBMC_rounding_mode`; `equality2t` and the orderings are IEEE comparisons (NaN unordered, `-0 == 0`, `float_nan_fail`); the saturation bounds are powers of two, exact in both formats; the backend always truncates a float-to-int `typecast2t`, whatever its rounding field |
| float methods with exactly specified results: `abs`, `sqrt`, `mul_add`, `floor`, `ceil`, `trunc`, `round`, `round_ties_even`, `copysign`, and core/std methods built on them (`signum`, `is_finite`, `fract`) | std's inherent `f32`/`f64` methods are lowered from their MIR like core functions; the core intrinsics they reach become `abs2t` (`fabs`), `ieee_sqrt2t`, `ieee_fma2t`, `nearbyint2t` with a constant `ieee_floatt` mode (floor: to -inf, ceil: to +inf, trunc: to zero, round: ties away, round_ties_even: ties even) and `if2t(signbit2t(y), neg2t(abs2t(x)), abs2t(x))` for `copysign`; sqrt and fma round to nearest-even | supported | `float_*_pass`, `float_abs_fail`, `float_sqrt_fail`, `float_mul_add_fail`, `float_round_fail`, `float_floor_fail`, `float_copysign_fail` | IEEE 754 specifies each result exactly and Rust guarantees it; `float_sqrt_fail` (sqrt(1 + 2^-23) rounds to 1.0) and `float_mul_add_fail` (a single rounding) read SUCCESSFUL under a real-valued or unfused model; the SMT encoding leaves a NaN's sign bit free (esbmc/esbmc#7021), so `copysign` with a NaN sign may return either sign, a superset of Rust's |
| float methods that call libm through std's `cmath` (`tan`, `asin`, `sinh`, `exp_m1`, `ln_1p`, `cbrt`, `hypot`, ...) | none | rejected | `unsupported_float_tan` | `unsupported Rust call` at the intrinsic or `cmath` function, `in std code` / `in core code`; transmutes between floats and integers are `unsupported Rust expression` |
| `f32::min`, `f32::max`, `f64::min`, `f64::max` (core's `minimum_number_nsz_f32`, `maximum_number_nsz_f32`, ... intrinsics), called directly or as function values | `rust_opt::float_min`, `float_max`: for min, `if2t(isnan2t(y) \|\| x < y \|\| (x == y && nondet), x, y)`; max tests `y < x` | supported (this PR) | `float_min_*`, `float_max_*` | the other operand if one is NaN, NaN if both are. Rust leaves open which of two equal operands is returned, so the sign of `(-0.0).min(0.0)` is drawn afresh by each call. Rejected before |
| `f32::sin`, `f64::sin`, `f32::cos`, `f64::cos` (core's `sinf32`, `sinf64`, `cosf32`, `cosf64` intrinsics, reached from std's inherent methods) | `rust_opt::float_enclosure`: `dst = if2t(isnan(x) \|\| isinf(x), NaN, if2t(x == 0, exact, nondet))` followed by `code_assume2t(!(finite && x != 0) \|\| -1 <= dst && dst <= 1)`; `exact` is `x` for sin (keeps the zero's sign) and 1 for cos | supported (this PR) | `float_sin_bound_pass`, `float_sin_zero_pass`, `float_cos_zero_pass`, `float_cos_zero_fail`, `float_sin_inf_fail`, `float_sin_negzero_fail` | Rust leaves the precision of sin and cos to the platform's libm, so the result is an enclosure, not a value: any value in [-1, 1] for a finite nonzero argument (every libm returns a faithfully rounded result, never beyond 1), NaN for a NaN or an infinity, exactly `x` for sin of a zero and exactly 1 for cos of a zero (IEEE 754-2019 9.2, true of glibc, musl and macOS libm). Every call draws an independent value, so `x.sin() == x.sin()` can fail spuriously. Kani's CBMC model is weaker at zero: it proves `cos(0) == 1` but not `sin(0) == 0`, so `float_sin_zero_pass` reads FAILED under Kani (the native run agrees with ESBMC). `float_sin_inf_fail` and `float_sin_negzero_fail` read SUCCESSFUL if an infinity is treated as finite or the sign of a zero is dropped; `float_sin_bound_pass` reads FAILED without the bound; `tan` and the inverse functions stay rejected (`unsupported_float_tan`) |
| `f32::powi`, `f64::powi` (core's `powif32`, `powif64` intrinsics, reached from the inherent methods) | `rust_opt::float_enclosure` variant 2 (`lhs` the base, `rhs` the `i32` exponent): `dst = if2t(n == 0, 1, if2t(isnan(x), NaN, nondet))` and `code_assume2t(n == 0 \|\| isnan(x) \|\| (!isnan(dst) && ((n & 1) != 0 ? signbit(dst) == signbit(x) : !signbit(dst))))` | supported (this PR) | `float_powi_even_pass`, `float_powi_zero_pass`, `float_powi_odd_sign_pass`, `float_powi_odd_sign_fail`, `float_powi_even_zero_fail`, `float_powi_nan_fail` | Rust leaves the precision of `powi` to the platform, so the result is an enclosure: 1 for the exponent 0 (any base, NaN included), NaN for a NaN base, otherwise any non-NaN value with the base's sign bit for an odd exponent and a clear sign bit for an even one (zeros and infinities included: `(-0.0).powi(3)` is `-0.0` or `-inf`, `(-inf).powi(2)` is `+inf`). No magnitude is claimed, so `x.powi(2) == x * x` and `x.powi(2) >= x` stay unprovable. Each call draws an independent value. `float_powi_odd_sign_fail` reads SUCCESSFUL if the sign rule over-constrains the result, `float_powi_even_pass` and `float_powi_odd_sign_pass` read FAILED without it; `tan` and the inverse functions stay rejected (`unsupported_float_tan`) |
| `f32` and `f64` `exp`, `exp2`, `ln`, `log2`, `log10` (core's `expf32`, `logf32`, ... intrinsics, reached from std's inherent methods; `log(base)` divides two `ln`) | `rust_opt::float_enclosure` variants 3 to 7: `dst = if2t(special, value, nondet)` and `code_assume2t(special \|\| low <= dst && dst <= high && ...)`. `exp`: with `x * log2(e) = i + f`, the bounds are `2^i` times three lines below and two chords above `2^f`; logarithms: with `x = 2^e * (1 + g)`, `e` plus two chords below and three lines above `log2(1 + g)`, scaled. The lines are 16.16 fixed-point `signedbv_type2t(32)` arithmetic, moved from and to the float's encoding by `bitcast2t` | supported (this PR) | `float_exp_*`, `float_exp2_*`, `float_log_*`, `float_log2_*` | libm's precision is unspecified, so each result is an interval, widened by 2^-10, far above any libm's error. `exp` lies within about 3% of the true value and a logarithm within about 0.05 of the true `log2`. Exact: NaN for a NaN (and for the logarithm of a negative number), `exp(+-0) = 1`, `exp(-inf) = +0`, `ln(+-0) = -inf`, `ln(1) = 0`, infinities. `exp(x) >= 1` exactly for `x >= 0` and `ln(x) >= 0` exactly for `x >= 1`, up to equality. `exp` beyond the exponent range may be infinite (above) or anything from 0 to `2^(2 - bias)` (below); the logarithm of a subnormal is bounded only by the subnormal range. Each call draws an independent value, so monotonicity and `x.exp() == x.exp()` stay unprovable |
| `f32::powf`, `f64::powf` | `rust_opt::float_enclosure` variant 8 | supported (this PR) | `float_powf_*` | 1 for `y = 0` or `x = 1`; NaN for a NaN operand, or either of the two when both apply (a signalling NaN gives NaN); for an `x` with a clear sign bit, a non-NaN result with a clear sign bit, at least 1 if `x > 1` and `y > 0` agree and at most 1 if not; nothing is claimed for an `x` with its sign bit set. No magnitude is claimed |
| `transmute` between plain integer data of equal size (integers, and arrays, tuples and structs of integers with no padding: `[u8; 4]` as `u32`, `u32` as `[u16; 2]`, `u8` as `i8`), and core's `to_{le,be,ne}_bytes` and `from_{le,be,ne}_bytes` built on it | `Op::Transmute`: the source's bytes are `typecast2t` to `u8` of `lshr2t` (little-endian, as the x86_64 host), regrouped by `shl2t`/`bitor2t` into the destination's integers, which `constant_array2t` and `constant_struct2t` collect | supported | `transmute_bytes_*` | the driver admits a pair only when both types hold nothing but integers, their layout size equals the sum of the integer sizes (no padding bytes to read) and neither has a niche, or as the row below says; references stay rejected as `transmute in the crate`; types with padding: two rows below |
| `transmute` in the crate to and from `bool`, `char` and enums without fields, alone or in arrays, tuples and structs without padding, and between `f32` or `f64` and the unsigned integer of its width | the `Op::Transmute` of the row above into a fresh local: a `bool` is its byte, and an enum a `constant_struct2t` of its tag and empty variants. `Op::ValidValue` then asserts that the local is valid, before it is used. rustc's own check before a transmute to an enum is an `Assert` of its MIR. A float is `Op::FloatBits`. No irep2 extension | supported (this PR) | `transmute_{bool,enum,char,float,struct}_*`, `unsupported_transmute_{option_bool,non_zero,enum_payload,enum_align}` | bits that are no value of the type fail with `read of an invalid value`, or, for a transmute to an enum itself, rustc's `trying to construct an enum from an invalid value`. The tag's type and the order of fields are rustc's, also without a `repr`, where Rust leaves them open. Rejected as `transmute in the crate`: enums with fields, `Option`, `NonZero`, structs with a `?Sized` last field that rustc reorders (`unsupported_transmute_unsized_tail*`), floats inside arrays or structs, `f32` to `i32`. The bits of a NaN are any NaN's, as for `to_bits`, so a NaN does not keep its bits on the way through a float |
| `transmute` to and from arrays, tuples and structs with padding, of the integers, `bool`s, `char`s and enums of the two rows above (`Padded` as another `struct`, `[u8; 12]` as `Padded`, not `Padded` as `[u8; 12]`) | the `Op::Transmute` of the rows above. The driver finds the bytes of each type that hold data, from rustc's field offsets. In C++ a padding member of the `struct_type2t` skips its bytes on both sides. No irep2 extension | supported (this PR) | `transmute_padding_*`, `uninit_transmute_padding_*`, `unsupported_transmute_padding*` | admitted only if each byte of data in the result is one of data in the source, as an integer read from padding is undefined behaviour; others stay rejected as `transmute in the crate`, also where that is what the program should be told. The padding of the result has no value: reading it through a pointer fails as `read of uninitialised memory`. Structs without `repr(C)` have the layout of the pinned rustc, which Rust leaves open. A type with a zero-sized field (`PhantomData`) and an array of more than 65536 padded elements (`unsupported_transmute_padding_length`) stay rejected |
| `f32::to_bits`, `f64::to_bits`, `from_bits` (`transmute` between a float and the unsigned integer of its width) and the core methods built on them (`is_sign_negative`, `is_sign_positive`, `is_normal`, `is_subnormal`, `classify`, `%` on floats through `is_normal`) | `rust_opt::float_bits`: `from_bits` is `bitcast2t`; `to_bits` is `if2t(isnan(x), nondet, bitcast2t(x))` followed by `code_assume2t(!isnan(x) \|\| (bits & 0x7FFF..) > 0x7F80..)` | supported (this PR) | `float_bits_*`, `vec_macro_float_pass` | a NaN's bits are not fixed by the SMT float sort, so `to_bits` of a NaN is any NaN pattern (sign and payload free), which contains the bits of every hardware NaN; every read of a NaN is independent, so `x.is_sign_negative() == (x.to_bits() >> 31 == 1)` can fail spuriously for a NaN, and `from_bits(b).to_bits() == b` for a NaN `b`; no spurious pass |
| float `%` (fmod) | `ieee_rem2t` (IEEE remainder) corrected toward zero with `ieee_add2t`/`ieee_sub2t` and `if2t` | supported (this PR) | `float_rem_pass`, `float_rem_fail`, `float_rem_mixed_sign_fail`, `float_rem_special_pass` | fmod is exact, so the correction is exact. Raw `ieee_rem2t` rounds the quotient to nearest and would make `-5.0 % 3.0` 1.0 instead of -2.0, so the mixed-sign fixtures read SUCCESSFUL under that mistake. NaN, infinite and zero operands follow `ieee_rem2t`; a zero result keeps the dividend's sign. Replaces `unsupported_float_rem`; Kani not run |
| `+`, `-`, `*` with overflow checks | `add2t`/`sub2t`/`mul2t` and `overflow2t` on the `*WithOverflow` pair | supported | `add_overflow_fail`, `signed_add_*`, `mul_*` | overflow flag uses operand signedness |
| `/`, `%` | `div2t`, `modulus2t` (truncating, as in Rust) | supported | `signed_div_rem_*`, `div_*_fail`, `rem_*_fail` | rustc emits the zero and `MIN / -1` asserts; both are lowered |
| `<<`, `>>` | `shl2t`, `ashr2t` (signed), `lshr2t` (unsigned) | supported | `shift_*`, `shift_right_overflow_fail` | amount is masked to `rhs mod BITS` as MIR defines; rustc's `rhs < BITS` assert precedes it |
| unary `-`, `!` | `neg2t`, `bitnot2t`, `not2t` | supported | `neg_overflow_fail`, `shift_bitwise_pass` | negation overflow assert lowered |
| `&`, `\|`, `^` | `bitand2t`/`bitor2t`/`bitxor2t`; `and2t`/`or2t`/`xor2t` on `bool` | supported | `shift_bitwise_*` | |
| `as` between integers, `bool as int` | `typecast2t` | supported | `cast_signed_*`, `symbolic_sum_fail` | wraps (truncate / sign- or zero-extend) |
| comparisons | `equality2t`, `lessthan2t`, ... | supported | all | signed compare follows the operand type |
| `<`, `<=`, `>`, `>=` on `bool` (false < true); `bool::cmp`, `min`, `max` through core | `and2t`/`or2t` of `not2t` of an operand: `lt` is `!a && b`, `le` is `!a \|\| b`, `gt` is `a && !b`, `ge` is `a \|\| !b` (MIR `Lt`/`Le`/`Gt`/`Ge` on `bool`, previously `invalid Rust MIR: unsupported boolean operation`); `cmp` is core's own body (`i8` subtraction) | supported (this PR) | `bool_order_*` | `bool_order_pass` pins all four operators, the reflexive cases, `cmp`, `min` and `max` against their truth tables; `bool_order_direction_fail` reads SUCCESSFUL if `gt` is lowered as `lt` (checked by mutation). Kani 0.68.0 reports FAILED on `bool_order_pass` (symbolic `a < b`, its own issue #5232, which `tests/kani/Bool-BoolOperators/ordering.rs` regresses); concrete bools and `as u8` comparisons agree with ESBMC and the native run is exhaustive (4 of 4 inputs) |
| `if`/`while`/`loop`, integer `match` | `code_goto2t`, `code_ifthenelse2t` per MIR block | supported | `scalar_loop_*`, `match_switch_*`, `match_negative_*` | signed switch values are sign-extended constants |
| `assert!`, `debug_assert!`, constant `panic!` | `code_assert2t` + `code_assume2t` | supported | `debug_assert_line_fail` | messages with format arguments: see formatted panics |
| `esbmc::any_<int>()`, `any_bool()`, `esbmc::assume` | `sideeffect2t` nondet, `code_assume2t` | supported | most | one function per scalar type |
| calls to non-generic free functions of the crate, recursion | one `code_type2t` symbol per function; `code_function_call2t`, `code_return2t` of MIR `_0` | supported | `call_*`, `recursion_*` | parameters are bound by symex, not declared in the body; same-named nested fns get a `#<index>` suffix (`call_nested_same_name_*`); unbounded recursion needs `--incremental-bmc` or `--k-induction` (`recursion_bound_unknown`) |
| calls to `impl` methods of the crate: inherent methods and associated fns, trait methods of crate-local impls, derived `PartialEq::eq` (`==`) on structs and fieldless enums | each call is resolved with `Instance::try_resolve`; the impl method becomes a function symbol like any free fn, called through `code_function_call2t` | supported | `method_pass`, `method_mut_fail`, `derive_eq_fail`, `trait_dispatch_fail` | only an `InstanceKind::Item` of a crate-local `fn`/associated fn is lowered (generic ones per instance, see below); `self`, `&self`, `&mut self` are ordinary parameters |
| calls to generic crate-local functions (type, const and lifetime parameters), methods of generic impls, trait default methods, associated consts of a generic `T` | one function symbol per `ty::Instance`, lowered from its MIR instantiated with the instance's arguments; called through `code_function_call2t` like a non-generic fn; a `Drop` of a type without drop glue is a `code_goto2t` | supported | `generic_*`, `trait_default_*` | each instance is typed after substitution (`head::<i8>` returns a signed char, `generic_fn_fail`); trait calls inside a generic body resolve per instance (`generic_bound_pass`); drop flags are kept as ordinary locals |
| polymorphic recursion | none | finite chains supported (this PR), unbounded rejected | `generic_chain_*`, `nested_option_eq_*`, `unsupported_generic_recursion`, `unsupported_generic_chain_depth` | up to 8 instances of one definition on a discovery chain are lowered (`Option<Option<T>> ==`, `Wrap<Wrap<T>>::depth`); the ninth is `polymorphic recursion`, so `f::<T>` calling `f::<(T, T)>` is still rejected, now at depth 8 |
| calls that never return (`-> !` functions, functions returning an empty enum), direct and through a `fn` pointer | `code_function_call2t` with no result, then `code_assume2t(false)`; the MIR call has no return block, the FFI target is `SIZE_MAX` | supported | `diverging_call_*`, `diverging_fn_pointer_*`, `empty_enum_return_*` | the callee's own panic or assertion is checked as in any call; the statements after the call are unreachable, as Rust has no return edge |
| `&T`, `&mut T` to scalars, nested (`&&T`), as locals, parameters and results | `pointer_type2t`; `address_of2t` for a borrow, `dereference2t` per `*` | supported | `ref_*` | safe Rust guarantees the pointee is live and unaliased by writers, so no lifetime model is needed; symex still emits its dereference checks, which pass; `c:@__ESBMC_alloc`, `__ESBMC_is_dynamic`, `__ESBMC_alloc_size` are declared because k-induction havocs references (`ref_loop_kinduction_*`) |
| thin raw pointers (`*const T`, `*mut T` to sized `T`) as locals and fields; casts between them (`PtrToPtr`) and transmutes to `usize`; `&raw const`/`&raw mut` of any place; raw slice and `str` pointers (`len`, cast to their data pointer, unsized from `*mut [T; N]`) | `pointer_type2t`, as a reference (a raw slice pointer is the slice struct); `&raw` is `address_of2t`; casts are `typecast2t` (to `usize`: the object's address; from a raw slice pointer: its `data` member) | supported | `box_*`, `raw_pointer_*` | dereferencing one in the crate needs `unsafe` (`unsafe_raw_deref_*`); `NonNull`'s pattern type `*const T is !null` is its base type |
| `hint::select_unpredictable` and the intrinsic of that name on scalars and thin raw pointers (core's `binary_search`, `binary_search_by`, `partition_point` on slices) | `if2t` on the condition, assigned to the result | supported (esbmc#12542) | `select_unpredictable_*`, `binary_search_*` | the unselected value has no drop glue; other types stay rejected |
| thin raw pointer comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) of pointers into one object, in the crate and in core bodies (`offset_from_unsigned`'s precondition) | `code_assert2t(same_object2t(a, b))` ("distance or comparison of pointers to different objects", accepted when either operand is null), then both operands `typecast2t` to `size_type2()` temporaries compared as integers | supported | `raw_pointer_compare_*`, `const_alloc_shared_*`, `null_ptr_pass` | within one object the address order is the offset order, so the comparison is exact; across objects ESBMC's layout reserves one byte past each object and keeps each constant allocation apart, while natively the end of one object may be the start of the next and equal constants may be merged, so such a comparison fails the assertion instead of returning a layout-dependent result (`raw_pointer_compare_objects_fail`) |
| `==` and `!=` of thin raw pointers into two different objects, in the crate, `ptr::eq`, `ptr::addr_eq`, `ptr_eq` of `Rc`, `Arc` and their `Weak`s, `NonNull` | the assertion of the row above also accepts two pointers that are each `valid_object2t` with `pointer_offset2t` below the object's entry in the global array `__ESBMC_rust_extent`, indexed by `pointer_object2t`. The entry is the size of the object, assigned where the crate borrows a local or a static and where the heap allocates; 0 otherwise | supported (this PR) | `ptr_eq_*`, `ptr_order_objects_fail` | bytes of two live objects have different addresses in any layout. Whatever Rust leaves open still fails the assertion: one past the end, constants, zero-sized objects, types whose layout is not rustc's, ended or freed objects, a local moved out of and not borrowed again, locals of core's bodies, `<` and its like. `StorageLive` and `StorageDead` are lowered without `unsafe` too when a program has such a comparison. The result is `same_object2t` or a null operand, and equal addresses, so that symex folds it for two objects it knows |
| `Cell::swap` of any two cells (esbmc#14080) | in core's body, the comparison of the two references is `Op::SameAddress` without the assertion of the rows above: `same_object2t` and equal addresses. The overlap check after it compares the addresses as integers | supported (this PR) | `github_14080_*`, `cell_swap_*` | two live cells in different objects have different addresses, unless they are zero-sized, and then the swap does nothing whichever way they compare. A dangling reference fails where the crate makes it (`cell_swap_dangling_fail`), overlapping cells at core's panic (`cell_swap_overlap_fail`) |
| `==` of pointers to two nodes of a `BTreeMap` or `BTreeSet`, with which `range` and `range_mut` find the end (esbmc#13657) | as in the row above, but each pointer must be `valid_object2t` with `pointer_offset2t` 0; `__ESBMC_rust_extent` is not used | supported (this PR) | `github_13657_*`, `btree_map_range_*` | such a pointer is to the start of a node on the heap, which is not zero-sized in any layout, so keys and values whose layout is not rustc's are accepted too |
| `==` and `!=` of raw pointers and `NonNull`s that std compares for the crate: the elements of a `Vec`, array, slice, `VecDeque`, `LinkedList` or `BTreeMap` in `==`, `contains`, `starts_with`, `dedup` or `Iterator::eq` (esbmc#13705) | as in the row for two different objects: every `eq` of std has its assertion, whoever calls it (`ne` of pointers calls `eq`) | supported (this PR) | `github_13705_*`, `pointer_elements_*` | std compares the ends of a range with the operator in another function, whose assertion stays that of pointers into one object. `<` and its like on such elements still need one object |
| raw pointer constants other than null and the address of a mutable static (`16 as *const u8`), wide raw pointer comparisons (`*const [T]`), other `unsafe` operations | none | rejected | `unsupported_raw_pointer_constant`, `unsupported_raw_slice_pointer_compare` | `unsupported_unsafe_*` for the unsafe operations; `unsupported Rust raw pointer operation` / `constant`: a wide comparison also compares the metadata |
| tuples, structs (generic ones monomorphised), nesting, references to and in them | `struct_type2t` (tuple fields named `0`, `1`, ...), `constant_struct2t` for a literal, `member2t` per field projection | supported | `struct_*`, `tuple_overflow_fail` | fields are typed from the type table, so a literal is checked field by field; a struct whose field type is an unnormalised associated type is rejected; recursive types are rejected |
| fixed-size arrays `[T; N]` of any supported type, nested, in structs, behind references, as parameters and results | `array_type2t` with a `size_type2()` length, `constant_array2t` for `[a, b]`, `constant_array_of2t` for `[x; N]`, `index2t` per `a[i]` and array-pattern element | supported | `array_*` | rustc's `i < N` bounds assert is lowered (`index out of bounds`), and ESBMC's own bounds check follows it; arrays are values, so a callee's writes stay in its copy (`array_param_copy_fail`) |
| slices `&[T]`/`&mut [T]` borrowed from arrays (unsize coercion), as locals, parameters and results; `.len()` (also on arrays), `s[i]`, `&s[i]`, reborrows, slice patterns (`[x, .., y]`) | a reference to `[T]` is a `struct_type2t` `{data: pointer_type2t(T), len: size_type2()}`; unsize builds `constant_struct2t{&a[0], N}`; `s[i]` is `dereference2t(add2t(data, i))`; `PtrMetadata` and `<[T]>::len` read `member2t` `len`; a constant index from the end is `len - k` | supported | `slice_*` | rustc's `i < len` assert is lowered, and ESBMC's own pointer bounds check on `data + i` follows it, against the borrowed array; writes through `&mut [T]` reach the array (`slice_write_fail`); `&raw const *s` is a raw slice pointer with the same address and length (`raw_pointer_*`) |
| subslice patterns on arrays and slices (`[x, rest @ ..]`, `[_, mid @ .., _]`, by value, by reference and by `&mut`, nested, after other projections), moving boxes out through them | the driver passes `Subslice{from, to}` with the result type's index; an array's subarray `[T; to - from]` is `dereference2t(typecast2t(&a[from]))` to that array type, an lvalue that reads and writes the original elements; a slice's is `constant_struct2t{data + from, len - from - to}` | supported | `subarray_*`, `subslice_pattern_*` | rustc checks a slice's length before the pattern matches, so `len - from - to` cannot wrap; rustc's own bounds assert on a subarray index uses the subarray length and ESBMC's array-bounds check on the cast array agrees (`subarray_bounds_fail`); drop elaboration drops a moved-out subarray through `drop_in_place::<[T; M]>` (`subarray_box_leak_*`) |
| range slicing of slices and arrays (`&s[a..b]`, `&s[a..]`, `&s[..b]`, `&s[..]`, `&s[a..=b]`, `&s[..=b]`, `&mut` forms, `get` with a range), on any element type | core's `SliceIndex` MIR; `intrinsics::offset` (MIR `Offset`) is `add2t` on the element pointer, `aggregate_raw_ptr` builds `constant_struct2t{data, len}`; `slice_index_fail` (no exported MIR) becomes one `code_assert2t` + `code_assume2t` per message, in core's order | supported | `range_slice_*` | core checks the bounds before the offset; the offset itself is not checked against its object (only core reaches it, after its checks) |
| slice and `str` iteration: `iter`, `iter_mut`, `for x in &a`/`&mut a`, `rev`, `nth`, `len`, `count`, `enumerate`, `map`/`sum`/`any`/`all`/`position`/`zip`/`max` over them, `str::bytes`, `str::chars` (UTF-8 decoding) | core's `slice::Iter` MIR: `NonNull` transmutes to and from its pointer are `typecast2t`; `intrinsics::offset` by `usize` or `isize` is `add2t`; `ptr_offset_from_unsigned` is `typecast2t(size_type2(), sub2t(signed_size_type2(), a, b))` after `code_assert2t(same_object2t(a, b))`; blocks that a switch on a monomorphic constant never reaches (`T::IS_ZST`) are not lowered (rustc's `mono_reachable`, as codegen does) | supported | `slice_iter_*`, `str_iter_*`, `enumerate_*` | every element read is a dereference symex checks; the same-object assertion is unreachable from safe code (core's iterator derives both pointers from one slice) |
| iteration over slices of zero-sized types (`iter`, `iter_mut`, `for`, `next_back`, `nth`, `len`, `as_slice`, adaptors, `==`), `Vec::drain` and `extend_from_within` of zero-sized elements | core's `slice::Iter` MIR, which holds the number of elements left in the pointer `end_or_len`: the `usize` transmuted to it is a `typecast2t`, and so is the way back, without the treatment an address gets in a program that casts functions to addresses or offsets a pointer to 0 | supported (#13597) | `slice_iter_unit_*`, `slice_iter_mut_zst_*`, `slice_iter_zst_*`, `unsafe_slice_iter_zst_*`, `vec_drain_{unit,zst,zst_drop}_*`, `vec_extend_from_within_zst_*`, `unsupported_without_provenance`, `unsupported_non_null_without_provenance` | right for every length up to `usize::MAX`. `next_back` and `nth` write the number through a `&mut usize`, which symex does not fold, so loops over them need `--incremental-bmc`. `ptr::without_provenance` called from the crate stays rejected: a read through a pointer without provenance is undefined behaviour, which is not checked. Neither is a read through the number itself, when the crate reads the iterator's fields through a raw pointer |
| `ptr.wrapping_add`, `wrapping_sub`, `wrapping_offset` on thin raw pointers (`intrinsics::arith_offset`) | the intrinsic is `Offset` (`add2t` on the pointer, scaled by the pointee size) by an `isize` | supported (this PR) | `ptr_wrapping_*` | no UB at creation, as in Rust; the scaling by the pointee size is what `ptr_wrapping_scale_fail` pins (an unscaled step reads SUCCESSFUL); a dereference of the result needs `unsafe` (forbidden) or core code, where symex checks it against its object; a wide pointer reaches the intrinsic only through core's cast to `*const u8`, so only thin pointers are lowered |
| `wrapping_*` offsets that reach address 0 (`p.wrapping_sub(p.addr())`), also through a function value | in a program with such an offset, the address of a pointer is the `typecast2t` of the pointer less its `pointer_offset2t`, plus that offset | supported (this PR) | `ptr_wrapping_null_*` | the solver layer asserts that a cast of a pointer into an object is not 0, so the path was infeasible and any later assertion verified. The pointer keeps its object, so the way back can be dereferenced. Offsets made by core's own sorts do not count: the whole address keeps symex's folding there, but a program that sorts and also makes such an offset itself can run out of time (`slice_sort_merge_fail` with one added: 2.5 s before, no verdict in 150 s now). The in-bounds `p.sub(p as usize)` still has the problem, see Open limitations |
| immutable statics: `static S: T` of any supported type without interior mutability (scalars, arrays, tuples, structs, `&str` and references to other statics, nested statics), read directly, indexed, borrowed (`&S`, `&S[i]`, returned as `&'static`), referenced from constants (`const R: &u8 = &S`), address identity (`(&S as *const T).addr()`) | each static is one global symbol `rust::static::<path>` (`static_lifetime`, no DECL) shared by every function; a borrow assigns it the initializer (`eval_static_initializer`, built like a constant's pointee) and takes `address_of2t` of it | supported | `static_table_*`, `static_nested_*`, `static_in_const_*`, `static_addr_*`, `unsupported_static_offset`, `unsupported_static_atomic`, `unsupported_static_atomic_ref` | re-assigning before each borrow is sound only because the memory never changes: rustc marks a static's allocation mutable for `static mut` and for interior mutability (`UnsafeCell`), and such a static is rejected at its first use, also behind another static (`static R: &AtomicU8 = &C`); every borrow shares the address, as the Reference requires (`static_addr_fail`, where per-borrow copies read SUCCESSFUL); a pointer into a static at an offset (`&A[1]`) or of another type is rejected, so the global has one type |
| mutable statics: `static mut` of any supported type, read and written in `unsafe` through the constant address rustc makes for each access (`X += 1`, `X[i] = v`, `&mut X`, `&X`); statics with interior mutability (atomics, `Cell`) and references to them | one global `symbol2tc` per static, declared by each function that uses it; the entry function's first block assigns it the initializer once (`code_assign2tc` built from rustc's initial allocation, as an aggregate constant); a use is `address_of2t` of that global with no assignment; the raw pointer constant is a `pointer_type2t` assigned that address | supported (this PR) | `static_mut_*`, `static_atomic_*`, `static_cell_*`, `unsafe_raw_deref_static_mut_*`, `unsupported_null_pointer_constant` | the initial value is assigned once, not before each borrow, so writes persist across functions (`static_mut_fail`); a pointer held in a user variable (`&raw mut X`) is dereferenced like any raw pointer in the crate (`unsafe_raw_deref_static_mut_*`, see the raw pointer dereference row); a static whose type or initializer is not lowered is not registered and its use is `unsupported Rust constant`; rustc's null and alignment checks before the dereference are kept; threads are rejected, so there are no data races |
| `extern` statics of integer, `bool` and float type (`extern "C" { static X: u32; }`), read or written in `unsafe` | one global per static like a mutable static, assigned a nondet value (`gen_nondet`) in the entry function's first block | supported (this PR) | `extern_static_*`, `unsupported_extern_static_struct` | no definition is visible, so any value is possible (a zero-initialised global would verify `X != 1`: `extern_static_nondet_fail`); every read sees the same value until a write; the declarations of one symbol are one global (`extern_static_redeclared_*`); a static of another type, or whose symbol the crate defines or declares with another type (`unsupported_extern_static_{defined,two_types}`), is `unsupported Rust constant` |
| calls of `extern` functions (`extern "C" { fn f(x: u32) -> u32; }`), also declared `safe`, variadic or with a `link_name`, with a result of integer, float, `bool` or `()` type, and arguments that hold no pointer or are a shared reference to such a value without interior mutability | each argument is copied (`code_assign2t`), each `extern` `static mut` is assigned `gen_nondet`, then the result is | supported (this PR) | `extern_fn_*`, `unsupported_extern_fn_*` | no definition is visible, so a call may return any value and write any `extern` `static mut` (a warning names the function). It is assumed to return, not to call the C symbol `main`, and to do nothing undefined. It may read its arguments, so a dangling reference or one to an uninitialised or invalid value fails. It cannot reach other memory of the crate, as what would let it is rejected: raw and `fn` pointer arguments, also inside a struct, `&mut` ones except as in the next row or behind a reference; an address cast to an integer (`p as usize`) anywhere in the program; an item of the crate with `#[no_mangle]`, `#[export_name]` or `#[link_section]`, or assembly. Pointer, `char`, `!` and aggregate results and ABIs that may unwind are rejected too |
| `&mut T` arguments of `extern` functions, with `T` of integers, floats and `bool`s in structs (also `Cell`), tuples and arrays, of at most 4096 bytes | after all arguments are read, a `T` built of `gen_nondet` fields (`constant_struct2t`, `constant_array2t`) is stored through the reference (`code_assign2t` to a `dereference2t`) | supported (this PR) | `extern_fn_mut_*`, `unsupported_extern_fn_mut_*` | the call may leave any value there, the old one included; the store is of a whole `T`, so padding is uninitialised after it. The function is assumed to write only inside that `T`, not to its neighbours, such as the other elements of an array. The pointee is read first, so a dangling reference or one to uninitialised memory fails. The function is assumed, with a warning, not to keep the reference past the call: Miri accepts a callee that keeps it and writes through it in a later call, which contradicts the lifetime in its declaration, and ESBMC would then miss that write. A `&'static mut`, a lifetime with a `'static` bound, one that another part of the signature names (`PhantomData<&'static &'a ()>` implies that bound, and a `Guard<'a>` argument may hold the reference) and a variadic `&mut` promise no end, so they are rejected; so are `T` with an enum, `char`, `NonZero`, union or pointer, larger ones, and raw pointers |
| pointers to `extern` functions (`let f: unsafe extern "C" fn(u32) -> u32 = next;`, also in a constant, `Option`, struct or array) and calls through them | the `address_of2t` of the symbol of rustc's `ReifyShim` of the function, whose MIR is one direct call, lowered as in the two rows above; a call is a `code_function_call2t` of a `dereference2t` | supported (this PR) | `extern_fn_pointer_*`, `unsupported_extern_fn_pointer_*` | a call through a pointer has the checks, effects and assumptions of a call by name, and a function whose address is taken must be one that could be called; a failed check of an argument is reported at the declaration. Pointers to variadic functions are rejected, as the shim has only the declared parameters; so are the cast of the pointer to a raw pointer or an address, which exposes an address, and passing it to an `extern` function |
| enums (user enums, `Option`, `Result`; unit, tuple and struct variants, explicit and negative discriminants, `#[repr(int)]`), `match`/`if let`/`matches!` on them, `as` casts of fieldless enums, references into variants | `struct_type2t` holding a `discriminant` member of rustc's discriminant type and one payload `struct_type2t` per variant; `constant_struct2t` for a variant literal; `member2t` for `discriminant(e)` and for a downcast `(e as V).f`; MIR `unreachable` lowers to `code_assert2t(false)` + `code_assume2t(false)` | supported | `enum_*` | Rust reads a payload only after matching its discriminant; the layout is the "rustc's offsets" row's; inactive payloads of a literal are zero; the discriminant is never nondet (no `any_` for enums), so the `unreachable` assertion holds in BMC and held under k-induction (`enum_loop_kinduction_pass`) |
| struct, tuple, array and enum constants (`const P: Point`, `const A: [u8; 2]`, `const S: E = E::A`, associated consts), unit-struct values | a fresh local per aggregate, assigned `constant_struct2t`/`constant_array2t` of its fields before the reading statement | supported | `const_*` | rustc evaluates the constant and destructures it (`try_destructure_mir_constant_for_user_output`, which decodes niche-encoded discriminants, `const_niche_fail`); a primitive the type table rejects is checked first, since destructuring one aborts rustc (`unsupported_u128_constant`) |
| `?`, `Option::map` (a closure), enums with 128-bit discriminants | none | rejected | | `unsupported Rust constant` / `generic or associated call` / `call` / `local type` |
| `Result::unwrap`, `Result::expect`, `unwrap_err`, `expect_err`, `Option::expect` | core's MIR for the method; its call to `unwrap_failed`/`expect_failed` (no exported MIR) becomes `code_assert2t(false)` + `code_assume2t(false)` with the message, and the `&dyn Debug` it passes is panic metadata (only inside core bodies) | supported | `result_unwrap_*`, `result_expect_fail`, `result_unwrap_err_fail`, `option_expect_fail`, `box_error_unwrap_*` | the error's `Debug` impl is not run: it only shapes the message, and the path ends in the panic; a non-constant `msg` (`expect`) is reported as `{}`. A `&dyn Debug` elsewhere is an ordinary `dyn` |
| enums with no variants (`enum Empty {}`, `Infallible`) as locals, fields and payloads (`Result<T, Infallible>`, `?` on it, `Option<Empty>`, `ControlFlow`) | `struct_type2t` holding only the `discriminant` member (rustc's discriminant type, `isize` by default); no variant structs, so no aggregate of it can be built | supported | `empty_enum_*`, `empty_enum_return_*` | no value exists: a match on one is MIR `unreachable` (asserted, then assumed), and a payload of this type in a `Result`/`Option` literal is zero-filled and never read; a function returning one never returns, and its call is a call that never returns |
| `String` | none | rejected | | `unsupported Rust local type` |
| `union`s whose fields are integers, `()` or arrays of integers, with no padding (field read and write, construction, reinterpretation between fields) | `union_type2t` with one member per field and `member2t` per access (symex reinterprets the bytes little-endian); a construction is `dst = nondet` followed by an assignment of the written field; a `()` field is read as `()` and written as nothing, since it has no bytes in Rust | supported (this PR) | `union_*`, `unsupported_union_padded` | the bytes a construction does not write are nondet, not zero, so a read of them is not assumed to succeed; unions of other field types, with a size or alignment ESBMC's layout does not reproduce, or with `repr(packed)`/`repr(align)` are rejected |
| `union`s that also have `f32` or `f64` fields (field read and write, construction, `&mut u.f` and raw pointers to a field, `mem::swap`, `mem::replace`, `ptr::write` and `ptr::copy_nonoverlapping` into one) | the field is a `floatbv_type2t` member of the `union_type2t`. In a program with such a union, a float stored to a field or through a pointer is `bitcast2t(if2t(isnan2t(v), nan, bitcast2t(v)))`, `nan` a fresh integer with `code_assume2t` of the NaN pattern | supported (this PR) | `union_float_*`, `union_double_*`, `union_nan_*`, `union_subnormal_pass`, `unsupported_union_float_*` | Rust leaves a NaN's bits open, while Z3 gives every NaN the same ones, so without the fresh bits two NaNs always compared equal through an integer field (`union_nan_pair_fail`). A NaN read as a float and stored again does not keep its bits, so `B { f: a.f }.w == a.w` can fail for a NaN; copying the union keeps them. Rejected in a crate that defines such a union, because they would skip the fresh bits: float array fields, casts to a pointer to a struct, tuple, enum or union that holds a float (a cast to a float or an array of floats is supported), and `write_unaligned`, `swap_with_slice` and `ptr::swap_nonoverlapping` of floats. |
| `union`s with struct, tuple, array of struct and `union` fields of integers, also with padding or in a `ManuallyDrop` | the field is a member of the `union_type2t`, a `struct_type2t` at rustc's offsets. In a crate where such a field has padding, a value written by type (assignment, construction, parameter, result, `Box::new`, `mem::swap`, also of a `MaybeUninit`) leaves its padding without a value, and a union's bytes that are padding in each field: the tracked byte of the `uninit_*` rows below may be one of them (`code_assign2t` of an `if2t`), so a read of it through another field fails | supported (PR #13825) | `union_struct_*`, `union_manually_drop_*`, `uninit_union_padding_*`, `uninit_union_copy_*`, `unsupported_union_struct_*` | without this a read of padding through another field would verify. A write of one field (`u.s.a = 1`) and `ptr::copy_nonoverlapping` keep the padding. Rejected: fields with a float, pointer, enum with fields, zero-sized struct (`PhantomData`) or `repr(packed)` struct inside |
| `union`s with `bool` and `char` fields, alone or inside arrays, tuples, structs and unions of integers | members of the `union_type2t`, a `bool` as its byte in a crate with `unsafe` code. Before each read by name of a place in a union's field, the `rust_opt::valid_value` assertion of the rows on validity (`code_assert2t`) | supported (PR #14760) | `union_bool_*`, `union_char_*`, `union_struct_bool_*`, `union_struct_char_padding_fail`, `union_tuple_char_*` | writing another field is safe and may leave no valid `bool` or `char`, so the read is checked even if no address is taken; without this an invalid value would verify. A copy of the whole union is not checked, as any bytes are valid for it (`union_bool_copy_pass`). |
| `union`s with fields of enums without fields, of `NonZero` and of other integers with a restricted range (`Duration`), alone or inside arrays, tuples, structs and unions | members of the `union_type2t`: an enum is the `struct_type2t` of its `discriminant`, a `NonZero` its nested structs. The `code_assert2t` of the row above before each read by name | supported (PR #14794) | `union_enum_*`, `union_struct_enum_*`, `union_non_zero_*`, `union_duration_*`, `unsupported_union_{enum_data,enum_zero_sized,option_non_zero}` | the assertion names the declared variants, not the range from the least to the greatest, so a value between two of them fails (`union_enum_gap_invalid_fail`). Rejected: enums with a field, `Option<NonZero>` among them, and enums of size zero |
| constants and statics of a `union` type, alone or inside structs, enums and arrays, and `transmute` to or from a `union` or data that holds one, called from the crate | a constant is the construction (`rust_opt::union_aggregate`, as for a local) of the field whose data are the initialised bytes; without one, if all bytes are initialised, a copy of them (`constant_array2t`). That copy and a `transmute` are a `code_assign2t` through a cast pointer (`address_of2t`, `typecast2t`, `dereference2t`) into a local of the other type; the one of the two with the greater alignment is the object. An array of structs goes through `[u8; N]` by value. The `code_assert2t` of the rows on uninitialised memory and validity apply | supported (this PR) | `union_constant_*`, `union_transmute_*`, `unsupported_union_{constant_bool,constant_zero_sized,transmute_float,transmute_padded_array}` | a byte that the constant or the source leaves uninitialised stays so, and is reported when an integer is read from it, in the `transmute` itself if the target has one there. Rejected: constants with uninitialised bytes that match no field of integers, float, `()` or `union` (a `bool` beside a wider field), unions of size zero, a float inside a struct or array on either side, arrays of structs with padding in a `transmute`, and pointers and references. A hand-written cast of a pointer to a union of scalars to one to an array of structs is still a false alarm (`Structure pointer pointed at scalar`), as before. A loop bound read through another field than the constructed one is not folded, so it needs `--incremental-bmc` |
| the bits of a NaN read as an integer through a raw pointer (`(&raw const x).cast::<u32>()`, also into an array, struct or box) or copied out of a float as bytes | symex reads the float as a `bitcast2t`; `z3_convt::mk_from_fp_to_bv` gives a NaN operand a fresh bit pattern constrained to be a NaN | supported (this PR) | `nan_bits_*` | Z3's `fp.to_ieee_bv` gives every NaN the same bits, so two NaNs always compared equal under `--z3` (`nan_bits_{f32,f64,merge,struct,heap,bytes}_fail` read SUCCESSFUL); the Bitwuzla backend already left them open. Reads of one unchanged float agree (`nan_bits_reads_pass`). See Open limitations for copies and for two constant NaNs |
| `&str`: string literals, `const`s and arrays of them, locals, parameters, results and struct fields; `len`, `is_empty`, `as_bytes`, `is_char_boundary` and other core `str` methods whose MIR avoids raw pointers | `str` shares the type-table entry of `[u8]`, so `&str` is the slice `struct_type2t` `{data: pointer_type2t(u8), len: size_type2()}`; a literal's UTF-8 bytes, read from rustc's allocation, are a static `constant_array2t` borrowed and unsized as a `&[u8]` constant is; core's transmute between `&str` and `&[u8]` (`as_bytes`) is an assignment | supported | `str_*` | lengths and indices count bytes, as in Rust (`str_pass`, `str_utf8_fail`); `as_bytes()[i]` keeps rustc's bounds assert (`str_bounds_fail`); safe code gets a `str` only from a literal or from core; for `unsafe` code see the row on `from_utf8_unchecked` |
| `transmute::<&str, &[u8]>` written in the crate | the existing `Op::Use` arm (`&str` and `&[u8]` share the slice struct); `&[u8]` to `&str` and `&mut` forms stay rejected in the crate | supported (this PR) | `transmute_str_bytes_*`, `unsupported_transmute_bytes_str` | `&str` to `&[u8]` is always valid; the reverse needs UTF-8 validity, which is not checked |
| slice and `str` equality (`==`, `!=`, `match` on string literals) on scalar elements (`bool`, integers, `char`, floats) | the driver lowers `PartialEq::eq` on `[T]`/`[T]` (through the trait or core's impl) and on `str`/`str` to one terminator; the C++ side emits, in the caller, `result = equality2t(len)`, then a loop over a fresh `usize` index: `code_ifthenelse2t(or2t(not2t(result), index >= len), goto end)`, `result = equality2t` of `dereference2t(add2t(data, index))` on both sides, `index + 1` | supported | `slice_eq_*`, `str_eq_*` | elements compare with `equality2t`, so floats follow IEEE 754 (`NaN != NaN`, `-0.0 == 0.0`, `slice_eq_float_pass`); the loop stops at the first difference, as core's does, and never reads past either length (`slice_eq_len_pass`); ESBMC's pointer checks on `data + index` apply; a length that is symbolic after symex merges two values (`if c { "h\u{e9}llo" } else { "hello" }`) unwinds without a bound under plain BMC and needs `--incremental-bmc` or `--k-induction` (`str_eq_fail`, `str_eq_symbolic_pass`), as any loop over a symbolic bound |
| slice equality on tuple and struct elements (`PartialEq` per element) | core's `SlicePartialEq` MIR: a loop reading both slices through `Offset` pointers | supported | `slice_eq_tuple_*` | each read is a dereference symex checks |
| array equality (`==`, `!=`, `assert_eq!`/`assert_ne!` on `[T; N]` of integers, `bool` or `char`; between arrays and slices; references to arrays) | core's `SpecArrayEq` MIR; its transmute of `&[U; N]` to `&[T; N]` (the same type) is a copy; the `raw_eq` intrinsic on two `&[T; N]` unsizes each to a `&[T]` temporary (`constant_struct2t{&(*a)[0], N}`) and reuses the slice equality loop; `[T; N] == [U]` goes through core's `as_array` | supported | `array_eq_*`, `array_ne_fail`, `array_slice_eq_*` | `raw_eq` compares bytes, which for integers, `bool` and `char` is value equality; `raw_eq` on any other type is rejected; float arrays never reach it (core compares them as slices, `NaN != NaN`), and were already supported |
| equality of nested arrays (`[[T; M]; N]`) and of arrays of `NonZero`, `Option<NonZero>` and `Ordering`, also behind a derived `PartialEq`, `Option`, `Box`, a reference or a `fn` pointer | the `raw_eq` intrinsic on such an array is `equality::arrays` of `runtime.rs` (`array_eq_model`), a loop that calls `==` of the elements, which for a row is `raw_eq` again; a row of scalars is the slice equality loop of the row above. No irep2 extension | supported (this PR) | `array_eq_nested_*`, `array_ne_nested_fail`, `array_eq_nonzero_*` | core calls `raw_eq` only for elements that are equal exactly when their bytes are (`BytewiseEq`, a private trait). It reads all bytes of both arrays, so the loop does not stop at the first difference: otherwise uninitialised memory after it is missed (`array_eq_nested_uninit_fail`) |
| slice equality on array or slice elements, slice ordering (`<`, `cmp`) | core's own bodies; see the `compare_bytes` and lexicographic comparison rows | supported | `compare_bytes_nested_*`, `slice_lex_cmp_*` | |
| `core::str::count::{do_count_chars, char_count_general_case}` (not inline, so no exported MIR; reached by `str::chars().count()` and `Chars::count`) | `rust_opt::count_chars`: a byte loop over the `&str`/`&[u8]`, each byte read through a checked dereference, counting the bytes that are not UTF-8 continuation bytes | supported (PR vrs/str-count-chars) | `chars_count_pass`, `chars_count_fail`, `chars_count_long_fail`, `chars_count_nondet_pass`, `chars_count_nondet_fail` | the loop is bounded by the slice length, so a symbolic length needs `--incremental-bmc` (the nondet fixtures pin it); the result is exact, not an enclosure; core's word-at-a-time `do_count_chars` (`align_to` and `sum_bytes_in_usize`) is replaced by the same byte loop, which counts the same bytes (`count_chars` and its callees are not otherwise observable) |
| `str` range slicing (`&s[a..b]`, `&s[a..]`, `&s[..b]`, `get` with a range), `str::from_utf8_mut`, `char::encode_utf8`, `str::split`, `split_inclusive`, `matches` and `match_indices` with a `char` pattern, `Chars::nth` | a raw pointer cast between `*mut [u8]` and `*mut str` (core's `from_utf8_unchecked_mut`) keeps the pointer's address and length, as `str` has `[u8]`'s representation; a closure constant lowers each upvar as a closure constant, so one that captures closures (`map_fold`'s, reached by `Chars::advance_by`) has one operand per field | supported (PR vrs/ch22-str-iter-harnesses) | `str_range_*`, `str_from_utf8_mut_pass`, `char_encode_utf8_*`, `str_split_char_*`, `chars_nth_*` | an out-of-range or non-char-boundary slice fails at core's `slice_error_fail`, whose constant-evaluation arm panics with `failed to slice string` (natively the message names the index; the oracle agrees on the verdict and line, not the text, for `str_range_boundary_fail` and `str_range_bounds_fail`); `str` ordering (`<`, `>=`) is a separate row. Loops in core's validation and `memchr` do not terminate without `--incremental-bmc` (the fixtures pin it). `rsplit`, `next_back` of a `char` searcher (`memchr::memrchr`) and `chars().count()` (`do_count_chars`) have no exported MIR and stay rejected |
| `core::slice::memchr::memrchr` (not inline, so no exported MIR; reached by `CharSearcher::next_match_back`: `rfind`, `rsplit`, `rmatches`, `rsplit_once` with a `char` pattern) | `rust_opt::memrchr`: a byte loop from the end of the slice, each byte read through a checked dereference; `dst` is `Some(i)` for the greatest `i` with `text[i] == x`, else `None` | supported (PR vrs/memrchr) | `memrchr_rfind_pass`, `memrchr_rfind_fail`, `memrchr_rfind_nondet_pass`, `memrchr_rfind_nondet_fail` | the loop is bounded by the slice length, so it needs `--incremental-bmc` for a symbolic length (the fixtures pin it); the result is exact, not an enclosure. |
| `str` searches for a `&str` pattern: `find`, `rfind`, `contains`, `split`, `rsplit`, `split_once`, `matches`, `match_indices`, `trim_start_matches`; `contains` with a `char` (esbmc#13466) | MIR built by the driver for `StrSearcher::new` (not inline, so no exported MIR); core's `next_match` and `next_match_back` run on it. An empty pattern gets core's state. Any other gets the Two-Way state with a period of 1 that compares the last byte first (the first byte, backward), so every position is tried. `simd_contains` is `None`, its answer when it does not apply. The private enum `StrSearcherImpl` keeps its payloads side by side, not in a `union_type2t` | supported (this PR) | `github_13466_*`, `str_find_str_*`, `str_split_str_*`, `str_contains_char_*`, `unsupported_str_find_string` | core's critical factorization skips only positions that cannot match, so the matches are the same. A symbolic pattern or text needs `--incremental-bmc`; with it Bitwuzla decides the searches in a text of 3 bytes (`github_14367_search_*`), Z3 few of them. A `&String` pattern is rejected (`<&String as Pattern>::into_searcher` has no exported MIR; pass `as_str()`) |
| closures (captures by shared or mutable reference and by value, none) called directly or through a generic `F: Fn`/`FnMut`/`FnOnce`, closures in generic fns | a closure is a `struct_type2t` of its upvars in rustc's order, built with `constant_struct2t`; its body is a function symbol whose first parameter is `pointer_type2t` to that struct (or the struct, for an `FnOnce` closure); a Fn-trait call passes the argument tuple as `member2t` fields; `FnOnce::call_once` on a `Fn`/`FnMut` closure calls the body on an `address_of2t` of the closure | supported | `closure_*` | captures are rustc's upvar types, so a by-reference capture is a pointer to the captured local (`closure_capture_fail`) and a `move` capture a copy (`closure_move_fail`); the `call_once` shim is only replaced when the closure has no drop glue (see the next row) |
| `FnOnce` calls of a closure of kind `Fn` or `FnMut` that owns values with drop glue: direct, from core (`Option::map_or`), and through `Box<dyn FnOnce>` | the MIR of rustc's `ClosureOnceShim`: a `code_function_call2t` of the body on an `address_of2t` of the closure, then one of the closure's `drop_in_place`. The shim is lowered like a core function, so its lines are those of the call | supported (this PR) | `closure_once_{owned,drop_order,mutate,rc,nested,unsafe}_*`, `closure_once_manually_drop_fail`, `box_dyn_fn_once_shim_glue_*`, `unsupported_closure_once_drop` | the destructors run after the body and before the call returns, and see what an `FnMut` body wrote. rustc picks the kind from the body, so `let g = move \|\| *b; run(g)` needs this and `run(move \|\| *b)`, whose kind is `FnOnce`, did not. A capture whose drop glue is not lowered, such as a `File`, is rejected at the call |
| closure constants that capture a fn item or a closure: `Iterator::max_by_key` and `min_by_key`, which pass core's `compare` function to `max_by` and `min_by` (esbmc#13465) | the closure's `constant_struct2t` with one operand per capture, each zero-sized: a closure constant or the `()` value of a fn item | supported (this PR) | `github_13465_*`, `max_by_key_*` | a capture of any other type is still `unsupported Rust constant` |
| `&dyn Trait`/`&mut dyn Trait` on crate-local traits (generic traits, auto-trait bounds such as `+ Send`, supertrait and default methods, generic impls): unsize coercion and dynamic method calls | a reference to `dyn Trait` is a `struct_type2t` `{data: pointer_type2t(empty_type2t), vtable: u64}`; the unsize coercion builds `constant_struct2t{typecast2t(&x), tag}`, the tag numbering each (dyn type without auto traits, concrete type) coercion; a dyn call calls a dispatcher function that switches on `vtable` over every type coerced to that exact dyn type, `typecast2t`s `data` back to `&T` and calls T's method; any other tag reaches `code_assert2t(false)` | supported | `dyn_*` | the program is closed: every coercion is lowered before the dispatchers are final, and they are rebuilt until no function or coercion is new (at most rustc's recursion limit rounds, which no fixture reaches: rustc rejects the growing case first with E0275); an upcast replaces the tag (`dyn_key_pass`, `dyn_upcast_*`, `dyn_vtable_upcast_*`) |
| `&dyn Sub` to `&dyn Super` upcasts (and `&mut`, chains) on crate-local traits | `dyn_upcast` statement: `constant_struct2t` of the target dyn type built from `member2t` of the source's `data` and an `if2t` chain from the tag of each concrete type in Sub to its tag in Super; the program-closing step adds `(Super, C)` for every `(Sub, C)` coercion, transitively, so Super's dispatchers cover every value an upcast can produce | supported (this PR) | `dyn_upcast_pass`, `dyn_upcast_fail`, `dyn_upcast_mut_fail`, `dyn_upcast_chain_pass` | a tag that is invalid for Sub becomes 0xFFFFFFFF, which no type has (`dyn_vtable_upcast_invalid_fail`); the Box form is the next row |
| `*const dyn Trait`/`*mut dyn Trait` from `*const T` (unsize coercion), `*const dyn Sub` to `*const dyn Super` upcasts, `*const dyn T` as `*mut dyn T`, and calls through `&*p` in `unsafe` | the reference unsize and `dyn_upcast` statements, applied to raw pointers (same `{data, tag}` struct as a reference); a `PtrToPtr` between equal `dyn` pointer types is an assignment | supported (this PR) | `raw_dyn_*`, `unsafe_unsized_as_ref_dyn_*` | a raw `dyn` pointer is read only through `(*p).m()` or `as_ref`/`as_mut` in `unsafe`, whose reborrow is a checked dereference when the method reads `self` (`raw_dyn_dangling_fail`: `accessed expired variable pointer`); the dispatch tag survives the cast (`raw_dyn_dispatch_fail`, `raw_dyn_upcast_fail` read SUCCESSFUL otherwise) |
| `Box<dyn Sub>` to `Box<dyn Super>` upcasts (and dropping `+ Send`/`+ Sync`) on crate-local traits | the box's pointer is upcast as a reference is (`dyn_upcast`) | supported (this PR) | `box_dyn_upcast_*` | the tag is replaced as for a reference; the super trait's dispatchers must cover every type coerced to the sub trait |
| `&dyn Fn`/`&mut dyn FnMut`/`Box<dyn Fn>`/`Box<dyn FnMut>` (with auto-trait bounds) of crate-local closures, fn items and core fns with exported MIR: unsize coercion and calls | the existing dyn representation (`{data, vtable}` tag) and per-trait dispatcher; a virtual `Fn::call`/`FnMut::call_mut` dispatches to the closure body, or for a fn item (rustc's `FnPtrShim`) to the item, passing the argument tuple's fields; alloc's `Fn`/`FnMut` impls for `Box<F>` are lowered from their MIR | supported | `dyn_fn_*`, `dyn_fnmut_*` | a tag no coercion produced reaches `assert(false)`; `dyn FnOnce` is the next row; a coercion whose concrete type is a pointer or box to a dyn value is rejected, since the dispatcher would call itself through core's forwarding impl without bound (`unsupported_dyn_fn_nested`, `unsupported_dyn_fn_boxed_ref`) |
| `dyn Fn`, `dyn FnMut` and `dyn FnOnce` of `fn` pointers (`Box<dyn Fn(u8) -> u8>` or `&dyn Fn(u8) -> u8` from `f as fn(u8) -> u8`, also of references to them, in `Rc` and in tables beside closures and fn items): calls | the dispatcher's case for the pointer type: `typecast2t` of `data` to a pointer to the `fn` pointer, then a `code_function_call2t` on `dereference2t` of what it holds, with the argument tuple untupled (`call_indirect`, as for a direct call through a `fn` pointer) | supported (this PR) | `dyn_fn_pointer_*`, `dyn_fnmut_fn_pointer_*`, `box_dyn_fn_once_fn_pointer_*` | all pointers of one type share a tag, so the value chosen at run time decides the callee (`dyn_fn_pointer_select_fail`). The read through `data` is a checked dereference (`_dangling_fail`, `_uninit_fail`). As for a direct call through a pointer, k-induction has no inductive step |
| `dyn` of auto traits only (`Box<dyn Send>`, `Box<dyn Trait + Send>` to `Box<dyn Send>`, a `Box<dyn Send>` in another) and of core traits other than `fmt::Pointer` and `fmt::Write` (`dyn Iterator`, `dyn Error`, `dyn Index`, `dyn Hasher`, crate-local traits with such a supertrait; `Iterator`, `DoubleEndedIterator` and `ExactSizeIterator` through `Box`): coercion, dynamic calls, drop | the existing dyn `struct_type2t` `{void *data; u64 vtable}` and dispatcher; for `dyn Send` the tag selects only the drop glue | supported (this PR) | `dyn_auto_*`, `dyn_core_trait_*`, `dyn_error_*`, `dyn_iterator_*` | dispatching every tag to one case fails 10 or more of the 16; no other tag exists (`ASSERT 0`) |
| `TypeId::of`, `TypeId` `==` and `!=`; `is`, `downcast_ref`, `downcast_mut` of `dyn Any` and `dyn Error`; `downcast` of `Box`, `Rc` and `Arc` of `dyn Any` and of `Box<dyn Error>` | `struct_type2t` of an `array_type2t` of two 64-bit `unsignedbv_type2t`, where core declares two pointers that are always integers; a constant is rustc's 128-bit type hash, read from the constant's memory; `==` is core's transmute of both sides to `u128` (the byte-level `transmute`) and `equality2t`; `Any::type_id` is a dyn call | supported | `type_id_*`, `dyn_any_*`, `box_dyn_any_*`, `rc_dyn_any_*`, `dyn_error_downcast_*` | two types share a `TypeId` only if their hashes collide, as in compiled code; the hash has no meaning to a program beyond equality, so `Ord` and `Hash` of a `TypeId`, which read it, are rejected (`unsupported_type_id_order`, `unsupported_type_id_hash`), and in a crate with `unsafe` code so is any cast of memory that holds a `TypeId` to another type (`unsupported_type_id_{pointer_cast,transmute,dyn_cast}`) |
| constants and statics that hold a `&dyn Trait` (`const D: &dyn T = &A`, `static TABLE: [&(dyn T + Sync); 2]`, fields, `Option`, upcasts made in a constant) and mutable statics that start as one | rustc's vtable names the concrete type (`vtable_type` in the driver), so the constant borrows a global of that type and `unsize_borrow` makes the `struct_type2t` of address and tag, a `constant_struct2t`, that a coercion at run time makes. No irep2 extension | supported (this PR) | `dyn_constant_*`, `dyn_static_*`, `static_mut_dyn_constant_*`, `static_mut_dyn_unlowered_*`, `unsupported_dyn_constant_*`, `unsupported_static_mut_dyn_mut` | the tag is registered as a coercion's is, so every dispatcher covers the type; a `dyn` of a static with interior mutability refers to that static's global. Rejected: a value that is itself a `dyn` pointer, memory that holds a `TypeId` in a crate with `unsafe` code (its hash could be read), `*const dyn T`, `&mut dyn T`, structs that end in a `dyn` |
| `downcast` of `Box<dyn Error + Send>` and `Box<dyn Error + Send + Sync>` | alloc's own MIR. If the type is another, it transmutes the `Box<dyn Error>` back to the source type: the existing `Op::Cast` of a `dyn` pointer, a `constant_struct2t` of the address (`typecast2t`) and the tag (`member2t`) | supported (this PR) | `box_error_send_downcast_*`, `box_error_send_sync_downcast_*`, `box_error_downcast_drop_*`, `unsupported_box_dyn_transmute` | the tag is kept, which is right only because types that differ in auto traits share their tags (`same_vtable`, the condition of the cast). The same `transmute` in the crate stays rejected |
| `downcast_unchecked` of `Box`, `Rc` and `Arc` of `dyn Any` (also `+ Send`, `+ Send + Sync`), `downcast_unchecked_ref` and `downcast_unchecked_mut` (feature `downcast_unchecked`) | std's own MIR; before the call, a `code_assert2t` that the vtable tag of the `dyn` (`member2t`; of an `Rc` or `Arc`, of the reference to its value) `equality2t` that of `T` (`has_tag`) | supported (this PR) | `downcast_unchecked_*`, `box_downcast_unchecked_*`, `rc_downcast_unchecked_*`, `arc_downcast_unchecked_*`, `unsupported_downcast_unchecked_fn_pointer` | the contract is "The contained value must be of type `T`"; std's `debug_assert!` of it is not in its release build. Without the assertion, a type of the same layout reads SUCCESSFUL. A tag that is only compared with gets no dispatcher case, as the drop glue of a type that owns a `dyn Any` would call itself. As a `fn` pointer it is rejected; `T = TypeId` too |
| `dyn` of `fmt::Pointer` and `fmt::Write` and of std and alloc traits, `size_of_val` and other vtable reads | none | rejected | `unsupported_dyn_core_trait` | `unsupported Rust local type` / `unsize coercion` |
| function pointers: `fn(A) -> R` locals, parameters, results, struct fields and array elements; fn items (crate-local, generic instances, core fns with exported MIR) coerced to `fn`; calls through a `fn` pointer; fn items and `fn` pointers passed as `F: Fn`/`FnMut`/`FnOnce` (rustc's `FnPtrShim`) | a `fn` pointer is `pointer_type2t` to a `code_type2t` with empty parameter names; a fn item is the zero-sized unit scalar; `ReifyFnPointer` is `typecast2t(address_of2t(function symbol))`, typed against the callee's signature; a call through a pointer is `code_function_call2t` on `dereference2t` of it, and symex calls each function in its value set; a Fn-trait call on a fn item calls the item, and on a `fn` pointer calls through it (dereferenced when the receiver is `&fn`), with the argument tuple untupled | supported | `fn_pointer_*`, `fn_item_as_closure_*` | safe Rust has no null or dangling `fn` pointer and no nondet one, so every call has a lowered target; symex disables the k-induction inductive step at a call through a pointer; `#[track_caller]` fns reify to a `ReifyShim` and are rejected; a core fn reached through a pointer reports the line of the coercion, not of the call (natively such a panic reports a core line) |
| `fn` pointer comparisons (`==`, `<`) | none | rejected | `unsupported_fn_pointer_compare` | `unsupported Rust fn pointer comparison`; Rust does not specify whether two pointers to one fn compare equal or whether pointers to distinct fns differ (identical bodies may be merged), so no answer is sound |
| non-capturing closures coerced to `fn` pointers (`let f: fn(u8) -> u8 = |x| x + 1;`) and called through them | a wrapper function with the pointer's signature that takes a reference to a zero-sized local of the closure type and calls the closure body; `FunctionAddress` of the wrapper | supported (this PR) | `closure_fn_pointer_basic_pass`, `closure_fn_pointer_pass`, `closure_fn_pointer_{arg_order,overflow,select}_fail`, `unsupported_closure_fn_pointer_body` | rustc only permits the coercion without captures, so the environment carries no state |
| `fn` pointer constants (`const F: fn(u8) -> u8 = inc;`, an inline `const { .. }` block that selects a fn, fn pointers in constant arrays and structs): a fn item or core fn with exported MIR | `GlobalAlloc::Function` pointer constants lower as `FunctionAddress` of the instance, as a fn item coerced to a `fn` pointer does | supported (this PR) | `fn_pointer_const_*` | the address is the function's own; comparing two fn pointers stays rejected |
| statics and borrowed constants whose value is itself a `fn` pointer, a thin raw pointer or a `NonNull` (`static F: fn(u8) -> u8 = inc;`, `static mut P: *const T = ptr::null();`, `const R: &fn(u8) -> u8 = &(inc as fn(u8) -> u8);`) | the pointer is read from the static's or constant's memory, then lowered as a constant held by value: `typecast2t` of the `address_of2t` of the function, `gen_zero` (null), an integer cast to a pointer, or `address_of2t` of a mutable static's global | supported (#14519) | `static_fn_pointer_*`, `static_mut_fn_pointer_*`, `static_mut_raw_pointer_*`, `static_mut_non_null_*`, `const_ref_{fn,raw}_pointer_*`, `unsupported_static_*` | the pointer is the one at the constant's offset (`const_ref_fn_pointer_offset_fail`). A constant or static `fn` pointer whose Rust signature or ABI differs from the function's (`transmute`) is rejected, also if both lower to the same types (`unsupported_static_fn_pointer_never`, `unsupported_const_fn_pointer_signature`; master lowers the `const` and reads SUCCESSFUL). A wide raw pointer, a pointer to an immutable static and one to a mutable static that the crate defines later are rejected |
| tuple-struct and enum-variant constructors used as `Fn`/`FnMut`/`FnOnce` values (`opt.map(Some)`, `.map(Wrapper)`, `apply(E::B, x)`, `Box<dyn Fn>`) or called through a local (`let f = E::B; f(x)`), of the crate or a library | a call of the constructor's body (see the next row) with the argument tuple untupled | supported (#12215, #14481) | `ctor_fn_value_*`, `ctor_fn_item_call_*` | the variant index is what `ctor_fn_value_variant_fail` pins (variant 0 for every constructor reads SUCCESSFUL) |
| tuple-struct and enum-variant constructors coerced to `fn` pointers (`let f: fn(u8) -> E = E::B`), of the crate, `core`, `alloc` and `std` (`Some`, `Cow::Owned`), also in constants, tables, struct fields and as `Fn` values | rustc's own body of the constructor, one `Aggregate` of its parameters, is lowered as a function (from its const-evaluation MIR for a library type); its address is taken and called like that of any fn item | supported (#14481) | `ctor_fn_pointer_*` | the variant index and the field order come from rustc's body (`ctor_fn_pointer_variant_fail`, `ctor_fn_pointer_order_fail`); arguments are moved, so a value is dropped once (`ctor_fn_pointer_drop_*`). |
| `Box::new` as a function value: `map(Box::new)`, `map_err(Box::new)`, an `F: Fn` argument, a `fn` pointer, a `dyn Fn` | rustc's `FnPtrShim` calls it as a `code_function_call2t`, a `fn` pointer through `address_of2t` of its symbol. The driver builds its body with `BodyBuilder`: one direct call of `Box::new`, which is the `malloc` and `code_assign2t` of the row for `Box<T>` | supported (this PR) | `box_new_fn_value_*` | the body holds the direct call, so the checks of one hold: one object per call (`_alias_fail`), the value dropped once (`_drop_*`), freed with the box (`_freed_fail`, `_leak_fail`), unwritten bytes stay unwritten (`_uninit_fail`). `Box::from` a sized value, called or passed, stays rejected |
| calls into `core` whose MIR rustc exports (generic, `#[inline]` and small functions): integer methods (`wrapping_*`, `checked_*`, `overflowing_*`, `saturating_*`, `pow`, `abs`, `max`, `min`), operator traits on primitives (`a + b` on `T: Add`), `PartialEq::ne` (derived `!=`), derived `Clone` and `Default`, `PartialEq` on arrays and `Option`, `Option`/`Result` methods (`is_some`, `is_ok`, `unwrap`, `unwrap_or`), slice `first`/`last`/`is_empty` | each core `InstanceKind::Item` with exported MIR becomes a function symbol like a crate-local fn, lowered once per crate call that enters core; `AddUnchecked`/`SubUnchecked`/`MulUnchecked` are `code_assert2t(!overflow2t(op))` + the wrapping op; the `saturating_add`/`sub` intrinsics are `if2t(overflow2t(op), bound, op)`; `cold_path`, `likely`, `unlikely` and `is_val_statically_known` (false) are assignments; cleanup blocks lower like MIR `unreachable` (`code_assert2t(false)` + `code_assume2t(false)`) | supported | `core_*`, `derive_ne_*`, `generic_core_trait_*` | core's MIR is built without overflow checks, so its plain `Add` wraps as it does natively, and `#[rustc_inherit_overflow_checks]` bodies (`Add::add`) keep their asserts, as the crate's `-Coverflow-checks=on` does natively; every location in a core body reports the line of the crate's call into core, which is where a `#[track_caller]` panic (`unwrap`, `Add::add`) reports natively (`core_unwrap_line_fail`); a panic in other core code reports a core line natively; only unwinding reaches a cleanup block, and `-Cpanic=abort` never unwinds; `core::option::unwrap_failed` has no MIR and becomes its constant panic; no fixture reaches the unchecked-overflow assertion, since core guards each unchecked op and safe code cannot call one |
| `BinOp::Cmp` (`Ord::cmp`/`partial_cmp` on integers), derived `PartialOrd` and `Ord` on structs and enums, `Ordering` methods (`then`, `reverse`, `is_ge`, ...) | `Ordering` is an enum `struct_type2t`; `Cmp` builds `constant_struct2t{discriminant: if2t(lessthan2t, Less, if2t(equality2t, Equal, Greater)), {}, {}, {}}`, the discriminants read from the type table | supported | `cmp_*`, `derive_ord_pass`, `derive_partial_ord_fail` | the comparison follows the operand type, so `i8` compares signed (`cmp_signed_fail`); the discriminants come from the type table, as for any enum, and the target's variants are checked to be `Less`, `Equal`, `Greater` in that order (a defensive check no fixture reaches); integer operands only: core's `Ord for char` also emits `Cmp`, but `char` is rejected as a local type first |
| `core::hint::black_box` (identity intrinsic) on scalars, aggregates, arrays and `()` | the intrinsic call is a plain assignment of its argument, like `likely`/`unlikely` | supported | `black_box_pass`, `black_box_unit_pass`, `black_box_fail` | no optimisation barrier is modelled: symex has no optimiser to hide values from; the result is exactly the argument |
| `Ord::clamp` | core's MIR inlines the `fmt::Argument` constructors of its formatted `assert!(min <= max)`. They only shape the panic message, so the `ArgumentType` aggregate, the `fmt` fn pointer (and its reify and transmute), the `NonNull<()>` made from `&T` and the `NonNull<u8>` template transmute are panic-metadata, not lowered | supported (this PR) | `ord_clamp_pass`, `ord_clamp_fail`, `ord_clamp_bounds_fail` | the `min > max` assert is lowered (message has each placeholder as `{}`); Kani not run, native oracle agrees |
| std/alloc calls, core functions without exported MIR, other intrinsics | none | rejected | `unsupported_error_display_parse_char`, `unsupported_float_tan` | `unsupported Rust call` / `statement`; a rejection inside core names the crate's call (`in core code called at main.rs:5:...`) |
| `Box<T>` for sized `T` without drop glue: `Box::new`, dereference reads and writes (also through `&Box`/`&mut Box`), moving the value out, boxes as parameters, results and in loops and recursion, drop | `Box<T>` is its struct (`Unique` → `NonNull` → `*const T`); `Box::new(x)` is a call of a bodiless `malloc` with `sizeof2t` of `T` (GOTO conversion's C allocation: one dynamic object of type `T`), `code_assume2t(p != NULL)` and an assignment to `dereference2t(p)`; rustc's dereference transmutes `NonNull<T>` to `*const T`, lowered as `member2t` of its field; dropping the box is `code_free2t` of its pointer; rustc's null and alignment checks before the dereference are lowered as assertions | supported | `box_*` | allocation failure is not modelled: `Box::new` aborts natively and its pointer is assumed non-null; drops free each box exactly once (rustc's drop elaboration), checked by `--memory-leak-check` (`box_leak_pass`, `box_leak_fail`); two boxes are distinct objects (`box_alias_fail`); dynamic objects are aligned, so the alignment assertions hold |
| `==`, `!=`, `<`, `<=`, `>`, `>=`, `cmp` and `partial_cmp` of `Box<T>`, also for slices and `dyn`, in derives and in `sort` | alloc's own MIR, which calls `T`'s method on `&**self` and `&**other` | supported (this PR) | `box_eq_*`, `box_order_*`, `unsupported_box_hash` | contents are compared, not addresses, and always by `T`'s own method: a NaN differs from itself in the same box (`box_eq_nan_fail`), a user `ne` that is not `!eq` is called (`box_eq_user_pass`). `Hash` of `Box<T>` is rejected |
| `Box<dyn Trait>` on crate-local traits: `Box<T>` to `Box<dyn Trait>` coercion (also in generic code), dynamic calls through the box (`&`/`&mut` receivers, supertrait and default methods, generic impls), `&*b`, boxes as parameters, results, in `match` arms and loops, drop, also by the drop glue of an `Option` or struct holding the box (`box_dyn_nested_*`) | the raw `*const dyn Trait` a box holds is the existing dyn `struct_type2t` `{void *data; u64 vtable}`; the coercion projects both boxes to that pointer and assigns `constant_struct2t`(`typecast2t` of the `*const T`, the tag), as `&dyn` coercions do; calls reuse the dyn dispatcher; a drop runs the concrete type's drop glue (next row), then `code_free2t` of `data` | supported | `box_dyn_*` | a dispatch that ignored the tag fails `box_dyn_dispatch_fail`, a missing free fails `box_dyn_leak_pass` under `--memory-leak-check` |
| drop of a `dyn` value: `Box<dyn Trait>` of a type with a `Drop` impl or fields that need dropping (boxes, `String`, `Vec`, other `Box<dyn>`), after an upcast, held by structs, `Option`s and arrays, reassigned, passed to `mem::drop`; `Box<dyn Fn*>` of closures that own such values | the drop is a `code_function_call2t` of rustc's `drop_in_place::<Box<dyn Trait>>` shim, which calls `drop_in_place::<dyn Trait>`, then `code_free2t` of `data`. The body of `drop_in_place::<dyn Trait>` is built like a dyn call: a switch on the tag, each case calling the drop glue of its concrete type on `typecast2t` of `data`, or a `code_goto2t` for a type without glue | supported (this PR) | `box_dyn_drop_*`, `box_dyn_fn_once_glue_call_pass`, `box_dyn_fn_once_shim_glue_*` | a tag no coercion produced asserts false; skipping the glue, running another type's glue and skipping the free each fail fixtures (mutation). A closure of kind `Fn` or `FnMut` with drop glue called as `FnOnce` goes through rustc's shim and is rejected (`unsupported Rust dyn call`). The dispatcher covers every type coerced to the trait, also through `&dyn`: a type that is only borrowed as `&dyn Trait` and whose glue is not lowered (`Vec<Box<u8>>`) now rejects a program that drops a `Box<dyn Trait>`, even if that type is never dropped |
| `From` for `Box<dyn Error>` and `Box<dyn Error + Send + Sync>`, from an error type (`?`, `into`), a `String`, a `Cow<str>` and a `&str` | alloc's own MIR (`Box::new`, then the `dyn` coercion). rustc exports none for `String`, `Cow<str>` and `&str` into `Box<dyn Error>`, so the driver builds alloc's bodies with `BodyBuilder` | supported (#13502) | `box_error_from_*` | formatting a `dyn Error` has a row of its own |
| enums with a field of an associated type (`Item(I::Item)`) | `struct_type2t` of a discriminant and the payloads, as other enums; the field's type is normalised first | supported (this PR) | `enum_associated_type_*`, `btree_set_union_*` | rejected before, which also rejected `BTreeSet::union` |
| `Cow` of `str`, slices, sized types and types of the crate with their own `ToOwned`: deref, `to_mut`, `into_owned`, `clone`, comparisons, `+`, `+=`, `Default`, conversions from and to `String`, `Vec`, slices and references, `collect` into `Cow<[T]>`, formatting, drop | the enum above, with alloc's own MIR. rustc exports none for `+=` and `String::from(cow)`, so `cow` in `runtime.rs` repeats alloc's bodies | supported (this PR) | `cow_*`, `box_error_from_cow_*`, `hash_map_cow_key_*`, `unsupported_string_from_utf8_lossy`, `unsupported_hash_map_cow_clone`, `unsupported_hash_set_cow_borrow` | `to_mut` clones only borrowed contents (`cow_to_mut_*`), an owned one is freed once (`cow_leak_*`), and `print!` runs the `Debug` impl of the owned type (`cow_print_effect_fail`). In a `HashMap` or `HashSet`, a `Cow` of a type with its own `ToOwned` is rejected, as the model does not call it or `Borrow` when std does. `String::from_utf8_lossy` is rejected: rustc exports no MIR for it or for `Utf8Chunks`. Copying text of symbolic length, as after a branch between two texts, needs `--incremental-bmc` |
| `Box<dyn>` of `core::fmt` traits | none | rejected | `unsupported_dyn_core_trait` | `unsupported Rust local type` |
| slice sorting: `sort`, `sort_by`, `sort_by_key`, `sort_unstable`, `sort_unstable_by`, `sort_unstable_by_key` on arrays, slices and `Vec`, of any lowered sized element, also with drop glue | alloc's and core's own MIR (insertion sort up to 20 elements, then driftsort or ipnsort). The copies in `core::slice::sort` are the checked copy of `ptr::copy` in the crate. `panic_on_ord_violation` (no exported MIR) is `Op::Panic` with its message; `drift::sqrt_approx` (no exported MIR) is its closed form over `bitor2t`, `shl2t`, `lshr2t`, `add2t` and the `ctlz` lowering | supported | `slice_sort_*`, `vec_sort_*`, `unsupported_sort_long_tuple` | a stable sort of more than 20 elements that are not scalars fails with `stable sort of more than 20 non-scalar elements is not modelled`: driftsort's scratch space is a byte buffer, where symex rejects a struct access at a symbolic offset. Unsorted input needs `--incremental-bmc` (the insertion loop ends on a pointer comparison symex does not fold). Sorting more than 20 elements that are not one ascending or descending run gives a proof in few cases: on `u8` violations are found but correct programs time out, and on wider scalars there is no verdict |
| `sort_by_cached_key` on arrays, slices and `Vec`, of any lowered sized element and key, also with drop glue | alloc's own MIR: a `Vec` of `(key, u32 or usize index)` from the slice's iterator, core's `sort_unstable` of it, and one `ptr::swap` per element | supported (this PR) | `slice_sort_by_cached_key_*`, `vec_sort_by_cached_key_*` | the limits of `sort_unstable` above hold for the `Vec` of keys: unsorted input needs `--incremental-bmc`, and 21 elements, ascending or descending, run out of memory at 3 GB without a verdict. Three symbolic `u8` keys take 101 s with Bitwuzla and more than 120 s with Z3 |
| other `Vec` methods, `vec![x; n]` whose `Clone` is not lowered, drops whose glue reaches std code that is not lowered | none | rejected | | rejected before any drop |
| drops of values with drop glue: `Option<Box<T>>`, `Box<Box<T>>`, tuples, structs, enums and arrays holding boxes, user `Drop` impls (also through generic code and `mem::drop`), drops on reassignment and of partly moved values | a `Drop` terminator on a type with drop glue is a `code_function_call2t` of rustc's `drop_in_place::<T>` shim (`InstanceKind::DropGlue`, lowered from `instance_mir` like any instance) on a fresh `*mut T` built with `address_of2t`; inside it, `<Box<T> as Drop>::drop` is `code_free2t` of the box's pointer after the shim has dropped the contents, and an array's glue unsizes `*mut [T; N]` to `*mut [T]` (the existing `{data, len}` struct) and loops over it | supported | `drop_glue_leak_*`, `drop_impl_*`, `drop_order_fail` | the shims come from rustc's drop elaboration, so drop order (locals in reverse, fields in declaration order), drop flags and enum variants follow rustc (`drop_order_fail`); every box is freed exactly once (`drop_glue_leak_pass` under `--memory-leak-check`, `drop_glue_leak_fail`); a destructor's assertions are checked (`drop_impl_fail`); a shim is core code, lowered once per crate drop site and reporting that line, while a crate `Drop::drop` reports its own lines |
| single-threaded atomics: `AtomicBool`, `AtomicU8`-`AtomicU64`, `AtomicI8`-`AtomicI64`, `AtomicUsize`, `AtomicIsize` locals and references to them: `new`, `into_inner`, `get_mut`, `load`, `store`, `swap`, `fetch_add`/`sub`/`and`/`or`/`xor`/`nand`/`max`/`min`, `compare_exchange`, `compare_exchange_weak`, `fence`; `AtomicPtr` `load`/`store`/`swap` | core's MIR down to its `atomic_*` intrinsics, each a `dereference2t` read into the result then a store: `add2t`/`sub2t` (wrapping), `bitand2t`/`bitor2t`/`bitxor2t`, `bitnot2t` of the and, an `if2t` of `>`/`<` for max/min and of `old == expected` for compare-exchange, whose weak form also ands a nondet `bool`; `Atomic::new` writes the innermost field of `UnsafeCell<AlignN<T>>` | supported | `atomic_*` | with threads rejected every ordering behaves as `SeqCst` and fences do nothing; invalid orderings panic as core does (`atomic_load_order_fail`); a weak compare-exchange may fail spuriously, as Rust allows (`atomic_cas_weak_fail`) |
| `AtomicPtr` compare-exchange and arithmetic, threads | none | rejected | `unsupported_atomic_ptr_cas` | `unsupported Rust atomic operation`: comparing pointers needs their addresses; std calls are rejected elsewhere |
| literal panics inside core bodies that inline `Arguments::from_str` (atomics' ordering panics, `to_digit`), `intrinsics::assume` (derived `PartialEq` on `Result`) | the template pointer is followed back to its `&str` constant for the message; the length word is panic metadata; `assume` is a `code_assert2t` ("assumption of intrinsics::assume violated") then a `code_assume2t` | supported | `atomic_load_order_fail`, `char_to_digit_*`, `atomic_bool_pass` | a false `assume` is undefined behaviour, so it is checked rather than assumed |
| `assert_eq!`, `assert_ne!` without a message | `code_assert2t` + `code_assume2t` on `core::panicking::assert_failed`, message ``assertion `left == right` failed`` | supported | `assert_eq_*`, `assert_ne_fail`, `unsupported_panic_metadata_use` | the `AssertKind` and `Option<fmt::Arguments>` locals only feed the message: they are not declared, and any use other than `AssertKind::{Eq,Ne}`/`None` and moves between them is rejected |
| constant references (`&5`, `&[1, 2, 3]`, `const T: &[u8]`, `const R: &u8 = &A[1]`, `&Some(3)`, nested `&&T`, references inside struct and tuple constants, zero-sized pointees) | the pointee, read from rustc's allocation for the constant, is built into a static local (`static_lifetime`, no DECL) and borrowed with `address_of2t`; a `&[T]` borrows it as `[T; len]` and unsizes to the `{data, len}` struct | supported | `const_ref_*`, `const_slice_fail`, `ref_constant_*`, `assert_eq_pass` | the holder is static so a returned `&'static` stays valid (`const_ref_return_fail`); a pointer's offset into the allocation is honoured (`const_ref_offset_fail`, where Kani 0.68.0 reads the wrong element); references to immutable statics are lowered the same way (`static_in_const_*`); `dyn` is rejected |
| formatted panics: `panic!` with a literal or format arguments, `assert!(c, "...")`, `assert_eq!`/`assert_ne!` with a message, `unreachable!("...")` | `fmt::Arguments`, `fmt::rt::Argument`, arrays and references of them and `Option<fmt::Arguments>` are panic metadata, never declared; calls to their constructors (`Argument::new_display`, ..., `Arguments::new`, `Arguments::from_str`) are a `code_goto2t` to the call's target; `panic_fmt` and `assert_failed` with `Some(arguments)` lower to `code_assert2t(false)` + `code_assume2t(false)` whose message is the template rustc encodes for `Arguments::new` (read from its constant), each placeholder printed as `{}` | supported | `panic_format_*`, `panic_literal_fail`, `assert_eq_message_*`, `unsupported_format_print`, `unsupported_panic_metadata_use` | the format arguments are ordinary MIR evaluated before the call, so a panic among them comes first (`panic_format_argument_fail`); the `Display`/`Debug` impls are never lowered: natively they run only once the panic has begun, so a side effect of theirs that would stop the panic (`process::exit`, a loop) is over-approximated as the failure; a metadata local used by anything else is rejected, so `println!`, `format!` and other `fmt::Arguments` consumers stay rejected (`unsupported_format_print`); core bodies whose exported MIR inlines the `Argument` constructors are supported when the formatted message is a panic (`Ord::clamp`); an undecodable template is rejected (`unsupported Rust panic message`) |
| `for` loops and `next()` over integer and `char` ranges (`a..b`, `a..=b`, `.rev()`, `Iterator::sum`); core bodies that test `ub_checks()` preconditions (`assert_unsafe_precondition!`) | core's `Range`/`RangeInclusive` MIR; `Operand::RuntimeChecks` becomes the `bool` constant the session gives it (UB and overflow checks on, contract checks off, as `rustc` decides for a debug build); a failed precondition's `panic_nounwind_fmt` is a `code_assert2t` + `code_assume2t` with core's message; `Adt` aggregates with a user type annotation (`RangeInclusive::new`) | supported | `range_*` | a violated precondition is reported, as in a debug build; safe code cannot reach one, so `range_ub_checks` pins the claims in the GOTO program. Plain BMC does not terminate on a range loop with a nondet bound (`--incremental-bmc` or `--k-induction`) |
| `step_by` over integer ranges (`(a..b).step_by(n)` in a `for` loop or through `next`) | core's `StepBy` MIR; the `NonZero` it builds from the step is the `nonzero_new` statement sequence | supported (PR vrs/core-int-log-panic) | `range_step_by_*` | verified with `--incremental-bmc`, as the loop bound is symbolic; other adaptors over `NonZero` are untested |
| `NonZero::new` on integers (`Option<NonZero<T>>` from a transmute of `T`) | a statement sequence: the `NonZero` wrapper structs built from the value, `Some` and `None` aggregates, `value != 0`, and a select between them | supported (PR vrs/core-int-log-panic) | `nonzero_new_*` | the transmute is the only way core builds the option from a value; any other transmute into `Option<NonZero<_>>` is rejected |
| transmute of a `NonZero<T>` to `Option<NonZero<T>>` (reached through core's `NonZero::to_le`, `from_le`) | `Some` aggregate of the value; the niche makes the result never `None` | supported (PR vrs/nonzero-transmute-option) | `nonzero_endian_pass`, `nonzero_endian_fail` | core inlines `new_unchecked` into `NonZero::to_le`/`from_le`, leaving this transmute; any other transmute into `Option<NonZero<_>>` is rejected |
| transmute of a thin raw pointer to `Option<NonZero<usize>>` (core's `NonNull::addr`, reached through `with_addr` and `map_addr`) | `typecast2t` to `usize` of the pointer, then the `NonZero::new` lowering: `None` when the address is zero, `Some` otherwise | supported (PR vrs/nonzero-new-ptr-transmute) | `nonzero_ptr_addr_*`, `nonzero_ptr_with_addr_*` | every bit pattern is a valid `Option<NonZero<usize>>`, so no validity assert; the result carries the address only, as `ptr as usize` does. Native oracle agrees on all four; Kani 0.68.0 agrees except on `nonzero_ptr_with_addr_pass` (FAILED at `p.with_addr(a).addr() == a` for an address `a` outside `p`'s object: CBMC's object-and-offset pointer model, while `with_addr` is defined to set the address exactly) |
| `ctlz` and `ctlz_nonzero` intrinsics (`leading_zeros`, `ilog2`, `checked_ilog2`) on 8- to 128-bit integers, signed ones as their bit pattern | a nested select on `x >= 2^i` giving a `u32`; `ctlz_nonzero` first asserts `x != 0` (`ctlz_nonzero or cttz_nonzero of zero`) | supported (PR vrs/core-int-log-panic) | `leading_zeros_*`, `ilog_pass`, `ilog2_bound_fail` | the select chain is exact (`w - 1 - i` for the highest set bit `i`, `w` for zero); `cttz` has its own row below |
| `bswap`, `bitreverse`, `rotate_left` and `rotate_right` intrinsics (`swap_bytes`, `reverse_bits`, `to_be`/`from_be`/`to_le`/`from_le`, `rotate_left`, `rotate_right`) on 8- to 128-bit integers, signed ones as their bit pattern | `bswap` and `bitreverse`: the OR of each byte or bit moved to its mirrored position; rotations: `(x << (n mod w)) \| (x >> ((w - n) mod w))` with the existing masked shift, so a rotation by 0 or a multiple of `w` is the identity | supported (PR #12208) | `bit_ops_*` | pinned by constants at each width (`bit_ops_const_pass`) and by nondet identities (`bit_ops_pass`); a wrong direction or position reads SUCCESSFUL in `bit_ops_rotate_fail`, `bit_ops_rotate_right_fail`, `bit_ops_bswap_fail`, `bit_ops_bitreverse_fail` and, for `count_ones`, `bit_ops_ctpop_fail` (`ctpop` itself is lowered by `Vec`'s PR); `cttz` has its own row |
| unstable `NonZero` APIs `nonzero_bitwise` (`swap_bytes`, `reverse_bits`, `count_ones`, `rotate_*`, `to_be`, `from_be`, ...) and `nonzero_ops` (`unchecked_add`, `unchecked_mul`) | both names are in `-Zallow-features=`; core's bodies lower as for any other call | supported (PR #12208) | `nonzero_bitwise_*`, `nonzero_ops_pass`, `unsupported_unstable_feature` | a feature the driver does not list is rejected by rustc (`unsupported_unstable_feature` pins `core_intrinsics`) |
| `NonZero::from_mut` and `NonZero::from_mut_unchecked` (`nonzero_from_mut`) | core's bodies: `&mut T` cast to `&mut Option<NonZero<T>>`, whose tag is the niche in the integer, then `as_mut`; `from_mut_unchecked` asserts its precondition in the `None` arm | supported (PR vrs/nonzero-from-mut) | `nonzero_from_mut_*` | a zero written later through a raw pointer is reported at the next read of the `NonZero` (`read of an invalid value`), in a crate with `unsafe` code |
| zeroed allocations of any length: `alloc_zeroed`, `vec![0; n]`, `Box::new_zeroed_slice(n)` | `malloc`, then `__ESBMC_memset` of 0 over the size given to `malloc`, which symex assigns at once if it is symbolic; its fallback is the byte loop used before | supported (PR vrs/ch28-flt2dec) | `alloc_zeroed_symbolic_length_*`, `vec_zeroed_symbolic_length_*`, `box_new_zeroed_slice_symbolic_length_*`, `flt2dec_exp_str_*` | with `--no-simplify` or a second thread the loop is unwound. `vec![x; n]` of an `x` that is not 0 still loops |
| a `realloc` of any length: `Vec::reserve`, `push`, `reserve_exact` and `shrink_to_fit` of a `Vec` whose length is not a constant, `std::alloc::realloc` | the same `sideeffect2t` of kind `realloc`; symex copies the bytes of the old object with one `array_lambda2t`, where it copied the first 128 | supported (PR vrs/realloc-any-length) | `vec_reserve_any_length_*`, `unsafe_realloc_any_length_*` | Bitwuzla, Z3 and cvc5 without `--array-flattener`; otherwise 128 bytes, as before. |
| copies of any length after a growth, or between pointers with several targets: `insert`, `append` and `extend_from_slice` of `Vec`, `push_back` and `push_front` of `VecDeque`, `ptr::copy_nonoverlapping` | the same `memcpy` call; symex assigns each destination under its guard, and its byte comes from the source that the pointer refers to (#14390) | supported (PR vrs/copy-several-targets) | `vec_extend_symbolic_length_*`, `unsafe_copy_several_targets_*` | byte arrays only; Bitwuzla, Z3 and cvc5 without `--array-flattener`, otherwise a loop over the bytes. A copy through a pointer whose target the value set does not name fails the bounds check |
| `unchecked_add`, `unchecked_sub`, `unchecked_mul` and `unchecked_neg` called from `unsafe` in the crate | core's body asserts its `assert_unsafe_precondition!` (`<int>::unchecked_<op> cannot overflow`), then applies the unchecked operation | supported (PR #12208; `unchecked_neg` PR vrs/ch11-numeric-harnesses) | `unsafe_unchecked_*`, `nonzero_ops_pass` | extends the `unsafe` admission above by these four names of `core`; core's `unchecked_neg` is `unchecked_sub(0, x)` behind its own precondition check, so `unsafe_unchecked_neg_fail` (`i64::MIN`) reads FAILED at that check |
| `widening_mul`, `carrying_mul` and `carrying_mul_add` on `u8`-`u64` (`-Zallow-features` gains `widening_mul`, the unstable gate of the first two) | the `carrying_mul_add` intrinsic has a fallback body in core (`CarryingMulAdd`), plain Rust that widens to twice the width, multiplies, adds and splits; the driver lowers a call to it as a call to that body (`Instance::new_raw`) instead of rejecting the intrinsic | supported (PR vrs/ch11-numeric-harnesses) | `widening_mul_{pass,fail}`, `carrying_mul_{pass,fail}` | the two pass fixtures pin exact results (`u64::MAX.widening_mul(u64::MAX) == (1, u64::MAX - 1)`) and a symbolic `u8`/`u16` product against `u16`/`u32` arithmetic; the `_fail` fixtures read SUCCESSFUL if the pair were wrong or nondet. `u128` and `i128` need a 256-bit intermediate and are not measured; the signed forms are unstable and not measured |
| `carrying_add` and `borrowing_sub` on unsigned integers (esbmc#14130) | both join their carries with the `disjoint_bitor` intrinsic, lowered as a call of its fallback body in core, as for `carrying_mul_add` above: `code_assert2t` and `code_assume2t` of `!(a && b)`, then `or2t` | supported (this PR) | `carrying_add_*`, `borrowing_sub_*` | the assertion is core's own `assume`, so a call with common bits would be reported, not pruned; only core can make one, as the intrinsic and `unchecked_disjoint_bitor` are unstable. Rejected by rustc: the signed forms, which are unstable |
| `ilog2`, `ilog10` and `checked_ilog*` on integers; core's `panic_for_nonpositive_argument` | the panic is `Op::Panic` with core's message (rustc exports no MIR for the function) | supported (PR vrs/core-int-log-panic) | `ilog_pass`, `ilog10_zero_panic_fail`, `ilog2_negative_panic_fail`  | `u128` and `i128` take the same path (`ilog128_pass`) |
| `print!`, `println!`, `eprint!`, `eprintln!` with arguments of scalar, `&str` or reference-to-those type | `std::io::_print`/`_eprint` is a goto after the argument expressions run; output is not modelled | supported | `print_macros_*` | for other types see the row on what `format!` takes; `_print`'s panic on a failed stdout write is not modelled |
| `unsafe` blocks in the crate: calls to `NonZero::new_unchecked` and `hint::assert_unchecked`; transmutes of a pointer to `usize`, to `char` and of a type to itself | the crate is no longer compiled with `--forbid=unsafe_code`; core's `assert_unsafe_precondition!` for both calls is the panic that reports a violated condition | supported (#12184) | `unsafe_assert_unchecked_*`, `unsafe_new_unchecked_*` | only these calls lower; any other unsafe call and another transmute are rejected (`unsupported_unsafe_*`) rather than lowered without their checks; raw pointer dereferences are lowered with their checks (row below); the native oracle accepts the abort of a failed precondition check as a panic |
| closures written inside an `unsafe` block or an `unsafe fn`; `fn` pointers to an `unsafe fn` | the closure body gets the checks and rejections of the `unsafe` code around it (`user_unsafe` also looks at the enclosing blocks and function); a pointer to a function of the crate is lowered as before, one to a library `unsafe fn` is rejected | supported (this PR) | `unsafe_closure_*`, `unsafe_fn_pointer_*`, `unsupported_unsafe_closure_*`, `unsupported_unsafe_fn_pointer_*` | before this, `unsafe { (\|\| slice::from_raw_parts(p, 3))() }` on two elements read SUCCESSFUL, and so did a call of `Box::from_raw` on a stack address through a `fn` pointer or a `const` one; the checks are made at a call by name, so a call through a pointer would have none |
| `unsafe` calls to `char::from_u32_unchecked` and `Layout::from_size_align_unchecked` in the crate | core's body, whose `assert_unsafe_precondition!` reports an invalid `char` or an invalid size and alignment | supported (this PR) | `unsafe_char_from_u32_unchecked_*`, `unsafe_layout_unchecked_*` | the crate may call both; a `char` above `0x10FFFF` or a surrogate, an alignment that is not a power of two and a size whose round-up exceeds `isize::MAX` each fail core's precondition (`_fail` fixtures); the `Alignment` field of the `Layout` is a transmute lowered by core's body. The native oracle agrees (the `char` panic is reported inside core, not at the call site); Kani 0.68.0 reports the four `_fail` fixtures SUCCESSFUL because it does not check core's precondition |
| `Vec<T>` of sized elements without drop glue: `new`, `with_capacity`, `push` (with growth), `pop`, `len`, `is_empty`, indexing, `&Vec` as `&[T]`, drop | alloc's own MIR for `Vec`, `RawVec`, `RawVecInner` and `Global` (struct, pointer, `Option`, `Layout` IREP2 as for other core code). Only the allocator edges are native: `__rust_alloc`/`__rust_realloc`/`__rust_dealloc` become `malloc`, `realloc` and `free` (allocation assumed to succeed, as for `Box::new`), `alloc::raw_vec::handle_error` is the `capacity overflow` panic, `NonNull::dangling` and `Layout::dangling_ptr` point at a static (ESBMC has no integer-to-pointer cast): of the pointee type when it is zero-sized, else an empty array, so any access of a non-zero-sized pointee is out of bounds (#12313), `ctpop` is a sum of bit tests, an `Alignment` is its enum discriminant (`field 0` of the enum), `UsizeNoHighBit` constants are one-field structs | supported (this PR) | `vec_push_pass`, `vec_two_pass`, `vec_nondet_pass`, `vec_grow_pass`, `vec_pop_pass`, `vec_empty_slice_pass`, `vec_index_fail`, `vec_value_fail`, `vec_len_fail`, `vec_pop_empty_fail`, `unsupported_vec_macro` | `write_bytes`, `copy_nonoverlapping` and zeroed allocation fail when reached (no memset/memcpy model is linked); allocation failure is not modelled; the empty `Vec`'s pointer is a distinct static, not a numeric alignment; failing verdicts with two or more pushes took 30 s to over 250 s under Z3 (the fixtures keep their failing cases to one push) |
| reads and writes through a pointer of `()` and of zero-sized tuples, arrays and structs that hold a `()` (`*p`, `*p = ()`, `(*p).0`, `ptr::read`, `ptr::write`, `Vec<()>::push`, `pop` and indexing) | a write assigns a local instead of `*p`; a read is the zero-sized constant of the type; through a reference or a box, first `code_assert2t` that the pointer is not null (`non_null`) | supported (#12758) | `vec_unit_*`, `unsafe_unit_*` | the dereference checks fail at addresses where a size-zero access is valid (`core::ptr`, "Safety"): dangling, past the end and, for `read` and `write`, null. Only an inhabited pointee of size 0 is exempt (one of alignment above 1 has its alignment asserted, see the row on zero-sized types): `(u8, ())` keeps its checks (`unsafe_unit_field_ptr_end_fail`), and a borrow of a null `*mut ()` still fails (`unsafe_unit_ref_null_fail`), as does an access through a null reference (`unsafe_unit_null_*`). `vec![(); n]`, `vec![(), ()]`, `VecDeque<()>` and `<*mut ()>::as_ref` are still rejected. Copies: next row |
| layout of `()` and fn items, alone or inside arrays, tuples, structs, enums, boxes and packed structs (esbmc#12622) | a `struct_type2t` without members, as `struct Z;` has: size 0, as in Rust, so the types that hold one get rustc's offsets and size | supported (this PR) | `github_12622_*`, `unit_field_*`, `unit_array_*`, `fn_item_field_*`, `packed_unit_*`, `ptr_eq_unit_field_*`, `write_bytes_zero_sized_*` | `()` was a byte, so a read past the end of an object that held one could pass its bounds check; casts of raw pointers to such objects and byte offsets on them were rejected and are now lowered. A type that holds a `!` is still not laid out as in rustc. Iterators over elements without size: the rows on iteration over slices of zero-sized types and on `Vec::into_iter` |
| copies of elements of size 0 and alignment 1 (`()`, tuples, arrays and structs of them): `ptr::copy`, `ptr::copy_nonoverlapping` and their method forms in the crate's `unsafe` code, `Vec<()>::append`, `insert`, `remove` and `swap_remove` | as other copies, with `constant_int2t` 0 for the count | supported (#12914) | `vec_unit_append_*`, `vec_unit_shift_*`, `unsafe_unit_copy_*` | a copy of size zero is valid at every address, but symex checks the pointer of each element copied. `(u8, ())` has a byte and keeps its checks (`unsafe_unit_copy_end_fail`); an element of larger alignment keeps its count, as Rust requires aligned pointers even for size zero (`unsafe_unit_copy_misaligned_fail`) |
| `Vec<T>` of sized elements with drop glue (`Box`, `Box<dyn Trait>`, `String`, `Vec`, `Rc`, user `Drop`, also zero-sized): `push`, `pop`, `vec![a, b]`, `vec![x; n]` of boxes, indexing, `truncate`, `clear`, `into_iter` (partly consumed), drop | alloc's own MIR; its `ptr::drop_in_place` of `*mut [T]` is a `code_function_call2t` of rustc's `drop_in_place::<[T]>` shim, which reads the length with `member2t` and calls the element's glue on `address_of2t`(`index2t`) in a loop | supported (PR #12806) | `vec_drop_*`, `vec_box_*`, `vec_rc_*`, `vec_nested_*`, `vec_string_pass`, `vec_macro_box_pass`, `vec_into_iter_box_pass`, `unsupported_unsafe_drop_in_place_slice*` | elements drop in index order, each once, before the buffer is freed (`vec_drop_order_fail`, `vec_drop_second_fail`, `vec_drop_leak_fail`); a length symex cannot fold needs `--incremental-bmc`; `remove`, `swap_remove` and `insert`: the `slice::swap` row; `VecDeque` of such elements has a row of its own |
| `Vec::into_iter` and `for x in vec` for sized, non-zero-sized elements: `IntoIter::next`, `len`, `size_hint`, drop of the iterator | alloc's own MIR for `vec::IntoIter` and its `DropGuard` (pointer reads and `NonNull` arithmetic, as for `Vec`). `into_iter`'s transmute of the buffer's `NonNull<u8>` to `NonNull<T>` is a `typecast2t` of the pointer inside; core's `assert_eq!` in `ExactSizeIterator::len` passes `AssertKind::Eq` and `None` as constants, which become the `left == right` `code_assert2t` message; core's `drop_in_place` of a pointee with no drop glue is a goto | supported (this PR) | `vec_into_iter_*`, `unsupported_vec_into_iter_*` | zero-sized elements: next row; elements with drop glue: previous row (`collect` and `extend`: the row on `Vec` from iterators); a loop over two or more elements does not finish in 100 s under Z3 (see the increment note) |
| `Vec::into_iter` and `for x in vec` for zero-sized elements: `next`, `next_back`, `nth`, `len`, `collect` of a `map`, drop of the iterator | alloc's own MIR, which counts the elements by the distance between two pointers. The transmute of one, a `NonNull<T>`, to `usize` is the address of the pointer inside, as for a raw pointer | supported (#13556) | `vec_into_iter_unit_*`, `vec_into_iter_zst_*`, `unsafe_vec_into_iter_zst_len_*` | the count is a 64-bit difference, right for every length up to `usize::MAX`. symex does not fold it, so loops, and the drop of elements with drop glue, need `--incremental-bmc`. The transmute in the crate stays rejected |
| loops over a `Vec`, `VecDeque` or `BinaryHeap` by reference: `for x in &v`, `for x in &mut v` (not a heap), `&Vec` as `impl IntoIterator`; `&String` as the pattern of `starts_with`, `ends_with` and `strip_prefix`; a verdict from plain BMC for these, `v.iter()`, `v.iter_mut()` and `for x in v` when the buffer comes from `vec![..]` | alloc's own MIR for `IntoIterator` of `&Vec`, `&mut Vec`, `&VecDeque`, `&mut VecDeque` and `&BinaryHeap` (`member2t` of the pointer and length, then core's slice iterator); `c:@__ESBMC_rounding_mode`, the operand every `typecast2t` names, is a global assigned 0 at entry, so symex propagates a buffer address behind several pointer casts and the loop's exit test folds | supported (PR #12877) | `vec_for_*`, `vecdeque_for_*`, `binary_heap_for_ref_*`, `str_string_pattern_*`, `vec_drain_full_pass` | the mode is Rust's only one (to nearest, ties to even); `break` out of a loop that consumes a `Vec` of elements with drop glue, a `Vec` of `Vec`s and a symbolic length still need `--incremental-bmc` |
| `Vec` from iterators: `collect::<Vec<_>>()` and `extend` of ranges, slice iterators, `from_fn` and their adapters; `collect` of a `vec::IntoIter` (reused allocation, partly consumed) and of its adapters (`map`, `filter`, `enumerate`, `skip`, `take`: in place when the element types have the same alignment, shrinking the buffer when needed); `extract_if` of integer elements | alloc's own MIR for `spec_from_iter`, `in_place_collect` and `extract_if`; their `ptr::copy` and `copy_nonoverlapping` of integers are one `memmove` or `memcpy` as in core (`core_integer_copy`) | supported (this PR) | `vec_collect_*`, `vec_extend_map_*`, `vec_extract_if_*`, `vec_into_iter_collect_pass`, `unsupported_vec_extract_if_struct` | a copy of non-integer elements (`extract_if` or a partly consumed `collect` of structs or `char`) and elements with drop glue are rejected. A loop over a `vec::IntoIter` does not terminate under plain BMC (see the increment note), so those fixtures use `--incremental-bmc`. `Vec<()>` is supported (`vec_unit_collect_*`) |
| `Vec::spare_capacity_mut`, `Vec::extend_from_within`, `Vec::retain`, `retain_mut`, `dedup`, `dedup_by`, `dedup_by_key` | alloc's own MIR. A slice raw-pointer aggregate accepts a data pointer of any thin pointee, retyped by `typecast2t` (rustc's GVN drops the cast to `*mut MaybeUninit<T>`). The `copy_nonoverlapping` of `spec_extend_from_within`, `retain_mut` and `dedup_by` is the checked copy of `append_elements`: non-overlap asserted, bounds and validity from symex | supported (this PR) | `vec_spare_capacity_*`, `vec_extend_from_within_*`, `vec_retain_*`, `vec_dedup_*` | `retain` and `dedup` loops, and `extend_from_within` of a nondeterministic range, need `--incremental-bmc`. Elements with drop glue are dropped once each since #12806 (`vec_retain_drop_*`) |
| `Vec::remove`, `Vec::swap_remove` on integer elements | alloc's MIR; `ptr::copy` of integers inside `try_remove`/`swap_remove` is one memmove (`core_integer_copy`); the bounds `assert_failed` helpers (no exported MIR) are `Op::Panic` with their message, placeholders as `{}` | supported (this PR) | `vec_remove_*`, `vec_swap_remove_*` | other elements: the `slice::swap` row |
| `Vec::split_off` of sized elements, `String::split_off` | alloc's MIR; the copy of the tail is the checked copy of the `slice::swap` row (`memcpy` for integers), the bounds helper is `Op::Panic` with its message, placeholders as `{}` | supported (#13383) | `vec_split_off_*`, `string_split_off_*` | the tail gets its own buffer (`vec_split_off_separate_pass`) and each element is dropped once (`vec_split_off_drop_*`); a symbolic index needs `--incremental-bmc` |
| `Vec::drain` of sized elements, `BinaryHeap::drain`: `next`, `next_back`, `len`, `as_slice`, iterator adaptors, `collect`, `extend`, drop, leak | alloc's own MIR for the module `alloc::vec::drain`; the guard's move of the tail is `Op::CopyOverlapping`, the lowering of `ptr::copy` (`memmove` for integers, otherwise a loop in the direction the overlap needs) | supported (#13419) | `vec_drain_*`, `binary_heap_drain_*` | undrained elements are dropped once, before the tail moves (`vec_drain_drop_*`, `vec_drain_box_pass`); a leaked `Drain` leaves the vector at `start` elements (`vec_drain_forget_pass`, `vec_drain_leak_fail`). Zero-sized elements: the row on iteration over slices of zero-sized types. `String::drain` has its own row. An adaptor that takes the `Drain` by value and drops elements with drop glue (`for_each(drop)`, `last()` of boxes) needs `--incremental-bmc` |
| `String::drain`: `next`, `next_back`, `last`, `as_str`, `size_hint`, iterator adaptors, `collect`, drop, leak | MIR for alloc's `drop`, `size_hint` and `as_str` built by the driver (`BodyBuilder`, shared with `String::clone`), since rustc exports none; the drop calls `Vec::drain`, whose guard moves the tail | supported (#13432) | `string_drain_*`, `unsupported_string_drain_as_ref` | the drop's two bounds tests are kept, though safe code cannot make them false (no fixture takes those edges); a leaked iterator leaves the string whole (`string_drain_forget_*`). `AsRef` of the iterator is rejected. A string of symbolic length needs `--incremental-bmc` (`string_drain_push_*`) |
| `Vec::splice` of sized elements, `String::retain`, `String::replace_range` (through `Vec::splice`) | alloc's own MIR, now for the module `alloc::vec::splice` too; the move of the tail is `Op::CopyOverlapping`, as for `Vec::drain`. rustc exports no MIR for the `drop` of the guard that sets the length in `retain`: the driver builds it (`string_retain_guard_body`) | supported (#13686) | `vec_splice_*`, `string_retain_*`, `string_replace_range_*` | the guard's `debug_assert!` is left out, as in the distributed alloc; `Vec::set_len`'s check of the capacity is made. A string whose length or range depends on nondeterministic input needs `--incremental-bmc` and often gets no verdict |
| `Vec::insert` on integer elements | alloc's MIR; the `ptr::copy` inside `insert_mut` is one memmove (`core_integer_copy`), as for `Vec::remove` | supported (this PR) | `vec_insert_*`, `vec_remove_wide_*` | an `insert` after a `remove` with a symbolic index needs `--incremental-bmc` (see the increment note) |
| `slice::swap`, `Vec::insert`, `remove` and `swap_remove` of sized elements that are not integers (tuples, structs, enums, `Option`, `Box`, `String`, user `Drop`) | core's and alloc's MIR; the copies inside `ptr::swap`, `insert_mut`, `try_remove` and `swap_remove` are the checked copy of `ptr::copy` in the crate: non-overlap asserted for `copy_nonoverlapping`, then one `code_assign2t` per element between two `dereference2t`, backward when the destination lies above the source | supported (esbmc#13054) | `slice_swap_*`, `vec_remove_struct_*`, `vec_remove_tuple_oob_fail`, `vec_insert_option_*`, `vec_swap_remove_enum_*`, `vec_shift_*` | `insert` and `remove` at a symbolic index need `--incremental-bmc`; at an arbitrary length they read UNKNOWN |
| `String::insert`, `insert_str`, `remove`, `remove_matches` | alloc's MIR; the byte copies inside are one `memmove` or `memcpy` (`core_integer_copy`), as for `Vec::insert`; the crate may enable `string_remove_matches` | supported (this PR) | `string_insert_*`, `string_remove_*` | `insert_str` and `remove_matches` need `--incremental-bmc`; a string built by `push` of nondeterministic chars gives no verdict in 60 s |
| `String::clone` and `clone_from`, and the clones that call them (`Vec<String>`, `Box<String>`, `Option<String>`, derived `Clone`, `vec![s; n]`, `cloned`, `String::clone` as a function value); `Vec::clone_from`; `ToOwned::to_owned` and `clone_into` of slices and of any `Clone` type | rustc exports no MIR for the two `String` methods, so the driver builds the body alloc gives them, the same method of the only field `vec`: `address_of2t` of the `member2t` of each parameter's `dereference2t`, then a `code_function_call2t` whose result is the `member2t` `vec` of the returned `String`. The others are alloc's own MIR | supported (this PR) | `string_clone_*`, `vec_clone_from_*`, `to_owned_*`, `unsupported_str_clone_into` | a clone of a string whose length symex does not fold to a constant (after `remove` or `push` of a nondeterministic `char`, or read back from a `Vec`) needs `--incremental-bmc`; `Vec<String>::clone_from` gives no SUCCESSFUL or FAILED verdict; `<str as ToOwned>::clone_into` is rejected |
| `vec![a, b, c]` and `vec![]` of sized elements without drop glue; `vec![x; n]` of integers, `bool` and `char` | `vec![a, b]` is `Box::new_uninit` (`box_new_uninit`'s `*mut u8` becomes the box pointer, `typecast2t`), a write of the array through the pointer to `MaybeUninit<[T; N]>`, `Box::assume_init` (the box pointer retyped), the `Box<[T; N]>` to `Box<[T]>` unsize (`constant_struct2t{&a[0], N}` as for a reference) and `into_vec`. `MaybeUninit<T>` is a `struct_type2t` holding only `value`, so its size is `T`'s; field 1 maps to member 0 and the `uninit` field is rejected. `vec![x; n]` is alloc's `from_elem`: `u8`/`i8` and zero elements use `write_bytes` and zeroed allocation, each a `malloc` and a loop assigning through `dereference2t(add2t(p, i))` (`fill`); other elements use `extend_with` | supported (this PR) | `vec_macro_*`, `box_slice_*`, `unsupported_vec_macro_*` | `Box<[T]>` exists only from an array coercion and its drop frees the slice's data pointer (`box_slice_leak_pass`: freeing the slice struct made Z3 abort). `write_bytes` of a non-integer element and core's `copy_nonoverlapping` are still `unmodelled`: reaching one is a failed assertion. A failing property after `extend_with` (`vec![5u32; 2]`, `Vec::resize`) takes Z3 over 20 s (the same with `assert!(false)`); the passing direction takes 1-11 s |
| a pointer accessed through a pointer to a one-field struct (`(&raw const p as *const W).read()`, `(&raw mut p as *mut W).write(..)` with `#[repr(transparent)] struct W(*mut T)`, also nested) | `dereference2t` of the struct type; `reinterpret_scalar` (`dereference.cpp`) resolves it to a `constant_struct2t` of the pointer itself, for reads and as an assignment target | supported (#12794) | `unsafe_ptr_newtype_*` | before this a read crashed both solvers and a write lost the pointee, so an out-of-bounds read or a failing assertion after it read SUCCESSFUL. The native oracle and Kani 0.68.0 agree on four of the five fixtures; `write_oob_fail` is undefined behaviour that does not panic natively, and Kani fails the same line as `pointer outside object bounds`. An element of a pointer array at a symbolic index, accessed the same way, is still a false alarm (#12810) |
| `unsafe` raw pointer dereference in the crate: reads, writes and field projections through thin `*const T` and `*mut T` obtained from `&raw`, casts and references | `dereference2t` as for a reference, behind rustc's `null pointer dereference` and `misaligned pointer dereference` asserts (the crate is compiled with debug assertions) and ESBMC's validity, bounds and alignment checks; when the crate has any `unsafe` code, `StorageLive` is `code_decl2t` and `StorageDead` is `code_dead2t` for every local, so a pointer to a local whose scope ended fails `accessed expired variable pointer` | supported (#12202) | `unsafe_raw_deref_*` | before this, `StorageDead` was dropped, which is sound only while no pointer can outlive its local; `unsafe_raw_deref_dangling_fail` read SUCCESSFUL without it. Native Rust panics only for the null and misaligned cases; Miri (not the panic oracle) confirms the dangling and out-of-bounds fixtures as UB. No null pointer can be formed (`ptr::null` and integer-to-pointer casts are rejected), so the null assert is unreachable here. Pointer arithmetic, `ptr::read`/`write`/`copy`, uninitialised reads, provenance and the other unsafe calls stay rejected |
| a reference taken through a raw pointer (`&*p`, `&mut *p`, `&(*p).f`) when the crate has `unsafe` code, and `NonNull::as_ref`/`as_mut` | the place is read through its own `dereference2t` before the borrow, so symex checks null, dangling, out-of-bounds and misaligned pointers at the borrow (Rust reference, "Behavior considered undefined": a dangling or misaligned reference is an invalid value) | supported (#12288) | `unsafe_ref_*` | before this, `&*p` of a dangling `p` read SUCCESSFUL (#12288). Zero-sized and unsized pointees are not checked (`NonNull<[T]>::as_ref` stays rejected). A reference to a field of a struct with fields of different alignments is checked against the padded layout (`struct_padding_*`). Miri confirms the `_fail` fixtures as UB; natively only `unsafe_ref_align_fail` panics |
| `unsafe` `offset_from` on thin pointers (`offset`, `add` and `sub` are in the row above) | `add2t` on the pointer (as `arith_offset`) behind core's own `precondition_check` of the address calculation; `offset_from` is `sub2t` between the pointers behind a `same_object2t` assertion, for different pointers a `code_expression2t` reading the byte before each (as for `offset`), and an assertion that `modulus2t` of the `pointer_offset2t` difference by the element size is 0, as an `isize` | supported | `ptr_offset_*`, `unsafe_offset_from_*`, `unsafe_nonnull_offset_from_partial_fail`, `unsupported_ptr_byte_add` | the divisor of `offset_from` is too large for a struct that holds a `()` (esbmc#12622); in-bounds-of-allocation of the result is checked only when it is dereferenced, as for `wrapping_add` |
| `offset_from`, `offset_from_unsigned` and differences of addresses after a `wrapping_add`, `wrapping_sub` or `wrapping_offset` by a constant whose byte offset exceeds the address space | as in the rows of these methods; the simplifier rewrites `add2t` of a pointer and such a constant to the equivalent signed step (`wrap_pointer_step`) | supported (#13253) | `github_13253_*`, Ch3 `offset_from_wrap_*` | before this a step of `(1 << 62) + 1` elements of `u32`, which is one element, gave the distance `(1 << 62) + 1`: a false proof and a false alarm. Nondeterministic counts were already right |
| `unsafe` in-bounds pointer arithmetic and `ptr::read`/`ptr::write` in the crate: `add`, `sub`, `offset` on thin raw pointers, `ptr::read`, `ptr::write` (also `<*const T>::read`, `<*mut T>::write`) | `intrinsics::offset` is `add2t` on the pointer (scaled by the pointee size), preceded by `if count != 0` and, for the start and the result, a `code_expression2t` reading the byte before the pointer (the byte itself at offset 0), so symex's bounds, expired-object and null checks assert that both lie in one allocation or one past its end; a zero-sized pointee is the identity; `read`/`write` are core's bodies with their `is_aligned_and_not_null` precondition, ending in a dereference | supported (this PR) | `unsafe_ptr_*` | the Rust contract of `add`/`sub`/`offset` (a nonzero offset keeps start and result in bounds of one allocation, or one past) is checked for every caller, core's bodies included; `wrapping_*` stays unchecked. A pointer into a field is bounded by its whole object, not the field, as for every dereference. Initialisation is not checked and the value read is not validity-checked beyond what the type's lowering does. Native Rust panics only for the misaligned read; Miri confirms every `_fail` fixture as UB and `unsafe_ptr_arith_pass` as clean. `copy`, `copy_nonoverlapping`, `get_unchecked`, `read_unaligned`, `offset_from` and the other unsafe calls not listed in their own rows stay rejected (`unsupported_unsafe_*`) |
| `align_offset` on thin raw pointers and `NonNull` (core's body); the `exact_div`, `unchecked_div`, `unchecked_rem` intrinsics, `BinOp::ShlUnchecked`/`ShrUnchecked`, and `unchecked_shl`/`unchecked_shr` called from the crate's `unsafe` code | division, remainder and shift of the operands (`div2t`, `modulus2t`, `shl2t`, `lshr2t`) after an assert of the documented condition: a nonzero divisor, no signed `MIN / -1`, a zero remainder for `exact_div`, a shift amount below the width | supported (PR vrs/ptr-align-offset) | `unsafe_align_offset_*`, `unsafe_unchecked_sh*` | `unsafe_align_offset_stride6_pass` reads FAILED if `unchecked_rem` is lowered as a division and `unsafe_align_offset_u8_pass` if `exact_div` is lowered as a remainder; `unsafe_unchecked_shift_pass` reads FAILED if the shifts are swapped; the intrinsics' own assertions are not reachable from user code (core's precondition check comes first) and are not pinned by a fixture; a nondeterministic alignment does not terminate (esbmc#12380) |
| `f32::to_int_unchecked`, `f64::to_int_unchecked` and the `float_to_int_unchecked` intrinsic (integer targets of at most 64 bits; 128-bit targets: next row), called from the crate's `unsafe` code | `rust_opt::float_to_int_unchecked`: the saturating float-to-int cast of the operand, preceded by `code_assert2t` and `code_assume2t` of `x < 2^w && x > MIN - 1` (unsigned: `2^w`, `-1`; signed: `2^(w-1)`; `MIN - 1` is `MIN` closed, `x >= MIN`, when the float cannot hold it exactly) | supported (PR vrs/float-to-int-unchecked) | `unsafe_float_to_int_*`, `unsupported_float_to_int_unchecked_u128` | the ordered comparisons are false for NaN and the infinities, so one condition rejects all three undefined cases (the Rust reference lists them; so does the intrinsic's documentation: not NaN, not infinite, truncation representable); `unsafe_float_to_int_wide_{low,high}_fail` pin the bounds at the widest types (-2^63 - 2048 and 2^32), `symbolic_*_pass` pin that every float truncating into range is accepted (a closed or off-by-one bound reads FAILED), `_fail` fixtures read SUCCESSFUL with the assertion dropped; 128-bit targets are in the next row |
| `as` casts between `f32`/`f64` and `i128`/`u128`, and `f32::to_int_unchecked`, `f64::to_int_unchecked` and the `float_to_int_unchecked` intrinsic to a 128-bit target | the cast and the `float_fits` precondition already used for narrower integers, at 128 bits: int to float is a round-to-nearest-even `typecast2t` (`u128::MAX as f32` is infinity), float to int is the `if2t` saturation (NaN 0, `<= MIN` MIN, `>= 2^w` MAX, else a truncating `typecast2t`), `to_int_unchecked` asserts then assumes `x < 2^w && x > MIN - 1` | supported (PR vrs/float-128bit-cast) | `float_i128_cast_pass`, `float_i128_cast_fail`, `float_i128_saturate_fail`, `float_u128_round_fail`, `float_u128_inf_fail`, `float_i128_roundtrip_*_pass`, `float_i128_sign_pass`, `float_f64_to_i128_pass`, `float_f32_to_u128_pass`, `unsafe_float_to_int_u128_pass`, `unsafe_float_to_int_symbolic_{u128,i128}_pass`, `unsafe_float_to_int_{u128_high,u128_negative,u128_nan,u128_inf,i128_low,i128_high}_fail` | the frontend rejected both before (`unsupported_float_u128`, `unsupported_float_to_int_unchecked_u128`, removed); 2^128 is not an `f32` (the constant is `+INFINITY`: every finite `f32` is below it, and `x >= +INFINITY` saturates only an infinity, as Rust does); `float_u128_round_fail` (2^53 + 3 rounds to 2^53 + 4) and `float_i128_cast_pass` read wrong with round-toward-zero; the saturation and `float_fits` bounds read wrong with an off-by-one (`float_i128_saturate_fail`, `unsafe_float_to_int_u128_pass`, `unsafe_float_to_int_symbolic_u128_pass`); symbolic 128-bit conversions cost Z3 up to 18 s, so the symbolic fixtures hold one property each |
| `<[T]>::get_unchecked`, `get_unchecked_mut` called from the crate's `unsafe` code, with a `usize` or range index | core's body, whose `assert_unsafe_precondition!` asserts the index is within the slice; the access is a dereference symex checks | supported (PR vrs/unsafe-get-unchecked) | `unsafe_get_unchecked_*` | the index (or range) precondition is core's own, asserted for every caller; `get_unchecked_mut_oob_fail` and `_range_fail` pin it. Native Rust panics at the precondition (debug assertions); Kani 0.68.0 also reports FAILED on each `_fail` fixture but at its own check (verdict agrees, message differs). Only slices and arrays; `Vec`, `str` and `get_unchecked` on other receivers are untested |
| `<[T]>::split_at_unchecked`, `split_at_mut_unchecked`, `as_chunks_unchecked`, `as_chunks_unchecked_mut` called from the crate's `unsafe` code | core's bodies, whose `assert_unsafe_precondition!` asserts the index is within the slice, or `N != 0` and an exact split into chunks | supported (PR vrs/slice-unchecked-split-chunks) | `unsafe_split_at_*`, `unsafe_as_chunks_*` | the preconditions are core's own, asserted for every caller; each `_fail` fixture pins one. Slices of `u8` only; native Rust panics at each precondition (oracle agrees); Kani not run. `get_disjoint_unchecked_mut` stays rejected: core's body does not check disjointness |
| `<[T]>::align_to`, `align_to_mut` between integer types, called from the crate's `unsafe` code | core's bodies: `align_offset` on the data pointer, `split_at_unchecked`, and `from_raw_parts` of the middle, each with its `assert_unsafe_precondition!` | supported (PR vrs/unsafe-align-to) | `unsafe_align_to_*`, `align_to_loop_*`, `align_offset_*`, `unsupported_align_to_bool` | admitted only when every type argument is an integer (any bit pattern valid, no padding); other types stay rejected, as the transmute validity of the middle is not modelled |
| `<[T]>::get_disjoint_unchecked_mut` with `usize` indices, called from the crate's `unsafe` code | core's body (each index in bounds through `get_unchecked_mut`'s `assert_unsafe_precondition!`), plus an assertion before the call that the indices are pairwise distinct (`distinct_indices`) | supported (PR vrs/unsafe-get-disjoint-unchecked-mut) | `unsafe_get_disjoint_unchecked_mut_*`, `unsupported_get_disjoint_unchecked_mut_range` | core's body does not check disjointness; two `&mut` to one element are undefined behaviour (Miri reports a retag failure on a duplicate index). Range and `RangeInclusive` indices stay rejected: their overlap rule is not asserted. Native Rust does not panic on a duplicate index, so the oracle cannot replay `_dup_fail`; Miri confirms it |
| `<[T]>::get_disjoint_unchecked_mut` with `Range<usize>` or `RangeInclusive<usize>` indices, called from the crate's `unsafe` code | core's body (`is_in_bounds` through `get_unchecked_mut`'s precondition), plus an assertion before the call that no two ranges overlap, by core's own rule (`GetDisjointMutIndex::is_overlapping`): `a.start < b.end && b.start < a.end`, with `<=` for `RangeInclusive` | supported (PR vrs/get-disjoint-range-indices) | `unsafe_get_disjoint_range_*`, `unsafe_get_disjoint_inclusive_*` | replaces the `unsupported_get_disjoint_unchecked_mut_range` rejection. An empty range strictly inside another counts as overlapping (core's rule); Miri does not flag that case (a zero-length retag), the other `_fail` fixtures it flags as undefined behaviour. Kani agrees on the pass fixtures and does not model the aliasing (reads SUCCESSFUL on the overlap fixtures). `core::range::Range` and slices of other index types stay rejected |
| `ptr::copy_nonoverlapping` called from the crate's `unsafe` code | lowered at the call site (core's wrapper is not called): an assert that the ranges do not overlap (`same_object2t`, `pointer_offset2t`), then a loop copying each element through its own `dereference2t` | supported | `unsafe_copy_nonoverlapping_*` | symex checks every element read and write for null, dangling, out of bounds and misalignment; a count symex cannot bound is handled by esbmc#12414's memset call. core's own `CopyNonOverlapping` statements (a `Vec` growing with another alignment) are still `copy_nonoverlapping is not modelled`: lowering them left a path only the solver can rule out and `vec_grow_pass` timed out (110 s, Z3). The element stride is ESBMC's `type_byte_size` of the padded struct (`struct_padding_*`); a null pointer cannot be built (`ptr::null` is an unsupported constant); `ptr::copy` is still rejected |
| `ptr::copy` (memmove: the ranges may overlap) called from the crate's `unsafe` code | lowered at the call site like `copy_nonoverlapping` without the non-overlap assert: an `if same_object(src, dst) && offset(dst) > offset(src)` jump to a backward element loop, else a forward one; each element is a `dereference2t` | supported (this PR) | `unsafe_copy_*` | symex checks every element read and write for null, dangling, out of bounds and misalignment; a symbolic count needs `--unwind` for pointees other than integers. `unsafe_copy_forward_result_fail` and `unsafe_copy_backward_result_fail` pin the direction: a copy that is always forward reads SUCCESSFUL on the first, FAILED on `unsafe_copy_pass`. core's own `ptr::copy` calls (`Vec::insert`, `remove`) are not lowered; `<*const T>::copy_to` and `copy_from` are lowered in the same way (next row). Element stride is `type_byte_size` of the padded struct (`struct_padding_*`) |
| `copy_to`, `copy_from`, `copy_to_nonoverlapping` and `copy_from_nonoverlapping` on a raw pointer or a `NonNull` of a sized pointee, called from the crate's `unsafe` code | the same call-site lowering as `ptr::copy` (`copy_to`, `copy_from`) and `ptr::copy_nonoverlapping`, taking the receiver's raw pointer (a `NonNull`'s `pointer` field) as the source (`copy_to`) or the destination (`copy_from`); core's wrapper is not called | supported (this PR) | `unsafe_nonnull_copy_*` (7), Ch6 `copy_to_*`, `copy_from_*` | checks as for `ptr::copy`. Other core `unsafe` methods stay rejected by name. A symbolic count over one buffer does not finish within 100 s (`ptr::copy` shows the same); the Ch6 harnesses use concrete counts |
| `ptr::copy` and `ptr::copy_nonoverlapping` of integer pointees (8 to 128 bits) | after the non-overlap assert (`copy_nonoverlapping`) and a dereference of the first and the last element of both ranges when `count != 0`, one call to `__ESBMC_memmove` (`copy`) or `__ESBMC_memcpy` (`copy_nonoverlapping`) with `count * size_of::<T>()` bytes; the fallback `__memmove_impl`/`__memcpy_impl` is the byte loop (as `__ESBMC_memset` has) | supported (this PR) | `unsafe_copy_symbolic_*`, `unsafe_copy_nonoverlapping_symbolic_*` | a count symex cannot bound no longer needs unwinding (`unsafe_copy_symbolic_pass`: 64-byte buffers, no verdict in 60 s before, 0.2 s after). The element reads catch null, dangling, out-of-bounds and misaligned ranges; symex's memcpy claims bounds as well. A symbolic source or destination offset still costs the solver (the Ch2 `copy_*` crates, which use symbolic offsets into two buffers, still run out of memory), and a destination that may point into two objects falls back to the byte loop. Pointees that are not integers (structs, pointers) keep the element loop; floats: next row |
| `ptr::copy` and `ptr::copy_nonoverlapping` of `f32` and `f64`, in the crate and where alloc and core copy elements of any type (`Rc`, `Arc`, `Box` and `Vec` from a slice) | the row above: the same checks and the same call. `__ESBMC_rust_copied_float_size` is assigned the size of the float before the call, and 0 before a copy of integers; with it the fallbacks `__memcpy_impl` and `__memmove_impl` copy whole floats (`code_assign2t` through a `dereference2t` of a `floatbv_type2t`), else bytes. No irep2 extension | supported (PR vrs/float-copies-any-length) | `unsafe_copy_float_*`, `unsafe_copy_f32_fallback_*`, `unsafe_copy_f64_fallback_*`, `copy_integers_after_floats_*`, `box_from_slice_float_symbolic_length_*`, `rc_from_slice_float_symbolic_length_*` | a float array cannot hold the bytes of a partly copied NaN (#8711), so a fallback by bytes fails `unsafe_copy_f*_fallback_pass`. A copy to one of two objects or to a part of an `f64` needed fixes in symex (`github_14633_*`, `github_14634_*`). `to_bits` of a copied NaN is any NaN's bits, as for any read of one. Z3 needs 151 s for `rc_from_slice_float_symbolic_length_pass` and more than 300 s for its `_fail` twin, which is pinned to Bitwuzla |
| zero-sized struct fields (`[T; 0]`, `struct Z;`) | placed at rustc's offset, with a padding member before them and ahead of the sized field that shares the offset | supported (#13179) | `struct_zero_sized_field_offset_*` | before this the field followed the one before it without padding, so its address could be misaligned and differ from Rust's |
| `ptr::read`, `ptr::write`, their method and `NonNull` forms, and `ptr::swap`, of a zero-sized type (`[u32; 0]`, `struct Z;`, `()`) | the pointer is not dereferenced: a read is the type's zero-sized constant, a write assigns a local and a swap does nothing. Before it, `code_assert2t` of `((usize)p & (align - 1)) == 0` for each pointer and, for a `NonNull` or a `swap`, that it is not null | supported (#13280, #13281) | `unsafe_zst_*`, `unsafe_unit_swap_pass` | "Safety" of the three: "even if `T` has size `0`, the pointer must be properly aligned". `read` and `write` accept a null pointer for such a `T`; `swap` names no such exception, so null is an error there, though Miri and Kani accept it (`unsafe_zst_swap_null_fail`). Dangling, end and freed pointers are valid. `typed_swap_nonoverlapping` (`mem::swap`) takes references, so it has no such check |
| alignment of both pointers of `ptr::copy`, `ptr::copy_nonoverlapping` and their method forms (`copy_to`, `copy_from`) called from the crate's `unsafe` code or lowered in place in core, whatever the count | before the copy, for the source and the destination, `code_assert2t` of `((usize)p & (align - 1)) == 0` (`typecast2t`, `bitand2t`), `align` being rustc's `align_of::<T>()`; none for an alignment of 1. A `CopyNonOverlapping` statement in core or alloc follows core's own `precondition_check`, which has this condition | supported (#13179) | `unsafe_copy_zero_count_*`, `unsafe_copy_nonoverlapping_zero_count_dst_align_fail`, `unsafe_copy_symbolic_zero_count_align_fail`, `unsafe_copy_repr_align_fail` | "Safety" of both functions: "even if the effectively copied size is 0, the pointers must be properly aligned". Before this only the element accesses checked it, so a count of 0 read SUCCESSFUL. An empty copy may still take a null, dangling or end pointer. |
| `ptr::copy`, `copy_nonoverlapping` and their method forms of structs and arrays of integers whose range starts inside an array element (esbmc#13242) | `if (POINTER_OFFSET(src) % size != 0 \|\| POINTER_OFFSET(dst) % size != 0)` (`pointer_offset2t`, `modulus2t`) the range is copied as bytes by the `memcpy` or `memmove` that integer elements use, after a read of its first and last byte; else element by element as before. Every copy asserts that `count` elements are at most `isize::MAX` bytes | supported (this PR) | `github_13242_*`, `copy_inside_element_*`, `copy_integers_overflow_*` | symex reads a struct at a symbolic offset only where one starts in the object. An element that holds a pointer, `bool`, float, enum with several payloads or union is still copied element by element, so inside an element it is reported as `incompatible base type`, a false alarm. Padding and uninitialised stack bytes that such a copy reads are not reported, as for an aligned one |
| `ptr::copy` and `ptr::copy_nonoverlapping` of integer pointees in core's own bodies (`<[T]>::copy_from_slice`, `rotate_left`, `rotate_right`, `copy_within`) | the same single `__ESBMC_memcpy`/`__ESBMC_memmove` call as in the crate's unsafe code, selected from the pointee type; other pointees keep the unmodelled statement, but for `copy_from_slice` (see the row on `write_copy_of_slice`) and the clone of a `Box` (see the row on `Box::clone`) | supported (this PR) | `core_integer_copy_*` | fixes esbmc#12521: before, `copy_from_slice` read FAILED (`copy_nonoverlapping is not modelled`), a false alarm, and `rotate_*`/`copy_within` were rejected |
| `rotate_left` and `rotate_right` of slices of any sized element that is not an integer (tuples, structs, enums, `bool`, `char`, floats, references, `Box`, `String`, `MaybeUninit`) | core's private `ptr_rotate` is replaced by `rotation::rotate` in `runtime.rs`, the same permutation as three reversals in place: `ptr::read` and `ptr::write` of an element, or `ptr::swap` in a crate with `unsafe` code. Existing assignments, `dereference2t` and overflow assertions. No irep2 extension | supported (this PR) | `slice_rotate_*` | core moves the shorter part through a `[usize; 32]` retyped as `T`, which made valid programs read FAILED when its copies alone were modelled. No element is lost or dropped twice (`slice_rotate_box_pass`, `slice_rotate_drop_pass`). `ptr::swap` also moves initialised padding, which only `unsafe` code observes (`slice_rotate_padding_*`), but costs the solver much more: tuples with padding may get no verdict in such a crate. A slice whose length symex cannot fold needs `--k-induction` or a bound (`slice_rotate_length_*`), as for integers |
| `ptr as usize` (`CastKind::PointerExposeProvenance`) of a thin raw pointer | `typecast2t` to `usize`, as for the transmute of a pointer to its address; the address is ESBMC's object address plus offset, so differences of two pointers into one object are exact and an object's address is nonzero | supported (this PR) | `unsafe_ptr_addr_pass`, `unsafe_ptr_addr_fail` | `usize as *const T` (`PointerWithExposedProvenance`) and a cast to another integer type stay rejected; an object's address is not guaranteed aligned to anything beyond what ESBMC's allocator model gives, so a proof must not rely on `addr % align` of a `u8` buffer (it fails, correctly) |
| `usize as *const T` / `as *mut T` (`CastKind::PointerWithExposedProvenance`) of a thin raw pointer | `typecast2t` from `usize` to the pointer (op `int_to_ptr`) | supported (this PR) | `exposed_ptr_*` | the address is the integer: a round trip through `ptr as usize` (and `+ k`) reaches the original object, `0` is null, any other address that is no live object fails the dereference (`dereference failure`), as `slice::from_raw_parts_mut(0x1234 as *mut i32, ..)` does in Rust (undefined behaviour); an address computed from an unrelated integer that happens to equal an object's address is not tracked; `transmute::<usize, *const T>` is refused by rustc's `integer_to_ptr_transmutes` lint |
| Raw pointer constants with a nonzero address (`const P: *mut T = !0 as *mut T`) | `typecast2t` from a `usize` constant to the pointer (op `int_to_ptr`) | supported (this PR) | `const_int_ptr_*`, `string_new_*` | as `int_to_ptr`: the address is the integer and any dereference of it fails the validity check; provenance of a constant address is not tracked; comparing such a pointer with a pointer to a live object with `==` still trips the same-object check (incomplete, reports FAILED) |
| the null pointer constant of a thin raw pointer: `ptr::null()`, `ptr::null_mut()`, `0 as *const T` folded by rustc | a statement assigning the destination `gen_zero` of its pointer type (`symbol2tc("NULL")`) | supported (this PR) | `null_ptr_*`, `unsupported_raw_pointer_constant` | before this the constant was `unsupported Rust constant` (`unsupported_null_pointer_constant`, removed), so the null arms of rustc's and core's checks were unreachable. A dereference, `&*p`, `read`, `write`, `add` and `copy_nonoverlapping` of null fail (`null_ptr_*_fail`); `NonNull::new` of null is `None`, `new_unchecked` asserts non-null. A comparison of a pointer into an object with null is defined for any pointer, so the same-object assertion of the comparison row accepts a null operand; an integer other than 0 (`16 as *const u8`) and wide null pointers stay rejected. Miri confirms the four UB `_fail` fixtures that do not panic natively (`add`, `copy`, `read`, `write_call`) and the pass fixture as clean; the native oracle agrees on the other six `_fail` fixtures and both pass fixtures; Kani 0.68.0 fails each `_fail` fixture at its own check except `null_ptr_new_unchecked_fail`, which it reports SUCCESSFUL (it does not check core's precondition; native Rust panics there) |
| `cttz` and `cttz_nonzero` intrinsics (`trailing_zeros` on integers and `NonZero`) on 8- to 128-bit integers, signed ones as their bit pattern | a nested `if2t` on `(x & 2^i) != 0` from bit 0 up giving a `u32` (`i` for the lowest set bit, `w` for zero); `cttz_nonzero` first asserts `x != 0` (`ctlz_nonzero or cttz_nonzero of zero`) | supported (this PR) | `trailing_zeros_*` | `trailing_zeros_wrong_fail` (`0b1010u8.trailing_zeros() == 3`) and `trailing_zeros_nonzero_pass` read SUCCESSFUL / FAILED wrongly if the select scans from the top bit, the highest set bit (checked by mutation); the zero assertion is unreachable from safe code (`NonZero::trailing_zeros` is guarded by the type); the `Kani` files naming `cttz` (`Intrinsics/Count/cttz`, `cttz_nonzero_panic`, `Count/Unstable/Cttz/{main,bounds}`) call `core::intrinsics` directly and are rejected by rustc (E0725), so no adapted harness changes outcome |
| `unsafe` byte-offset pointer arithmetic in the crate: `byte_add`, `byte_sub`, `byte_offset`, `byte_offset_from` on thin raw pointers | core's own bodies (cast to `*const u8`, then `add`, `offset` or `offset_from`, whose in-bounds and same-object checks apply in bytes); the two MIR forms they need are lowered: `ptr::metadata` of a thin pointer is `()` and `aggregate_raw_ptr` of a thin pointer is its data pointer retyped (`with_metadata_of`) | supported (this PR) | `unsafe_byte_*` | a byte offset need not be a multiple of the element size; the result is checked against the whole allocation (as for `add`), a misaligned result is not an error until it is dereferenced; `_fail` fixtures pin past-the-end, before-the-start and different-object. Miri confirms the three bounds `_fail` fixtures and `unsafe_byte_offset_from_object_fail` as UB and `unsafe_byte_arith_pass` as clean; natively they do not panic, so the oracle cannot replay them. A pointee that is or holds a `()` keeps the bounds of its Rust size (`unit_array_byte_add_fail`, `unit_field_byte_add_*`, esbmc#12258). Pointers to `dyn` and slices stay rejected (`with_metadata_of` of a fat pointer) |
| `alloc::alloc::{alloc, alloc_zeroed, realloc, dealloc}` called from the crate's `unsafe` code | alloc's own MIR for the four functions, which call `__rust_alloc`, `__rust_alloc_zeroed`, `__rust_realloc` and `__rust_dealloc` (`malloc`, `realloc`, `code_free2t`, as for `Vec`); the driver adds `code_assert2t` of `size != 0` before each allocation and of the new size before `realloc`, and a `code_assert2t` that the layout is the allocation's before `realloc` and `dealloc`; `__ESBMC_rust_layout_size` and `__ESBMC_alloc_align`, arrays indexed by object, hold the size and alignment each allocation asked for, asserted equal to the layout's there and to the type's in `Box::from_raw` and the `from_raw` family of `Rc` and `Arc`; the drop of a box, also of an unsized type, asserts its pointee's size and alignment | supported (esbmc#13034 for the alignment) | `unsafe_alloc_*`, `unsafe_dealloc_*`, `unsafe_realloc_*`, `unsafe_box_dealloc_align_fail`, `unsafe_box_from_raw_align_fail`, `unsafe_box_drop_*`, `unsafe_rc_from_raw_align_fail` | allocation never fails and its pointer is assumed non-null, as for `Box::new`; contents of `alloc` are nondet (reading them is not flagged as uninitialised); `Layout::from_size_align_unchecked` is lowered separately (row `char::from_u32_unchecked`); frees and leaks are checked by symex (`unsafe_alloc_double_free_fail`, `unsafe_alloc_leak_fail` with `--memory-leak-check`) |
| `ptr::write_bytes` (and `<*mut T>::write_bytes`) called from the crate's `unsafe` code, and the `write_bytes` intrinsic in core, on integer pointees of 8 to 128 bits | core's `write_bytes` with its aligned-and-non-null precondition, ending in the intrinsic: a loop assigning each element through `dereference2t`, the byte repeated across the element's width (`(uN)byte * 0x0101..01`, cast to the signed type for `iN`) | supported (this PR) | `unsafe_write_bytes_*` | symex checks every element write for dangling, out of bounds and misalignment; a symbolic count needs `--unwind`. Null cannot be built in the crate (no integer-to-pointer cast, `null_mut` is an unsupported constant), so the precondition's null arm is untested. `bool`, `char`, floats, pointers and structs stay `unmodelled` (a byte pattern is not a valid value, or its layout is not modelled). Kani agrees on every concrete-count case and on the three `_fail` verdicts (at its own checks); it reports FAILED on a symbolic count (`unsafe_write_bytes_pass`, last block), as for its symbolic-size memmove, while the native oracle holds on 15376 runs. Miri could not run (no sysroot MIR); the three `_fail` fixtures that read no panic natively are UB |
| `ptr::write_bytes` (and `<*mut T>::write_bytes`) in the crate's `unsafe` code and in core, with a constant or a nondeterministic count, on integer pointees of 8 to 128 bits | one call of ESBMC's `__ESBMC_memset` for `count * size_of::<T>()` bytes (`memset((void *)dst, (int)val, count * 8)`), after core's aligned-and-non-null precondition. Symex sets the range in one assignment, with the claim `memset length exceeds object bounds` (single pointee up to 1024 bytes, or a heap object); otherwise it falls to `__memset_impl`, a byte loop the frontend emits | supported (this PR, #12414) | `unsafe_write_bytes_symbolic_*` | the per-element `dereference2t` loop is gone, so an out-of-bounds count reads `memset of memory segment of size N with M bytes` (constant count) or `memset length exceeds object bounds` (symbolic), not `array bounds violated`. A pointer that may point to several objects, or an object over 1024 bytes, with a symbolic count falls to the byte loop, which does not terminate (the frontend takes no `--unwind`). Native oracle agrees on the three pass fixtures and the `outside` and `value` fixtures; `bounds` and `dangling` are UB with no native panic, `align` panics natively in core's precondition. Kani not run. |
| `ptr::swap`, `<*mut T>::swap` and `NonNull::swap` (pointees may overlap or be one place), `ptr::replace`, `ptr::read_volatile`, `ptr::write_volatile` and `ptr::offset_from_unsigned` called from the crate's `unsafe` code, thin sized pointees | `swap`: lowered at the call site through a scratch local with three `dereference2t` (`SwapOverlapping`; core inlines `ptr::swap` into `NonNull::swap`, whose body uses an unmodelled `copy_nonoverlapping`); `replace` and `offset_from_unsigned`: core's bodies with their preconditions; volatile: core's alignment precondition, then the `volatile_load`/`volatile_store` intrinsics as a plain `*p` read or write | supported (this PR) | `unsafe_ptr_swap_*`, `unsafe_nonnull_swap_*`, `unsafe_ptr_replace_*`, `unsafe_volatile_*`, `unsafe_offset_from_unsigned_*` | symex checks null, dangling, bounds and alignment of every dereference; a volatile access is an ordinary one (no threads or devices are modelled). `ptr::swap_nonoverlapping`, `drop_in_place` stay rejected (`unsupported_ptr_swap_nonoverlapping`) |
| `ptr::drop_in_place` and `NonNull::drop_in_place` called from the crate's `unsafe` code, thin sized pointees | the pointee is read and written back through checked dereferences (the documented contract: valid for reads and writes, aligned), then the drop glue shim runs if the type has drop glue | supported (this PR) | `unsafe_drop_in_place_*` | a null, dangling, out-of-bounds or misaligned pointer fails at the read (symex checks every dereference); a pointee with drop glue runs its `Drop::drop` (`unsafe_drop_in_place_glue_fail`); `dyn` and slice pointees stay rejected (`unsafe_drop_in_place_dyn_unsupported`). The checks follow the documented contract (valid for reads and writes, aligned), also for types without drop glue, where the call is otherwise a no-op; Miri reports the same four cases as UB |
| `ptr::read_unaligned` and `ptr::write_unaligned` (also `<*const T>::read_unaligned`, `<*mut T>::write_unaligned`) called from the crate's `unsafe` code, on integer pointees of 8 to 128 bits | lowered at the call site: `size_of::<T>()` little-endian `u8` dereferences of the pointer cast to `*u8`, combined with `|` and `<<` for a read and stored from `>>` shifts for a write | supported (this PR) | `unsafe_unaligned_*`, `unsafe_read_unaligned_*`, `unsafe_write_unaligned_*` | symex checks each byte access for dangling and out of bounds; no alignment is required (Rust reference, `ptr::read_unaligned` safety: `src` valid for reads of `size_of::<T>()` bytes). Other pointee types stay rejected (core's body builds a `MaybeUninit` union). Uninitialised heap bytes are esbmc#12850's row. |
| `MaybeUninit<T>` of any lowered `T`: `uninit()`, `new`, `write`, `as_ptr`, `as_mut_ptr` and the `MaybeUninit { uninit: () }` / `{ value }` aggregates | `MaybeUninit<T>` is a `struct_type2t` holding only `value`; `uninit: ()` is `dst = sideeffect2t` nondet of the whole struct, `value: v` is that nondet followed by a `member2t` assignment; core's `assert_inhabited::<T>()` is a no-op for an inhabited `T` | supported (this PR) | `maybe_uninit_*` | an `unsafe` read of uninitialised bytes is reported (esbmc#12850, esbmc#13501; Kani needs `-Z uninit-checks`); the `unsafe` methods have the next row |
| `MaybeUninit::assume_init`, `assume_init_read`, `assume_init_ref`, `assume_init_mut` and `assume_init_drop`, called from the crate (esbmc#13400) | core's own bodies: a read, a borrow or a drop through a pointer to `value`, with the checks of initialised and valid contents that such a read has | supported (this PR) | `github_13400_*`, `assume_init_*` | a reference to uninitialised data is reported at the first read through it, as in Miri. The limits of the rows on uninitialised memory apply (an enum's payload). For the slice forms see the row below. `MaybeUninit::zeroed` of a tuple or struct fails with `write_bytes is not modelled` |
| `<[MaybeUninit<T>]>::assume_init_ref`, `assume_init_mut` and `assume_init_drop`, called from the crate (esbmc#14129) | core's own bodies, a cast of the slice's address, preceded by `rust_opt::initialised_slice`: one `code_assert2t` that the tracked byte is initialised, or outside the slice, or padding of its element (`modulus2t` of its distance from the first one by `size_of::<T>()`) | supported (this PR) | `github_14129_*`, `assume_init_slice_*`, `unsupported_assume_init_slice_uninhabited` | their contract asks for initialised elements when they are called, so a slice that is never read is reported too (`assume_init_slice_unread_fail`), unlike the reference that `MaybeUninit::assume_init_ref` returns. There is no loop, so the length may be symbolic. The limits of the rows on uninitialised memory apply: the payload of an enum and a union count as initialised until they are read. An invalid value, such as a `bool` of 2, is reported when it is read. A call that rustc evaluates (in a `const`) is not checked. A false alarm, also of `MaybeUninit::assume_init`: a struct with a sized field and an enum with one unit variant and no `repr`, which has a tag here but no byte in Rust, if the struct is written field by field. Rejected: an element type without values |
| `assume_init` of a `Box`, `Rc` or `Arc` of a `MaybeUninit<T>` or of a `[MaybeUninit<T>]`, called from the crate, and `new_uninit`, `new_zeroed` of the three and `new_uninit_slice`, `new_zeroed_slice` of the three | alloc's own bodies, a cast of the pointer. Before the call the contents are read into a scratch local (`code_assign2t` from `dereference2t` of the pointer), with the checks of initialised and valid contents of any read; those of a slice are asserted by `rust_opt::initialised_slice` (row above). The layout of an `Rc` or `Arc` allocation, for which rustc exports no MIR, is `counted::layout` of `runtime.rs` | supported (PR vrs/box-rc-assume-init) | `box_assume_init_*`, `box_new_zeroed_*`, `rc_assume_init_*`, `rc_new_zeroed_*`, `arc_assume_init_*`, `arc_new_zeroed_*`, `box_slice_unsafe_crate_*`, `unsafe_transmute_slice_newtype_pass`, `unsupported_transmute_slice_newtype`, `{rc,arc}_assume_init_slice_*`, `{rc,arc}_new_uninit_slice_*`, `{rc,arc}_new_zeroed_slice_*`, `unsupported_box_assume_init_slice_uninhabited` | their contract asks for initialised contents when they are called, so a box that is never read is reported too (`*_unread_fail`); so is an invalid value, such as a zeroed `NonZero` or `fn` pointer, but not one in a slice, which is reported when it is read. The limits of the rows on uninitialised memory apply. Rejected: a slice of a `T` without values |
| `<[MaybeUninit<T>]>::write_copy_of_slice` and `write_clone_of_slice`; `copy_from_slice` and `clone_from_slice` of elements that are not integers | core's own bodies. The `transmute` of `&[T]` to `&[MaybeUninit<T>]` is a `typecast2t` of the slice's address, the length kept; the copy is the checked element loop of `ptr::copy_nonoverlapping`, which reads and writes an element that holds a one-bit `bool` as the value inside its one-field structs; `write_clone_of_slice` is core's loop of `clone` calls | supported (this PR) | `write_copy_of_slice_*`, `write_clone_of_slice_*`, `write_slice_empty_pass`, `core_copy_from_slice_struct_*`, `core_clone_from_slice_bool_*`, `unsupported_transmute_slice_uninit` | slices of different lengths panic as in core. The elements not written stay uninitialised (`write_copy_of_slice_partial_fail`), and the clones are not dropped with the buffer (`write_clone_of_slice_leak_fail`). A `copy_from_slice` of structs, floats, `bool`s, enums or references failed as `copy_nonoverlapping is not modelled` before, a false alarm. The crate's own `transmute` of such slices, and the unstable `write_filled` and `write_with`, stay rejected |
| `transmute` between `[T; N]` and `[MaybeUninit<T>; N]` for any lowered `T`; core's `array::IntoIter::new` (the crate may only wrap) | `rust_opt::maybe_uninit_array`: each element is wrapped in, or read out of, the chain of one-member structs `MaybeUninit`, `ManuallyDrop`, `MaybeDangling` around `value` (`constant_array2t` of `constant_struct2t`, or `member2t`) | supported (esbmc#12589, PR #12597; `for x in [a, b]` itself still stops at core's struct-tail unsizing, esbmc#12599) | `array_maybe_uninit_*`, `unsupported_array_maybe_uninit_unwrap` | wrapping is always valid; the crate may not transmute the other way (an uninitialised element would read as an arbitrary value), only core's callers do |
| A struct whose last field is a slice (`PolymorphicIter<[MaybeUninit<T>]>`), reached by the unsize coercion `&mut S<[T; N]>` to `&mut S<[T]>` (core's `array::IntoIter::unsize_mut`, so `for x in [a, b]`) | `rust_typet::tail_struct` with a slice tail (see the row on structs whose last field is a slice or `str`) | supported (this PR) | `array_into_iter_pass`, `array_into_iter_fail`, `array_into_iter_len_fail` | fixes esbmc#12599. the fields are read and written through the original object's address, so symex checks bounds and alignment |
| `NonNull::read_unaligned` and `NonNull::write_unaligned` of an integer called from the crate's `unsafe` code | the same byte-wise lowering as for a raw pointer, from the `NonNull`'s pointer field | supported (this PR) | `unsafe_nonnull_*unaligned*` | fixes esbmc#12368: `NonNull::read_unaligned`/`write_unaligned` are core bodies that end in the unmodelled `copy_nonoverlapping` statement (a false alarm) or a `MaybeUninit` union (rejected); the call is now lowered at the call site on the `NonNull`'s pointer. Null, dangling and out-of-bounds are checked by symex per byte; no alignment is required. |
| `&CStr` and other single-field slice newtypes (`struct S { f: [T] }`): `CStr::from_bytes_with_nul`, `from_bytes_until_nul`, `count_bytes`, `is_empty`, `to_bytes`, `to_bytes_with_nul`, `bytes` (`cstr_bytes` allowed), `as_ptr`, `Index<RangeFrom<usize>>`, and `*const [T]` cast to `*const [U]` or to such a newtype | a struct whose only field is a slice has that slice's type (`struct_type2t` of `data` and `len`); a `Field` projection of it is the identity; a raw slice pointer cast keeps `len` and casts `data` | supported (this PR) | `slice_newtype_*`, `raw_slice_cast_*`, `cstr_from_bytes_with_nul_*`, `cstr_from_bytes_until_nul_*`, `cstr_bytes_*`, `cstr_index_range_from_*`, `unsupported_cstr_literal` | only a struct with exactly one field of type `[T]` is aliased; `str` newtypes stay rejected. `CStr::from_bytes_with_nul_unchecked` is admitted only with its contract asserted at the call site (next row), because core's runtime branch checks it with a `debug_assert!` that is compiled out; `CStr::from_ptr` (and `Bytes::count`) stop at the extern `strlen`; `c".."` literals are rejected; `to_str` of nondeterministic bytes exhausts memory |
| `str::from_utf8_unchecked`, `from_utf8_unchecked_mut`, `String::from_utf8_unchecked`, and `get_unchecked` and `get_unchecked_mut` of a `str`, called from the crate's `unsafe` code | the driver redirects the crate's call to a function of `utf8` in `runtime.rs`, which asserts the documented contract and then runs std's own body. Valid UTF-8 is a property of each index (the byte starts a complete character of table 3-7 of the Unicode standard, or continues one that starts at most 3 bytes before), asserted at one nondeterministic index, so there is no loop over the text. `get_unchecked` is core's checked `get`, and a panic for `None`. No new statement and no irep2 extension | supported (PR vrs/any-length-slice-operations) | `unsafe_utf8_*`, `unsafe_str_get_unchecked_*`, `unsupported_unsafe_closure_call`, `unsupported_unsafe_fn_pointer_utf8` | a call that rustc evaluates, in the initialiser of a `const` or `static`, is not checked, nor is a `str` made by a cast of a raw pointer (`p as *const [u8] as *const str`): both verify with an invalid text. std's own calls are not checked again. std does not check the contract at run time and a text that breaks it is no undefined behaviour of the language, so neither the native run nor Miri refutes the `_fail` fixtures. `as_bytes_mut`, `as_mut_vec`, `from_raw_parts` of a `String` and the functions as `fn` pointers stay rejected |
| `CStr::from_bytes_with_nul_unchecked` in the crate's `unsafe` code (Ch13) | core's body is lowered; the call site asserts the safety contract (nonempty, last byte nul, no other nul; the last as an assertion on a nondeterministic index below the last one, so no loop over a symbolic length) | supported (esbmc#12608) | `unsafe_cstr_unchecked_{pass,empty_fail,no_nul_fail,interior_fail}` | `CStr::from_ptr` and `Bytes::count` stay rejected at the extern `strlen` |
| `Atomic*::from_ptr` (`AtomicBool`, `AtomicPtr<T>` and the integer atomics) called from the crate's `unsafe` code | core's own body, `&*ptr.cast()`; the reference it makes from a raw pointer is preceded by a read of the pointee (`deref_check`, see the reference through a raw pointer row), so symex checks it as an access | supported (this PR) | `unsafe_atomic_from_ptr_*` | rustc's null and alignment checks are built into the user's crate only, so without that read a misaligned or out-of-bounds pointer passed to `from_ptr` and never used verified; the same read now applies to every raw-pointer reborrow in core's MIR (no other fixture changed). Valid for the pointee's whole size, not for the lifetime `'a`, so a pointer that dangles later is not caught; data races and mixed atomic and non-atomic access are not modelled (single thread) |
| `size_of_val` and `align_of_val` (`min_align_of_val`) of a sized, slice or `str` pointee, and `typed_swap_nonoverlapping` (`mem::swap`, `mem::replace` is core's `read`/`write`) | the size and alignment are constants from rustc's layout; a slice or `str` size is the `Length` of the fat pointer times the element size as an unchecked multiply (`code_assert2t` of no `usize` overflow); `typed_swap_nonoverlapping` asserts `!same_object(x, y) \|\| x + size <= y \|\| y + size <= x`, then moves `*x` through a scratch local of the pointee type with three dereference assignments, so symex checks null, dangling, bounds and alignment | supported (PR vrs/mem-intrinsics-size-of-val-swap) | `size_of_val_*`, `align_of_val_fail`, `mem_swap_*`, `unsafe_mem_swap_*`, `unsafe_size_of_val_overflow_fail` | `size_of_val` of a `dyn` pointee stays `unsupported Rust call` (needs a vtable). The slice size is flagged only when `len * size` overflows `usize`, not when it exceeds `isize::MAX` (the intrinsic's documented limit). A zero-sized pointee swaps nothing. `mem::swap` of two `&mut` is safe Rust, so the overlap assert is reachable only through raw pointers (`unsafe_mem_swap_alias_fail`) |
| `slice::from_raw_parts` and `from_raw_parts_mut` called from the crate's `unsafe` code | core's body (its `assert_unsafe_precondition!` asserts alignment, non-null and size), preceded by a `code_expression2t` of `*data` and `data[len - 1]` (`dereference2t`, `add2t`, `sub2t`) under `len != 0`, so symex checks null, dangling and out-of-bounds before the slice is formed | supported | `unsafe_slice_from_raw_parts_*` | core's precondition does not check that the range lies in one object: without the dereferences a length past the array reads SUCCESSFUL (`_len_fail`); a zero-sized element or `len == 0` makes no access; a constant or integer-cast pointer is still rejected |
| structs, tuples and enum payloads whose fields have different alignments (esbmc#12227) | explicit padding members (`anon_pad#N`, `u8[n]`, the name the C frontend uses) between fields and after the last one, so each field offset and the element stride are multiples of the field's alignment and `type_byte_size` equals the C layout; a struct value is built by `padded_value`, which zero-fills the padding; a transmute skips it | supported (PR #12312) | `struct_padding_*` | before this, `&s[1]` for `s: [(u8, u32); 2]` sat at offset 5 and a valid read failed `Incorrect alignment` (a false failure, never a false pass). Without the padding `struct_padding_pass` reads FAILED and `struct_padding_value_fail` reports the alignment failure instead of its assertion (checked by mutation). `struct_padding_misaligned_fail` pins that a genuinely misaligned `u32` read is still reported. This natural layout, in declaration order, now applies only to the types the next row excludes |
| structs, tuples, closures and enums laid out at rustc's offsets and size (#12851) | the driver sends each field's offset and the type's size (`rust_type_infot::offsets`, `length`); `struct_type` orders the members by offset with `anon_pad#N` in the gaps. An enum's `discriminant` member has the tag's type, cast to the discriminant's type when read; the payloads of several variants with data are a `union_type2t` member `payload` | supported, except the types under Notes (PR #12946) | `layout_*`, `unsupported_layout_*` | before this an object could be larger than in Rust: a raw read past its end read SUCCESSFUL (`layout_enum_end_fail`, `layout_option_end_fail`, `layout_struct_reorder_end_fail`), a valid `Vec` access failed (`layout_enum_vec_pass`), and a transmute of a reordered struct gave the wrong bytes (`layout_transmute_reorder_*`). Excluded, so laid out as before: enums whose tag is a niche of a `bool` in a crate without `unsafe` code (esbmc#13508), enums with several payloads of which one holds a pointer (esbmc#13622's row), `repr(packed)` structs, and any type that holds one of these, a `!` or a reference to a struct ending in a slice. A cast in the crate of a raw pointer to such a type to or from another pointee, `cast` and `byte_*` included, is rejected (`unsupported_layout_*`); a `Vec` of one can still report a false `array bounds violated`; a round trip through `usize` is not caught |
| enums laid out as one variant (`enum E { A(u8) }`, `enum One { Only }`, `Result<T, Infallible>`, `Result<Infallible, E>`) without a tag, as rustc lays them out (esbmc#14665) | the `discriminant` member has the unit type (an empty `struct_type2t`), and the payload starts at offset 0. The driver sends the variant that has values as `rust_type_infot::untagged`; it already lowered a read of the discriminant to a constant. The checks of uninitialised memory and of invalid values see the payload as a struct. No irep2 extension | supported (PR vrs/fix-14665-single-variant-enum) | `github_14665_*`, `layout_single_variant_*` | rustc leaves out a variant only if it has no values and no field of it takes space or is aligned to more than 1: `Result<u8, (u32, Infallible)>` keeps its tag, in Rust too. Raw pointer casts of these types are no longer rejected |
| enums whose tag is a niche of one variant's payload (`Option<&T>`, `Option<Box<T>>`, `Option<NonZero<T>>`, `Option<char>`) laid out as rustc does (#12851) | the enum has no `discriminant` member. The driver sends the path to the payload's integer or pointer that holds the niche and its value for each other variant (`rust_type_infot::niche_path`, `niche_values`); reading the discriminant is an `if2t` over that member, building a variant without data writes it | supported (PR #13028) | `layout_niche_*`, `unsupported_layout_niche_*` | the values are rustc's, so a raw read or write of the niche agrees with native execution (`layout_niche_bits_*`). A pointer niche holds null only. For a niche in a `bool` see esbmc#13508's row. An uninhabited variant that rustc leaves out of the niche range has no tag value; the driver lists it in `absent` (esbmc#13541, `github_13541_*`, `absent_variant_*`). A niche in an array or in a `MaybeUninit` keeps a separate tag. The cast guard rejects a cast of a pointer to such an enum, but not a write to the niche through a pointer to the payload field, which that tag misses: a false proof. For an enum with a pointer and data in a second variant see esbmc#13622's row |
| `Box<dyn FnOnce(..) -> R>` of closures and fn items (and `&fn item`): coercion, call by value, drop | alloc's `Box<F>::call_once` MIR (`_8 = transmute(box) as *const F`; `call_once(move *_8, args)`; `Box::drop`, a `free` of the data pointer). The unsized operand `move *p` is passed as the fat pointer `p`; the dispatcher takes it as `*const dyn` and switches on the tag as for `Fn`, calling each concrete `call_once` with the value read through the data pointer (`dereference2t`), or for a closure whose kind is `Fn`/`FnMut` (rustc's `ClosureOnceShim`) its body on the pointer, or for a fn item the item | supported | `box_dyn_fn_once_*` | the call consumes the box and the box is freed after it, so `--memory-leak-check` passes after a call and still reports a forgotten box; a closure written as `FnOnce` drops its captures in its body (`box_dyn_fn_once_glue_call_pass`, `box_dyn_fn_once_boxed_fail`), one of kind `Fn` or `FnMut` with drop glue is called through rustc's shim, which drops it (`box_dyn_fn_once_shim_glue_*`); `&dyn FnOnce` cannot be called, and `Box<Box<dyn FnOnce>>` is rejected as an unsize coercion |
| `<*const T>::as_ref`, `as_mut` of an unsized pointee (`dyn Trait`, `[T]`, `str`) called from the crate's `unsafe` code | core's own body (`is_null`, then `Some(&*self)`); a raw `dyn` or slice pointer cast to its thin pointer is `typecast2t` of the struct's `data` member (as `str::as_ptr`); before the call a raw slice pointer gets `ValidRange`: under `len != 0`, `code_expression2t` of `dereference2t(data)` and `dereference2t(data + len - 1)`, so symex checks null, dangling and out-of-bounds before the reference exists | supported (this PR) | `unsafe_unsized_as_ref_*`, `unsupported_unsized_as_ref_nonnull_slice` | creating a dangling or out-of-bounds reference is undefined behaviour even if it is never read (Miri confirms the slice `_dangling_fail` and `_oob_fail` fixtures and `dyn_dangling_fail`); a `dyn` pointee has no range check at the borrow, so a dangling `dyn` pointer is caught only when a method reads `self`, as for `&*p` (a method that ignores `self` reads SUCCESSFUL); `NonNull<[T]>::as_ref`/`as_mut` stay `unsupported Rust unsafe call` (the range is not checked); natively the three UB fixtures do not panic, Kani agrees on every verdict at its own check |
| `Vec::set_len` called from the crate's `unsafe` code | alloc's own body (`self.len = new_len`) preceded by its `assert_unsafe_precondition!` `new_len <= capacity()`, a `code_assert2t` in `precondition_check` | supported (this PR) | `unsafe_vec_set_len_*` | a read of an element between the old and new length that was never written is esbmc#12850's row |
| `<[T; N]>::try_from(Vec<T>)` and `try_into` of a `Vec` to an array | alloc's own body: `set_len(0)`, `ptr::read` of the buffer as `*const [T; N]` (an `array_type2t` read through `dereference2t`) and the drop of the emptied vector | supported (#13563) | `vec_try_into_array_*` | a length other than `N` gives the vector back in `Err`; elements move without being dropped twice. Elements may hold pointers (`vec_try_into_array_ref_*`, `vec_try_into_array_box_pass`; esbmc#13564) |
| arrays of pointers inside a struct or tuple, copied through a `Vec` buffer or out of the function that built them (`vec![([&a, &b], 0)]`, `W { p: t[i], .. }`) | no lowering of their own; the value set (`value_set.cpp`) follows the addresses through the bytes of the store and of the read, and keeps those of an array member that a propagated value still names | supported (esbmc#13564) | `github_13564_*`, `struct_pointer_array_copy_*` | before this, a read through such a pointer was nondeterministic and unchecked: an out-of-bounds read passed (`github_13564_oob_fail`, `struct_pointer_array_copy_oob_fail`), and valid programs failed |
| an enum, struct or `Option` that holds a pointer, assigned to an element of an array built with `[x; N]`, then read at a symbolic index (`let mut p = [None; 2]; p[1] = Some(&a); p[i]`) | no lowering of its own; the value set (`value_set.cpp`) looks the member up in the assigned value | supported (esbmc#14317) | `github_14317_*` | before this the pointer had no object: a write through it was lost (`github_14317_fail` was proved) and a read gave any value |
| `Vec::from_raw_parts` called from the crate's `unsafe` code, of any lowered `T` | alloc's own body, preceded by a `vec_raw` statement (three `code_assert2t`): unless the size of `T` or the capacity is zero, `capacity <= isize::MAX / size` and the pointer is at offset zero of a live dynamic object (`__ESBMC_is_dynamic`, `valid_object2t`) with `dynamic_size2t == capacity * size`; `__ESBMC_alloc_align` equals `T`'s alignment; the address is a multiple of that alignment. alloc's body asserts `length <= capacity` and that the pointer is not null | supported (PR vrs/vec-from-raw-parts) | `unsafe_vec_from_raw_parts_*`, `unsupported_string_from_raw_parts` | the contract is "Memory layout" in `std::vec`; that the first `length` elements hold valid values is not asserted, as for `Vec::set_len`: only a read of one that does not is reported (`_uninit_fail`); two vectors of one buffer fail when the second is dropped (`_twice_fail`); `String::from_raw_parts` stays rejected, as its UTF-8 contract is not checked |
| `compare_bytes` intrinsic (core's bytewise slice equality and `Ord::cmp` on `[u8]`: `Vec<u8> == Vec<u8>`, equality of slices of byte arrays) | one `u8` dereference loop: `result = 0`; for `i < count`, the first pair `left[i] != right[i]` sets `result = -1 or 1` (unsigned compare) and leaves the loop; `code_ifthenelse2t`, `code_goto2t`, `dereference2t` | supported (this PR) | `compare_bytes_{nested,vec_eq,cmp}_{pass,fail}` | each byte is read through a dereference symex checks, none when the count is zero (a dangling pointer is valid); only the sign of the result is meaningful (memcmp's magnitude is unspecified); needs `--incremental-bmc` when the length comes from a `Vec` |
| lexicographic `<`, `<=`, `>`, `>=` of arrays, slices and `&str` | core's `chaining_*` bodies; a one-byte niche-tagged enum (`ControlFlow<bool>`) transmuted to `u8` is `Op::EnumBits` | supported | `array_lex_cmp_*`, `slice_lex_cmp_*`, `str_lex_cmp_*` | the byte of a niche variant is `niche_start + (index - niche_variants.start)`; any other enum transmute stays rejected |
| enums whose discriminant values do not fit in 64 bits (`#[repr(i128)]`, `#[repr(u128)]`, `i128::MIN`, `u128::MAX`, `1 << 100`), their `as` casts, `match`, `==`, and `Option` of such an enum | the type table carries each discriminant as two 64-bit words (low, high), built into a 128-bit `constant_int2t` as the 128-bit scalar constants are, for variant literals, `Ordering` and single-variant layouts | supported (this PR) | `enum_wide_*` | before this, `u64::try_from(discr.val)` rejected the enum as `unsupported Rust local type`; dropping the high word reads SUCCESSFUL on `enum_wide_discriminant_fail` and `enum_wide_discriminant_unsigned_fail` (checked by mutation); `Option<Option<Unsigned>>` with a niche above `u64::MAX` stops at core's polymorphic recursion and `transmute::<Option<_>, u128>` stays rejected |
| `String::from(&str)`, `&str::to_owned`, `str::to_string`, `<[T]>::to_vec` of integers, `String::{len, is_empty, as_str, as_bytes, push, push_str, pop}`, `String == &str`, drop of a `String` | alloc's own MIR for `String` (a struct holding a `Vec<u8>`), `<str as ToOwned>::to_owned`, `SpecToString for str` and `ConvertVec::to_vec`; the `copy_nonoverlapping` statement in `to_vec` and in `Vec::append_elements` (`push_str`) is lowered as the checked copy of `ptr::copy_nonoverlapping` in the crate (`Op::CopyChecked`: non-overlap `code_assert2t` over `same_object2t`/`pointer_offset2t`, then a per-element `dereference2t` copy loop), where core's growth copies stay `unmodelled` | supported (this PR) | `string_*`, `unsupported_string_*` | a copy whose count is symbolic unwinds without bound (as any symbolic loop); `String::new` (an indirect `RawVec` constant), `format!`, `char`/range APIs (`chars().count()`, `&s[a..b]`) are rejected |
| `str::from_utf8` and other `const fn` of core that export only their const-evaluation MIR | core's `mir_for_ctfe` body in place of the optimized MIR; `FakeRead`, `PlaceMention` and `ConstEvalCounter` statements are no-ops | supported (this PR) | `str_from_utf8_*`, `str_from_utf8_mut_pass` | const-evaluation MIR is the unoptimized body of the same function; bounds, overflow and unreachable claims lower as for optimized MIR; a construct the lowering does not handle inside such a body is rejected; `run_utf8_validation` over two or more ASCII bytes does not terminate without `--incremental-bmc` (unbounded unwinding), so the fixtures pin that flag |
| native-execution oracle for every fixture (test infrastructure) | none | supported | `oracle/` | see "Verdict oracle" |
| `mem::zeroed::<T>()` called from the crate's `unsafe` code, for a `T` whose all-zero bit pattern is valid (integers, `bool`, `char`, floats, thin raw pointers and raw slice pointers, and arrays, tuples and structs of them) | call-site lowering: the new `rust_opt::zero` terminator assigns `gen_zero(dst->type, true)` (`constant_int2t`, `constant_floatbv2t`, `NULL` pointer, `constant_struct2t`, `constant_array_of2t`); the driver admits only types for which `zero_valid` holds, including a layout check that rejects a struct with a restricted scalar range (`NonZero`, `NonNull`) | supported (this PR) | `unsafe_zeroed_*`, `unsupported_zeroed_*` | core's `assert_zero_valid` is replaced by the driver's check: a `T` that may not be all-zero (references, `Box`, `NonZero`, `NonNull`, `fn` pointers, `dyn` pointers, enums, unions) stays rejected as `unsupported Rust unsafe call`. Padding bytes of a struct are zero too |
| `Rc<T>` and `rc::Weak<T>` of a sized `T` (including `T` with drop glue: `Box`, `Rc`, user `Drop`): `Rc::new`, `clone`, `strong_count`, `weak_count`, `ptr_eq` of one allocation, `Deref`, `downgrade`, `upgrade`, `get_mut`, `make_mut`, `from` a `Box`, `try_unwrap`, drop and the free on the last strong and weak drop; `Rc<Cell<_>>`, `Rc<RefCell<_>>` | alloc's `std::rc` bodies (and trait impls for its types) lowered from MIR like core's, over `NonNull`, `Cell` and the existing `Box` allocation model; core's `drop_in_place` of a sized pointee with drop glue is a call of rustc's drop-glue shim on the pointer; `intrinsics::abort` (a count overflow in `inc_strong`) is `Op::Panic` `abort` | supported (this PR) | `rc_*` | the counts are real fields, so a dropped clone, a forgotten `Rc` (leak check) and a missing last free are all visible; `Rc::ptr_eq` of two different allocations fails the existing different-object pointer comparison assertion |
| `Rc::from_raw`, `Rc::increment_strong_count`, `Rc::decrement_strong_count` and `rc::Weak::from_raw` of a sized `T` (global allocator) called from the crate's `unsafe` code | alloc's own bodies, preceded by a new `rc_raw` statement that asserts the pointer is the data pointer of an `RcInner<T>` (or `ArcInner<T>`) allocation: `dynamic_size` equals the `repr(C)` size (two counts, then the value, rounded to the alignment) and `pointer_offset` equals the value's offset, or the address is `usize::MAX` (`Weak::new`); alloc's `byte_sub` back to the allocation and the count updates are then checked as any pointer arithmetic and dereference | supported (PR vrs/rc-raw-pointers) | `unsafe_rc_*` | the check is on the allocation's size and the pointer's offset, so a heap object of the same size and layout that is not an `Rc` passes it; a pointer into a stack or static object, an array element or a block of another size is refused (`unsafe_rc_from_raw_foreign_fail`, `unsafe_rc_from_raw_interior_fail`); a decrement to zero followed by a use is a use-after-free caught by symex (`unsafe_rc_decrement_strong_count_uaf_fail`, not observable natively); `Rc<dyn Trait>` stays rejected |
| `Arc::from_raw`, `Arc::increment_strong_count`, `Arc::decrement_strong_count` and `sync::Weak::from_raw` of a sized `T` (global allocator) called from the crate's `unsafe` code | as the `Rc` row: alloc's bodies preceded by the `rc_raw` check (`ArcInner<T>` has the same `repr(C)` layout: two atomic counts, then the value) | supported (PR vrs/arc-raw-pointers) | `unsafe_arc_*` | the check does not tell an `Arc` from another allocation of the same layout |
| `from_raw_in` of `Rc`, `Arc` and their `Weak`, `increment_strong_count_in`, `decrement_strong_count_in` and `get_mut_unchecked` of a sized `T`, called from the crate's `unsafe` code; the safe functions of `Rc` and `Arc` that take the allocator `Global` | alloc's own bodies, preceded by the `rc_raw` check of the two rows above and, but for `Weak`, by a new `rc_strong` statement: `code_assert2t` that the count at the start of the allocation (`dereference2t` of a `size_t`) is not zero. The forms without an allocator get `rc_strong` too | supported (PR vrs/rc-arc-allocator-api) | `unsafe_{rc,arc}_*_in_*`, `unsafe_{rc,arc}_*_zero_fail`, `unsafe_{rc,arc}_from_raw_dangling_fail`, `unsafe_{rc,arc}_get_mut_unchecked_*`, `{rc,arc}_*_in_*`, `unsupported_{rc,arc}_{from_raw_in,get_mut_unchecked}_*` | the size of `T` is checked only through the rounded size of the allocation; other active borrows during `get_mut_unchecked` are not checked, as for `&mut *p`; nor that a `Weak` owns its count. An allocator other than `Global` and, for `get_mut_unchecked`, an unsized `T` are rejected |
| `from_raw`, `increment_strong_count` and `decrement_strong_count` of `Rc` and `Arc`, `from_raw` of their `Weak`, and their `_in` forms, of a slice or a `str`, called from the crate's `unsafe` code | as the three rows above: alloc's own bodies, preceded by the `rc_raw` and `rc_strong` checks on the data pointer. The size that `rc_raw` compares with the allocation's is now an operand: two counts plus the length of the wide pointer times the element size, rounded to the alignment; an overflow is asserted not to happen. No irep2 extension | supported (PR vrs/rc-arc-slice-from-raw) | `unsafe_{rc,arc}_slice_raw_*` | the length is checked only through the rounded size, so `[u8]` of 3 taken as `[u8]` of 8 passes `from_raw`; a read of the other elements is reported (`unsafe_*_slice_raw_{padding,new_padding}_fail`). Not checked, as for a sized `T`: that the element has the same alignment if both are at most 8, the length if the elements are zero-sized, and that the caller owns the count that `from_raw` takes over. `get_mut_unchecked` of a slice, an `Rc<dyn Trait>`, a struct with a slice tail, and `Box<[T]>::from_raw` stay rejected |
| `UniqueRc` and `UniqueArc` (feature `unique_rc_arc`): `new`, `new_in`, `downgrade`, `into_rc`, `into_arc`, dereference, comparison, `{}` and `{:?}`, coercion to a slice or a `dyn`, drop | alloc's own bodies: an `RcInner` or `ArcInner` whose strong count is 0 until `into_rc` or `into_arc`. No new statement and no irep2 extension | supported (PR vrs/unique-rc-arc) | `{rc,arc}_unique_*`, `unsafe_{rc,arc}_unique_*`, `unsupported_{rc,arc}_unique_*` | a `Weak` of one points to an allocation with no `Rc`, so `Rc::from_raw` and `increment_strong_count` of its pointer fail the `rc_strong` check. Who owns a strong count is not checked, as for `Rc`: one dropped twice while a `Weak` is alive can pass. `map` and `try_map` (feature `smart_pointer_try_map`), `{:p}` and an allocator other than `Global` are rejected |
| `Box::into_raw`, `Box::from_raw` (called from the crate's `unsafe` code) and `leak`, `into_pin`, `Box::pin` of a sized `T` (global allocator) | alloc's own bodies; `Deref`/`DerefMut` of a box and `From<Box<T>> for Pin<Box<T>>` are admitted for them; `from_raw` is preceded by a `box_raw` statement that asserts the pointer is in a live dynamic object (`__ESBMC_is_dynamic`, `valid_object2t`) of `size_of::<T>()` bytes at offset zero, allocated with `T`'s alignment (for a zero-sized `T`, only that it is aligned); the `NonNull`-to-pointer transmute that rustc's null check on `*box` emits is allowed in the crate | supported (PR vrs/box-raw-pointers) | `unsafe_box_*` | a heap object of the same layout that is not a `Box` passes; a stack pointer, a pointer into an array, a block of another size and a freed pointer are refused (`unsafe_box_from_raw_{stack,interior,size,freed}_fail`), a second `from_raw` is a double free; the native oracle cannot observe the four pointer cases (undefined behaviour without a native symptom); two boxes made from one pointer are reported only if both are dropped (esbmc#14657) |
| `Box` with the allocator `Global` written out, and its functions behind unstable features: `new_in`, `pin_in`, `try_new`, `try_new_in`, the `uninit` and `zeroed` forms of both (`_slice` too), `into_non_null`, `into_boxed_slice`, `into_array`; in the crate's `unsafe` code `from_raw_in`, `from_non_null`, `from_non_null_in` of a sized `T`. Features `allocator_api`, `box_vec_non_null`, `box_into_boxed_slice`, `alloc_slice_into_array` | alloc's own bodies. The three `unsafe` ones are preceded by the assertions of `Box::from_raw`, on the pointer inside the `NonNull` | supported (PR vrs/box-allocator-api) | `box_new_in_*`, `box_try_*`, `box_new_uninit_in_*`, `box_new_uninit_slice_in_*`, `box_uninit_slice_in_*`, `box_zeroed_slice_in_*`, `box_into_boxed_slice_*`, `box_into_array_*`, `unsafe_box_from_raw_in_*`, `unsafe_box_from_non_null_*`, `unsafe_box_into_non_null_*`, `vec_global_allocator_*`, `unsupported_allocator_*`, `unsupported_global_deallocate` | allocation never fails, so an `Err` of `try_*` is seen only for a length over the limit of `Layout`. An allocator other than `Global` (one of the crate, `System`, `&Global`) is rejected wherever a type of std names it: allocations are lowered as `malloc`. Unsafe methods of `Allocator` are rejected |
| `Box::from_raw`, `from_raw_in`, `from_non_null` and `from_non_null_in` of a slice or a `str`, called from the crate's `unsafe` code | as the two rows above: alloc's own bodies, preceded by the `box_raw` statement on the data pointer. The size it compares with the allocation's is now an operand, the length of the wide pointer times the element size (an overflow is asserted not to happen); a value of no bytes owns no memory, and its pointer is asserted aligned. No irep2 extension | supported (PR vrs/box-slice-from-raw) | `unsafe_box_slice_raw_*`, `unsupported_box_from_raw_{dyn,slice_uninhabited}` | a heap object of the same layout that is not a `Box` passes, which Rust allows. That the elements are initialised is not asserted at the call: a read of one that is not is reported (`_uninit_fail`). That the bytes of a `str` are UTF-8 is not checked, and two boxes made from one pointer are reported only if both are dropped (esbmc#14657). A `dyn`, a struct with a slice tail and a slice of a type without values are rejected. Miri reports undefined behaviour in the 16 `_fail` fixtures that break a condition on the pointer or read uninitialised memory; Kani 0.69.0 gives the expected verdict on all fixtures (the leak was not given to it) but `_align_fail`, `_empty_misaligned_fail`, `_empty_null_fail`, `_uninit_fail` and `_zero_sized_misaligned_fail`, which it has no check for |
| `ThinBox` (feature `thin_box`): `new`, `try_new`, `new_unsize` to a slice or a `dyn`, `from`, dereference, drop | alloc's own bodies: one allocation of the metadata and, after it, the value. `DynMetadata<dyn T>` is the `usize` tag in the second word of a `dyn` pointer, so `ptr::metadata` of one is a `member2t` and `ptr::from_raw_parts` a `constant_struct2t`; in a constant (`new_unsize` of a zero-sized value) the vtable names the concrete type. No irep2 extension | supported (PR vrs/thin-box) | `thin_box_*`, `unsafe_thin_box_*`, `unsupported_thin_box_*` | allocation never fails, so `try_new` never returns `Err`. The tag is no address: a crate with `unsafe` code that has a raw pointer could read it from memory, so there a `ThinBox<dyn T>` is rejected. The same word of a `&dyn T` is not protected (esbmc#14493). `Hash` and `Debug` of a raw `dyn` pointer, which show it to safe code, are rejected everywhere. `new_unsize` of a zero-sized value aligned to more than 8 is rejected, as the global made for its metadata has not that alignment. So is a `ThinBox` of a struct that ends in a `dyn` |
| `Box::default`, `Box::clone` and `Box::write` (on a `Box<MaybeUninit<T>>` from `Box::new_uninit`) of a sized `T` with the global allocator, including a user `Default` or `Clone` | alloc's own bodies: `Box::new_uninit_in` (`Global::allocate`, as for `Vec`), core's `CloneToUninit::clone_to_uninit` (`ptr::write` of `T::clone()`, or, for a type whose `Clone` is trivial, the checked copy of `ptr::copy_nonoverlapping` in `CopySpec::clone_one`: one `__ESBMC_memcpy` for an integer, else the element loop) and `MaybeUninit::write`, then the box's `assume_init` transmute inside alloc; the three are added to `lowerable` by `box_init_item` | supported (PR vrs/box-uninit-default-clone); `clone` of arrays, tuples and other `Copy` types (PR vrs/fix-14439-box-clone-one) | `github_14439_*`, `box_clone_copy_types_*`, `box_clone_uninit_*`, `*_make_mut_array_*`, `box_default_*`, `box_clone_*`, `box_init_write_*` | the box is initialised before alloc's `assume_init`, so no read of uninitialised memory follows; for a call of `assume_init` from the crate see its row; the clone of a box of a `MaybeUninit` is as uninitialised as the original (`box_clone_uninit_fail`); `clone` of an array, tuple, struct, enum, float, `bool`, `char` or reference, and `Rc::make_mut` and `Arc::make_mut` of them, failed as `copy_nonoverlapping is not modelled` before esbmc#14439, a false alarm; a clone is a new allocation (`box_clone_alias_fail`), the user's `clone` runs (`box_clone_user_*`), leaks of either box are reported by `--memory-leak-check`; allocation failure is not modelled; `ptr::eq` of the two boxes fails the different-object comparison assertion (row for pointer comparisons) |
| `Clone` of tuples, closures, fn items and fn pointers (esbmc#13464), called directly, in a derived `Clone`, through `Option::cloned`, `Vec::clone` and `vec![x; n]`, or as a function value (`Clone::clone`) | rustc's clone shim (`InstanceKind::CloneShim`), lowered like other MIR: per field an `address_of2t` of its `member2t` and a `code_function_call2t` of the field's own `Clone::clone` | supported (this PR) | `github_13464_*`, `tuple_clone_*`, `closure_clone_*`, `vec_macro_tuple_*`, `unsupported_tuple_clone_nested` | fields are cloned in order, each once, by their own `Clone` (`tuple_clone_order_*`, `tuple_clone_user_fail`); heap contents are not shared (`tuple_clone_heap_*`). A field is read through a reference, so its validity is checked (`tuple_clone_invalid_fail`), except that of a `bool` (esbmc#13361). Tuples nested deeper than 8 are rejected as polymorphic recursion |
| `Arc<T>` of a sized `T` (including `T` with drop glue and `Arc<AtomicU8>` and the like): `Arc::new`, `clone`, `strong_count`, `weak_count`, `ptr_eq` of one allocation, `Deref`, `get_mut`, `make_mut`, `from` a `Box`, `into_inner`, `try_unwrap`, drop and the free on the last strong and weak drop; `Arc<Cell<_>>`, `Arc<RefCell<_>>` | alloc's `std::sync` bodies lowered from MIR like `Rc`'s, over `NonNull` and the single-threaded atomics; core's `x86 pause` (the end of `hint::spin_loop`) is a no-op `Op::Goto` | supported (this PR) | `arc_*`, `unsupported_arc_*` | the counts are real atomics, so a dropped clone, a forgotten `Arc` (leak check) and a missing last free are visible; `Arc::downgrade` and `sync::Weak::upgrade` have the next row; threads are not modelled |
| `Arc::downgrade`, `sync::Weak::upgrade` and `Arc::new_cyclic`, of a sized `T`, a slice or a `dyn` value | alloc's own bodies. `downgrade` and the `Atomic::try_update` under `upgrade` retry `compare_exchange_weak` on a count they have just loaded. It is lowered there as `equality2t` of the count and the expected value, the new count, a constant success, and `code_assert2t` of that equality (`count of an Arc changed by another thread`). The spin of `downgrade` on a locked count is `code_assert2t` false (`deadlock: Arc locked by the current thread`) | supported (this PR) | `arc_weak_*` | without threads the exchange finds the count that was loaded, and a spurious failure returns that same count, so the loop is back where it was: leaving it out loses no result. The success does not depend on what symex folds, so the loops end. A weak exchange in the crate's own code still fails spuriously, also beside `downgrade` in one repetition of a macro (`arc_weak_user_exchange_fail`, `arc_weak_macro_exchange_fail`). A `Weak` keeps the allocation, not the value (`arc_weak_leak_fail`, `arc_weak_user_drop_*`), and `get_mut` refuses while one exists (`arc_weak_get_mut_*`). A cycle of `Arc`s has recursive drop glue, which symex unwinds without bound: no verdict. On arm64 the spin ends in the `isb` barrier, which is accepted like x86's `pause` but was not run |
| `std::sync::Mutex<T>` of a sized `T` without contention: `new`, `lock`, `try_lock`, `get_mut`, `into_inner`, `is_poisoned`, guard `Deref`/`DerefMut`/drop; `Arc<Mutex<T>>` | std's `Mutex`, `poison::Flag` and futex `Mutex` bodies lowered from MIR; the contended path and the wake are modelled. On macOS (esbmc#13629) std's `Mutex` holds a boxed `pthread_mutex_t`: `locks` in `runtime.rs` allocates it and frees it unless it is locked, as std does, and `lock`, `try_lock` and `unlock` read and write its first word | supported (this PR) | `mutex_*`, `unsupported_condvar` | no threads, so a held lock cannot be released: `lock` on a held mutex is a failing "deadlock" property; no panic unwinds, so a mutex is never poisoned; `Condvar` and threads are rejected |
| `std::sync::RwLock<T>` of a sized `T` without contention: `new`, `read`, `write`, `try_read`, `try_write`, `downgrade`, `get_mut`, `into_inner`, `is_poisoned`, guard `Deref`/`DerefMut`/drop, `static` locks, `RwLock<Box<_>>` | std's `RwLock`, `poison::Flag` and futex `RwLock` bodies lowered from MIR; the contended paths panic and the wake is a no-op; weak compare-exchanges inside the lock are strong. On macOS (esbmc#13629) the state is a `*mut ()` that holds flags and a count: its atomics cast it to `u64` and back (`typecast2t`) | supported (this PR) | `rwlock_*` | no threads: `read` on a write-locked lock and `write` on a locked lock are failing "deadlock" properties; no panic unwinds, so the lock is never poisoned; `Condvar` and threads are rejected |
| `std::sync::Once`, `OnceLock<T>` and `LazyLock<T>` of a sized `T`, on Linux: their stable methods, `static` ones, `Drop`, `Clone`, `==`, `From` | std's own MIR, but for `Once::call`, `wait` and `wait_force`, which have none: `once` in `runtime.rs` returns if the state is complete, is `code_assert2t` false (`deadlock: ..`) if it is running (or, for `wait`, not complete), and otherwise runs the closure and sets the state. `LazyLock`'s private union of its value and its function is a `struct_type2t` of both. In a crate without `unsafe` code, a value not yet written starts as `gen_zero` | supported (this PR) | `once_*`, `lazy_lock_*` | std reads only the union's field that it wrote last, and the value only once the state is complete. The zeros keep the lock a constant, so that symex folds its state and the lengths in the value; a crate with `unsafe` code keeps the check of uninitialised reads (`once_lock_uninit_fail`). No panic unwinds, so no `Once` is poisoned. A `LazyLock` is larger here than in rustc, so `unsafe` arithmetic on a pointer to one in a `Vec`, or `Box::from_raw`, can fail on a valid program, as for enums whose layout is not rustc's. Loops that depend on a value captured by a `LazyLock`'s closure may be unwound without bound. macOS's `Once` and threads are rejected |
| mutable statics (`static mut` or with interior mutability) whose type holds a reference (`Mutex<Option<&'static u8>>`), or an `Option<&dyn Trait>` that starts as `None` | as the row on mutable statics: the static's type is compared with its regions erased | supported (this PR) | `static_mutex_reference_*`, `static_mut_dyn_*`, `once_lock_static_text_*` | rejected before because the type carried `'static` |
| editions 2015, 2018 and 2024 (`--rust-edition`, esbmc#13625); `panic!` with one argument before 2021 | the driver passes the edition to rustc. `std::rt::begin_panic`, to which that `panic!` expands, is a `code_assert2t` of false with the payload as its comment | supported (this PR) | `edition_*`, `reject_unknown_edition` | the edition also changes when temporaries are dropped, which rustc's MIR says (`edition_2024_pass`, `edition_2021_if_let_fail`). The comment is `{}` for a string that is not a literal and std's `Box<dyn Any>` for a payload of another type. `runtime.rs` is compiled for 2021; an edition does not cross a crate |
| `async fn` and `async` blocks (esbmc#13624): `.await`, `Future::poll` of them, of crate-local futures and of `Pin<&mut dyn Future>`, dropping a suspended one, `future::ready`, `poll_fn`, `Context::from_waker(Waker::noop())` | rustc's own state machine (`optimized_mir` of the coroutine). The coroutine is a `struct_type2t` of the state's number, the captures and each local saved across an `.await`; `SetDiscriminant` assigns the first member and reading the discriminant reads it. A `Pin<&mut dyn>` receiver is dispatched on its tag as `&mut dyn` is | supported (this PR) | `github_13624_*`, `async_*`, `unsupported_async_closure` | a saved local that several states use has one member, as rustc gives it one place. The layout is not rustc's, so a cast of a raw pointer to a coroutine is rejected. A saved local has no lifetime of its own: a pointer that outlives its scope but not the future is not reported. A saved array is a member, so an access past its end but inside the future is not reported, as in a struct. A loop that polls until the future is ready may need `--incremental-bmc` or `--k-induction`. Rejected: `async` closures, `Wake` for `Arc` |
| `thread_local!` statics of a type without drop glue, lazy and `const`: `LocalKey::with`, `try_with`, and the `Cell` and `RefCell` methods of `LocalKey` | `Rvalue::ThreadLocalRef` is `address_of2t` of one global `symbol2tc`, assigned its initializer at entry like a mutable static; std's `LocalKey` and storage bodies are lowered from MIR | supported (this PR) | `thread_local_*`, `unsupported_thread_local_drop*` | one global is exact because threads are rejected; std runs the drop glue of other types at thread exit, which is not modelled, so they are `unsupported Rust thread-local of a type with drop glue`; std's own thread-locals are rejected |
| `fn` pointer constants to non-capturing closures (`const F: fn(u8) -> u8 = \|x\| ..`, also in structs, arrays and statics) | the address of the closure's `ClosureOnceShim`, as for a coerced closure | supported (this PR) | `closure_fn_pointer_const_*` | |
| functions as raw pointers and addresses (`f as *const ()`, `f as usize`, from fn items, `fn` pointers and non-capturing closures, also as a `transmute`), and `transmute::<*const T, fn(A) -> R>(p)` | the pointer is a `typecast2t` of the `fn` pointer. Its address, wherever a `usize` is made of it, is `1 + (nondet >> 1)`, or any value if `pointer_offset2t` is not 0. The transmute to a `fn` pointer is a `typecast2t` after a `code_assert2t` that `p` equals the `address_of2t` of a function taken as that very Rust type | supported (this PR) | `fn_raw_pointer_*`, `transmute_fn_pointer_*`, `unsupported_fn_raw_pointer_const`, `unsupported_transmute_fn_pointer_*` | Rust leaves function addresses open: two casts of one function may differ and two functions may share one, so every cast draws a new address below 2^63 (user space on the supported targets, not a promise of Rust), `==` of two function pointers fails `distance or comparison of function addresses`, and a counterexample may rest on addresses no run has (`p as usize == p as usize` fails). The transmute compares Rust types, since `()` and `u8` have one representation here; a pointer that went through a `usize`, and one to a function taken only as another type (`extern`, `unsafe`), fails it. `transmute` between `fn` types and from `usize`, a cast to an integer other than `usize` and a raw pointer constant to a function are rejected |
| raw pointer casts (`as`, `.cast()`) in the crate where either pointee holds or points to a `fn` pointer and the pointees differ (`&f as *const fn() as *const usize`). If the crate takes the address of any function, also: such casts of pointees that hold a raw pointer, casts of `*const dyn Trait` to a thin pointer, and `usize as *const T` for a `T` other than `()` | none | rejected (this PR) | `unsupported_fn_pointer_retyped*`, `unsupported_fn_address_*` | each could read a function's address as a plain integer, or call a function with another signature; master read SUCCESSFUL for five of the seven fixtures. This also rejects harmless programs that take a function's address and use such a cast elsewhere |
| raw pointers through which the vtable's address in a `dyn` pointer could be read or written as another value (esbmc#14493): a cast between pointees that do not have such addresses at the same offsets, also behind a pointer; a cast from `*const ()` or an integer in a crate with a raw pointer to a type for which that holds; a raw pointer to a field of a value that holds one, if the crate also casts or moves raw pointers | none | rejected (this PR) | `unsupported_vtable_address*`, `vtable_address_*` | the word holds a small tag, not an address, so `vtable < 1000` was proved. A pointer to a `dyn` counts as one to each type coerced to it. Only in crates that coerce to a `dyn`. This also rejects harmless programs: `alloc(layout) as *mut Box<dyn T>`, a `*mut c_void` context that holds a `dyn` pointer, and in such a crate `*const ()` cast to an unrelated type. Not detected: `&s.n as *const usize` moved out of `n`, which is undefined behaviour |
| validity of a `bool`, `char`, enum or integer of restricted range (`NonZero`) read through a pointer or reference, alone or inside arrays, tuples, structs and enum payloads (esbmc#13115) | `rust_opt::valid_value`: a `code_assert2t` before the read, built from the type table: `place <= 1` for a `bool`, stored as its byte (esbmc#13361), range comparisons for a `char` and a pattern type, tag equalities with the payload's condition for an enum; an array is checked at one unassigned `usize` index, so at every position | supported, except the reads under Notes (this PR) | `github_13115_*`, `validity_*` | emitted for every such read, in the crate and in library bodies, once the crate has `unsafe` code. For types whose layout is not rustc's see the row of `validity_layout_*`. In a crate without `unsafe` code an enum with several payloads, one holding a `bool`, has a first union member `#bytes`: a read from bytes went through the `bool` and turned a 7 into a 1 |
| validity of a `char`, enum or `NonZero` read by name from a local whose address the body takes (`&`, `&mut`, `&raw`), alone or inside arrays, tuples, structs and enum payloads (esbmc#13323) | the `rust_opt::valid_value` assertion of the row above, before the read | supported (this PR) | `github_13323_*`, `validity_local_*` | also for types whose layout is not rustc's (`(char, ())`, `Result<char, String>`), since a pointer to a field reaches the value. A local whose address is never taken is not checked: a read or a `transmute` gave it its value. `MaybeUninit::assume_init` is rejected |
| validity of the tag a discriminant read uses, when the tag is a niche of the payload (`is_some()` of an `Option<char>`) (esbmc#13509) | `rust_opt::valid_value`, variant 1: a `code_assert2t` before the read that the niche is in the range of the tag in rustc's layout, sent as the enum's `validity`; none if every bit pattern is in it (`Option<&T>`, `Option<NonZero<u32>>`) | supported (PR #13511) | `github_13509_*`, `niche_tag_*`, `validity_niche_tag_*` | the range may hold bits that are no value of the payload (a surrogate, a gap between discriminants): reading the tag alone is then defined, as in Miri, and reading the payload is not. The tag of an uninhabited variant is reported, for a niche and for a tag of its own (`uninhabited_variant_*`), and so is a read of a type without values |
| enums whose tag is a niche of a `bool` (`Option<bool>`, `ControlFlow<bool>`, `Option` of a struct with a `bool` field) (esbmc#13508) | in a crate with `unsafe` code, as for the other niches: no `discriminant` member, and the `bool`'s byte holds the tag, rustc's value for each variant (`niche_kind` reads it as a `u8`). `Op::EnumBits` of such an enum is that byte | supported (PR #13539) | `github_13508_*`, `bool_niche_*` | a crate without `unsafe` code keeps a separate tag, as its `bool` is one bit; it cannot reach the byte. |
| enums whose tag is a niche of one payload while another variant also holds data (`enum E { A(u32, char), B(u8), C }`), without pointers, in a crate with `unsafe` code | the payloads overlap in the `payload` union, as with a tag of its own; that of each variant but the one with the niche ends in a member `#tag` at the niche's offset, which building the variant writes. The discriminant is read through the niche's member as in the row above | supported (PR #13555) | `niche_shared_*`, `unsupported_layout_niche_*` | before this the tag was a separate member, so a write to the niche through a pointer to the payload field was missed: a false proof (`niche_shared_write_fail`, `niche_shared_invalid_fail`). With a pointer in any payload see the next row. The tag does not propagate as a constant through the union, so plain BMC does not end a loop that runs until such an enum changes variant; `--incremental-bmc` and `--k-induction` do (`niche_shared_loop_unsafe_*`). A crate without `unsafe` code cannot write to the niche and keeps the separate tag (`niche_shared_loop_pass`) |
| the same enums with a pointer in a payload (`enum K<'a> { A(&'a u8, char), B(u8), C }`), and any enum with a niche tag and a field that is not laid out as in rustc, in a crate with `unsafe` code (esbmc#13622) | no `discriminant` member: the discriminant is read from the niche, as in the rows above. Each payload has a member of its own at the offsets the frontend chooses. If several hold data, each of those ends in a `bool` member `#built`, which building the variant sets | supported, except the write under Notes (this PR) | `github_13622_*`, `niche_separate_*`, `niche_shared_reference_fail` | before this the tag was a separate member, so a write to the niche was missed: a false proof. The payloads are not in a union because no constant propagates through one, and symex would not end the recursion over a tree. A write to the niche that activates another variant with data gives it bytes of the first payload in Rust, which are not in its member here: a `code_assert2t` on `#built` before the discriminant is read reports it (`write to a niche activates a variant that holds data (unsupported)`, `niche_separate_activate_*`), a false alarm if the program is valid. `#built` is not cleared, so a variant that was built before, left and activated again by raw writes alone reads its old data. An enum whose niche is in a `HashMap`, `HashSet` or one of their iterators keeps a separate tag. Casts of a pointer to such an enum stay rejected (`unsupported_layout_niche_*`) |
| null and misaligned references (`&T`, `&mut T`, wide ones included) and null `NonNull`s and boxes, read through a pointer, or by name from a local whose address the body takes (esbmc#13387) | the `rust_opt::valid_value` assertion of the two rows above. The driver gives the entry of a reference, and a pattern-typed pointer field, rustc's valid range of the address; the address is a `typecast2t` of the pointer (of `data` in a wide one), and its low bits are 0 for the pointee's alignment | supported, except the cases under Notes (this PR) | `github_13387_*`, `validity_reference_*`, `validity_non_null_*`, `validity_box_null_fail`, `validity_raw_pointer_pass` | null in an `Option<&T>` is `None`. Not reported: a misaligned reference to a struct with a `dyn` or slice tail; an alignment that only `repr(align)` asks for, since the frontend may place such a field at less; a null `fn` pointer |
| dangling references (`&T`, `&mut T`, slices) read through a pointer, or by name from a local whose address the body takes (esbmc#13430) | the `rust_opt::valid_value` assertion of the row above, whose condition also reads the first and the last byte of the pointee (`dereference2t` of a `typecast2t` to `u8 *`), so that symex reports a pointer into no live object; a slice of nonzero length is at most `isize::MAX` bytes long | supported, except the cases under Notes (this PR) | `github_13430_*`, `dangling_reference_*` | the failure is symex's `dereference failure: ...`. A reference to a zero-sized value or an empty slice, and one inside a `ManuallyDrop` or `MaybeDangling`, may dangle. Not reported: a dangling reference to a struct with a `dyn` or slice tail; one of whose pointee only the bytes that a larger lowered type has and rustc's has not are outside (`&(u8, (), u64)`) |
| references and boxes to a `dyn` that dangle, are misaligned or carry the vtable of a type never coerced to that `dyn` (esbmc#13519), and to an uninhabited type (esbmc#13520), read as in the rows above | the same `rust_opt::valid_value` assertion. For a `dyn`: the disjunction, over the concrete types coerced to it or to a `dyn` that differs only in auto traits, of `vtable == tag` and the check of a reference to that type; the driver lists tags and types in the `dyn`'s entry once every coercion is known. For a pointee that rustc's layout says is uninhabited: false (`ValidityKind::None`) | supported, except the cases under Notes (this PR) | `github_13519_*`, `github_13520_*`, `dyn_reference_*`, `dangling_box_dyn_fail`, `uninhabited_*` | a dangling reference to a `dyn` holding a zero-sized value, and one inside a `ManuallyDrop`, are valid; so is `None` of an `Option<&Void>`. another trait's vtable is reported (see the `dyn_vtable_*` row). Not reported: a reference or box to a struct with a `dyn` or slice tail that is misaligned or dangles |
| `&*p`, `&mut *p` (also of a field, and in `ptr::as_ref` and `NonNull::as_ref`) and `Box::from_raw(p)` for a pointee type without values (`*const Infallible`) | the `rust_opt::valid_value` assertion of the row above on the pointee, before `Op::Ref` or the call: false for such a type | supported (PR #13554) | `uninhabited_reborrow_*`, `uninhabited_as_ref_fail`, `uninhabited_box_from_raw_fail` | making the reference or box is undefined behaviour, used or not. Only for a pointee without values: a reference made to other invalid data is checked when it is read from a place (rows above) |
| dangling and misaligned `Box`es of sized values and slices read through a pointer, or by name from a local whose address the body takes (esbmc#13446) | the check of a reference (rows above) for the pointer in a `Box`, the first field of which the driver marks `ValidityKind::Owner`; the `NonNull` in any other type may dangle | supported, except the cases under Notes (this PR) | `github_13446_*`, `dangling_box_*` | a box of a zero-sized value or an empty slice, and one inside a `ManuallyDrop`, may dangle, but is aligned. Not reported: a misaligned or dangling box of a struct with a `dyn` or slice tail; an alignment that only `repr(align)` asks for. In a function with `unsafe` code, `*b` of a `Box<[T]>` or `Box<dyn Trait>` is rejected |
| boxes of zero-sized types: `Box::new`, `Box::from_raw` of any aligned, non-null pointer, drop, leak, `Box<dyn Trait>` and `Box<[T]>` of no bytes (esbmc#13521) | `Box::new` of a zero-sized value allocates nothing: the box holds the address of the empty static for its alignment (`rust_opt::dangling`). Its drop runs the contents' drop glue and no `code_free2t`. A box of an unsized pointee runs alloc's own `Box::drop`, which frees only if `size_of_val` is not zero | supported (this PR) | `github_13521_*`, `box_zero_sized_*`, `box_slice_empty_drop_*`, `box_unsized_drop_layout_*`, `box_uninhabited_drop_fail` | `from_raw` asserts the alignment, and `NonNull` that the pointer is not null. Two boxes of zero-sized values with one alignment hold equal addresses, as rustc's do |
| `Vec::into_boxed_slice`, `String::into_boxed_str`, `Box<[T]>::from(Vec<T>)`, `Vec::from(Box<[T]>)`, `clone` and `clone_from` of a `Box<[T]>`, `collect` into a `Box<[T]>` or `Box<str>`, `into_vec`, `into_string`, `into_boxed_bytes`, iterating a `Box<[T]>` by value or reference | alloc's own bodies. The `transmute` of `*mut [MaybeUninit<T>]` to `NonNull<[T]>` (or between `[u8]` and `str`) that rustc's inlining leaves is the `typecast2t` of a wide pointer: the address is cast, the length kept | supported (this PR) | `vec_into_boxed_slice_*`, `boxed_slice_*`, `string_into_boxed_str_*` | the buffer is shrunk to the length first, so a pointer taken before may dangle, and one past the end is out of bounds. Not covered: `From<String>` for `Box<str>`. `clone` of a `Box<[String]>` has no bound in plain BMC, as that of a `Vec<String>` |
| validity of a `bool` object (a local, element, field or heap value) written through a pointer to its byte, and that byte read back (esbmc#13361) | in a crate with `unsafe` code (`rust_mirt::is_unsafe`) the type of a `bool` is `unsignedbv_type2t` 8, not `bool_type2t`: conditions are `typecast2t`s of the byte to `bool`, results `typecast2t`s of a `bool` to the byte. The check is the `rust_opt::valid_value` assertion of the rows above | supported (this PR) | `github_13361_*`, `validity_bool_*`, `bool_byte_*` | crates without `unsafe` code keep `bool_type2t`: they cannot write a `bool`'s byte. `esbmc::any_bool()` and an `extern` static are 0 or 1. `align_to::<bool>` and `MaybeUninit::assume_init` stay rejected |
| writes through a pointer to an immutable `static`, a promoted constant or a string literal (esbmc#13180) | the driver sets `read_only` when rustc's allocation is immutable; the global's type is then `#constant`, so symex's `write access to const object` check applies to `write`, `*p = v`, `write_bytes`, `swap`, `replace`, `copy` and `copy_nonoverlapping` | supported (this PR) | `github_13180_*`, `immutable_*` | `static mut` and statics with interior mutability stay writable; a copy of 0 elements and a write of a zero-sized value are allowed (the pointer is read instead). Not reported: a write to the bytes of a static outside its `UnsafeCell` when another field has one. The native oracle (each write faults with SIGSEGV) and Miri confirm every fixture; Kani 0.69.0 has no such check and reads the 10 `_fail` ones SUCCESSFUL |
| reads of heap memory that was never written (esbmc#12850): a typed read through a pointer or reference, in the crate and in library bodies, of a scalar, pointer, array, tuple or struct | one arbitrary heap byte stands for all: the globals `__ESBMC_rust_tracked_object` and `_offset` name it and `__ESBMC_rust_uninit` says that it was allocated and not written since. `alloc` and the new part of a `realloc` may choose it (`code_assign2t` of an `if2t` on an unassigned local), a write through a pointer, `write_bytes` and `write_unaligned` initialise it, `copy`, `swap` and `realloc` move it. Before a read, a `code_assert2t` states that it is not uninitialised data of the read type (`read of uninitialised memory`) | supported, except the reads under Notes (this PR) | `github_12850_*`, `uninit_heap_*` | only in crates with `unsafe` code. Padding, `()`, `MaybeUninit` and unions need no initialised byte, and a write of one of these counts as writing them all. A copy of an enum and a discriminant read need the bytes of its tag, also of a tag that is a niche (esbmc#13534, `github_13534_*`, `uninit_niche_*`). Not reported: an uninitialised payload of an enum, unless its value is invalid. Padding has a row below. Miri confirms every fixture; the native run has no such check |
| reads of stack memory that was never written (esbmc#13501): a read through a pointer, or by name of a local whose address the function takes, of bytes that come from `MaybeUninit::uninit()` or were copied from uninitialised memory | the byte of the row above may also be one of the place that `MaybeUninit::uninit()` is assigned to. It moves with a `MaybeUninit` that is copied by value: assignments, `Box::new`, the operands of an aggregate or a repeat, `MaybeUninit::new`, and arguments and results of calls, for which it is in the global `__ESBMC_rust_passed` between caller and callee. Writes by name initialise the bytes of such a local | supported, except the reads under Notes (this PR) | `github_13501_*`, `uninit_stack_*`, `uninit_heap_copy_stack_fail` | the Notes of the row above on `unsafe` code, padding and enums apply. The bytes of a union outside the field it is built with count as uninitialised (esbmc#13531, `github_13531_*`, `uninit_union_*`). Not reported: an uninitialised `[MaybeUninit<T>; N]` that core transmutes to `[T; N]`, a check that no program the driver accepts can fail. Miri confirms every fixture; the native run has no such check |
| padding of structs, tuples and enums, read through a pointer cast from or to one of their type | in a crate that casts such a pointer, or one to a pointer to the type (`exposes_padding`), or has a union with a padded field, a value written by type leaves its padding without a value: the tracked byte of the two rows above may be one of it (`code_assign2t` of an `if2t`). For an enum that is every byte outside its tag and the data of the variant that is active after the write: `tag(i) \|\| (discriminant == v && data_v(i)) \|\| ...` | supported (PR #13857) | `uninit_enum_padding_*`, `hash_map_bucket_reuse_present_pass` | without this a read of padding, or of the payload of a `None`, verified. A copy of a `MaybeUninit` drops only a byte that is padding in every variant, as in Miri; making one from a value drops those of its variant. The payload of a removed entry of a hash table keeps its bytes (`is_bucket`), and padding inside an entry is not reported. An enum or struct that the frontend lays out unlike rustc cannot be cast to another pointer type |
| padding of structs, tuples and enums, reached from a pointer or reference to a part of the value by steps alone (`(&raw const s.b).add(1)`, `s.bytes.as_ptr().add(3)`, `Rc::into_raw`), without a cast (esbmc#14742) | as the row above, which a borrow of a part of the value now turns on too (`exposed_by`): of a field, an enum's payload or an element of an array in it. An unsize coercion of a struct with a slice tail does so for the sized type, which the value was written with | supported (PR vrs/fix-14742-padding-without-cast) | `github_14742_*`, `uninit_step_*`, `uninit_dyn_padding_*`, `unsupported_contract_padding` | before this such a read verified, also one by `read`, `copy_nonoverlapping` or `slice::from_raw_parts`, and one through a `dyn` pointer cast to a thin one, whose cast now counts for each type coerced to that `dyn`. `--enforce-contract` and `--replace-call-with-contract` reject more crates than before (`unsupported Rust contract in a crate that may read uninitialised memory`): those with `unsafe` code that borrow a part of a padded value. A borrow of the only field of a wrapper such as `UnsafeCell` does not count: nothing lies beside it |
| padding of mutable statics, also those with interior mutability and thread-locals, read through such a pointer (esbmc#14574) | as the row above. The entry function assigns the static by name and need not borrow it, so a static item (`is_static` 2) counts as a local whose address is taken in every function that names it: the assignment leaves its padding, or the payload of a `None`, without a value | supported (PR vrs/fix-14574-static-padding) | `github_14574_*`, `uninit_static_*` | before this such a read verified; that of an immutable static or a constant was already reported, as the function that assigns it borrows it. The value that an `extern` function may write to an `extern` static now counts as initialised, which was a false alarm (`uninit_static_extern_pass`). A static that is a union, or a `MaybeUninit` of a struct built by `zeroed` or `transmute`, is rejected (`unsupported Rust constant`) |
| writes through a pointer to an immutable `let` binding or parameter (esbmc#13276) | the driver sets `read_only` on a named local without `mut`; its symbol's type then has `#immutable_binding`, which symex's `write access to const object` check reads. Assignments by name, which initialise the binding, are not checked | supported (this PR) | `github_13276_*`, `immutable_binding_*` | only in bodies of the crate. A type with a destructor is esbmc#13374's row. Not reported: a type with an `UnsafeCell` anywhere in it. Miri confirms every fixture; the native run and Kani 0.69.0 have no such check |
| writes through a pointer to an immutable variable that a closure captures by value (esbmc#13373) | the driver also sets `read_only` on a local that holds the environment of a closure of the crate, named or not, in crate and library bodies; the check is the one of the row above | supported | `github_13373_*`, `immutable_capture_*` | only if every variable captured by value is immutable and the body never borrows the environment mutably (`mem::swap` of two closures is allowed). The next row covers the other environments. Nor is a write through a `&raw const` of a `mut` captured variable |
| writes to an immutable variable that a closure captured by value, while the closure runs, wherever its environment is: in a `Box` or another value, or beside a captured `mut` variable (esbmc#13630) | the driver lists the places of those variables in the environment (`rust_functiont::frozen`); at the entry of the closure's body `__ESBMC_rust_frozen` and `__ESBMC_rust_frozen_size` may take one of them, chosen arbitrarily, until it returns; `code_assert2t` before each write through a pointer that its range and that one do not overlap | supported (this PR) | `github_13630_pass`, `immutable_capture_*` | only in crates with `unsafe` code. Not reported (`KNOWNBUG`): a write between two calls (`immutable_capture_later_fail`), one to a variable with a destructor in a closure called by value (`immutable_capture_once_drop_fail`), whose drop glue may write it, and one to a variable that an `async` block captured (`immutable_capture_async_fail`), whose environment is pinned. Nor is one to a type with an `UnsafeCell` in it or to a captured `HashMap` or `HashSet`, whose model writes through shared references |
| writes through a pointer to an immutable binding of a type with a destructor (esbmc#13374) | the driver declares a `bool` marker local, live from the binding's `StorageLive` (or the entry of the function) until just before each call of its drop glue; `#immutable_while` on the type of the binding's symbol names it, and `dereferencet::is_read_only` asks symex whether it is live in the frame that holds the binding | supported (this PR) | `github_13374_*`, `immutable_drop_*` | drop glue may write the binding. Only in crates with `unsafe` code. After a join of a path that dropped the binding and one that did not, it counts as immutable. Not reported: a type with an `UnsafeCell` anywhere in it. Miri confirms every fixture; the native run has no such check |

| `BinaryHeap<T>` of sized `T` with `T: Ord` (any `Ord` impl): `new`, `push`, `pop`, `peek`, `peek_mut` (`PeekMut` deref, drop, `pop`, leaked guard), `From<Vec<T>>`, `append`, `extend`, `into_sorted_vec` of integers, drop | alloc's own MIR for `BinaryHeap`, `PeekMut`, `Hole` and their closures; `Hole::drop`'s `copy_nonoverlapping` is lowered like the crate's own (non-overlap assert, bounds, `memcpy`) | supported (PR vrs/binary-heap) | `binary_heap_concrete_pass`, `binary_heap_concrete_fail` | `clear` (`vec::Drain` drop), `into_sorted_vec` of a struct, `drain_sorted` and `into_iter_sorted` (unstable features) are rejected; Z3 does not finish these fixtures in 45 s |
| `VecDeque<T>` of sized `T` without drop glue: `new`, `with_capacity`, `push_back`, `push_front`, `pop_back`, `pop_front`, `len`, `is_empty`, `front`, `back`, indexing | alloc's own MIR for `VecDeque` (ring buffer over `RawVec`) | supported | `vecdeque_*` | allocation results are non-NULL by construction: `--force-malloc-success` and `--force-realloc-success` are set for `.rs` inputs, and the simplifier folds `(usize)&obj == 0` so `NonNull::new` after an allocation is decided during symex |
| `VecDeque<T>` of elements that are not integers: with drop glue (`Box`, `String`, `Rc`, user `Drop`), tuples, `Option`, `MaybeUninit`. The methods above, `insert`, `remove`, `swap`, `truncate`, `clear`, `extend`, `append`, `split_off`, `drain`, `into_iter`, `iter_mut`, `rotate_left`, `reserve`, `shrink_to`, `clone`, `==`, `From<Vec>` | alloc's own MIR. Its `ptr::copy` and `ptr::copy_nonoverlapping` between the parts of the ring buffer are the checked element loop of `Vec::insert`: `code_assign2t` through a `dereference2t` for each element, backward if the ranges overlap that way. Drops are rustc's `drop_in_place::<[T]>` of each of the two parts. No irep2 extension | supported (this PR) | `vecdeque_{box_grow,drop_order,leak,rc,string,tuple,insert_box,overlap,drain_box,padding}_*`, `vecdeque_{append_box,into_iter_box,rotate_box,shrink_box}_pass`, `vecdeque_uninit_fail` | an element that is not moved, or is moved twice, reads as a wrong value or a wrong count of drops. Growing keeps padding that was initialised in place (`vecdeque_padding_pass`), a push does not, as in Rust (`vecdeque_padding_fail`). A head or a length that symex cannot fold unwinds the copy and the drop loops without bound: no verdict, nor in 100 s with `--incremental-bmc` or `--k-induction`. `retain` of boxes gave none in 60 s. `make_contiguous` and `Vec::from` a `VecDeque` need core's `ptr_rotate` for these elements and are rejected at it, as `unsupported_uninit_rotate` is |
| buffers of a `Vec` or `VecDeque` whose elements are larger here than in rustc's layout: enums with pointers in several payloads, `Option<bool>` without `unsafe` code (esbmc#12851) | the size passed to `malloc`, `calloc` and `realloc` is a `mul2t` by the largest ratio of the two sizes, for the element types the driver sends as `rust_type_infot::discriminants` of a `RawVec` | supported in crates without `unsafe` code (this PR) | `github_12851_*`, `vec_enum_pointer_*`, `vec_option_bool_*`, `vec_collect_larger_*` | alloc collects into the source's buffer if rustc's sizes allow it; for such elements the driver lowers the ordinary `from_iter` instead. Only the library sees an allocation's size there. With `unsafe` code such a `Vec` can still report a false `array bounds violated`: an enlarged buffer would hide an access past its end |
| `Rc`, `Arc` and `Box` of a type whose size here is not rustc's: `Option<bool>` without `unsafe` code, enums with pointers in several payloads, `RefCell` and `dyn` values of such; in `unsafe` code their `from_raw` | `box_new` is given the size and alignment of rustc's layout, which `code_assign2t` stores in `__ESBMC_rust_layout_size` and `__ESBMC_alloc_align` at the `pointer_object2t` of the new object; the checks of a freed layout compare with these, not with `dynamic_size2t` | supported (this PR) | `rc_option_bool_*`, `rc_dyn_option_bool_pass`, `arc_enum_pointer_*`, `unsafe_{box,rc}_from_raw_enum_pointer_*`, `unsafe_box_{slice,dyn,enum}_drop_size_*`, `box_new_uninhabited_*` | the object keeps its own, larger size, so an access past Rust's size but inside the object is not reported; a pointer cast that could make one is rejected. `Box::clone`, `Rc::make_mut` and `Rc::from(Box<T>)` of such a type copy bytes and still fail falsely (`copy_nonoverlapping is not modelled`), as does `Box::new_uninit` with `unsafe` code (`array bounds violated`) |
| `LinkedList<T>` of sized elements, also with drop glue or zero-sized: `new`, `push_*`, `pop_*`, `front`, `back` and their `_mut` forms, `len`, `contains`, `clear`, `append`, `split_off`, `extract_if`, `iter`, `iter_mut`, `into_iter` from both ends, `for` loops, `from`, `collect`, `extend`, `clone`, `clone_from`, comparisons, `hash`, drop | alloc's own MIR. A node is a `Box<Node<T>, &Global>`: `Box::new_in` is lowered as `Box::new` is (`malloc` of `Node<T>`'s `struct_type2t`, `code_assume2t` that it is not null, `code_assign2t` to its `dereference2t`) after an assignment of the allocator, the box's `member2t` 1; its drop is the `code_free2t` of a `Box<T>` | supported (#13450) | `linked_list_*` | each node is freed once and each element dropped once, front to back (`linked_list_drop_*`, `linked_list_leak_*`); a pointer to a removed element dangles (`linked_list_freed_fail`). A list whose length symex cannot fold to a constant needs `--incremental-bmc`. The unstable cursors, `remove` and `retain` are rejected; `LinkedList::from` of an array of over-aligned elements is rejected as `invalid Rust MIR` (so is any by-value iteration of such an array) |
| `BTreeMap` and `BTreeSet` of sized keys and values that are not zero-sized, also with drop glue: `new`, `from`, `insert`, `remove`, `get`, `get_mut`, `entry`, indexing, `len`, `first_key_value`, `pop_first`, `pop_last`, `iter`, `iter_mut`, `into_iter`, `keys`, `values`, `values_mut`, `range`, `append`, `split_off`, `retain`, `extend`, `collect`, `clone`, `==`, `clear`, drop; `intersection`, `difference`, `is_subset` (esbmc#13469), `union` and `symmetric_difference` | alloc's own MIR for the module `collections::btree`, whose `ptr::copy` and `copy_nonoverlapping` are lowered as the crate's own. A node's `Box::new_uninit_in` is `malloc` of the node's `struct_type2t` without an assignment, not of bytes, so that symex folds its length and height; its free does not check the layout | supported (this PR) | `github_13469_*`, `btree_map_*`, `btree_set_*`, `unsupported_btree_*` | in a crate with `unsafe` code a new node counts as uninitialised memory. Inserting a symbolic key into a map that has another key needs `--incremental-bmc` and did not finish in 4 GB, and neither did `range` with a pair of `Bound`s |
| `HashMap` with std's `RandomState`: `new`, `with_capacity`, `from`, `insert`, `remove`, `remove_entry`, `get`, `get_mut`, `get_key_value`, `contains_key`, `entry` and the methods of its entries, indexing, `len`, `is_empty`, `clear`, `iter`, `iter_mut`, `into_iter`, `keys`, `values`, `values_mut`, `into_keys`, `into_values`, `drain`, `retain`, `extend`, `collect`, `clone`, `==`, `default`, drop (esbmc#13468) | the type and its methods are those of the same name in `runtime.rs`: a list with one node per insertion, searched by `==`. `Types::entry`, `model_instance` and the drop glue redirect to it. The iteration order is an unassigned permutation, chosen again after a change; it is also the order of the drops if a `Drop` impl of the crate could observe it | supported (this PR) | `github_13468_*`, `hash_map_*`, `unsupported_hash_map_*` | rejected: a hasher other than `RandomState` and those of the row on `BuildHasherDefault`; a key type with a `Hash` or `PartialEq` impl written in the crate or a `Borrow` impl of it, since the model does not hash; `clone` and `==` of entries whose `Clone` or `PartialEq` is written in the crate, which could observe their order; `capacity`, `{:?}`, `extract_if`; a method coerced to a `fn` pointer. `iter_mut`, `drain`, `retain` and `into_iter` move the entries, so a raw pointer to one dangles after them, a false alarm; so does one after `clear`. Needs `--incremental-bmc`: two iterators over maps at once (`zip`), and a map held in a `Vec` |
| `HashSet` with std's `RandomState`: `new`, `with_capacity`, `from`, `insert`, `replace`, `remove`, `take`, `get`, `contains`, `len`, `is_empty`, `clear`, `iter`, `into_iter`, `drain`, `retain`, `reserve`, `shrink_to_fit`, `extend`, `collect`, `union`, `intersection`, `difference`, `symmetric_difference`, the operators `\|`, `&`, `^`, `-`, `is_subset`, `is_superset`, `is_disjoint`, `clone`, `==`, `default`, drop | the model of `HashMap` with `()` values, in the module `collections::set` of `runtime.rs`, to which `hash_model` redirects. The iterators of the set operations yield std's elements in std's order for the chosen orders of the two sets, with std's `size_hint`; each call of `next` scans the nodes of both, whose number symex knows | supported (this PR) | `hash_set_*`, `unsupported_hash_set_*` | rejected: as for `HashMap`, and the operators on elements whose `Clone` is written in the crate, which could observe the order; `shrink_to`, `try_reserve`. Needs `--incremental-bmc`: a set collected into a `Vec` that is then searched, whose length is symbolic |
| `HashMap` and `HashSet` with `BuildHasherDefault<H>` instead of `RandomState` (esbmc#13628), `H` a hasher of the crate or std's `DefaultHasher`; also `with_hasher` and `with_capacity_and_hasher` | the model of the two rows above, in the modules `hashed_collections` and `moving_hashed_collections`, which the driver takes if the crate names `BuildHasherDefault`. `hash_one` of the hasher is called wherever std's table calls it, for its panics; the hash itself is not used | supported (this PR) | `github_13628_*`, `hash_map_hasher_*`, `hash_set_hasher_*`, `hash_set_default_hasher_*`, `unsupported_hash_map_hasher_*`, `unsupported_hash_map_build_hasher` | the model finds a key by `==` and does not hash the entries again when the table grows. So `pure_call` walks the MIR that hashes a key and rejects a hasher that reads a static that can change, an address or an `any_*` value, calls through a pointer or allocates. Also rejected: a `BuildHasher` written in the crate and `hasher()`. The iteration order is any permutation, although it is fixed in std for such a hasher: a false alarm if the program depends on it |
| Growth of the table of a `HashMap` or `HashSet`: a pointer to an entry dangles, and its address differs, once `insert`, `entry`, `replace`, `extend`, `reserve` or `shrink_to_fit` moves the entries | in a crate with `unsafe` code or raw pointers the driver takes the module `moving_collections`, in which each entry has a box of its own; it is otherwise the same source, `collections.rs`. `Table` counts the room of hashbrown 0.17's table: `capacity_to_buckets`, `reserve_rehash`, `shrink_to`, and `erase` with its tombstones. When std's table would move, each entry goes to a new box and the old one is freed | supported (this PR) | `hash_map_growth_*`, `hash_set_growth_*` | false alarms, in tables with 16 entries or more: removing and inserting the same key again can count as using up room, and so can `HashSet::replace` after a removal; a rehash in the same buckets counts as a move of every entry. Z3 gives no verdict in 120 s if whether the table grows depends on a symbolic key |
| Reuse of a removed entry's bucket by a later entry of a `HashMap` or `HashSet` (esbmc#13681) | in `moving_collections`, `insert`, `entry` and `replace` of a key that is not present free the box of each removed entry and give its node a new one, so a pointer to a removed entry dangles once a new entry may be stored there | supported (this PR) | `hash_map_bucket_reuse_*`, `hash_set_bucket_reuse_*` | false alarms (`KNOWNBUG`): `entry` of an absent key counts as adding it, even if nothing is inserted (`hash_map_bucket_reuse_vacant_pass`); a pointer to a removed entry cannot be compared with one to an entry that stayed (`hash_map_bucket_reuse_compare_pass`), as for any freed memory. Nor can a program first find out by address which bucket was taken. Z3 gives no verdict if an entry is removed on a symbolic condition, as in the row above |
| `format!` with literal text and plain placeholders, in any order and repeated: `{}` of integers, `bool`, `char`, `str` and `String`, `{:?}` of integers and `bool`, and references to those (esbmc#13467) | the driver replaces the call of `alloc::fmt::format` in the MIR: a new buffer, one `Output::write` per text, one call of `Append::append` in `runtime.rs` per placeholder, and `String { vec }`; the row on its capacity below gives the order of the calls | supported (this PR) | `github_13467_*`, `format_*`, `unsupported_format_*` | for options see the row below; rejected: floats, and `{:?}` of `char` and text |
| `format!` placeholders with a constant width, an ASCII fill, an alignment, `+`, `#` or `0`, and `{:x}`, `{:X}`, `{:o}` and `{:b}` of integers | as in the row above; the driver decodes the options from the template and passes the `flags` and `width` of core's `FormattingOptions` as constants to `Append::append`, which follows core's `Formatter::pad` and `pad_integral` | supported (this PR) | `format_width_*`, `format_radix_*`, `format_hex_*`, `format_align_*`, `format_options_pass`, `unsupported_format_*` | for a precision and a width given by an argument see the rows below; rejected: another fill, `{:x?}`, and radixes of other types. Text of symbolic length needs `--incremental-bmc`, as without options; a symbolic `bool` or `char` does not |
| a constant precision (`{:.3}`) in `format!`, `write!`, `print!` for the types of the rows around it, and in `Formatter::pad` and `precision` (esbmc#13627) | the driver decodes the third field of `FormattingOptions` as it does `width` and passes it to `Append::append`. `append_text` counts the bytes of the first characters, and `Output::write_prefix` writes them as one piece: `code_assign2t` under a guard for each byte of the whole text, whose length bounds the loop | supported (this PR) | `format_precision_*`, `format_user_precision_*`, `format_derived_precision_*`, `string_write_precision_*`, `print_user_precision_*`, `unsupported_format_precision_*` | it truncates text, `bool`, `char` and `()`, in characters and before padding, and as in core integers and the `Debug` of text ignore it. The fields of a derived impl inherit it. For one given by an argument see the row below. Rejected: floats. Text whose bytes are symbolic gets a verdict, but not in a field of `{:#?}`, where the loop unwinds without bound; `write!` of it to a `String` that has to grow takes Z3 about 100 s |
| a width or precision given by an argument (`{:>w$}`, `{:.n$}`, `{:.*}`) in `format!`, `write!` and `print!` (esbmc#13627) | the driver replaces the call of `Argument::from_usize` in its block with that of `count` in `runtime.rs`: `code_assert2t` that the `usize` is at most 65535, then its `typecast2t` to `unsignedbv_type2t(16)`. `Append::append`, or the `Formatter` of an impl in the crate, takes this local in place of the constant | supported (this PR) | `format_width_{argument,choice}_*`, `format_precision_argument_*`, `format_count_{range,order}_*`, `format_user_count_*`, `string_write_count_*`, `print_count_*`, `unsupported_format_precision_argument` | the check runs where core's does, before anything is formatted. A width that symex does not know needs `--incremental-bmc`, as it bounds the padding loop and the size of the buffer; such a precision does not. Rejected: what a constant width or precision is rejected for (floats, a fill that is not ASCII) |
| `write!` and `writeln!` to a `String` with the placeholders of the three rows above, also through a generic `W: Write` | the driver replaces the call of `Write::write_fmt` in the MIR: one `extend_from_slice` per text and one call of `Append::append` in `runtime.rs` per placeholder, on `&mut (*string).vec`, then `Ok(())`. Each piece that core writes is appended on its own, so the buffer grows when and as much as std's | supported (this PR) | `string_write_*`, `unsupported_write_*` | rejected: other writers (`&mut String` as `W`, `dyn Write`, writers of the crate, `io::Write`). A symbolic integer takes Z3 up to a minute |
| `format!`, `to_string`, and `write!` to a `String` or a `Formatter`, of values whose type has a `Display`, `Debug`, `LowerHex`, `UpperHex`, `Octal` or `Binary` impl in the crate (esbmc#13627); `Formatter`'s `write_str`, `write_char`, `write_fmt`, `pad`, `fill`, `align`, `width`, `precision`, `sign_plus`, `sign_minus`, `alternate` and `sign_aware_zero_pad`; `fmt` of the types above called with that `Formatter` | core's `Formatter` and its methods are those of the same name in `runtime.rs`: `struct_type2t` with a pointer to the string's `Vec<u8>`, `flags` and `width`. The driver calls the impl once, tests the discriminant of its result, and skips the rest on `Err`; `format!` and `to_string` then panic. A `format!` with such a value writes to one `Vec`, as `write!` does | supported (this PR) | `format_user_*`, `string_write_user_*`, `to_string_user_*`, `unsupported_formatter_*` | rejected: `pad_integral`, floats, and code of core that reads a field of a `Formatter` |
| the capacity of the `String` of `format!`, and its bytes after the text | `Append` is generic over its output and runs twice: on a `Size`, which starts with core's `estimated_capacity` and follows alloc's growth piece by piece, then on a `Text`, a buffer with the constant length that the text cannot exceed. The text is then copied into the only allocation of the `String`, which has the capacity of the `Size` | supported (this PR) | `format_capacity_*`, `format_dangling_*`, `format_spare_capacity_fail`, `format_symbolic_{bool,char}_*` | std documents no capacity; it is that of the pinned toolchain. Nothing points into the buffer before `format!` returns, so that its earlier allocations cannot be observed |
| Functions nested in the body of a `BinaryHeap` or `VecDeque` method (`VecDeque::drain`'s `join_head_and_tail_wrapping`) | alloc's own MIR, admitted with the type's other items | supported (PR vrs/vecdeque-methods) | `vecdeque_drain_pass`, `vecdeque_drain_fail`, `vecdeque_drain_wrap_pass`, `vecdeque_drain_wrap_fail` | the nested function is lowered once per instantiation like any alloc item; the `VecDeque` methods of the Challenge 25 probe (`get`, `swap`, `insert`, `remove`, `rotate_*`, `make_contiguous`, `split_off`, `append`, `resize_with`, `truncate`, `drain`) already worked; `retain_mut` needs `--incremental-bmc` (the second loop's bound is symbolic) |
| `Rc<dyn Trait>`, `rc::Weak<dyn Trait>`, `Arc<dyn Trait>`, `Pin<Box<dyn Trait>>` and `Pin<Rc<dyn Trait>>` from the unsize coercion of a sized `T`, their upcasts, `Rc<RefCell<dyn Trait>>`, `Arc<Mutex<dyn Trait>>`, and any struct whose last field is a `dyn` value (`&S<T>`, `Box<S<T>>` to `S<dyn Trait>`); `size_of_val` and `align_of_val` of them | `rust_typet::tail_struct` with a `dyn` tail: a `struct_type2t` of the object's address and a 64-bit metadata word (tag, and the logarithm of the concrete type's alignment). A sized field is a `member2t` of a `dereference2t` through a struct of the sized fields; the tail's address is `add2t` of the offset the alignment gives (constant, or an `if2t` chain on it). `size_of_val` and `align_of_val` are a switch on the tag over constants from rustc's layouts | supported (this PR) | `rc_dyn_*`, `arc_dyn_*`, `rc_refcell_dyn_*`, `arc_mutex_dyn_*`, `pin_dyn_*`, `struct_dyn_tail_*`, `dyn_tail_align_*`, `box_struct_dyn_tail_drop_*`, `size_of_val_dyn_*`, `unsupported_rc_dyn_{self,from_box,from_raw}`, `unsupported_ref_dyn` | the pointer is 16 bytes, as in Rust, so `Vec<Rc<dyn Trait>>` allocates and indexes correctly; each coercion compares the tail's computed offset with its offset in the concrete struct and stops on a mismatch; the count updates, the drop by tag and the free (whose size is checked) are alloc's own bodies |
| structs whose last field is a slice or `str`, nested ones and those that end in a newtype of a slice: references and raw pointers to them, the unsize coercion of `&S<[T; N]>`, `Box`, `Rc` and `Arc` (`Rc<[T]>`, `Arc<Mutex<[T]>>`), drop glue, `size_of_val`, `align_of_val`; `*const [u8]` cast to such a struct of integers | `rust_typet::tail_struct` with a slice tail: a `struct_type2t` of the object's address and the length, as for `dyn`. A sized field is a `member2t` of a `dereference2t` through a struct of the sized fields; the tail is the slice at `add2t` of its constant offset. `size_of_val` is length times element size, plus the offset, rounded up at each level | supported (this PR) | `struct_slice_tail_*`, `size_of_val_slice_tail_*`, `slice_newtype_coerce_*`, `rc_slice_*`, `arc_mutex_slice_*`, `box_rc_slice_tail_drop_*`, `unsafe_slice_tail_cast_*`, `unsafe_str_tail_cast_*` | a borrow through a raw pointer checks every sized field and all `size_of_val` bytes, trailing padding included, of at most `isize::MAX`; a cast from a slice is accepted only if rustc places the fields in declaration order at the offsets ESBMC uses and a sized field has the struct's alignment |
| `Rc<[T]>`, `Arc<[T]>`, `Rc<str>` and `Arc<str>` allocated by alloc: `from` of a slice, an array, a `Vec`, a `Box<[T]>`, a `&str` or a `String`, `collect`, `make_mut`, `new_uninit_slice`, `new_zeroed_slice`; `Box::from` of a value, a slice or a `&str`, `Box::default` of a slice or `str`, `Box<str>::clone`, `Box<[T; N]>` from a `Box<[T]>` or a `Vec` | alloc's own bodies. Its casts between a slice pointer and one to an `RcInner<[T]>`, `ArcInner<[T]>` or `ManuallyDrop<[T]>`, also as a `NonNull`, are the `typecast2t` of a wide pointer: the address is cast, the length kept. The slice is `add2t` of 16. The copy of the elements is a `memcpy` for integers and a loop of `code_assign2t` for others, after the checks of `ptr::copy_nonoverlapping` (size, overlap, both ranges valid). `clone` and `default` of a `Box<str>`, for which rustc exports no MIR, are `boxed_str` of `runtime.rs` | supported (PR vrs/rc-arc-from-slice) | `{rc,arc}_from_slice_*`, `{rc,arc}_slice_from_owned_*`, `{rc,arc}_slice_collect_*`, `{rc,arc}_slice_make_mut_*`, `{rc,arc}_str_from_*`, `box_from_slice_*`, `box_from_value_*`, `box_from_fn_value_*`, `box_str_from_*`, `box_array_from_slice_*`, `boxed_slice_default_*`, `boxed_str_clone_*`, `vec_macro_boxed_str_*`, `unsupported_rc_from_slice_repr_align`, `unsupported_rc_from_box_repr_align` | rejected: elements, or a wrapper of the slice, that `repr(align)` aligns to more than 16 bytes, as rustc then places the slice where the C++ side does not. A symbolic length works for a copy of integers; other elements need a bound |
| `default` of `Arc<[T]>`, `Arc<str>` and `Arc<CStr>`, also of a `Pin` or a struct of them | alloc's own bodies, which share one static with interior mutability, `STATIC_INNER_SLICE`. It is the global `symbol2tc` of the row on mutable statics, assigned once at entry. Which statics of a library are needed is known only after the bodies are lowered, so the driver then lowers the program again. `rc_raw` also accepts, for an `Arc` or its `Weak` of a zero-sized `T`, a pointer 16 bytes into it (`same_object2t`). No irep2 extension | supported (PR vrs/arc-default-static) | `arc_default_*`, `unsafe_arc_default_*`, `unsafe_rc_from_raw_arc_default_fail`, `unsupported_arc_default_repr_align` | the counts are shared by all empty `Arc`s, as in std: two defaults see a count of 3. Releasing the static's own count fails at the `free`. Not checked: that `Arc::from_raw` of such a pointer names a type of the original alignment. Rejected: elements that `repr(align)` aligns to more than 16 bytes, which alloc allocates and the coercion to a slice rejects, as for `Rc`. Other statics of std stay rejected. A read of the padding of a static, this one included, is not reported (esbmc#14574) |
| `#[repr(align(N))]`: the address of a local, a static, a constant, a `dangling()` pointer, an empty `Vec`'s buffer or a heap object | rustc's alignment of each type, set as the `alignment` attribute of the object's symbol where it exceeds the natural one; the layout's alignment passed as the last argument of `malloc` and `realloc`, which symex gives the heap object, or assumes of it if it is symbolic or above 2^29; one empty static per alignment for a dangling pointer built from core's `Alignment` | supported (PR vrs/fix-12964-repr-align) | `repr_align_*`, `vec_empty_align_*`, `dangling_align_shared_fail` | a local or static is aligned as rustc aligns its type, whatever its size (`object_align_*`, esbmc#13032); so is a heap object as its layout asks (`github_14659_*`), except that in a crate without `unsafe` code every allocation is aligned at least as the lowered element of a `Vec` needs, and a `Box` as its lowered content does, where that is more than rustc's alignment (`Option<bool>`: 8) |
| `#[repr(packed)]` structs of alignment 1: size, field offsets, address, field reads and writes, arrays, `Vec`, boxes, fields of other types (esbmc#13033) | `struct_type2t` with `packed` set and the members at rustc's offsets; the driver already sent offsets, size and alignment, and an alignment below a field's identifies a packed struct | supported (this PR) | `github_13033_*`, `packed_*`, `unsupported_packed_*` | the address is unconstrained and a pointer to a field is checked for the field's alignment. IREP2's `packed` cannot express an alignment of N, so `repr(packed(N))` that lowers a field's alignment to N > 1 is `unsupported Rust local type`, as are packed structs holding a `()` or another type not laid out as in Rust, and unsized ones (`&S<dyn T>`) |
| recursive types: `struct Node { next: Option<Box<Node>> }`, `enum List`, mutual recursion, `&'a Node<'a>`, `*const Node`, `&[Node]`, `Rc`/`Weak` of the type itself, a tuple or array as the recursive pointee, `fn(&S)` in `S` | `pointer_type2t` to a `symbol_type2t` naming a type symbol, as the C frontend lowers `struct node *`; places read through the pointer keep the full `struct_type2t` | supported | `recursive_*`, `pointer_chain_pass`, `unsupported_recursive_growing`, `unsupported_recursive_member` | drop glue recurses over the data; a `for` loop over a slice of a recursive type needs `--incremental-bmc` or `--k-induction`; a type whose instances grow without end is rejected |
| `array::from_fn`, `<[T; N]>::map` and `clone` of an array of non-`Copy` elements (core's `try_from_fn` over `[MaybeUninit<T>; N]`, for any lowered `T`, also with drop glue); constants of type `MaybeUninit<T>` | core's own bodies. The constant `MaybeUninit::uninit()` (no byte of its memory is initialised) is the `uninit` aggregate, a `sideeffect2t` nondet of the `struct_type2t`; another constant is the `value` aggregate of its `T` | supported (this PR) | `array_from_fn_*`, `array_map_*`, `array_clone_*`, `maybe_uninit_constant_*`, `unsupported_maybe_uninit_constant_*` | an initialised `MaybeUninit` constant is accepted only when `T` is plain integer data without padding, or zero-sized: rebuilding any other as a `T` loses padding bytes and repairs invalid references |
| `<[T; N]>::each_ref` and `each_mut`, for any lowered sized `T` | core's own bodies; the transmute of `[*const T; N]` to `[&T; N]` (and `*mut` to `&mut`) is a copy, both being an `array_type2t` of the same `pointer_type2t` | supported (this PR) | `array_each_ref_*`, `array_each_mut_*`, `unsupported_transmute_pointer_array{,_closure}` | only in library bodies: in the crate the transmute stays rejected, as it may make a null or dangling reference |
| the lifetime of a local whose scope starts or ends on several MIR edges, in a crate with `unsafe`: bindings of or-patterns (`E::A(x) \| E::B(x)`), also with guards | `StorageLive` is a `code_decl2t` marked `#unscoped`, for which goto conversion schedules no `code_dead2t` at the end of a block; the `code_dead2t` of a `StorageDead`, marked too, ends every instance of the local in the frame | supported (this PR) | `github_13151_*`, `or_pattern_*`, `storage_loop_*` | before this, a jump between the arms declared the binding again and lost its value: valid assertions failed (esbmc#13151). A pointer to a local of an earlier loop iteration, read after a `break`, was not reported as dangling |
| a reference or box to a `dyn` whose vtable is that of another trait, of the same concrete type: another trait, a subtrait, or another instance of a generic trait | the tag numbers each (`dyn` type without auto traits, concrete type) pair; the assertion is that of the row on references and boxes to a `dyn`. `dyn_upcast` maps each tag of the source to the target's by the concrete type, from the tables of both `dyn` types; in a pointer to a struct with a `dyn` tail it keeps the alignment above the tag | supported, except the cases under Notes (this PR) | `dyn_vtable_*` | auto traits do not count (`dyn_vtable_same_type_pass`). Raw pointers and structs with a `dyn` tail are in the next row |
| a raw pointer or `NonNull` to a `dyn`, and any pointer to a struct with a `dyn` tail (also in `Rc` and `Arc`), whose vtable is that of another trait | the same assertion, for a raw pointer only `vtable == tag` for one of the tags; behind a struct, the tag is compared together with the alignment of its concrete type in the bits above, or alone if the tail starts at the same place without that alignment (`ManuallyDrop<dyn T>`), as such a pointer may be read from one to the `dyn` | supported (this PR) | `dyn_vtable_{raw,non_null,tail,rc,arc,transparent}_*`, `dyn_vtable_upcast_invalid_fail` | a raw pointer may still be null or dangle (`dyn_vtable_raw_dangling_pass`). False alarms (`KNOWNBUG`, on master too): a pointer to a `dyn` read from one to such a wrapper (`dyn_vtable_unwrapped_pass`), and one to a struct whose tail moves with its alignment read from one to the `dyn` (`dyn_vtable_tail_from_dyn_pass`). Not reported: a struct with a `dyn` tail that is misaligned or dangles. False alarm, on master too: a reference or `Rc` to such a struct read through a pointer cast that changes the auto traits of its `dyn` (`incompatible base type`) |
| `String::from_utf16`, and with `str_from_utf16_endian` `from_utf16le`, `from_utf16be` and their `_lossy` forms | alloc's bodies, for which rustc exports no MIR, from `runtime.rs`; `FromUtf16Error(())` is a `constant_struct2t` the driver builds. `align_to`, `decode_utf16` and `push` are rustc's MIR | supported (PR vrs/string-from-utf16) | `string_from_utf16_*`, `string_from_utf16be_*`, `string_from_utf16le_*` | core's checks of `align_to` (alignment, `from_raw_parts`) stay. The little-endian forms need `--incremental-bmc` for an even length if the alignment of the bytes is unknown, as `align_to` then branches on the address (`from_utf16le_lossy` has no verdict within 60 s); with a known one, as in `#[repr(align(2))]`, plain BMC ends (`string_from_utf16le_lossy_*`). `from_utf16_lossy` already worked (`string_from_utf16_lossy_*`) |
| `{:?}` and `{:#?}` in `format!`, and `write!` to a `String` or a `Formatter`, of a derived `Debug` impl; `Formatter`'s `debug_struct` and `debug_tuple` with `field`, `finish` and `finish_non_exhaustive`; core's and alloc's impls for `Option`, `Result`, tuples, `()`, `Box`, `Rc` and `Arc` (esbmc#13627) | core's builders are those of the same name in `runtime.rs`: `struct_type2t` with a pointer to the `Formatter`, the `fmt::Result` and whether there was a field. Each `&dyn Debug` argument is a temporary cast in the same body, so the driver undoes the cast and calls `field::<T>` (`expand_debug`); the arrays of the derived impls with more than 5 fields become one local for each element. Core's `PadAdapter` is a depth in the `Formatter`: it indents after a newline and, by the length of the output when it was made, before its first text | supported (this PR) | `github_13627_derived_*`, `format_derived_*`, `format_debug_*`, `format_builder_*`, `to_string_debug_field_*`, `format_builder_dyn_*`, `unsupported_format_derived_float` | rejected: fields of floats, a `&dyn Debug` in a variable, and code of core that reads a field of a builder |
| `{:?}` of `str`, `String` and `char`, with core's escapes, in `format!`, `write!` and derived `Debug` impls (esbmc#13627) | `Append` of `runtime.rs` with the style `?`. An escape is written to the end of a 10-byte array at constant indices, then appended as one piece, as are the characters between two escapes, so that the `String` grows as in std. core's `is_printable` and `is_grapheme_extended` have neither MIR nor tables in the exported metadata: `escapes.rs` lists the 905 ranges, lowered to `and2t`/`or2t` of unsigned `lessthanequal2t`, without a branch or an array | supported (this PR) | `format_debug_{str,char,unicode,options,text_capacity,char_any,char_symbolic,str_symbolic}_*`, `format_derived_text_*`, `format_derived_text_pretty_*`, `string_write_debug_text_*`, `string_write_debug_char_symbolic_*`, `to_string_debug_text_*`, `unsupported_char_escape_debug` | text whose length symex does not know unwinds without bound, as with `{}`. A symbolic `char` written to a `String`, also as a field of a derived impl, is out of reach of Z3 (60 s). `escape_debug`, `escape_default` and `escape_unicode` called by the crate are rejected |
| `{:?}` and `{:#?}` of arrays, slices, `Vec`, `VecDeque`, `LinkedList`, `BinaryHeap`, `BTreeSet` and the iterators of a `BTreeMap`, in `format!`, `write!` and derived `Debug` impls; `Formatter`'s `debug_list` and `debug_set` with `entry`, `entries`, `finish` and `finish_non_exhaustive` (esbmc#13627) | core's and alloc's impls are rustc's MIR. `DebugList` and `DebugSet` are those of the same name in `runtime.rs`, around one `DebugInner`: `struct_type2t` with a pointer to the `Formatter`, the `fmt::Result` and whether there was an entry. `expand_debug` calls `entry::<T>` for a `&dyn Debug` cast in the same body, as it does `field` | supported (this PR) | `format_debug_{array,slice,vec,nested,vec_deque,linked_list,binary_heap,btree_set,btree_keys}_*`, `format_debug_list_*` (`format_debug_list_text_*` for text and `char`), `format_derived_list_*`, `format_builder_{list,set}_*`, `format_builder_list_{empty,pretty,error_entries}_*`, `format_builder_reused_list_*`, `string_write_debug_list_*`, `unsupported_format_debug_list_float` | the pieces are core's, so the `String` grows as in std, and `entries` takes every element, also after an `Err`. Rejected: elements of floats. A list of symbolic length needs `--incremental-bmc`, and Z3 gives no verdict for one (`format_debug_list_length_*`, pinned to Bitwuzla) |
| `{:?}` and `{:#?}` of `BTreeMap`, `HashMap`, `HashSet` and the iterators of `iter()`, `keys()` and `values()` of the hash tables, in `format!`, `write!`, `to_string` and derived `Debug` impls; `Formatter`'s `debug_map` with `entry`, `key`, `value`, `entries`, `finish` and `finish_non_exhaustive` (esbmc#13627) | `DebugMap` is that of the same name in `runtime.rs`: `struct_type2t` with a `DebugSet`, which has the same brackets, and whether a key waits for its value. `expand_debug` calls `entry::<K, V>`, `key::<K>` or `value::<V>`. alloc's impl for `BTreeMap` is rustc's MIR; those of the hash tables are in `collections.rs`, and `formats_itself` finds them through `model_instance` | supported (this PR) | `format_debug_btree_map_*`, `format_debug_hash_*`, `format_builder_map_*`, `format_derived_map_*`, `string_write_debug_map_*`, `to_string_debug_map_*`, `unsupported_format_debug_map_float`, `unsupported_format_debug_hash_drain` | core's three assertions on the order of `key`, `value` and `finish` are kept, and like core's are not checked after an `Err`. A hash table is written in the order of its iterators, which is any permutation. Rejected: values of floats and the other iterators of the hash tables (`drain`, `into_iter`, `union`, ...). Out of reach: the text of a hash table with two or more entries (no verdict in 120 s, or out of memory) |
| `{:?}` and `{:#?}` of `RefCell`, `OnceCell`, `LazyCell`, `OnceLock` and `LazyLock`, also in `print!` and `dbg!`; `format_args!` of a literal passed to a method of `debug_struct`, `debug_tuple`, `debug_list`, `debug_set` or `debug_map` | std's own MIR. It passes `format_args!("<borrowed>")` or `("<uninit>")` as a `&dyn Debug` when there is no value to show. `expand_literals` makes that `fmt::Arguments` a `format::Literal` of `runtime.rs`, a `struct_type2t` of the `&str`, and `expand_debug` then calls `field::<Literal>`. No irep2 extension | supported (this PR) | `format_debug_ref_cell_*`, `format_debug_{once,lazy}_{cell,lock}_*`, `format_debug_literal_*`, `print_ref_cell_*`, `dbg_ref_cell_*`, `unsupported_format_args_{debug,named}`, `unsupported_format_named` | the text ignores the width, the precision and the fill, as in core. Only an inherent constructor of `fmt::Arguments` counts: a function of the crate may be called `from_str` too. Rejected: `format_args!` with a placeholder left at run time, or used more than once. Printing a cyclic `RefCell` recurses without end, as natively: no verdict |
| `print!`, `println!`, `eprint!` and `eprintln!` of what `format!` takes: values with a `Display`, `Debug` or radix impl in the crate, text, collections; and, in a crate without `unsafe` code, of any derived `Debug` impl or library type whose contents are scalars, floats included, or such types | `_print` is the `format!` of the arguments that can have an effect: the impls write to a `Vec<u8>` that `printed` in `runtime.rs` drops, after a panic with std's message if one returned an `Err`. A value that only std's own and derived impls format is not lowered (`formats_silently`). In a crate with `unsafe` code nothing is left out: a scalar or `&str` is copied through its reference, which adds the checks of a read | supported (this PR) | `print_user_*`, `print_derived_*`, `print_boxed_user_*`, `print_marked_derived_*`, `print_nested_*`, `print_symbolic_length_*`, `print_pointer_*`, `print_invalid_*`, `print_uninit_*`, `print_dangling_str_*`, `unsupported_print_*` | before, `println!` of an invalid `bool`, uninitialised memory or a dangling `&str` read SUCCESSFUL (`print_invalid_scalar_fail`, `print_uninit_fail`, `print_dangling_str_fail`), and so did one with a width or precision above 65535 given by an argument, which panics (`print_count_*`). Only an impl made by the standard `derive` counts as derived, not one that is marked `#[automatically_derived]`. Not reported: a stack overflow from printing a very long list, and uninitialised bytes of a `str`. Rejected: a `&dyn Debug` other than those of the next row, `Cell` and `RefCell`, and what `format!` rejects in a crate with `unsafe` code, such as derived impls with floats |
| `dbg!`, and a `&dyn Debug` cast from one type and used only as one argument of a formatting macro | `expand_debug_arguments` undoes the cast to `&dyn Debug` that `dbg!` makes: `Argument::new_debug::<&dyn Debug>` becomes `new_debug::<&T>`, and the temporaries between the two get the type they then have. The call is then lowered as `eprintln!` with `{:#?}`, and the values are returned by ordinary MIR | supported (this PR) | `dbg_*`, `print_debug_object_*`, `print_dyn_variable_*` | the impl for `dyn Debug` only calls that of `T`, so the same code runs with the same options. The source line and the text of the expression are not modelled, like all output. Any other `&dyn Debug` is called by its tag. Rejected: what `eprintln!("{:#?}", x)` rejects, such as `RefCell`. `dbg!` in an `async fn` whose future is dropped is rejected too: the drop body keeps the locals of the cast without the call. `dbg!` always formats with `{:#?}`, so a derived impl around text whose length symex does not know may not end, as with `format!` |
| `esbmc::loop_invariant(\|\| condition)` right before a loop of the crate, checked with `--loop-invariant-check` | `rust_opt::loop_invariant`: a call of the closure on a copy of its environment (`code_function_call2t`) and `__ESBMC_loop_invariant` of the result; the shared pass repeats the call at each check. Nothing is emitted unless an invariant option is on. No irep2 extension | supported (PR vrs/loop-invariant) | `loop_invariant_*`, `unsupported_loop_invariant_fn` | one call per loop, an earlier one is dropped with a warning; a closure that may write memory is rejected; a loop that may free memory, or writes through a pointer the havoc cannot follow, is unwound, with a warning; a slice reference or an enum that the loop reassigns gives a false alarm |
| `esbmc::requires(\|\| condition)` and `esbmc::ensures(\|result: &T\| condition)` at the start of a function, with `--enforce-contract` and `--replace-call-with-contract` | The driver makes each clause a function of the parameters (and the result) out of the MIR that builds its closure (`clause_body`). `rust_opt::requires_` and `ensures`: a call of it (`code_function_call2t`), then `__ESBMC_requires` or `__ESBMC_ensures` of the result. The contract pass repeats the call with the arguments, and the result, of each call it checks or replaces. Nothing is emitted without a contract option. No irep2 extension | supported (this PR) | `contract_*`, `unsupported_contract_*` | enforcing assumes `requires` and covers only the calls reached from `main`. Rejected: a clause after other code, one that may write memory or that reads a dropped parameter, a crate that may read uninitialised memory, and replacing a function that may write memory or whose result is not plain data. No `old`, no `assigns` |
| an immutable `static` read by a contract clause, a loop invariant or a function whose calls its contract replaces | no new construct: `may_write_memory` no longer counts the store of the initializer that precedes each borrow of a static (`code_assign2t` to its global), if the static is `read_only` | supported (this PR) | `contract_clause_static_*`, `contract_static_replace_*`, `loop_invariant_static_*`, `unsupported_contract_replace_{static_fn_pointer,static_reference,unsafe_write}` | sound as the store never changes the memory. Still rejected: a clause or function that may write a static (an atomic, also through `static R: &AtomicU32`, or a `static mut`), and one that reads a static of size 0, which has no read-only allocation |
| `concat` and `join` of slices of strings (any `Borrow<str>`), slices, arrays and `Vec`s; `copy_from_slice` of `MaybeUninit`s | alloc's own MIR, with its overflow and bounds panics. `join` of strings copies `MaybeUninit<u8>`s, a `union_type2t`: the checked element loop of `ptr::copy_nonoverlapping`, `code_assign2t` through a `dereference2t` for each | supported (this PR) | `slice_concat_*`, `slice_join_*`, `core_uninit_copy_*` | an uninitialised element may be copied and stays uninitialised (`core_uninit_copy_read_fail`). A `Borrow` impl whose second answer is longer than its first panics, as in std (`slice_join_borrow_grows_fail`). A string whose length symex cannot fold, such as one held in a `Vec` or chosen by a nondet value, gets no verdict: the copy loop is unwound without bound, as for `push_str` and `String::clone` before. The deprecated `connect` and core's other copies of `MaybeUninit`s are rejected; `rotate_left` has a row of its own |
| `str::replace`, `replacen`, `repeat`, `to_ascii_uppercase` and `to_ascii_lowercase`; `[T]::repeat`; `[u8]::to_ascii_uppercase` and `to_ascii_lowercase` | alloc's own MIR (`str_builder_item`). `repeat` copies the buffer onto its own tail with the checked copy of `ptr::copy_nonoverlapping`: the non-overlap `code_assert2t`, then `code_assign2t` through a `dereference2t` for each element, or `__ESBMC_memcpy` for integers. `replace` of a `char` makes an `ascii::Char` from a byte with a `transmute`: a `code_assign2t` of the discriminant, as core has checked the range | supported (this PR) | `str_replace_*`, `str_replacen_*`, `str_repeat_*`, `slice_repeat_*`, `str_to_ascii_case_*`, `slice_to_ascii_case_*`, `unsupported_str_replace_string`, `unsupported_str_to_uppercase` | an uninitialised element may be repeated and stays uninitialised (`slice_repeat_uninit_fail`). Plain BMC gives no verdict when symex cannot fold a length: a symbolic count of `repeat`, a text chosen by a nondet value, and any `char` pattern unless both it and the replacement are one ASCII character. `--incremental-bmc` decides small cases (`str_replace_char_*`). Rejected: a `&String` as the pattern, as in `find`, `to_uppercase` and `to_lowercase` |
| validity of the two values that `mem::swap` exchanges (`Cell::swap`, `RefCell::swap` and library code that calls it included) | the `rust_opt::valid_value` assertion of the rows above on `*x` and on `*y`, before the overlap check and the three assignments. No irep2 extension | supported (this PR) | `mem_swap_invalid_*`, `mem_swap_valid_types_pass`, `cell_swap_invalid_*`, `refcell_swap_invalid_fail` | in a crate with `unsafe` code. Core's `typed_swap_nonoverlapping` requires both to be values of `T`. Types whose layout is not rustc's are checked too (`mem_swap_invalid_payload_*`): a pointer to a field reaches the value. `ptr::swap` copies bytes, so it is not checked, nor are the bytes of a `MaybeUninit` (`mem_swap_invalid_untyped_pass`) |
| validity of a value read through a pointer, reference or box (`*p`, `ptr::read`, `mem::replace`, `ptr::read_volatile`), of a type whose layout is not rustc's (`Result<char, String>`, `enum E<'a> { A(char), B(&'a u32) }`) | the `rust_opt::valid_value` assertion of the rows above, before the read. No irep2 extension | supported (this PR) | `validity_layout_*` | in a crate with `unsafe` code. The crate cannot cast a pointer to such a type, but one to a field reaches the value. A `HashMap` points at its entries, so moving it checks none of them (`validity_layout_map_pass`), but an entry overwritten with an invalid value is reported, a false alarm as std does not read it, where the model's `len` reads the tag of a slot, which may be a niche of the entry, and where a growing table moves its entries. A finished future that has dropped a captured box is no value either (`validity_layout_coroutine_fail`) |
| `#[global_allocator]` | `System`, std's default, lowers like a crate without the attribute. Any other type is rejected (`own_global_allocator` in the driver finds it in the functions that the attribute expands to). No irep2 extension | supported (`System`, this PR), rejected (others) | `global_allocator_system_*`, `unsupported_global_allocator`, `unsupported_global_allocator_{in_function,named_system}` | the functions that the attribute generates are not `unsafe` or exported code of the crate (`global_allocator_system_{print,extern}_*`). alloc's allocations are lowered as `malloc` and never call the crate's allocator, so on master an assertion about what it does (a count, a refused size) read SUCCESSFUL although it fails natively. Calling it instead would not be exact either: the models of `HashMap`, `HashSet` and `format!` do not allocate as std does |
| `to_string` of integers, `bool`, `char` and references to `&str` (`&&str`, ...), also through `T: ToString`, `ToString::to_string` as a function and `map` | alloc's own MIR for `char` and the references (`specialized_to_string` in the driver). For an integer or `bool`, whose text has a symbolic length that alloc's copy would unwind without bound, and whose digits come from core's `_fmt`, which has no MIR, `specialized_to_string` of `runtime.rs`: the text of `format!` in room for the longest one, then a `String` with alloc's capacity | supported (this PR) | `to_string_{integer,wide,limits,128,capacity,bool,char,generic,map}_*`, `unsupported_to_string_float` | the capacity is alloc's: the length for an unsigned integer or `bool`, the most digits (and one for the sign of a negative value) for a signed one. A loop over text of a symbolic length has no bound, as for `format!`. Rejected: floats, `format_args!` |
| code of the crate that runs without a call from `main`: before it or after it (`.init_array`, `.fini_array`, assembly, `Termination::report`, and `Debug` or `Drop` of an error that `main` returns), or in place of a library function (`#[no_mangle] fn malloc`) | rejected by the driver once lowering has succeeded (`runs_outside_main`). No irep2 extension | rejected (this PR); other exported symbols, sections and results of `main` supported | `unsupported_link_section_*`, `unsupported_assembly_*`, `unsupported_library_symbol_*`, `unsupported_main_result_*`, `exported_symbol_*`, `main_result_*` | each read SUCCESSFUL on master although it fails natively. A library symbol is one that a library crate declares `extern` (std's `libc` declares most of C's), that rustc or LLVM calls (`fmodf`, `bcmp`, `sincos`), or that starts with `__`. Conservative: `abs` or `time` is rejected although std may never call it, `asm!` also in a function that is not compiled, and a result of `main` also when the handwritten impl is of an unrelated type |
| `io::Write` of `Vec<u8>` and `&mut [u8]` (`write`, `write_all`, `flush`), `io::Read` of `&[u8]` (`read`, `read_exact`, `read_to_end`, `read_to_string`, `by_ref`) and its `BufRead` (`fill_buf`, `consume`, `read_until`); `write_all`, `read` and `read_exact` of `VecDeque<u8>`; `read_exact` and `write_all` of impls in the crate; `io::Error` from an `ErrorKind` or an `errno`, `kind`, `raw_os_error`; `String::try_reserve` | std's own MIR (`io_item` in the driver). `io::Error` is std's struct of one `pointer_type2t` that holds a tag and the kind or `errno`: `typecast2t` of a `constant_int2t` or of the encoded `usize`; std's constant errors point to a global `SimpleMessage`. The `match` of an `errno` to its `ErrorKind`, which has no exported MIR, has an arm for each `errno` that the driver's own std maps. `try_reserve` is in `runtime.rs`. No irep2 extension | supported (this PR) | `io_*`, `string_try_reserve_*`, `unsupported_io_*` | `NonNull::without_provenance` stays rejected in the crate. Rejected: `Error::new` and `other`, `last_os_error`, `{:?}` and `{}` of an `io::Error`, `read_line`, `lines`, `bytes`, `take`, `chain`, `Cursor`, `io::copy`, `write!` to a `Vec<u8>`, vectored writes, `dyn Read` and `dyn Write`, the standard streams, files |
| `std::process::exit` and `std::process::abort`, also as `fn` pointers and `Fn` values; `ExitCode::from`, `==` and `clone` | `exit`: `code_assume2t(false)`, after its argument is evaluated. `abort`: `code_assert2t(false)` and `code_assume2t(false)`, as for the `abort` intrinsic. As values they are functions of `runtime.rs` that make the call. `ExitCode`: std's own MIR, a `struct_type2t` around a `u8`. No irep2 extension | supported (this PR); `process::id` and `Command` rejected | `process_exit_*`, `process_abort_*`, `exit_code_from_*`, `unsupported_process_id`, `unsupported_process_exit_thread_local`, `reject_exit_memory_leak` | a run that exits has not failed, whatever its status, as for an `Err` from `main`. Kani reports `exit` as a failed check. No destructor in a frame runs (`process_exit_drop_pass`). `exit` does run the destructors of thread-locals and the functions given to `atexit`: both stay rejected. What is allocated at `exit` is no leak, as in C; `--exit-memory-leak`, which asks for that check, is rejected |
| `ManuallyDrop::drop` (also of a slice, `str` or `dyn`) and `ManuallyDrop::take` | core's own bodies. Before a `drop` in the crate, the `rust_opt::valid_value` assertion of the rows above on `&(*slot).value.0`, a `&mut T`: the value must be live and aligned even if no drop glue reads it. `take` asserts it on the value and is an assignment | supported (this PR) | `manually_drop_drop_*`, `manually_drop_take_*`, `unsupported_manually_drop_*` | a second `drop` or `take`, or a use after either, is reported where it uses freed memory or frees it again. For a value that owns no memory it is not undefined behaviour and runs the destructor again, as natively. Rejected: both as `fn` pointers, and `drop` of a struct that ends in a slice or `dyn`. A `drop` without glue of a value in an immutable static is accepted; Miri reports it under Stacked Borrows, not under Tree Borrows |
| `{}`, `{:?}`, the radix formats and `to_string` of a `dyn Error`, `dyn Display`, `dyn Debug`, `dyn LowerHex`, `dyn UpperHex`, `dyn Octal` or `dyn Binary`, and of a `dyn` of a crate trait with such a supertrait, also in `print!`, `dbg!`, derived `Debug` impls and the methods of `debug_struct`, `debug_tuple`, `debug_list`, `debug_set` and `debug_map`; upcasts to `&dyn Display` and `&dyn Debug` (esbmc#13627) | the existing dyn `struct_type2t` `{void *data; u64 vtable}` and dispatcher, whose cases call the impl in the crate, core's or alloc's MIR, or `format::forward` of `runtime.rs`. A builder gets `field::<dyn Debug>` if `expand_debug` cannot undo the cast. No irep2 extension | supported (this PR) | `format_dyn_*`, `format_builder_{dyn,list_dyn,map_dyn}_*`, `box_error_to_string_*`, `box_error_from_text_*`, `box_error_unwrap_*`, `error_source_*`, `print_dyn_*`, `print_debug_object_twice_*`, `dbg_dyn_*`, `dbg_async_*`, `unsupported_format_dyn_{float,nested}` | each impl is called once per placeholder, and its `Err` is tested as for the type itself. A `&dyn Debug` is still panic metadata in the functions of core that pass it to `unwrap_failed`. Rejected: a `dyn` to which the crate coerces a type that cannot be formatted (`f32`), a `&dyn Display` cast to `dyn Display`, `dyn Pointer` and `dyn Write`. With a tag that is not constant, symex also enters the case of a type that holds text, whose length is then unbounded: plain BMC does not end, `--incremental-bmc` decides it |
| `Display` of `ParseIntError`, `TryFromIntError`, `ParseBoolError`, `Utf8Error`, `FromUtf8Error`, `FromUtf16Error`, `CharTryFromError`, `BorrowError`, `BorrowMutError`, `fmt::Error` and the error that `From<&str>` and `From<String>` put in a `Box<dyn Error>` (also its `Debug`) | rustc exports no MIR for them. The bodies are those of the library, in `errors` of `runtime.rs`; for the two of alloc that format a private field, the driver builds them with `BodyBuilder` | supported (this PR) | `error_display_*`, `box_error_from_text_*`, `local_alloc_error_*`, `unsupported_error_display_parse_char` | the texts are those of nightly-2026-05-01, compared with the compiled library by the native oracle, but for the two that no fixture reaches: `Zero` and `NotAPowerOfTwo` of `ParseIntError`. Rejected: the other errors (`ParseCharError`, whose kind is private) |

## Kani suite

Snapshot of `model-checking/kani` `tests/kani` (701 files). Each
`#[kani::proof]` harness is renamed to `main`; `kani::any()` on a supported
scalar becomes `esbmc::any_<type>()` and `kani::assume` becomes
`esbmc::assume`. Harnesses using other Kani APIs are not adapted.

| Outcome (per harness) | master | this PR |
|---|---|---|
| adapted | 603 | 603 |
| verdict matches Kani | 2 (0.3%) | 22 (3.6%) |
| matches with Kani's unwind bound (`--incremental-bmc --unwind 20`) | 0 | 4 (0.7%) |
| verdict differs (Kani `fixme` test) | 0 | 1 (0.2%) |
| rejected by the frontend (`unsupported Rust ...`) | 225 (37.3%) | 263 (43.6%) |
| rejected by rustc (unstable features, `unsafe`, missing `any_*`) | 376 (62.4%) | 313 (51.9%) |
| not adapted (other Kani APIs, no plain harness, `main` clash) | 531 | 531 |

Matching harnesses: `ArithOperators/{main,div_fail,div_zero_fail,rem_fail,rem_zero_fail}`,
`ArithEqualOperators`, `BitwiseArithOperators/{main,bool}`,
`BitwiseEqualOperators`, `BitwiseShiftOperators/main`, `Bool-BoolOperators`,
`EQ-NE`, `LT-GT-LE-GE`, `IfElseifElse_{NonReturning,Returning}`,
`Match/match_bool`, `Parenths`, `Scopes_{NonReturning,Returning}`,
`i32-Unary-`, plus two empty harnesses (`Stubbing/trait_methods`,
`TargetFeatures`). The four `Loop{Loop,While}_NonReturning` harnesses need
their `#[kani::unwind]` bound. `Unwind-Attribute/fixme_lib.rs` asserts
`1 == 2`; ESBMC reports the violation, which is the correct verdict.

Main rejection causes: unsupported local types (243 harnesses: structs,
arrays, references, `Box`/`Vec`, floats, atomics, 128-bit integers) and
calls (20, mostly user-defined functions).

The user-call increment (item 3 below) was measured with a narrower
adaptation (files with exactly one harness and only `u8` `kani::any()`; 321
files): `FunctionCall_ImplicitReturn` now verifies, and call rejections fell
from 8 to 1. The table above predates it and has not been re-measured with
both increments merged.

The references increment (item 4 below) was measured with a per-harness
adaptation that also strips `#[cfg(kani)]` and keeps files whose harness is
named `main`, but drops any harness still using another `kani::` API after
the `any`/`assume` rewrite: 610 harnesses, Bitwuzla, 60 s each. Master
(user calls and signed arithmetic merged) against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 27 (4.4%) | 28 (4.6%) |
| verdict differs (`Stubbing/stub_harnesses`: needs `#[kani::stub]`) | 2 (0.3%) | 2 (0.3%) |
| timeout (`Loop*_NonReturning`: need their unwind bound) | 4 (0.7%) | 4 (0.7%) |
| rejected by the frontend | 255 (41.8%) | 254 (41.6%) |
| rejected by rustc | 322 (52.8%) | 322 (52.8%) |

`Pointers_Basic/main` now verifies. `Assert/bool_ref` gets past its `&bool`
local and is rejected at `<&bool as PartialEq>::eq`; `Intrinsics/black_box`
is rejected at a zero-sized `&()` aggregate. `tests/kani/Refs` builds a
`BTreeMap` and stays rejected. Kani's suite has few scalar-reference
harnesses; most reference uses sit behind structs, slices or `Box`.

The tuples and structs increment (item 5 below), same 610 harnesses and
method, master (references merged) against this PR: verdicts matching Kani
stay at 28 (4.6%); frontend rejections stay at 255, but their causes move.
`unsupported Rust local type` falls from 243 to 230. 13 harnesses now stop
at a struct constant (11 in `Stubbing/stub_method_type_parameter`, plus
`Structs/const_struct_layout_order`), mostly unit-struct values that MIR
passes as zero-sized constants. `Closure/tupled_closure`,
`PhantomData/phantom_data` and `Intrinsics/black_box` stop at a library or
generic call. Struct constants, `impl` methods and `#[derive(PartialEq)]`
comparisons are what the `Structs` harnesses need next.

The arrays increment (item 6 below) re-implements the per-harness
adaptation as a script (each `#[kani::proof]` fn renamed `main`,
`#[cfg(kani)]` and `#[kani::proof]`/`#[kani::unwind]` stripped, typed
`kani::any()` on a scalar and `kani::assume` rewritten, harnesses still
naming `kani::` or clashing with a `main` dropped). It yields 538 harnesses,
not 610, and ran under Z3 (Bitwuzla could not be built in that run), 60 s and
6 GB each, so the numbers below are not comparable with the tables above;
master was re-measured with the same script:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 26 (4.8%) | 27 (5.0%) |
| verdict differs (`Unwind-Attribute/fixme_lib`, see above) | 1 (0.2%) | 1 (0.2%) |
| resource-limited (`Loop*_NonReturning`: need their unwind bound) | 4 (0.7%) | 4 (0.7%) |
| rejected by the frontend | 213 (39.6%) | 212 (39.4%) |
| rejected by rustc | 294 (54.6%) | 294 (54.6%) |

`BinOp_Offset/main_fail` (an out-of-bounds index into `[[u64; 1]; 1]`) now
fails with `index out of bounds`, as Kani expects. The `Array/*` harnesses
get past their array locals and stop at `assert_eq!` (its `fmt::Arguments`
local), `kani::any()` on an array, enums or `.len()`; `Static/*` and
`CodegenStatic/*` stop at array or struct constants.

The `assert_eq!` increment (item 7 below), same 538 harnesses, script and
limits, master (arrays merged) against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 27 (5.0%) | 32 (5.9%) |
| verdict differs (`Unwind-Attribute/fixme_lib`) | 1 (0.2%) | 1 (0.2%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.7%) | 4 (0.7%) |
| rejected by the frontend | 212 (39.4%) | 207 (38.5%) |
| rejected by rustc | 294 (54.6%) | 294 (54.6%) |

New matches: `Array/array_init/{init_int,mutate_array}`,
`ConstEval/limit/check_eval`, `DerefCopy/check_deref_copy` and
`Slice/const_subslice/check_element_ref` (named `&u8`/`&u32` constants
into constant slices, read as 2 and 30, as in Rust). Two
`BitwiseShiftOperators/shift_neg_vals` harnesses and one `Static` harness
now stop later, at a library or generic call.

The enums increment (item 9 below) uses a new adaptation script, so its
numbers are not comparable with the tables above; master was re-measured
with it (`assert_eq!` merged). One copy per `#[kani::proof]` fn: that fn is renamed `main` and the
other harness fns of the file are removed; `#[cfg(kani)]`,
`#[kani::proof]` and `#[kani::unwind]` are stripped and doc comments become
plain comments; `kani::any::<T>()`, `let x: T = kani::any()` on a scalar `T`
and `kani::assume` are rewritten. A harness whose own body (attributes
included) still names `kani::`, or whose file defines a `main` that is not a
harness, is dropped. The expected verdict is FAILED when the file contains
`kani-verify-fail`, otherwise SUCCESSFUL. 725 harnesses, Bitwuzla, 60 s and
6 GB each, 2 at a time:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 37 (5.1%) | 41 (5.7%) |
| verdict differs (`Unwind-Attribute/fixme_lib`, 2 harnesses) | 2 (0.3%) | 2 (0.3%) |
| resource-limited (`Loop*_NonReturning`: timeout or solver out of memory) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 234 (32.3%) | 230 (31.7%) |
| rejected by rustc (unstable features, `unsafe`, other Kani APIs outside the harness) | 445 (61.4%) | 445 (61.4%) |

New matches: `Enum/{min_offset,neg_discriminant,one_two,variants_multiple_len_2}`.
Twenty more harnesses get past their enum locals and stop later: at
`Option`/`Result` methods and derived trait calls (`Enum/niche_many_variants`,
`Invariants/niche_opt`, `MemReplace`, `Array/array_64`, `Cast/main`, ...) or
at enum and struct constants (`Enum/variants_single_len_1_fields_arbitrary_*`,
`Array/array_init/*`). `assert_eq!`'s `AssertKind` local is now a
representable enum, so its panic-metadata check runs before the type table.

The `impl` methods increment (item 10 below) re-implements the enums
increment's adaptation as described above (725 harnesses, same counts) and
ran it under Z3, 60 s and 6 GB each, 2 at a time (Bitwuzla could not be built
in that run); master (enums merged) was re-measured the same way:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 42 (5.8%) | 44 (6.1%) |
| verdict differs (`Unwind-Attribute/fixme_lib`, 2 harnesses) | 2 (0.3%) | 2 (0.3%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 230 (31.7%) | 228 (31.4%) |
| rejected by rustc | 447 (61.7%) | 447 (61.7%) |

New matches: `Enum/niche_many_variants/{check_niche_data_ful,check_niche_no_fields}`.
`check_niche_zst_struct` and `PhantomData/phantom_data` now stop at a later
library or generic call.

The slices increment (item 11 below), same adaptation method as the enums
increment, re-implemented as a script (each harness copy gets its own
directory; 725 harnesses, as before). This run had no Bitwuzla build, so
both columns ran under Z3, 60 s and 6 GB each, 2 at a time; master
(`a995ed6ba`, `impl` methods merged) against this PR. This run's master
column reads 43 matches where the methods increment recorded 44:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 43 (5.9%) | 44 (6.1%) |
| verdict differs (`Unwind-Attribute/fixme_lib`, 2 harnesses) | 2 (0.3%) | 2 (0.3%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 229 (31.6%) | 228 (31.4%) |
| rejected by rustc | 447 (61.7%) | 447 (61.7%) |

New match: `FatPointers/slice1`. 25 more harnesses get past their slice
locals and stop later: 15 at a promoted slice constant (`&[1, 2, 3]`,
`ConstEval/slices`, `Slice/const_subslice/*`, `SubSlice/subslice3`), 5 at a
slice method or range index (`FatPointers/slice{2,3}`, `Slice/slice`,
`SubSlice/subslice{1,2}`), 1 at a subslice pattern, and 4 at a later
unsupported local. Promoted slice constants and range slicing are what the
`Slice`/`SubSlice` harnesses need next.

The aggregate-constants increment (item 12 below) commits the enums
increment's adaptation as `oracle/adapt_kani.py`, re-implemented from the
description above. It yields 724 harnesses (384 dropped), one fewer than the
725 recorded for the enums increment, so master was re-measured with it
(enums and the oracle refresh merged, `cbfefad2a`). Z3 (Bitwuzla could not
be built in this run), 60 s and 6 GB each:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 42 (5.8%) | 44 (6.1%) |
| verdict differs (`Unwind-Attribute/fixme_lib`, 2 harnesses) | 2 (0.3%) | 2 (0.3%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 230 (31.8%) | 228 (31.5%) |
| rejected by rustc | 446 (61.6%) | 446 (61.6%) |

New matches: `CodegenStatic/struct/simple_struct` and
`Structs/const_struct_layout_order`. Of the 228 frontend rejections, 12 still
stop at a constant: promoted borrows of aggregate constants fed to
`PartialEq` (`&Some(3)` in `Array/array_init/*`, `&EnumSingle::MySingle` in
`Enum/variants_single_len_1_fields_arbitrary_*`), statics
(`Static/table_of_pairs*`), a float (`FunctionCall_NoRet-NoParam`) and a
`u128` (`CodegenConstValue/u128`). The rest stop at local types (191), library
calls (16), generic or associated calls (8) and a place (1).

The constant references increment (item 13 below) uses the committed
`oracle/adapt_kani.py` (724 harnesses), Z3, 60 s and 6 GB each, 2 at a time;
master (`0738fef63`, slices and aggregate constants merged) against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 47 (6.5%) | 52 (7.2%) |
| verdict differs | 2 (0.3%) | 3 (0.4%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 225 (31.1%) | 219 (30.2%) |
| rejected by rustc | 446 (61.6%) | 446 (61.6%) |

New matches: `ConstEval/slices/points`, `FatPointers/structslice`,
`Slice/const_bytes`, `Slice/const_zst_slice` and
`Enum/variants_single_len_1_fields_arbitrary_0`. The new difference is
`ConstEval/slices/point_slice`, which reaches the alignment false failure
listed under open limitations.

The generic-calls increment (item 14 below), same `oracle/adapt_kani.py`
(724 harnesses, 384 dropped), Bitwuzla, 60 s and 6 GB each, 2 at a time;
master (`fef5c6281`, constant references merged) against this PR, with only
the driver library swapped between the two runs:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 52 (7.2%) | 53 (7.3%) |
| verdict differs (see the constant references increment) | 3 (0.4%) | 3 (0.4%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 219 (30.2%) | 218 (30.1%) |
| rejected by rustc | 446 (61.6%) | 446 (61.6%) |

New match: `PhantomData/phantom_data`. No other harness changes outcome:
Kani's generic harnesses mostly use `kani::any()` on a generic `T`, other
Kani APIs, or core trait calls on `T` (`T: PartialEq`, `T: Add`), which stay
rejected as library calls.

The closures increment (item 15 below), same script, Bitwuzla, 60 s and 6 GB
each, 2 at a time; master (`8fa155153`, generic calls merged) against this
PR, with only the driver library swapped between the two runs:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 53 (7.3%) | 53 (7.3%) |
| verdict differs | 3 (0.4%) | 3 (0.4%) |
| resource-limited (`Loop*_NonReturning`) | 4 (0.6%) | 4 (0.6%) |
| rejected by the frontend | 218 (30.1%) | 218 (30.1%) |
| rejected by rustc | 446 (61.6%) | 446 (61.6%) |

No harness changes outcome. The three `Closure/*` harnesses the frontend
rejects now get past their closures and stop at slice iteration
(`fn_mut_closure`), a `Vec` (`main`) and a fn item passed as `F: Fn`
(`tupled_closure`).

The core-calls increment (item 16 below), same `oracle/adapt_kani.py`
(724 harnesses, 384 dropped), Z3 (Bitwuzla could not be built in this run),
60 s and 6 GB each, 2 at a time; master (`8fa155153`, generic calls merged, before closures, which changed no
harness's outcome) against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 53 (7.3%) | 63 (8.7%) |
| verdict differs | 3 (0.4%) | 8 (1.1%) |
| resource-limited | 4 (0.6%) | 6 (0.8%) |
| rejected by the frontend | 218 (30.1%) | 201 (27.8%) |
| rejected by rustc | 446 (61.6%) | 446 (61.6%) |

New matches: `Assert/bool_ref/check_assert_with_reg`,
`AssociatedTypes/associated_types/check_fn_convert`,
`Enum/variants_single_len_1_fields_arbitrary_{1,2}`,
`ForbidUnstableFeatures/check_add`, `Invariants/niche_opt`,
`Loops/loop_free`, `MemReplace/main`, `ProjectionElem/ConstantIndex` and
`Uninit/fallback_intrinsic/integer_max_min`. The five new differences are
`Array/array_init/{init_array_of_non_copystruct,init_array_of_repr_c_struct,init_array_of_struct,init_double_array,init_option}`:
they get past `PartialEq` on their array elements and reach the alignment
false failure under open limitations (`[Some(4u8); 6]` puts the `isize`
discriminant of element 1 at offset 9). The two new resource-limited
harnesses are `BitwiseShiftOperators/shift_neg_vals/{check_shr,sheck_shl}`,
which now stop at the 60 s limit instead of a library call.

The floats increment (item 17 below) adds `f32|f64` to the scalars
`oracle/adapt_kani.py` rewrites, so master (`57532cd62`) was re-measured with
the new script; the current Kani checkout yields 791 harnesses (317 files
dropped). Bitwuzla, 60 s and 6 GB each, 2 at a time, only the frontend
sources swapped between the two runs:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 53 (6.7%) | 55 (7.0%) |
| verdict differs (see the constant references increment) | 3 (0.4%) | 3 (0.4%) |
| resource-limited | 4 (0.5%) | 5 (0.6%) |
| rejected by the frontend | 226 (28.6%) | 223 (28.2%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `FunctionCall_NoRet-NoParam` and `FunctionCall_Ret-NoParam`.
`FunctionCall_Ret-Param` moves from rejected to resource-limited: its loop
runs to a nondet `u32` and needs Kani's `#[kani::unwind(10)]` with
`--no-unwinding-checks`, which the frontend rejects. Most other float
harnesses call float methods (`abs`, `is_nan`, `sqrt`, `to_bits`) and stay
rejected as library calls.

The three-way comparison increment (item 18 below), same
`oracle/adapt_kani.py` (791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 2 at a time; master (`f7749a84f`, floats merged) against
this PR, with only the frontend sources swapped between the two runs:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 65 (8.2%) | 66 (8.3%) |
| verdict differs (see the core-calls increment) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 206 (26.0%) | 205 (25.9%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New match: `Cast/main` (`(left as u8).cmp(&0) == Ordering::Equal`). No
other harness changes outcome; Kani's suite has few `Ord`/`PartialOrd`
harnesses that avoid other Kani APIs.

The dyn references increment (item 19 below), same script, Bitwuzla, 60 s and
6 GB each, 2 at a time; master (`f7749a84f`, core calls and floats merged)
against this PR, with only the driver library swapped between the two runs
(the PR's C++ side reads both):

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 65 (8.2%) | 73 (9.2%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 206 (26.0%) | 198 (25.0%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `DynTrait/{generic_duplicate_names,generic_duplicate_names_impl,object_safe_generics,std_lib_add_duplicate}`,
`FatPointers/{trait1,trait1_fail}`, `AssociatedTypes/associated_types/check_dyn_convert`
and `Enum/niche_variants_with_data/check_val`. Most remaining `DynTrait`
harnesses need `Box<dyn>` or `dyn Fn`.

The function-pointer increment (item 20 below), same `oracle/adapt_kani.py`
(791 harnesses, 317 files dropped), Z3 (Bitwuzla could not be built in this
run: its CaDiCaL download was refused), 60 s and 6 GB each, 2 at a time;
master (`f7749a84f`, floats merged, before three-way comparison) against
this PR, with only the frontend sources swapped between the two runs; not
re-measured with three-way comparison or dyn references merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 65 (8.2%) | 69 (8.7%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 206 (26.0%) | 202 (25.5%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `FunctionSymbols/main/test_fn_pointer_call`,
`FunctionSymbols/issue1243/example1` (a fn item passed as `impl Fn`) and
`CodegenMisc/missing_mut_fn/{check_foo,check_foo_unused}` (a fn item behind `&mut`).
`FunctionSymbols/main/{test_reify_fn_pointer,test_fn_wrapper}` stop at a
`fn` pointer comparison and `Never/fn_ptr_never_return` at a diverging call
through a pointer, both rejected by design; `Closure/{closure_ptr,zst_param}`
and `FunctionCall/FnPtr` are rejected by rustc after adaptation (`kani::cover`,
`unsafe`). This master column reads 65 matches where the floats increment
recorded 55 under Bitwuzla on the same 791 harnesses; the two runs differ in
solver and Kani checkout date, and this run compares like with like.

The formatted-panics increment (item 22 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Z3 (Bitwuzla
could not be built in this run: its CaDiCaL download was refused), 60 s and
6 GB each; master (`7d1e77861`, before `char` merged) against this PR, run side by side with only
the driver library swapped:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 78 (9.9%) | 83 (10.5%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 193 (24.4%) | 188 (23.8%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Assert/in_match/check_assert_in_match`,
`Assert/multiple_asserts/main`, `Enum/discriminant/main`,
`Panic/core_mod/main` and `StdOverrides/arg/arg_in_macro`. No harness stops
at `fmt::Arguments` any more; the other 7 that did now stop at a later
construct. What master's 193 frontend rejections stop at (the rejected
local's type or the callee): library calls 34, strings (`&str`, `String`)
21, `Vec` 21, `Box` (including `Box<dyn>`) 20, raw pointers 19,
atomics/`Arc`/`Mutex`/`Rc`/cells 18, `fmt::Arguments` 12, places 6, other
`dyn` 5, unsize coercions 4, float `%` 3, constants 3, the rest 1-2 each.

The `&str` increment (item 23 below), same `oracle/adapt_kani.py` (Kani
checkout `4343409`: 791 harnesses, 317 files dropped), Z3 (Bitwuzla could
not be built in this run: its CaDiCaL download was refused), 60 s and 6 GB
each, 4 at a time; master (`b153bfd79`, `char` merged) against this PR, with
only the driver library swapped; not re-measured with formatted panics merged. Four harnesses
(`LoopWhile_NonReturning/*`, `BitwiseShiftOperators/shift_neg_vals/*`) timed
out in one run and were killed for memory in the other; all count as
resource-limited:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 78 (9.9%) | 79 (10.0%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 193 (24.4%) | 192 (24.3%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New match: `Slice/const_subslice/check_symbolic_index` (a `&str` constant
pointing into another literal). The other 13 harnesses that stopped at a
`&str` local now stop later: `str` comparison in core's raw-pointer code 3
(`Slice/main`, `Slice/const_subslice/check_str_split_at{,_prefix}`),
`String` 2, `Chars` iterators 3, a `str` static 1, `fmt::Arguments` 1
(`Assert/var_in_arg`), `Path::new` 1, `FromStr` 1 and array `<` in core 1
(`LexicographicCmp`). What this PR's 192 frontend rejections stop at (the
rejected local's type or the callee): float std methods (`sin`, `sqrt`, ...)
25, raw pointers 22, `Vec` 21, `Box` (including `Box<dyn>`) 20,
atomics/`Arc`/`Mutex`/`Rc`/cells 19, other local types 18, `fmt::Arguments`
13, `String` and `Chars` 13, other library calls 11, constants 6, places 6,
other `dyn` 5, slice iterators 4, unsize coercions 4, float `%` 3, `fn`
pointer comparisons 2.

The exact float methods increment (item 24 below), same `oracle/adapt_kani.py`
(791 harnesses, 317 files dropped), Bitwuzla, 60 s and 6 GB each; master
(`b153bfd79`, `char` merged) against this PR, with only the driver library
swapped between the two runs (the PR's C++ side accepts both); not re-measured
with formatted panics and `&str` merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 78 (9.9%) | 82 (10.4%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 193 (24.4%) | 189 (23.9%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Intrinsics/Math/Arith/sqrt/{verify_sqrt32,verify_sqrt64}` and
`Intrinsics/Math/Arith/fma/{verify_fma_32,verify_fma_64}`. The other 20
`Intrinsics/Math` harnesses (`sin`, `cos`, `exp`, `exp2`, `ln`, `log2`,
`log10`, `powi`, `powf`) stay rejected at their intrinsics: Rust does not
specify those results. Root causes of the 193 master rejections, from the
rejected local's type or callee: `Vec` 20, raw pointers 16, `Box` 18,
`fmt::Arguments` 12 and `&str` 12 (both since merged), atomics 11, float math
intrinsics 25 (4 now lowered), `String` 5, range `for` loops and other
`UbChecks` users 1 (most range loops also need other features first).

The `Box<T>` increment (item 25 below), same `oracle/adapt_kani.py` (Kani
checkout `4343409`: 791 harnesses, 317 files dropped), Z3 (Bitwuzla could
not be built in this run: its CaDiCaL download was refused), 60 s and 6 GB
each, 3 at a time; master (`d44c0f078`, `&str` merged) against this PR, with
only the driver library swapped; not re-measured with exact float
methods merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 85 (10.7%) | 87 (11.0%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 186 (23.5%) | 184 (23.3%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Uninit/box-new-valid-value/{box_new_u32,box_new_struct}`. No
other harness changes outcome. Of the four harnesses master rejected at a
`Box<T>` local, the other two (`DynTrait/boxed_trait{,_fail}`) now stop at
`Box<dyn Shape>`; `vec![]` now stops at alloc's `Box<MaybeUninit<[T; N]>>`.
What master's 186 frontend rejections stop at (the rejected local's type or
the callee, printed by a scratch driver): float std methods 25 (claimed by
#12107), raw pointers 23, `Vec` 21, atomics/`Arc`/`Mutex`/`Rc`/cells 19,
other local types 18, `Box<dyn>` 16, `String`/`Chars` 13, other library
calls 6, subslice places 6, constants 6, other `dyn` 5, `println!` 5, slice
iterators 4, `Box<T>` 4, unsize coercions 4, float `%` 3, the rest 1-2 each.
This PR's 184: library calls 29 (`vec![]`, `format!`, `ToOwned`, ...), float
std methods 25, `Box<dyn>` 18, atomics/cells 17, other local types 17,
`println!`/`format!` 7, `Box<MaybeUninit>` 7, other `dyn` 5, raw pointers 2
(`NonNull<fmt::rt::Argument>`, an `extern "C"` fn pointer); the raw pointer
locals of the other 21 are now accepted and those harnesses stop at a
raw-pointer expression (`&raw const`, `ptr::null`) or a library call.

The slice and `str` equality increment (item 26 below), same
`oracle/adapt_kani.py` (Kani checkout `4343409`: 791 harnesses, 317 files
dropped), Z3 (Bitwuzla could not be built in this run: its CaDiCaL download
was refused), 60 s and 6 GB each, 3 at a time; master (`ef2483b5e`, `Box<T>`
and exact float methods merged) against #12109 merged onto it, with only
the driver library swapped:

| Outcome (per harness) | master | #12109 |
|---|---|---|
| verdict matches Kani | 91 (11.5%) | 94 (11.9%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 180 (22.8%) | 177 (22.4%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Slice/main` and
`Slice/const_subslice/{check_str_split_at,check_str_split_at_prefix}`, the
three harnesses the `&str` increment left at core's `str` comparison. No
other harness changes outcome.

The single-threaded atomics increment (item 27 below), same
`oracle/adapt_kani.py` (Kani checkout `4343409`: 791 harnesses, 317 files
dropped), Z3 (kept for comparability; Bitwuzla built in this run), 60 s and
6 GB each, 3 at a time; master (`2f43c4aa5`) against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 94 (11.9%) | 107 (13.5%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 177 (22.4%) | 164 (20.7%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: the 12 harnesses of `Intrinsics/Atomic/Stable` that compile
(`CompareExchange/{main,check_compare_exchange_failure,check_compare_exchange_weak_failure}`,
`Exchange`, `Fence`, `FetchAdd`, `FetchAnd`, `FetchOr`, `FetchSub`,
`FetchXor`, `Load`, `Store`), and `Closure/tupled_closure`, which stopped at
a derived `PartialEq`'s `intrinsics::assume`. No other harness changes
outcome. `Stable/AtomicPtr` needs `strict_provenance_atomic_ptr` and
`Uninit/atomic` a static atomic and `kani::any()` on an `Ordering`. Where
this PR's 164 frontend rejections stop, by Kani directory (the first
`unsupported Rust` diagnostic of each): `Intrinsics` 25 (float math 21),
`DynTrait` 19 (`Box<dyn>`, claimed by #12123), `Slice` 10 and `SubSlice` 7
(range slicing, subslice patterns, slice methods through raw pointers),
`Vectors` 9 and `NondetVectors` 3, `Enum` 9, `Static` 7, `FatPointers` 7,
`FunctionSymbols` 5, `Strings` 4, `Print` 4, 1-3 each for the rest. By
diagnostic: library calls 60, local types 47 (`Box<dyn>`, `Vec`, `Rc`/`Arc`,
`dyn Iterator`), expressions 15, constants 13, places 7, unsize coercions 6.

The range loops increment (item 28 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Z3, 60 s and
6 GB each, 3 at a time; master (`20ee0a8ad`) against this PR, with only the
driver library swapped: 107 matches (13.5%), 8 differ (1.0%), 7
resource-limited (0.9%), 164 rejected by the frontend (20.7%) and 505 by
rustc (63.8%) on both, with no harness changing outcome. Of the 13 Kani
files with a range `for` loop, 5 have no adapted harness (other Kani APIs),
7 are rejected by rustc (E0725 for `core_intrinsics`, `coroutines`,
`c_variadic`, `x87_f80`) and `Coroutines/issue-2434` by the frontend at a
local type before its loop. This PR's 164 frontend rejections by diagnostic:
library calls 60, local types 47, expressions 17, constants 14, places 7,
unsize coercions 6, raw pointer operations 4, other 9; by directory:
`Intrinsics` 25, `DynTrait` 19, `Slice` 10, `Enum` 9, `Vectors` 9,
`FatPointers` 7, `Static` 7, `SubSlice` 7, `FunctionSymbols` 6. The
increment was taken ahead of the ranking because range loops are a core
construct the previous open limitations named as blocked.

The drop glue increment (item 29 below), same `oracle/adapt_kani.py` (Kani
checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s and
6 GB each, 3 at a time; master (`20ee0a8ad`, atomics merged) against this
PR, with only the driver library swapped; not re-measured with range loops
merged, which changed no harness:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 107 (13.5%) | 108 (13.7%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 164 (20.7%) | 163 (20.6%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New match: `Cleanup/assert` (a struct with a `Drop` impl). No other
harness changes outcome: the `Drop/*` harnesses count drops in a
`static mut` (rejected by rustc as `unsafe`) or drop `Box<dyn>`, `Rc` or
`Arc`, which stay rejected at their local types. Master's column equals the
atomics increment's under Z3.

The `Box<dyn Trait>` increment (item 30 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 3 at a time; master (`1e4f844d0`, atomics, range loops and
drop glue merged) against this PR, with only the driver library swapped:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 108 (13.7%) | 116 (14.7%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 163 (20.6%) | 155 (19.6%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `DynTrait/{boxed_trait,boxed_trait_fail,object_safe_trait,
vtable_duplicate_fields,vtable_duplicate_field_override}`,
`FatPointers/{boxtrait,boxtrait_fail}` and
`Projection/slice_dyn_projection/check_slice_boxed`. No other harness
changes outcome. The other `Box<dyn` harnesses stop at core/std traits
(`Fn`/`FnMut`/`FnOnce`, `Error`, `Future`, `io::Write`) or at
`DynTrait/unsized_cast`.

The enums-with-no-variants increment (item 31 below), same
`oracle/adapt_kani.py` (Kani checkout `4343409`: 791 harnesses, 317 files
dropped), Bitwuzla, 60 s and 6 GB each, 3 at a time; master (`3f49e8fb6`,
`Box<dyn Trait>` merged) against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 116 (14.7%) | 120 (15.2%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 155 (19.6%) | 151 (19.1%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Enum/niche` (`?` on a `Result<(), MyError>`, whose residual
holds an `Infallible`), `Enum/result1`, `Enum/result2` and
`FunctionSymbols/issue1243/example2` (`Iterator::try_fold`). No other
harness changes outcome. `Enum/main` and
`Enum/variants_single_len_2_fields_arbitrary_1` now stop at
`Result::unwrap`'s `&dyn Debug`, `Iterator/try_fold` at a slice iterator's
`NonNull` arithmetic. What master's 155 frontend rejections stop at (the
first diagnostic, with the rejected local's type or the callee printed by a
scratch driver): calls 60 (float math intrinsics 18, `Vec` constructors 16,
`to_string`/`From::from`/`format!`/`to_owned`/`from_str` 10, `println!` 5,
pointer `wrapping_add` 3, `black_box` 2, the rest 1-2 each), local types 37
(enums with no variants 7, `Box<dyn>` of core/std traits 6,
`Box<MaybeUninit>` 6, other `dyn` 5, `Rc`/`Arc` 4, 128-bit integers and
discriminants 3, the rest 1 each), expressions 18, constants 14 (statics 9,
claimed by #12139), places 7 (subslices, claimed by #12136), unsize
coercions 7, raw pointer operations 4, float `%` 3, the rest 1-2 each.

The subslice patterns increment (item 32 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each; master (`1e4f844d0`, range loops and drop glue merged, 3 at a
time) against this PR (2 at a time):

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 108 (13.7%) | 111 (14.0%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 163 (20.6%) | 160 (20.2%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `SubSlice/subslice1`, `SubSlice/projection_after_subslice/check_issue_2682`
and `SubSlice/subarray_pattern/subarray_of_empty_array`. No other harness
changes outcome. The other `SubSlice` and `Slice/const_subslice` harnesses
now stop after their subslice pattern, at range slicing (`&slice[1..]`,
`subslice2`, `subslice3`), at array equality (`assert_eq!(y, [2, 3])`,
`subarray_middle`; core compares arrays through raw pointers) or at
`String` (`move_out_by_subslice_and_subslice`). Range slicing and array or
slice-to-array equality are what these harnesses need next.
This PR's 160 frontend rejections by directory: `Intrinsics` 25,
`DynTrait` 19 (`Box<dyn>`, since merged), `Slice` 10, `Enum` 9, `Vectors` 9,
`FatPointers` 7, `Static` 7, `FunctionSymbols` 6, `SubSlice` 4, `Strings` 4.
After merging master (`Box<dyn Trait>` and enums with no variants, 120
matches there), the same run gives 123 matches (15.5%), 8 differ (1.0%), 7
resource-limited (0.9%), 148 rejected by the frontend (18.7%) and 505 by
rustc (63.8%): the same three new matches.

The `Result::unwrap` and `expect` increment (item 33 below), same
`oracle/adapt_kani.py` (Kani checkout `4343409`: 791 harnesses, 317 files
dropped), Bitwuzla, 60 s and 6 GB each; master (`0c60c96cf`, enums with no
variants merged; 3 at a time) against this PR (4 at a time), with only the
driver library swapped; not re-measured with subslice patterns merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 120 (15.2%) | 122 (15.4%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 151 (19.1%) | 149 (18.8%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Enum/main` and `Enum/variants_single_len_2_fields_arbitrary_1`,
which stopped at `Result::unwrap`'s `&dyn Debug`. No other harness changes
outcome. This PR's 149 frontend rejections by first diagnostic: calls 60,
local types 29, expressions 20, constants 14 (statics, claimed by #12139),
places 7 (subslices, claimed by #12136), unsize coercions 7, raw pointer
operations 4, float `%` 3, `fn` pointer comparisons 2, the rest 1 each; by
directory: `Intrinsics` 25, `DynTrait` 14, `Slice` 10, `Vectors` 9,
`Static` 7, `SubSlice` 7, `FatPointers` 5, `FunctionSymbols` 5, `Enum` 4,
`Print` 4, `Strings` 4, `FunctionCall` 3. The increment was taken ahead of
larger rows (`Vec` constructors, `String`) because `unwrap`/`expect` on
`Result` are core constructs that fit one run.

The immutable statics increment (item 34 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 3 at a time; master (`c1d61966c`, enums with no variants
merged) against this PR merged onto it, with only `src/rust-frontend`
swapped; not re-measured with subslice patterns merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 120 (15.2%) | 124 (15.7%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 151 (19.1%) | 147 (18.6%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `CodegenStatic/main/check_static`,
`CodegenStatic/struct/nested_struct`, `Static/table_of_pairs` and
`Static/table_of_pairs2`. No other harness changes outcome. The other
`Static` harnesses stop at a raw pointer comparison (`as_ptr()` equality,
`&A as *const u8` inequality), at a slice method (`contains`) or at an
atomic static, or are rejected by rustc (`static mut`, `extern`). This
PR's 147 frontend rejections by directory: `Intrinsics` 25, `DynTrait` 14,
`Slice` 10, `Vectors` 9, `SubSlice` 7, `Enum` 6,
`Static` 5, `FunctionSymbols` 5, `FatPointers` 5, `Strings` 4, `Print` 4,
the rest 1-3 each.

The range slicing increment (item 35 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 2 at a time; master (`234f902f4`, `Result::unwrap` merged)
against this PR, with only the driver library swapped; not re-measured with immutable statics merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 125 (15.8%) | 130 (16.4%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 146 (18.5%) | 141 (17.8%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `FatPointers/slice2`, `FatPointers/slice3`, `Slice/slice`,
`SubSlice/subslice2` and `SubSlice/subslice3`. No other harness changes
outcome. The increment was taken ahead of larger rows (`dyn` of core traits,
`Vec`, `String`) because range slicing is a core construct that the subslice
increment named as the next blocker and that fits one run.

The slice iteration increment (item 36 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 2 at a time; master (`ea9c23296`, range slicing and
immutable statics merged) against this PR, with only the driver library
swapped:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 134 (16.9%) | 143 (18.1%) |
| verdict differs (see the core-calls and constant references increments, and below) | 8 (1.0%) | 10 (1.3%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 137 (17.3%) | 126 (15.9%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `AssociatedTypes/into_iter/check_into_iter_type`,
`Closure/fn_mut_closure`, `DynTrait/encode_utf8`,
`Iterator/flat_map/check_flat_map_char`, `Iterator/try_fold`,
`Projection/slice_dyn_projection/check_slice_boxed_iterator`,
`Static/pointer_to_const_alloc`, `Str/utf8/check_utf8` and
`SwitchInt/main`. New differences:
`Static/static_value/{check_diff_value_diff_address,check_same_value_diff_address}`
assert that two statics have different addresses, which fails ESBMC's
same-object assertion on raw pointer comparisons (a false alarm, see Open
limitations); before that assertion both matched, unsoundly. No other
harness changes outcome. `Static/pointer_to_const_alloc` compares the data pointers of two
statics that borrow one allocation; with per-borrow copies it read FAILED,
which is why allocations became one global each. What master's 137 frontend
rejections stop at, by first diagnostic: calls 61, local types 29,
expressions 22 (`non_null.rs` 10, the target of this PR), unsize coercions
7, constants 5, raw pointer operations 4, float `%` 3, `fn` pointer
comparisons 2, the rest 1 each; by directory: `Intrinsics` 25, `DynTrait`
14, `Vectors` 9, `Slice` 9, `Static` 5, `FunctionSymbols` 5. This PR's 126:
calls 62 (`vec!` 13, `f32`/`f64` methods 20, array equality 7, `println!`
5), local types 29, expressions 13, constants 7, unsize coercions 7, float
`%` 3, `fn` pointer comparisons 2, the rest 1 each; by directory:
`Intrinsics` 25, `DynTrait` 13, `Vectors` 9, `Slice` 9, `FunctionSymbols` 5,
`Strings` 4, `Print` 4, `Enum` 4. `Bool-BoolOperators/ordering/bool_other_comparisons`
stops at `invalid Rust MIR: unsupported boolean operation` (`<` on `bool`)
on both.

The array equality increment (item 37 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 2 at a time; master (`e668a17da`, range slicing and immutable
statics merged) against this PR, with only the driver library swapped:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 134 (16.9%) | 141 (17.8%) |
| verdict differs (see the core-calls and constant references increments) | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 137 (17.3%) | 130 (16.4%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `Array/array_64`, `Slice/const_subslice/{check_slice_pattern,
check_split_at,check_split_at_prefix,check_split_first,check_wide_split_at}`
and `SubSlice/subarray_pattern/subarray_middle`: all 7 master harnesses
rejected in `array/equality.rs`. No other harness changes outcome. This
PR's 130 frontend rejections by first diagnostic: crate-local types 23
(atomics, `Vec`, `String`, `Box<dyn>` of core traits), crate calls 19,
core's `NonNull` 10 (slice iteration, claimed by #12156), std float methods
18, alloc macros (`vec![]`, `format!`) 13, unsize coercions 7, `println!` 5,
constants 4, raw pointer operations 4, float `%` 3, the rest 1-3 each. The
increment was taken ahead of larger rows (`dyn` of core traits, `Vec`,
`String`) because array equality was master's largest unclaimed core
rejection site that fits one run.
The `dyn Fn` increment (item 38 below), same `oracle/adapt_kani.py`
(Kani checkout `4343409`: 791 harnesses, 317 files dropped), Bitwuzla, 60 s
and 6 GB each, 2 at a time; master (`4656f5d49`, slice iteration merged)
against this PR, with only the driver library swapped; not re-measured
with array equality merged:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 143 (18.1%) | 146 (18.5%) |
| verdict differs | 10 (1.3%) | 10 (1.3%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 126 (15.9%) | 123 (15.6%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `CodegenMisc/missing_mut_fn/check_foo_dyn`,
`DynTrait/dyn_fn_mut` and `DynTrait/boxed_fn_item` (the last also needed
the type table to erase lifetimes, see item 38). No other harness changes
outcome. `DynTrait/boxed_closure`, `dyn_fn_once` and `nested_closures` stop
at `dyn FnOnce`. Master's two new differences against the range slicing
measurement, `Array/array_init/{init_option,...}` (5), are the unpadded
struct alignment false failure (`Option<u8>` equality through a reference,
see Open limitations), not a wrong SUCCESSFUL.

## Verdict oracle

`oracle/run_oracle.py` checks every fixture whose `test.desc` expects
SUCCESSFUL or FAILED without trusting ESBMC's translation. Each fixture is
built with the pinned rustc (`-Coverflow-checks=on -Cdebug-assertions=on`)
against `oracle/esbmc.rs`, whose `any_*` read a value list and whose
`assume(false)` exits 0. A `_fail` fixture replays the nondet values of
ESBMC's counterexample (from `--generate-testcase`, in trace order); it must
consume exactly those values and panic at the reported line with the
reported message. A passing fixture runs
every `bool`/`u8`/`i8` input sequence when there are at most 70000 of them;
otherwise each value takes MIN, MIN+1, -1, 0, 1, MAX-1, MAX and every source
integer literal (negated, off by one), followed by 10000 seeded random runs.
A float takes NaN, both infinities and zeros, the smallest subnormal and
normal, MAX, +-0.5, +-1 and every source literal with its neighbouring
floats (negated too); random floats are any bit pattern or an integer.
A `char` takes the ends of the scalar range, of the surrogate gap and of the
1-, 2- and 3-byte UTF-8 ranges, and every integer or char literal of the
source with its neighbours; random chars are redrawn until they are scalar
values.
No run may panic, and at least one must satisfy every `assume`. A fixture verified with `--memory-leak-check` is built with
`-Zsanitizer=leak`: ESBMC's `forgotten memory` must be a LeakSanitizer report on
the replayed inputs, and no run of a passing one may leak. `--kani` verifies a mechanical Kani copy (`kani::any::<T>()`,
`kani::assume`, `#[kani::proof]` plus `#[kani::unwind(N)]` from
`KANI_UNWIND`: 101 for `scalar_loop_*`, 11 for `ref_loop_kinduction_*`, 12
for `recursion_pass`, 7 for `recursion_fail`, 10 for `generic_bound_*`, 5 for `box_recursion_pass`). Kani 0.68.0 (CBMC 6.11.0,
its own nightly-2026-08-21).

Master at `bdaf9cc677` (89 fixtures):

| Check | Result |
|---|---|
| fixtures with a verdict | 57 (18 SUCCESSFUL, 39 FAILED); 32 skipped (rejections, `malformed_source`, `recursion_bound_unknown`) |
| native, Bitwuzla counterexamples | 57/57 agree (100%) |
| native, Z3 counterexamples (`_fail` only) | 39/39 agree (100%) |
| Kani | 57/57 agree (100%) |
| passing fixtures run exhaustively | 11/18; the other 7 boundary + random |

Two disagreements are the oracle's, not ESBMC's. `atomic_cas_weak_fail`
expects FAILED because `compare_exchange_weak` may fail spuriously even when
the value matches (Rust's `AtomicU32::compare_exchange_weak` docs); x86's
`cmpxchg` never does and Kani models the weak form as the strong one, so
both run it without a panic. `atomic_load_order_fail` panics with the same
message in all three, but natively and in Kani inside core's `atomic_load`
(not `#[track_caller]`), while ESBMC attributes a core panic to the crate
line that called into core.

ESBMC lowers with `-Cpanic=abort`, so the first panic ends a path. The
oracle builds with unwinding, where a destructor that panics while the first
panic unwinds aborts the process (`drop_order_fail`); the oracle then takes
the first panic as the run's result.

The message ESBMC reports must equal the native (or Kani) panic message, or
be its prefix before `: `: rustc and Kani append runtime operands to
`index out of bounds` (`array_bounds_fail`), which ESBMC reports without them.
A `{}` in ESBMC's message (a formatted panic's placeholder) matches any text.
Kani prints a formatted panic as the macro's tokens (`"x = {}", x`) and drops
`assert_eq!`'s ``assertion `left == right` failed: `` prefix, so its quoted
format string is compared with ESBMC's message without that prefix.
Kani expands `assert_eq!(a, b)` to `assert!(a == b)`, so for
``assertion `left == right` failed`` (and `!=`) it reports
`assertion failed: a == b` with the operator unchanged.
`cast_signed_pass` has 1 feasible run of 10549: its `assume`s pin each
value. The oracle bites: an overflow behind `assume(x < 200)`, an overflow
only at `usize::MAX`, an assert failing only at a source literal (`77777`,
and hex `0x1_0005`), unsatisfiable `assume`s, a FAILED expectation on a safe
program, and counterexamples with a changed input, an extra input or a
changed line were each reported as disagreements.

## Development record

1. Initial slice (#12025): unsigned scalars, `+`/`-`, comparisons, casts,
   control flow, assert/assume/panic, `any_u8`.
2. Signed integers and the remaining integer arithmetic: `i8`-`i64`,
   `usize`/`isize`, `*`, `/`, `%`, shifts, bitwise and unary operators with
   Rust's overflow, division-by-zero and shift-amount panics; `any_*` for
   every supported scalar. No IREP2 extension.
3. User-defined function calls: the driver lowers the entry point and every
   non-generic crate-local `fn` reachable from it; each becomes a function
   symbol with typed parameters, called through `code_function_call2t`.
   No IREP2 extension.
4. Shared and mutable references to scalars, nested references, reborrows and
   references as parameters and results: each local carries its borrow depth
   and each place its `Deref` count; borrows lower to `address_of2t`,
   dereferences to `dereference2t`. The allocation arrays symex reads on an
   invalid-pointer dereference are now declared, which fixes a SIGSEGV under
   `--k-induction`. No IREP2 extension.
5. Tuples and structs: the driver passes a type table (scalars, references,
   tuples, structs) and each place as a local plus a projection of field and
   deref steps; tuples and structs lower to `struct_type2t`, literals to
   `constant_struct2t` and field accesses to `member2t`. No IREP2 extension.
6. Fixed-size arrays: the type table carries an element type and a length;
   a projection element is now a tagged field, deref, index-by-local or
   constant index. Arrays lower to `array_type2t`, literals to
   `constant_array2t`, `[x; N]` to `constant_array_of2t` and indexing to
   `index2t`; rustc's bounds assert is lowered with its message. No IREP2
   extension. The new fixtures were replayed natively (counterexample values
   for `_fail`, 76560 inputs for `array_pass`, none panicking) and agree
   with Kani (5/5).
7. `assert_eq!`/`assert_ne!` without a message and constant references to
   scalars: `core::panicking::assert_failed` lowers to an assert/assume pair
   with rustc's message, and its `AssertKind` and `Option<fmt::Arguments>`
   arguments are dropped as panic metadata; a constant `&T` borrows a static
   object holding the pointee read from the constant's allocation. No IREP2
   extension.
8. Verdict oracle (`oracle/`): native execution and Kani confirm all 52
   fixture verdicts on master; test infrastructure only, not linked into
   ESBMC.
9. Enums: the type table carries an enum as its discriminant type plus one
   payload struct per variant, with each variant's discriminant value;
   `Downcast` is a projection element, `Rvalue::Discriminant` reads the
   `discriminant` member, an enum aggregate builds the whole struct, and MIR
   `unreachable` becomes a failing assertion. No IREP2 extension. The new
   fixtures agree with native execution (6/6; 256 exhaustive inputs for
   `enum_match_pass`) and with Kani (6/6).
10. `impl` method calls: each call is resolved with `Instance::try_resolve`,
    so inherent methods, trait methods of crate-local impls and derived
    `PartialEq::eq` lower like free functions; generic and non-local callees
    stay rejected. No IREP2 extension. The new fixtures agree with native
    execution and Kani (4/4).
11. Slices borrowed from arrays: the type table carries `[T]` with its element
   type, and a reference (or rustc's fake raw borrow) to it is a
   `{data, len}` struct; unsize coercion, `PtrMetadata`, `<[T]>::len`,
   indexing and constant indices from the end lower to it. No IREP2
   extension. The new fixtures agree with native execution (5/5) and with
   Kani (5/5).
12. Aggregate constants: every MIR constant is evaluated by rustc; a scalar
    stays an operand, and a tuple, struct, enum or array is destructured by
    rustc and built bottom-up into fresh locals with the existing aggregate
    statement, so no FFI or C++ change. No IREP2 extension. Fixture oracle on
    the branch (99 fixtures, 67 with a verdict, Z3 counterexamples): native
    67/67, Kani 67/67. Two fixtures added after review
    (`const_discriminant_fail`, `const_loop_fail`) bring it to 101 fixtures;
    all 6 new verdict fixtures agree with native execution and Kani (6/6).
13. Constant references: a reference constant borrows a static local holding
    its pointee, read from rustc's allocation (a `&[T]` as `[T; len]`, then
    unsized), replacing the scalar-only promotion path. The FFI local gains an
    `is_static` flag. No IREP2 extension. The new fixtures agree with native
    execution (5/5) and with Kani on 4/5: Kani 0.68.0 passes
    `const_ref_offset_fail`, which panics natively, because it reads
    `*(&A[2])` as `A[0]`.

14. Generic calls: the driver lowers each crate-local `ty::Instance` reached
    from `main` from its MIR instantiated with the instance's arguments, so
    generic fns, const generics, methods of generic impls and trait default
    methods lower like non-generic ones; drops of types without drop glue
    become gotos. No C++ or IREP2 change. The 8 new verdict fixtures agree
    with native execution (8/8, Bitwuzla and Z3 counterexamples) and with Kani
    (8/8).

15. Closures: the type table carries a closure as a struct of its upvars, a
    closure aggregate builds it, and a call that resolves to a crate-local
    closure body untuples its argument tuple; `FnOnce::call_once` on a
    `Fn`/`FnMut` closure calls the body on a fresh `&mut` to the closure
    instead of rustc's shim. Struct names that collide (a closure prints
    without its parent's generic arguments), enum payloads included, get a
    `#<index>` suffix. No C++
    or IREP2 change. The 5 new verdict fixtures agree with native execution
    (5/5, Bitwuzla and Z3 counterexamples) and with Kani (5/5). Kani suite
    matches stay at 53 of 724.

16. Calls into core: a call that resolves to a core function whose MIR
    rustc exports is lowered from that MIR like a crate-local function,
    once per crate call into core, and every location in it reports that
    call's line (as `#[track_caller]` panics do natively). Unchecked
    arithmetic becomes an asserted no-overflow op, `saturating_add`/`sub`
    an `if2t` on `overflow2t`, cleanup blocks are unreachable under
    `-Cpanic=abort`, and `Option::unwrap`'s panic is its constant message.
    No IREP2 extension. The 8 new or changed verdict fixtures agree with
    native execution (8/8; 65536 exhaustive inputs each for
    `core_int_methods_pass` and `core_signed_methods_pass`, Z3
    counterexamples) and with Kani's verdicts (8/8). On
    `core_unwrap_line_fail` and `generic_core_trait_fail` Kani reports the
    failing check inside core (`option.rs`, `arith.rs`) while the native
    panic and ESBMC report the crate's line.

17. Floats: `f32` and `f64` lower to `floatbv_type2t`; arithmetic to the
    `ieee_*` operators rounded to nearest-even, and `as` from float to integer
    to a saturating `if2t` chain over a truncating `typecast2t`. Float `%` is
    rejected. No IREP2 extension. The 5 new verdict fixtures agree with native
    execution and with Kani (5/5, Bitwuzla and Z3 counterexamples).

18. Three-way comparison: MIR `BinOp::Cmp` builds the `Ordering` enum
    value from an `if2t` over `lessthan2t`/`equality2t` of the operands, so
    `Ord::cmp` and `partial_cmp` on integers, derived `PartialOrd` and `Ord`
    and `Ordering` methods lower through core's MIR. No IREP2 extension. The
    5 new verdict fixtures agree with native execution (Bitwuzla and Z3
    counterexamples; 65536 exhaustive inputs for `derive_ord_pass`) and
    with Kani (5/5).

19. Dyn trait references: the type table carries `dyn Trait` of a
    crate-local trait as a two-field struct (an opaque address and a u64
    tag), and a reference to it shares that representation as slices do;
    an unsize coercion records its (dyn type, concrete type) pair, whose
    position is the tag; each `InstanceKind::Virtual` call lowers to a
    synthetic dispatcher. C++ adds the opaque and dyn type kinds, the dyn
    unsize, and the dispatcher's read of the opaque address back as a
    reference (both in `unsize`); no IREP2
    change. The 5 new verdict fixtures agree with native execution and Kani
    (5/5, Bitwuzla and Z3 counterexamples). Kani
    suite matches rise from 65 to 73 of 791.

20. Function pointers: `fn(A) -> R` is a type-table kind lowered to a pointer
    to a `code_type2t`; a fn item is the zero-sized unit; `ReifyFnPointer`
    takes the address of the resolved instance (crate-local, generic or core),
    a call through a pointer dereferences it, and rustc's `FnPtrShim` (a fn
    item or pointer passed as `F: Fn`) becomes a direct or indirect call with
    the argument tuple untupled. Closures coerced to `fn`, constructors
    coerced to `fn`, pointer comparisons, pointer constants and diverging
    calls through a pointer are rejected. No IREP2 extension. The 7 new or
    changed verdict fixtures agree with native execution (7/7, Z3
    counterexamples) and with Kani 0.68.0 (7/7).

21. `char`: the type table carries `char` as a scalar lowered to
    `unsignedbv_type2t(32)`; nondet chars are assumed to be scalar values,
    constants are checked to be, and core's `transmute::<u32, char>` in
    `char::from_u32` asserts it. No IREP2 extension. The 12 new verdict
    fixtures agree with native execution (12/12, Z3 counterexamples; the
    oracle gains a `char` domain); Bitwuzla and Kani not run (see the PR).
    Kani suite not re-measured.

22. Formatted panics: `fmt::Arguments`, `fmt::rt::Argument` and the arrays,
    references and `Option`s holding them become panic metadata like
    `assert_eq!`'s `AssertKind`; their constructor calls lower to gotos, and
    `panic_fmt`, `panic_display` and `assert_failed` with a message lower to a
    failing assertion whose message rustc's format template gives, each
    placeholder printed as `{}`. Literal `panic!("...")`, which also goes
    through `panic_fmt`, was rejected before and is now supported. No C++ or
    IREP2 change. The 8 new or changed verdict fixtures agree with native
    execution (8/8, Z3 counterexamples) and with Kani 0.68.0 on 7/8:
    `panic_format_argument_fail` panics natively at `x * 3`'s overflow, which
    ESBMC reports, while Kani reports the `panic!` itself, because Kani's
    `panic!` does not evaluate its format arguments.

23. `&str`: `str` shares the type-table entry of `[u8]`, so a `&str` is the
    `{data, len}` slice struct; a string literal's UTF-8 bytes are read from
    rustc's allocation (at the pointer's offset) into a static array that is
    borrowed and unsized like a `&[u8]` constant, and core's transmute between
    `&str` and `&[u8]` in `as_bytes` is an assignment. `str` comparison,
    range slicing and iteration stay rejected in core. No IREP2 or C++
    change. The 6 new verdict fixtures agree with native execution (6/6, Z3
    counterexamples) and with Kani 0.68.0 (6/6); Bitwuzla not run.

24. Exact float methods: std's inherent `f32`/`f64` methods are lowered from
    their MIR, as core's are, and core's `fabs`, `sqrt`, `fma`, `floor`,
    `ceil`, `trunc`, `round`, `round_ties_even` and `copysign` intrinsics
    become `abs2t`, `ieee_sqrt2t`, `ieee_fma2t`, `nearbyint2t` with the
    matching `ieee_floatt` mode and a `signbit2t` select. No IREP2 extension.
    The 12 new verdict fixtures agree with native execution (12/12, Bitwuzla
    and Z3 counterexamples) and 10/12 with Kani 0.68.0: Kani fails
    `float_sqrt_pass` on "NaN on division" inside its own sqrt model and
    proves `float_sqrt_fail`, whose counterexample (`x = 1.0000001`, sqrt
    rounds to 1.0) native execution confirms.

25. `Box<T>`: thin raw pointers are pointer types, `NonNull`'s pattern type
    its base, and `Box<T>` its own struct; `Box::new` is a call of a bodiless
    `malloc` measured by `sizeof2t`, which GOTO conversion lowers to a typed
    dynamic object, then an assumed non-null pointer and a store; dropping a
    box of a type without drop glue frees it; rustc's null and alignment
    checks before the dereference are lowered. Raw pointer comparisons and
    constants are rejected. No IREP2 change. The 8 new verdict fixtures agree
    with native execution (8/8, Z3 counterexamples; `box_leak_*` through
    LeakSanitizer, which the oracle now runs for `--memory-leak-check`
    fixtures) and with Kani 0.68.0 (7/7; Kani has no leak check, so
    `box_leak_fail` is not given to it); Bitwuzla not run. Kani suite
    matches rise from 85 to 87 of 791.

26. Slice and `str` equality: `PartialEq::eq` on two slices of the same
    scalar element type, or on two `str`, becomes one terminator that the C++
    side lowers to a length comparison and an element loop in the caller;
    core's own body compares through raw pointers and `compare_bytes`. No
    IREP2 extension. The 9 new or changed verdict fixtures agree with native
    execution (9/9, Z3 counterexamples) and with Kani 0.68.0 (9/9;
    `str_eq_fail` and `str_eq_symbolic_pass` need `#[kani::unwind(7)]` for
    Kani's byte loop over at most 6 bytes). Bitwuzla not run locally. Kani
    suite matches rise from 91 to 94 of 791.
27. Single-threaded atomics: core's `Atomic<T>` methods are lowered from
    their MIR; its `atomic_*` intrinsics become a read of the pointee into
    the result and a store (wrapping `add2t`/`sub2t`, bitwise ops, an
    `if2t` select for max/min and compare-exchange, and a nondet `bool`
    that lets `compare_exchange_weak` fail spuriously); fences do nothing.
    Supporting it lowers `&raw` borrows, raw `str` pointers and their casts
    to the data pointer, struct fields naming an associated type
    (normalized), transmutes into and out of single-field wrappers, inlined
    `Arguments::from_str` panics (which also admits `char::to_digit` and
    `from_digit`) and `intrinsics::assume` (asserted, then assumed). The
    driver gains a `Select` statement; no IREP2 change. The 11 new or
    changed verdict fixtures agree with native execution and with Kani
    0.68.0 on 9/11 (Bitwuzla counterexamples), the other two explained in
    the oracle section. Kani suite matches rise from 94 to 107 of 791.
28. Range loops: `Operand::RuntimeChecks` (`ub_checks()`, `overflow_checks()`)
    is lowered to the value the session gives it, true for UB and overflow
    checks, so core's `assert_unsafe_precondition!` checks run and a failed
    one panics through `panic_nounwind_fmt` with core's message; `Adt`
    aggregates carrying a user type annotation are accepted. This admits
    `Range`/`RangeInclusive` iteration over integers and `char`, `.rev()`
    and `Iterator::sum` (whose overflow is reported). The driver changes
    only; no C++ or IREP2 change. The 8 new verdict fixtures agree with
    native execution (8/8, Bitwuzla counterexamples) and with Kani 0.68.0
    under `#[kani::unwind(8)]` (8/8; the oracle's copy has no unwind bound
    and times out on 5). Kani suite matches stay at 107 of 791: no
    harness that compiles stops only at a range loop.

29. Drop glue: a `Drop` terminator on a type with drop glue calls rustc's
    `drop_in_place::<T>` shim (`InstanceKind::DropGlue`), lowered from its
    MIR like other core instances, on a fresh `*mut T`; inside the shim
    `<Box<T> as Drop>::drop` frees the box's pointer, and an array's glue
    uses the raw-pointer array-to-slice unsize, now accepted. Shims are
    exempt from the polymorphic-recursion check (rustc's E0320 rejects
    unbounded drop glue). No C++ or IREP2 change. The 5 new verdict
    fixtures agree with native execution (5/5, Bitwuzla and Z3
    counterexamples; 256 exhaustive inputs for each passing fixture) and with
    Kani 0.68.0 (4/4; the leak fixture is not given to Kani). Kani suite
    matches rise from 107 to 108 of 791.

30. `Box<dyn Trait>`: `*const dyn Trait` (the pointer inside the box) is
    the dyn struct a `&dyn` already is; a `Box<T>` to `Box<dyn Trait>`
    coercion projects source and destination to that pointer and reuses the
    `&dyn` unsize with a tag from the same table, so dispatchers need no
    change. A drop frees `data`; T's drop glue is not run, so a T with drop
    glue is rejected at the coercion. No IREP2 extension. Fixtures 242/242
    under Z3 (Bitwuzla not built: CaDiCaL download refused). New verdict
    fixtures: native 5/5 agree, Kani 4/4 agree (Kani has no leak check).
    Kani suite matches rise from 108 to 116 of 791 (re-measured after
    merging atomics, range loops and drop glue; 94 to 101 before them).

31. Enums with no variants: the type table no longer rejects an enum
    without variants; it is a struct holding only its discriminant, and
    the C++ side accepts an enum with one field. This admits
    `Result<T, Infallible>`, `?` on any `Result` (its residual holds an
    `Infallible`), `Option<Empty>` and `ControlFlow`. No IREP2 extension.
    Fixtures 271/271 under Bitwuzla and 271/271 under Z3. New verdict
    fixtures: native 4/4 agree (both passing ones exhaustive over `u8`),
    Kani 0.68.0 4/4 agree. Kani suite matches rise from 116 to 120 of 791.

32. Subslice patterns: MIR's `Subslice` projection is lowered in place. A
    subarray `[T; to - from]` is the original array's storage reached through
    `typecast2t(address_of2t(index2t(a, from)))`, so reads, writes through
    `&mut`, moves of boxes out of it and its drop glue all act on the
    original elements; a subslice is `{data + from, len - from - to}`. The
    FFI projection grows to 16 bytes to carry from, to and the result type.
    No IREP2 change. The 11 new verdict fixtures agree with native execution
    (11/11, Bitwuzla and Z3 counterexamples) and 4/4 slice fixtures with
    Kani 0.68.0; Kani 0.68.0 rejects sub-array binding (kani#707), so the 6
    array fixtures given to it get an unsupported-construct failure or a
    compiler panic, not a verdict. Kani suite matches rise from 120 to 123
    of 791 (108 to 111 before merging items 30 and 31). Fixtures 281/281
    under Bitwuzla and 281/281 under Z3.

33. `Result::unwrap`, `expect`, `unwrap_err`, `expect_err` and
    `Option::expect`: core's `unwrap_failed` and `expect_failed` have no
    exported MIR and are lowered as panics, as `Option::unwrap_failed`
    already was; the `&dyn Debug` passed to `unwrap_failed` is panic
    metadata inside core bodies, so the error's `Debug` impl is never
    lowered. No IREP2 extension. Fixtures 277/277 under Bitwuzla and
    277/277 under Z3. New verdict fixtures: native 5/5 agree (the passing
    one exhaustive over `u8`); Kani 0.68.0 5/5 verdicts agree, and on the 4
    `_fail` fixtures Kani reports the check inside core's `unwrap_failed`/
    `expect_failed` with a placeholder message rather than at the
    `#[track_caller]` call site (an oracle difference, as for
    `atomic_load_order_fail`). Kani suite matches rise from 120 to 122 of
    791.

34. Immutable statics: a constant `&S` whose allocation is a static is
    lowered from the static's initializer when rustc interned it immutable.
    Each static is one global symbol named by its path (FFI `is_static` 2),
    assigned the initializer before each borrow, so every borrow shares one
    address (a reviewer's `addr()` counterexample showed per-borrow copies
    unsound). The Rust entry point now zeroes `__ESBMC_alloc`,
    `__ESBMC_is_dynamic` and `__ESBMC_alloc_size`, as clang_c_main does:
    left free they produced a false `invalid pointer` on `r[i]` for
    `r: &[&u16; 2]` (`ref_array_index_*`). No IREP2 extension. Fixtures
    282/282 under Bitwuzla and 282/282 under Z3. New and changed verdict
    fixtures: native 10/10 agree (Bitwuzla and Z3 counterexamples), Kani
    0.68.0 10/10 agree. Kani suite matches rise from 120 to 124 of 791.

35. Range slicing: core's `SliceIndex` MIR for `Range`, `RangeFrom`,
    `RangeTo`, `RangeFull`, `RangeInclusive` and `RangeToInclusive` on
    slices and arrays, also through `&mut` and `get`. MIR `Offset` (the
    `intrinsics::offset` core calls after its bounds checks) is `add2t` on
    the element pointer; `AggregateKind::RawPtr` of a slice is
    `constant_struct2t{data, len}`; `slice_index_fail` has no exported MIR
    and becomes an assert-assume pair per message in its body's order
    (start beyond the length, end beyond it, start after end, otherwise the
    end message), each reported with `{}` placeholders. `Offset` also lets
    core's `SlicePartialEq` loop run, so slice equality on tuple and struct
    elements is verified. No IREP2 extension. Lowered body of
    `<RangeFrom<usize> as SliceIndex<[u32]>>::index`:
    `_10=(unsigned int *)_9.data; _11=_10 + offset; _8={ .data=_11, .len=len }`.
    Fixtures 296/296 under Bitwuzla and 296/296 under Z3. New verdict
    fixtures: native 9/9 agree (`slice_eq_tuple_pass` exhaustive over
    `u8`); Kani 0.68.0 9/9 verdicts agree, and on the 4 out-of-range
    fixtures Kani reports the check inside core's `slice_index_fail` with a
    placeholder message, as for `unwrap_failed`. Mutations: dropping the
    offset makes `range_slice_offset_fail` read SUCCESSFUL; swapping start
    and end in the `slice_index_fail` call changes the message of all four
    out-of-range fixtures. Kani suite matches rise from 125 to 130 of 791.

36. Slice and `str` iteration: core's `slice::Iter`/`IterMut` MIR, which
    steps a `NonNull` pointer to an end pointer. A transmute between
    `NonNull<T>` and a thin raw pointer of any pointee is a `typecast2t` of
    the pointer inside; `intrinsics::offset` also takes an `isize`
    (`rev`, `nth_back`); `ptr_offset_from_unsigned` (`len`) is a pointer
    `sub2t` after a same-object assertion. Thin raw pointer comparisons,
    in the crate and in core, make the same assertion, then compare `usize`
    temporaries the driver assigns the `typecast2t` addresses. A review
    found that comparing the addresses of different objects is unsound:
    ESBMC's layout reserves `[start, start + size]` per object, so a
    one-past-the-end pointer never equals the next object's start, and two
    equal constants are never merged; natively both can be equal
    (`A.as_ptr_range().end == B.as_ptr()`, two `&[7u8, 9]`), and ESBMC read
    SUCCESSFUL on an assertion that they differ. The assertion makes those
    comparisons fail. Blocks a
    switch on a monomorphic constant never reaches are skipped with rustc's
    `mono_reachable_as_bitset`, as codegen skips them: core's `T::IS_ZST`
    branch of `Iter::next` transmutes an integer to a pointer, so slices of
    zero-sized types are rejected. Two fixes the new matches needed: a
    discriminant read of a type laid out as one variant (`Option<Infallible>`,
    which core's `?` on an `Option` reads uninitialised) is that variant's
    constant, removing a false `intrinsics::assume` failure that also hit
    `enumerate` over ranges on master; and each allocation of a constant is
    one global (`rust::static::#allocN`), so borrows of it share an address.
    No IREP2 extension. Lowered `Iter::len`:
    `ASSERT SAME-OBJECT(self, origin)`, `len=(unsigned long int)(self - origin)`;
    `NonNull::eq`: `const#18=(unsigned long int)_14`,
    `const#19=(unsigned long int)_15`, `_6=const#18 == const#19`.
    Fixtures 323/323 under Bitwuzla and 323/323 under Z3. New verdict
    fixtures: native 14/14 agree (Bitwuzla counterexamples; Z3 9/9 on the
    `_fail` ones), plus `raw_pointer_compare_objects_fail` (below), `slice_iter_pass` exhaustive over two `u8`; Kani 0.68.0
    14/14 agree (`str_iter_pass` needs `#[kani::unwind(8)]`: with 5 Kani
    reported an unwinding failure). Mutations: lowering every MIR block makes
    all iteration fixtures rejected; swapping the comparison operands makes
    `raw_pointer_compare_pass` and `slice_iter_pass` fail; swapping the
    `offset_from` operands makes `slice_iter_len_fail` read SUCCESSFUL;
    reading the discriminant of a single-variant layout makes
    `enumerate_*` report the `intrinsics::assume` failure; copying each
    allocation per borrow flips both `const_alloc_shared_*`. Kani suite
    matches rise from 134 to 143 of 791 (two diff-address harnesses now
    differ). `raw_pointer_compare_objects_fail` disagrees with both oracles
    by design: natively A's end is B's start, so the binary panics at the
    same line with the assertion's own message; Kani, whose layout also
    keeps objects apart, reports SUCCESSFUL. ESBMC fails the same-object
    assertion there instead.
37. Array equality: core's `PartialEq` for `[T; N]` calls `SpecArrayEq`,
    whose specialisation for bytewise-comparable elements (integers, `bool`,
    `char`) transmutes `&[U; N]` to `&[T; N]` and calls the `raw_eq`
    intrinsic. A transmute between identical types is now a copy, and
    `raw_eq` on references to arrays of those elements is the slice equality
    terminator on two `&[T]` temporaries unsized from the references, so the
    C++ side is unchanged. Arrays and slices compare through core's
    `as_array`; float arrays already went through slice equality. Nested
    arrays reach `raw_eq` with array elements and were rejected until the nested array equality increment. `const` and
    `static` arrays compare as operands too (`array_eq_pass`). No IREP2
    extension. Lowered body of `SpecArrayEq<u16, 4>::spec_eq`:
    `_3=b; const#4={ .data=&(*a)[0], .len=4 }; const#5={ .data=&(*_3)[0], .len=4 }`,
    then the slice loop. Fixtures 313/313 under Bitwuzla and 313/313 under
    Z3. New verdict fixtures: native 5/5 agree (Bitwuzla and Z3
    counterexamples; `array_slice_eq_pass` exhaustive over `u8`), Kani 0.68.0
    5/5 agree. Mutations: comparing the left operand with itself makes
    `array_eq_last_fail` read SUCCESSFUL; an initial result of false makes
    `array_ne_fail` and `array_slice_eq_fail` read SUCCESSFUL. Kani suite
    matches rise from 134 to 141 of 791.

38. `dyn Fn` and `dyn FnMut`: the type table, virtual calls and the
    dispatcher accept the two core traits besides crate-local ones. For each
    coerced concrete type the dispatcher resolves `Fn::call`/`FnMut::call_mut`:
    a closure body receives the receiver and the argument tuple's fields; a
    fn item resolves to rustc's `FnPtrShim`, and the dispatcher calls the item
    itself with the fields only; a core body with exported MIR (`impl Fn for
    &F`) is called unchanged. alloc's `Fn`/`FnMut` impls for `Box<F>` are now
    lowerable, so `Box<dyn Fn>` calls go through their MIR. `dyn FnOnce` stays
    rejected, and so does coercing a pointer or box to a dyn value into a dyn
    value: the dispatcher then calls itself through core's forwarding impl,
    which plain BMC unwinds without bound. The type table now erases lifetimes
    before lookup: a `Box<dyn T + 'static>` enum payload and the erased local
    it moves into were two IREP2 types with distinct tags, which master
    reported as `invalid Rust MIR: aggregate field type mismatch` (also for
    crate-local traits, `box_dyn_enum_*`). No IREP2 extension. Dispatcher for
    `dyn Fn(u8) -> u8`: `IF _1.vtable == 0 THEN GOTO 1; IF _1.vtable == 1 THEN
    GOTO 2; GOTO 4; 1: _3=(closure#0 *)_1.data; _0=main::{closure#0}(_3, _2.0)
    ... 4: ASSERT 0`. Fixtures 332/332 under Bitwuzla and 332/332 under Z3
    (338/338 under each after merging array equality). New verdict fixtures: native 7/7 agree (Bitwuzla and Z3 counterexamples),
    Kani 0.68.0 6/7 agree; on `dyn_fn_pass` Kani's compiler panics
    (`utils.rs:234`, on the `Box<dyn Fn + Send>` of a fn item), and the
    fixture without that line verifies in Kani. Mutations: dispatching every
    tag to the first or to the last case makes `dyn_fn_dispatch_fail` read
    SUCCESSFUL; reversing the untupled arguments fails `dyn_fn_pass`; dropping
    the lifetime erasure turns `box_dyn_enum_*` into a conversion error. Kani
    suite matches rise from 143 to 146 of 791.

39. `black_box`: core's `hint::black_box` calls the `black_box` intrinsic,
    now lowered as a copy of its argument beside `likely` and `unlikely`
    (`Op::Use`); no IREP2 extension. Lowered body of `black_box::<u8>`:
    `_0=dummy; RETURN: _0`. Fixtures 332/332 under Bitwuzla and 332/332
    under Z3 (341/341 under each after merging `dyn Fn`). New verdict fixtures: native 3/3 agree (`black_box_pass`
    exhaustive over `u8`); Kani 0.68.0 3/3 agree. Mutation: making the
    intrinsic yield the unit value fails `black_box_pass` and
    `black_box_fail`; `black_box_unit_pass` cannot tell (`()` has one value).
    Kani suite (checkout `4343409`, 791 harnesses, 60 s, Bitwuzla, 2 at a
    time): matches rise from 134 (16.9%) to 136 (17.2%) with
    `Intrinsics/black_box` (2 harnesses, both agree with Kani's expected
    SUCCESSFUL); no other harness changes outcome. Remaining outcomes: 8
    differ (1.0%), 7 resource-limited (0.9%), 135 rejected by the frontend
    (17.1%), 505 by rustc (63.8%). What master's 137 frontend rejections
    stop at (first diagnostic): slice iteration through `NonNull` 10
    (claimed by #12156), array equality 7 (#12161), `vec!`/`Box<[T]>` 12
    (`alloc::macros`), `println!`/`print!` 5, pointer `wrapping_add` 3, raw
    pointer comparison inside core macros 3, float math in std 8, float `%`
    3, unsize coercions 7 (`dyn` upcasts, tail-unsized structs),
    `mem::size_of_val` of a niche enum 2, the rest local types.

## Open limitations

- The conditions for the padding of nested enums grow with the number of paths through their variants: an enum that holds the
  previous one in two variants, nested 9 deep, takes 20 s to lower (0.3 s before).
- `unsafe { p.sub(p as usize) }`, which is undefined behaviour, reads SUCCESSFUL: the step reaches
  address 0, which the solver layer rules out for a pointer into an object
  (`convert_typecast_from_ptr`), so the bounds check cannot fail there. Any other out-of-bounds step
  is reported. Splitting the address for every offset, as for `wrapping_*`, reports it but makes
  `binary_heap_for_ref_pass` exceed 120 s. C has the same problem: `q = p + n` with `n` the negated
  address of `p`. Relaxing that solver constraint to the object's start instead makes a nondet
  pointer that is assumed non-null cast to 0 (esbmc#7008).
- `Result::expect` and `Option::expect` report a message held in a
  parameter of core's body as `{}`; the error's `Debug` text is always `{}`.
- Atomics are sequentially consistent and fences do nothing because
  threads are rejected; once threads are supported, `Relaxed`, `Acquire`
  and `Release` need a weaker model than ESBMC's interleavings. `AtomicPtr`
  compare-exchange and pointer arithmetic are rejected. `AtomicU128` and
  `AtomicI128` do not exist on x86_64 Linux (rustc sets no
  `target_has_atomic = "128"` there), so they are not reachable.
- A mutable static is initialised at the start of the entry function, so
  `main` called again by user code would not reset it, and a mutable static of
  a type that is not lowered is left out silently until it is used. Its raw
  pointer may be dereferenced only through rustc's own temporary, not after
  being stored in a variable.
- Raw pointer comparisons between different objects fail a same-object
  assertion unless they are `==` or `!=` of two live objects whose addresses
  must differ (see the matrix row), even where a native run gives a stable
  result (a moved-out local). `==` that Rust leaves
  open is not explored both ways: the assertion fails instead.
  Comparing `addr()` results (integers, `transmute` to `usize`)
  makes no such assertion, as on master, so `A.as_ptr_range().end.addr() ==
  B.as_ptr().addr()` can still read a layout-dependent verdict.
- Each allocation of a constant is one global, so borrows of the same
  allocation share an address (`const_alloc_shared_*`), as in codegen. Two
  allocations with equal contents (a `const` borrowed in two places) are two
  objects, so `&C as *const T == &C as *const T` and their `addr()` differ;
  Rust leaves a constant's address unspecified (an optimised build may merge
  them), so ESBMC misses the run where they are equal. A borrow into an
  allocation at an offset, or as another type than its first borrow, is
  still a copy.
- A weak compare-exchange in the crate may fail spuriously any number of times, so a
  retry loop over it (`fetch_update`) has no bound: plain BMC does not
  terminate and k-induction reports UNKNOWN. An atomic intrinsic whose
  operand names its own destination local is rejected, because the old
  value is written before the operands are read.
- A transmute into a pattern type (`NonNull`'s `*const T is !null`) is a
  plain store without a range check; only core reaches one, from values
  its own preconditions already constrain (`str::as_ptr` in
  `Arguments::from_str`).

- A reference to a field of a tuple or struct mixing widths (`&p.1` for
  `p: (u8, u32)`, or `s[0].1` through a slice) fails ESBMC's alignment check
  (`dereference failure: Incorrect alignment`): the IREP2 struct has no
  padding, so the `u32` sits at offset 1. This is a false failure, not an
  unsound pass; it predates slices (tuples and structs, #12051) and makes
  `ConstEval/slices/point_slice` differ from Kani.

- References are supported to scalars, tuples, structs and arrays only.
  Reference comparison (`r1 == r2`) goes through `PartialEq` and is rejected
  as a library call.

- A closure that calls a `dyn Fn` and is itself coerced to the same
  `dyn Fn` type (or a crate-local trait object wrapping one) makes the
  dispatcher recursive; symex unwinds it without bound even when the
  recursion is infeasible, so plain BMC runs out of memory. No wrong
  verdict results, but no verdict either.
  The same holds for an iterator adaptor around a `Box<dyn Iterator>` that is
  boxed as `dyn Iterator` again (`it = Box::new(it.map(f))`);
  `--incremental-bmc` decides it.
- Unions with reference, pointer, `MaybeUninit` or float array fields, with a field of an enum that has fields or no size, or with a struct that holds one, are rejected,
  and so are packed unions and those larger than their largest field.
- The bits of a NaN read as an integer are any NaN's. A copy of a float (`let y = x`) can then
  read with other bits than the original, so an assertion that they are equal can fail for a NaN,
  though a copy keeps them. In the other direction, a NaN that symex computes from constants
  (`0.0 / 0.0` with a constant divisor) is the same constant as `f32::NAN`, so an assertion that
  their bits are equal verifies, although they differ natively on x86.
- `f16` and `f128` are rejected. The case
  mappings of `str` (`to_uppercase`, `to_lowercase`) are rejected, and `String` remains
  unsupported. `str` iteration helpers beyond `bytes`, `chars`, `split` and
  `match_indices` are rejected.
  `Ord::clamp` is supported (see the ordering row). Float
  methods that call libm through `cmath` (`tan`, `sinh`, ...) are rejected, and so are the
  unstable `minimum` and `maximum`.
- Range loops are checked with `ub_checks()` true; a `for` loop with a
  nondet bound needs `--incremental-bmc` or `--k-induction`, because plain
  BMC unwinds `Range::next` without bound (a `while i < n` loop over `u8`
  stops at 256 iterations). Nested range loops grow k with the product of
  the bounds (`for _ in 0..n { for _ in 0..n {} }`, n <= 3: k = 10, 15 s).
  `step_by` is rejected in `NonZero`.
- Enum comparison through `PartialEq`, `Option`/`Result`
  library methods and nondet enums are rejected. A function
  returning an enum with no variants is a call that never returns
  (`empty_enum_return_*`); `Result::unwrap` is rejected (its
  `&dyn Debug`). MIR `unreachable`
  asserts false; if a havoc ever produced an invalid discriminant (none does
  today) that assertion would fail rather than be assumed away.
- Slices exist only as borrows of arrays and constants and as subslice
  patterns and range slices of them: iteration over zero-sized elements,
  `contains`, `split_at` (a call in core's `uint_macros.rs`) and
  `kani::any()`-style nondet arrays are rejected. Core's `Offset` is not
  checked against its object: core offsets only after its own bounds checks,
  and every read through the result is a dereference symex checks; nor is
  the distance `ptr_offset_from_unsigned` divides by the element size checked
  to be a multiple of it (core's iterator pointers step by whole elements). Borrows of aggregate constants (`&Some(3)`, `&P`) and
  constants holding references are rejected as `unsupported Rust constant`.
- Closures coerced to `fn`, `fn` pointer comparisons and `fn` pointer constants are
  rejected. A call through a `fn` pointer turns off the k-induction inductive
  step (symex does not model it there), so such programs are proved only by
  BMC.
  Generic code is lowered only where every call resolves to a crate-local
  body or a core body with exported MIR: any new instance of a function
  already on its discovery chain
  (polymorphic recursion) is rejected once 8 instances of its definition are
  on the chain. The check compares definitions, so a chain that nests
  deeper than 8 is rejected even when it is finite.
- No limit bounds the size of instance argument types: a chain of distinct
  generic functions each wrapping its argument in a pair grows type names
  exponentially and can exhaust memory before any rejection.
- Library calls are lowered only into `core`, from the MIR rustc exports
  (generic, `#[inline]` and small functions); std and alloc, core functions
  without MIR other than `Option::unwrap`'s panic, and intrinsics other than
  `cold_path`, `likely`, `unlikely`, `is_val_statically_known` and
  `saturating_add`/`saturating_sub` are rejected.
- A core function is lowered once per crate call into core, so a program
  calling one core helper from many lines grows with each call site.
- Plain BMC (no `--incremental-bmc`/`--k-induction`) unwinds recursion on a
  nondet argument without bound and never terminates; `--unwind` is rejected
  for Rust in that mode, so there is no way to bound it there.
- The driver relies on parameters and `_0` never being split checked-arithmetic
  tuples (they are scalars); the C++ side rejects a mismatch as an argument or
  result type mismatch.
- A formatted panic reports its template with `{}` for each placeholder, not
  the formatted values; the `Display`/`Debug` impls are never lowered. `format!`,
  `write!` and `print!` take the types in their matrix rows; core
  bodies whose exported MIR inlines other `fmt::Argument` constructors
  are rejected.
- `Box<T>` covers only sized `T` and the global allocator; `Box<dyn Trait>`
  covers only crate-local traits, core traits other than `fmt::Pointer` and `fmt::Write` and auto
  traits.
  `Box<dyn>` of `fmt::Pointer`, `fmt::Write` and std traits is rejected, and so are the conversions to `Box<[T]>`
  that its matrix row lists. Drop glue is rustc's `drop_in_place` shim, and that of
  a `dyn` value a dispatcher over the types coerced to it; a shim reaching std or alloc code (`Vec`,
  `Rc`) is rejected there. Unwinding is not modelled (`-Cpanic=abort`): after
  a panic no destructor runs. Allocation failure is assumed away (natively `Box::new` aborts;
  Kani does the same). An over-aligned `T` (`#[repr(align(64))]`) gets
  ESBMC's unpadded size, which safe code cannot observe.
- `--symbol-table-only` is rejected for Rust, so lowered symbols are checked
  through `--goto-functions-only` only.
- The shift-amount mask is unreachable while rustc emits the shift assert;
  no fixture can observe it.
- The oracle samples wide nondet values (boundaries, source literals,
  random); for those fixtures it is evidence, not a proof. Fixtures with no
  `test.desc` verdict are not checked.

## `Ord::clamp` increment (formatted-assert metadata in core bodies)

`Ord::clamp` on integers, `char` and other scalars no longer stops at
`fmt::rt::ArgumentType`. The new fixtures replace `unsupported_ord_clamp`:
`ord_clamp_pass` (symbolic bounds, `lo <= hi` assumed; result in range and
equal to `a`, `lo` or `hi`), `ord_clamp_fail` (`min > max` reachable, reported
at the inlined `assert!` with its message), `ord_clamp_bounds_fail` (wrong
claim on the result). Environment of this run: Z3 only (Bitwuzla's CaDiCaL
download is blocked), LLVM 20, Kani not run. All 331 Rust fixtures pass under
`--z3`; the three new ones agree with the native oracle (10343 runs for the
passing one; both failing ones panic at the reported line with the same
message). The Kani column was not re-measured in this run.

## Dyn upcast increment

`&dyn Sub` and `&mut dyn Sub` coerce to `&dyn Super` and `&mut dyn Super`
(also `dyn Sub + Send` to `dyn Sub`) without changing the tag. A dyn value's
tag now names its concrete type alone; each upcast records `(Sub, Super)` and
the lowering loop adds `(Super, C)` for every `(Sub, C)` before it builds
dispatchers, until no coercion is new. `Box<dyn Sub>` to `Box<dyn Super>`,
`dyn` to a trait without a principal and upcasts of other pointer types are
rejected as `unsupported Rust unsize coercion`.

Kani, same `oracle/adapt_kani.py` (Kani main shallow clone of 2026-12-16, 791
harnesses, 317 dropped), Z3, 60 s and 6 GB, 2 at a time; master `3812c9c31`
against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 155 (19.6%) | 157 (19.8%) |
| verdict differs | 10 (1.3%) | 10 (1.3%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 114 (14.4%) | 112 (14.2%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

New matches: `DynTrait/upcast` and `DynTrait/unsized_cast` (`check_ref`). No
harness changes outcome otherwise.

Environment of this run: Z3 only (Bitwuzla's download is blocked), LLVM 18,
Kani not run. All 356 Rust fixtures pass under `--z3` (352 on master, plus
four new fixtures; `unsupported_dyn_upcast` is renamed). The four new
fixtures agree with the native oracle (512 exhaustive runs, 10034 runs, and the
two `_fail` fixtures panic at the reported line with the same message), as do
`dyn_pass`, `dyn_key_pass` and `box_dyn_pass`. Mutation: skipping the upcast
closure makes all four `dyn_upcast_*` fixtures fail (`unreachable MIR block
reached` in the dispatcher). Coverage unmeasured.
## Float remainder increment (fmod)

`%` on `f32` and `f64` lowers to `ieee_rem2t` moved by `|rhs|` toward the
dividend's sign (`if2t`, `ieee_add2t`, `ieee_sub2t`; see the matrix row).
Environment of this run: Z3 only (Bitwuzla's CaDiCaL download is blocked),
LLVM 22, Kani not run. All 346 Rust fixtures pass under `--z3` (343 before,
minus `unsupported_float_rem`, plus four). The four new ones agree with the
native oracle: `float_rem_pass` 65536 runs (exhaustive over two `i8`, 90
feasible), `float_rem_special_pass` 10031 runs, and the two `_fail` fixtures
panic at the reported line with the same message. With plain `ieee_rem2t`
(mutation) `float_rem_pass` FAILED and both `_fail` fixtures read
SUCCESSFUL. A symbolic `fp.rem` is expensive under Z3: `float_rem_pass` is
restricted to `|a| <= 7`, `|b| <= 3` (8 s); over all `i8` it did not finish
in 500 s.

Kani, same `oracle/adapt_kani.py` (Kani main checkout, 791 harnesses, 317
dropped), Z3, 60 s and 6 GB, 3 and 2 at a time; master `52c4cd1d1` against
this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 155 (19.6%) | 155 (19.6%) |
| verdict differs | 10 (1.3%) | 10 (1.3%) |
| resource-limited | 7 (0.9%) | 9 (1.1%) |
| rejected by the frontend | 114 (14.4%) | 112 (14.2%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

The two `FloatingPoint/float_remainder.rs` harnesses (`check_f32_rem`,
`check_f64_rem`, fully symbolic `i8` operands) moved from the frontend to
resource-limited: they are translated but Z3 does not finish in 60 s. No
harness gained a match.

Frontend rejections on master (114) by the first message: calls into std
float methods (`exp`, `ln`, ...) 18, `alloc` macro code (`derive(Debug)`,
`vec!`) 13, `println!` 5, `Vec` methods 7, unsize coercions 7, `powf`/`powi`
3, raw pointer `wrapping_add` 3, 128-bit integers 4, the rest 1-2 each. These
are the stopping messages of the first rejected construct, not a per-feature
count.

## Print macros increment

`print!`, `println!`, `eprint!` and `eprintln!` lower `std::io::_print` and
`_eprint` to a goto when the calling body builds `fmt::rt::Argument`s only for
`bool`, `char`, integers, floats, `str` and references to them. The argument
expressions still run, so their side effects and overflow checks remain
(`print_macros_side_effect_fail`, `print_macros_overflow_fail`). Any other
argument type (user `Display`/`Debug`, derived `Debug`, `{:?}` of arrays) keeps
the `unsupported Rust call` diagnostic.

Kani measured with `oracle/adapt_kani.py` (791 harnesses, Z3, 40 s, 3 GB, 2 at a
time; Kani main shallow clone of 2026-12-15; 4 more harnesses than the 724 of
the earlier measurement because the clone moved), master `a75dedafa` against
this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 155 (19.6%) | 158 (20.0%) |
| verdict differs | 10 (1.3%) | 10 (1.3%) |
| resource-limited | 7 (0.9%) | 7 (0.9%) |
| rejected by the frontend | 114 (14.4%) | 111 (14.0%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

The gain is `Print/{main,no_semicolon,side_effects}`. `Print/arg_not_moved`
needs `#[derive(Debug)]`. Frontend rejections on master by callee or type
(callees printed in a scratch driver build): `Vec::new` 11, `io::_print` 5,
`vec::from_elem` 4, `ToString::to_string` 3, `From::from` 3, `fmt::format` 2,
std float methods (`sin`, `cos`, `exp`, `log`) 18, unsize coercions 7 (`Rc`,
tuple tails, `dyn` upcast), `Box<MaybeUninit<[T; N]>>` 5, `Box<dyn FnOnce>` 4,
`Rc`/`Arc`/`Box<dyn Error>` 5. `Vec` (alloc) is the largest single construct;
dyn upcast and `Box<dyn FnOnce>` are the smaller next candidates.

Environment of this run: Z3 only (Bitwuzla's download is blocked), LLVM 18,
Kani not run, coverage unmeasured. All 347 Rust fixtures pass under `--z3`;
the four new `print_macros_*` fixtures agree with the native oracle (512
exhaustive runs for the passing one; each failing one panics at the reported
line with the same message). Mutation checks: removing the argument-type check
makes `unsupported_print_user_display` verify SUCCESSFUL (the assertion inside
`Display::fmt` is skipped); rejecting `_print` fails all four `print_macros_*`.

## Vec increment

`Vec<T>` of sized elements without drop glue lowers from alloc's exported MIR;
the allocator symbols, `NonNull::dangling`, `ctpop`, `Alignment` and niche
`usize` constants are the new lowerings (see the matrix row). A `Vec` of
elements with drop glue still stops at the `drop_in_place` of its slice.

Results of this run (Z3 only: Bitwuzla cannot be built here because the
CaDiCaL download is blocked; LLVM 18; coverage unmeasured; `ctest -LE
regression` not run, only `src/rust-frontend` and fixtures changed):

- Rust fixtures: 385/385 under `--z3` (master 374/374, plus 11 new).
- Native oracle: 10/10 new verdict fixtures agree (`vec_nondet_pass` and
  `vec_pop_pass` on 8-bit/wide boundaries and 10000 random inputs;
  `vec_grow_pass` exhaustive over `u8`; each `_fail` panics at the line and
  message ESBMC reports).
- Kani 0.68.0: 9/9 verdicts agree. For `vec_index_fail` and
  `vec_pop_empty_fail` Kani names a line inside std (the failing check's
  message is the same), ESBMC the call site.
- Mutation checks (a copy of the sources, rebuilt, restored): `realloc` as
  `malloc` (contents lost) fails `vec_grow_pass`; allocations of one byte
  fail `vec_push_pass`, `vec_two_pass`, `vec_nondet_pass`; a null instead of
  the static for `dangling` fails `vec_empty_slice_pass` and `vec_push_pass`
  (core's `from_raw_parts` precondition).
- Kani suite subset, `oracle/adapt_kani.py` on the 47 files of Kani main
  (shallow clone of 2026-12-16) that mention `Vec`: 39 harnesses (15 dropped
  for Kani APIs), Z3, 40 s, 3 GB: matches Kani 5 (12.8%), differs 0, resource
  limited 1 (2.6%, `Vectors/push.rs`), rejected by the frontend 21 (53.8%),
  by rustc 12 (30.8%). The master column was not re-measured on this subset.
  Whole-suite numbers (791 harnesses) were not re-measured.
- Frontend rejections still on `Vec`: `vec!` (`Box<MaybeUninit<[T; N]>>`),
  `extend`, `sort_by_key`, `into_iter`, `Vec<Vec<_>>`, nondet-length vectors.

Next candidates: `Vec::iter` and `into_iter` (iterator over `NonNull`),
`vec!`, strings.
## Mutable statics increment

`static mut` and statics with interior mutability (atomics, `Cell`) are
globals assigned their initializer once, in the first block of the entry
function. Each access is `address_of2t` of the global; a `static mut` read or
write in `unsafe` reaches it through the temporary rustc makes for the access
(`_2 = const {alloc: *mut T}`), whose dereference is allowed when that
temporary is assigned only that constant. Lowered `main` of
`static_mut_fail` begins `ASSIGN COUNTER=0;` and `bump` does
`ASSIGN const#24=&COUNTER; ... ASSIGN _2_overflow=overflow("+", *_1, 1);
ASSIGN _2=*_1 + 1;` after rustc's null check on `_1`; the alignment check
holds for a `u32` array.

Fixtures: 395/395 under Z3 (Bitwuzla's download is blocked here, so not run
under it). New: `static_mut_{pass,fail,overflow_fail,ref_pass,ref_fail}`,
`static_atomic_{pass,fail}`, `static_cell_{pass,fail}`,
`unsupported_static_mut_{dyn,raw_pointer}`, `unsupported_null_pointer_constant`;
removed: `unsupported_unsafe_static_mut`, `unsupported_static_atomic` and
`unsupported_static_atomic_ref` (now verify SUCCESSFUL). Oracle: the nine
verdict fixtures agree with the native oracle (256 exhaustive runs for the
`u8` ones; each failing one panics at the reported line) and with Kani 0.68.0
(9/9, same check and line). Mutations: skipping the initial assignment fails
`static_mut_pass`, `static_mut_ref_pass`, `static_atomic_pass`,
`static_cell_pass`; assigning the initializer before each borrow fails those
and `static_mut_fail`, `static_mut_ref_fail`, `static_cell_fail`.
An earlier draft of the change lowered the null constant of `ptr::null()` as
the address of a temporary (`FunctionSymbols/fn_item_address` flipped to a
differing verdict); raw pointer constants are now lowered only for a
registered mutable static, and `unsupported_null_pointer_constant` pins it.

Kani (`oracle/adapt_kani.py`, main shallow clone of 2026-12-16, 791
harnesses, 317 dropped), Z3, 30 s and 3 GB, 3 at a time; master `f46478500`
against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 167 (21.1%) | 173 (21.9%) |
| verdict differs | 10 (1.3%) | 10 (1.3%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 172 (21.7%) | 166 (21.0%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gains: `Static/{main,method_static_var,static_const_same_bytes}` and
`Drop/{drop_concrete,drop_dyn_pointer,forget_no_drop}`. The rustc column is
lower than in earlier runs because this environment builds against LLVM 18
and a Kani clone of the same date; compare master and PR columns only.
First diagnostics of the 172 master frontend rejections: calls 64 (std float
methods 18, `alloc` macros 14), local types 35, `unsafe` calls 17, constants 16
(of which 6 were `static mut` and are gained here), raw pointer dereference in
the crate 11, expressions 11, unsize coercions 7, transmute in the crate 6, fn
pointer comparison 2, other 3. The `unsafe` pointer operations (`ptr::read`,
`ptr::write`, `offset_from`, `copy_nonoverlapping`) with raw pointer dereference
total 28 and depend on the driver's unsafe policy; among safe constructs the
local types (not itemised) and std float methods are the largest.

Environment of this run: Z3 only, LLVM 18, Kani 0.68.0 run, coverage
unmeasured.

## Wrapping pointer offsets increment

`intrinsics::arith_offset` (behind `ptr::wrapping_add`, `wrapping_sub`,
`wrapping_offset`, `wrapping_byte_add`) lowers to the `Offset` statement used
for `intrinsics::offset`: `add2t` on the pointer by an `isize`, scaled by
the pointee size. `wrapping_add(usize::MAX)` is a step of -1 element. Only a
thin pointer with an `isize` count is accepted; anything else keeps the
`unsupported Rust call` diagnostic.

Kani, same `oracle/adapt_kani.py` (Kani main shallow clone of 2026-12-16, 791
harnesses, 317 dropped), Z3, 40 s and 3 GB, 3 at a time; master `217d883b3`
against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 162 (20.5%) | 165 (20.9%) |
| verdict differs | 10 (1.3%) | 10 (1.3%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 105 (13.3%) | 102 (12.9%) |
| rejected by rustc | 505 (63.8%) | 505 (63.8%) |

The gain is the three harnesses of `Pointers/wrapping_add_not_ub`. Remaining
frontend rejections on master, by construct (first diagnostic, one harness
each unless counted): `Vec`/`vec!` methods about 12 (claimed by another PR),
std float methods (`exp`, `ln`, `sin`, `cos`, `log2`, ...) 18, `powi`/`powf` 3,
`String`/`&str` conversions 5, unsize coercions 3, fn pointer comparison 2,
tuple-struct constructor as `Fn` value 3, `Rc`/`Box<dyn FnOnce>` 3, thread
locals 2.

Environment of this run: Z3 only (Bitwuzla not built; the default solver
therefore is Z3), LLVM 18, Kani not installed so not run, coverage
unmeasured. All 377 Rust fixtures passed under `--z3` before the merge of master; after merging master 409/409 pass under `--z3` (374 before, plus
`ptr_wrapping_pass`, `ptr_wrapping_fail`, `ptr_wrapping_scale_fail`). The
three new fixtures agree with the native oracle (12048 runs for the passing
one, 8-bit exhaustive plus boundary and 10000 random; both failing ones
panic at the reported line with the same message). Mutation: lowering
`arith_offset` as the identity makes `ptr_wrapping_pass` and
`ptr_wrapping_scale_fail` fail. No reject fixture: the public API reaches
`arith_offset` only with a thin pointer.

## Constructors as function values increment

A call to a tuple-struct or enum-variant constructor through `Fn`, `FnMut` or
`FnOnce` (`Some(x).map(Local)`, `.map(Some)`, `.map(Wrapping)`,
`apply(E::C, x, y)`) lowers to the `Aggregate` statement a direct
construction uses. Before, the callee was a constructor with no MIR and the
call stopped at `unsupported Rust generic or associated call` inside core's
`Option::map`.

Kani, same `oracle/adapt_kani.py` (Kani main shallow clone of 2026-12-16, 791
harnesses, 317 dropped), Z3, 40 s and 3 GB, 3 at a time; master `5c3182039`
against this PR, with only the driver library swapped:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 189 (23.9%) | 191 (24.1%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 10 (1.3%) | 10 (1.3%) |
| rejected by the frontend | 147 (18.6%) | 145 (18.3%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

The gain is `FunctionCall/ctor_as_fn_value` (two harnesses). The other
harness naming a constructor value, `Uninit/delayed_ub_cross_crate_ctor`,
does not change outcome. No other harness changes outcome.

Environment of this run: LLVM 18, Bitwuzla and Z3 built, Kani 0.68.0
(`cargo install kani-verifier`), coverage unmeasured (no C++ lines
changed). All 431 Rust fixtures pass under Bitwuzla and under `--z3`, after merging master (428
before, plus `ctor_fn_value_pass`, `ctor_fn_value_fail`,
`ctor_fn_value_variant_fail`). The three new fixtures agree with the native
oracle (10064 runs for the passing one; both failing ones panic at the
reported line with the same message) and with Kani (SUCCESSFUL, and FAILED at
the same check). Mutation: without the constructor case the three fixtures
are rejected; with variant 0 for every constructor `ctor_fn_value_variant_fail`
reads SUCCESSFUL and `ctor_fn_value_pass` is rejected (aggregate type
mismatch). No new reject fixture: the constructor-to-`fn` case keeps
`unsupported_ctor_fn_pointer`.

Remaining frontend rejections on master by construct (first diagnostic): see
the previous increment; this run did not re-rank them.

## vec! macro increment

`vec![a, b, c]` expands to `Box::new_uninit`, a write of the array through the
box's pointer to `MaybeUninit<[T; N]>`, and `box_assume_init_into_vec_unsafe`;
`vec![x; n]` is `alloc::vec::from_elem`. The driver admits these functions and
the checks and reservations nested in `Vec` methods (`lowerable`,
`vec_macro_helper`). `MaybeUninit<T>` is lowered as a struct holding only its
`value` member, so it has `T`'s size and `Box<MaybeUninit<T>>` allocates `T`.
Lowered `main` of `vec![1u8, 2, 3]` assigns `_10->value.value.0={ 1, 2, 3 }`
and `box_assume_init_into_vec_unsafe` builds
`{ .data=&(*_3.0.pointer.pointer)[0], .len=3 }`. For `vec![7u8; 3]` the
lowered `write_bytes` is `IF const#34 >= new_len THEN GOTO 12; ASSIGN
dst[const#34]=(unsigned char)val; ASSIGN const#34=const#34 + 1; GOTO 11`, and
zeroed allocation is `ptr=MALLOC(signed char, len)` followed by the same loop
with `0`.

Results of this run (Z3 only: Bitwuzla cannot be built here because the CaDiCaL
download is blocked; LLVM 18; coverage unmeasured; `ctest -LE regression` not
run, only `src/rust-frontend` and fixtures changed):

- Rust fixtures: 428/428 under `--z3` (after merging master at `d13771cd2`+; new: `vec_macro_*` 9,
  `box_slice_*` 4, `unsupported_vec_macro_*` 3; removed
  `unsupported_vec_macro` and `unsupported_box_slice`, which now verify or
  are replaced).
- Native oracle: 13/13 new verdict fixtures agree (`vec_macro_list_pass`,
  `vec_macro_repeat_pass` exhaustive over `u8`; each `_fail` panics at the line
  and message ESBMC reports; `box_slice_leak_fail` is a LeakSanitizer report).
- Kani 0.68.0: 11/12 verdicts agree; for `vec_macro_index_fail` Kani names a
  line inside std (the failing check's message is the same), ESBMC the call
  site. `box_slice_leak_fail` has no Kani counterpart.
- Mutation checks (a copy of `rust_mir.cpp`, rebuilt, restored): the `write_bytes`
  pattern as 0 fails `vec_macro_repeat_pass`, `vec_macro_byte_fail`,
  `vec_macro_repeat_fail`; skipping the zeroing loop fails
  `vec_macro_repeat_pass`; a loop bound of `> count` fails
  `vec_macro_repeat_pass`, `vec_macro_byte_fail`; freeing the slice struct
  instead of its data pointer fails `box_slice_leak_pass`.
- A first version passed the `Box<[T]>` struct to `free`: verdicts were
  unchanged without `--memory-leak-check` and Z3 aborted with a sort mismatch
  under it, so `box_slice_leak_pass` pins the data-pointer free.

Kani suite (`oracle/adapt_kani.py`, main shallow clone of 2026-12-16, 791
harnesses, 317 dropped), Z3, 30 s and 3 GB, 3 at a time; master `d13771cd2`
against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 176 (22.3%) | 180 (22.8%) |
| verdict differs | 11 (1.4%) | 11 (1.4%) |
| resource-limited | 10 (1.3%) | 12 (1.5%) |
| rejected by the frontend | 161 (20.4%) | 155 (19.6%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gains: `Closure/main`, `Vectors/{vector_extend,vector_extend_fail}` and
`NondetVectors/main` `minimal2`; `NondetVectors/main` `main` and `vec3772` move
from rejected to resource-limited (nondet-length vectors). No harness changed
verdict. Frontend rejections on this PR by first diagnostic: calls 56, local
types 28, `unsafe` calls 19, raw pointer dereference in the crate 12,
expressions 12, constants 10, unsize coercions 7, transmute in the crate 6,
fn pointer comparison 2, other 3.

Not supported: `vec![x; n]` of elements with drop glue (the `drop_in_place`
of the elements), of tuples and structs (the `Clone` shim is not a lowered
function), of floats (`IsZero` reads `to_bits`); `vec![x; n]` of a nonzero
element wider than 8 bits runs `extend_with`, where a failing property takes Z3
over 20 s, as it already did for `Vec::resize`.

Next candidates: `Vec::iter`/`into_iter`, `Clone` of tuples and derived
`Clone` (`vec![(a, b); n]`), `String`.

## Unsafe pointer offset increment

An `unsafe` call in the crate to core's `offset`, `add`, `sub` or `offset_from`
is admitted (`lower`'s allowlist), so core's own MIR runs with its
`precondition_check` of the address calculation, and the call reaches
`intrinsics::offset` (`add2t` on the pointer, as for `wrapping_add`) or
`ptr_offset_from`. The signed `ptr_offset_from` shares `Op::OffsetFrom` with the
unsigned one: `sub2t` of the pointers, cast to the destination's type, behind
`ASSERT SAME-OBJECT(self, origin)`. A zero-sized pointee fails core's own
`0 < pointee_size` assertion. Lowered `offset_from`: `ASSERT SAME-OBJECT(self,
origin); ASSUME SAME-OBJECT(self, origin); ASSIGN _0=self - origin;`.

Not supported, still `unsupported Rust unsafe call`: `ptr::read`, `ptr::write`,
`byte_add` and the other byte offsets, `copy_nonoverlapping`, `from_raw_parts`,
`alloc`. Soundness: a result outside its allocation is checked only when
dereferenced (as for `wrapping_add`, and as Kani without
`--extra-pointer-checks`), so an out-of-bounds `add` that is never read verifies
where Rust calls it UB.

Environment of this run: LLVM 18, Bitwuzla built from a git checkout of CaDiCaL
(the release tarball download is blocked), coverage unmeasured,
`ctest -LE regression` not run (only `src/rust-frontend` and fixtures changed).

- Rust fixtures: 440/440 under the default solver (Bitwuzla) and 440/440
  under `--z3` (8 new: `ptr_offset_{pass,fail,deref_fail,overflow_fail,
  from_fail,from_object_fail,from_zst_fail}`, `unsupported_ptr_{read,byte_add}`).
- Native oracle: 4/7 verdict fixtures agree. `ptr_offset_deref_fail` and
  `ptr_offset_from_object_fail` are undefined behaviour natively with no
  check (the first reads the next stack slot, which happened to be nonzero and
  panics at the same line with the assertion's message; the second does not
  panic): the oracle is blind there, ESBMC is right. `ptr_offset_from_zst_fail`
  panics with the same message at core's line 617 (not `#[track_caller]`),
  ESBMC at the call site. `ptr_offset_pass`: 14913 runs, none panics.
- Kani 0.68.0: 7/7 same verdict; the same check for 3/7 (`ptr_offset_pass`,
  `ptr_offset_fail`, `ptr_offset_from_fail`). For the other four Kani names a
  check of its own: `Offset in bytes overflows isize`, `Offset result and
  original pointer should point to the same allocation`, the dereference's
  assertion, and core's `pointee_size` assertion at a core line.
- Mutation (copy of `rust_mir.cpp`/`driver.rs`, rebuilt, restored): swapping
  the operands of the signed difference fails `ptr_offset_pass` and
  `ptr_offset_from_fail`; removing the four names from the allowlist fails
  `ptr_offset_pass`, `ptr_offset_deref_fail`, `ptr_offset_overflow_fail` and
  `ptr_offset_from_fail`.

Kani suite (`oracle/adapt_kani.py`, main shallow clone of 2026-12-16, 791
harnesses, 317 dropped), Z3, 30 s and 3 GB, 4 at a time; master `7aaae6abc`
against this PR (which also contains `03c41d1a3`, constructors as function
values: 2 of the 8 gains):

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 193 (24.4%) | 201 (25.4%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 12 (1.5%) | 12 (1.5%) |
| rejected by the frontend | 141 (17.8%) | 133 (16.8%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gains from this PR: `BinOp_Offset/main`, `Overflow/pointer_overflow_fail`,
`PointerOffset/{offset_from,offset_sub}`, `Uninit/{access-padding-init,
vec-read-init}`. Frontend rejections on master by first diagnostic: calls 54,
local types 28, `unsafe` calls 19 (after this PR 14: `ptr::read`/`write`, `alloc`,
`mem::zeroed`, `copy_nonoverlapping`, `from_raw_parts`, `as_ref`), expressions
12, constants 10, unsize coercions 7, transmute in the crate 6, fn pointer
comparison 2, other 3.

Next candidates: `ptr::read`/`ptr::write` and `mem::zeroed` (unsafe calls),
unsize coercions to `dyn` (7), `Rc`.

## `cttz` increment (trailing zeros)

Z3 only locally: Bitwuzla could not be built (its CaDiCaL download is refused,
as in earlier runs); CI runs both solvers. Rust fixtures under `--z3`, after
merging master: 514 of 514 pass. Mutation check (the lowering's bit order
reversed): `trailing_zeros_pass`, `trailing_zeros_nonzero_pass` and
`trailing_zeros_wrong_fail` fail, as they must. Native oracle (`oracle/run_oracle.py --esbmc-flag=--z3`)
on the five new fixtures and `leading_zeros_pass`: 6 agree, 0 disagree. Kani
not run (not installed). Coverage unmeasured. Kani suite: not re-measured;
the four Kani files that name `cttz` need `core_intrinsics` (E0725), which the
driver's `-Zallow-features=` rejects, so this increment moves no adapted
harness; its use is `trailing_zeros` in user code. Remaining integer
intrinsics rejected: none known from this change.

## `alloc::alloc` API increment

`std::alloc::{alloc, alloc_zeroed, realloc, dealloc}` are allowed in the
crate's `unsafe` code and lowered from alloc's MIR to the existing allocation
statements. Added checks, each a `code_assert2t`: `size != 0` for `alloc`,
`alloc_zeroed` and the new size of `realloc` (a zero-size layout is undefined
behaviour); `dynamic_size2t(ptr) == layout.size` for `dealloc` and for the old
size of `realloc`. The latter also covers `Vec`'s growth and drop, which call
the same functions: all 494 fixtures still pass.

- Fixtures: 15 new (`unsafe_alloc_pass`, `unsafe_alloc_leak_pass`, 11
  `_fail`, one `unsafe_alloc_leak_fail`, `unsupported_unsafe_layout_unchecked`);
  494/494 pass under Z3. Bitwuzla could not be built here (its CaDiCaL
  download is refused), so the Bitwuzla run is left to CI.
- GOTO: the call site is `rust::std::alloc::dealloc(_4, _5)`; the body reads
  `_6=layout.size`, asserts `(unsigned long int)DYNAMIC_SIZE(ptr.pointer) == _6`
  and then `FREE`s the pointer.
- Native oracle: `unsafe_alloc_pass`, `unsafe_alloc_leak_{pass,fail}` and
  `unsafe_alloc_zeroed_fail` agree (4/14). The other 10 are not panics
  natively: zero-size allocation, layout mismatch and heap overflow are
  undefined behaviour that the plain binary does not detect, `double_free`
  aborts in glibc (exit -6) and `use_after_free` reads the freed value;
  `unsafe_realloc_value_fail` panics at the same line, but the replay needs
  one input and the test case lists two (the second is the contents of the
  `realloc` object). These are the oracle's limits, not ESBMC's.
- Kani 0.68.0 (13 fixtures; `unsafe_alloc_leak_fail` has no Kani check):
  SUCCESSFUL on both passing fixtures and FAILED on all 11 `_fail`
  fixtures, 13/13 on the verdict. Five (`unsafe_alloc_bounds_fail`,
  `unsafe_alloc_realloc_bounds_fail`, `unsafe_alloc_use_after_free_fail`,
  `unsafe_realloc_value_fail`, `unsafe_alloc_zeroed_fail`) fail at the same
  user line; the other six fail inside Kani's allocator model: `__rust_alloc
  must be called with a size greater than 0` (also for `alloc_zeroed`),
  `rust_realloc must be called with a size greater than 0`, `rust_dealloc
  must be called on an object whose allocated size matches its layout`,
  `free argument must be NULL or valid pointer` (double free), and for
  `unsafe_realloc_layout_fail` `memcpy source region readable`. The checks
  ESBMC added (zero size, layout size) are therefore also Kani's.
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): replacing the three
  `size != 0` and the layout conditions by `true` fails the five fixtures that
  pin them (`unsafe_alloc_zero_size_fail`, `unsafe_alloc_zeroed_zero_size_fail`,
  `unsafe_dealloc_layout_fail`, `unsafe_realloc_layout_fail`,
  `unsafe_realloc_zero_size_fail`).

Kani suite (`oracle/adapt_kani.py`, Kani `4343409`, 791 harnesses, 317
dropped), Z3, 60 s and 6 GB, 4 at a time; master `f69f410fb` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 203 (25.7%) | 207 (26.2%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 12 (1.5%) | 12 (1.5%) |
| rejected by the frontend | 131 (16.6%) | 127 (16.1%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gains: `Realloc/two_reallocs`, `Uninit/addr-of-raw-pointee/{addr_of_uninit_pointee,
addr_of_uninit_field}`, `Uninit/alloc-to-slice`. `Uninit/alloc-zeroed-to-slice`
stops at `slice::from_raw_parts`. Master's 131 frontend rejections by first
diagnostic: `f32`/`f64` std methods (`exp`, `exp2`, `ln`, `sin`, `powf`, ...) 18
(libm intrinsics: results are not exactly modelled), local types 29, `unsafe`
calls 11 (`alloc` 5 before this PR, `mem::zeroed`/`uninitialized`,
`ptr::copy_nonoverlapping` with `Vec::set_len`, `from_raw_parts`, `as_ref`),
unsize coercions 7, transmute in the crate 6, `powi`/float `%` 4, core `mem`
calls 3, the rest 1-2 each.

Next candidates: `slice::from_raw_parts`, `mem::zeroed`, transmute of arrays
and bytes (6), unsize coercions to `dyn` (7).

## `Box<dyn>` upcast increment

`Box<dyn Sub>` to `Box<dyn Super>` (a supertrait, or the same principal trait
without `+ Send`/`+ Sync`) converts the pointer the box holds exactly as `&dyn
Sub` to `&dyn Super` does (`dyn_upcast`: the `data` and `vtable` fields are
copied into the target type). The tag names the concrete type, so it is kept;
`(Sub, Super)` is recorded so that Super's dispatchers cover every type
coerced to Sub. Only `src/rust-frontend/driver.rs` changes. A Box of a type
with drop glue is still rejected where it is created.

- Fixtures: 6 new (`box_dyn_upcast_{pass,send_pass,chain_pass}`, `_fail`,
  `_mut_fail`, `_leak_fail`); `unsupported_box_dyn_upcast` is removed (it now
  verifies). 523/523 Rust fixtures pass under Bitwuzla and under Z3 (master:
  518/518).
- GOTO: `up.0.pointer.pointer={ .data=_19.0.pointer.pointer.data,
  .vtable=_19.0.pointer.pointer.vtable }`, then `base(_21)`.
- Native oracle: 6/6 agree (exhaustive over 8-bit inputs; the leak fixture
  under LeakSanitizer). Kani 0.68.0: 5/5 agree (SUCCESSFUL on the three
  passing fixtures, FAILED at the same line on both `_fail` fixtures); the leak
  fixture has no Kani check.
- Mutation (copy of `driver.rs`, rebuilt, restored): dropping the
  `dyn_upcasts.push` fails the five fixtures that call through the upcast box.
- Unit tests: 972/972 pass. Coverage unmeasured (no Rust-frontend C++ line
  changed; `driver.rs` is not covered by gcov).

Kani suite (`oracle/adapt_kani.py`, Kani `4343409`, 791 harnesses, 317
dropped), Bitwuzla, 30 s, 4 at a time (one worker may have been killed by the
memory limit; the diff against master is exactly one harness); master
`9e034f0d3` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 209 (26.4%) | 210 (26.5%) |
| verdict differs | 13 (1.6%) | 13 (1.6%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 127 (16.1%) | 126 (15.9%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gain: `DynTrait/unsized_cast` (`check_box`). Still rejected, by first
diagnostic kind (master, 127): `f32`/`f64` std methods 18, unsize coercions
(tail-unsized structs, `*const dyn`, `Rc<dyn>`) 6, `fn` pointer comparison 2,
`mem` calls 3, `u128` niche enums 3, the rest local types (`Box<dyn Any>`,
`Box<dyn Debug>`, `dyn FnOnce`, coroutines, `Rc`, `RefCell`). Next candidates:
`*const dyn Trait` (`FatPointers/trait2`, `trait3`), `Box<dyn FnOnce>`.

## Float bits increment

`transmute` between `f32` and `u32`, and between `f64` and `u64`
(`to_bits`/`from_bits` in core) lowers to `rust_opt::float_bits`
(`convertert::float_bits`). `from_bits` is a `bitcast2t`. `to_bits` is
`if2t(isnan(x), nondet, bitcast2t(x))`, and a `code_assume2t` after it
restricts the nondet value to a NaN pattern (the bits without the sign bit
exceed the infinity's). Both solvers leave a NaN's bits free, so the guard is
what keeps `to_bits` of a NaN from depending on the SMT encoding. Only
`src/rust-frontend` changes; no irep2 change. The user crate's own transmutes
stay rejected (`transmute in the crate`). Previously `to_bits`,
`from_bits`, `is_sign_negative`, `is_normal`, `classify` and the `vec![x; n]`
fast path for floats stopped at `unsupported Rust expression`.

- Fixtures: 8 new (`float_bits_{const,roundtrip,nan,normal}_pass`,
  `float_bits_{sign,from,f64}_fail`, `vec_macro_float_pass`); the rejection
  fixture `unsupported_vec_macro_float` is removed (it now verifies).
  530/530 Rust fixtures pass under Bitwuzla and under Z3 (master: 523/523).
- GOTO (`to_bits`, `f64`): `ASSIGN tmp$1=(unsigned long int)self;` and
  `ASSUME !(isnan(self)) || (_0 & 9223372036854775807) > 9218868437227405312`
  (0x7FF0000000000000); `from_bits`: `ASSIGN _0=(float)v;` (a `bitcast2t`:
  `float_bits_const_pass` fails with a `typecast2t`).
- Native oracle: 8/8 agree under Bitwuzla (passing fixtures 2015-10032 runs
  each; the `_fail` ones replay ESBMC's inputs: `-0`, `2147483647`,
  `2.2250738585072014e-308`) and 3/3 `_fail` under Z3. Kani 0.68.0: 8/8 agree
  (SUCCESSFUL on the five passing fixtures, FAILED at the same line on the
  three `_fail` ones).
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): dropping the NaN
  `assume` fails `float_bits_nan_pass`; `bitcast2t` replaced by `typecast2t`
  fails `float_bits_const_pass` and `float_bits_roundtrip_pass`, and turns
  `float_bits_from_fail` SUCCESSFUL.
- Unit tests not run: nothing outside `src/rust-frontend` changed. Coverage
  unmeasured (`driver.rs` is not covered by gcov; no coverage build).
- Complexity gate: no function over threshold added or worsened
  (`convertert::expression` and `statement` untouched).

Kani suite (`oracle/adapt_kani.py`, Kani `main` cloned 2026-12-17, 791
harnesses, 317 dropped), Bitwuzla, 30 s, 4 at a time (one worker may have been
killed by the memory limit; the diff against master is exactly one harness);
master `92d1ce2cc` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 210 (26.5%) | 211 (26.7%) |
| verdict differs | 13 (1.6%) | 13 (1.6%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 126 (15.9%) | 125 (15.8%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gain: `ArithOperators/rem_float`. Still rejected, by first diagnostic kind
(master, 126): `f32`/`f64` std methods (`exp`, `sin`, ... intrinsics with no
exact result) 18, `core::num::f32` `powi`/`powf` 3, `mem` calls 3
(`discriminant`, niche enums), local types (`Box<dyn Any>`, `dyn FnOnce`,
coroutines, `Rc`, `RefCell`) about 30, `*const dyn` 4, `fmt` derive 2,
foreign items 3. Next candidates: `Box<dyn FnOnce>`/`Box<dyn Debug>` locals,
`mem::discriminant`.

## `size_of_val` increment

The `size_of_val` and `align_of_val` intrinsics, reached through
`mem::size_of_val` and `mem::align_of_val`, lower to a `usize` constant taken
from rustc's layout of the sized pointee (`Op::Use` of a constant; no C++ or
irep2 change). The pointer argument is not read. Previously core's
`mem::size_of_val` stopped at `unsupported Rust call`.

- Fixtures: 3 new. 526/526 Rust fixtures pass under Z3 (master: 523/523).
  Bitwuzla not run: it is not built in this environment (CaDiCaL download
  refused by the proxy), so the two-solver gate is open.
- GOTO (`size_of_val_padding_fail`): `rust::std::mem::size_of_val::<Padded>`
  assigns `_0=8` and the caller compares `_4 == 5`; the assertion is present.
- Native oracle: 2/2 agree (the passing fixture exhaustively; the failing one
  panics at line 11 with ESBMC's message). Kani 0.68.0: 2/2 agree (SUCCESSFUL,
  and FAILED at line 11).
- Mutation (copy of `driver.rs`, rebuilt, restored): adding 1 to the size
  fails `size_of_val_pass`.
- Complexity gate: no increase. Coverage unmeasured (no
  `-DENABLE_COVERAGE=On` build); the change is Rust code in `driver.rs`.

Kani suite (`oracle/adapt_kani.py`, Kani `4343409`, 791 harnesses, 317
dropped), Z3, 30 s, master `92d1ce2cc` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 208 (26.3%) | 211 (26.7%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 12 (1.5%) | 12 (1.5%) |
| rejected by the frontend | 126 (15.9%) | 123 (15.5%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gain: `Enum/discriminant_128bits`, `Enum/niche_many_variants`,
`Enum/niche_variants_with_data`. `Projection/slice_slice_projection`
(`size_of_val` of a slice) stays rejected. Master's 126 frontend rejections
by diagnostic: `unsupported Rust call` 51 (float `sin`/`cos`/`exp`/`log` 18,
`String`/`Vec`/`Path` constructors, `format_args` macros 5), `local type` 28,
`expression` 12, `constant` 10 (extern and thread-local statics), `unsafe
call` 7, `unsize coercion` 6, `transmute in the crate` 6, polymorphic
recursion 2.

## Byte-level transmute increment

`transmute` between plain integer data of equal size lowers to a new
`rust_opt::transmute`: `bytes_of` splits the source into `u8` values
(`typecast2t(u8, lshr2t(bits, 8*i))`, arrays by `index2t`, structs and tuples
by `member2t`), `from_bytes` regroups them for the destination
(`bitor2t`/`shl2t` of zero-extended bytes, `constant_array2t` or
`constant_struct2t`). This admits core's `to_{le,be,ne}_bytes` and
`from_{le,be,ne}_bytes` and the crate's own `transmute::<[u8; 4], u32>`. No
irep2 change. `plain_bytes` in `driver.rs` admits only integers, arrays,
tuples and non-SIMD structs of them whose layout size equals the sum of the
integer sizes and which have no niche. Previously every such transmute in the
crate was rejected and core's byte conversions stopped at `unsupported Rust
expression`. `unsupported_unsafe_transmute` now pins `u8` to `bool`
(`u8` to `i8` verifies, `transmute_bytes_pass`).

- Fixtures: 6 new (`transmute_bytes_{pass,endian_fail,nondet_fail,sign_fail,struct_fail}`,
  `unsupported_transmute_padding`), 1 changed (`unsupported_unsafe_transmute`).
  529/529 Rust fixtures pass under Z3 (master: 523/523). Bitwuzla not run:
  its build downloads CaDiCaL from GitHub, which this environment's proxy
  refuses (HTTP 403), so the two-solver gate is open.
- GOTO (`transmute_bytes_nondet_fail`, `u16` as `[u8; 2]`):
  `b={ (unsigned char)(0 | ((unsigned char)((unsigned char)(_3 >> 0))) << 0),
  (unsigned char)(0 | ((unsigned char)((unsigned char)(_3 >> 8))) << 0) }`;
  the bounds and `assertion failed` claims are present.
- Native oracle: 5/5 agree (passing fixture: 15005 runs, 8-bit exhaustive
  plus boundary and 10000 random; each `_fail` replays ESBMC's inputs and
  panics at the same line). Kani 0.68.0: 5/5 agree (SUCCESSFUL, and FAILED at
  the same line on the four `_fail` fixtures).
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): reversing the byte
  order in `from_bytes` fails `transmute_bytes_pass`.
- Complexity gate: no function over the threshold added (`bytes_of` 10,
  `from_bytes` 12). Coverage unmeasured (no `-DENABLE_COVERAGE=On` build).

Kani suite (`oracle/adapt_kani.py`, Kani `4343409`, 791 harnesses, 317
dropped), Z3, 30 s, 4 at a time; master `92d1ce2cc` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 208 (26.3%) | 210 (26.5%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 12 (1.5%) | 12 (1.5%) |
| rejected by the frontend | 126 (15.9%) | 124 (15.7%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gain: `Transmute/bytes_to_u32`, `Transmute/arr_to_struct`. Master's 126
frontend rejections by first diagnostic: `unsupported Rust call` 51 (`String`
and `Vec` constructors, `str::from_utf8`, `Path`, `f32`/`f64` math without an
exact result 18, `mem::size_of_val`), `local type` 28 (`Box<dyn FnOnce>` 4,
`Box<dyn Error/Write/Send>` 3, `Rc`/`Arc<Mutex<dyn>>`, `u128` niche enums,
coroutines), `expression` 12 (`powi`/`powf`, `NonNull` in alloc), `constant`
10 (extern and thread-local statics), `unsafe call` 7, `unsize coercion` 6,
`transmute in the crate` 6 (now 4), polymorphic recursion 2, `fn` pointer
comparison 2. Next candidates: `Box<dyn FnOnce>` (needs an unsized move out of
the box), `String`/`&str` construction.

## Bool ordering increment

MIR `Lt`, `Le`, `Gt` and `Ge` on `bool` (`false < true`) lower to `and2t`/`or2t`
of `not2t` of an operand in `logical()` (`rust_mir.cpp`); no driver or irep2
change. `bool::cmp`, `min` and `max` already lowered through core's MIR and are
now covered by a fixture. Previously these operators stopped at
`invalid Rust MIR: unsupported boolean operation`.

- Fixtures: 5 new (`bool_order_pass`, `bool_order_{direction,le,ge,cmp}_fail`).
  558/558 Rust fixtures pass under Z3 (553 existing plus 5 new). Bitwuzla is not built in
  this environment (meson's CaDiCaL download is refused with HTTP 403), so the
  default-solver run of the two-solver gate is open; this build's default solver
  is Z3, so both invocations ran Z3.
- GOTO (`bool_order_direction_fail`): `_9 = _10 && !_11` for `a > b`, then
  `ASSERT 0 // assertion failed: a > b` on the false branch; `bool_order_le_fail`:
  `_4 = !_5 || _6`.
- Native oracle: 5/5 agree (the passing fixture exhaustively, 4 of 4 inputs; each
  `_fail` panics at ESBMC's line with its message). Kani 0.68.0: 4/5 agree
  (the four `_fail` fixtures fail the same check); `bool_order_pass` is FAILED
  in Kani because of its symbolic-bool ordering bug (issue #5232, see the row).
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): lowering `gt` as `lt` and
  `ge` as `le` fails `bool_order_pass` and `bool_order_direction_fail`.
- Complexity gate: no increase. `git clang-format`: no change. Coverage
  unmeasured (no `-DENABLE_COVERAGE=On` build).

Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-17: 791 harnesses,
317 dropped), Z3, 30 s, 3 to 4 at a time, master `ac1761230` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 211 (26.7%) | 212 (26.8%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 13 (1.6%) | 13 (1.6%) |
| rejected by the frontend | 122 (15.4%) | 121 (15.3%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

New match: `Bool-BoolOperators/ordering/bool_other_comparisons`
(`bool_lt_truth_table` uses `kani::cover!` and is not adapted). Master's 122
frontend rejections by first diagnostic (rejected local type or callee read
from the message): `unsupported Rust call` 51 (float `sin`/`cos`/`exp`/`ln`/`powi`
and similar 24, `format!`/`vec!`/`String` macros and constructors 5, slice and
`str` ordering in core 3, rest 1 each), `local type` 28 (`Box<dyn>` of core
traits and `dyn Fn` locals about 10, unions 3, `u128` niches 3, coroutines 2,
`Rc`, `OsStr`, DST structs), `constant` 10 (extern and thread-local statics 6),
`unsize coercion` 8 (`*const dyn Trait` 4, DST tails 4), `expression` 8 (raw
pointer and `NonNull` casts), `transmute in the crate` 6 (claimed by #12281),
`unsafe call` 5, polymorphic recursion 2 (`Option::map` of a constructor), `fn`
pointer comparison 2, diverging call 1, boolean operation 1 (this PR). By
construct, the next candidates are `*const dyn Trait` (raw pointer to a dyn
value, 4 harnesses with `as_ref`), `dyn FnOnce`/`Box<dyn FnOnce>` (3) and
`u128` niche enums (3).

## `slice::from_raw_parts` increment

`slice::from_raw_parts` and `from_raw_parts_mut` called from the crate's
`unsafe` code are admitted (new `Op::ValidRange`, `rust_opt::valid_range`):
the call runs core's own body, and the statement before it dereferences the
first and last element when `len != 0`.

- Fixtures (7): `unsafe_slice_from_raw_parts_{pass,heap_pass}` and
  `_{len,start,align,freed,value}_fail`. Under Bitwuzla and under `--z3` the
  Rust fixtures pass 580 of 580 (573 before, 7 new).
- GOTO (`_len_fail`): `IF !(5 != 0) THEN GOTO 1; OTHER *_3; OTHER _3[5 - 1];
  1: FUNCTION_CALL _0 = rust::std::slice::from_raw_parts::<'_, u8>(_3, 5)`,
  then the `len()` assertion.
- Mutation (copy of `rust_mir.cpp`, `valid_range` made a no-op, rebuilt,
  restored): `_len_fail`, `_start_fail`, `_freed_fail` and `_align_fail` read
  SUCCESSFUL or lose their expected property.
- Native oracle: 3 of 7 agree (`_pass` 10018 runs, `_heap_pass`, `_value_fail`).
  The other four are undefined behaviour that native execution cannot observe
  (`_len`, `_start`, `_freed`: no panic) or reports at the same line from
  core's own precondition with another message (`_align`). Kani 0.68.0: FAILED on
  those four, SUCCESSFUL on both passing fixtures, so 7 of 7 verdicts agree
  (3 report the same check as ESBMC; for the others Kani fails inside its
  `from_raw_parts` contract, not at the user line).
- Shared code is untouched: only `src/rust-frontend` changed. Complexity gate:
  no increase. `git clang-format` (v18 here) and `rustfmt`: clean. Coverage
  unmeasured.

Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-17: 791 harnesses,
317 dropped), Z3, 30 s, 4 at a time, master `ac14e8164` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 214 (27.1%) | 215 (27.2%) |
| verdict differs | 12 (1.5%) | 12 (1.5%) |
| resource-limited | 13 (1.6%) | 13 (1.6%) |
| rejected by the frontend | 119 (15.0%) | 118 (14.9%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

New match: `Uninit/alloc-zeroed-to-slice`. Master's 119 frontend rejections by
first diagnostic: `unsupported Rust call` 51, local type 28 (`Box<dyn>` and
`dyn Fn*` locals about 10, `u128` niche enums 3, unions 3, coroutines 2), constant
10 (extern and thread-local statics 6, raw pointer constants 2), unsize
coercion 8, expression 8 (integer-to-pointer casts 2, `NonNull` casts 2),
unsafe call 5 (4 after this PR: `copy_nonoverlapping` on a generic `T` or
after `Vec::set_len` 2, `mem::zeroed` 1, `Slice/const_dangling_empty`, which then stops at
a raw pointer constant), transmute in the crate 4, fn pointer comparison 2,
polymorphic recursion 2, diverging call 1. Next candidates: raw pointer
constants (`NonNull::dangling().as_ptr()`, `const PTR: *const T`) and
integer-to-pointer casts (4 harnesses), `Box<dyn FnOnce>` (3), `u128` niche
enums (3).

## Struct padding increment

Structs, tuples and enum payloads are built by `padded_struct` (`rust_mir.cpp`):
each field is placed at a multiple of its alignment and the size is rounded up
to the struct's alignment, with explicit `u8[n]` members named `anon_pad#N`
(`pad_names.h`, as `clang-c-frontend/padding.cpp`). Alignment is the
natural one of a scalar (`access_alignment(type_byte_size)`), of an array
element or the maximum over a struct's non-padding members. Values of such a
type come from `padded_value` (aggregates, enum variants, `Ordering`, bytes
rebuilt by a transmute); `bytes_of` skips padding. No driver, FFI or irep2
change; no new irep2 construct.

- Fixtures: 3 new (`struct_padding_pass`, `struct_padding_value_fail`,
  `struct_padding_misaligned_fail`). 576/576 Rust fixtures pass under Bitwuzla
  and 576/576 under Z3 (573 existing plus 3 new; the 573 passed before the change).
- GOTO (`--goto-functions-only`, `P { a: u8, b: u32 }`): `DECL tag-P { unsigned
  char a; unsigned char [3] anon_pad#1; unsigned int b; } [2] s;`, so
  `size_of` is 8 and `&s[1]` is at offset 8.
- Native oracle: 3/3 agree (`struct_padding_pass`: 30736 runs, all feasible;
  both `_fail` fixtures panic at ESBMC's line with its message). Kani 0.68.0:
  3/3 agree (the same checks for the `_fail` fixtures). The oracle over the whole
  suite was not re-run (it takes over an hour on 4 cores); the existing fixtures'
  ESBMC verdicts are unchanged.
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): zero padding fails
  `struct_padding_pass` (false alignment failure) and `struct_padding_value_fail`.
  `struct_padding_misaligned_fail` still passes under the mutant: it guards
  against hiding real misalignment, not the padding.

Kani suite (`oracle/adapt_kani.py`, Kani checkout `6eb6985` of 2026-12-17:
791 harnesses, 317 dropped), Z3, 30 s, 4 at a time, master `066b5d7538` against
this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 214 (27.1%) | 220 (27.8%) |
| verdict differs | 12 (1.5%) | 6 (0.8%) |
| resource-limited | 13 (1.6%) | 13 (1.6%) |
| rejected by the frontend | 119 (15.0%) | 119 (15.0%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

New matches: `Array/array_init/{init_array_of_non_copystruct,
init_array_of_repr_c_struct,init_array_of_struct,init_double_array,init_option}`
and `ConstEval/slices/point_slice`, the six harnesses that failed
`Incorrect alignment`. The 6 remaining differences are `Slice/const_dangling_empty`
(`check_empty_str`), `Slice/empty_slice_fail`, `Static/static_value` (2) and
`Unwind-Attribute/fixme_lib` (2, a Kani `fixme` test). Master's 119 frontend
rejections by first diagnostic: `unsupported Rust call` 51 (float std
methods 21), `local type` 28, `constant` 10, `unsize coercion` 8,
`expression` 8, `unsafe call` 5, `transmute in the crate` 4, polymorphic
recursion 2, `fn` pointer comparison 2, diverging call 1. Next candidates: `repr(u128)`/`i128`
enum discriminants (the driver's `u64::try_from(discr.val)` in `enumeration`; the three
`Enum/niche_start_u128` harnesses stop there, and a trial patch showed they
then stop at a 128-bit field read through a reference, an `Option::map`
instance and a transmute; the 128-bit read is fixed by this PR), `*const dyn
Trait` (4), `dyn FnOnce` (3).

## Raw dyn pointer increment

`*const T as *const dyn Trait` (MIR `PointerCoercion(Unsize)` on raw pointers),
`*const dyn Sub` to `*const dyn Super` and the `PtrToPtr` between equal `dyn`
pointer types that rustc emits after an unsize coercion are lowered as the
reference forms are: the `{data, vtable}` struct is built or copied with the
same tag. Driver change only (`driver.rs`, two arms); no FFI, C++ or irep2 change.

- Fixtures: 7 new (`raw_dyn_pass`, `raw_dyn_dispatch_fail`, `raw_dyn_mut_fail`,
  `raw_dyn_dangling_fail`, `raw_dyn_upcast_pass`, `raw_dyn_upcast_fail`,
  `unsupported_raw_dyn_as_ref`). 602/602 Rust fixtures pass under Bitwuzla and
  602/602 under Z3.
- GOTO (`raw_dyn_upcast_fail`): `ASSIGN _6=&b; ASSIGN _5=&(*_6); ASSIGN
  _4={ .data=(void *)_5, .vtable=0 };`.
- Native oracle: 5/6 verdict fixtures agree (`raw_dyn_pass`,
  `raw_dyn_upcast_pass`: 512 exhaustive runs each; each `_fail` panics at
  ESBMC's line with its message). `raw_dyn_dangling_fail` cannot agree: a read
  of a dead local is undefined behaviour and the native run does not panic
  (`unsafe_raw_deref_dangling_fail` is the same). Kani 0.68.0: 5/5 agree
  (`raw_dyn_dangling_fail` not run).
- Mutation (copies of `driver.rs`, rebuilt, restored): rejecting raw pointers in
  the unsize arm fails all 6 verdict fixtures; disabling the `PtrToPtr` arm
  fails `raw_dyn_pass`, `raw_dyn_dispatch_fail`, `raw_dyn_mut_fail` and
  `raw_dyn_upcast_fail`.

Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-17: 791 harnesses,
317 dropped), Z3, 30 s, 3 GB, 4 at a time, master `bb6a992b17` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 222 (28.1%) | 222 (28.1%) |
| verdict differs | 5 (0.6%) | 5 (0.6%) |
| resource-limited | 13 (1.6%) | 13 (1.6%) |
| rejected by the frontend | 118 (14.9%) | 118 (14.9%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

No harness changes outcome: `FatPointers/trait{2,3}{,_fail}` now pass the
coercion and stop at `<*const dyn T>::as_ref` (`unsafe call`), which this PR
leaves rejected. Master's 118 frontend rejections by first diagnostic: `local
type` 28, `call` 53 (std `f32`/`f64` methods 20, `Vec`/`String`/`vec!` 8, slice
comparison 3, ...), `constant` 11, `unsize coercion` 8 (4 of them this PR's
raw `dyn`), `expression` 8, `transmute in the crate` 4, `unsafe call` 3,
`fn` pointer comparison 2, polymorphic recursion 2, diverging call 1.
Next candidate: `<*const T>::as_ref`/`as_mut` for `dyn` and slice pointees
(unlocks the four `FatPointers/trait*` harnesses).

## `Box<dyn FnOnce>` increment

`Box<dyn FnOnce(A..) -> R>` of closures and fn items (also `Box::new(&item)`)
can be coerced, called and dropped. Driver change only (`driver.rs`: `dyn_trait`
admits `FnOnce`; the call site passes the fat pointer of a by-value `dyn`
operand; the dispatcher accepts a by-value `dyn` receiver); no FFI, C++ or
irep2 change. rustc infers a closure's kind from the expected type, so a
closure written inside `Box::new(..)` is `FnOnce` and is called by value; a
closure bound first is `Fn` or `FnMut` and goes through `ClosureOnceShim`
(`box_dyn_fn_once_shim_*`, `box_dyn_fn_once_mutate_*`).

- Fixtures: 17 new (`box_dyn_fn_once_{pass,fail,item_pass,item_fail,ref_pass,
  ref_fail,overflow_fail,move_pass,mutate_pass,mutate_fail,shim_pass,shim_fail,
  generic_pass,leak_pass,leak_fail,drop_pass}`, `unsupported_box_dyn_fn_once_drop_glue`),
  1 removed (`unsupported_dyn_fn_once`, now supported). 654/654 Rust fixtures
  pass under Z3. Bitwuzla was not run: its CaDiCaL download returns 403 here.
- GOTO (`box_dyn_fn_once_pass`): `IF _1.vtable == 0 THEN GOTO 1; IF _1.vtable
  == 1 THEN GOTO 2` in `<dyn FnOnce(u8) -> u8 as FnOnce<(u8,)>>::call_once`,
  each case `_4=(closure*)_1.data; _0=main::{closure#0}(*_4, _2.0)`; in
  `<Box<dyn FnOnce(u8) -> u8> as FnOnce<(u8,)>>::call_once`:
  `_8=_3.0.pointer.pointer; _0=<dyn FnOnce..>::call_once(_8, args); _4=&_3;
  FREE(_4->0.pointer.pointer.data)`. For a `Fn`/`FnMut` closure the case calls
  `main::{closure#0}(_3, _2.0)` with the pointer.
- Native oracle: 16/16 verdict fixtures agree (exhaustive for the 8-bit
  nondets; each `_fail` panics at ESBMC's line with its message;
  `box_dyn_fn_once_leak_fail` leaks under LeakSanitizer). Kani 0.68.0: 13 agree,
  `_leak_fail` is not given to it (no leak check); `box_dyn_fn_once_item_{pass,fail}` get no
  verdict (2) because Kani's own compiler panics on a `Box<dyn FnOnce>` of a bare fn
  item (checked on a minimal Kani harness: not an ESBMC disagreement).
- Mutation (copies of `driver.rs`, rebuilt, restored): disabling the
  `ClosureOnceShim` arm fails the four `mutate_*`/`shim_*` fixtures; reversing
  the dispatcher's switch targets fails `box_dyn_fn_once_pass` and
  `box_dyn_fn_once_item_pass`; passing the data pointer instead of the value
  fails 10 fixtures.

Kani suite (`oracle/adapt_kani.py` adaptation, Kani checkout of 2026-12-17: 791
harnesses, 317 dropped), Z3, 30 s, 3 GB, 4 at a time, master `c39cd95ba` against
this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 223 (28.2%) | 225 (28.4%) |
| verdict differs | 5 (0.6%) | 5 (0.6%) |
| resource-limited | 5 (0.6%) | 5 (0.6%) |
| other (unwinding does not stop) | 8 (1.0%) | 8 (1.0%) |
| rejected by the frontend | 117 (14.8%) | 115 (14.5%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

New matches: `DynTrait/{boxed_closure,dyn_fn_once}`. The other two harnesses that
stopped at `Box<dyn FnOnce>` stay rejected: `Drop/drop_after_move_closure_call`
(a closure with drop glue) and `DynTrait/nested_closures` (`Box<Box<dyn
FnOnce>>`). Master's 115 remaining frontend rejections, by the construct the
diagnostic stops at: local types 34 (`Box<dyn Error/Write/Any>`, `Arc`/`Rc`
of `Mutex`/`dyn`, `Option` of a niche enum 4, `&mut dyn Iterator` 2, `MaybeUninit<U>`,
async blocks, ...), std float methods (`exp`, `log`, `sin`, `cos`, `powf`,
`powi`) 21, calls into alloc and `String`/`Vec` 14, constants 11 (thread locals,
foreign items, extern statics), `unsafe` calls 7 (`as_ref` of unsized
pointers 4, `mem::zeroed`, `copy_nonoverlapping` with `mem::uninitialized`), unsize
coercions 4, `transmute` in the crate 4, `fn` pointer comparison 2, polymorphic
recursion 2, expressions 4-6, slice comparison 3. Float transcendental methods
have no exactly specified result and stay rejected. Next candidates: `Option`
of niche enums (4 harnesses), `mem::zeroed` for plain types, `Box<Box<dyn
FnOnce>>`.

Environment of this run: Z3 only (Bitwuzla's CaDiCaL download is refused),
LLVM 18, Kani 0.68.0 installed and used, coverage unmeasured (no C++ line
changed).


## Unsized `as_ref` increment

`<*const T>::as_ref` and `as_mut` accept a `dyn` or slice/`str` pointee. A raw
`dyn` pointer cast to its thin pointer (core's `is_null`) is `typecast2t` of the
struct's `data` member, as `str::as_ptr` already was; a raw slice pointer gets
`ValidRange` (`valid_range` in `rust_mir.cpp` now also takes the slice struct
itself) before the call. `NonNull<[T]>::as_ref`/`as_mut` stay rejected.

- Fixtures: 8 verdict fixtures and `unsupported_unsized_as_ref_nonnull_slice`;
  `unsupported_raw_dyn_as_ref` is removed (its program now verifies, as
  `unsafe_unsized_as_ref_dyn_pass`). 610/610 Rust fixtures pass under Z3;
  Bitwuzla was not built in this run (the CaDiCaL download is refused), so
  that column is not run.
- GOTO (`unsafe_unsized_as_ref_slice_oob_fail`): `IF !(_8.len != 0) THEN GOTO 1`,
  `OTHER _8.data[_8.len - 1];`.
- Native oracle: 5/8 agree (`dyn_pass`: 512 exhaustive runs, `slice_pass`:
  65536; the `dyn_dispatch`, `dyn_mut` and `slice_value` `_fail` fixtures panic
  at ESBMC's line). The other 3 are undefined behaviour that does not panic
  natively (`dyn_dangling_fail`, `slice_dangling_fail`, `slice_oob_fail`); Miri
  reports UB at `as_ref`'s `&*self` for all three. Kani 0.68.0: 8/8 verdicts
  agree; on the 3 UB fixtures at its own check (a core line, or the assertion).
- Mutation (copies of `driver.rs`, rebuilt, restored): without the `ValidRange`
  emission `slice_dangling_fail` and `slice_oob_fail` read SUCCESSFUL; without
  the `dyn` cast `dyn_pass` and `dyn_dispatch_fail` are rejected.
- Limitation: a `dyn` pointee has no range check at the borrow, so a dangling
  `dyn` pointer is caught only when a method reads `self`, as for `&*p`.

Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-17: 791 harnesses,
317 dropped), Z3, 30 s, 3 GB, 3 at a time, master `80a48d42b` against this PR,
driver library and binary swapped:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 222 (28.1%) | 226 (28.6%) |
| verdict differs | 5 (0.6%) | 5 (0.6%) |
| resource-limited | 13 (1.6%) | 13 (1.6%) |
| rejected by the frontend | 118 (14.9%) | 114 (14.4%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

New matches: `FatPointers/trait{2,3}{,_fail}`. The PR's 114 frontend
rejections by Kani directory: `Intrinsics` 28, `DynTrait` 8, `Uninit` 6,
`Strings` 6, `Slice` 6, `Vectors` 5, `FunctionSymbols` 5, `Drop` 5, the rest 1-4
each; the per-construct ranking was not re-measured in this run.

## `Vec::set_len` increment

`Vec::set_len` called from the crate's `unsafe` code is no longer rejected as an
unsafe call; the driver lowers alloc's body like any other `alloc` callee. The
precondition `new_len <= capacity()` is core's own `precondition_check`
(`ASSERT 0 // unsafe precondition(s) violated: Vec::set_len requires that
new_len <= capacity()` under `IF _3 == 0`), and the body is `ASSIGN self->len=new_len`.
Other unsafe `Vec` calls stayed rejected (`from_raw_parts` is supported since PR vrs/vec-from-raw-parts). Driver change only:
no FFI, C++ or irep2 change.

- Fixtures: `unsafe_vec_set_len_{pass,nondet_pass,capacity_fail,len_fail,
  index_fail,value_fail}` and `unsupported_unsafe_vec_from_raw_parts` (since removed).
  645/645 Rust fixtures pass under Z3; Bitwuzla was not built in this run
  (CaDiCaL download refused, apt's 1.7.4 is not accepted), so that column is
  not run.
- Native oracle: 5/6 verdict fixtures agree. `capacity_fail` panics with the
  same message natively but inside alloc (line 2188, `set_len` is not
  `#[track_caller]`), ESBMC reports the call line, as for `atomic_load_order_fail`.
- Kani 0.68.0: 6/6 verdicts agree; same check on 4/6. `capacity_fail` fails at
  Kani's own dereference check (it has no `set_len` precondition) and
  `index_fail` at core's index line.
- Mutation (copy of `driver.rs`, rebuilt, restored): without the whitelist
  entry all 6 verdict fixtures are rejected.
- Limitation: elements between the old and new length are not checked for
  initialisation, as for any read of malloc'd memory.

Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-17: 791
harnesses, 317 dropped), Z3, 30 s, 3 GB, 4 at a time, master `189d366f7`
against this PR: no harness changes outcome (227 match 28.7%, 5 differs 0.6%,
13 resource-limited 1.6%, 113 frontend 14.3%, 433 rustc 54.7%).
`Intrinsics/Copy/copy_nonoverlapping_append` moves past `set_len` and now
stops at core's slice comparison (`slice/cmp.rs`).

Master's 113 frontend rejections by construct (rejected local's type or
callee, printed by a scratch driver): `f32`/`f64` transcendental methods
(`exp`, `log`, `sin`, `cos`, `powf`, `powi`) 21, `Box<dyn>`/`Rc<dyn>`/`Arc`
locals 20, other local types (`Option<Signed>` niche enums, unions,
coroutines) 12, constants 9, transmutes 4, unsize coercions 4, library
calls and expressions in core about 20, unsafe calls 3 (`Vec::set_len` fixed
here, `mem::uninitialized`, `mem::zeroed`-like `assert_zero_valid`), fn
pointer comparison 2 (rejected deliberately: Rust leaves it unspecified).
Next candidate: `mem::zeroed` and `mem::uninitialized`, or slice comparison
in core (`slice/cmp.rs`).
## Diverging calls increment

A MIR `Call` with no return block (a `-> !` function, a function returning an
empty enum) used to be rejected as a `diverging call`, for direct calls and
calls through a `fn` pointer. The driver now sends the call with target
`SIZE_MAX` (`NO_TARGET`), and the converter emits the `code_function_call2t`
followed by `code_assume2t(false)` instead of a branch. The callee's panic or
assertion is reported as for any call; no path continues past the call.
`rust_mir.cpp` is the only C++ change (one branch in `terminator`); no shared
code changes.

- Fixtures: `diverging_call_{pass,fail}`, `diverging_call_after_fail`,
  `diverging_fn_pointer_{pass,fail}`, `empty_enum_return_{pass,fail}`;
  `unsupported_diverging_call` and `unsupported_diverging_fn_pointer` are
  removed and `unsupported_empty_enum_return` became `empty_enum_return_fail`
  (their programs now verify). 642/642 Rust fixtures pass under Z3. Bitwuzla
  could not be built in this run (its dependency downloads are refused), so the
  default-solver column is not run.
- GOTO (`diverging_call_pass`): `FUNCTION_CALL:  rust::die(_7)` then
  `ASSUME 0` before the label of the block after the `if`.
- Native oracle: 7/7 agree (the two passing fixtures with 256 exhaustive runs
  each, the `_fail` ones panic at ESBMC's line). Kani 0.68.0: 7/7 agree, on
  the same line for the `_fail` ones.
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): without the call
  emitted for a no-target terminator the four `_fail` fixtures read
  SUCCESSFUL.
- Kani suite: not re-measured; `Never/fn_ptr_never_return` was the one harness
  last measured at a diverging call.
- Limitation: the `assume(false)` after the call is not observable by a fixture,
  because a callee that never returns ends in its own `assume(false)` or a
  loop; it keeps the lowering sound if a callee's body were lowered with a
  return edge.

## `compare_bytes` increment

Core compares slices whose element type is `BytewiseEq` (integers, `bool`,
`char`, arrays of them) with the `compare_bytes` intrinsic, and `Ord::cmp` on
`[u8]` takes its sign. The driver sends the call as `Op::CompareBytes` with
the byte count and a loop index; `rust_mir.cpp` emits the byte loop described
in the matrix. `unsupported_slice_eq_array` (slices of `[u8; 2]`, rejected at
`slice/cmp.rs`) is now `compare_bytes_nested_pass`; `Vec<u8> == Vec<u8>`,
`assert_eq!(Vec::new(), Vec::new())` (the empty-vector memcmp of Kani's
`MemCmpCpyZero/issue1489`) and `[u8]::cmp` verify. No shared code changes.

- Fixtures: `compare_bytes_{nested,vec_eq,cmp}_{pass,fail}` (6); 681/681 Rust
  fixtures pass under Bitwuzla and 681/681 under Z3.
- GOTO (`equal_same_length` for `u8`): `ASSIGN _5=0; ASSIGN const#8=0;`
  `compare8: IF const#8 >= size THEN GOTO end;`
  `IF !(_6[const#8] != _7[const#8]) THEN GOTO next;`
  `ASSIGN _5=_6[const#8] < _7[const#8] ? -1 : 1; GOTO end;`
  `next: ASSIGN const#8=const#8 + 1; GOTO compare8;` then `_0=_5 == 0`.
- Native oracle: 6/6 agree under Bitwuzla and under Z3 (the three passing
  fixtures exhaustively over 256 inputs, the three `_fail` ones panic at
  ESBMC's line with its message). Kani 0.68.0: 6/6 verdicts agree, the
  `_fail` ones on the same check and line.
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): with the difference
  test replaced by `false`, `compare_bytes_nested_fail` and
  `compare_bytes_vec_eq_fail` read SUCCESSFUL; `compare_bytes_cmp_fail` still
  fails (its expected `Less` is also wrong when the result is 0) and
  `compare_bytes_cmp_pass` is what catches it.
- Kani suite (`oracle/adapt_kani.py` harnesses, Kani checkout of 2026-12-18,
  799 harnesses after dropping, Z3, 30 s, 3 GB, plain BMC), master `6fe266acc`
  against this PR: matches 230 (28.8%) to 231 (28.9%), frontend rejections
  118 (14.8%) to 115 (14.4%), rustc 433 (54.2%) both, timeouts 6 to 8
  (1.0%), differs 5 to 6 (0.8%). `MemCmpCpyZero/issue1489` now matches.
  `Vectors/vector_extend_bytes` moves from a rejection to a failure at
  `Vec::extend`'s `copy_nonoverlapping is not modelled` assertion (the
  existing marker for an unlowered construct, so Kani's SUCCESSFUL reads as a
  difference); `copy_nonoverlapping_append` moves past the comparison and
  needs `--incremental-bmc` (plain BMC does not terminate on a `Vec` length).
- Master's remaining 115 frontend rejections by construct: calls 49
  (`f32`/`f64` transcendental methods 21, `String`/`Path`/`RefCell`, `fmt`
  macros), local types 31, constants 10, expressions 8, unsize coercions 5,
  transmutes 4, unsafe calls 2, polymorphic recursion 2, fn pointer
  comparison 2. `[T]` ordering (`<`) stops at `slice/cmp.rs:53` (an
  expression in core's `partial_compare`).
- Limitation: coverage of the added C++ lines unmeasured. Next candidates:
  `copy_nonoverlapping` on non-integer `u8`-compatible pointees in alloc
  (`Vec::extend` of slices), `[T]` ordering.

## Union increment

A `union` whose fields are integers, `()` or arrays of integers, with rustc's
layout size equal to its largest field's (no `repr(packed)`/`repr(align)`), is
a `union_type2t` (`rust_typet::union_`, built in `declare_types` from the same
field lists as a struct). A field access is `member2t`, so a read through
another field reinterprets the bytes little-endian. A construction
(`Op::UnionAggregate`) is `dst = nondet` followed by the assignment of the one
field written: the other bytes are unspecified in Rust, and the C frontend's
`constant_union2t` would zero them, which would let a read of unwritten bytes
verify. A `()` field has no bytes in Rust but one in ESBMC's union: the driver
reads it as `()`, drops writes to it, and borrows a fresh `()`. Other fields
(floats, `bool`, `char`, structs, references, `ManuallyDrop`, `MaybeUninit`),
a mismatch of layout size and a call writing to a `()` field are rejected
(`unsupported Rust local type`, `unit field of a union`). `alignment_of` in
`rust_mir.cpp` returns a union's widest member alignment for struct padding.
No irep2 change and no shared-code change.

- Fixtures: `union_{pass,partial_pass,overlap_fail,endian_fail,unit_pass,unit_fail}`
  new; `unsupported_union` became `unsupported_union_float` (a `u8`/`u16` union
  now verifies) and `unsupported_union_padded` is new. 683/683 Rust fixtures
  pass under Bitwuzla and 683/683 under Z3.
- GOTO (`union_partial_pass`, `--goto-functions-only`): `DECL tag-U u;
  ASSIGN u=NONDET( tag-U { unsigned char low; unsigned int whole; });` then
  `ASSIGN u.low=b;`. In `union_pass`, `w.whole=16909060;` for
  `Word { whole: 0x0102_0304 }`, and a `Holder` struct with a union field is
  padded as any struct (`unsigned char tag; unsigned char [3] anon_pad#1; tag-Word word`).
- Native oracle: 6/6 agree (`union_pass` 13160 runs, `union_partial_pass` 256
  exhaustive, `union_unit_pass` 1; the three `_fail` fixtures panic at ESBMC's
  line with its message). Kani 0.68.0: 6/6 agree
  (the same check for the `_fail` ones).
- Mutation (copy of `rust_mir.cpp`, rebuilt, restored): dropping the field
  assignment after the nondet makes `union_pass` and `union_partial_pass` fail.
  The `_fail` fixtures still fail under it, on the assertion their `test.desc`
  names. The nondet-versus-zero choice has no fixture: reading unwritten
  bytes is undefined in Rust, so the native oracle cannot replay it.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-18: 799
  harnesses, 317 dropped), Bitwuzla, 60 s, 3 at a time, master `6fe266acc`
  against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 234 (29.3%) | 237 (29.7%) |
| verdict differs | 5 (0.6%) | 5 (0.6%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 118 (14.8%) | 115 (14.4%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

  New matches: `Unit/main` and `Uninit/addr-of-raw-pointee/{addr_of_uninit_union_field,
  addr_of_initialized_local_union_field}`. The 7 `Uninit/fixme_union_copy_padding`
  harnesses and `addr_of_local_uninit_union_field` stay rejected (`union` with
  `MaybeUninit`, padded struct fields).
- Master's 118 frontend rejections by the construct they stop at (source line
  of the first diagnostic): unions 11, `String`/`ToString`/`to_owned` and
  `Path` calls 17, `Rc`/`Arc`/`Mutex` and `dyn` of core traits about 14,
  `Vec` iteration and `vec!` 6, `u128` niche enums 3, unsize coercions 7 (DST
  tails, `*const dyn`), `transmute` in the crate 6, thread-local and extern
  constants 9, `fn` pointer comparison 2, polymorphic recursion 2, raw
  integer-to-pointer casts 4. Unions were the largest single construct.
- Limitations: a pointer to a `()` field of a union does not alias the
  union's address (it points at a fresh `()`); a union read through a pointer
  of another type is a plain dereference of ESBMC's union object, which has no
  padding beyond its largest member.

## `Vec::into_iter` increment

`for x in v` and `v.into_iter().next()` on a `Vec<T>` of sized elements without
drop glue lower alloc's own `vec::IntoIter` bodies. Three edges needed
changes in `driver.rs`: `IntoIter` and the `DropGuard` inside its `Drop` are
whitelisted with `Vec` in `vec_method`; a transmute between two
`NonNull<_>` of sized pointees (`Vec::into_iter` retypes the buffer's
`NonNull<u8>`) is a pointer cast of the field; and core's `assert_eq!` in
`ExactSizeIterator::len`, whose optimised MIR holds `AssertKind::Eq` and
`None` as constants rather than moved locals, is decoded from the constants'
variants (`assert_kind`, `none_constant`). core's own `drop_in_place` of a
pointee that does not need drop is a goto, as rustc's glue is. No irep2 change
and no shared-code change.

- Fixtures: `vec_into_iter_{pass,empty_pass,len_pass,u32_pass}`,
  `vec_into_iter_{sum,end,len,u32}_fail`, `unsupported_vec_into_iter_{drop_glue,zst,collect}`.
  722/722 Rust fixtures pass under Z3 (711 before this PR). Bitwuzla was not
  run: its CaDiCaL dependency download is refused by this environment's
  proxy, so the PR is validated under Z3 only.
- GOTO: `ASSIGN _16.pointer=(unsigned int *)_23;` in
  `<Vec<u32> as IntoIterator>::into_iter` (the `NonNull` retype);
  `ASSERT 0 // assertion `left == right` failed` in
  `<IntoIter<u8> as ExactSizeIterator>::len` (`vec_into_iter_len_fail`).
- Native oracle: 8/8 agree (`vec_into_iter_pass` and `_len_pass` exhaustive
  over 256 inputs; the four `_fail` fixtures panic at ESBMC's line with its
  message). Kani 0.68.0: 8/8 agree (the same line for the `_fail` ones).
- Mutation (copy of `driver.rs`, rebuilt, restored): rejecting the constant
  `None` makes `vec_into_iter_{len_pass,pass,u32_pass}` fail; disabling the
  `NonNull` retype makes `vec_into_iter_{u32_pass,u32_fail}` fail
  (`vec_into_iter_pass` uses `u8`, which needs no retype).
- The `u32` fixtures would read SUCCESSFUL if the retype dropped the element
  size: `next` advances by `size_of::<T>()`, so the second `u32` is returned,
  not the second byte (`vec_into_iter_u32_pass`).
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-18: 799
  harnesses, 317 dropped), Z3, 20 s, 4 at a time, master `c4b004a70` against
  this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 234 (29.3%) | 236 (29.5%) |
| verdict differs | 6 (0.8%) | 7 (0.9%) |
| resource-limited | 14 (1.8%) | 15 (1.9%) |
| rejected by the frontend | 112 (14.0%) | 108 (13.5%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

  New matches: `Slice/empty_slice`, `Vectors/issue-763`. New difference:
  `Slice/extra_checks_fail` expects FAILED under Kani's
  `--extra-pointer-checks` (arithmetic on the dangling pointer of an empty
  `Vec`), a flag the adapter does not pass; the loop over an empty `Vec` is
  defined in Rust and ESBMC's SUCCESSFUL is the verdict without the flag.
  `Vectors/vector_extend_loop` moved from rejected to resource-limited.
- Master's 112 frontend rejections by the message at which they stop:
  transcendental `f32`/`f64` methods in std (`exp`, `exp2`, `ln`, `log2`,
  `log10`, `powf`, `sin`, `cos`) 19, `String`/`ToString`/`Path` calls about 15,
  `local type` (unions with `MaybeUninit`, `dyn`, coroutines, `Rc`) about 30,
  unsize coercions 5, `transmute` in the crate 4, extern and thread-local
  constants 7, `Vec` iteration 4. `MaybeUninit::uninit()` (a union aggregate
  on a type lowered as a struct) stops with `invalid Rust MIR: aggregate field
  type mismatch` instead of a diagnostic (2 harnesses); the next increment
  could lower or cleanly reject it.
- Limitations: a loop over two or more elements (`for x in v` with two pushes)
  does not finish in 100 s with Z3: the forward-condition query at k = 2 over
  the iterator's pointers is slow, while the same elements read by `next()`
  calls take 1 s; one element takes 4 s. Bitwuzla may differ. The fixtures
  therefore loop over one element. Reads through `ZST` pointers
  (`Vec<()>`), `collect`, elements with drop glue and `IntoIter::as_slice`
  stay rejected.

## Lexicographic comparison increment

`<`, `<=`, `>` and `>=` on arrays, slices and `&str` run core's `chaining_*`
bodies, which transmute a `ControlFlow<bool>` to a `u8`. A transmute of a
one-byte enum whose tag is a niche of its one `bool` or `u8` payload to `u8`
is `Op::EnumBits` (`niche_byte` in `driver.rs`, `convertert::enum_bits`): the
untagged variant's payload, otherwise `niche_start - niche_variants.start +
variant index` from rustc's layout. For `ControlFlow<bool>`: `Break(b)` is
`b`, `Continue(())` is 2. The same transmute in the crate's own `unsafe` code
stays `transmute in the crate`, and other enums are still rejected. No irep2
change and no shared-code change.

- Fixtures: `array_lex_cmp_{pass,i32_pass,fail}`, `slice_lex_cmp_{pass,fail}`
  (unequal lengths, subslices), `str_lex_cmp_{pass,fail}`. 710/710 Rust
  fixtures pass under Bitwuzla and 710/710 under Z3.
- GOTO (`--goto-functions-only`, `[1u8,2,3] < [1u8,3,4]`):
  `ASSIGN _7=x.discriminant == 1 ? (unsigned char)x.Break.0 : 2 + 0;`.
- Native oracle: 7/7 agree under Bitwuzla (`array_lex_cmp_pass` 65536
  exhaustive runs; the `_fail` fixtures panic at ESBMC's line), 3/3 `_fail`
  under Z3. Kani 0.68.0: 6/6 agree (`array_lex_cmp_pass` not run under Kani).
- Mutation (copy of `rust_mir.cpp`, restored): reading the payload as 0
  fails `array_lex_cmp_pass`, `array_lex_cmp_i32_pass` and `slice_lex_cmp_pass`.
  Changing `Continue`'s byte from 2 to 3 is not caught: core only tests the
  byte for being below 2, so no fixture can distinguish the values.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-18: 799
  harnesses, 317 dropped), Bitwuzla, 30 s, 4 at a time, master `d0204e7e7`
  against this PR: verdict matches Kani 238 (29.8%) -> 239 (29.9%), frontend
  rejections 112 (14.0%) -> 111 (13.9%); differs 6, resource-limited 10, rustc
  433 unchanged. New match: `LexicographicCmp/main`.
- This PR's 111 frontend rejections by diagnostic kind: `call` 49 (`std` math
  such as `sin`, `exp`, `powi`; `String`, `Vec` and `Path` library calls),
  `local type` 27, `constant` 10 (thread-local and `extern` statics),
  `expression` 7, `unsize coercion` 5, `transmute in the crate` 4,
  `unsafe call` 2, `polymorphic recursion` 2, `fn pointer comparison` 2
  (deliberate: Rust leaves the result unspecified), `invalid Rust MIR` 2,
  `Box<dyn>` with drop glue 1.
- Limitations: a `ControlFlow` or `Option` of a payload other than `bool`/`u8`
  transmuted to a byte, and any wider niche encoding, is rejected as
  `unsupported Rust expression`.

## Wide discriminants increment

`TypeInfo::discriminants` held one `u64` per variant and `u64::try_from`
rejected any enum whose discriminant needs more (`#[repr(i128)]` with
`i128::MAX`, `#[repr(u128)]` with `1 << 100`, a niche at `u128::MAX`). It now
holds two words per variant (bits 0-63, then 64-127); `rust_mir.cpp` passes
both to `constant()`, which already builds a 128-bit `constant_int2t`
from a high word. No FFI layout change, no irep2 change, no shared code.

- Fixtures: `enum_wide_discriminant_{pass,fail,unsigned_fail}`,
  `enum_wide_niche_fail`. 707/707 Rust fixtures pass under Z3; Bitwuzla could
  not be built in this run (its CaDiCaL download is refused), so the Bitwuzla
  column is not run.
- GOTO (`enum_wide_discriminant_fail`, `--goto-functions-only`): `w` is
  `tag-Wide { signed _ExtInt(128) discriminant; ... }` and the literal
  `Wide::B` assigns `.discriminant=0x10000000000000000000000000` (2^100).
- Native oracle: 4/4 agree (`enum_wide_discriminant_pass` 512 runs,
  exhaustive; the three `_fail` fixtures panic at ESBMC's line with its
  message). Kani 0.68.0: the two `Option` fixtures (`enum_wide_discriminant_pass`,
  `enum_wide_niche_fail`) give no verdict, because Kani's compiler panics on
  `Option<Signed>` (its own issue #5024, which `Enum/niche_start_u128`
  regresses); `enum_wide_discriminant_fail` and `_unsigned_fail` agree (the
  same check, line 12). 2 of 4 agree, 2 no verdict, 0 disagree.
- Mutation (copy of `driver.rs`, rebuilt, restored): dropping the
  `dyn_upcasts.push` fails the five fixtures that call through the upcast box.
- Unit tests: 972/972 pass. Coverage unmeasured (no Rust-frontend C++ line
  changed; `driver.rs` is not covered by gcov).

Kani suite (`oracle/adapt_kani.py`, Kani `4343409`, 791 harnesses, 317
dropped), Bitwuzla, 30 s, 4 at a time (one worker may have been killed by the
memory limit; the diff against master is exactly one harness); master
`9e034f0d3` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 209 (26.4%) | 210 (26.5%) |
| verdict differs | 13 (1.6%) | 13 (1.6%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 127 (16.1%) | 126 (15.9%) |
| rejected by rustc | 433 (54.7%) | 433 (54.7%) |

Gain: `DynTrait/unsized_cast` (`check_box`). Still rejected, by first
diagnostic kind (master, 127): `f32`/`f64` std methods 18, unsize coercions
(tail-unsized structs, `*const dyn`, `Rc<dyn>`) 6, `fn` pointer comparison 2,
`mem` calls 3, `u128` niche enums 3, the rest local types (`Box<dyn Any>`,
`Box<dyn Debug>`, `dyn FnOnce`, coroutines, `Rc`, `RefCell`). Next candidates:
`*const dyn Trait` (`FatPointers/trait2`, `trait3`), `Box<dyn FnOnce>`.

## String increment

`String` is a struct around a `Vec<u8>`, so alloc's own MIR for `String`'s
methods runs on the `Vec` model already lowered. The new allowances in
`driver.rs`: `String` joins `vec_method`'s list of alloc types, and
`string_helper` admits `<str as ToOwned>::to_owned`, `SpecToString for str`
(`to_string`), `<T as ToString>::to_string` and `ConvertVec::to_vec`
(`<[T]>::to_vec`). The `copy_nonoverlapping` statement inside `to_vec` and
`Vec::append_elements` was an `unmodelled` failing assertion (the
`Vectors/vector_extend_bytes` false failure on master); those two bodies now
lower it as `Op::CopyChecked`. A growth copy in core stays unmodelled. No
irep2 extension, no shared code.

- Fixtures: `string_from_pass`, `string_push_str_pass`,
  `string_push_char_pass`, `string_{len,content,push_str,index,to_vec}_fail`,
  `unsupported_string_{new,clone}`. 743/743 Rust fixtures pass under
  Bitwuzla and 743/743 under Z3.
- GOTO (`string_to_vec_fail`, `--goto-functions-only`), in
  `ConvertVec::to_vec::<u8>`: `ASSERT !(SAME-OBJECT(src, dst)) ||
  POINTER_OFFSET(src) + new_len * 1 <= POINTER_OFFSET(dst) || ...` followed by
  the loop `IF const#25 >= new_len THEN GOTO 7` that copies one `u8` through
  dereferences per iteration.
- Native oracle: 8/8 agree (`string_from_pass` 2 runs exhaustive,
  `string_push_str_pass` and `string_push_char_pass` 1 run each; the five
  `_fail` fixtures panic at ESBMC's line with its message). Z3 counterexample
  replay of `string_push_str_fail` timed out under `--generate-testcase`
  (120 s); its plain Z3 verdict is FAILED.
- Kani 0.68.0: 8/8 agree (`string_from_pass` needs `#[kani::unwind(8)]`: the
  `memcmp` loop in Kani's `String == &str` is unbounded).
- Mutation (copy of `driver.rs`, rebuilt, restored): lowering the two copies
  as `CopyNonOverlapping` again fails `string_from_pass`,
  `string_push_str_pass`, `string_push_char_pass`, `string_len_fail` and
  `string_to_vec_fail`.
- Z3 is slower than Bitwuzla here: `string_push_str_pass` 24 s against 1.6 s.

Kani suite (`oracle/adapt_kani.py`, Kani `9bf41c8`, 799 harnesses, 317
dropped), Bitwuzla, 60 s and 6 GB each, 3 at a time; master `da20a1794`
against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 242 (30.3%) | 247 (30.9%) |
| verdict differs | 7 (0.9%) | 6 (0.8%) |
| resource-limited | 11 (1.4%) | 11 (1.4%) |
| rejected by the frontend | 106 (13.3%) | 102 (12.8%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

Gain: `Intrinsics/ConstEval/needs_drop`, `Slice/codegen`,
`Strings/copy_empty_string_by_ref`, `SwitchInt/check_nontrivial_drop`, and
`Vectors/vector_extend_bytes/check_extend_const_byte_slice` (a differing
verdict on master, from the unmodelled copy). What master's 106 frontend
rejections stop at (first diagnostic, scratch driver): `f32`/`f64` std
methods 25 (`exp`, `exp2`, `log*`, `pow*`, `sin`, `cos`: Kani models them
with CBMC approximations, so a sound match is not available; kept rejected),
`Rc`/`Arc`/`Mutex`/`RefCell` and other `dyn` of core traits about 20,
`String`/`PathBuf` calls (`format!`, `clone`, `join`, `from_utf8`) 14,
unsize coercions 7, constants 8 (`extern` statics, thread locals), integer to
pointer casts 4 (Kani's own tests assert nothing about them), raw `u128`
transmutes 5, the rest 1-3 each.
Next candidates: `String::clone`/`from_utf8`, `&s[a..b]` (`str` range
slicing), `Rc`.

## Const-evaluation MIR increment

A `const fn` of core compiled without `#[inline]` and without generics
exports only its const-evaluation MIR (`mir_for_ctfe`), not its optimized
MIR, so `is_mir_available` was false and every call to it was rejected
(`std::str::from_utf8`, 2 Kani harnesses). `lowerable` now admits a core
`const fn` in that state (`ctfe_only`) and `lower` reads `mir_for_ctfe` for
it (`instance_body`). That body is the unoptimized MIR of the same function,
so it keeps `FakeRead`, `PlaceMention` and `ConstEvalCounter` statements;
the lowering treats them as no-ops. Everything else is the existing
lowering, so a construct it does not handle inside such a body is rejected
(`unsupported_str_from_utf8_mut` stops at the pointer cast in
`from_utf8_mut`; `unsupported_str_range` now stops one level deeper, in
`RangeFrom::index`). A function with optimized MIR, and `const_eval_select`
(replaced by the runtime arm in optimized MIR, an intrinsic call here) are
unaffected or rejected. No irep2 extension, no shared code.

- Fixtures: `str_from_utf8_pass`, `str_from_utf8_{overlong,valid_up_to,nondet}_fail`,
  `unsupported_str_from_utf8_mut`. 748/748 Rust fixtures pass under
  Bitwuzla; 747/748 under Z3: `string_push_str_fail` exceeds 500 s with
  this environment's Z3 4.8.12, and does so on master too (`driver.rs`
  reverted and rebuilt), so it is not caused by this change.
- GOTO (`str_from_utf8_valid_up_to_fail`, `--goto-functions-only`): `from_utf8`
  calls `run_utf8_validation(v)` and switches on the `Result` discriminant;
  `run_utf8_validation` carries `ASSERT _13 // index out of bounds` before
  each `v[index]` and the width-table lookup (`ASSERT _112`).
- `--incremental-bmc` is needed: with two or more ASCII bytes the default
  unbounded unwinding of `run_utf8_validation`'s outer loop never ends
  (the pointer alignment from `align_offset` is symbolic); the verdict is
  not affected, only termination. Bitwuzla 1.6 s, Z3 11.5 s for the pass
  fixture.
- Native oracle: 4/4 agree under Bitwuzla and under Z3 (`str_from_utf8_pass`
  256 runs, exhaustive; the three `_fail` fixtures panic at ESBMC's line with
  its message). Kani 0.68.0: 4/4 agree (`str_from_utf8_pass` needs
  `#[kani::unwind(12)]`).
- Mutation (copy of `driver.rs`, `ctfe_only` forced to false, rebuilt,
  restored): all four `str_from_utf8_*` fixtures, `unsupported_str_from_utf8_mut`
  and `unsupported_str_range` fail.

Kani suite (`oracle/adapt_kani.py` adaptation, Kani `9bf41c8`, 799
harnesses, 317 dropped), conversion only (`--goto-functions-only`, 30 s, 4 at
a time), master `350698a8d` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 264 (33.0%) | 266 (33.3%) |
| rejected by the frontend | 102 (12.8%) | 100 (12.5%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

Gain: `FatPointers/boxslice1` (matches Kani with `--incremental-bmc`) and
`FatPointers/boxslice2` (converts; resource-limited at 60 s). Verdict counts
were not re-measured. What master's 102 frontend rejections stop at (first
diagnostic): float intrinsics (`sin`, `cos`, `exp`, `log`, `pow`; kept
rejected) 21, constants (`extern` statics, thread locals) 13, local types
27, `fmt::format` 2, `Path`/`PathBuf` 2, `Rc` 1, unsize coercions 5,
`transmute` in the crate 5, the rest 1-3 each. Next candidates: `String`
`clone`/`from_utf8` (`String::clone` has no exported MIR and is not
`const`, so it needs a modelled body), `Rc`.

## `MaybeUninit` increment

`MaybeUninit::uninit()` and `MaybeUninit::new` build the union aggregate
`MaybeUninit { uninit: () }` / `{ value: ManuallyDrop<T> }` on a type the
frontend lowers as a struct holding only `value`. For a `T` other than the
small integer unions this stopped with `invalid Rust MIR: aggregate field type
mismatch` instead of a diagnostic (`MaybeUninit<*const u8>`, `MaybeUninit<U>`
for a union `U`). `union_aggregate` now treats that struct specially: variant 0
(`uninit`) assigns `NONDET` of the whole struct, variant 1 (`value`) assigns the
member. core's `assert_inhabited::<T>()` (reached from `write` through
`assume_init_mut`) is lowered to a no-op when `T`'s layout is inhabited; an
uninhabited `T` stays rejected. No irep2 extension, no shared code.

- Fixtures: `maybe_uninit_pass` (`uninit`, `new`, `write`, `as_ptr`,
  `as_mut_ptr`, `[u8; 2]`), `maybe_uninit_fail` (wrong claim after `write`),
  `maybe_uninit_overwrite_fail` (a second `write` replaces the first value),
  `unsupported_maybe_uninit_assume_init`. 767/767 Rust fixtures pass under
  `--z3` (the default-solver run of the four new fixtures also passes;
  Bitwuzla's CaDiCaL download is refused in this environment, so it was not
  built and the Bitwuzla column was not run).
- GOTO (`maybe_uninit_overwrite_fail`, `--goto-functions-only`):
  `ASSIGN u=NONDET(MaybeUninit<u8> {ManuallyDrop<u8> {MaybeDangling<u8> {unsigned char value;} value;} value;})`
  for `uninit()`; `MaybeUninit::<u8>::new` has `_0=NONDET(...); _0.value=_2;`;
  `write` and `as_ptr` are calls to their lowered core bodies; each read has its
  `ASSERT` for alignment and null.
- Native oracle: 3/3 agree (`maybe_uninit_pass` exhaustive, 65536 runs, all
  feasible; both `_fail` fixtures panic at ESBMC's line with its message, for
  the Z3 counterexamples too). Kani 0.68.0: 3/3 agree (the pass fixture
  VERIFICATION SUCCESSFUL, the two `_fail` fixtures fail the same check).
- Mutation (copies, rebuilt, restored): `rust_mir.cpp` at master fails the
  three verdict fixtures (`invalid Rust MIR`); `driver.rs` without the
  `assert_inhabited` arm fails the same three (`unsupported Rust call`).
- Soundness: an `uninit()` value is any value, which over-approximates every
  initialisation, but reading it (`*u.as_ptr()` before a write, `assume_init`)
  is undefined behaviour in Rust that ESBMC does not report.
  `Uninit/fixme_place_mention_uninit_pointer` (Kani `kani-verify-fail`, which
  Kani itself verifies without `-Z uninit-checks`) now converts and reads
  SUCCESSFUL, so it differs from the file's expected verdict. `assume_init`,
  `assume_init_ref`, `assume_init_mut` and `assume_init_read` stay rejected
  until initialisation is tracked.

Kani suite (`oracle/adapt_kani.py` adaptation, Kani checkout of 2026-12-18,
799 harnesses, 317 dropped), conversion only (`--goto-functions-only`, 40 s,
4 at a time), master `c13dab2a3` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 266 (33.3%) | 268 (33.5%) |
| rejected by the frontend | 100 (12.5%) | 98 (12.3%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

Gains: `Uninit/addr-of-raw-pointee` (`addr_of_local_uninit_union_field`: verdict
matches Kani, Z3) and `Uninit/fixme_place_mention_uninit_pointer` (verdict
differs, see above). What master's 100 frontend rejections stop at (first
diagnostic): float intrinsics (`sin`, `cos`, `exp`, `log`, `pow`; kept
rejected) 21, local types 27 (coroutines, `dyn Any`/`Debug`, `Rc`, unions with
padding, DST structs), constants (`extern` statics, thread locals, dangling
pointer constants) 13, unsize coercions 5, `transmute` in the crate 5, calls
in the crate and in alloc 10, `fn` pointer comparison 2, the rest 1-3 each.
Next candidates: thread-local statics (`thread_local!` goes through
`LocalKey` and lazy storage), `transmute` between `&str` and `&[u8]`, padded
unions.

## `transmute::<&str, &[u8]>` increment

The driver already lowers `&str` as `&[u8]` (same slice struct) inside core, but
rejected every non-plain transmute written in the crate. `str_to_bytes` now
admits the shared `&str` to `&[u8]` case in the crate, which takes the existing
`Op::Use` arm. `&[u8]` to `&str` (UTF-8 validity) and `&mut` forms stay
rejected. No irep2 extension, no shared code.

- Fixtures: `transmute_str_bytes_pass`, `transmute_str_bytes_fail` (index
  reads 116), `unsupported_transmute_bytes_str`. 793/793 Rust fixtures pass
  under Z3. Bitwuzla was not built (ENABLE_BITWUZLA off: its dependency
  download is refused here), so the default-solver column was not run.
- GOTO (`transmute_str_bytes_fail`, `--goto-functions-only`):
  `ASSIGN s={ .data=&(*const#23)[0], .len=4 }; ASSIGN b=_7;` (`_7=s`), then
  `ASSERT _19 // index out of bounds` and `ASSIGN _15=b.data[_16]`.
- Native oracle: 2/2 agree (`pass` exhaustive, 256 runs, 3 feasible; `fail`
  panics at line 7 with ESBMC's message for the input 3). Kani not run.
- Mutation (copy, rebuilt, restored): without the `str_to_bytes` guard
  exemption both verdict fixtures fail (`transmute in the crate`).
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-18, 799
  harnesses), conversion only, master `301942e0c` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 268 (33.5%) | 269 (33.7%) |
| rejected by the frontend | 98 (12.3%) | 97 (12.1%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

Gain: `Intrinsics/Transmute/str_to_slice`, which verifies SUCCESSFUL as Kani
expects (Z3). Master's first diagnostics: calls 33 (alloc/std macros, `Option`
and slice methods), local types 27, constants 13, expressions 7, unsize
coercions 5, transmutes in the crate 4 (`&[u8]` to a DST struct, layout
randomisation), polymorphic recursion 3 (`Option` in core), `fn` pointer
comparison 2, unsafe calls 2. Next candidates: `Option` polymorphic recursion
in core (`option.rs:2440`), thread-local constants.

## `usize as *const T` increment

`CastKind::PointerWithExposedProvenance` (`addr as *const T`, `as *mut T`) was
rejected as an unsupported expression. The driver now emits the new op
`int_to_ptr` for a `usize` operand and a thin raw pointer destination; the
lowering is `typecast2tc(pointer, address)`, the construct ESBMC's C frontend
uses for `(T *)addr`. No irep2 extension, no shared code.

- Fixtures: `exposed_ptr_pass` (round trip of a scalar, `+ 1` into an array,
  write through a round-tripped `*mut`, `0` is null, a round-tripped address is
  not null), `exposed_ptr_fail` (the round-tripped neighbour is not
  `buf[0]`), `exposed_ptr_invalid_fail` (write through `0x1234 as *mut i32`),
  `exposed_ptr_null_fail` (read through a nondet address assumed 0). 797/797
  Rust fixtures pass under Bitwuzla (default) and under `--z3`; the unit tests
  (`ctest -LE regression`) pass 975/975.
- GOTO (`--goto-functions-only`): `exposed_ptr_invalid_fail` has
  `ASSIGN p=(signed int *)4660;` followed by the checked write;
  `exposed_ptr_fail` has `ASSIGN _18=(unsigned char *)_19;` for `(b + 1) as
  *const u8`, after `ASSIGN _21_overflow=overflow("+", _20, 1);` and the
  assertion on it. Verification of `exposed_ptr_invalid_fail` reports
  `dereference failure: Incorrect alignment when accessing data object`
  first (an invalid object has no alignment), then `invalid pointer`.
- Native oracle (`oracle/run_oracle.py`): 4/4 agree under Bitwuzla and under
  Z3 counterexamples (`exposed_ptr_pass` 14096 runs, all feasible; the null
  fixture panics natively with ESBMC's message). The oracle gained one case: a
  counterexample whose property is a `dereference failure` agrees when the
  native run dies of SIGSEGV (`exposed_ptr_invalid_fail`); only a panic was
  accepted before. Kani 0.68.0: 3/4 agree on verdict and line; for
  `exposed_ptr_invalid_fail` Kani fails the same line with
  `invalid integer address` where ESBMC reports an alignment failure on the
  same dereference (same verdict, different wording of one violation).
- Mutation (copies, rebuilt, restored): `driver.rs` at master and `rust_mir.cpp`
  at master each fail all four fixtures.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-19, 799
  harnesses, 317 dropped), conversion only, master `353500c21` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 245 (30.7%) | 247 (30.9%) |
| rejected by the frontend | 97 (12.1%) | 95 (11.9%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |
| resource-limited (40 s) | 24 (3.0%) | 24 (3.0%) |

Gains: `Pointers_Basic/fixme_from_raw` and `Slice/slice_from_raw`, both
`kani-verify-fail` files; ESBMC reports FAILED for both, as the files expect.
Verification of the PR build (`--z3`, 60 s, 4 workers; the machine killed a
worker for memory during the run, so the resource-limited column is an upper
bound): 247 match (30.9%), 7 differ (0.9%: `Slice/const_dangling_empty`,
`Slice/extra_checks_fail`, `Static/static_value` x2,
`Uninit/fixme_place_mention_uninit_pointer`, `Unwind-Attribute/fixme_lib` x2,
all unchanged from earlier increments), 17 resource-limited (2.1%), 95
rejected by the frontend (11.9%), 433 by rustc (54.2%). Master's verification
column was not re-run (the binary was rebuilt during that run).
Master's first diagnostics for the 97 frontend rejections: coroutine local
types 27, float library calls (`exp`, `sin`, `powi`, ...) 21, constants
(`extern` statics) 9+3, calls 10, unsize coercions 5, expressions 4 (one fixed
here), transmutes in the crate 4, polymorphic recursion 3, `fn` pointer
comparison 2 (kept rejected: Rust leaves the result unspecified), unsafe calls
2. Local-type and unsize rejections are DST structs, `dyn Any`/`Debug`, `Rc`
and unions with padding.
Next candidates: coroutines (27), DST structs with an unsized tail (unsize
coercions and local types, about 12), `extern` statics (12).

- Soundness: a dereference of an address no object holds always fails, which
  is the right verdict for Rust's rules but means a program that dereferences a
  fixed hardware address by design reads FAILED; the cast never reports
  success on an unmodelled access. A pointer made from an integer that equals
  another object's address is not distinguished from that object's pointer.
## Bounded generic recursion increment

The driver rejected any new instance of a function whose definition was
already on the discovery chain, which also rejected finite chains such as
`<Option<Option<T>> as PartialEq>::eq` calling `<Option<T>>::eq`, or a trait
impl `impl<T: Depth> Depth for Wrap<T>` calling `self.0.depth()`.
`function_index` now counts the instances of the callee's definition on the
chain and rejects the eighth (`MAX_SAME_DEF_DEPTH`); each instance is lowered
as before. An unbounded chain (`nest(n, (x, x))`) is still rejected, at depth 8.
No irep2 extension, no shared code.

- Fixtures: `nested_option_eq_{pass,fail}`, `generic_chain_{pass,fail}`,
  `unsupported_generic_chain_depth` (nine nested `Wrap`s);
  `unsupported_generic_recursion` is unchanged. 798/798 Rust fixtures pass under
  Z3. Bitwuzla was not built (no LLVM 22 or Bitwuzla dependencies reachable
  here: LLVM 18 and Z3 only), so the default-solver column was not run.
- GOTO (`generic_chain_pass`, `--goto-functions-only`):
  `rust::<Wrap<Wrap<Wrap<u8>>> as Depth>::depth` has
  `FUNCTION_CALL: _2=rust::<Wrap<Wrap<u8>> as Depth>::depth(_3)` after
  `ASSIGN _3=&self->0`, then `overflow("+", _2, 1)` with
  `ASSERT !_4_overflow // attempt to add with overflow`.
- Native oracle: 4/4 agree (both pass fixtures exhaustive, 256 runs, all
  feasible; both `_fail` fixtures panic at ESBMC's line with its message, with
  Z3 and default counterexamples). Kani 0.68.0: 4/4 agree.
- Mutation (copy, rebuilt, restored): `MAX_SAME_DEF_DEPTH = 1` (the previous
  behaviour) makes the four verdict fixtures fail with `polymorphic recursion`.
- Soundness: a chain is either lowered in full or rejected; no instance is
  skipped. Type names of a rejected chain grow before rejection (see the
  limitation above), bounded now by 8 levels.
- Kani suite (`oracle/adapt_kani.py` adaptation, Kani checkout of 2026-12-19,
  799 harnesses), conversion only (`--goto-functions-only`, 60 s, 4 at a
  time), master `353500c21` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 269 (33.7%) | 272 (34.0%) |
| rejected by the frontend | 97 (12.1%) | 94 (11.8%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

Gains: `Enum/niche_start_u128/check_unsigned_niche_near_u128_max` and
`Uninit/delayed_ub_cross_crate_ctor/{check_ctor_as_fn_value,
check_ctor_as_fn_value_with_target}`; all three verify SUCCESSFUL under Z3
(the only solver built), as Kani expects (3/3 agree). Master's 97 first
diagnostics: calls 33 (float `exp`/`log`/`sin`/`cos`/`pow`, kept rejected, 22;
`format!`, `Vec::extend`, `sort_by_key`, `PathBuf`), local types 27, constants
13, expressions 7, unsize coercions 5, transmutes in the crate 4,
polymorphic recursion 3 (now 0), `fn` pointer comparison 2, unsafe calls 2.
Next candidates: local types (27: coroutines, `dyn Any`/`Debug`, `Rc`, DST
structs), thread-local and `extern` static constants (13).

## Raw pointer constants increment

A thin raw pointer constant other than null (`const MAP_FAILED: *mut T = !0 as
*mut T`, `NonNull::dangling()` evaluated at compile time) was rejected as an
unsupported constant. `materialize` now emits the `int_to_ptr` op of the
`usize as *const T` increment on the constant's address bits, so the constant
is `typecast2tc(pointer, <address>)`. Null keeps `Op::NullPointer`. No irep2
extension, no shared code. A side effect: `String::new()` (a `Vec` whose
pointer is core's dangling constant) now lowers; `unsupported_string_new` and
`unsupported_raw_pointer_constant` became `string_new_pass` and
`const_int_ptr_pass`.

- Fixtures: `const_int_ptr_{pass,fail,deref_fail}`, `string_new_{pass,fail}`.
  830/830 Rust fixtures pass under Bitwuzla. Under Z3 828/830: `string_from_pass`
  and `string_push_str_pass` exceed 120 s with this machine's Z3 4.8.12, and
  `string_from_pass` also exceeds 400 s with master's driver, so they are not
  caused by this change.
- GOTO (`const_int_ptr_pass`, `--goto-functions-only`):
  `ASSIGN const#21=(unsigned char *)0xFFFFFFFFFFFFFFFF;` and
  `ASSIGN const#23=(unsigned int *)4096;`; `MAP_FAILED as usize` is
  `ASSIGN _12=(unsigned long int)const#28;`. `const_int_ptr_deref_fail`
  reports `dereference failure: Incorrect alignment when accessing data object`
  at the read of `*(0x1000 as *const u32)`.
- Native oracle: 5/5 agree under Bitwuzla and Z3 (`const_int_ptr_pass` and
  `string_new_pass` 1 run each, no inputs; the `_fail` fixtures panic at
  ESBMC's line with its message; the deref fixture dies of SIGSEGV). Kani
  0.68.0: 4/5 agree on verdict and line; for `const_int_ptr_deref_fail` Kani
  fails the dereference (`invalid integer address`) but the oracle compares
  the first failed line, and Kani's differs (same verdict).
- Mutation (copies, rebuilt, restored): master's `driver.rs` makes the three
  `const_int_ptr_*` fixtures fail with `unsupported Rust constant` (the two
  `string_new_*` fixtures are rejected the same way inside alloc code);
  flipping the low bit of the constant's address makes `const_int_ptr_pass`
  fail, while the `_fail` fixtures keep their verdicts.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-19, 799
  harnesses, 317 dropped), conversion only (`--goto-functions-only`, 30 s,
  4 at a time), master `fcd76e0a4` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 250 (31.3%) | 252 (31.5%) |
| resource-limited | 24 (3.0%) | 25 (3.1%) |
| rejected by the frontend | 92 (11.5%) | 89 (11.1%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

  Gains, verified with Bitwuzla: `Repr/main` SUCCESSFUL (Kani: SUCCESSFUL),
  `SubSlice/subarray_pattern` SUCCESSFUL (Kani: SUCCESSFUL, it hit the 30 s
  conversion limit). `Slice/const_dangling_empty` converts but reports FAILED
  where Kani reports SUCCESSFUL: `ptr_u16 == CONST_U16_REF.as_ptr()` compares
  a dangling constant with a pointer to another object and ESBMC's
  same-object check for pointer comparison fires (incomplete, not unsound).
- Master's 92 frontend rejections by first diagnostic: local types 27
  (coroutines, `dyn Any`/`Debug`, `Rc`, DST structs, unions with padding),
  library calls 36 (float `exp`/`log`/`sin`/`cos`/`pow` 22, `format!` and
  `Debug` derive, `Vec::extend`, `sort_by_key`, `PathBuf`), constants 9
  (`extern` and thread-local statics, `static mut` of a `&mut` array),
  unsize coercions 5, transmutes in the crate 4, `fn` pointer comparison 2,
  unsafe calls 2, expressions 5, `Box<dyn>` with drop glue 1. Next
  candidates: thread-local and `extern` statics (about 9), DST structs and
  unsize coercions (about 10).
- Soundness: the constant is the same typecast a runtime `usize as *const T`
  produces, so a dereference of it fails unless it names a live object, and
  `ptr as usize` returns the written address. Provenance is not tracked.
- Oracle gap found: comparing a raw pointer to a live object with `==` or `!=`
  against any pointer to another object (or a constant address) fails the
  same-object check, although Rust defines the result.

## Float `sin` and `cos` increment

`f32::sin`, `f64::sin`, `f32::cos` and `f64::cos` were rejected at core's
`sinf32`/`cosf32` intrinsics (`unsupported Rust call ... in std code`). The
driver now maps the four intrinsics to `rust_opt::float_enclosure` (variant 0
sin, 1 cos); the C++ side assigns the result from `if2t` and an assumption
(see the matrix row). No irep2 extension and no shared code. Because libm's
precision is unspecified, the result is an enclosure; each call draws an
independent value.

- Fixtures: `float_sin_bound_pass`, `float_sin_zero_pass`, `float_cos_zero_pass`
  (new), `float_cos_zero_fail`, `float_sin_inf_fail`, `float_sin_negzero_fail`
  (new), `unsupported_float_exp` (new, replaces `unsupported_float_sin`, which
  became `float_sin_bound_pass`). Z3 (Bitwuzla could not be built: the CaDiCaL
  download is refused with 403, so Bitwuzla was not run): 849/849 Rust
  fixtures pass under Z3 with the bundled ctest registration.
- GOTO (`float_cos_zero_fail`, `--goto-functions-only`):
  `IF isnan(self) || isinf(self) THEN GOTO 3`, `IF !(self == 0.000000f) THEN GOTO 1`,
  `ASSUME !(!(isnan(self) || isinf(self)) && !(self == 0.000000f)) || -1.000000f <= _0 && _0 <= 1.000000f`.
- Native oracle (Z3): 7/7 agree (`float_sin_bound_pass` 10361 runs,
  `float_sin_zero_pass` and `float_cos_zero_pass` 10015 and 10019 runs, the three
  `_fail` fixtures panic at ESBMC's line with its message). Kani 0.68.0: 6/7
  agree; `float_sin_zero_pass` fails under Kani because its model of `sin`
  does not give `sin(+-0.0) == +-0.0` (Kani incomplete, ESBMC agrees with
  the native run).
- Mutation (copies, rebuilt, restored): dropping the bound assumption turns
  `float_sin_bound_pass` FAILED; treating an infinity as finite turns
  `float_sin_inf_fail` SUCCESSFUL; cos of a zero returning the zero turns
  `float_cos_zero_pass` FAILED and `float_cos_zero_fail` SUCCESSFUL; sin of
  `-0.0` returning `+0.0` turns `float_sin_zero_pass` FAILED and
  `float_sin_negzero_fail` SUCCESSFUL.
- Kani harnesses `tests/kani/Intrinsics/Math/Trigonometry` (`cosf32`, `cosf64`,
  `sinf32`, `sinf64`: 8 harnesses, Z3): 8/8 (100%) match Kani's expected
  verdict; master rejected all 8.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-19, 799
  harnesses, 317 dropped), conversion only (`--goto-functions-only`, 30 s,
  4 at a time, Z3), master `949e5008d` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 277 (34.7%) | 285 (35.7%) |
| rejected by the frontend | 89 (11.1%) | 81 (10.1%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

- Remaining frontend rejections by first diagnostic (81): local types 27,
  calls 12, constants 10, expressions 5, unsize coercions 5, transmutes in the
  crate 4, float math in `Intrinsics/Math/Arith` 13 (`exp`, `exp2`, `log`,
  `log2`, `log10`, `powi` 2 each, `powf` 1), `fn` pointer comparison 2,
  unsafe calls 2, `Box<dyn>` with drop glue 1. Next candidates: `powi`,
  `exp`/`log` enclosures (13 harnesses; their asserted tolerances need a
  tight enclosure), thread-local and `extern` statics (10 constants).
- Limitation: coverage of the added C++ lines unmeasured.

## Float `powi` increment

`f32::powi` and `f64::powi` were rejected at core's `powif32`/`powif64`
intrinsics (`unsupported Rust call ... in std code`). The driver now maps them
to `rust_opt::float_enclosure` variant 2 with the exponent as the second
operand; the C++ side assigns the result and assumes the sign rule of the
matrix row. No irep2 extension and no shared code (`if2t`, `isnan2t`,
`signbit2t`, `bitand2t`, nondet, assume). The oracle gained the marker
`esbmc-oracle: enclosure draws` for a `_fail` fixture whose counterexample
holds the nondet results of enclosures after its inputs.

- Fixtures: the six in the matrix row (all new). Z3 (Bitwuzla could not be
  built: the CaDiCaL download is refused, so Bitwuzla was not run): 885/885
  Rust fixtures pass under Z3 through ctest.
- GOTO (`float_powi_odd_sign_fail`, `--goto-functions-only`):
  `IF !(n == 0) THEN GOTO 1`, `ASSIGN tmp$2=1.000000`, `IF !(isnan(x)) THEN GOTO 2`,
  `ASSIGN tmp$1=+NAN`, `ASSUME n == 0 || isnan(x) || !(isnan(_0)) && ((n & 1) != 0 ? (_Bool)(signbit(_0)) == (_Bool)(signbit(x)) : !((_Bool)(signbit(_0))))`.
- Native oracle (Z3): 6/6 agree (`float_powi_even_pass` 24415 runs,
  `float_powi_zero_pass` 10361, `float_powi_odd_sign_pass` 10325; the three
  `_fail` fixtures panic at ESBMC's line with its message). Kani 0.68.0: 4/6
  agree (`float_powi_zero_pass` and the three `_fail` fixtures); on
  `float_powi_even_pass` and `float_powi_odd_sign_pass` Kani reports FAILED
  where the native runs never panic: its model of `powi` gives no sign for an
  unbounded base (its own harness bounds `x` to a normal value of
  magnitude 1e-153 to 1.34e154, and then `x.powi(2).is_sign_positive()` is
  proved), so Kani is incomplete there and ESBMC agrees with the native runs.
- Mutation (copies, rebuilt, restored): dropping the sign rule turns
  `float_powi_even_pass` and `float_powi_odd_sign_pass` FAILED; a NaN base
  not giving NaN turns the same two FAILED; the exponent 0 not giving 1
  turns `float_powi_even_pass` and `float_powi_zero_pass` FAILED; an odd
  exponent treated as even turns `float_powi_odd_sign_pass` FAILED.
- Kani harnesses `Intrinsics/Math/Arith/powi.rs` (2): 2/2 match Kani's
  expected verdict (SUCCESSFUL, also under Kani 0.68.0); master rejected both.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-19, 799
  harnesses, 317 dropped), conversion only (`--goto-functions-only`, 60 s,
  4 at a time, Z3), master `7b4fa9868` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 287 (35.9%) | 289 (36.2%) |
| rejected by the frontend | 79 (9.9%) | 77 (9.6%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |

- Remaining frontend rejections by first diagnostic (77): local types 27,
  calls 23 (float `exp`, `exp2`, `log`, `log2`, `log10` 10 and `powf` 1,
  which assert tolerances that need a tight enclosure), constants 9
  (thread-locals 2, `extern` statics 3), unsize coercions 5, expressions 5,
  transmutes in the crate 4, `fn` pointer comparison 2, unsafe calls 1,
  `Box<dyn>` with drop glue 1.
- Unit tests (`ctest -LE regression`): 969/969.
- Limitation: coverage of the added C++ lines unmeasured; clang-format 18
  was used (23 is required); Bitwuzla not run.

## `mem::zeroed` increment

`mem::zeroed::<T>()` was rejected as an unsafe call into core. The driver now
lowers it at the call site to `Op::Zero`; the C++ side assigns
`gen_zero(dst->type, true)`. No irep2 extension and no shared code. Only
types whose all-zero bit pattern is valid are admitted (see the matrix row);
core's `assert_zero_valid` panic for the others is not modelled, so they stay
rejected.

- Fixtures: `unsafe_zeroed_pass`, `unsafe_zeroed_sub_fail`,
  `unsafe_zeroed_struct_fail`, `unsupported_zeroed_ref`,
  `unsupported_zeroed_nonzero`. Z3 (Bitwuzla could not be built: the CaDiCaL
  download is refused with 403, so Bitwuzla was not run): 868/868 Rust
  fixtures pass under Z3 through ctest; `ctest -LE regression` 969/969.
- GOTO (`unsafe_zeroed_struct_fail`, `--goto-functions-only`):
  `ASSIGN _3={ .a=0, .b=0 }; ASSIGN s=_3;` followed by `ASSERT` of `s.a == 0`
  and `s.b == 7`.
- Native oracle: 3/3 agree (`unsafe_zeroed_pass` 10008 runs; the two `_fail`
  fixtures panic at ESBMC's line with its message). Kani 0.68.0: 3/3 agree.
- Mutation (copies, rebuilt, restored): replacing the zero by a nondet value
  makes `unsafe_zeroed_pass` and `unsafe_zeroed_struct_fail` fail their
  expectations; replacing it by the constant 1 makes `unsafe_zeroed_pass` and
  `unsafe_zeroed_sub_fail` fail theirs.
- Kani harness `Intrinsics/Assert/zero_valid.rs`: matches Kani's expected
  verdict (SUCCESSFUL); master rejected it. `zero_valid_panic.rs` is rejected by
  rustc.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-19, 799
  harnesses, 317 dropped), master `9333e84ec` against this PR; conversion only
  for master (`--goto-functions-only`, 30 s), full verification for this PR
  (Z3, 60 s, 6 GB), so only the frontend rows are comparable:

| Outcome (per harness) | master | this PR |
|---|---|---|
| rejected by the frontend | 80 (10.0%) | 79 (9.9%) |
| rejected by rustc | 433 (54.2%) | 433 (54.2%) |
| verdict matches Kani | not measured | 262 (32.8%) |
| verdict differs | not measured | 8 (1.0%): `Slice/const_dangling_empty` 2, `Slice/extra_checks_fail`, `Static/static_value` 2, `Uninit/fixme_place_mention_uninit_pointer`, `Unwind-Attribute/fixme_lib` 2; none calls `zeroed` |
| resource-limited | not measured | 17 (2.1%) |

- Remaining frontend rejections by first diagnostic (79): local types 27
  (`WithPadding` unions 5, `*mut MyStr` 3, `&mut dyn Iterator` 2, `Arc`/`Rc`/`Box` of
  `dyn` or slices 14, async 2), core and std calls 15 (float math `exp`, `exp2`,
  `log`, `log2`, `log10`, `powf`, `powi`: 13, which need a tight enclosure for the
  tolerances they assert), constants 10 (thread-locals, `extern` statics), unsize
  coercions 5, transmutes in the crate 4, `fn` pointer comparison 2, expressions
  5, unsafe calls 1 (`mem::uninitialized`), `Box<dyn>` with drop glue 1.
- Limitation: coverage of the added C++ lines unmeasured.

## Closure to `fn` pointer increment

`let f: fn(u8) -> u8 = |x| x + 1;` was rejected (`closure coerced to a fn
pointer`). rustc only admits the coercion for a closure without captures, and
its codegen takes the address of `Instance::resolve_closure(.., FnOnce)`, a
`ClosureOnceShim`. The driver records that instance as the target of
`Op::FunctionAddress` and lowers it with `closure_pointer_shim`: a function
with the pointer's parameters that declares a local of the closure type
(zero-sized), takes `&` of it (`Op::Ref`) and calls the closure body with that
reference and its own parameters. No irep2 extension and no C++ change: the
existing `FunctionAddress`, `Ref` and `Call` statements carry it. A closure
whose body or types are not lowered is rejected by the normal diagnostics
(`unsupported_closure_fn_pointer_body`). The old fixture
`unsupported_closure_fn_pointer` became `closure_fn_pointer_basic_pass`.

- Z3 (Bitwuzla could not be built: the CaDiCaL archive download is refused
  with 403, so Bitwuzla was not run): 896/896 Rust fixtures pass through the
  README loop's `testing_tool.py`, including the 6 added or changed here.
- `ctest -LE regression`: 971/971 pass. No file outside `src/rust-frontend` changed, so no other regression label was run.
- GOTO (`closure_fn_pointer_arg_order_fail`, `--goto-functions-only`):
  `ASSIGN sub=(unsigned char (*)(unsigned char, unsigned char))(&rust::main::{closure#0}::{fn pointer shim});`,
  then in the shim `ASSIGN _4=&_3; FUNCTION_CALL: _0=rust::main::{closure#0}(_4, _1, _2)`
  with `_3` the empty closure struct; the body keeps `ASSERT !_6_overflow`.
- Native oracle: 5/5 agree (`closure_fn_pointer_pass` 11568 runs; each `_fail`
  fixture panics at ESBMC's line with its message). Kani 0.68.0: 5/5 agree.
- Mutation (copy of driver.rs, rebuilt, restored): reversing the shim's
  argument order makes `closure_fn_pointer_pass` and
  `closure_fn_pointer_arg_order_fail` fail their expectations.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-20, 799
  harnesses, 317 dropped, conversion only: `--goto-functions-only`, Z3, 30 s),
  master `2aa499d40` against this PR: identical outcomes for all 799 (frontend
  77 (9.6%), rustc 433 (54.2%), resource-limited 26 (3.3%), other 263 (32.9%)).
  No harness stops at this construct alone: `ThreadLocalRef/main` builds
  `LocalKey` statics whose function pointer is a closure, so after this PR it
  still stops at the borrow of the `LocalKey` static and then needs
  `#[thread_local]` statics, which are single-threaded globals here.
- Frontend rejections on master by first diagnostic (77): local types 27
  (`WithPadding` unions 7, `Rc`/`Arc`/`Box` of `dyn` or slices and `dyn Any`,
  async 2), calls 23 (float `exp`, `exp2`, `log*`, `powf` 11, `print!`/`format!`
  macros 4, 8 others), constants 9 (thread-local and `extern` statics),
  unsize coercions 5, expressions 5, transmutes in the crate 4, `fn` pointer
  comparison 2, unsafe call 1, `Box<dyn>` with drop glue 1.
- Limitation: closures with captures cannot coerce (rustc rejects them);
  `fn` pointer comparison stays rejected. Coverage of the added C++ lines is
  not applicable (no C++ changed).

## Extern static increment

`extern "C" { static X: u32; }` was rejected at its first use (`unsupported
Rust constant`). The driver now registers each `extern` static of an integer,
`bool` or float type like a mutable static: one global assigned
`Op::Nondet` in the entry function's first block, so every read sees one
arbitrary value until a write, and a borrow or address names the global. No
irep2 extension and no C++ change (`Op::Nondet`, `gen_nondet` and the mutable
static path already existed). A call of an `extern` function made rustc abort
(`can't type-check body of ... {extern#0}::increment`); it is now
`unsupported Rust call of an extern function`.

- Fixtures (new): `extern_static_nondet_fail`, `extern_static_same_value_pass`,
  `extern_static_mut_pass`, `extern_static_mut_fail`, `extern_static_float_fail`,
  `unsupported_extern_static_struct`, `unsupported_extern_fn_call`.
- Z3 (Bitwuzla could not be built: its CaDiCaL download is refused, so the
  default solver of this build is Z3 and `--z3` is the same run): 910/910
  Rust fixtures pass through ctest (`-R rust-frontend`).
- `ctest -LE regression`: 971/971 pass. No file outside `src/rust-frontend` changed, so no other regression label was run.
- GOTO (`extern_static_float_fail`, `--goto-functions-only`):
  `ASSIGN SCALE=NONDET(double);` in the entry block, `ASSIGN const#21=&SCALE;`,
  the null and alignment checks, `ASSIGN s=*_2;` and `ASSERT 0 // assertion
  failed: s == s` on the NaN path.
- Native oracle: `oracle/run_oracle.py` copies a fixture that declares `extern`
  statics with one `#[export_name]` definition per static, assigned the next
  input at the start of `main` (lines are kept), the order ESBMC assigns them.
  5/5 new fixtures agree (`extern_static_same_value_pass` 512 runs exhaustive,
  `extern_static_mut_pass` 256 runs exhaustive; each `_fail` fixture panics at
  ESBMC's line with its message, the float one for `NaN`). Kani 0.68.0: 5/5 agree.
- Mutation (copy of driver.rs, rebuilt, restored): initialising the global with
  zero turns `extern_static_nondet_fail` and `extern_static_float_fail`
  SUCCESSFUL.
- Kani harness `Static/unsafe_extern_static_uninitialized` (expects FAILED):
  now FAILED at its assertion, a match; master rejected it.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-20, 799
  harnesses, 317 dropped, conversion only: `--goto-functions-only`, Z3, 30 s),
  master `8622c0b7f` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 289 (36.2%) | 290 (36.3%) |
| rejected by the frontend | 77 (9.6%) | 81 (10.1%) |
| rejected by rustc | 433 (54.2%) | 428 (53.6%) |

  Five `ForeignItems` harnesses (`extern_fn_ptr`, `fixme_option_ref`,
  `fixme_varadic`, `missing_fn_fail`, `void_return/check_void_out_param`)
  counted as rustc rejections on master because the compiler aborted on an
  `extern` function; they are now frontend rejections (`call of an extern
  function`), so the frontend count rises while no harness converts less.
- Frontend rejections on this PR by first diagnostic (81): local types 27,
  calls 23, `extern` function calls 8, constants 5 (thread-local statics 2,
  `AssociatedTypes/type_of`, `Iterator/into_iter`,
  `Static/nested_static_same_bytes`), expressions 5, unsize coercions 5,
  transmutes in the crate 4, `fn` pointer comparison 2 (deliberately rejected:
  Rust does not specify it), unsafe calls 1, `Box<dyn>` with drop glue 1.
  Float `exp`, `log` and `powf` (11 harnesses) assert tolerances around values
  such as `exp(2.0)` that CBMC's approximations meet; a sound enclosure would
  have to be tight at those points, so they stay rejected.
- Limitation: an `extern` static of a struct, array, pointer or `char` type is
  rejected; an `extern` function has no body, so it is rejected rather than
  modelled as a nondet result. Coverage of the added C++ lines is not
  applicable (no C++ changed).

## `Rc<T>` increment

alloc's `std::rc` module is lowered from its MIR, as `Vec` is: `lowerable`
admits any alloc item whose path is in `std::rc` and the methods of trait
impls for `Rc`, `Weak` and `RcInner` (`rc_item`). `Rc::new` is `Box::new` plus
`Cell` counts, so no allocation code is new. Two driver additions let the
bodies convert: `intrinsics::abort` (reached by `inc_strong` when the strong
count wrapped to zero) is `Op::Panic` with message `abort`, so a path that
aborts fails the property; and core's `drop_in_place` of a sized pointee with
drop glue (`Rc::drop_slow` dropping its value) calls rustc's drop-glue shim on
the pointer, which the `Drop` terminator already did. No C++ and no irep2
change.

- Fixtures (new, 18): `rc_clone_drop_pass`, `rc_count_fail`, `rc_drop_count_fail`
  (passes if the drop were ignored), `rc_value_fail`, `rc_cell_shared_{pass,fail}`,
  `rc_refcell_pass`, `rc_leak_fail` (`mem::forget`, `--memory-leak-check`),
  `rc_try_unwrap_{pass,fail}`, `rc_weak_{pass,fail}`, `rc_drop_glue_pass`,
  `rc_user_drop_{pass,fail}`, `rc_nested_pass`, `unsupported_rc_dyn`,
  `unsupported_rc_make_mut`.
- Rust fixtures: 935/935 under Bitwuzla and 935/935 under Z3 (917 before).
- Native oracle: 16/16 new fixtures agree (every 8-bit input where there is a
  nondet value; each `_fail` panics at ESBMC's line with its message; the leak
  fixture is a LeakSanitizer report). Kani 0.68.0: 15/15 agree (`rc_leak_fail` is
  not given to Kani). An earlier `rc_try_unwrap_fail` unwrapped an `Err`:
  Kani fails there too but reports a placeholder message for the runtime-formatted
  `Debug`, so the fixture asserts `is_ok()` instead.
- GOTO (`rc_drop_count_fail`, `--goto-functions-only`): `Rc::drop` is
  `val = strong - 1; strong = val; IF strong == 0 THEN drop_slow`; `inc_strong`
  keeps core's `ASSERT cond // assumption of intrinsics::assume violated` for
  `strong != 0` and ends in `IF val == 0 THEN ASSERT 0 // abort`; the free is
  `OTHER FREE(ptr.pointer)` in `Global::deallocate`.
- Mutation: dropping `rc_item` from `lowerable` rejects 11 of the 12
  first-round `rc_` fixtures (the 12th, `rc_leak_fail`, needs only `Rc::new`).
  Before the glue call was added, `rc_drop_glue_pass`, `rc_user_drop_*` and
  `rc_nested_pass` stopped at `unsupported Rust call ... drop_in_place`
  (`unsupported_rc_drop_glue` in the first round of this PR). The `abort`
  mapping is not pinned by a fixture: a count of zero is unreachable from safe
  code, so only the GOTO excerpt above covers it.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout of 2026-12-20, 799
  harnesses, 317 dropped, conversion only: `--goto-functions-only`, Z3, 30 s),
  master `b838b789d` against this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| converts | 290 (36.3%) | 291 (36.4%) |
| rejected by the frontend | 81 (10.1%) | 80 (10.0%) |
| rejected by rustc | 428 (53.6%) | 428 (53.6%) |

  New: `Drop/drop_after_mutating_refcell` (`Rc<RefCell<T>>` with a `Drop` impl
  writing a `static mut`): verifies SUCCESSFUL, Kani 0.68.0 verifies it too.
  The other Kani `Rc` users are `Rc<dyn Trait>`, `Rc<[T]>` coercions and
  `Arbitrary` (`rc_arc.rs`), which stay rejected.
- Frontend rejections on master by first diagnostic (81, printed by a scratch
  driver): calls 23 (11 are float `exp`/`log`/`powf`, rejected on purpose; the
  rest `fmt::format` 2, `Path::new`, `PathBuf::new`, `Rc::new` (this PR),
  `slice::join`, `sort_by_key`, `str::parse` of a float, `Clone::clone`,
  `drop_in_place`), `extern` function calls 8, local types 28 (a union with
  padding 5, raw pointers to a custom DST 5, `dyn`, `Rc`, `Arc` and `Box<dyn>`
  of std traits about 13, a coroutine), constants 5, transmutes in the crate 4,
  expressions 4, invalid MIR 3, unsize coercions 2, `fn` pointer comparison 2,
  unsafe call 1, `Box<dyn>` with drop glue 1.
- Limitations: `Rc<dyn Trait>` (local type) and `Rc::make_mut` are rejected
  (fixtures); `Rc<[T]>`, `Rc<str>`, `Rc::from`, `Rc::new_cyclic`,
  `Rc::into_raw`/`from_raw` and `Arc` have no fixture and were not tried.
  `Rc::ptr_eq` of two different allocations fails the existing
  different-object pointer comparison assertion (a false failure, not an
  unsound pass). The abort mapping has no fixture. Coverage of added C++
  lines: not applicable (no C++ changed).
- Next run: `Arc` (same bodies over atomics), then `Rc<dyn Trait>`.

## `Arc<T>` increment

alloc's `std::sync` module is lowered from its MIR exactly as `std::rc` is:
`rc_item` admits the `std::sync` paths and the methods of trait impls for
`Arc` and `Weak`. The counts are core's single-threaded atomics, so
`fetch_add`, `fetch_sub` and `compare_exchange` already had a lowering. Two
driver changes: `hint::spin_loop` ends in the x86 `pause` extern, which is a
no-op `Op::Goto` (a scheduling hint, no effect on program state), and
`Arc::downgrade` and `sync::Weak::upgrade` are not lowered: both retry
`compare_exchange_weak`, which the atomics lowering lets fail spuriously, so
a loop over it has no bound (see Open limitations). They stop at `unsupported
Rust call`. No C++ and no irep2 change.

- Fixtures (new, 21): the 16 `rc_*` fixtures ported to `Arc`
  (`arc_{cell_shared,clone_drop,count,drop_count,drop_glue,leak,nested,refcell,try_unwrap,user_drop,value}_*`),
  `arc_atomic_shared_{pass,fail}` (an `Arc<AtomicU8>` updated through a clone),
  `arc_get_mut_{pass,fail}` (`get_mut`, `into_inner`), `unsupported_arc_dyn`,
  `unsupported_arc_make_mut`, `unsupported_arc_downgrade`. The `rc_weak_*`
  pair is replaced by `unsupported_arc_downgrade`.
- Rust fixtures: 966/966 under Z3. Bitwuzla could not be built in this
  environment (its CaDiCaL download is refused), so the default-solver pass
  was not run. `string_from_pass` timed out at 120 s while three runs shared
  4 cores and passes alone in 110 s.
- Native oracle: 18/18 verdict fixtures agree (every 8-bit input for the
  passing ones; each `_fail` panics at ESBMC's line with its message;
  `arc_leak_fail` is a LeakSanitizer report). Kani 0.68.0: 17/17 agree
  (`arc_leak_fail` is not given to Kani).
- GOTO (`arc_drop_count_fail`, `--goto-functions-only`): `Arc::drop` is
  `_2 = *dst; *dst = _2 - 1; IF _2 == 1 THEN fence; Arc::drop_slow`, with
  `dst` the address of `ArcInner.strong`; the free is `OTHER FREE(ptr.pointer)`
  in `Global::deallocate`; the failing assertion is `ASSERT 0 // assertion
  failed: Arc::strong_count(&a) == 2`.
- Mutation: removing `std::sync::` from `rc_item` fails 18 of the 18 `arc_*`
  fixtures.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `9ca967c`, 799 harnesses,
  317 dropped, conversion only: `--goto-functions-only`, Z3, 30 s, 4 at a
  time): converts 291 (36.4%; 265 finish, 26 hit the 30 s limit under load),
  rejected by the frontend 80 (10.0%), rejected by rustc 428 (53.6%). These
  match the `Rc<T>` increment's column; no harness changes outcome, because
  the Kani `Arc` users are `Arc<dyn Trait>`, `Arc<[T]>` coercions and
  `Arbitrary` (`rc_arc.rs`).
- Limitations: `Arc::downgrade`, `sync::Weak::upgrade`, `Arc::make_mut`,
  `Arc<dyn Trait>` are rejected; `Arc<[T]>`, `Arc<str>`, `Arc::from`,
  `Arc::new_cyclic`, `Arc::into_raw`/`from_raw` have no fixture and were not
  tried. `Mutex`, `RwLock` and threads are not modelled. Coverage of added
  C++ lines: not applicable (no C++ changed). `ctest -LE regression` not
  run (no C++ changed).
- Next run: `Mutex<T>` and `RwLock<T>` without contention, or a bounded
  model of a spuriously failing weak compare-exchange so that `downgrade`
  and `Weak::upgrade` can be admitted.

## `Mutex<T>` increment

std's `Mutex` is lowered from its MIR, as `Rc` and `Arc` are: `lowerable`
admits the `std::sync::Mutex*`, `std::sync::poison::` and
`std::sys::sync::mutex::` items and the methods of trait impls for `Mutex` and
`MutexGuard` (`sync_item`). The lock word is core's single-threaded `AtomicU32`.
Three driver changes, no C++ and no irep2 change:

- `futex::Mutex::lock_contended` is `Op::Panic` with message `deadlock: Mutex
  locked by the current thread`. With no threads, the compare-exchange in `lock`
  fails only when the thread already holds the lock, and natively `lock` then
  hangs (std documents a panic or a deadlock). A hang is not a safety violation
  in Rust, so this reports a path that never terminates as a failed property.
- `futex::Mutex::wake` is a no-op: `unlock` reaches it only when the state is
  CONTENDED, which only `lock_contended` sets.
- `Flag::guard` and `Flag::done` read std's `panicking()`: the static
  `std::rt::panic_count::GLOBAL_PANIC_COUNT` is admitted as a constant (it is
  written only while a panic unwinds, which `-Cpanic=abort` does not model, so
  it stays 0) and the cold `is_zero_slow_path` call, reachable only with a
  non-zero count, returns `true`. A mutex is therefore never poisoned.

- Fixtures (new, 12): `mutex_{lock,unlock,try_lock,into_inner,static,arc,drop_glue}_pass`
  (`mutex_unlock_pass` would fail as a deadlock if `Drop` did not unlock;
  `mutex_drop_glue_pass` is a `Mutex<Box<u8>>`), `mutex_{value,try_lock}_fail`,
  `mutex_relock_fail`, `unsupported_condvar` (`unsupported_rwlock` was removed by the `RwLock<T>` increment).
- Rust fixtures: 988/988 under Bitwuzla and 988/988 under Z3 (976 before), full suite run with 3 fixtures at a time and a 120 s limit.
- Native oracle: 9/9 verdict fixtures agree (every 8-bit input for the passing
  ones; each `_fail` panics at ESBMC's line with its message). Kani 0.68.0: 9/9
  agree. `mutex_relock_fail` is not given to the oracle: natively it hangs
  (`timeout 5` exits 124), which is the behaviour the property stands for.
- GOTO (`mutex_relock_fail`, `--goto-functions-only`): `Mutex::lock` is
  `_5 = atomic_compare_exchange::<u32>(&lock->inner.futex.v, 0, 1, Acquire,
  Relaxed)`, then `IF !(_5.discriminant == 0) THEN ASSERT 0 // deadlock:
  Mutex locked by the current thread` and otherwise `Flag::guard(&lock->poison)`
  and `map_result` building the guard.
- Mutation: dropping `sync_item` from the `std` arm of `lowerable` rejects all 10
  verdict fixtures; turning the `lock_contended` panic into a goto makes
  `mutex_relock_fail` SUCCESSFUL and changes no other fixture.
- Kani suite: of the 704 `.rs` files under `tests/kani` (Kani checkout
  `41d68ea`), 4 (0.6%) name `Mutex` (`SizeAndAlignOfDst/{main,main_assert,main_assert_fixme}`,
  `Drop/drop_slice`); all four need `Arc<Mutex<dyn Trait>>` or `Arc<Mutex<[T]>>`
  unsizing, which stays rejected, so no harness changes outcome. `RwLock` and
  `Condvar` occur in none. The suite was not re-run with `oracle/adapt_kani.py`.
- Limitations: `RwLock`, `Condvar`, `Once`, `OnceLock`, `LazyLock`, `Barrier`,
  `mpsc` and `thread::spawn` are rejected; `Mutex<dyn Trait>` and `Mutex<[T]>`
  coercions are rejected. `Mutex::lock` on a held mutex is reported as a
  failure although it is a hang rather than undefined behaviour; once threads
  are supported, a held lock may be released by another thread and this
  property must become a wait. A poisoned mutex is unreachable, so the
  `PoisonError` paths are never exercised. Coverage of added C++ lines: not
  applicable (no C++ changed).
- Next run: `RwLock<T>` without contention (the same futex shape, with reader
  counts), or `Arc<dyn Trait>`.

## `RwLock<T>` increment

std's `RwLock` is lowered from its MIR, as `Mutex` is: `sync_item` also admits
the `std::sys::sync::rwlock::` and `std::sync::RwLock*` items. Driver changes
only; no C++ and no irep2 change:

- `futex::RwLock::{read_contended,write_contended}` are `Op::Panic` with message
  `deadlock: RwLock locked by the current thread`. Without threads, `read` takes
  the slow path only when the lock is write-locked (or holds 2^30 - 2 readers)
  and `write` only when it is locked, by the thread itself, and then neither
  returns. As for `Mutex`, a hang is reported as a failed property.
- `futex::RwLock::wake_writer_or_readers` is a no-op: it is reached only with a
  waiting bit set, which only the slow paths set.
- `compare_exchange_weak` is lowered as a strong exchange when the function
  being lowered was reached from std's `RwLock` (`Lower::in_rwlock` walks the
  caller chain of the instance list). Every weak exchange there is in a retry
  loop (`read`'s slow path, `write_contended`, `Atomic::try_update` under
  `try_read`/`try_write`), so a spurious failure only adds a retry. Modelling
  it would make `try_write` unbounded and `write` report a false deadlock. A
  weak exchange written in the crate keeps its spurious failure
  (`atomic_cas_weak_fail`).

- Fixtures (new, 10; `unsupported_rwlock` removed):
  `rwlock_{read_write,two_readers,try,into_inner,static,drop_glue}_pass`,
  `rwlock_{value,try_write}_fail`, `rwlock_{write_while_read,read_while_write}_fail`.
- Rust fixtures: 1004/1005 under Z3 with 4 fixtures at a time and a 120 s limit
  (`string_from_pass` took 125 s alone with Z3, unrelated to this change; it
  passes in 120 s+ and was not slowed by it). **Bitwuzla was not run**: it needs
  CaDiCaL 2.x, whose download the environment refuses (apt has 1.7.4), so the
  Bitwuzla column of the gate is open and the change is not described as verified
  under it.
- Native oracle: 8/8 verdict fixtures agree (every 8-bit input for the
  passing ones; each `_fail` panics at ESBMC's line with its message). Kani
  0.68.0: 8/8 agree. `rwlock_{write_while_read,read_while_write}_fail` are not
  agreements: natively they hang (20 s timeout), which is the behaviour the
  property stands for, as for `mutex_relock_fail`.
- GOTO (`rwlock_write_while_read_fail`, `--goto-functions-only`): `write` is
  `_5 = atomic_compare_exchange_weak::<u32>(&lock->inner.state.v, 0,
  1073741823, Acquire, Relaxed)`, then `IF _3 == 0 THEN GOTO 2` (`Flag::guard`
  and `map_result` building the guard) and otherwise `ASSERT 0 // deadlock:
  RwLock locked by the current thread`.
- Mutation: with the weak exchange left spurious, `rwlock_read_write_pass`
  reports a false deadlock and `rwlock_try_pass` does not terminate; with the
  `write_contended` arm renamed, `rwlock_write_while_read_fail` and
  `rwlock_read_write_pass` are rejected as `unsupported Rust call`.
- Kani suite: no `.rs` file under `tests/kani` names `RwLock`, so no harness
  changes outcome; the suite was not re-run. The ranking was not re-measured
  this run (no Kani checkout adaptation was run).
- Limitations: `Condvar`, `Once`, `OnceLock`, `LazyLock`, `Barrier`, `mpsc`,
  `thread::spawn` and `RwLock::downgrade` are rejected; `RwLock<dyn Trait>` and
  `RwLock<[T]>` coercions are rejected. `RwLock::read` while write-locked and
  `write` while locked are reported as failures although they are hangs; once
  threads are supported they must become waits. Counts above 2^30 - 2 readers
  are unreachable without `mem::forget` loops and report the same message. A
  poisoned lock is unreachable. Coverage of added C++ lines: not applicable
  (no C++ changed).
- Next run: `Arc<dyn Trait>`, or re-measure the Kani ranking with
  `oracle/adapt_kani.py` and take its top rejected construct.

## VecDeque increment

Cause of the non-terminating `push_back` after `with_capacity(4)`: the
allocator returned `nondet ? &dynamic_1_array[0] : 0` (malloc may fail) and
core's `NonNull::new` tests `(usize)ptr == 0`, which symex could not decide, so
`Result<RawVec, _>` merged an Ok and an Err value and `cap` became symbolic.
`len == cap` in `push_back_mut` then took the `grow` branch under a symbolic
guard, and `handle_capacity_increase`'s `memmove` loop (symbolic count)
unwound without bound on that infeasible path. Two changes:

- `src/esbmc/parseoptions/driver.cpp`: for `.rs` inputs set
  `force-malloc-success` and `force-realloc-success`. The frontend already
  assumes `ptr != NULL` after every allocation, so no execution is lost.
- `src/util/expr/expr_simplifier.cpp`: `(T)&obj ==/!= 0` folds when the cast is
  at least as wide as the pointer (a narrower cast can truncate to zero). The
  simplifier already treats `&obj` as non-NULL and states that no object lives
  at address zero. Unit tests in `unit/irep2/null_cmp_fold.test.cpp` cover the
  fold, the narrow cast and a non-address pointer.

Fixtures: `vecdeque_pass` (growth from capacity 2 through five elements, front
and back pushes and pops, a nondet byte), `vecdeque_value_fail`,
`vecdeque_index_fail` (`Out of bounds access`), `vecdeque_pop_empty_fail`.
Without either change `vecdeque_pass` and `vecdeque_value_fail` give no verdict
in 60 s. Rust fixtures under Z3: 1036/1036 (Bitwuzla could not be built in this
run: CaDiCaL's download was refused). Native oracle: 4/4 agree (`vecdeque_pass`
exhaustive over 256 inputs). Kani not installed. Unit tests: 974/974. The 754
`esbmc`-label regressions whose names mention ptr, pointer, addr, null, malloc
or intptr pass; the full `esbmc` label (9796 tests) does not fit the 10-minute
cap.

Kani `main` (checkout `3100197`), `oracle/adapt_kani.py --z3 --timeout 20`, 4
jobs: 799 harnesses, 317 dropped (not plain), 482 run: match 270 (33.8% of
799), differs 8 (1.0%), resource-limited 12 (1.5%), frontend 78 (9.8%), rustc
431 (53.9%). The previous run read 268, 8, 17, 78, 428. The kernel killed a
worker for memory during this run, so differences of a few harnesses are noise.
`push_back` and `with_capacity` growth now terminate; Kani's own `VecDeque`
harnesses were not examined separately.

Open: `VecDeque` of types with drop glue, iterators, `extend`, `make_contiguous`,
`insert`/`remove` are not tested. A `Vec` or `VecDeque` of a nondet length
still unwinds with the length.

## `Box<dyn Trait>` drop glue increment

A `Box<dyn Trait>` of a type with drop glue was rejected at the coercion. The
drop is now rustc's `drop_in_place::<Box<dyn Trait>>` shim, and `dispatch` also
builds the body of `drop_in_place::<dyn Trait>`, one case per type coerced to
the trait. Driver only: no FFI, C++ or irep2 change. Taken ahead of the ranking
because destructors are a core construct whose assertions must be checked.

- Fixtures (new, 14; 3 more replace `unsupported_box_dyn`,
  `unsupported_box_dyn_generic` and `unsupported_box_dyn_fn_once_drop_glue`):
  `box_dyn_drop_{dispatch,order,upcast,fn}_{pass,fail}`,
  `box_dyn_drop_{field,held,list,compose}_pass`, `box_dyn_drop_{generic,leak}_fail`,
  `box_dyn_fn_once_glue_call_pass`, `box_dyn_fn_once_boxed_fail`,
  `unsupported_box_dyn_fn_once_shim_glue`.
- Rust fixtures: 1079/1079 under Bitwuzla and 1079/1079 under Z3. Unit tests: 982/982.
- Native oracle: 16/16 verdict fixtures agree (passing ones exhaustive). Kani
  0.68.0: 15/15 agree; `box_dyn_drop_leak_fail` is not given to it (no leak check).
- GOTO (`box_dyn_drop_dispatch_pass`): `drop_in_place::<dyn T>` is `IF _1.vtable
  == 0 THEN GOTO 1` (no glue), `== 1 THEN GOTO 2`, `== 2 THEN GOTO 3`, else
  `ASSERT 0`; case 2 is `_2=(Two *)_1.data; drop_in_place::<Two<'_>>(_2)`. The
  caller then runs `FREE(_2->0.pointer.pointer.data)`.
- Mutation (driver copies): skipping the glue changes 14 fixtures, running the
  first type's glue for every tag 3, skipping the free 10.
  `box_dyn_fn_once_boxed_fail` changes under none of them; master rejects it.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `bdacb49`, 799 harnesses, 317
  dropped), Z3, 20 s, 3 GB, 2 at a time per driver:

| Outcome (per harness) | master `343337630` | this PR |
|---|---|---|
| verdict matches Kani | 270 (33.8%) | 271 (33.9%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 12 (1.5%) | 12 (1.5%) |
| rejected by the frontend | 78 (9.8%) | 77 (9.6%) |
| rejected by rustc | 431 (53.9%) | 431 (53.9%) |

New match: `Drop/drop_after_move_closure_call`; no other harness changes outcome.
The 77 rejections by first diagnostic: local types 28 (`dyn` of core or auto
traits 7, padded unions 7, unsized `Arc`/`Rc` 5, others 9), calls 22 (float
`exp`, `exp2`, `ln`, `log2`, `log10`, `powf` 11), `extern` functions 8, constants
5 (thread-locals 2), transmutes in the crate 4, expressions 3, `fn` pointer
comparison 2, unsize 2 and 2, unsafe calls 1. Next: `dyn` of core and auto traits
(`dyn Send`, `dyn Error`, `dyn Iterator`).

Open: an `Fn` or `FnMut` closure with drop glue called as `dyn FnOnce`; `dyn` of
auto traits only (`Box<dyn Send>`); a new rejection when a type only borrowed as
`&dyn Trait` has glue that is not lowered (matrix row). Coverage of added C++
lines: not applicable (no C++ changed).
## Vec from iterators increment

Driver only; no C++ and no irep2 change. `pin_box_from` called `item_name` on
closures of alloc bodies, which have no name, so every `collect` that reached
`Vec::extend_trusted` ended in a rustc internal compiler error (esbmc#12755).
`vec_iterator_item` admits the three `alloc::vec` modules in the matrix row and
their integer copies.

- Fixtures: `vec_collect_{range,advanced,in_place}_{pass,fail}`,
  `vec_collect_in_place_overflow_fail`, `vec_extend_map_{pass,fail}`,
  `vec_extract_if_{pass,shift_fail,range_fail}`,
  `unsupported_vec_extract_if_struct`; `unsupported_vec_into_iter_collect`
  became `vec_into_iter_collect_pass`.
- Native oracle and Kani 0.68.0: 12 of 13 agree with each. The other,
  `vec_extract_if_range_fail`, has the same verdict and panic message, which std
  raises at its own line and ESBMC reports at the call site.
- Mutation: restoring `item_name` fails `vec_collect_range_*` and
  `vec_extend_map_*`; removing `vec_iterator_item` from `lowerable` fails
  `vec_extract_if_*` and `vec_collect_larger_*`; removing it from `core_integer_copy`
  fails `vec_collect_advanced_*`, `vec_extract_if_*` and
  `vec_into_iter_collect_pass`.
- `for x in vec` over a `vec![]` buffer had no verdict under plain BMC; see the
  loops over `Vec` increment.

## `Vec::remove` and `swap_remove` increment

Driver-only. `core_integer_copy` also accepts `ptr::copy` of integers inside
alloc's `Vec::try_remove` and `Vec::swap_remove`; the `assert_failed` helpers of
`insert_mut`, `remove` and `swap_remove` become `Op::Panic`. No C++ and no irep2
change.

- Fixtures (new, 6): `vec_remove_{pass,shift_fail,oob_fail}`,
  `vec_swap_remove_{pass,fail,oob_fail}`.
- Rust fixtures: the 127 Vec/String/heap/Box fixtures (name match) under each
  solver, 127/127 each except `binary_heap_concrete_{pass,fail}`, which also
  fail on unmodified master in this environment (rc 10; a memory kill was
  reported). The full 1000+ fixture suite was not run. Not claimed as complete.
- Native oracle: 5/6 agree. `vec_swap_remove_oob_fail` panics natively with the
  same message at a line inside std (`swap_remove` has no `#[track_caller]`),
  ESBMC reports the call site; verdict and message agree. Kani not run
  (not installed).
- Mutation: removing `try_remove` from the list makes `vec_remove_pass` and
  `vec_remove_shift_fail` rejected.
- Not measured: Kani suite ranking, coverage (no C++ changed).
- Limitations: `Vec::drain`, `sort` stay rejected.

## Recursive types increment

A type that points to itself was rejected as `unsupported Rust local type`:
building its type table entry visited the type again. `Types::entry` now leaves
the pointee of a pointer or slice to a recursive type open, and `Types::index`
adds it once the type that holds the pointer is complete. The C++ side gives
such a pointer a `symbol_type2t` subtype and adds the type symbol, as the C
frontend does for `struct node *`; operations that need the pointee's size or
shape follow the symbol. No irep2 extension, and no change outside
`src/rust-frontend`. If any part of a type is unsupported, the entries it added
are removed, so an unused static of that type leaves no unfinished entry.

The increment is not from the Kani ranking: linked lists and trees are basic
Rust, and master rejected them without listing the limitation. No adapted Kani
harness needs only this.

- Fixtures (new, 23): `recursive_*` (20), `pointer_chain_pass`,
  `unsupported_recursive_growing`, `unsupported_recursive_member`.
- Rust fixtures: 1092/1092 under Bitwuzla 0.9.0 and 1092/1092 under Z3 4.8.12.
  `binary_heap_concrete_{pass,fail}` are `THOROUGH` and were run in that mode;
  `--modes CORE` skips them and the README loop counts that as a failure
  (#12735). `ctest -LE regression`: 974/974. No file outside
  `src/rust-frontend` changed, so no other regression label was run.
- Native oracle: 21/21 agree (every 8-bit input, 10011 runs for the `i32` one).
  Kani 0.68.0: 20/20 agree (`recursive_leak_fail` is not given to Kani). The
  tree fixtures need `--unwind 4` in Kani.
- GOTO (`recursive_list_fail`, `--goto-functions-only`): `Box<Node>` holds
  `tag-Node * pointer`; `tail.0.pointer.pointer=MALLOC(tag-Node { unsigned char
  value; unsigned char [7] anon_pad#1; tag-std::option::Option<...> ... })`,
  `head={ .value=1, .next=_7 }`, `_18=_23->value`, with the null and alignment
  claims of each dereference and `ASSERT 0 // assertion failed: next.value !=
  200`.
- Mutation (scratch drivers, preloaded): without the deferral, and with a wrong
  pointee index, the 19 verdict fixtures written by then fail; without the
  rollback `recursive_static_unlowered_pass` fails; with component levels bounded
  by the recursion limit (128) `pointer_chain_pass` is rejected. On master
  `unsupported_recursive_growing` does not terminate.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `bdacb49`, 799 harnesses,
  317 dropped, conversion only: `--goto-functions-only`, 30 s), master
  `adcc597a9` against this PR: no harness changes outcome. Converts 266 (33.3%),
  resource-limited 24 (3.0%), rejected by the frontend 78 (9.8%), rejected by
  rustc 431 (53.9%).
- Frontend rejections by first diagnostic (78): local types 28 (`dyn` of std
  traits, `Rc`/`Arc` of `dyn` or slices and coroutines 15, unions with padding 7,
  custom DST pointers 5, `ArgParser` 1), float `exp`/`log`/`powf` 11, `extern`
  function calls 8, constants 7, transmutes in the crate 4, `fn` pointer
  comparison 2, the rest calls, unsize coercions and expressions.
- Probes rejected or without a verdict, 35 of 87: `Vec` of elements with drop
  glue (`Box`, `Vec`, `String`, `Box<dyn>`) 4, other `Vec` methods and iteration
  8 (two of them give no verdict in 15 s), `dyn` of std traits 4, collections (`BTreeMap`, `HashMap`, `LinkedList`) 3,
  `OnceLock`, `LazyLock` and thread-locals 3, threads and channels 2, others 11. `Vec::extend` of an array, `Iterator::collect` into a `Vec` and
  `Vec::retain` end in an internal compiler error of rustc rather than a
  diagnostic.
- Limitations: plain BMC does not bound a `for` loop over a slice of a recursive
  type (the simplifier keeps a cast to a pointer whose subtype is a symbol, so
  the end test is not constant); `--incremental-bmc` and `--k-induction` prove
  it. An `Rc<T>` whose `T` has an `Option<Box<_>>` or `Option<Rc<_>>` field fails
  `the layout's size differs from the allocation's`: a false failure, also on
  master and without recursion, since an enum here has no niche. `Vec<Node>` in
  `Node` stops at the drop glue of `Vec` elements. Coverage of the added C++
  lines unmeasured.
- Next run: `Vec<T>` of elements with drop glue (`drop_in_place::<[T]>`).

## `Vec` of elements with drop glue increment

Driver only; no C++ and no irep2 change. `Vec`'s destructor, `truncate`, `clear`
and `vec::IntoIter`'s destructor call core's `ptr::drop_in_place` on `*mut [T]`.
The driver lowered that call only for a sized pointee; it now also calls rustc's
`drop_in_place::<[T]>` shim for a slice. The arm needs a library body: a slice
dropped by the crate's own `unsafe` code, also inside a closure, stays rejected.
Taken because the recursive types increment named it next and destructors are a
core construct.

- Fixtures (new, 26; 2 renamed from `unsupported_vec_into_iter_drop_glue` and
  `unsupported_vec_macro_drop`): `vec_drop_{order,truncate,cond,into_iter,value}_{pass,fail}`,
  `vec_{box,box_dyn,rc,nested}_{pass,fail}`, `vec_drop_{second,leak}_fail`,
  `vec_drop_zst_pass`, `vec_string_pass`, `vec_into_iter_box_pass`,
  `vec_macro_box_pass`, `unsupported_vec_remove_box`, `unsupported_vecdeque_box`,
  `unsupported_unsafe_drop_in_place_slice{,_closure}`.
- Rust fixtures: 1152/1152 under Bitwuzla and 1151/1152 under Z3 within 120 s;
  `recursive_rc_pass` took 140 s under Z3, on master too, and is SUCCESSFUL.
- Native oracle: 24/24 agree. Kani 0.68.0: 23/23 agree (`vec_drop_leak_fail` is
  not given to Kani). LeakSanitizer misses one forgotten 1-byte box, also from a
  plain array, so the leak fixture drops three elements.
- GOTO (`vec_drop_order_fail`), in `drop_in_place::<[Digit<'_>]>`: `_2=_1.len;
  _3=0; 1: _7=_3 == _2; IF _7 == 0 THEN GOTO 2; GOTO 3; 2: _6=&_1.data[_3];
  _3=_3 + 1; const#8=&(*_6); drop_in_place::<Digit<'_>>(const#8); GOTO 1`.
- Mutation (scratch drivers, preloaded): skipping the slice glue changes 22 of the
  28 fixtures, and restoring the old guard changes 25 of the first 27. Admitting
  a slice in a crate body changes `unsupported_unsafe_drop_in_place_slice_closure`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `8ce0d94`, 799 harnesses, 317
  dropped, conversion only: `--goto-functions-only`, 30 s), master `f88674af3`
  against this PR: rejected by the frontend 76 (9.5%) and 75 (9.4%), rejected by
  rustc 428 (53.6%) in both, the rest 295 (36.9%) and 296 (37.0%).
  `Vectors/vector_extend_in_new` changes and matches Kani when verified (both
  solvers). No verdict of another harness was measured. The script counts a
  GOTO dump that contains the word `memory` as resource-limited.
- Frontend rejections by first diagnostic (75): local types 27, calls 22, `extern`
  functions 8, constants 4, transmutes 4, expressions 3, unsize coercions 2 and
  2, `fn` pointer comparisons 2, unsafe calls 1.
- Limitations: a `for` loop over such a `Vec`, or a length symex cannot fold, has
  no verdict under plain BMC (as for elements without drop glue), only under
  `--incremental-bmc`; a `Vec` in its own element type (`struct N { k: Vec<N> }`)
  gave no verdict in 50 s under either. `vec![Some(x), None]` of a pointer and an
  integer fails `array bounds violated: heap object`: a false failure, also on
  master. A null `*mut T` of a zero-sized `T` passed to `ptr::drop_in_place` by the
  crate is not reported, also on master. Coverage of added C++ lines: not
  applicable (no C++ changed).
- Next run: `ptr::copy` of non-integer elements in `Vec::remove`, `insert` and
  `VecDeque`, after #12793.

## `Vec::spare_capacity_mut`, `extend_from_within`, `retain` and `dedup` increment

`convertert::slice_pointer` retypes the data pointer of a slice aggregate
instead of requiring the element's own pointer type (esbmc#12779), and the driver
models the `copy_nonoverlapping` of three more `Vec` bodies.

- Fixtures (new, 14): `vec_spare_capacity_{pass,wide_pass,fail,index_fail}`,
  `vec_extend_from_within_{pass,wide_pass,nondet_pass,fail,range_fail}`,
  `vec_retain_mut_{pass,fail}`, `vec_retain_struct_pass`, `vec_dedup_{pass,fail}`.
- Rust fixtures: 1140/1140 under Bitwuzla 0.9.0 and 1140/1140 under Z3 4.13.3
  (`CORE` and `THOROUGH`, 120 s). `ctest -LE regression`: 982/982. No file outside
  `src/rust-frontend` changed, so no other regression label was run.
- Native oracle: 13/14 agree. `vec_extend_from_within_range_fail` panics natively
  on the same check, at core's line and with the formatted message.
- Kani 0.68.0 (unwind 4 or 5): 12/14 agree; `vec_extend_from_within_range_fail` fails in Kani on
  the same check with a placeholder message, and
  `vec_extend_from_within_nondet_pass` gives no verdict in 420 s.
- Mutation: with the change reverted all 14 fail; with a null data pointer, or
  one off by one element, all 14 fail; with the copied count forced to 0, 8 fail.
- After merging #12806, `retain` of elements with drop glue is no longer rejected;
  `vec_retain_drop_{pass,fail}` pin it. Both agree with the native oracle under
  Bitwuzla and Z3. Kani not run on these two.
- Coverage of the changed C++ lines unmeasured.

## `dyn` of auto and core traits increment

`dyn Send` has no principal trait and `dyn Iterator` is not crate-local, so the
driver rejected both as local types. It now accepts any `dyn` whose principal
trait is absent, crate-local or in core outside `core::fmt`. Driver only: no FFI,
C++ or irep2 change. Taken because `dyn` was the largest cluster of the local
types Kani's harnesses stop at.

- Fixtures (new, 19): `dyn_auto_{drop,nested,upcast}_{pass,fail}`,
  `dyn_core_trait_{pass,fail}`, `dyn_error_{pass,fail}`,
  `dyn_iterator_{box,ref,super}_{pass,fail}`, `unsupported_dyn_any`,
  `unsupported_dyn_iterator_nested`, `unsupported_box_dyn_error_from`.
  `unsupported_box_dyn_fn_once_shim_glue` is still rejected; its diagnostic now
  names the crate's call instead of a line of core.
- With Vec drop glue (#12806) merged: Rust fixtures 1171/1171 under Bitwuzla and
  1171/1171 under Z3, unit tests 983/983. The Kani table below predates that
  merge.
- Native oracle: 16/16 agree (passing ones exhaustive), and 8/8 failing ones with
  Z3's counterexamples. Kani 0.68.0: 16/16 agree, with an unwind bound of 5 for
  `dyn_iterator_ref_*`.
- GOTO (`dyn_auto_drop_pass`): `drop_in_place::<dyn Send>` is `IF _1.vtable == 0
  THEN GOTO 1; IF _1.vtable == 1 THEN GOTO 2; GOTO 4`, case 1 is `_2=(Many
  *)_1.data; drop_in_place::<Many>(_2)`, case 4 is `ASSERT 0`.
- Mutation (of the 16 verdict fixtures): dispatching every tag to the first case
  changes 10, to the last case 12, skipping the drop glue 5. Undoing the auto,
  core and `Box<Iterator>` admissions rejects 6, 10 and 2. Without the forwarding
  guard `unsupported_dyn_iterator_nested` is no longer rejected.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `8ce0d94`, 799 harnesses, 317
  dropped), Bitwuzla, 60 s, 3 GB, 2 at a time per driver:

| Outcome (per harness) | master `f88674af3` | this PR |
|---|---|---|
| verdict matches Kani | 276 (34.5%) | 279 (34.9%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 11 (1.4%) | 11 (1.4%) |
| rejected by the frontend | 76 (9.5%) | 73 (9.1%) |
| rejected by rustc | 428 (53.6%) | 428 (53.6%) |

New matches: `Drop/drop_nested_boxed_dyn`, `DynTrait/different_crates` and
`DynTrait/different_crates_fail`; no other harness changes outcome. The 73
rejections by first diagnostic: calls 24 (float `exp`, `exp2`, `ln`, `log2`,
`log10`, `powf` 11), local types 21 (unions with padding 7, `Arc`/`Rc` of `dyn`
or slices 4), `extern` functions 8, expressions 5, constants 4, transmutes in the
crate 4, `fn` pointer comparison 2, unsize 2 and 2, unsafe calls 1.

Open: `TypeId` (`TypeId::of`, `dyn Any` methods; 3 of the harnesses above stop
in core's `any.rs`), `From<E>` for `Box<dyn Error>`, so `?`
into it, and `Rc<dyn Trait>`. A method called on a `Box<dyn Trait>` in a function
that also contains `unsafe` is rejected as a transmute, also on master. Coverage
of added C++ lines: not applicable (no C++ changed).

Next run: `TypeId::of` and `==`, which unlocks `dyn Any`.

## Loops over `Vec` increment

`for x in &v` was rejected: `IntoIterator` for `&Vec` has a reference as its self
type, which the driver's item filter did not look through. `for x in v.iter()` and
`for x in v` over a `vec![..]` buffer converted but gave no verdict under plain
BMC. The exit test compares two addresses behind the cast from
`*mut MaybeUninit<[T; N]>` to `*mut T`. Every `typecast2t` names
`__ESBMC_rounding_mode`; the Rust frontend did not define that global, so symex took
such an address for one that may be stale (`level2t::all_l2_symbols_current`) and
did not propagate it. The frontend now declares it and assigns 0 at entry, as the C
frontend's static initialisation and the LD frontend do. No irep2 change and no
change outside `src/rust-frontend`.

Taken before the Kani ranking's next entries because a loop over a `Vec` is a basic
construct: of 21 probes of `Vec`, `VecDeque` and `String` iteration, 11 had no
verdict on master and 4 were rejected.

- Fixtures (new, 19): `vec_for_ref_{pass,last_fail,wide_pass,wide_fail}`,
  `vec_for_mut_{pass,fail}`, `vec_for_value_{pass,fail,break_pass}`,
  `vec_for_generic_pass`, `vec_for_symbolic_len_{pass,fail}`,
  `vecdeque_for_ref_{pass,fail}`, `binary_heap_for_ref_{pass,fail}`,
  `str_string_pattern_{pass,fail}`, `unsupported_vec_drain`.
- Rust fixtures: 1171/1171 under Bitwuzla 0.9.0 and 1171/1171 under Z3 4.13.3,
  `THOROUGH` ones included. `ctest -LE regression`: 983/983.
- Native oracle: 18/18 agree with Bitwuzla's counterexamples, 8/8 `_fail` with Z3's;
  every passing fixture is run exhaustively. Kani 0.68.0: 18/18 agree
  (`--unwind 4`, 6 for `str_string_pattern_*`).
- GOTO (`vec_for_ref_last_fail`): `__ESBMC_main` is `alloc=ARRAY_OF(0);
  is_dynamic=ARRAY_OF(0); alloc_size={ 0 }; rounding_mode=0; rust::main()`;
  `<&Vec<u8> as IntoIterator>::into_iter` reads `_5=self->buf.inner.ptr.pointer;
  count=self->len` and returns `{ .ptr=self, .end_or_len=self + count }`; the loop
  ends in `IF _14 == 0 THEN GOTO 2`, and `ASSERT 0 // assertion failed: x % 2 == 0`
  is in its body.
- Mutation (scratch builds): without the global, 8 of 14 verdict fixtures (heap and string pairs not run) have no
  verdict in 20 s; with the old item filter 13 of 18 are rejected; with an iterator whose
  end is its start 10 of the 14 change verdict, 3 of them from FAILED to SUCCESSFUL. Each of the
  18 changes under at least one.
- Kani suite (`oracle/adapt_kani.py`'s adaptation, Kani checkout `8ce0d94`, 799
  harnesses, 317 dropped, Bitwuzla, 30 s and 3 GB each), master `0354661dd` against
  this PR:

| Outcome (per harness) | master | this PR |
|---|---|---|
| verdict matches Kani | 277 (34.7%) | 279 (34.9%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 11 (1.4%) | 9 (1.1%) |
| rejected by the frontend | 75 (9.4%) | 75 (9.4%) |
| rejected by rustc | 428 (53.6%) | 428 (53.6%) |

  `Iterator/into_iter` and `Vectors/vector_extend_loop` now match, under both
  solvers. The harnesses that differ are the same 8.
- Frontend rejections by construct (75): `dyn` of std traits, and `Rc` or `Arc` of
  `dyn` and slices 12, float `exp`/`ln`/`log`/`powf` 11, `extern` functions 8,
  unions with padding 7, custom DSTs 8, `fmt` output 4, transmutes in the crate 4,
  `fn` pointer comparisons 2, thread-locals 2, the rest one or two each.
- Limitations: `Vec::drain`, `Vec<()>` loops and `String::clone` stay rejected.
  A `Vec` of `Option`s or other enums with payloads reports a false `array bounds
  violated` (#12851), which a loop over one now reaches. Coverage of the added C++
  lines unmeasured.
- Next run: `Rc<dyn Trait>` and `Arc<dyn Trait>`, after #12868.

## `Vec::insert` increment

Driver-only, one line: `core_integer_copy` also accepts the `ptr::copy` inside
alloc's `Vec::insert_mut` (`Vec::insert` calls it). It was rejected because
`insert` reached `grow_one` and did not terminate; esbmc#12715 fixed that. The
entry for `Vec::remove` is dropped, since its copy is in `Vec::try_remove`. No
C++ and no irep2 change.

- Fixtures: `vec_insert_{pass,shift_fail,oob_fail,wide_pass}`,
  `vec_remove_wide_{pass,fail}`, `unsupported_vec_remove_tuple` (new, 7);
  `unsupported_vec_insert` is removed. The `wide` ones use `u32` elements and a
  symbolic index.
- Mutation: with master's driver the four `vec_insert_*` are rejected. Passing
  the element count instead of the byte count to `__ESBMC_memmove` turns
  `vec_insert_wide_pass` and `vec_remove_wide_pass` to FAILED, while the `u8`
  ones, `vec_insert_pass` and `vec_remove_pass`, stay SUCCESSFUL.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1132/1132, Z3
  4.8.12 1129/1132. `binary_heap_concrete_pass`, `memrchr_rfind_pass` and
  `recursive_rc_pass` exceeded the cap under Z3 and read SUCCESSFUL without it
  (165, 167 and 276 s, run together). Comparing `--goto-functions-only` with
  master's driver over the 1132 fixtures: 1128 are identical, those three
  included, and 4 differ, the `vec_insert_*` ones.
- Native oracle: 6/6 agree. Kani 0.68.0: 5/6 agree; for `vec_insert_oob_fail`
  Kani fails the same bounds panic but reports its placeholder message and a
  line in std, since it does not format runtime messages. The same holds for
  `vec_remove_oob_fail` and `vec_swap_remove_oob_fail`; Kani agrees on the other
  four fixtures of the `Vec::remove` increment.
- Kani `main` (`8ce0d94`), `oracle/adapt_kani.py --esbmc-flag=--z3 --timeout 20`:
  799 harnesses run, 317 more dropped; match 273 (34.2%), differs 8 (1.0%),
  resource-limited 14 (1.8%), frontend 76 (9.5%), rustc 428 (53.6%). Master's
  driver gives the same outcome for every harness. The 76 stop at: local type
  27, call 23 (11 of them `exp`, `ln`, `log*` and `powf`), extern function call
  8, constant 4, transmute 4, expression 3, unsize 4, fn pointer comparison 2,
  unsafe call 1.
- Unit tests: 982/982. Coverage: no C++ line is added.
- After merging master `700c578e8`, `testing_tool.py --timeout 120`, `CORE` and
  `THOROUGH`: Bitwuzla 0.9.0 1222/1222, Z3 4.8.12 1221/1222. `recursive_rc_pass`
  exceeds the cap under Z3 and reads SUCCESSFUL without it (310 s). With master's
  driver 1218 of the 1222 GOTO programs are identical, that one included, and the
  four `vec_insert_*` are rejected. Native oracle: 6/6 agree under each solver.
  Unit tests: 985/985. The Kani runs above were not repeated.
- Limitation: `insert` after a `remove` with a symbolic index has no verdict
  under plain BMC: symex does not fold the length, so the memmove loop unwinds
  without bound. `--incremental-bmc` decides it, and each of the two alone
  verifies.
- Next run: structs with an unsized tail (slice or `str`), the
  largest group of core Rust above: `Projection/slice_slice_projection.rs` (3),
  `SizeAndAlignOfDst/slice_tail_padding.rs` (2),
  `UnsizedCoercion/assoc_type_tail_coercion.rs` (2) and
  `SliceDst/constant_index_dst_field.rs` (1).

## `Rc<dyn Trait>` and `dyn` tails increment

`Rc<dyn Trait>` points to `RcInner<dyn Trait>`, a struct whose last field is
unsized, which the driver rejected as a local type. `Types::info` now accepts a
struct that ends in a `dyn` value, at any depth, and one coercion arm
(`coerced_pointer`) replaces those of `&T`, `Box<T>` and `Box<dyn Sub>` and covers
`Rc`, `Arc`, `Weak` and `Pin`. No irep2 extension and no change outside
`src/rust-frontend`. Taken because trait objects lead the priority list and two
earlier increments named it next.

- Fixtures (new, 38; `unsupported_rc_dyn` and `unsupported_arc_dyn` removed):
  `rc_dyn_{,drop_,fn_,upcast_,vec_,weak_}{pass,fail}`, `rc_dyn_leak_fail`,
  `arc_dyn_{,drop_}{pass,fail}`, and `{pass,fail}` of `rc_refcell_dyn`,
  `arc_mutex_dyn`, `pin_dyn`, `struct_dyn_tail`, `dyn_tail_align`,
  `box_struct_dyn_tail_drop`, `size_of_val_dyn`; `unsupported_rc_dyn_{self,from_box,from_raw}`,
  `unsupported_rc_slice`, `unsupported_ref_dyn`, `unsupported_struct_dyn_constant`,
  `unsupported_size_of_val_packed_dyn`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla
  1258/1258, Z3 1257/1258. `recursive_rc_pass`
  exceeds the cap under Z3, as on master, and reads SUCCESSFUL without it (355 s).
  The 1220 older ones ran before a last refactoring; since
  then the `--goto-functions-only` output of all 1258 is unchanged, except for the two
  rejection fixtures it added.
- Unit tests: 985/985.
- Native oracle: 31/31 agree with Bitwuzla's counterexamples and 31/31 with Z3's;
  every passing fixture is run exhaustively.
- Kani 0.68.0: 23/27 agree (the four `_fail` fixtures with `--memory-leak-check` are
  not given to it). `struct_dyn_tail_*` and `dyn_tail_align_*` disagree because
  Kani places an unsized field without the alignment in the vtable: for
  `Inner { n: 20u8, value: 7u32 }` as `&Inner<dyn V>` it fails
  `o.n == 20 && o.value.get() == 7`, which holds natively with and without `-O`.
- GOTO (`rc_dyn_drop_fail`, `Rc::<dyn Named>::drop_slow`): `_6={ .data=(void
  *)((unsigned char *)_7.data + 16), .vtable=_7.vtable & 4294967295 };
  drop_in_place::<dyn Named>(_6)`.
- Mutation, of the 31 verdict fixtures: size and alignment constants changed 18,
  tag forced to 0 17, metadata not masked 21, the tail offset of the next larger
  alignment 5, drop glue of a `dyn` skipped 2. Master rejects all 31.
- Coverage of the added C++ lines, before that refactoring: 123/130; the other
  seven are `invalid(...)` checks of malformed MIR.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `64ba348`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB, one at a time per driver:

| Outcome (per harness) | master `62c771e4b` | this PR |
|---|---|---|
| verdict matches Kani | 283 (35.2%) | 285 (35.5%) |
| verdict differs | 10 (1.2%) | 10 (1.2%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 73 (9.1%) | 71 (8.8%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

  New matches: `DynTrait/unsized_rc_cast` and `SizeAndAlignOfDst/main`; no other
  harness changes outcome. The 71 rejections by first diagnostic: calls 23, local
  types 18 (unions with padding 7, structs with a slice or `str` tail 5), `extern`
  functions 8, expressions 5, constants 4, transmutes in the crate 4, unsafe calls
  3, unsize coercions 2, `fn` pointer comparisons 2, `invalid Rust MIR` 2.
- Limitations: `Rc<[T]>`, `Rc<str>`, `Rc::from(Box<dyn Trait>)`, `Rc::from_raw` of a
  `dyn`, methods with `self: Rc<Self>` on a `dyn`, `Ref<dyn Trait>` and
  `size_of_val` of a packed struct are rejected. An `Rc` of an over-aligned type
  (`#[repr(align(32))]`) still fails `the layout's size differs from the
  allocation's` falsely, now also as `Rc<dyn Trait>`.
  `UnsizedCoercion/assoc_type_tail_coercion` stops at `invalid Rust MIR` instead
  of a located diagnostic, also on master.
- Next run: structs with a slice or `str` tail, with the address and length
  representation used here for `dyn`; that also opens `Rc<[T]>`.

## Rust layout increment

`Types::info` and `Types::enumeration` send rustc's offsets for every type
`rust_layout` accepts; `struct_type` in `rust_mir.cpp` replaces `padded_struct`.
No irep2 and no shared-code change. The FFI's `rust_type_infot` grows by one
slice.

- Fixtures: 26 new, 22 with a verdict and 4 rejections. After merging master
  `400349d15`, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla
  0.9.0 1284/1284, Z3 4.8.12 1284/1284.
- A struct whose last field may be unsized (`T: ?Sized`) gets rustc's layout only
  if that is its natural one: a `dyn` view reads the fields before the tail at
  their natural offsets. `dyn_metadata` now compares every field's offset with
  the view's, not only the tail's.
- GOTO (`--goto-functions-only`): `enum E { A(u8), B(u32), C }` is `tag-E {
  unsigned char discriminant; tag-E::C { } C; tag-E::payload { A { unsigned char
  0; unsigned char [6] anon_pad#1; } A; B { unsigned char [3] anon_pad#0;
  unsigned int 0; } B; } payload; }`, 8 bytes; `struct S { a: u8, b: u32, c: u8 }`
  is `{ unsigned int b; unsigned char a; unsigned char c; unsigned char [2]
  anon_pad#3; }`.
- Native oracle (`--random 300 --max-runs 3000`): 19/22 agree. The three
  `layout_*_end_fail` read out of bounds, which has no native symptom. Kani
  0.68.0, `#[kani::unwind(6)]`: the expected verdict and check on 18/22, `pointer
  outside object bounds` for those three. Its compiler panics on the two
  `layout_tail_struct_ref_*`, and it fails `d.v.get()` in the two
  `layout_dyn_tail_prefix_*`, which holds natively (it places an unsized field
  without the vtable's alignment, as for `struct_dyn_tail_*` above). For three of
  the four rejected programs Kani reports the out-of-bounds read, and SUCCESSFUL
  for `unsupported_layout_niche_byte_add`, which is valid.
- Mutation: with the frontend of master `83354e930` 14 fail, under both solvers.
  `layout_tail_struct_ref_*` fail if a reference to a struct ending in a slice
  counts as laid out like rustc's, and `layout_dyn_tail_prefix_*` without the
  `T: ?Sized` rule. Each of the other eight fails under at least one of: field
  values in declaration order, an unsigned tag, the first payload in place of the
  active one, a zero payload, a zero discriminant. Without the cast guard three of
  the rejections fail; without the byte-offset guard the fourth does.
- Unit tests: 985/985. Coverage: unmeasured.
- Challenge harnesses (`scripts/vrs/ch*_harnesses.py`, 2950 crates): no verdict
  changes against master; see the ledger.
- Next: read the tag of a niche enum from its payload, which would lay out
  `Option<&T>` and `Option<Box<T>>` as rustc does and close #12851.
## `array::from_fn` and `MaybeUninit` constants increment

`array::from_fn`, `<[T; N]>::map` and the `clone` of an array of non-`Copy` elements
stopped at the constant `MaybeUninit::uninit()` in core's `try_from_fn`. The driver now
builds such a constant with the existing union aggregate; core's bodies need nothing
else. No irep2 extension, no C++ change. Taken because the previous increment named
these the most basic core functions that do not verify, and the larger groups are
claimed by open PRs.

- Fixtures (new, 15): `array_from_fn_{pass,fail}`, `array_map_{pass,fail,overflow_fail}`,
  `array_map_drop_{pass,fail}`, `array_clone_{pass,fail}`,
  `maybe_uninit_constant_{pass,fail,read_fail}`,
  `unsupported_maybe_uninit_constant_{partial,padding,invalid}`.
- GOTO (`array_from_fn_fail`, `try_from_fn`): `const#11=NONDET(MaybeUninit<u8> {...});
  array={ const#11, const#11, const#11 }; _5=&array; _4={ .data=&(*_5)[0], .len=3 };
  _3=try_from_fn_erased(_4, cb)`, then `_8={ array[0].value.value.0, ... }`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1273/1273, Z3 4.13.3 1273/1273 (`chars_count_nondet_fail` and `memrchr_rfind_pass`
  exceeded the cap while the machine was loaded and passed when run again; their GOTO
  programs equal master's). Unit tests: 985/985.
- Native oracle: 11/12 agree with Bitwuzla's counterexamples, and 6/7 `_fail` fixtures
  with Z3's. Kani 0.69.0: 11/12 agree. The other is `maybe_uninit_constant_read_fail` in
  each: it reads an uninitialised byte, which does not panic and which Kani does not
  check by default; Miri reports undefined behaviour at that read.
- Mutation: master rejects the 12 verdict fixtures; initialised constants of any `T`
  accepted: 2 change (`padding`, `invalid`); every constant taken as uninitialised: 4;
  a partly initialised one taken as uninitialised: 1 (`partial`).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `64ba348`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB, two at a time per driver. No harness changes outcome:
  none that is adapted calls these functions.

| Outcome (per harness) | master `6ce00a736` | this PR |
|---|---|---|
| verdict matches Kani | 285 (35.5%) | 285 (35.5%) |
| verdict differs | 10 (1.2%) | 10 (1.2%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 71 (8.8%) | 71 (8.8%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: `MaybeUninit` constants of `bool`, `char`, floats, references, enums and
  padded structs are rejected unless uninitialised. A read of an uninitialised byte is
  an arbitrary value, not a failure. The padding of a struct built at run time reads as
  zero through a `*const u8`, on master too. `Box::new` passed as a function value
  (`map(Box::new)`) is rejected, as for `Option::map`.
- Next run: `<[T; N]>::each_ref` and `each_mut`, which stop at the transmute of
  `[*const T; N]` to `[&T; N]`, with `Box::new` as a function value.

## `TypeId` and `dyn Any` increment

`TypeId::of` stopped at its constant and `dyn Any` and `dyn Error` downcasts at the
transmute in `TypeId`'s `==`. A `TypeId` is now a struct of two 64-bit integers holding
rustc's type hash, so both reuse the integer constants and the byte-level `transmute`;
alloc's `Box::downcast` bodies are lowered. No irep2 extension, no C++ change. Taken
because trait objects lead the priority list, 3 Kani harnesses stopped here, and the
larger groups are claimed by open PRs (`slice` tails, padded unions) or assert
tolerances that Rust does not guarantee (`exp`, `ln`, `log*`, 10).

- Fixtures (new, 19; `unsupported_dyn_any` removed): `type_id_{pass,fail}`,
  `dyn_any_{pass,fail,mut_fail,unsafe_pass}`, `box_dyn_any_{pass,fail,leak_fail}`,
  `rc_dyn_any_{pass,fail}`, `dyn_error_downcast_{pass,fail}`,
  `unsupported_type_id_{order,hash,pointer_cast,transmute,dyn_cast}`,
  `unsupported_box_dyn_error_send_downcast`.
- GOTO (`type_id_fail`, `TypeId`'s `==`): `_4=*this; _3=(unsigned _ExtInt(128))(0 |
  ((unsigned _ExtInt(128))((unsigned char)(_4.data[0] >> 0))) << 0 | ...); _0=_3 == _5`,
  with `_4` a `tag-std::any::TypeId { unsigned long int [2] data; }`.
- Soundness: rustc derives the hash from the crate's name too, so a program that reads
  it would verify or fail depending on its file name. Every way found to read it is
  rejected: field access in core, and in a crate with `unsafe` code transmutes, pointer
  casts, `expose_provenance` and coercions to `dyn` of memory that holds a `TypeId`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1276/1276, Z3 4.13.3 1276/1276. The `--goto-functions-only` output of the 1257 older
  fixtures equalled master's before the `unsafe` rejection was added. Unit tests: 985/985.
- Native oracle: 13/13 agree with Bitwuzla's counterexamples and 13/13 with Z3's. Kani
  0.69.0: 11/12 agree (it is not given `box_dyn_any_leak_fail`); on `type_id_pass` its
  compiler panics (`not yet implemented`) at the `static` `Option<TypeId>`, and without
  that static it reports SUCCESSFUL.
- Mutation: master rejects every fixture that needs a `TypeId`; one hash for every type
  changes 10 of the first 15 fixtures; without the field check the `order` and `hash`
  ones fail; without `box_downcast` the 6 that downcast a box do; without the cast check
  `unsupported_type_id_{pointer_cast,transmute,dyn_cast}` do.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `64ba348`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB:

| Outcome (per harness) | master `6ce00a736` | this PR |
|---|---|---|
| verdict matches Kani | 285 (35.5%) | 288 (35.9%) |
| verdict differs | 10 (1.2%) | 10 (1.2%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 71 (8.8%) | 68 (8.5%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

  New matches: `AssociatedTypes/type_of`, `DynTrait/any_cast_int` and
  `FunctionCall/type_check`; no other harness changes outcome.
- Limitations: in a crate with `unsafe` code, `*p` of a raw `p` to a `TypeId`, a
  `static mut` `TypeId` and a `Vec` of them are rejected too (rustc's alignment check
  and alloc cast the pointer). `downcast` of `Box<dyn Error + Send>` is rejected
  (alloc transmutes the box), and so is a `Box<dyn Any>` coerced to `dyn Any` again.
- Next run: `array::from_fn` and `<[T; N]>::map`, which stop at the constant
  `MaybeUninit::uninit()` in core's `try_from_fn`; of 161 one-line probes of core and std
  constructs, 119 verify on master and these two are the most basic that do not. By Kani
  harnesses: thread-locals 2 (`ThreadLocalRef`), `extern` functions 8 (need a model of an
  unknown body).

## Function captures in closure constants increment (esbmc#13465)

`max_by_key` passes core's `compare` to `max_by`, whose closure captures it: a constant with one zero-sized field,
which the driver rejected unless the field was a closure. Driver-only: no irep2 extension, no FFI change, no C++ change.

- Fixtures (new, 6): those in the matrix row.
- Rust fixtures: the driver writes the same MIR file as master for all of the 2065 on master, and the C++ is unchanged, so their verdicts are master's. The
  6 new ones pass under Bitwuzla 0.9.0 and Z3 4.8.12. Built with LLVM 18.1.3.
- Native oracle: 6/6 agree, `max_by_key_order_pass` with `--max-runs 20000`; a native loop over all 65536 inputs
  of that one passes too. Kani 0.69.0 (`unwind(5)`): 6/6.
- Mutation: master rejects the 6.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped; rustc rejects 434, the frontend 43): no harness's
  lowering changes.

## Object alignment increment

`rust_type_infot` carries rustc's alignment. `object_type` in `rust_mir.cpp` sets it
as the `alignment` attribute of a symbol when it exceeds the natural one,
`align_allocation` assumes it of what `malloc` and `realloc` return, and the new op
`dangling` selects an empty static by the runtime `Alignment`. No irep2 and no
shared-code change.

- Fixtures: 9 new. `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`:
  Bitwuzla 0.9.0 1336/1336, Z3 4.13.3 1336/1336.
- GOTO (`--goto-functions-only`): `Box::new` of a type of alignment 64 is followed by
  `ASSUME 64 <= 16 || ((unsigned long int)b.0.pointer.pointer & 64 - 1) == 0`;
  `Vec::new` assigns `_2._inner_repr_trick.discriminant == 536870912 ? (unsigned char
  *)(&rust::dangling::536870912) : ...`, one static for each power of two up to 2^29.
- Native oracle: 9/9 agree. Kani 0.69.0: 7/9. It reports SUCCESSFUL for
  `repr_align_object_fail` and `repr_align_heap_fail`, where the native address is not
  a multiple of twice the alignment. An assertion that is false at the end of each
  `_pass` fixture still fails, so the assumptions are satisfiable.
- Mutation, both solvers: with master's frontend the four `_pass` fixtures fail. Each
  alignment (object, box, allocator, dangling) dropped fails a `_pass` fixture, and
  doubled for an object, an allocation or a dangling pointer fails a `_fail` one; one
  static for all dangling pointers fails `dangling_align_shared_fail`.
  `repr_align_zst_append_fail` pins the length only.
- Unit tests: 985/985. Coverage: unmeasured.

## Array `each_ref` and `each_mut` increment

`<[T; N]>::each_ref` and `each_mut` stopped at core's transmute of `[*const T; N]` to
`[&T; N]`. Both types are an `array_type2t` of the same `pointer_type2t`, so the driver
lowers it as a copy, in library bodies only. No irep2 extension, no C++ change. Taken
because the `array::from_fn` increment named it next; #12949 holds the larger group
(slice tails).

- Fixtures (new, 10): `array_each_ref_{pass,fail,drop_pass,drop_fail,elements_pass}`,
  `array_each_mut_{pass,fail,overflow_fail}`,
  `unsupported_transmute_pointer_array{,_closure}`.
- GOTO (`array_each_ref_fail`, `each_ref`): `DECL unsigned char *[2] buf;
  _6=&(*self)[_7]; ASSERT _9 < 2 // index out of bounds; buf[_9]=_6`, then `_0=buf`.
- Rust fixtures after merging master `bbd45d933`, `testing_tool.py --timeout 120`, `CORE`
  and `THOROUGH`: Bitwuzla 0.9.0 1346/1346, Z3 4.13.3 1346/1346. Unit tests: 985/985.
- Native oracle: 8/8 agree with Bitwuzla's counterexamples and 8/8 with Z3's; three of
  the four `_pass` fixtures were run on every input, the other on 10007. Kani 0.69.0:
  8/8 agree.
- Mutation: master rejects the 8 verdict fixtures; every reference taken to element 0
  changes 6; the transmute accepted in the crate changes both `unsupported_` ones.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB, two at a time per driver. No harness changes outcome:
  none calls these functions.

| Outcome (per harness) | master `ed7b98fee` | this PR |
|---|---|---|
| verdict matches Kani | 290 (36.1%) | 290 (36.1%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 68 (8.5%) | 68 (8.5%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The unsoundness of closures within an outer `unsafe` block is fixed in the next
  section.
- Next run: `Box::new` as a function value (`map(Box::new)`) and
  `thread_local!`, two of the 31 rejections among 99 one-line probes of core and std
  constructs (67 verify on master).

## Niche tag increment

Enums whose tag is a niche of one payload were given a tag of their own, so they were
larger than in Rust: indexing a `Vec<Option<&T>>` failed with a false `array bounds
violated`, and raw pointer casts of them were rejected. Taken because a wrong verdict
outranks a missing feature, and Ch23 and Ch24 ask for a generic `T`. No irep2 and no
shared-code change; `rust_type_infot` grows by three members.

- Fixtures (new, 17): `layout_niche_{vec,variants,bits,pointer,wide,box,nested,align}_{pass,fail}`
  and `layout_niche_end_fail`. `unsupported_layout_niche_{cast,cast_method,byte_add}` now
  use `Option<bool>`, whose layout is still not Rust's; two of the programs they held are
  covered by `layout_niche_end_fail` and `layout_niche_pointer_pass`.
- GOTO (`layout_niche_variants_pass`, `enum E { Low, Data(char, u8), High }`): `DECL tag-E
  { tag-E::Low { } Low; tag-E::Data { unsigned int 0; unsigned char 1; unsigned char [3]
  anon_pad#2; } Data; tag-E::High { } High; } e`, 8 bytes; `e={ .Low={}, .Data={
  .0=1114112, .1=0 }, .High={} }`; `_2=e->Data.0 == 1114114 ? 2 : e->Data.0 == 1114112 ?
  0 : 1`.
- A variant whose only fields are zero-sized (`Err(AllocError)`) now has an empty payload;
  it spanned the whole enum before.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1363/1363, Z3 4.13.3 1363/1363, after merging master `37ad04cec`.
- Native oracle: 16/17 agree with Bitwuzla's and with Z3's counterexamples. The other is
  `layout_niche_end_fail`, an out-of-bounds read without a native symptom. Kani 0.69.0:
  16/17 agree, and it reports `pointer outside object bounds` for that one.
- Mutation, both solvers: master fails 9 of the 17; the others fail if the tag is never
  read, if every variant gets the first tag, if all nested tags are equal, or if the
  discriminant is always the niche's (`layout_niche_align_fail`).
- Unit tests: 985/985. Coverage: unmeasured.
- Limitations: `Option<bool>` and the other types under Notes in the matrix. Casts of niche
  enums were rejected before, so two gaps that `Option<u8>` and `char` already have now
  reach them, and undefined behaviour verifies: a raw read of the payload bytes that
  `None` leaves uninitialised gives zero (#12850), and an invalid niche value written
  through a raw pointer (`0x110000` in an `Option<char>`) reads as `Some`. `Vec::insert`,
  `remove` and `swap_remove` of such an element are rejected as before (they accept only
  integers and zero-sized elements).
- Next: those three methods for elements that are not integers, which 24 of the 88 crates
  of `scripts/vrs/niche_element_harnesses.py` need.
## `thread_local!` increment

A `thread_local!` is a `const` `LocalKey` holding a `fn` pointer to a closure that returns
the address of a `#[thread_local]` static. The frontend now lowers that static as a global,
`fn` pointer constants to closures, and enums in the initializer of a mutable static
(`static mut X: Option<u8>` was rejected). No irep2 extension, no C++ change. Taken because
#13073 named it next; #12949 holds the larger group (slice tails).

It also fixes two wrong verdicts. Statics of one name in different blocks shared one
global, so `static_same_name_fail` verified on master; a static is now named by its full
definition path. Two `extern` declarations of one symbol were two globals, so
`extern_static_redeclared_fail` verified; they are now named by the symbol.

- Fixtures (new, 27): `{pass,fail}` of `thread_local_{cell,const,refcell,lazy,scopes}`,
  `static_same_name`, `static_mut_enum`, `extern_static_redeclared` and
  `closure_fn_pointer_const`; `thread_local_{address,generic,types}_pass`,
  `thread_local_init_overflow_fail`, `static_same_name_ref_pass`,
  `unsupported_thread_local_drop{,_const}`,
  `unsupported_extern_static_{defined,two_types}`.
- GOTO (`thread_local_cell_fail`): `main` starts with
  `ASSIGN main::COUNT::{constant#0}::{closure#1}::__RUST_STD_INTERNAL_VAL=const#26`, and
  that closure has `_4=&main::COUNT::{constant#0}::{closure#1}::__RUST_STD_INTERNAL_VAL`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1373/1373, Z3 4.8.12 1373/1373. Unit tests: 985/985. Built with LLVM 18.
- Native oracle: 23/23 agree with Bitwuzla's counterexamples, and the 10 `_fail` ones with
  Z3's; 11 of the 13 `_pass` fixtures were run on every input, the others on 10021 and
  10010. Kani: 23/23 agree. The oracle now defines an `extern` static once per symbol.
- Mutation: master's driver fails all 27. Fixtures that fail of the 23 written before the
  `extern` change: initializer read from the mutable allocation 11, immutable thread-locals
  not registered 2, a fresh object per borrow 14, closure constants rejected 18, no check
  for drop glue 2 (still rejected, with another message), statics named by `def_path_str`
  5; the last fails the four `extern` ones too.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB, two at a time per driver. The two new matches, also under
  Z3, are `ThreadLocalRef`; no other harness changes outcome.

| Outcome (per harness) | master `0abf82d5a` | this PR |
|---|---|---|
| verdict matches Kani | 290 (36.1%) | 292 (36.4%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 68 (8.5%) | 66 (8.2%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 66 rejections by first diagnostic: calls 23, local types 18, `extern` functions 8,
  transmutes in the crate 4, expressions 3, unsafe calls 3, unsize coercions 4, `fn` pointer
  comparisons 2, constants 1.
- Limitations: thread-locals of types with drop glue (`RefCell<Vec<_>>`, `String`), and
  `ptr::eq` of pointers to different objects, which still fails the same-object claim.
- Next run: `Box::new` as a function value (`map(Box::new)`).

## Structs with a slice or `str` tail increment

`&S<[T]>` was lowered only for one level and only for the coercion of a reference
(core's array iterator), as one pointer per sized field, which loses the object's
address. It now has the representation of a `dyn` tail, the address and one metadata
word, so `Box`, `Rc`, `Arc`, nesting, `size_of_val` and raw pointers work through the
code `dyn` tails use. No irep2 extension and no change outside `src/rust-frontend`.
Taken because the previous increment ranked it first and it opened 8 Kani harnesses.

A `&*p` or `&(*p).f` of a raw pointer to a slice, a `str` or such a struct now checks
that the whole pointee is valid and at most `isize::MAX` bytes. Before, `&*p` of a
`*const [u8]` longer than its object verified.

- Fixtures (new, 38; `unsupported_rc_slice` removed): `{pass,fail}` of
  `struct_slice_tail`, `struct_slice_tail_pattern`, `size_of_val_slice_tail`,
  `slice_newtype_coerce`, `rc_slice`, `arc_mutex_slice`, `box_rc_slice_tail_drop`,
  `unsafe_slice_tail_cast` and `unsafe_str_tail_cast`; `struct_slice_tail_oob_fail`,
  `unsafe_slice_tail_cast_{oob,empty_oob,padding_oob,misaligned,dangling,wrap}_fail`,
  `unsafe_slice_tail_borrow_{pass,oob_fail}`, `unsafe_slice_borrow_oob_fail`,
  `unsafe_slice_borrow_unit_{pass,fail}`;
  `unsupported_slice_tail_cast_{reordered,unaligned_head,zst_align}`,
  `unsupported_slice_tail_borrow_repr_align`,
  `unsupported_slice_tail_thin_cast_reordered`, `unsupported_struct_slice_constant`,
  `unsupported_refcell_slice`, `unsupported_rc_from_slice`.
- Rust fixtures after merging master `f20e04660`, `testing_tool.py --timeout 120`,
  `CORE` and `THOROUGH`: Bitwuzla 0.9.0 1345/1345, Z3 4.13.3 1345/1345. The run found
  `vec_unit_append_pass` failing, because the check of a borrow read a `()`; after the
  fix the `--goto-functions-only` output of the other 1342 is unchanged, and that one
  and the two `_unit_` fixtures were run again.
- Unit tests: 985/985, before that merge.
- Native oracle: 22/30 agree, with Bitwuzla's and with Z3's counterexamples. The other
  eight are the `_fail` fixtures whose defect is an invalid reference, which does not
  panic. Miri (same toolchain) reports undefined behaviour at the borrow for 8/8 of
  them, and none for the 11 passing fixtures, run on one input each.
- Kani 0.68.0: 18/30 agree. Of the other 12, six fail at the same line with another
  message (`unsafe_slice_borrow_oob`, and `_dangling`, `_empty_oob`, `_oob`,
  `_misaligned`, `_wrap` of the cast); Kani does not check `&(*p).body`, so
  `unsafe_slice_tail_borrow_oob_fail` verifies there; and it crashes on five:
  `size_of_val_slice_tail_*` and `_padding_oob` with "Components are not in valid order
  for struct" (kani#5027), `slice_newtype_coerce_*` with "Error in struct_expr".
- GOTO (`struct_slice_tail_fail`): `_14={ .data=(tag-Outer<[u32]>::sized *)_15, .len=3 }`,
  then in `store` `ASSERT !_4_overflow; o.data->id=_4`, and the tail of `inner` is
  `{ .data=(tag-Inner<[u32]>::sized *)((unsigned char *)o.data + 8), .len=o.len }`.
- Mutation, fixtures that change: the tail one byte late 14, the length one more 13,
  the element's alignment ignored 5, no rounding in `size_of_val` 4, no byte range check
  of a borrow 2, no range check of a slice borrow 2, no field check 1, no
  `isize::MAX` check 1, no offset check of a cast 2, no alignment check of a cast 2,
  zero-sized fields counted in it 1, no `repr(align)` check 1, slice newtypes not
  converted 2, constants not rejected 1.
- Coverage of the added C++ lines: 66/72; the other six are `invalid(...)` checks of
  malformed MIR.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `64ba348`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB, two at a time per driver:

| Outcome (per harness) | master `6ce00a736` | this PR |
|---|---|---|
| verdict matches Kani | 285 (35.5%) | 293 (36.5%) |
| verdict differs | 10 (1.2%) | 10 (1.2%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 71 (8.8%) | 63 (7.8%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

  After merging master `f20e04660`: 295 match (36.7%), 8 differ, 9 resource-limited, 63
  and 428 rejected; the two further matches, `Enum/trailing_padding`, come from #12946.
  New matches, also under Z3: `Projection/slice_slice_projection` (3),
  `SizeAndAlignOfDst/slice_tail_padding` (2),
  `UnsizedCoercion/assoc_type_tail_coercion` (2) and `Drop/drop_slice`; no other
  harness changes outcome. The 63 rejections by first diagnostic: calls 24, local types
  11, `extern` functions 8, expressions 6, constants 4, transmutes in the crate 4,
  unsafe calls 3, `fn` pointer comparisons 2, unsize coercions 1.
- After merging master `37ad04cec` (`repr(align)` objects, `each_ref`): fixtures 1386/1386
  under Bitwuzla and under Z3, unit tests 985/985, native oracle of this increment's
  fixtures 24/32 with the same eight unreported references, Kani 0.69.0 24/32 (it no
  longer crashes on the five above). Kani suite (checkout `13557d0`): 298 match (37.1%),
  8 differ, 9 resource-limited, 60 and 428 rejected.
  `slice_tail_repr_align_{pass,fail}` and `unsupported_slice_tail_repr_align_element` are
  new. Without the alignment of objects, the rounding in `size_of_val` and the check of
  the tail's offset, respectively, each changes outcome.
- Limitations: `Rc::from` and `Arc::from` of a slice, `str` or `Vec` (which
  `SliceDst/constant_index_dst_field` needs), `RefCell<[T]>::borrow` and `borrow_mut`,
  constants of type `&S<[T]>`, a borrow through a raw pointer to a `repr(align)` one,
  `as_ref` of a raw pointer to such a struct, and casts
  from a slice to a struct whose fields are not integers or integer arrays are rejected.
  A misaligned `&*p` of a `*const [T]` that is empty or has zero-sized elements is not
  reported. A tail that `repr(align)` moves from its natural offset (`Rc<[A]>` with
  `A` of alignment 64) is rejected, with the message `offset of an unsized tail`.
- Next run: `Rc::from` and `Arc::from` of a slice (alloc's `copy_from_slice` into a
  `RcInner<[T]>`), with `RefCell<[T]>`.
## Closures in `unsafe` code increment

`user_unsafe` decides which bodies get the checks of `unsafe` calls. It looked only inside
the body, so a closure within an outer `unsafe` block or an `unsafe fn` had none of them,
and neither had a library `unsafe fn` called through a `fn` pointer. No irep2 extension, no
C++ change. Taken because the previous increment left it as a known unsoundness.

- Fixtures (new, 16): `unsafe_closure_box_from_raw_{pass,fail}`,
  `unsafe_closure_from_raw_parts_{pass,fail}`, `unsafe_closure_nested_cstr_{pass,fail}`,
  `unsafe_closure_unsafe_fn_fail`, `unsafe_closure_outside_pass`,
  `unsafe_fn_pointer_local_{pass,fail}`, `unsafe_fn_pointer_trait_impl_pass`,
  `unsupported_unsafe_closure_{call,transmute}`,
  `unsupported_unsafe_fn_pointer_{box_from_raw,const,utf8}`. Two older closure rejections
  now stop at the `unsafe` checks, so their expected diagnostic names those.
- GOTO (`unsafe_closure_box_from_raw_fail`, `main::{closure#0}`), absent on master:
  `ASSERT is_dynamic[POINTER_OBJECT(_2)] && VALID_OBJECT(_2) && DYNAMIC_SIZE(_2) == 4 &&
  POINTER_OFFSET(_2) == 0`, before `FUNCTION_CALL: _0=Box::<u32>::from_raw(_2)`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla
  0.9.0 1362/1362, Z3 4.13.3 1362/1362. Unit tests: 985/985.
- Native oracle: 7/11 agree with Bitwuzla's counterexamples and 7/11 with Z3's; Kani
  0.69.0: 7/11. The other four are the `_fail` fixtures whose undefined behaviour does not
  panic. Miri reports three of them (`box_from_raw`, `from_raw_parts`, `unsafe_fn`) and
  accepts their valid counterparts. Kani fails the same three, inside the library.
  `nested_cstr_fail` breaks the documented contract of `from_bytes_with_nul_unchecked`,
  which neither Miri nor Kani checks.
- Mutation: with master's driver 11 of the 18 new or changed fixtures fail; without the
  enclosing blocks 7 do, without the enclosing function 8, with every closure
  taken as `unsafe` 1 (`outside_pass`), without the pointer check 3, and with it applied to
  the crate's functions too 3.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318
  dropped), Bitwuzla, 30 s, 3 GB, two at a time per driver. No harness changes outcome.

| Outcome (per harness) | master `3557f221f` | this PR |
|---|---|---|
| verdict matches Kani | 290 (36.1%) | 290 (36.1%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 68 (8.5%) | 68 (8.5%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: a `fn` pointer to a library `unsafe fn` whose own body checks its condition
  (`Vec::set_len`) is rejected too, where master verified it; in a constant the diagnostic
  is `unsupported Rust constant`.
- Next run: `Box::new` as a function value (`map(Box::new)`) and `thread_local!`.

## Float `exp`, logarithm and `powf` increment

`exp`, `exp2`, `ln`, `log2`, `log10` and `powf` were rejected at core's intrinsics. They are
variants 3 to 8 of `rust_opt::float_enclosure` (see the matrix rows). Taken because it was the
largest group of harnesses the frontend rejected (11 of 58) and extends an existing lowering. No
irep2 extension and no shared code.

- Fixtures (new, 11): `float_exp_pass`, `float_exp_range_fail`, `float_exp_overflow_fail`,
  `float_exp2_underflow_fail`, `float_log_pass`, `float_log2_range_fail`,
  `float_log_subnormal_fail`, `float_log_negative_fail`, `float_powf_pass`,
  `float_powf_one_fail`, `float_powf_negative_fail`. `unsupported_float_exp` became
  `unsupported_float_tan`.
- Bounds: `oracle/float_bounds.rs` evaluates the same formulas natively and compares them with
  glibc 2.39 on all 2^32 `f32` (the five unary functions), 10^8 random `f64` and the boundary
  values: every result is inside its interval. It was not run on musl or macOS.
- GOTO (`float_log2_range_fail`, `f64::log2`, `--goto-functions-only`): `ASSIGN tmp$1=isnan(self)
  || self < 0.000000 ? +NAN : self == 0.000000 ? -INFINITY : isinf(self) ? self : 0.000000`,
  otherwise `NONDET(double)`, then `ASSUME isnan(self) || self < 0.000000 || ... ||
  IEEE_MUL((double)(...), 1.525879e-5) <= _0 && _0 <= IEEE_MUL((double)(...), 1.525879e-5) &&
  (1.000000 < self ? 0.000000 <= _0 : _0 <= 0.000000)`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1457/1457, Z3 4.8.12 1457/1457. Unit tests: 985/985. Built with LLVM 18.
- Native oracle: 11/11 agree with Bitwuzla's counterexamples and 11/11 with Z3's.
- Kani 0.69.0: 7/11. The other four are CBMC's approximations of libm, which the native runs
  contradict: it fails `0.0f32.exp() == 1.0`, `x.is_nan() == x.exp().is_nan()`, `ln(e)` within
  0.03 of 1 and `powf >= 0` for a positive base, and it proves `x.log2() >= -1023.5` for a
  subnormal `x` (`float_log_subnormal_fail`; natively the result is below -1026).
- Mutation: 12 mutants of the lowering, each changes the outcome of at least one new fixture
  (no pivot, finite overflow, no underflow, negative zero, wrong base of `exp`, unguarded
  conversion of a large argument, subnormals as normal numbers, wrong base of `log2`, no NaN
  for a negative logarithm, `powf` of a negative base, `powf` direction, `powf` of a NaN).
- Coverage (gcov, Bitwuzla, this increment's fixtures): 162 of 163 added C++ lines; the other
  rejects a malformed FFI statement.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. The 11 new matches are `Intrinsics/Math/Arith/{exp,exp2,log,log2,log10}`
  (2 each) and `powf32`, also under Z3; no other harness changes outcome.

| Outcome (per harness) | master `30e2a57fb` | this PR |
|---|---|---|
| verdict matches Kani | 300 (37.4%) | 311 (38.7%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 58 (7.2%) | 47 (5.9%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 47 rejections by first diagnostic: calls 13, local types 11 (7 of them unions with padded
  struct fields), `extern` functions 8, expressions 4, transmutes in the crate 4, unsafe calls
  3, `fn` pointer comparisons 2, unsize coercions 1, constants 1.
- Limitations: monotonicity, inverse identities (`x.exp().ln()`) and any magnitude of `powf`
  are not provable; std's `cmath` functions are rejected.
- Next run: unions with struct fields (`Uninit/fixme_union_copy_padding`, 7 harnesses).

## Allocation alignment increment (esbmc#13034)

`GlobalAlloc::dealloc` and `realloc` require "the same layout that was used to
allocate that block of memory", and `Box::from_raw` an allocation with the layout of
`T`. Only the size was compared. The frontend now records the alignment of each
allocation (`alloc`, `alloc_zeroed`, `realloc`, `Box::new`) in `__ESBMC_alloc_align`
and asserts it. The drop of a box, which frees with the layout of its type, asserts both
the size and the alignment: a box whose pointer is overwritten through a raw
pointer to the box passes no other check. No irep2 and no shared-code change.

- Fixtures (new, 10): `unsafe_dealloc_align_{pass,fail,nondet_fail}`,
  `unsafe_realloc_align_fail`, `unsafe_box_dealloc_align_fail`,
  `unsafe_box_from_raw_align_fail`, `unsafe_rc_from_raw_align_fail`,
  `unsafe_box_drop_{layout_pass,align_fail,size_fail}`. Master reports the
  eight `_fail` ones SUCCESSFUL under both solvers.
- GOTO (`unsafe_dealloc_align_fail`, `--goto-functions-only`): in `alloc`, `ASSIGN
  alloc_align[POINTER_OBJECT(_0)]=_5._inner_repr_trick.discriminant`; in `dealloc`,
  `ASSERT alloc_align[POINTER_OBJECT(ptr.pointer)] == _8._inner_repr_trick.discriminant`
  before `FREE(ptr.pointer)`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1467/1467, Z3 4.13.3 1467/1467 (after merging master `497fc7b50`).
- Miri (`nightly-2026-05-01`) agrees with 10/10, on every feasible input: `incorrect
  layout on deallocation` for the eight, none for the `_pass` ones. The native oracle
  agrees with the two `_pass` fixtures (exhaustive); the other eight have no native symptom,
  since glibc's `free` takes no alignment. Kani 0.69.0 reports SUCCESSFUL for all that differ in
  the alignment only: its
  allocator model does not compare the alignment.
- Mutation, both solvers: without the assertion in `dealloc` and `realloc` four fixtures
  change; without the one in `Box::from_raw`, or in `Rc::from_raw`, that function's
  fixture; without the ones at the drop of a box, `unsafe_box_drop_{align,size}_fail`;
  without the record in `realloc`, or in `Box::new`,
  `unsafe_dealloc_align_pass`.
- Unit tests: 985/985. Coverage: unmeasured.

## `String::insert` and `remove` increment

Driver-only: `core_integer_copy` also accepts the copies inside alloc's `String::insert`,
`insert_str`, `remove` and `remove_matches`, and `-Zallow-features` lists
`string_remove_matches`. No C++ and no irep2 change.

- Fixtures (new, 10): `string_insert_{pass,shift_fail,boundary_fail}`,
  `string_insert_str_{pass,shift_fail}`, `string_remove_{pass,shift_fail,end_fail}`,
  `string_remove_matches_{pass,shift_fail}`.
- GOTO (`string_insert_str_pass`, in `insert_str`): `memmove((void *)dst, (void *)src,
  count * 1)`, then `ASSERT !(SAME-OBJECT(src, dst)) || ...` for `copy_nonoverlapping`, then
  `memcpy((void *)dst, (void *)src, count * 1)`.
- Mutation: with master's driver all 10 are rejected. Dropping the `memmove` fails the 8
  that read a shifted byte, the `_shift_fail` ones by reading SUCCESSFUL; the two panics,
  `boundary` and `end`, do not depend on it.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs: Bitwuzla 0.9.0 1399/1400, Z3
  4.13.3 1399/1400. `memrchr_rfind_pass` exceeded the cap and reads SUCCESSFUL in 115 s
  with 2 jobs under each; its GOTO program is the same with master's driver.
  After merging master `568dc22801`: 1456/1456 under each. Unit tests, before the merge:
  985/985.
- Native oracle: 10/10 agree with Bitwuzla, the 6 `_fail` ones also with Z3's
  counterexamples. Kani 0.69.0: 8/10 agree; for `boundary` and `end` it fails the same
  panic but reports a line in std.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Not run: the Kani suite (`oracle/adapt_kani.py`).
- Limitations: `drain`, `retain`, `replace_range`, `split_off`, `into_boxed_str` and
  `from_utf16*` stay rejected.

## `&str` pattern increment (esbmc#13466)

No irep2 extension, no FFI change, no C++ change and no shared code. `BodyBuilder` gains `aggregate`, a value of an
ADT with its fields given by name.

- Fixtures (new, 9): those in the matrix row.
- GOTO (`github_13466_pass`), in `StrSearcher::new`: `IF _4 == 0 THEN GOTO 1`; `ASSIGN _7=_4 - 1`;
  `ASSIGN _8={ .crit_pos=_7, .crit_pos_back=1, .period=1, .byteset=0xFFFFFFFFFFFFFFFF, .position=0, .end=_3,
  .memory=0xFFFFFFFFFFFFFFFF, .memory_back=0xFFFFFFFFFFFFFFFF }`.
- Rust fixtures: the driver writes the same MIR file as master for all of the 2065 on master, and the C++ is unchanged, so their verdicts are master's. The
  9 new ones pass under Bitwuzla 0.9.0 and Z3 4.8.12. Built with LLVM 18.1.3.
- For each of the 917 pairs of a text of at most 5 letters and a pattern of at most 3 over `{a, b}` (the pattern at
  most one letter longer), ESBMC under Bitwuzla verifies the results of `find`, `rfind` and `matches().count()` that
  the program has natively.
- Native oracle: 8/8 agree with each solver's counterexamples. Miri (nightly-2026-05-01, one input each): 8/8. Kani 0.69.0
  (`unwind(16)`): 6/6; `str_contains_char_*` did not finish in 110 s.
- Mutation (Bitwuzla): master fails all but `unsupported_str_find_string`, which stops in the same call.
  `crit_pos` 0, `crit_pos_back` 2 or `is_match_bw` false fail `str_find_str_pass`; a period of 2 fails
  `github_13466_pass` and `str_split_str_pass`. With the union layout, `find` on two literals does not end.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped; rustc rejects 434, the frontend 43): no harness's
  lowering changes.

## Copies of elements that are not integers (esbmc#13054)

Driver-only: `core_copy` (was `core_integer_copy`) admits any sized element in the
bodies of `ptr::swap`, `Vec::insert`, `remove` and `swap_remove`. No C++, no irep2
and no driver-flag change. Integer elements keep their one `memmove` or `memcpy`.

- Fixtures (new, 14): `slice_swap_{tuple_pass,tuple_fail,box_pass,oob_fail}`,
  `vec_remove_struct_{pass,shift_fail}`, `vec_remove_tuple_oob_fail`,
  `vec_insert_option_{pass,shift_fail}`, `vec_swap_remove_enum_{pass,fail}`,
  `vec_shift_box_pass`, `vec_shift_drop_{pass,fail}`. They replace
  `unsupported_vec_remove_{tuple,box}`.
- GOTO (`vec_remove_struct_pass`, in `try_remove`): `IF SAME-OBJECT(src, dst) &&
  POINTER_OFFSET(dst) > POINTER_OFFSET(src) THEN GOTO` the backward loop; in each loop
  `ASSIGN dst[i]=src[i]` on `P { b, a, anon_pad }`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1479/1479, Z3 4.13.3 1479/1479. Unit tests: 985/985.
- Mutation, both solvers: master's driver rejects all 14. Without the copies made by
  calls to `ptr::copy` and `ptr::copy_nonoverlapping` 12 change verdict; without the
  `CopyNonOverlapping` statement of `ptr::swap`, `slice_swap_{tuple,box}_pass`. The two `_oob_fail` ones
  pin index panics, which no copy reaches.
- Native oracle: 14/14 under each solver. Kani 0.69.0: 12/14; for the two `_oob_fail` it
  fails the same panic but reports a line in std.
- Coverage: no C++ line is added; the driver's is unmeasured.

## Copies that start inside an element increment (esbmc#13242)

The copy loop reads `*(src + i)`, a struct at an offset symex does not fold, which it accepts only at the start of
an element. A range that starts elsewhere is now copied as bytes. C++ only (`copy_checked`): no irep2 extension, no FFI
change, no driver change and no shared code.

- Fixtures (new, 11): those in the matrix row.
- GOTO (`github_13242_pass`): `IF (unsigned long int)(POINTER_OFFSET(_10)) % 4 != 0 || (unsigned long
  int)(POINTER_OFFSET(_11)) % 4 != 0 THEN GOTO 3`; at 3, the reads of the first and last byte and `FUNCTION_CALL:
  memcpy((void *)((unsigned char *)_11), (void *)((unsigned char *)_10), 1 * 4)`.
- Rust fixtures: `--goto-functions-only` prints the same program as master for 1802 of the 2065 on master. The other
  263 pass under Bitwuzla 0.9.0 and Z3 4.8.12, and so do the 11 new ones. Built with LLVM 18.1.3.
- Before, `count * size_of::<T>()` could wrap, so a copy of `1 << 62` integers checked and copied nothing, a false
  proof on master too (`copy_integers_overflow_fail`).
- Native oracle: 6/8 of the first ones agree with each solver's counterexamples. `copy_inside_element_overlap_fail` and `_oob_fail` panic
  in std's check for overlap, the latter because the two arrays are adjacent on the stack. Miri (nightly-2026-05-01,
  one input each): 11/11. Kani 0.69.0 (`unwind(5)`): 8/8 of the first ones.
- Mutation: master fails `github_13242_*`, `copy_inside_element_target_*` and `_overlap_pass`. `_oob_fail`,
  `_overlap_fail` and `_field_pass` pass on master too: they pin that a report is kept, and an aligned copy in a
  larger object.
- Coverage: unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped; rustc rejects 434, the frontend 43): the program of 14
  changes; 13 verdicts match Kani's, and the other differs on master too.

## `repr(packed)` increment

A packed struct was lowered with C padding and natural alignment, so an assertion that its
address is a multiple of 4 verified (esbmc#13033), and a `Vec` of three elements reported a
false `array bounds violated`. Taken because a wrong verdict outranks a missing feature. No
irep2 extension and no shared-code change.

- Fixtures (new, 11): `github_13033_{pass,fail}`, `packed_layout_{pass,fail}`,
  `packed_field_pointer_{pass,fail}`, `packed_vec_{pass,fail}`, `packed_size_fail`,
  `unsupported_packed_{two,unit}`. `unsupported_size_of_val_packed_dyn` is now rejected at
  the packed `dyn` type instead of at `size_of_val`.
- GOTO (`packed_layout_fail`): `DECL tag-P p`, with `P` `{ unsigned char a; unsigned int b;
  }`; master has `unsigned char [3] anon_pad#1` between them.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1468/1468, Z3 4.8.12 1467/1468. The other, `float_log_pass`, passed the 120 s limit under
  load; alone it verifies in 97 s, and in 103 s on master. Unit tests: 985/985. LLVM 18.
- Native oracle: 8/9 agree with Bitwuzla's and with Z3's counterexamples; `packed_size_fail`
  reads out of bounds, which does not panic. Miri (`-Zmiri-symbolic-alignment-check`): 9/9.
- Kani 0.69.0: 6/9. It reports SUCCESSFUL for `github_13033_fail` and
  `packed_field_pointer_fail`, where the native address is misaligned, and `pointer outside
  object bounds` for `packed_size_fail`.
- Mutation: master fails 10 of the 11. Without the `packed` flag
  `github_13033_fail`, `packed_field_pointer_fail` and `packed_vec_{pass,fail}` fail; without
  the rejection the three `unsupported_` ones do.
- Coverage: unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | master `db912cec8` | this PR |
## Or-pattern binding increment

`goto_convertt` ends the lifetime of a declared local at the end of its block, and on a jump
declares the locals whose declaration the jump skips. A Rust body is one flat list of MIR
blocks, so in a crate with `unsafe`, where `StorageLive` is a declaration, a jump over the
block of another arm declared the binding of an or-pattern again and gave it an arbitrary
value. The declaration is now marked `#unscoped`. No irep2 extension. The change to
`src/goto-programs` is one helper that both converters call; no other frontend sets the mark.
Taken because a wrong verdict on valid code outranks a missing feature.

It also fixes a wrong SUCCESSFUL. The `break`s of several iterations reach one `StorageDead`,
where `symex_dead` ended only the last instance of the local, so a pointer to an earlier one
stayed valid (`storage_loop_break_dangling_fail` verifies on master). A marked `code_dead2t` now
ends all of them: a path has at most one live. C is not affected, since its `code_dead2t`
stands on each jump.

- Fixtures (new, 10): `github_13151_{pass,fail}`, `or_pattern_{guard,ref,array}_pass`,
  `or_pattern_{dangling,loop_dangling}_fail`, `storage_loop_{dangling,break_dangling}_fail`,
  `storage_loop_break_pass`. Unit test: `an unscoped declaration has no scope-exit dead` in
  `native_delegated_code.test.cpp`.
- GOTO (the issue's `get`): `IF _2 == 0 THEN GOTO 1; IF _2 == 1 THEN GOTO 2; GOTO 4; 1: DECL x;
  x=NONDET; x=e.payload.A.0; GOTO 3; 2: DECL x; x=NONDET; x=e.payload.B.0; 3: _0=x; DEAD x`.
  On master a second `DECL x; x=NONDET` stands before `GOTO 3`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1467/1467, Z3 4.13.3 1467/1467; 1477/1477 under both after merging master `f390898b8`. Unit
  tests: 986/986. `regression/esbmc`, before that merge: 4366/4381; the
  other 15 ask for Boolector, which was not built. Built with LLVM 18.
- Native oracle: 6/10 agree with Bitwuzla's and with Z3's counterexamples, the five `_pass`
  fixtures on every input. The other four read a dangling pointer, which has no defined native
  symptom; Miri reports it for 4/4. Kani 0.69.0: 6/10 agree, and it fails the other four at the
  same line with another message.
- Mutation, both solvers: master fails seven of the ten. Without the mark in
  `convert_native_rec` four change, without it in `convert_decl` `or_pattern_array_pass`,
  without `StorageDead` the four dangling ones, without the change to `symex_dead` the two
  `break` ones, and with every local of the frame ended `or_pattern_ref_pass` and
  `storage_loop_break_pass`.
- Coverage: unmeasured. The unit test runs both outcomes of the helper through both converters.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | master `cf1615b27` | this PR |
## Validity of values read increment

Reading a `bool`, `char`, enum or `NonZero` from bytes that are no value of its type is
undefined behaviour and read SUCCESSFUL (esbmc#13115). Taken before the padded unions the previous
increment named because it is a false SUCCESSFUL, and those unions would add seven more: their
harnesses fail only on uninitialised padding, which ESBMC does not track. No irep2 extension and
no shared code. The FFI type table gains `validity`, the range of each field that is a rustc
pattern type.

- Fixtures (new, 28): `github_13115_{pass,fail}`, 14 `validity_*_fail` and 12 `validity_*_pass`.
- GOTO (`validity_payload_fail`, `--goto-functions-only`), absent on master:
  `ASSERT (unsigned char)_9->discriminant == 0 && *((unsigned char *)(&_9->payload.Flag.0)) <= 1
  || (unsigned char)_9->discriminant == 1 // read of an invalid value`, before `ASSIGN item=*_9`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1485/1485 (`memrchr_rfind_pass`, which has no `unsafe`, timed out once under load and passed
  alone), Z3 4.13.3 1485/1485. Unit tests: 985/985. Built with LLVM 18.
- Miri (pinned toolchain), one input per fixture, for a `_fail` one an invalid value: 28/28 agree.
- Native oracle: 14/28 agree. The other 14 are the `_fail` fixtures whose undefined behaviour does
  not panic; the fifteenth, `validity_payload_bits_fail`, is replayed under both solvers.
- Kani 0.69.0 with `-Z valid-value-checks`: 20/28. It does not support the check for `Option<char>`
  and enums with several payloads (7), and does not make it for `read_volatile` (1).
- Mutation: master fails every `_fail` fixture. 7 mutants of the lowering each change the outcome
  of at least one fixture (no niche tag check, `MaybeUninit` checked as its value, no `#bytes`, no
  pattern range, no payload condition, nested arrays sharing an index, index bound off by one).
- Coverage (gcov, Bitwuzla, this increment's fixtures): 129 of 132 added C++ lines; two of the
  others reject malformed input. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | master `17ca0094a` | this PR |
|---|---|---|
| verdict matches Kani | 311 (38.7%) | 311 (38.7%) |
| verdict differs | 8 (1.0%) | 8 (1.0%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 47 (5.9%) | 47 (5.9%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: `packed(N)` that lowers an alignment to N > 1, unsized packed structs and
  those with a `()` are rejected. A heap object was still taken to be aligned to 16 (fixed for esbmc#14659).
- Next run: `bool` stored as a byte.
- Unions with padded structs, named next by the previous increment, were not taken: Kani's 7
  harnesses expect the read of a padding byte to be reported as uninitialised, which ESBMC does
  not check, so accepting them would replace a rejection with a wrong SUCCESSFUL.
- Of 180 one-line probes of core and std constructs, 129 verify on master, two fail wrongly
  (`!ptr::eq(&a, &b)` and `!Rc::ptr_eq(&a, &b)` of different objects, see Open limitations) and
  the others are rejected or run out of memory.
- Next run: `ptr::eq` of pointers to different live objects; then `String::clone`, `sort`, and
  unions with `f32` and `f64` fields.
- Limitation: a 7 copied through a `MaybeUninit<bool>` and read back as a `u8` is a 1, as on
  master, so an assertion that it is not 7 verifies.
- Next run: `bool` stored as a byte in memory, which removes that limitation and the ones in the
  matrix row; tracking of initialised memory (esbmc#12850) before padded unions.

## Pointer equality across objects increment

`==` and `!=` of raw pointers into two different objects always failed the same-object
assertion, so `!ptr::eq(&a, &b)` was a false failure. They are now decided where the two
addresses differ in any layout (see the matrix row); the assertion still fails where Rust leaves
the result open. No irep2 extension and no shared code. Taken because the previous increment
named it: a false failure on a common idiom.

- Fixtures (new, 23): `ptr_eq_{objects,heap,search}_{pass,fail}`,
  `ptr_eq_{frames,result_slot,vec}_pass`, `ptr_eq_vec_empty_fail`, and 13 `_fail` ones that pin
  the assertion where the result is open: `ptr_eq_{constant,ended_scope,returned_frame,loop_local,
  freed_box,boxed_unit,zero_sized,unit_field,one_past_end,moved_local,moved_field,
  moved_capture}_fail` and `ptr_order_objects_fail`.
- GOTO (`ptr_eq_ended_scope_fail`): `ASSIGN rust_extent[POINTER_OBJECT(&x)]=4`, `DEAD x`, then
  `ASSERT SAME-OBJECT(_9, _10) || 1 && (_9 == 0 || _10 == 0) || 1 && VALID_OBJECT(_9) &&
  (unsigned long int)(POINTER_OFFSET(_9)) < rust_extent[POINTER_OBJECT(_9)] && ...` and the same
  for `_10`. In a program without such a comparison only the condition of that assertion changes.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `THOROUGH`: Bitwuzla 0.9.0
  1561/1561, Z3 4.13.3 1561/1561. Unit tests: 986/986. Built with LLVM 18.
- Native oracle: 10/23 agree with Bitwuzla's and with Z3's counterexamples. The other 13 are the
  open ones. In seven the addresses are equal natively and the fixture's own `!=` assertion
  panics (`boxed_unit`, `constant`, `freed_box`, `loop_local`, `one_past_end`, `returned_frame`,
  `zero_sized`); in the other six this toolchain keeps them apart.
- Kani 0.69.0: 10/23 agree. Of the 13, it fails the fixture's own assertion in four
  (`boxed_unit`, `constant`, `loop_local`, `ptr_order_objects`) and reports SUCCESSFUL for nine,
  four of which panic natively (`freed_box`, `one_past_end`, `returned_frame`, `zero_sized`).
- Mutation, same outcome under both solvers: 11 mutants, each changes at least one fixture (no
  liveness 4, no offset check 2, no storage statements without `unsafe` 2, size of a box ignored
  3, no extent of an allocation 2, `<` treated as `==` 1, layout ignored 1, zero-sized objects
  distinct 1, constants distinct 1, moved locals keep their storage 3, comparisons in core not
  recognised 6). Master fails nine of the 23; the others pin what must not be proved.
- Coverage (gcov, Bitwuzla, this increment's fixtures): 53 of 54 added C++ lines; the other is
  the new array's entry in the table of globals, which gcov marks as unexecuted along with the
  entries around it. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. New matches, also under Z3: `Static/static_value` (2). No other harness
  changes outcome.

| Outcome (per harness) | master `a86c1254c` | this PR |
|---|---|---|
| verdict matches Kani | 311 (38.7%) | 313 (39.0%) |
| verdict differs | 8 (1.0%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 47 (5.9%) | 47 (5.9%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 47 rejections by first diagnostic: calls 13, local types 11, `extern` functions 8,
  transmutes in the crate 4, expressions 4, unsafe calls 3, `fn` pointer comparisons 2, unsize
  coercions 1, constants 1.
- Limitations: `Rc::ptr_eq` of `Rc<()>` is rejected at a cast; objects whose type holds a `()`,
  thread-locals and `extern` statics always fail the assertion; `addr()` comparisons are not
  checked.
- Next run: `String::clone` and `sort`, then unions with `f32` and `f64` fields.

## `String::clone` increment

Named next by the previous increment, and what `StdLink/overlapping_traits` stopped at.
`String::clone` and `clone_from` are neither generic nor inline, so rustc exports no MIR for them.
The driver builds the body (`string_clone_body`) and lowers it like any other, so calls, function
pointers and generic callers share it. No irep2 extension, no C++ change, no shared code.

- Fixtures (new, 22): `string_clone_*` (15), `vec_clone_from_*` (2), `to_owned_*` (4),
  `unsupported_str_clone_into`. `unsupported_string_clone` is removed: it now verifies.
- GOTO (`string_clone_fail`), in `<String as Clone>::clone`: `ASSIGN _2=&_1->vec`,
  `FUNCTION_CALL: _0.vec=<Vec<u8> as Clone>::clone(_2)`, `RETURN: _0`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1587/1587, Z3 4.13.3 1587/1587,
  after merging #13218. Unit tests, before that merge: 986/986. Built with LLVM 18.
- Native oracle: 21/21 agree, with Bitwuzla's and with Z3's counterexamples.
- Kani 0.69.0: 19/21 agree. `string_clone_pass` ran out of time (120 s), and
  `string_clone_leak_fail` is not given to Kani, which has no leak check.
- Mutation: master fails all 21 verdict fixtures. A `clone` that copies the struct, sharing the
  buffer, fails 12 fixtures; a `clone_from` that does nothing fails both `string_clone_from_*`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. New match: `StdLink/overlapping_traits`. No other harness changes outcome.

| Outcome (per harness) | master `cbda3a9a5` | this PR |
|---|---|---|
| verdict matches Kani | 313 (39.0%) | 314 (39.1%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 47 (5.9%) | 46 (5.7%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: those in the matrix row; `Rc::make_mut` and `Vec::clone_from` of zero-sized or
  boxed elements stay rejected.
- Next run: `sort` and `sort_unstable` (the latter stops only at `panic_on_ord_violation`), then
  unions with `f32` and `f64` fields.

## Union float field increment

Named next by the two previous increments. `union_fields` now admits `f32` and `f64`, whose
layout `union_type2t` already reproduces. No irep2 extension and no shared code.

`convertert::store` writes every float that may land in a union. Under Z3 `fp.to_ieee_bv` gives all
NaNs one bit pattern, so with the driver change alone `a.wide == b.wide` verified for
`f32::NAN` and `0.0 / 0.0`, whose bits differ natively on x86. The solver layer keeps the bits a
float was cast from, so the stored value is a cast of a fresh integer constrained to a NaN pattern.

The elements of a float array written through a pointer (`array::from_mut(&mut u.f)`) are stored
again one by one, since an array does not keep the bits. What `store` does not see is rejected
(see the matrix row).

- Fixtures (new, 22): `union_float_{pass,fail}`, `union_double_{pass,fail}`,
  `union_float_ref_{pass,fail}`, `union_float_struct_pass`, `union_nan_{pass,fail}`,
  `union_nan_{write,ref,pair,pair_ref,array_ref,loop,swap,copy}_fail`,
  `unsupported_union_float_{array,cast,view,unaligned,swap}`. Renamed: `unsupported_unsafe_union`
  is now `union_subnormal_pass`, since it verifies, and `unsupported_union_float` is
  `unsupported_union_bool`.
- GOTO (`union_nan_write_fail`, `b.float = zero / zero`): `DECL unsigned int nan`,
  `ASSUME (nan & 2147483647) > 2139095040`,
  `ASSIGN b.float=(float)(isnan(IEEE_DIV(_6, _7)) ? nan : (unsigned int)(IEEE_DIV(_6, _7)))`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1615/1615, Z3 4.13.3 1615/1615.
  Unit tests: 987/987. Built with LLVM 18.
- Native oracle: 18/18 agree, with Bitwuzla's and with Z3's counterexamples. The NaN bits ESBMC
  draws after the inputs are skipped, as the draws of an enclosure are.
- Kani 0.69.0: 18/18 agree.
- Mutation: master fails the 18 fixtures with a verdict and four of the five rejections. Without
  the fresh bits six fail under Z3, and none under Bitwuzla, which leaves a NaN's bits free.
  Leaving them out of the construction, the assignment, the array elements, the copy or the swap
  alone fails at least one each under Z3. Without the
  NaN pattern `union_nan_pass` fails under both.
- Coverage (gcov, Bitwuzla, the `union_*` fixtures): 36 of 36 added C++ lines. The driver's is
  unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none has a union with a float field.

| Outcome (per harness) | master `404313c4e` | this PR |
|---|---|---|
| verdict matches Kani | 314 (39.1%) | 314 (39.1%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 46 (5.7%) | 46 (5.7%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 46 rejections by first diagnostic: calls 12, local types 11 (7 of them unions with padded
  structs), `extern` functions 8, transmutes in the crate 4, expressions 4, unsafe calls 3, `fn`
  pointer comparisons 2, constants 1, unsize coercions 1.
- Limitations: those in the matrix row.
- Next run: the bits of a NaN read through a raw pointer to an integer (a wrong SUCCESSFUL, see
  Open limitations), then casts of `fn` items to `*const ()` (`CodegenMisc/main`,
  `Intrinsics/Transmute/ptr_to_fn_ptr`).
## Slice sorting increment

Named next by the previous increment, and what `Vectors/sort_by_key` stopped at. alloc's `sort`,
`sort_by`, `sort_by_key` and `stable_sort` are admitted, and core's sorts run from their own MIR.
No irep2 extension, no C++ change, no shared code.

- Fixtures (new, 27): `slice_sort_*` (21), `vec_sort_*` (4), `unsupported_sort_long_tuple`,
  `unsupported_sort_by_cached_key`.
- GOTO (`slice_sort_by_key_pass`), in `insert_tail::<(u8, u16), _>`, for each copy:
  `FUNCTION_CALL: copy_nonoverlapping::precondition_check(_29, _30, 4, 2, 1)`, the `ASSERT` that the
  ranges do not overlap, then the loop over `ASSIGN dst[i]=src[i]`.
- GOTO (`slice_sort_runs_fail`), for `sqrt_approx(n)`: `n | 1`, `64 - ctlz`, `>> 1`, `1 << s`,
  `n >> s`, `+`, `>> 1`, on `unsigned long int` and `unsigned int`. The same formula in Rust equals
  core's for every `n` below 20000000 and 10^8 random ones. `slice_sort_runs_fail` pins the number
  of comparisons (4161) for 4097 elements, which depends on it.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1620/1620, Z3 4.13.3 1620/1620. Unit tests:
  987/987. Built with LLVM 18.
- Native oracle: 25/25 agree, with Bitwuzla's counterexamples. A panic inside a library function
  without `#[track_caller]` is now compared by the innermost frame of the backtrace in the fixture,
  since ESBMC reports the crate's line (`slice_sort_total_order_fail`).
- Kani 0.69.0: 22/25 agree. `slice_sort_by_nan_fail` and `slice_sort_total_order_fail` fail the same
  check, but Kani names core's line, and for the second replaces the message;
  `slice_sort_runs_fail` ran out of time (120 s).
- Mutation: master fails 26 of the 27 (`unsupported_sort_by_cached_key` is rejected there too).
  Sorts that do nothing fail 17. Without the `driftsort_main` check `unsupported_sort_long_tuple`
  fails. A `sqrt_approx` twice too large leaves `slice_sort_runs_fail` without its verdict.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. New match, also under Z3: `Vectors/sort_by_key`. No other harness changes
  outcome.

| Outcome (per harness) | master `404313c4e` | this PR |
|---|---|---|
| verdict matches Kani | 314 (39.1%) | 315 (39.2%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 46 (5.7%) | 45 (5.6%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: those in the matrix row; sorting floats by `total_cmp` can fail on a NaN, whose bits
  ESBMC leaves open.
- Next run: unions with `f32` and `f64` fields, then `PartialOrd` and `Ord` of `Box<T>`.

## Functions as raw pointers increment

What `CodegenMisc/main` and `Intrinsics/Transmute/ptr_to_fn_ptr` stopped at, and named next by the
open union PR (#13248) after an item that depends on that PR. No irep2 extension and no shared
code. The FFI gains `fn_to_pointer` and `pointer_to_fn`, and `function_address` its type index.

The casts themselves are typecasts. Most of the change keeps ESBMC's own function addresses, which
are fixed and distinct, out of verdicts. rustc `-O` does give two functions with one body one
address (`fn_raw_pointer_distinct_fail`), and Miri gives two casts of one function different ones.

- Fixtures (new, 23): `fn_raw_pointer_*` (7), `transmute_fn_pointer_*` (6),
  `unsupported_fn_raw_pointer_const`, `unsupported_transmute_fn_pointer_{usize,signature}`,
  `unsupported_fn_pointer_retyped{,_cast,_pointer}`, `unsupported_fn_address_{read,write,exposed,dyn}`.
- GOTO (`fn_raw_pointer_distinct_fail`): `ASSIGN _3=(void (*)())(&rust::a)`,
  `ASSIGN _2=(unsigned char *)_3`, `ASSIGN tmp$1=1 + (NONDET(unsigned long int) >> 1)`.
  (`transmute_fn_pointer_null_fail`): `ASSERT 0 || _6 == (unsigned char *)((void (*)())(&rust::a))
  // transmute to a fn pointer of no function of its type`, then `ASSIGN f=(void (*)())_6`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1616/1616, Z3 4.13.3 1616/1616; after
  merging #13224 and #13248, 1672/1672 with both. Unit tests: 988/988. Built with LLVM 18.
- Native oracle: 6/13 agree, with Bitwuzla's and with Z3's counterexamples. The other seven are
  `_fail` fixtures of undefined or open behaviour that a debug build runs through. Miri (pinned
  toolchain) fails six: `same` and `compare` (the fixture's assertion), `read`, `null`, `data` and
  `signature` (undefined behaviour). The seventh, `distinct`, panics natively with `-O`.
- Kani 0.69.0: 6/13 agree. Of the others it fails `read`, `data` and `signature` too, with
  another message, and reports SUCCESSFUL for `same`, `compare`, `distinct` and `null`.
- Mutation: master rejects the 13 fixtures with a verdict, and reads SUCCESSFUL for five of the
  ten rejections. 11 mutants each fail at least one fixture (ESBMC's own address, a possibly null
  one, a non-null one at any offset, comparison allowed, signature ignored, no assertion on the
  transmute, and five of the rejections).
- Coverage (gcov, Bitwuzla, this increment's fixtures): 52 of 54 added C++ lines; the others are a
  closing brace and the rejection of malformed input. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. New matches: `CodegenMisc/main`, `Intrinsics/Transmute/ptr_to_fn_ptr`. No
  other harness changes outcome. After merging #13224 and #13248, 317 match and the frontend rejects 43.

| Outcome (per harness) | master `9f6942ad1` | this PR |
|---|---|---|
| verdict matches Kani | 314 (39.1%) | 316 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 46 (5.7%) | 44 (5.5%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: those in the two matrix rows. Found, not changed: for a data pointer `p`,
  `!p.wrapping_sub(p as usize).is_null()` reads SUCCESSFUL, though the result is null.
- Next run: that null check, then the bits of a NaN read through a raw pointer to an integer once
  #13248 is merged.

## Wrapping offsets to address 0 increment

Named next by the previous increment: `!p.wrapping_sub(p as usize).is_null()` read SUCCESSFUL, and so
did any assertion after it. Taken because a wrong SUCCESSFUL outranks a missing feature. No irep2
extension and no shared code. `rust_opt::offset` gains variant 2, an offset made by core's sorts.

- Fixtures (new, 10): `ptr_wrapping_null_{pass,fail,reach_fail,branch_fail,fn_fail,copy_fail,rc_fail}`
  and `ptr_wrapping_null_zst_{pass,fail,swap_fail}`.
- GOTO (`ptr_wrapping_null_fail`), in `is_null`: `ASSIGN _3=(unsigned long int)((unsigned char *)_2 -
  POINTER_OFFSET(_2)) + (unsigned long int)(POINTER_OFFSET(_2))`, on master `(unsigned long int)_2`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1727/1727, Z3 4.13.3 1727/1727. Unit
  tests: 989/989. Built with LLVM 18.
- Native oracle: 8/10 agree, with Bitwuzla's and with Z3's counterexamples. `rc_fail` is undefined
  behaviour, a segmentation fault natively. `zst_swap_fail` is undefined behaviour that the native run,
  Kani and Miri all accept, as for `unsafe_zst_swap_null_fail` below. Miri: 9/10.
- Kani 0.69.0: 1/7 agrees, `zst_fail` (`fn_fail`, `copy_fail` and `rc_fail` not run). It fails `p.wrapping_sub(p.addr()).addr() == 0`, which
  holds natively and under Miri.
- Mutation: master fails the six `_fail` fixtures. With a plain cast in the alignment check of a
  copy or in the check of an `Rc` pointer, `copy_fail` or `rc_fail` fails. An address without the offset fails
  `ptr_wrapping_null_pass`, among others. Replacing the pointer by null, tried first, fails
  `ptr_wrapping_pass`. With a plain cast in the alignment check of a zero-sized access `zst_fail`
  fails, and with a structural comparison to null in `ptr::swap` `zst_swap_fail`. Without variant 2 three `slice_sort_*_fail` fixtures exceed 120 s.
- Coverage: unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `13557d0`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | before | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 43 rejections by first diagnostic: calls 11, local types 11 (7 of them unions with padded
  structs), `extern` functions 8, transmutes in the crate 4, unsafe calls 3, expressions 2, `fn`
  pointer comparisons 2, constants 1, unsize coercions 1.
- Next run: the bits of a NaN read through a raw pointer to an integer, SUCCESSFUL under Z3 and FAILED
  under Bitwuzla; then `PartialOrd` and `Ord` of `Box<T>`.

## Zero-sized accesses increment (esbmc#13280, esbmc#13281)

A false proof (misaligned) and a false alarm (null) with one cause: a zero-sized access was lowered
as a dereference, except for types that hold a `()`. No irep2 extension and no shared code. The FFI
gains `aligned`; `non_null` takes a variant for `ptr::swap`.

- Fixtures (new, 13): `unsafe_zst_*` (12), `unsafe_unit_swap_pass`. Master gives 9 the wrong
  verdict.
- GOTO (`unsafe_zst_nonnull_read_align_fail`), in `NonNull::<[u32; 0]>::read`:
  `ASSERT _2 != 0`, `ASSERT ((unsigned long int)_2 & 3) == 0`, `ASSIGN _0=const#3`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla
  1700/1700, Z3 4.13.3 1699/1700. The other, `memrchr_rfind_pass`, exceeded 120 s in the suite, and
  when run by hand on this build and on master; it passed when the tool ran it alone. Unit tests:
  988/988. Built with LLVM 18.
- Mutation: no alignment assertion fails 7 fixtures, none for `NonNull` 2, no null assertion for
  `swap` 1, only the first `swap` pointer checked 2.
- Miri (nightly-2026-05-01) accepts the 3 `_pass` fixtures and reports undefined behaviour in 9 of
  the 10 `_fail` ones; it accepts `unsafe_zst_swap_null_fail`, as do Kani and the native run. That
  verdict rests on core's documentation and on rustc's deny-by-default `invalid_null_arguments`.
- Native oracle and Kani 0.69.0 agree on the 3 `_pass` fixtures. The misaligned `swap`s panic in
  core and fail in Kani, but at core's line. The native run faults on `unsafe_zst_sized_null_fail`
  and Kani fails it at core's line. They do not detect the other `_fail` fixtures, whose undefined
  behaviour neither panics nor is checked by Kani.
- Coverage: unmeasured.

## Float `min` and `max` increment

Taken ahead of the NaN bits item: `min` and `max` are stable, common, and were rejected although
`floatbv_type2t` comparisons express them. Existing irep2 only (`if2t`, `isnan2t`, `lessthan2t`,
`equality2t`, `sideeffect2t` nondet); no shared code.

- Fixtures (new, 10): `float_min_max_{pass,f64_pass,nan_pass,zero_pass}`, `float_min_fold_pass`,
  `float_{min,max}_fail`, `float_max_nan_fail`, `float_{min,max}_zero_fail`. Removed:
  `unsupported_float_min`, which now verifies.
- GOTO (`float_max_fail`, short-circuit temporaries renamed): `t3 = isnan(other)`, else
  `t2 = other < self`, else `t1 = self == other ? NONDET(_Bool) : 0`; `ASSIGN _0=t3 ? self : other`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 1696/1696, Z3 4.13.3 1696/1696.
  Unit tests: 988/988. Built with LLVM 22.1.6.
- Native oracle: 9/10 agree (Bitwuzla), 4/5 `_fail` ones with Z3's counterexamples. Kani 0.69.0:
  9/10 agree. Both disagreements are the oracle's: for `-0.0` and `0.0`, unoptimised x86 code
  returns the second operand and Kani's model the first. So the native run confirms
  `float_min_zero_fail` and Kani confirms `float_max_zero_fail`, which needs the first operand.
- Mutation: master rejects all 10. min and max swapped, no NaN test, the NaN test on the wrong
  operand, and always the first or always the second of two equal operands each fail at least one
  fixture. No fixture pins that two calls draw independently, since no oracle could confirm it.
- Coverage (gcov, Bitwuzla, this increment's fixtures): 6 of 6 added executable C++ lines. The
  driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none stops at a float `min` or `max`.

| Outcome (per harness) | master `acfbfff2b` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 43 rejections by first diagnostic: calls 11, local types 11 (7 of them unions with padded
  structs), `extern` functions 8, transmutes in the crate 4, unsafe calls 3, `fn` pointer
  comparisons 2, expressions 2, constants 1, unsize coercions 1.
- Next run: the bits of a NaN read through a raw pointer to an integer (a wrong SUCCESSFUL, see
  Open limitations), then `Vec::split_off` and `append` (alloc's `append_elements`).

## Writes to immutable bindings increment (esbmc#13276)

A false proof: nothing told symex that a binding without `mut` is immutable. No irep2 extension; the
FFI's `read_only` now also applies to a local. One line of shared code: `dereferencet::is_read_only`
accepts an object whose type has `#immutable_binding`. A C `const` local does not get the attribute,
since C++ constructors write such an object through `this`.

- Fixtures (new, 15): `github_13276_*`, `immutable_binding_*` (13; master proves the 7 `_fail` ones),
  and `github_13373_fail`, `github_13374_fail` as `KNOWNBUG`.
- Claim (`github_13276_fail`), absent on master: `FAILED [rust::main.assertion.2] line 4 dereference
  failure: write access to const object 'x'`. Symex makes it, so the goto program is unchanged.
- `CORE` Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 1730/1730, Z3 1730/1730. Unit
  tests: 989/989. Built with LLVM 18.
- Miri (nightly-2026-05-01, 6 seeded inputs per fixture) agrees on all 15. The native oracle and Kani
  0.69.0 agree on the 6 `_pass` ones. They have no check for these writes and do not confirm the
  `_fail` ones.
- Mutation, under both solvers: never setting `read_only` fails the 7 `_fail` fixtures; ignoring
  interior mutability fails `immutable_binding_cell_pass`, destructors `immutable_binding_drop_pass`,
  and `mut` `github_13276_pass` and `immutable_binding_moved_pass`.
- Coverage: unmeasured.
## NaN bits under Z3 increment

Named next by #13287 and #13300: a wrong SUCCESSFUL under `--z3`, where Bitwuzla reports FAILED.
No irep2 extension and no frontend change. `z3_convt::mk_from_fp_to_bv` is shared: the fault is
there, since the backend gave every NaN the same bits, and C programs had it too
(`regression/z3/nan_bits_open_fail`). The frontend sees a pointer, so it cannot tell which reads
are of a float.

- Fixtures (new, 9): `nan_bits_{f32,f64,merge,struct,heap,bytes}_fail`,
  `nan_bits_{pass,reads_pass,write_pass}`. C (new, 2): `regression/z3/nan_bits_open{,_fail}`.
- GOTO, unchanged by this PR (`nan_bits_f64_fail`): `ASSIGN nans={ +NAN, _6 }` on `double [2]`,
  then two reads through `unsigned long int *`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1696/1696, Z3 4.13.3 1696/1696.
  Unit tests: 1093/1094 with the Python frontend; the other, a Python type test, crashes in
  `type_handler::get_list_type` and contains no Z3 code. Built with LLVM 18.
- Under Z3: the 387 tests outside Python, `ir-ra`, `numpy` and Solidity that pin `--z3` pass, and
  632 of 633 in Python, `ir-ra` and `numpy`; `python-intensive/list5` crashes on master's
  `z3_conv.cpp` too. Of the float suites run with `--z3`, 230 of 235 pass, and of 703 C tests that
  mention a float or a union, 675. The other 5 and 28 also fail with master's `z3_conv.cpp`.
- Native oracle: 9/9 agree, with Bitwuzla's and with Z3's counterexamples. Kani 0.69.0: 8/9 agree;
  for `nan_bits_bytes_fail` it names its own `NaN on division` check first.
- Mutation, under Z3: master fails the six `_fail` fixtures. Without the constraint that the fresh
  bits are a NaN's, or with fresh bits for every float, `nan_bits_pass` fails.
- Coverage (gcov, Z3, the `nan_bits_*` fixtures): every added executable C++ line.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  30 s, 3 GB. No harness changes outcome under Z3. Bitwuzla does not run the changed code.

| Outcome (per harness) | Z3, master `acfbfff2b` | Z3, this PR | Bitwuzla, this PR |
|---|---|---|---|
| verdict matches Kani | 314 (39.1%) | 314 (39.1%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 12 (1.5%) | 12 (1.5%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) | 428 (53.3%) |

- Limitations: copies of a NaN and constant NaNs, see Open limitations.
- Next run: `Vec::split_off` and `append` (alloc's `append_elements`), then `PartialOrd` and `Ord`
  of `Box<T>`.
## `Vec::split_off` increment

Named next by the previous increment, together with `append`. `append` already verified on master,
for integers, structs, `Box`, `String` and elements with a `Drop`. `split_off` needed its bounds
panic, which has no exported MIR, and its copy admitted. No irep2 extension, no C++ change, no
shared code.

- Fixtures (new, 12): `vec_split_off_{pass,fail,oob_fail,drop_pass,drop_fail,separate_pass}`,
  `vec_split_off_{struct_fail,unit_pass,symbolic_pass,symbolic_fail}`,
  `string_split_off_{pass,boundary_fail}`.
- GOTO (`vec_split_off_fail`), in `Vec::<u8>::split_off`: `ASSIGN _3=count > _4`, `ASSERT 0` with
  the bounds message under it, `ASSIGN src=self + count`, the `ASSERT` that the ranges do not overlap,
  then `FUNCTION_CALL: memcpy((void *)dst, (void *)src, count * 1)`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1760/1760, Z3 4.13.3 1760/1760, and
  the two `KNOWNBUG` ones still fail as recorded. Unit tests: 989/989. Built with LLVM 18.
- Native oracle: 12/12 agree, and the 6 `_fail` ones also with Z3's counterexamples.
- Kani 0.69.0: 10/12 agree. `vec_split_off_oob_fail` and `string_split_off_boundary_fail` fail the
  same check, but Kani names the library's line, and for the first replaces the message.
- Mutation, under both solvers: master fails all 12. Without the copy 9 fail, without the bounds
  message all 12, with `<` for `<=` in it `vec_split_off_oob_fail`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none calls `split_off`.

| Outcome (per harness) | master `0dd950108` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- The 43 rejections by first diagnostic: calls 11, local types 11 (7 of them unions with padded
  structs), `extern` functions 8, transmutes in the crate 4, unsafe calls 3, `fn` pointer
  comparisons 2, expressions 2, unsize coercions 1, constants 1.
- Limitations: those in the matrix row. `v.sort()` followed by `v.dedup()` runs out of memory at 3 GB,
  also under `--incremental-bmc`.
- Next run: `PartialEq`, `PartialOrd` and `Ord` of `Box<T>`, then `Vec::drain`.

## Validity of locals read by name increment (esbmc#13323)

A false proof: the check of esbmc#13115 was made only for a read through a pointer or a reference.
No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 15): `github_13323_*`, `validity_local_*`. Master proves the 7 `_fail` ones.
- GOTO (`github_13323_fail`), absent on master: `ASSERT c <= 1114111 && (c < 55296 || c > 57343)
  // read of an invalid value`, before `ASSIGN d=c`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 1732/1732, Z3 1732/1732. Unit tests:
  989/989. Built with LLVM 18.
- Miri (nightly-2026-05-01), one input per fixture: 15/15 agree. Kani 0.69.0 with
  `-Z valid-value-checks` reports the same line for 6 of the 7 `_fail` fixtures; it does not support
  the check for `Result<char, String>`. The native oracle and Kani agree on the 8 `_pass` ones; the
  undefined behaviour of the `_fail` ones does not panic at the read.
- Mutation: keeping the layout condition for a read by name fails `validity_local_unit_fail` and
  `validity_local_payload_fail`.
- Coverage: unmeasured. No C++ line changes.

## `Box<T>` comparison increment

Named next by the previous increment. The impls were rejected as calls into alloc; the predicate
that admits `Box`'s iterator methods now also admits `PartialEq`, `PartialOrd` and `Ord`. No irep2
extension, no C++ change, no shared code.

- Fixtures (new, 23): `box_eq_{pass,fail,nan_fail,user_pass,user_panic_fail}`,
  `box_eq_{list,unsized,dyn,zst}_{pass,fail}`, `box_order_{pass,signed_fail,nan_fail}`,
  `box_order_{derive,nested,sort}_{pass,fail}`, `unsupported_box_hash`.
- GOTO (`box_eq_fail`), in `<Box<u8> as PartialEq>::ne`: `ASSIGN _7=self->0.pointer`,
  `ASSIGN _5=(unsigned char *)_7.pointer`, `ASSIGN _3=&(*_5)`, the same for `other` into `_4`, then
  `FUNCTION_CALL: _0=<impl PartialEq for u8>::ne(_3, _4)`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 1808/1808, Z3 1808/1808, and the two
  `KNOWNBUG` ones still fail as recorded. Unit tests: 990/990. Built with LLVM 18.
- Native oracle: 22/22 agree, and the 12 `_fail` ones also with Z3's counterexamples. All `_pass`
  ones ran exhaustively except `box_order_derive_pass` (boundary values and 10000 random).
  Kani 0.69.0: 22/22 agree.
- Mutation, under both solvers: master fails the 22 with a verdict. Of the first 19 fixtures, 13 fail
  without `PartialEq`, 8 without `PartialOrd`, and `box_order_pass` without `Ord`. Admitting `Hash`
  verifies `unsupported_box_hash`, so that fixture pins the rejection.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | master `60e38ea26` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: sorting 3 boxes of nondet values needs `--incremental-bmc`, as for integers.
  `Box<str>` cannot be built, so comparing it is untested.
- Next run: `Vec::drain`, then `Hash` of `Box<T>`.
## Immutable captured variables increment (esbmc#13373)

A false proof: the check of esbmc#13276 covered named bindings, and a captured variable is a field of
an unnamed local, the closure's environment. No irep2 extension, no FFI change, no C++ change and no
shared code.

- Fixtures (new, 10, and `github_13373_fail`, now `CORE`): `github_13373_pass`, `immutable_capture_*`.
  Two of them are `KNOWNBUG`.
- Program (`github_13373_fail`): the GOTO is unchanged, since symex makes the check.
  `ASSIGN *p=1` in the closure now fails `write access to const object `_4'`, the environment in
  `main`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1794/1794, Z3 4.13.3 1794/1794. Unit tests: 990/990.
  Built with LLVM 22.1.6.
- Miri (nightly-2026-05-01), 7 for each input: 11/11 agree with the expected verdict. Native oracle:
  the 4 `_pass` ones agree; the undefined behaviour of the `_fail` ones does not panic. Kani not run
  (0.69.0 has no check for these writes).
- Mutation, under both solvers: master's driver fails the 5 `CORE` `_fail` ones; without the test for
  mutable borrows `immutable_capture_swap_pass` fails; without the exception for captures by reference
  `immutable_capture_ref_fail` fails. Dropping the test that a captured variable is immutable fails
  none: it only spares writes through a `&raw const` of a `mut` variable, on which Miri and the
  documentation of `ptr::addr_of!` leave room.
- Coverage: unmeasured. No C++ line changes.

## Null and misaligned references increment (esbmc#13387)

A false proof: the validity check took every pointer as valid. No irep2 extension and no shared code.
The FFI's `validity` now also applies to a reference.

- Fixtures (new, 19): `github_13387_*`, `validity_reference_*`, `validity_non_null_*`,
  `validity_box_null_fail`, `validity_raw_pointer_pass`. Master proves the 11 `_fail` ones.
- GOTO (`github_13387_fail`), absent on master: `ASSERT (unsigned long int)(*src) >= 1 &&
  (unsigned long int)(*src) <= 0xFFFFFFFFFFFFFFFF && ((unsigned long int)(*src) & 3) == 0
  // read of an invalid value`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1863/1863, Z3 4.13.3 1863/1863,
  `KNOWNBUG` ones included. Unit tests: 991/991. Built with LLVM 18.
- Miri (nightly-2026-05-01), 6 seeds each, input 0 for `validity_non_null_fail`: 19/19 agree. Native
  oracle: the 8 `_pass` ones agree; the undefined behaviour of the `_fail` ones does not panic. Kani
  0.69.0 with `-Z valid-value-checks`: 15/19 agree. It has no alignment check
  (`validity_reference_misaligned_fail`, `_option_fail`, `_slice_misaligned_fail`) and does not
  support the type in `validity_reference_wide_pass`.
- Mutation, under both solvers: without the alignment the three fixtures above fail; with rustc's
  alignment instead of the lowered one `validity_reference_overaligned_pass`; without taking `data` of a
  wide pointer the 5 `slice`, `dyn` and `wide` ones; with raw pointers restricted too
  `validity_non_null_pass`; without the range of `NonNull`'s field the 3 `null` ones of `NonNull` and
  `Box`.
- Coverage: unmeasured.

## `Vec::drain` increment

Named next by the `Box<T>` comparison increment (#13392). `drain` itself verified on master; its iterator
and its drop were calls into alloc. No irep2 extension, no C++ change, no shared code.

- Fixtures (new, 25): `vec_drain_*` (19), `binary_heap_drain_{pass,fail}`,
  `unsupported_vec_drain_{unit,zst}`, `unsupported_string_drain`, `unsupported_vec_splice`.
  Removed: `unsupported_vec_drain`, which now verifies (`vec_drain_full_pass`).
- GOTO (`vec_drain_struct_fail`), in the guard's drop: `ASSERT ((unsigned long int)dst & 3) == 0`,
  `ASSIGN dst[const#35]=src[const#35]` in a loop from 0, and one from the end for the other direction.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1821/1821, Z3 4.13.3 1821/1821,
  counting the three `KNOWNBUG` ones, which still fail as recorded. `memrchr_rfind_pass` (both solvers),
  `binary_heap_concrete_pass`, `chars_count_nondet_fail` and `float_log_pass` (Z3) exceeded 120 s on
  a loaded machine and passed when run again without that load. Unit tests: 990/990. Built with LLVM 18.
- Native oracle: 19/21 agree with Bitwuzla's counterexamples. Kani 0.69.0: 18/20 agree; it has no
  leak check for `vec_drain_leak_fail`. `vec_drain_oob_fail` and `vec_drain_order_fail` fail the
  same check, but native and Kani name core's line, ESBMC the caller's.
- Mutation, under both solvers: master rejects 19 of the 25, and so does a driver without the copy
  admission. The other 6 pin the 4 rejections and a leaked `Drain`, which master verified. Lowering
  the copy as non-overlapping fails `vec_drain_overlap_{pass,fail}`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none calls `Vec::drain`.

| Outcome (per harness) | master `cbe8522c6` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: those in the matrix row.
- Next run: `String::drain`, whose drop needs a body as `String::clone` has, then `Hash` of `Box<T>`.

## `String::drain` increment

Named next by the `Vec::drain` increment (#13419). The iterator of `String::drain` is not generic, so
rustc exports no MIR for its `drop`, `size_hint` and `as_str`. The driver builds alloc's bodies with
`BodyBuilder`, extracted from the builder of `String::clone`. No irep2 extension, no C++ change, no
shared code.

- Fixtures (new, 21): `string_drain_*` (19), `unsupported_string_drain_as_ref`,
  `unsupported_string_replace_range`. Removed: `unsupported_string_drain`, which now verifies
  (`string_drain_drop_pass`).
- GOTO (`string_drain_fail`), in `<string::Drain as Drop>::drop`: `_5=_3 <= _4`, `IF _5 == 0 THEN
  GOTO 1`, `_7=Vec::<u8>::len(_6)`, `_8=_4 <= _7`, `IF _8 == 0 THEN GOTO 1`,
  `_11=Vec::<u8>::drain::<Range<usize>>(_10, _9)`, `drop_in_place::<vec::Drain<u8>>(&_11)`.
- Rust fixtures, `testing_tool.py --timeout 120`, after merging #13424: Bitwuzla 0.9.0 1883/1883, Z3
  1883/1883, counting the `KNOWNBUG` ones, which still fail as recorded. Unit tests, before that
  merge: 991/991. Built with LLVM 18.
- Native oracle: 19/19 agree, and the 10 `_fail` ones also with Z3's counterexamples; every `_pass`
  one ran exhaustively. Kani 0.69.0: 15/19 agree. `string_drain_boundary_fail` and
  `string_drain_oob_fail` fail the same check, but Kani names the library's line; it runs out of memory
  (15 GB) on `string_drain_push_{pass,fail}`.
- Mutation, under both solvers: master rejects 17 of the 21; the other 4 pin the 2 rejections and a
  leaked iterator, which master verified. A drop that does nothing, one that drains `end..end` and
  either bounds test with its operands swapped fail 12 each; one that leaks `Vec`'s `Drain` fails 11.
  No fixture takes the edge on which a bounds test is false: safe code cannot.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none calls `drain`.

| Outcome (per harness) | master `5a577a8e9` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: those in the matrix row.
- Next run: `Hash` of `Box<T>`, then `Vec::splice` and `String::replace_range`.

## Dangling references increment (esbmc#13430)

A false proof: the validity check of esbmc#13387 did not look at the pointee. No irep2 extension and no
shared code. The FFI's type entry gains rustc's size, and `validity` a kind for `MaybeDangling`.

- Fixtures (new, 20): `github_13430_*`, `dangling_reference_*`. Master proves 11 of the 12 `_fail` ones;
  `dangling_reference_manually_drop_fail` (null) already failed there.
- GOTO (`github_13430_fail`), added to the condition of the `ASSERT`:
  `&& ((unsigned char *)(*src))[0] <= 255 && ((unsigned char *)(*src))[3] <= 255
  // read of an invalid value`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1883/1883, Z3 4.8.12 1882/1883,
  `KNOWNBUG` ones included. `box_order_sort_pass` exceeds 120 s under Z3; it has no `unsafe` code, its
  GOTO is the same on master, and master proves it in 178 s. Built with LLVM 18.
- Miri (nightly-2026-05-01): 20/20 agree. Native oracle: the 8 `_pass` ones agree; the undefined
  behaviour of the `_fail` ones does not panic. Kani not run (0.69.0 checks a reference only for null).
- Mutation, under both solvers: without the read of the first byte `dangling_reference_before_start_fail`
  fails; of the last, `_past_end_fail`, or for a slice `_slice_fail` and `_slice_layout_fail`; with
  rustc's size as a slice's stride `_slice_layout_fail`; without the `isize::MAX` bound
  `_slice_length_fail`; without the exceptions for an empty slice, a zero-sized pointee and
  `MaybeDangling`, `_slice_empty_pass`, `_zero_sized_pass` and `_manually_drop_pass`.

## Immutable bindings with a destructor increment (esbmc#13374)

A false proof: esbmc#13276 skipped every type with a destructor, since drop glue takes `&mut` to the
binding. No irep2 extension; the FFI's `read_only` may now be the index of a marker local. Shared code:
`dereferencet::is_read_only` is no longer static and asks the new callback `is_immutable_now`, which
answers true for an object without `#immutable_while`. Only this frontend sets that attribute.

- Fixtures (new, 17, and `github_13374_fail`, now `CORE`): `github_13374_pass`, `immutable_drop_*`.
- Program (`github_13374_fail`): `DECL _Bool x_immutable` after `DECL x`, `ASSIGN *p=2`, then
  `DEAD x_immutable`, `FUNCTION_CALL: drop_in_place::<Count>(...)`, `DEAD x`. Symex reports
  `write access to const object` for the assignment.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1920/1920, Z3 4.13.3 1920/1920. Unit tests:
  994/994. `regression/esbmc`, Bitwuzla: every test passes or is skipped but the 15 that need Boolector,
  which was not built. Built with LLVM 18.1.3.
- Miri (nightly-2026-05-01), 6 seeded inputs each: 18/18 agree with the expected verdict. Native
  oracle: the 8 `_pass` ones agree; the undefined behaviour of the 10 `_fail` ones does not panic. Kani
  not run.
- Mutation, under both solvers: master's driver fails the 10 `_fail` ones; without the `DEAD` before drop
  glue 7 `_pass` ones fail; without a new marker at `StorageLive` `immutable_drop_loop_fail` fails; looking
  the marker up in the current frame fails 6 `_fail` ones. `immutable_drop_wipe_large_pass` fails if a
  `write_bytes` in drop glue falls back to memset's byte loop (4096 bytes: 2.8 s instead of 0.05 s).
- Coverage: unmeasured.

## `LinkedList` increment

Not from the Kani ranking: the 43 frontend rejections left there are spread over many constructs, and
`LinkedList` is a whole `std` type that was rejected at `new` or the first `push`. No irep2 extension,
no FFI change, no C++ change and no shared code.

- Fixtures (new, 28): `linked_list_*` (27), `unsupported_linked_list_debug`.
- GOTO (`linked_list_leak_fail`), in `push_back_mut`: `ASSIGN b.1=_5`,
  `ASSIGN b.0.pointer.pointer=MALLOC(Node<u8>)`, `ASSUME b.0.pointer.pointer != 0`,
  `ASSIGN *b.0.pointer.pointer=_4`.
- Rust fixtures, `testing_tool.py --timeout 120`, after merging #13440: Bitwuzla 1931/1931, Z3 4.13.3
  1931/1931, counting the `KNOWNBUG` ones, which still fail as recorded. Unit tests, before that merge:
  992/992. Built with LLVM 18.
- Native oracle: 26/27 agree, every `_pass` one exhaustively. `linked_list_freed_fail` is undefined
  behaviour that does not panic. Miri (nightly-2026-05-01), inputs 0, 1, 3 and 9: 27/27 agree. Kani
  0.69.0: 23/26 agree; it has no leak check for `linked_list_leak_fail`. `_empty_fail`,
  `_split_oob_fail` and `_freed_fail` fail the same check with another line or wording.
- Mutation, under both solvers: master rejects 27 of the 28; the other pins a rejection. Not freeing a
  node fails `_drop_pass`, `_freed_fail` and `_leak_pass`; not dropping its element `_drop_pass`,
  `_drop_fail` and `_leak_pass`. Dropping the store of the allocator fails none: `Global` is
  zero-sized and alloc never reads the field.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `2f2239a`, 803 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none uses `LinkedList`.

| Outcome (per harness) | master `c2b22196c` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.5%) | 317 (39.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.4%) | 43 (5.4%) |
| rejected by rustc | 428 (53.3%) | 428 (53.3%) |

- Limitations: those in the matrix row.
- Next run: `From<E>` for `Box<dyn Error>` (`?`), `Vec::into_boxed_slice`, `ManuallyDrop::drop`. Small
  programs using `BTreeMap`, `HashMap`, `OnceLock`, `[T]::concat`, `str::repeat`, `str::replace`,
  `String::retain`, `Cow`, `Arc::downgrade`, `format!` or threads are rejected too.

## `BTreeMap` and `BTreeSet` increment (esbmc#13469)

No irep2 extension and no shared code. FFI: `box_new` with `expected` 1 leaves the box uninitialised.

- Fixtures (new, 21): those in the matrix row.
- GOTO (`github_13469_pass`): `ASSIGN self.0.pointer.pointer=MALLOC(tag-std::mem::MaybeUninit<
  alloc::collections::btree::node::LeafNode<u8, u8>> {...})` for a leaf and the same of `InternalNode<u8, u8>` for an
  internal node, each followed by `ASSUME` that the pointer is not null.
- With nodes allocated as bytes, the first program of the issue needed `--incremental-bmc`, and one that inserts a
  second key ran out of 4 GB; `btree_map_split_pass`, with 12 keys, now takes 3 s.
- Rust fixtures: `--goto-functions-only` prints the same program as master for 2064 of the 2065 on master; the other passes under both solvers. The 21 new
  ones pass under Bitwuzla 0.9.0 and Z3 4.8.12. Built with LLVM 18.1.3.
- Native oracle: 18/19 agree; `btree_map_dangling_fail` is undefined behaviour that does not panic. Miri
  (nightly-2026-05-01, one input each): 19/19. Kani 0.69.0 (`unwind(13)`): 5/5 of those tried (`github_13469_*`,
  `btree_map_order_fail`, `btree_map_remove_fail`, `btree_set_insert_fail`).
- Mutation: master rejects every one, and only `unsupported_btree_set_union` with the message it pins.
  With a check of the layout on a node's free, `btree_map_enum_layout_pass` fails: rustc's size of these enums is not
  the frontend's.
- Coverage: unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped; rustc rejects 434, the frontend 43): no harness that
  master lowers changes, and one stops at a later construct.

## Dangling boxes increment (esbmc#13446)

A false proof: the validity check read a `Box` as the `NonNull` it holds, which may dangle. No irep2
extension and no shared code. The FFI's field validity gains a kind for the pointer of a `Box`.

- Fixtures (new, 16): `github_13446_*`, `dangling_box_*`. Master proves the 8 `_fail` ones.
- GOTO (`github_13446_fail`), in `<*const Box<u32>>::read`: `ASSERT src->0.pointer.pointer >= 1 && ...
  && (src->0.pointer.pointer & 3) == 0 && ((unsigned char *)src->0.pointer.pointer)[0] <= 255
  && ((unsigned char *)src->0.pointer.pointer)[3] <= 255 // read of an invalid value` (casts of the
  address to an integer left out).
- Rust fixtures, `testing_tool.py --timeout 120`: after merging #13452, Bitwuzla 0.9.0 1964/1964 and
  Z3 4.13.3 1964/1964, `KNOWNBUG` ones included. Under Z3 `box_order_sort_pass` passes only when run
  alone (109 s); it has no `unsafe` code and its GOTO is the same on master, which takes as long.
  Built with LLVM 18.
- Miri (nightly-2026-05-01, inputs 0 and 1): 16/16 agree. Native oracle and Kani 0.69.0: the 8 `_pass`
  ones agree; the undefined behaviour of the `_fail` ones does not panic, and Kani does not check it.
- Mutation, under both solvers: with the check on every `NonNull` `dangling_box_non_null_pass` fails;
  without the alignment `_misaligned_fail`, `_zero_sized_misaligned_fail` and `_manually_drop_fail`;
  without the read of the last byte `_past_end_fail`, or for a slice `_slice_fail`; without the
  exceptions for a `MaybeDangling` and a zero-sized pointee `_manually_drop_pass` and
  `_zero_sized_pass`. The read of the first byte is shared with references and pinned by
  `dangling_reference_before_start_fail`.
- Coverage: unmeasured.

## `From` for `Box<dyn Error>` increment

Named next by the `LinkedList` increment (#13450): `?` into a `Box<dyn Error>` was rejected. No irep2
extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 16): `box_error_from_*` (14), `unsupported_box_error_from_cow`,
  `unsupported_box_error_to_string`. Removed: `unsupported_box_dyn_error_from`, which now verifies
  (`box_error_from_question_pass`).
- GOTO (`box_error_from_str_fail`), `From<&str>`: `_2=<String as From<&str>>::from(_1)`,
  `_0=<Box<dyn Error> as From<String>>::from(_2)`; `From<String>`:
  `_2=<Box<dyn Error + Send + Sync> as From<String>>::from(_1)`,
  `ASSIGN _0.0.pointer.pointer={ .data=(void *)_2.0.pointer.pointer.data, .vtable=_2.0.pointer.pointer.vtable }`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1979/1979, Z3 4.13.3 1979/1979,
  `KNOWNBUG` ones included. `memrchr_rfind_pass` exceeded 120 s under both while other jobs ran and passed
  when run again. The driver was simplified after that run; the `--goto-functions-only` output of all 1979
  is unchanged by it. Unit tests: 994/994. Built with LLVM 22.
- Native oracle: 14/14 agree, and the 7 `_fail` ones also with Z3's counterexamples. Kani 0.69.0: 13/13
  agree, the `send_sync` ones with `unwind(3)`; it has no leak check for `box_error_from_leak_fail`.
- Mutation, under both solvers: master fails 15 of the 16; the other pins a rejection. Without
  `box_error_from` in `lowerable` all 14 `box_error_from_*` fail; without the built bodies the `str`, `string`,
  `free` and `leak` ones and `unsupported_box_error_to_string`; with a second `String::from` in the body
  for `&str`, `box_error_from_free_pass`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `c6112f7`, 807 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome: none converts into a `Box<dyn Error>`.
## `Clone` of tuples and closures increment (esbmc#13464)

Not from the Kani ranking: a reported rejection of derived `Clone` with a tuple field. No irep2 extension,
no FFI change, no C++ change and no shared code: `lowerable` accepts rustc's clone shim.

- Fixtures (new, 20): those in the matrix row. `unsupported_vec_macro_clone` used a tuple, which is now
  supported; it uses a `Box<[u8]>`.
- GOTO (`github_13464_fail`), in `<(u8, u8) as Clone>::clone`: `ASSIGN _2=&_1->0`,
  `FUNCTION_CALL: _0.0=<impl Clone for u8>::clone(_2)`, `ASSIGN _3=&_1->1`,
  `FUNCTION_CALL: _0.1=<impl Clone for u8>::clone(_3)`, `RETURN: _0`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1984/1984, Z3 4.8.12 1984/1984,
  `KNOWNBUG` ones included. Unit tests: 994/994. Built with LLVM 18.1.3.
- Native oracle: 18/19 agree; Kani 0.69.0: 17/18 (no leak check for `tuple_clone_leak_fail`). The other is
  `tuple_clone_invalid_fail`, undefined behaviour that does not panic and that Kani does not check. Miri
  (nightly-2026-05-01, one input each): 19/19 agree.
- Mutation, under both solvers: master rejects the 20. A bitwise copy in place of the shim fails 9 under
  Bitwuzla (10 under Z3), among them `_order_pass`, `_user_fail`, `_heap_*` and `_leak_*`; a shim that
  swaps two fields of one type fails 7, among them `github_13464_*` and `_order_*`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `c6112f7`, 807 harnesses, 318 dropped), Bitwuzla,
  30 s, 3 GB. No harness changes outcome.

## Zero-sized boxes increment (esbmc#13521)

A box of a zero-sized value was a `malloc` of one byte or none, and its drop a `free`, so dropping one made
from `NonNull::dangling()` was a false alarm. No irep2 extension, no FFI change, no C++ change and no shared
code.

- Fixtures (new, 15): those in the matrix row. `ptr_eq_boxed_unit_fail` now expects its assertion to fail, as it
  does natively; before, the comparison of two objects was reported.
- GOTO (`box_zero_sized_dyn_pass`), in `<Box<dyn Shape> as Drop>::drop`: `FUNCTION_CALL:
  size=size_of_val::<dyn Shape>(val)`, then `deallocate` under `size != 0`; `Box::new(Circle)` is
  `ASSIGN _7.0.pointer.pointer=1 == 536870912 ? ... : (tag-Circle *)(&rust::dangling::1)`.
- Rust fixtures: the driver writes the same MIR file as master for 1966 of the 2065 on master, and the C++ is unchanged, so their verdicts are master's. The other 99
  pass under Bitwuzla 0.9.0 and Z3 4.8.12, and so do the 15 new ones. Built with LLVM 18.1.3.
- Native oracle: 13/16 agree. The other three are undefined behaviour: `box_zero_sized_misaligned_fail` and
  `box_uninhabited_drop_fail` do not panic, `box_zero_sized_null_fail` panics in std. Miri
  (nightly-2026-05-01, one input each): 16/16. Kani 0.69.0 (`unwind(3)`): 8/10; it checks neither the null nor
  the misaligned box, and the leak fixtures are not given to it.
- Mutation (Bitwuzla): master fails `github_13521_*`, `box_zero_sized_address_*`, `_leak_pass` and
  `_misaligned_fail`. A `free` of every unsized box fails `box_slice_empty_drop_*` and `box_zero_sized_dyn_pass`; no
  `free` of any, the two `_pass` ones of these; without the alignment check `_misaligned_fail` fails, and with an
  alignment of 1 for the pointer `_leak_pass`. `box_zero_sized_null_fail`, `_dyn_fail` and `_dyn_leak_fail` pass on
  master too: they pin that a report is kept.
  With a check of the layout on the drop of an unsized box, `box_unsized_drop_layout_pass` fails: rustc's size of such
  an enum is not the frontend's. With an uninhabited type taken as zero-sized, `box_uninhabited_drop_fail` does.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped; rustc rejects 434, the frontend 43): the lowering of
  16 changes, and all 16 still match Kani's verdict.

## Zero-sized `()` increment (esbmc#12622)

`()` and fn items were lowered to a byte, so an object that holds one was larger than in Rust and a
raw read past its end was a false proof, which the driver avoided by rejecting raw pointer casts and
byte offsets on such types. They are now a `struct_type2t` without members. No irep2 extension.
Shared code: `value_sett::get_natural_alignment` returned 0 for an array of empty structs, by which
merging two offsets divided; C programs crashed too (`regression/esbmc/zero_sized_element_offset_*`).

- Fixtures (21 new or changed to a verdict): see the matrix row. `ptr_eq_unit_field_fail` is now
  `repr(C)`, which fixes where the `()` lies; in a tuple it takes rustc's offset, as any field does.
- GOTO (`github_12622_fail`): `DECL tag-(u8, ()) { unsigned char 0; tag-() { }1; } [4] a;`, before
  `{ unsigned char 0; unsigned char 1; } [4]`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 1979/1979, Z3 4.13.3 1979/1979.
  Unit tests: 994/994. Built with LLVM 22.
- Miri (nightly-2026-05-01, every input 3): 20/21 agree; it does not check the alignment of
  `write_bytes` for a zero-sized type, which the documentation requires and core asserts.
- Native oracle: 10/21 agree, every `_pass` one among them. 9 `_fail` ones are undefined behaviour
  that does not panic; the other two panic at the same check with another line or wording.
- Kani 0.69.0: the verdict of 20/21 agrees (10 name the same check). It takes one layout for
  `ptr_eq_unit_field_fail`, whose result Rust leaves open.
- Mutation, under both solvers: with `()` a byte and no guard, `github_12622_fail`,
  `unit_array_ptr_cast_fail`, `unit_field_end_read_fail` and `unit_field_heap_fail` read SUCCESSFUL.
  Without the change for fn items `fn_item_field_*` fail, without the one in `write_bytes`
  `write_bytes_zero_sized_pass`, and without the one in `value_set.h` `unit_array_byte_add_fail`.
- Coverage: unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `c6112f7`, 807 harnesses, 318 dropped),
  Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | master `bc108fd23` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.3%) | 317 (39.3%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.3%) | 43 (5.3%) |
| rejected by rustc | 432 (53.5%) | 432 (53.5%) |

- Limitations: those in the matrix row.
- Next run: `Clone` of tuples (esbmc#13464), then `Vec::into_boxed_slice` and `ManuallyDrop::drop`.
- Next run: `Iterator::max_by_key` (esbmc#13465), `Vec::into_boxed_slice` (also what
  `Box<[T]>::clone` needs), `str` search for a `&str` pattern (esbmc#13466).
- Limitations, also on master: addresses compared as `usize` differ between the end of one object
  and the start of the next, where natively they can be equal.
- Next run: iterators over elements without size.

## Bool stored as its byte increment (esbmc#13361)

A false proof: IREP2's `bool` keeps one bit, so an invalid byte written to a `bool` object was lost
before the check of esbmc#13115 could read it. No irep2 extension, no shared code and no
FFI change: `is_unsafe` (esbmc#12850) says whether the crate has `unsafe` code.

- Fixtures (new, 14): `github_13361_*`, `validity_bool_*`, `bool_byte_*`. Master proves the 4 `_fail`
  ones of the first two groups and `bool_byte_read_back_fail` and `bool_byte_maybe_uninit_fail`, and
  fails the `_pass` ones of the last two. `bool_byte_operations_*` guard the lowering and pass on master.
- GOTO (`github_13361_fail`): `DECL unsigned char b; ... ASSERT b <= 1 // read of an invalid value`.
  On master `DECL _Bool b;` and `ASSERT *((unsigned char *)(&b)) <= 1`, which always held.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0
  1978/1978 and Z3 1978/1978. Built with LLVM 22.1.6. After merging master `b1c87fd1f`: 2079/2079 under
  Bitwuzla 0.9.0 and Z3 4.8.12, built with LLVM 18.1.3.
- Miri (nightly-2026-05-01): 27/27 runs of the 14 fixtures agree. Kani 0.69.0 with
  `-Z valid-value-checks`: 14/14. Native oracle: 10/14; the undefined behaviour of the other 4 does
  not panic.
- Mutation, under both solvers: with `any_bool` an arbitrary byte, or `>` lowered as `>=`,
  `bool_byte_operations_pass` fails; without the check of a `bool` `github_13361_fail` and the
  `validity_bool_*_fail` ones fail.
- Coverage: unmeasured.
- Found on the way, also on master: a write to the `bool` niche of an `Option<bool>` (esbmc#13508) and
  a read of a discriminant whose niche tag is invalid (esbmc#13509) read SUCCESSFUL.

## Uninitialised stack memory increment (esbmc#13501)

A false proof: a local `MaybeUninit` was lowered to arbitrary bytes, and nothing recorded that they were
never written. It extends the tracked byte of esbmc#12850 to the stack. No irep2 extension, no FFI change,
no driver change and no shared code.

- Fixtures (new, 49): `github_13501_pass`, `uninit_stack_*`. `github_13501_fail` and
  `uninit_heap_copy_stack_fail` are no longer `KNOWNBUG`. `maybe_uninit_constant_read_fail` pinned the
  assertion after an uninitialised read; it now pins the read.
- GOTO (`github_13501_fail`), in `MaybeUninit::<u32>::uninit`, for an unassigned `offset` and `chosen`:
  `ASSIGN rust_uninit=rust_uninit || chosen && offset - POINTER_OFFSET(&_0) < 4`; in `main` after the call
  `ASSIGN rust_tracked_object=moved ? POINTER_OBJECT(&u) : rust_tracked_object`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 2114/2114, Z3 4.13.3 2114/2114, `KNOWNBUG`
  ones included. Built with LLVM 18.1.3. Unit tests:
  995/995.
- Miri (nightly-2026-05-01, 5 seeds): 52/52 agree. Native oracle: the 27 `_pass` ones agree; the
  `_fail` ones are undefined behaviour that does not panic. Kani 0.69.0 with `-Z uninit-checks`: 44/52; it
  does not support fn pointers, recursion and a union assignment (4) and alarms on `_option_pass`,
  `_to_heap_pass`, `_into_iter_pass` and `_from_fn_pass`, which Miri accepts.
- Mutation, the same count under both solvers: master fails the 25 `_fail` ones. Without the byte's move
  into parameters 6 fail, out of results 22, through assignments 12, aggregates 6, `MaybeUninit::new` 2 and
  `Box::new` 1; with no local followed by name 24, borrowed locals not followed 1, plain unions not
  followed 1. If writes initialise nothing, `_partial_pass`, `_union_pass` and `_write_by_name_pass` fail.
- Coverage: unmeasured.
- Limitations: those in the matrix row.
- Next run: `MaybeUninit::assume_init` (esbmc#13400).

## References to `dyn` and uninhabited types increment (esbmc#13519, esbmc#13520)

Two false proofs: the validity check looked at no `dyn` pointee, and took a reference or `Box` to a type
without values for valid. No irep2 extension and no shared code. The FFI's `dyn` entry gains the tag and
type of each coercion, and `validity` a kind for uninhabited pointees. Dispatch now treats `dyn` types
that differ only in auto traits as one: a call through `&(dyn T + Send)` read from a `&dyn T` was a false
alarm.

- Fixtures (new, 25): see the matrix row. Master's check, restored as a mutant, fails the 12 `_fail` ones
  about invalid references.
- GOTO (`dyn_reference_size_fail`): `ASSERT _15->data >= 1 && ... && (0 || _15->vtable == 0 &&
  (unsigned char *)_15->data[0] <= 255 && (unsigned char *)_15->data[3] <= 255 || _15->vtable == 1 &&
  (unsigned char *)_15->data[0] <= 255 && (unsigned char *)_15->data[1] <= 255)
  // read of an invalid value` (casts of the address to an integer left out).
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 2090/2090, Z3 4.13.3 2090/2090,
  `KNOWNBUG` ones included. Unit tests: 995/995. Built with LLVM 18.
- Miri (nightly-2026-05-01, inputs 0 and 1, or 7): 25/25 agree with the expected verdict, the `KNOWNBUG`
  one with the `FAILED` it asks for.
- Native oracle and Kani 0.69.0: the 11 `_pass` ones and `dyn_reference_add_auto_trait_fail` agree. The
  undefined behaviour of the other 12 `_fail` ones does not panic, and Kani does not check it. The oracle
  skips the `KNOWNBUG` one.
- Mutation, under both solvers: without the `dyn` case, or with an unknown tag taken as valid, the 8
  `_fail` ones about a `dyn` fail; without the rule for uninhabited types the 4 about those; with the tag
  ignored, or every tag given one type, `dyn_reference_size_pass` and `dyn_reference_closure_pass`;
  without the exception for `MaybeDangling` `dyn_reference_manually_drop_pass`; with auto traits
  compared `dyn_reference_add_auto_trait_*`.
- Coverage: unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped), Bitwuzla,
  30 s, 3 GB. No harness changes outcome. The first column is master `832752bed` with #13502, #13504 and
  #13510 merged.

| Outcome (per harness) | before | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.2%) | 317 (39.2%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.3%) | 43 (5.3%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Limitations: those in the matrix row.
- Next run: a tag per trait and type, so that `dyn_reference_vtable_same_type_fail` passes; then the
  discriminant of an enum with an invalid niche (esbmc#13509) and `Iterator::max_by_key` (esbmc#13465).

## Niche tag validity increment (esbmc#13509)

A false proof: a discriminant read asserted that the tag is one of a variant only for a tag of its own
or a niche in the tag of an inner enum. For the latter it was too strict, a false alarm. No irep2
extension and no shared code. The FFI's `validity` also holds the range of an enum's niche.

- Fixtures (new, 10): `github_13509_*`, `niche_tag_*`. Master proves 3 of the 5 `_fail` ones and fails
  `niche_tag_gap_pass`.
- GOTO, absent on master (`matches!(v, Some(_))` of an `Option<char>`): `ASSERT v.Some.0 >= 4294967295
  || v.Some.0 <= 1114111 // read of an invalid value`, before `ASSIGN _13=v.Some.0 == 4294967295 ? 0 : 1`
  (casts left out).
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 1974/1974, Z3 4.13.3 1974/1974,
  `KNOWNBUG` ones included. Unit tests: 994/994. Built with LLVM 18.
- Miri (nightly-2026-05-01), 6 to 9 boundary inputs each: 10/10 agree (`enum value has invalid tag`).
  Native oracle: the 5 `_pass` ones agree; the undefined behaviour of the `_fail` ones does not panic at
  the read. Kani 0.69.0 agrees on the 5 `_pass` ones, and with `-Z valid-value-checks` on
  `niche_tag_gap_fail` and `niche_tag_signed_fail`; it does not support that check for the other 3.
- Mutation (Bitwuzla): without the range all 5 `_fail` fixtures verify; with its end one less all 5 `_pass` ones
  fail; with its start one more 4 of those fail and `github_13509_fail` verifies; comparing a signed tag
  as such makes `niche_tag_signed_fail` verify.
- Coverage (gcov, these fixtures and the older `validity_tag_*`, `validity_reference_option_*`,
  `enum_discriminant_fail` and `layout_niche_*`): every added C++ line. The driver's is unmeasured.

## Bool niche increment (esbmc#13508)

A false proof: an `Option<bool>` kept a tag of its own, so writing 2, the byte of `None`, through a
pointer to the `bool` left it `Some`. A `bool` is a byte in crates with `unsafe` code since
esbmc#13361, so the enum now has rustc's layout there. No irep2 extension, no shared code and no FFI
change.

- Fixtures (new, 12): `github_13508_*`, `bool_niche_*`. Master proves `github_13508_fail` and
  `bool_niche_struct_fail`, fails `github_13508_pass` and `bool_niche_struct_pass` (a false `array bounds
  violated` of a `Vec`), rejects 6 and agrees on `bool_niche_order_*`, which guard `Op::EnumBits`.
  `unsupported_layout_niche_*` now use an enum with an uninhabited variant.
- GOTO (`github_13508_fail`): `ASSERT self->Some.0 >= 0 && self->Some.0 <= 2 // read of an invalid value`,
  then `ASSIGN _2=self->Some.0 == 2 ? 0 : 1` (casts left out). On master the tag was read from a
  `discriminant` member.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2238/2238, Z3 4.13.3
  2238/2238 (`memrchr_rfind_pass` takes 66 s with and without this PR). Unit tests: 995/995. Built with LLVM 18.1.3.
- Miri (nightly-2026-05-01), 1 to 6 inputs each: 12/12 agree. Native oracle and Kani 0.69.0: 10/12 each.
  The out-of-bounds read of `bool_niche_end_fail` does not panic natively, and Kani fails it with `pointer
  outside object bounds` on a line in core. The invalid value of `bool_niche_write_fail` panics two lines
  after ESBMC's report, and Kani fails it only with `-Z valid-value-checks`.
- Mutation (Bitwuzla): with the niche of a `bool` written as 0, 9 of the 12 fail; without the new case
  of `Op::EnumBits` both `bool_niche_order_*`; with the new layout also in crates without `unsafe` code
  `const_aggregate_pass` and `slice_lex_cmp_pass`. Master rejects `bool_niche_end_fail`.
- Coverage: unmeasured.
- Next run: esbmc#13541, then `MaybeUninit::assume_init` (esbmc#13400).

## `format!` increment (esbmc#13467)

rustc exports no MIR for core's formatting code, so `runtime.rs` formats the arguments. No irep2 extension,
no FFI change and no shared code.

- Fixtures (new, 14): `github_13467_*`, `format_*`, `unsupported_format_*`. Master rejects each.
  `unsupported_closure_fn_pointer_body` used `format!("{x}")` as its unsupported call; it now uses `{x:>4}`, and
  `format_closure_pointer_pass` is its old program.
- GOTO of `let n = 1u8; format!("a{n}")`: `_20=Vec::<u8>::new()`, `Vec::<u8>::extend_from_slice(_23, _22)`,
  `<u8 as esbmc::format::Display>::display(_25, _26)`.
- Rust fixtures, `testing_tool.py --timeout 120`: after merging master `e2a764c89`, with both
  increments, Bitwuzla 0.9.0 2289/2289 and Z3 4.8.12 2289/2289, `KNOWNBUG` ones included. Built with LLVM 18.
- Native oracle: 12/12 agree. Kani 0.69.0: 5/12 agree (`github_13467_*`, `format_symbolic_*`,
  `format_closure_pointer_pass`), the other 7 give no verdict in 120 s.
- Mutation (Bitwuzla): with every placeholder taken as plain `unsupported_format_width` fails; without the last
  digit of a zero `format_scalars_pass`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped): the frontend rejects 43
  (5.3%), before and after; rustc rejects 434 (53.6%). No harness gets past its construct.
- Coverage: unmeasured.
- Limitations: those in the matrix row. The capacity of the `String` is not std's, which documents none.
- Next run: `{:x}` and `{:04}`; `write!` in a user `Display` impl.

## `HashMap` increment (esbmc#13468)

hashbrown probes its table with vector instructions, at an address computed from a random hash. `runtime.rs`
has a model instead. No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 37): those in the matrix row. Master rejects each.
- GOTO (`github_13468_pass`): `m=esbmc::collections::HashMap::<u8, u8, std::hash::RandomState>::new()`,
  `_2=...::insert(_3, 1, 2)`, `_6=...::len(_7)`.
- Rust fixtures, `testing_tool.py --timeout 120`: after merging master `e2a764c89`, with both
  increments, Bitwuzla 0.9.0 2289/2289 and Z3 4.8.12 2289/2289, `KNOWNBUG` ones included. Built with LLVM 18.
- Native oracle: 26/32 agree. std's order is random, so `hash_map_order_fail`, `hash_map_order_changed_fail` and
  `hash_map_drop_order_fail` cannot be replayed; `hash_map_dangling_fail` does not panic; `hash_map_capacity_fail`
  panics with the same message inside hashbrown; the native run reports no leak for `hash_map_leak_fail`. The
  oracle skips the `KNOWNBUG` one.
- Kani 0.69.0: not run. Its compiler panics on `RandomState::new`, in every program that makes a `HashMap`.
- Mutation (Bitwuzla), each failing the fixture named: iteration in insertion order `hash_map_order_fail` and
  `hash_map_order_changed_fail`; an order kept after an insertion `hash_map_iterate_pass`; drops in the model's order
  `hash_map_drop_order_fail`; no capacity check `hash_map_capacity_fail`; no `size_hint` `hash_map_size_hint_fail`;
  no check of the impls of the key `unsupported_hash_map_manual_hash`, of `Borrow` `unsupported_hash_map_borrow`, of
  `Clone` `unsupported_hash_map_manual_clone`; an immutable local `hash_map_unsafe_pass`; no redirection of a
  method passed as a function `hash_map_shared_pass`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped): the frontend rejects 43
  (5.3%), before and after; rustc rejects 434 (53.6%). No harness gets past its construct.
- Coverage: unmeasured.
- Limitations: those in the matrix row. Not reported: a read through a pointer to an entry after an insertion that
  makes std's table grow (`hash_map_growth_dangling_fail`, `KNOWNBUG`).
- Found on the way, also on master: a loop inside a branch is placed after the code that follows the
  branch, so that symex does not merge the two paths.
- Next run: `HashSet`, on the same model.

## Boxed slices from `Vec` increment

Named as the next step by three earlier increments. rustc's inlining leaves one transmute in alloc's
conversions, `*mut [MaybeUninit<T>]` to `NonNull<[T]>`; it is now the cast of a slice pointer. No irep2
extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 19): those in the matrix row. `unsupported_vec_macro_clone` cloned a `Box<[u8]>`, which is
  now supported; it uses a `Box<str>`.
- GOTO (`Vec::<u8>::into_boxed_slice`): `ASSIGN ptr={ .data=(MaybeUninit<u8> *)data, .len=len }`, core's null
  check, then `ASSIGN _46.pointer={ .data=(unsigned char *)raw.data, .len=raw.len }`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 2244/2245 and Z3 2244/2245, `KNOWNBUG` and
  `THOROUGH` ones included. The other is `memrchr_rfind_pass`, which verifies in 124 s (Bitwuzla, with
  master's driver) and 135 s (Z3). 2225 of master's 2226 fixtures have the same GOTO program as with
  master's driver; the other is the changed one. Unit tests: 995/995. Built with LLVM 18.
  After merging master `cab8f1b8b` the same holds for 2278 of 2279.
- Native oracle: 15/17 agree; `boxed_slice_shrunk_fail` and `boxed_slice_stale_pointer_fail` are undefined
  behaviour that does not panic. Miri (nightly-2026-05-01, inputs 0, 7 and 255 for the `_pass` ones): 17/17.
  Kani 0.69.0: 10/10 verdicts, of which those two fail at the same line under another name; the other 7
  use `--memory-leak-check`, and the oracle does not give such `_fail` ones to Kani.
- Mutation (Bitwuzla): master fails the 17 with a verdict. Without the transmute the same 17 fail, and without
  any one entry of `boxed_slice_item` 2 to 4. Without the free of an unsized box 5 `_pass` ones fail.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped), Bitwuzla, 30 s,
  3 GB. `Strings/boxed_str` now matches.

| Outcome (per harness) | master `28c55810f` | this PR |
|---|---|---|
| verdict matches Kani | 317 (39.2%) | 318 (39.3%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 43 (5.3%) | 42 (5.2%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- The 42 rejections by construct: `extern` functions without a body 8, unions with struct fields 7 (one file),
  transmutes in the crate 4, `{:?}` and `{:p}` 4, `fn` pointer comparisons 2, coroutines
  2; the other 15 are spread over single constructs.
- Next run: `Box::from` of a slice or `&str` (`Box::clone_from_ref_in`), then transmutes between `repr(C)`
  structs with equal fields and padding (`LayoutRandomization/should_succeed`).

## References made to uninhabited types increment

A false proof since #13552: enums without variants have rustc's layout, so a cast to `*const Infallible` is no
longer rejected, and nothing checked the reference or box made from the pointer. No irep2 extension, no shared
code, no FFI change and no C++ change.

- Fixtures (new, 5): `uninhabited_reborrow_*`, `uninhabited_as_ref_fail`, `uninhabited_box_from_raw_fail`.
  Master proves the 4 `_fail` ones. `box_uninhabited_drop_fail` now reports the invalid box on the same line,
  as Miri does, and not the `free` of its drop.
- GOTO (`uninhabited_reborrow_fail`): `ASSERT 0 // read of an invalid value` before `_r` is assigned.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0
  2367/2367, Z3 4.13.3 2366/2367. `binary_heap_concrete_pass` timed out under Z3 with 4 tests in parallel;
  alone it passes in 60 s (40 s on master, whose lowered program is the same). Unit tests: 995/995. Built with
  LLVM 18.1.3.
- Miri (nightly-2026-05-01): 6/6 agree. Native oracle and Kani 0.69.0: 1/6 each; the undefined behaviour of
  the 5 `_fail` ones does not panic, and Kani does not check it.
- Mutation, the same tests under both solvers: without the check of `&*p` the 2 `_reborrow_*fail` ones and
  `uninhabited_as_ref_fail` fail; without that of `Box::from_raw`, `uninhabited_box_from_raw_fail` and
  `box_uninhabited_drop_fail`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped), Bitwuzla, 30 s,
  3 GB. No harness changes outcome.

| Outcome (per harness) | master `baa6a2038` | this PR |
|---|---|---|
| verdict matches Kani | 319 (39.4%) | 319 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 41 (5.1%) | 41 (5.1%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Next run: rustc's layout for an enum with a niche and data in a second variant (`enum E { A(u32, char),
  B(u8), C }`), whose separate tag misses a write to the niche, a false proof.

## Arrays of pointers inside a struct increment (esbmc#13564)

No irep2 extension, no driver, FFI or `rust_mir.cpp` change. Shared code: `value_set.cpp`.

- Fixtures (new, 9): `github_13564_{fail,oob_fail,write_pass,write_fail}`, `struct_pointer_array_copy_{pass,oob_fail}`,
  `vec_try_into_array_ref_{pass,fail}`, `vec_try_into_array_box_pass`; `github_13564_pass` is now `CORE`. In C, 7
  `regression/esbmc/value_set_struct_element*`.
- SSA of the store: `dynamic_1_array#1 == (dynamic_1_array#0 WITH [0:=(signed char)(byte_extract_little_endian(
  (unsigned _ExtInt(128)){ &a, &a }, 0))])`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 2433/2433, Z3 4.13.3 2432/2433
  (`binary_heap_concrete_pass` exceeded 120 s with 4 tests in parallel; with 2 it passes in 56 s, 87 s on master). Unit tests 995/995.
  Bitwuzla only: `esbmc-cpp/cpp` 1580 pass, 1 skipped, 1 over 120 s as on master; `esbmc` 4629 pass, 44 skipped,
  15 need Boolector, which this build lacks; `esbmc-unix` 1517 pass, the `FUTURE` `github_4435` as on master.
- Kani 0.69.0: 10/10 agree. Native oracle: 8/10; the 2 `_oob_fail` are undefined behaviour without a panic, which
  Miri reports.
- Mutation, both solvers: without any one of the three changes a passing fixture fails; without the first or the
  third an `_oob_fail` one reads SUCCESSFUL.
- Coverage: unmeasured.

## `<[T; N]>::try_from(Vec<T>)` increment

One condition of the driver: `vec_method` admits alloc's `try_from` for an array. No irep2 extension, no shared
code, no FFI change and no C++ change.

- Fixtures (new, 9): `vec_try_into_array_*` (8), each rejected before, and `github_13564_pass` (`KNOWNBUG`).
- GOTO (`try_from` for `[u32; 3]`): `ASSIGN _2=_3 != 3`, then `ASSIGN vec.len=0`, `ASSIGN src=(unsigned int [3]
  *)_16.pointer`, `ASSIGN array=*src`, `ASSIGN _0={ .discriminant=0, .Ok={ .0=array }, ... }` and the call of
  `drop_in_place` on `vec`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0
  2393/2393, Z3 4.13.3 2393/2393. Unit tests 995/995. Built with LLVM 18.1.3.
- Native oracle: 8/8 agree. Kani 0.69.0: 8/8 agree, and it verifies `github_13564_pass`.
- Mutation: without the condition all 8 are rejected.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Next run: esbmc#13564.

## `Vec::from_raw_parts` increment

One new statement, `rust_opt::vec_raw`; no irep2 extension and no shared code. `box_raw` shares its
condition (`allocation_start`).

- Fixtures (new, 18): `unsafe_vec_from_raw_parts_*` and `unsupported_string_from_raw_parts`, which replaces
  `unsupported_unsafe_vec_from_raw_parts`. Master rejects each.
- GOTO (`unsafe_vec_from_raw_parts_value_fail`, casts left out): `ASSERT 2 == 0 || 2 <= 2305843009213693951 &&
  is_dynamic[POINTER_OBJECT(_18)] && VALID_OBJECT(_18) && DYNAMIC_SIZE(_18) == 2 * 4 && POINTER_OFFSET(_18) == 0`,
  `ASSERT 2 == 0 || alloc_align[POINTER_OBJECT(_18)] == 4`, `ASSERT (_18 & 3) == 0`, then the call.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2379/2379, Z3
  4.13.3 2379/2379; after merging master `b85037e14`, 2384/2384 each. Built with LLVM 18.1.3.
- Miri (nightly-2026-05-01): 17/17 agree; it reports undefined behaviour, or alloc's precondition, for the 12
  `_fail` fixtures that break the contract or read uninitialised memory.
- Native oracle: 5/17 agree, the 4 passing ones and `_value_fail`. The 12 above do not panic on the line ESBMC
  reports. Kani 0.69.0: the same 5 agree with the property too; it fails 10 of the 12 at a later line, and reads
  SUCCESSFUL on `_align_fail` (it does not compare alignments) and `_uninit_fail` (needs `-Z uninit-checks`).
- Mutation (Bitwuzla), each failing the fixtures named: without the statement `_align_fail`, `_capacity_fail`,
  `_empty_align_fail`, `_freed_fail`, `_interior_fail`, `_stack_fail`, `_wrap_fail` and `_zero_sized_align_fail`;
  without the allocation check `_capacity_fail`, `_freed_fail`, `_interior_fail` and `_stack_fail`; without the
  bound on the capacity `_wrap_fail`; without the alignment of the allocation `_align_fail`; without that of the
  address `_empty_align_fail` and `_zero_sized_align_fail`; without the case of capacity 0 `_empty_pass`. The
  other fixtures rest on alloc's body and existing checks; master rejects them.
- Coverage: unmeasured.
- Next run: `into_iter` of a zero-sized `T`, `<[T; N]>::try_from(Vec<T>)`.

## `Vec::into_iter` of zero-sized elements increment

One condition of the driver: a `NonNull<T>` transmuted to `usize` in core or alloc is the address of its
pointer. No irep2 extension, no shared code, no FFI change and no C++ change.

- Fixtures (new, 10): `vec_into_iter_unit_*`, `vec_into_iter_zst_*` and `unsafe_vec_into_iter_zst_len_*`, one of
  them renamed from `unsupported_vec_into_iter_zst`. Master rejects each.
- GOTO (`size_hint` in `unsafe_vec_into_iter_zst_len_fail`, casts left out): `ASSIGN self=(end - POINTER_OFFSET(end))
  + POINTER_OFFSET(end)`, `ASSIGN rhs=(ptr.pointer - POINTER_OFFSET(ptr.pointer)) + POINTER_OFFSET(ptr.pointer)`,
  `ASSIGN exact=self - rhs`, all `unsigned long int`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0
  2376/2376, Z3 4.8.12 2375/2376. `vec_option_bool_mixed_pass` exceeded 120 s under Z3, as on master, and passes
  with the change to it from #13553, which this PR takes. `hash_map_methods_pass` and `format_symbolic_fail` timed
  out with more tests in parallel than cores and pass in 86 s and 71 s. Built with LLVM 18.1.3.
- Every other fixture has the same lowered MIR as on master.
- Miri (nightly-2026-05-01): 10/10 agree, the `_len_*` ones at 6 lengths from 0 to `usize::MAX`. Native oracle:
  10/10. Kani 0.69.0: 9/10; on `unsafe_vec_into_iter_zst_len_pass` it reports a false alarm for lengths that
  CBMC's pointer offsets do not hold (it agrees up to 2^46, and with `--object-bits 8` at 2^48).
- Mutation (Bitwuzla), each failing the fixtures named: a count of 0 `_len_*`, `_back_pass`, `_drop_*` and
  `_for_pass`; `next` and `next_back` that do not shorten the iterator `_unit_*`, `_len_pass`, `_back_*`,
  `_drop_pass` and `_for_*`; an iterator that starts empty all but `_unit_fail`, `_back_fail` and `_drop_fail`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Next run: iterators over slices of zero-sized elements, which hold the length in a pointer.
## Niche tags beside a second payload increment

A false proof named by the previous increment: an enum with a niche tag and data in a second variant had a
tag of its own, which a write to the niche missed. No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 22): `niche_shared_*`. Master proves `niche_shared_write_fail` and `niche_shared_invalid_fail`,
  and rejects the casts in 9 others. `niche_shared_reference_fail` is a `KNOWNBUG`.
  `unsupported_layout_niche_*` now hold a reference, as their old enum is supported.
- GOTO (`niche_shared_write_fail`, casts left out): `ASSERT _4->payload.A.1 >= 0 && _4->payload.A.1 <= 1114113 //
  read of an invalid value`, then `ASSIGN _5=_4->payload.A.1 == 1114113 ? 2 : _4->payload.A.1 == 1114112 ? 1 : 0`.
  Building `B(9, -2)` in `niche_shared_payload_pass`: `{ .payload={ .B={ .#tag=1114112, .1=-2, .0=9 } } }`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2388/2389, Z3
  4.13.3 2386/2389, with other jobs running. The others timed out; alone they verify as fast as on master
  `baa6a2038`: `memrchr_rfind_pass` in 74 s (Bitwuzla) and 80 s (Z3), `binary_heap_concrete_pass` in 30 s (Z3) and
  `hash_map_methods_pass` in 54 s (Z3). Unit tests: 995/995. Built with LLVM 18.1.3.
- Native oracle: 18/21 agree; it does not check the `KNOWNBUG` one, which panics natively. Kani 0.69.0: 18/21. The
  other three are undefined behaviour that does not panic at that point; Kani reports the out-of-bounds read of
  `niche_shared_end_fail` on a line in core and does not check the other two. Miri (nightly-2026-05-01, 4 or 5 inputs each)
  confirms them, and disagrees with no fixture.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `baa6a2038` | this PR |
|---|---|---|
| verdict matches Kani | 319 (39.4%) | 319 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 41 (5.1%) | 41 (5.1%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Mutation, both solvers: with one tag for every variant 7 fixtures fail; with a zero tag for an enclosing `Option`
  `niche_shared_nested_pass`; without the check for pointers the 3 `unsupported_layout_niche_*`; with the new layout
  also in crates without `unsafe` code `niche_shared_loop_pass` does not end.
- Coverage (gcov, the `niche_shared_*` fixtures): 27 of 27 added C++ lines. The driver's is unmeasured.
- Next run: the same enums with a pointer in a payload (`niche_shared_reference_fail`), which need a layout other
  than a union.

## `HashSet` increment

Named by the `HashMap` increment (#13542). No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 48): those in the matrix row and `hash_map_clone_from_*`. Master proves
  `hash_map_clone_from_fail`: `HashMap::clone_from` dropped the old entries after cloning the new ones, where
  hashbrown drops them first. It rejects those with a `HashSet`.
- GOTO (`hash_set_union_pass`, in `Chosen::next`): `_65=self->calls + 1`, `ASSERT !_65_overflow`,
  `self->calls=_65`, `_66=saturating_add(position, 1)`, `self->seen=_66`; in `HashSet::nth`, `_11=len(self)`,
  `_9=_10 < _11`, `IF _9 == 0 THEN GOTO 1`, where `1: position=0xFFFFFFFFFFFFFFFF`.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`, after merging master
  `0fa7b1b09`: Bitwuzla 0.9.0 2431/2432, Z3 4.13.3 2431/2432. The other is `memrchr_rfind_pass`, which passes in
  79 s without other jobs; its GOTO program is the same with master's driver. Unit tests: 995/995. Built with LLVM 22.1.6.
- Native oracle: 33/42 agree. std's order is random, so `order`, `order_changed`, `union_order`, `drop_order` and
  `size_hint` (`_fail`) cannot be replayed; `dangling` does not panic; `capacity` panics with the same message inside
  hashbrown; the native run reports no leak for `leak`; the oracle skips the `KNOWNBUG` one.
- Miri (nightly-2026-05-01, 8 seeds each, which also pick the inputs): 39/42 agree, these 9 among them. No seed picked
  inputs that fail `hash_set_fail`, `_relations_fail` and `_union_fail`, which the native oracle confirms.
- Kani 0.69.0: not run. Its compiler panics on `RandomState::new`.
- Mutation, under both solvers, each failing the fixture named: elements taken past the length of the set
  `hash_set_difference_pass`; `union` always starting with `self` `_union_order_pass`; `intersection` always
  iterating `self` `_size_hint_pass`; no elements of the second set `_symmetric_difference_pass`; `difference` that
  chooses all `_difference_pass`; `intersection` inverted `_intersection_pass`; an element of both sets chosen twice, or
  too few calls of `next`, `_union_pass`; `replace` keeping the old element `_replace_pass`; operators that ignore the
  other set `_operators_pass`, or always clone from `self` `_operators_equal_pass`; `is_subset` always true
  `_relations_pass`; `is_disjoint` always true `_relations_fail`; `size_hint` by calls `_size_hint_pass`; a fixed order
  `_order_fail`, `_union_order_fail` and `_size_hint_fail`; drops in the model's order `_drop_order_fail`; an order
  kept by `reserve` `_order_changed_fail`; `clone_from` that clones first `_clone_from_pass`; no check of `Clone`
  `unsupported_hash_set_manual_clone`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `a2592be`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `0fa7b1b09` | this PR |
|---|---|---|
| verdict matches Kani | 319 (39.4%) | 319 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 41 (5.1%) | 41 (5.1%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: the growth of the table (`hash_map_growth_dangling_fail`, `hash_set_growth_dangling_fail`), a false
  proof; then `{:x}` and `{:04}` of `format!`.

## `format!` options increment

Named next by the `format!` increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 18): `format_width_*`, `format_radix_*`, `format_hex_symbolic_*`, `format_align_*`, `format_options_pass`,
  `unsupported_format_precision`, `_fill` and `_debug_hex`. Master rejects the 15 with a verdict.
  `unsupported_format_width` now takes the width from an argument, and `unsupported_closure_fn_pointer_body` a precision, as
  their old `{:>4}` is supported.
- GOTO of `format!("{n:x}")`: `_24=1610612768` (`3 << 29 | ' '`, no alignment), `_25=0`, then
  `<u8 as esbmc::format::Radix>::lower_hex_with(_22, _23, _24, _25)`, whose `pad_integral` keeps an overflow assertion on
  each length.
- `oracle/format_options.rs`: 3771339 comparisons of the runtime with std agree. The oracle now reads literals with leading
  zeros, such as the `04` of `{:04}`.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`, after merging master
  `87af3f57a`: Bitwuzla 2491/2491, Z3 2491/2491. Unit tests: 995/995. Built with LLVM 22.1.6.
- Native oracle: 15/15 agree. Kani 0.69.0: 3/15 agree (`format_align_text_fail`, `format_hex_symbolic_*`), the other 12
  give no verdict in 120 s.
- Mutation (Bitwuzla): each of 22 mutants fails at least one fixture. Dropped: `0`, `+`, `#`, the fill of numbers, the fill of
  text, the width. Wrong: the default alignment of numbers, that of text, the centre, bytes counted for characters, the sign or
  the prefix not counted, the digits of `{:x}` or `{}` miscounted, zeros after the digits, spaces for zeros, one length for every
  `char`, `{:X}` or `{:o}` as `{:x}`. Accepted by the driver: a precision, another fill, `{:x?}`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `87af3f57a` | this PR |
|---|---|---|
| verdict matches Kani | 319 (39.4%) | 319 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 41 (5.1%) | 41 (5.1%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. `{}` of a symbolic `char` or `bool` without options still does not end in plain BMC,
  since only the methods with options branch on the length.
- Next run: that branch for plain `{}`; then `write!` to a `String` and user `Display` impls.

## Iteration over slices of zero-sized elements increment

core's `slice::Iter` and `IterMut` hold the number of elements of size zero left in a pointer. The driver lowers the
`usize` transmuted to it in core and alloc bodies as `Op::IntToPtr`, and reads the number back with the same operation,
which now also has a `usize` destination. No irep2 extension and no shared code.

- Fixtures (new, 26, three of them renamed from `unsupported_slice_iter_zst` and `unsupported_vec_drain_{unit,zst}`):
  those in the matrix row. Master rejects each.
- GOTO (`unsafe_slice_iter_zst_len_pass`): `ASSIGN end_or_len=( tag-Z { } *)count`, `ASSIGN self=self->end_or_len`,
  `ASSIGN len=(unsigned long int)self`; in `next`, `ASSIGN self->end_or_len=( tag-Z { } *)addr`.
- The way back is exact: the solver gives a pointer made from an integer that integer as its address, and the bits of a
  pointer read as an integer are its address (`encode_pointer_repr`). Read as an address instead, the number was
  arbitrary in a program that casts a function to one (`slice_iter_zst_fn_address_pass`, a false alarm).
- `ptr::without_provenance` called from the crate would lower too, but then
  `*without_provenance::<()>(address).cast::<u8>()` reads the object at `address`, which is undefined behaviour, and
  verifies. It stays rejected (`unsupported_without_provenance`).
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2492/2493, Z3
  4.8.12 2492/2492. The other is `memrchr_rfind_pass`, which passes in 59 s without other jobs; its GOTO program is the
  same with master's driver. Three fixtures (`slice_iter_zst_no_std_*`, `unsupported_non_null_without_provenance`)
  came with a later fix to the driver and pass under both; the other 2495 lower to the same GOTO program with it.
  Unit tests, before that fix: 995/995. Built with LLVM 18.1.3.
- Native oracle: 24/24 agree (the other two have no verdict). Kani 0.69.0: 24/24 agree. Miri: not run.
- Mutation (Bitwuzla), each failing the fixtures named: a number of 0 or 1 in place of the length, `slice_iter_unit_pass`,
  `slice_iter_mut_zst_pass`, `unsafe_slice_iter_zst_*_pass`, `vec_drain_unit_*` and `vec_extend_from_within_zst_pass`; the
  number read back as an address, `slice_iter_zst_fn_address_*`, or only in a `no_std` crate, `slice_iter_zst_no_std_*`; the call in the crate allowed,
  `unsupported_without_provenance`.
- Coverage: one C++ line changes; unmeasured, as is the driver's.
- Next run: a fold of a constant read through a pointer cast, so that `next_back` loops end under plain BMC.

## Niche tags beside a pointer payload increment

esbmc#13622, a false proof that the increment of the `niche_shared_*` fixtures left. No irep2 extension and no shared
code; the FFI's type table may now have a niche without offsets.

- Fixtures (new, 16): `github_13622_*` and `niche_separate_*`. `niche_shared_reference_fail` was a `KNOWNBUG`. Master proves
  it, `github_13622_fail` and `niche_separate_nested_fail`.
- GOTO (`github_13622_fail`): `ASSERT !((_6->A.1 == 1114113 ? 2 : _6->A.1 == 1114112 ? 1 : 0) == 1) || _6->B.#built //
  write to a niche activates a variant that holds data (unsupported)`, casts left out.
- Why not a union: with `pointer_free` dropped from `enum_layout`, so that the payloads overlap, the four
  `niche_separate_loop_*` and `niche_separate_recursive_*` do not end in 15 s under either solver. They take a second here
  and on master.
- Rust fixtures (`testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`, before merging master `b790b0945`): Bitwuzla
  0.9.0 2491/2493; `btree_map_remove_pass` and `memrchr_rfind_pass` exceed the limit, as on master. Z3: 135/135 of the
  fixtures whose GOTO program changed; that of the others is the same as on master `8699abd7e`. Built with LLVM 18.1.3.
- Native oracle: 15/17 agree. `niche_separate_activate_fail` and `niche_separate_activate_back_fail` fail natively with
  the program's own assertion.
  64 generated programs that write to a niche (four niche types, four pointer types, in an `Option` or not) were
  compared with their native result: 22 verify, 36 write an invalid value, which is reported, and 6 activate a variant with
  data, which is reported as unsupported. Kani not run.
- Mutation: without the check of `#built` `niche_separate_activate_fail` fails; without a niche for an enclosing `Option`
  `niche_separate_nested_*`; with `#built` never set `niche_separate_value_*` and `niche_separate_string_*`.
- Kani suite (checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla: the MIR differs for 8 harnesses, and none changes
  outcome.
- Coverage: unmeasured.
## Vtable per trait increment

A false proof, named by the increment on references to `dyn`: a tag named only the concrete type, so another trait's
vtable passed for the right one. No irep2 extension, no FFI layout change and no shared code. `write!` to a `String`, next in the
ranking, touches the code of the then open #13573, and the reuse of a hash table's bucket needs #13595.

- Fixtures (new, 14): `dyn_vtable_*` (15); `dyn_vtable_same_type_fail` was the `KNOWNBUG`
  `dyn_reference_vtable_same_type_fail`. Master proves the 5 that read an invalid vtable: `_same_type_fail`,
  `_generic_fail`, `_sub_as_super_fail`, `_box_fail` and `_upcast_invalid_fail`.
- GOTO (`dyn_vtable_upcast_pass`): `ASSIGN up={ .data=(void *)_39.data, .vtable=_39.vtable == 3 ? 0 : _39.vtable == 2 ? 1 :
  4294967295 }`. With an `Rc`, each tag is compared with `vtable & 4294967295`, and the bits above are kept.
- `same_vtable` now also ignores lifetimes, bound ones included, as rustc's `check_vtable_for_type` does.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`, before merging master `86dfb2e2d`:
  Bitwuzla 0.9.0 2486/2487, Z3 4.13.3 2484/2486. The others timed out and verify without the limit: `memrchr_rfind_pass`
  (106 s, Z3 151 s) and `string_clone_enum_pass` (Z3 192 s, master 175 s); both have master's GOTO program. After the merge, those named
  `format`, `dyn`, `vtable`, `upcast` or `fn_pointer`: 265/265 each. Unit tests: 995/995. Built with LLVM 18.1.3.
- Miri (nightly-2026-05-01, inputs 0 and 1): 15/15 agree; it reports `wrong trait in wide pointer vtable` for the 5.
- Native oracle: 10/15 agree; the undefined behaviour of the 5 does not panic. Kani 0.69.0: 9/15; it does not check
  those 5, and it fails `dyn_vtable_tail_upcast_pass` because it places an unsized tail without its alignment, as for
  `struct_dyn_tail_*`.
- Mutation (Bitwuzla), each failing the fixtures named: an upcast that keeps the tag 18, among them `_upcast_*`, `_rc_upcast_*` and
  `_drop_upcast_pass`; one that keeps an invalid tag `_upcast_invalid_fail`; one that loses the alignment `_tail_upcast_*`; no closure
  over upcasts 15; auto traits compared `_same_type_pass`; bound lifetimes compared `_higher_ranked_*`; the arguments of a
  generic trait ignored `_generic_fail`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `6602829f0` | this PR |
|---|---|---|
| verdict matches Kani | 319 (39.4%) | 319 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 41 (5.1%) | 41 (5.1%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Coverage: unmeasured.
- Limitations: those in the matrix row.
- Next run: the validity of the vtable in a raw pointer to a `dyn` and in a pointer to a struct with a `dyn` tail; or `write!` to a
  `String`.
## `String::from_utf16` increment

Driver and `runtime.rs`: no C++ and no irep2 change. `-Zallow-features` lists `str_from_utf16_endian`. The bodies
are those of alloc in the pinned toolchain; `runtime.rs` allows `unsafe` in the four that call `align_to`.

- Fixtures (new, 16): `string_from_utf16{,_lone,_odd}_{pass,fail}`, `string_from_utf16be{,_lone,_lossy}_{pass,fail}`
  and `string_from_utf16le_{pass,fail}`, the last pair pinned to Bitwuzla: Z3 has no verdict in 60 s.
  `string_from_utf16_lossy_{pass,fail}` cover a form that master already lowered.
- GOTO (`string_from_utf16le_pass`, in `from_utf16le`): `_9 = align_to::<u16>(v)`, then `IF` on the lengths of the
  prefix and suffix, then `from_utf16(v)` or `as_chunks`, `copied`, `map(from_le_bytes)`, `decode_utf16`, `collect`.
  `ASSERT 0 // unsafe precondition(s) violated: slice::from_raw_parts requires the pointer to be aligned` is there.
- Mutation: with master's driver all but the lossy pair are rejected. Seven changes of the bodies (byte order, a
  dropped remainder, a skipped lone half, an ignored odd length, another replacement char, a lost error, a wrong
  aligned slice) each fail a fixture; four of them make a `_fail` fixture read SUCCESSFUL.
- Every other fixture lowers to the same MIR as with master's driver (2352) or is rejected alike (139).
- Native oracle: 16/16 agree with Bitwuzla, the 7 `_fail` ones not pinned also with Z3. Kani 0.69.0: 16/16.
  The oracle no longer passes `--generate-testcase` for a source without nondet input: that option turns off the
  splitting of structs, without which the big-endian loops do not fold.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs: Bitwuzla 0.9.0 2505/2505, Z3 4.13.3 2502/2502 (3 are
  pinned to Bitwuzla), then the lossy pair 2/2 under each. Unit tests: 995/995.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: see the matrix row. `retain` and `replace_range` stay rejected.

## Editions increment

One of the three parts of esbmc#13625. No irep2 extension, no FFI change and no shared code but the option and the
definition of `ENABLE_RUST_FRONTEND` for the library that holds the options.

- Fixtures (new, 8): `edition_*` and `reject_unknown_edition`. Master has no such option.
  `edition_2024_pass` and `edition_2021_if_let_fail` are the same program.
- Rust fixtures under Bitwuzla 0.9.0 and Z3: 8/8 each. The driver writes the same MIR as master for every older
  fixture. Built with LLVM 18.1.3.
- Native oracle, which now compiles a fixture for the edition in its `test.desc`: 7/7 agree. Kani not run.
- Mutation: a driver that ignores the edition fails 7 fixtures; `{}` for the payload `5` `edition_2018_payload_fail`; another
  text for a literal payload `edition_2018_panic_fail`.
- Coverage: unmeasured.
- Not done: external crates and Cargo projects. A crate in the search path of rustc could be loaded, but the checks for `unsafe` code
  read the source of the crate itself (`crate_unsafe`, `user_unsafe`), so those of another crate would be left out.
## `async` increment

esbmc#13624: a program with an `async fn` was rejected, even one that never polls it. No irep2 extension, no FFI
change, no C++ change and no shared code.

- Fixtures (new, 24): `github_13624_*`, `async_*` and `unsupported_async_closure`. Master rejects all of them.
- GOTO of the state machine is rustc's: `poll` switches on member `state`, and `.await` stores the awaited future in a
  `local#` member before it assigns `state`.
- Rust fixtures under Bitwuzla 0.9.0 and Z3: 24/24 each. The driver writes the same MIR as before for each of
  the 2491 older fixtures. Built with LLVM 18.1.3.
- Native oracle: 22/23 agree. `async_unsafe_dangling_fail` reads freed memory: natively the assertion on the
  same line fails instead. Kani not run.
- Mutation: every mutant fails at least 2 fixtures: a saved local found by its position in the state, one state for every
  `.await`, captures shifted by one member, and a validity check of the locals of a future that was never polled.
- Kani suite (checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla: the MIR differs for 3 harnesses. New matches:
  `Coroutines/issue-1593.rs::issue_1593` and `Coroutines/issue-2434.rs::check`, which the frontend rejected; rustc rejects
  the third before and after.
- Coverage: no C++ line is added; the driver's is unmeasured.
## `write!` to a `String` increment

Named next by the `format!` options increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 25): `string_write_*` (19), `unsupported_write_*` (5) and `format_dangling_fail`. Master rejects the 19.
- GOTO of `write!(s, "{n:x}")`: `_28=&_25->vec`, `_29=120` (`x`), `_30=1610612768` (no option), `_31=0` (width), then
  `<u8 as esbmc::format::Append>::append(_27, _28, _29, _30, _31)`.
- Why not the methods of `format!`: they make room for the longest text, so the user's buffer would grow too early and
  then not when std's does. A pointer into it, or `capacity()`, shows that: `string_write_dangling_fail`, a heap-use-after-free
  under AddressSanitizer, would verify.
- `oracle/format_options.rs` now also compares `Append` with `write!`, bytes and capacity, from buffers with 0 to 20 bytes
  of room: 7542678 comparisons agree, `format!` ones included.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 2515/2516, Z3
  2512/2513. `memrchr_rfind_pass` (Bitwuzla) and `string_clone_enum_pass` (Z3) exceeded 120 s beside other jobs; alone they
  verify in 72 s and 55 s, with the GOTO program of master. `string_write_symbolic_*` are pinned to Bitwuzla; Z3 gives the
  same verdicts in 41 s and 52 s. Unit tests: 995/995. Built with LLVM 18.
- Native oracle: 18/19 agree; the undefined behaviour of `string_write_dangling_fail` does not panic. Kani 0.69.0: 12/18
  agree, among them that one, whose message differs; the other 6 (`string_write_{pass,fail}`, `_loop_*`, `_options_*`) give no
  verdict in 120 s. Kani has no leak check for `string_write_leak_fail`.
- Mutation (Bitwuzla): each of 13 mutants fails at least one fixture. Dropped: the sign, the prefix, the fill on the left, on the
  right and after text, the zeros, `+`. Wrong: `{:X}` as `{:x}`, `{:o}` as `{}`, `Err` for `Ok`, the room of `format!`. Accepted by
  the driver: any writer, a placeholder that is not formatted.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `86dfb2e2d` | this PR |
## Hash table growth increment

Two false proofs, named by the `HashMap` and `HashSet` increments. No irep2 extension, no FFI change, no C++ change and
no shared code. The other construct first in the ranking, `write!` to a `String`, depends on #13573.

- Fixtures (new, 28): `hash_map_growth_*` (17), `hash_set_growth_*` (10) and `hash_map_bucket_reuse_fail` (`KNOWNBUG`).
  `hash_map_growth_dangling_fail` and `hash_set_growth_dangling_fail` are no longer `KNOWNBUG`. Master proves each
  `_growth_*_fail`, also `hash_map_growth_address_fail` and `_coerced_fail`, which have no `unsafe` code, and reports a false alarm on
  `hash_map_growth_removed_pass`.
- GOTO (`hash_map_growth_present_fail`, in `HashMap::relocate`): `slot=Node::slot_mut(_7)`, `IF moved == 0 THEN GOTO 3`,
  `_9=mem::replace(slot, _10)`, `_8=moving_collections::place(_9)`, the drop of the old box, `_19->slot=_8`. In
  `Table::reserve`: `_6=self->left`, `_4=additional <= _5`, `ASSERT !_8_overflow` for `len + additional`, `_9=_10 < 16`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2501/2501, Z3 4.13.3
  2496/2496; 5 are pinned to Bitwuzla, 4 of them new. Those without a hash table, which no later commit reaches, ran
  before the last commits. Unit tests: 995/995. Built with LLVM 18.1.3. After the merge of #13597:
  Bitwuzla 2542/2542, Z3 2537/2537, unit tests 995/995.
- Pinned: `hash_map_growth_symbolic_*`, `hash_set_growth_reserve_fail` and `hash_set_growth_tombstone_fail`. Z3 gives no
  verdict in 120 s (none in 25 min for `hash_map_growth_symbolic_pass`), so the two solvers do not disagree. The last takes 35 to
  90 s with Bitwuzla and is `THOROUGH`.
- One source for two modules: a box in each node of a map that cannot be observed to move, even one that is always `None`,
  made `hash_map_drain_pass`, `hash_map_drop_order_*` and `hash_map_dyn_pass` exceed 120 s under Z3.
- Native oracle: the 15 `_pass` fixtures agree. `hash_map_growth_address_fail` and `_coerced_fail` panic at the comparison that
  ESBMC reports with another message. The other 12 read freed memory, which does not panic reliably.
- Miri (nightly-2026-05-01, Tree Borrows): reports 11 of those 12 as dangling. Two differ: it uses hashbrown's groups of 8
  bytes, so the table of `hash_set_growth_small_pass` is smaller; and the layout that
  `hash_set_growth_tombstone_fail` needs is rare: natively the set moves in 84 of 1000000 runs, and in none with one element less.
- Kani: not run on the fixtures. Its compiler panics on `RandomState::new`.
- Mutation: each of 20 mutants fails a fixture: `insert` that looks up first; `entry` that always or never makes room; no
  `reserve`; a `shrink_to_fit` that never or always moves; a removal that keeps no room, no tombstones, or tombstones in any table; a
  least capacity of 3 or 14 for two bytes; a table lost by `clone`, `clear`, `drain`, `with_capacity` or the set
  operators; no room after `clear`; insertions not counted; entries that never move, or only in `unsafe` crates.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `6602829f0` | this PR |
|---|---|---|
| verdict matches Kani | 319 (39.4%) | 319 (39.4%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 41 (5.1%) | 41 (5.1%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. Found on the way, also on master: the `String` of `format!` has more room than std's, so
  a read through a pointer that std's growth leaves dangling is not reported (`format_dangling_fail`, `KNOWNBUG` until the
  increment on the capacity of `format!`).
- Next run: `format!` through `Append`, which fixes that false proof; then user `Display` impls.
- Limitations: those in the matrix row.
- Next run: a removed entry's bucket taken by a new entry (`hash_map_bucket_reuse_fail`), a false proof; then `write!` to a
  `String`.

## Immutable captured variables of any environment increment (esbmc#13630)

A false proof: esbmc#13373 marks the object that holds an environment, which must be a local whose captured variables are
all immutable. No irep2 extension and no shared code. The FFI's functions gain `frozen`.

- Fixtures (new, 19, and `immutable_capture_box_fail` and `immutable_capture_mixed_fail`, now `CORE`): `github_13630_pass`,
  `immutable_capture_*`. Master proves the 12 `CORE` `_fail` ones. Two are `KNOWNBUG`, on master too.
- GOTO (`immutable_capture_mixed_fail`), absent on master: `ASSIGN rust_frozen=arbitrary$18 ? (unsigned char *)_1 + 4 :
  rust_frozen`, `ASSIGN rust_frozen_size=arbitrary$18 ? 4 : rust_frozen_size`, before `*p = n` `ASSERT !(rust_frozen_size > 0
  && 4 > 0 && SAME-OBJECT((unsigned char *)p, rust_frozen) && ...) // dereference failure: write access to const object
  captured by a closure`, and before the return `ASSIGN rust_frozen_size=arbitrary$18 ? 0 : rust_frozen_size`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE` and `KNOWNBUG`: Bitwuzla 0.9.0 2532/2533, Z3 4.13.3 2531/2532.
  The other is `memrchr_rfind_pass`, which exceeded 120 s beside other jobs and passes alone in 75 s (Bitwuzla) and 82 s
  (Z3); its GOTO program is master's. Unit tests: 995/995. Built with LLVM 18.1.3.
- Miri (nightly-2026-05-01), index 1 for each nondeterministic one: 21/21 agree. Tree Borrows accepts a write through a
  `&raw const` of the variable in a closure called by `&mut`; the reference does not ("mutating immutable bytes"). Native
  oracle: the 7 `_pass` ones agree; the undefined behaviour of the others does not panic. Kani not run.
- Mutation (Bitwuzla): each of these fails a fixture: no check at an assignment, `write_unaligned`, `write_bytes`, a copy or a
  swap; either half of the overlap test, or no overlap test; writes of 0 bytes checked; no release at the return, or a
  release by any closure; `mut` variables, `UnsafeCell`s, `HashMap`s or variables with a destructor included. Two survive:
  including variables captured by reference, whose reference nothing writes, and no check of a call's destination, since no
  program was found whose call writes through a pointer.
- Coverage: unmeasured.

## Capacity of `format!` increment

Two false proofs, one named by the `write!` increment. The `String` of `format!` had room for the longest text of each
argument, so that a later `push_str` that moves std's did not move it, and its bytes after the text were initialised.
No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 13, and `format_dangling_fail`, now `CORE`): `format_capacity_*`, `format_dangling_*`,
  `format_spare_capacity_fail`, `format_symbolic_{bool,char}_*` and `unsupported_format_debug_text`. Master proves the four `_fail`
  ones about the buffer (`format_capacity_fail`, `format_dangling_*fail`, `format_spare_capacity_fail`) under both solvers,
  and reaches no verdict in 20 s for `format_symbolic_{bool,char}_*`. It passes `format_capacity_symbolic_*`.
- GOTO (`format_dangling_pass`, `Size::grow`, checks for uninitialised memory left out): `ASSERT !_3_overflow // attempt to add
  with overflow`, `self->len=_3`, `_4=_5 > _6`, `IF _4 == 0 THEN GOTO 1`, `_11=_10 * 2`, `_8=max(_9, _12)`, `_7=max(_8, 8)`,
  `self->capacity=_7`.
- Why the text is written twice: calling `Append` on the `Vec` itself, as for `write!`, is what std does, but each piece that
  has to grow a buffer costs ten claims and an object, and 8 runs of the older fixtures exceeded 120 s. A symbolic
  index into an object of a symbolic size, without the buffer of constant length, exceeds 60 s under Z3 for
  `format_width_symbolic_pass`.
- `oracle/format_options.rs` compares the text and now also the capacity of `format!` with std's: 7542678 comparisons agree,
  `write!` ones included.
- Rust fixtures, `testing_tool.py --timeout 120`, 3 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2676/2678, Z3 4.8.12
  2668/2669; 9 are pinned to Bitwuzla. `memrchr_rfind_pass` (both solvers) and `hash_set_growth_tombstone_fail`
  (`THOROUGH`) exceeded 120 s beside other jobs; alone they verify in 75 s, 89 s and 98 s. The driver writes the same MIR
  as master for each of the other 2618 fixtures. Unit tests: 995/995. Built with LLVM 18.1.3.
- Native oracle: 55/59 of the fixtures whose MIR changed agree. The undefined behaviour of `format_dangling_fail`,
  `format_dangling_literal_fail`, `format_spare_capacity_fail` and `string_write_dangling_fail` does not panic; Miri
  (nightly-2026-05-01, Tree Borrows for the third) reports it in all 4.
- Kani 0.69.0, on 12 of the new fixtures and `format_dangling_fail`: 6 agree, 2 of them with another message; the other 7
  (`format_capacity_{pass,fail}`, `format_capacity_symbolic_*`, `format_dangling_pass`, `format_spare_capacity_fail`, `format_symbolic_bool_pass`) give no
  verdict in 120 s.
- Mutation (Bitwuzla): each of 18 mutants fails a fixture. The first capacity: literal text not doubled, always counted, a
  limit of 8 or 17 for 16, doubled without a placeholder. The growth: no doubling, no least capacity, not to the needed
  length, a fill as one piece, the longest text. Also spare bytes that are initialised, wrong or missing digits, too
  little room for a sign or a `char`, `{:X}` as `{:x}`, and `{:?}` of text accepted.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB.
  No harness changes outcome.

| Outcome (per harness) | master `9fa69a314` | this PR |
|---|---|---|
| verdict matches Kani | 321 (39.7%) | 321 (39.7%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 39 (4.8%) | 39 (4.8%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: long texts are slower than before, as each byte is written alone: `{n:>500}` takes 3 s instead of 1 s, a
  literal of 1000 bytes 7 s instead of 1 s, `{n:>3000}` 47 s. Text of symbolic length still needs `--incremental-bmc`. Those of the matrix rows on `format!` remain.
- Next run: a removed entry's bucket taken by a new entry (`hash_map_bucket_reuse_fail`, esbmc#13681), a false proof; then
  user `Display` impls in `format!` (esbmc#13627).
## `Mutex` and `RwLock` on macOS increment

esbmc#13629: std implements both without futexes on macOS, and the driver knew only the futex functions. No irep2
extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 6): `mutex_forget_guard_*`, `rwlock_downgrade_*` and `rwlock_default_weak_*`. The second pair also needed Linux's
  `futex_wake_all`. `rwlock_read_while_write_fail` no longer names a module of Linux's std.
- macOS was checked from Linux: the pinned toolchain has `aarch64-apple-darwin`'s std
  (`rustup target add aarch64-apple-darwin`), so `runtime.rs` built with `--target aarch64-apple-darwin` and a `driver.rs`
  that adds the same option to `rustc_args` give the MIR of macOS. All 31 fixtures named `*mutex*` or `*rwlock*` have
  the expected verdict under Bitwuzla and Z3; before, those that lock were rejected. The change has not run on a Mac.
- Linux: the driver writes the same MIR as before for all but 7 of the 2491 older fixtures, those with a null `*mut ()`;
  they and the 31 pass under Bitwuzla 0.9.0 and Z3. Built with LLVM 18.1.3.
- Native oracle (Linux): `mutex_forget_guard_pass` and `rwlock_downgrade_pass` agree. The `_fail` ones deadlock, so the
  binary does not end; the same holds for `mutex_relock_fail`. Kani not run.
- Mutation (macOS MIR): `lock` that does not lock fails 4 fixtures; `unlock` that does not unlock 7; an `atomic_or`
  that stores nothing 9; a compare-exchange that stores nothing 9. A destructor that frees a locked mutex fails none:
  std leaks it on macOS only, which `--memory-leak-check` reports there.
- Kani suite (checkout `25d30eb`, 809 harnesses): the MIR differs for one, which rustc rejects before and after. No harness
  changes outcome.
- Coverage: no C++ line is added; the driver's is unmeasured.

## Vtable of raw pointers to `dyn` increment

A false proof, named by the increment on a vtable per trait: Rust requires a valid vtable in a raw pointer to a `dyn` as soon
as it is read, and the check looked only at references and boxes to a plain `dyn`. No irep2 extension, no FFI change and no
shared code.

- Fixtures (new, 18): those in the matrix row. `dyn_vtable_upcast_invalid_fail` is still `FAILED`, now at the read and not at a
  later call. Master proves each of the 10 new `_fail` ones about an invalid vtable.
- GOTO (`dyn_vtable_tail_pass`), absent on master: `ASSERT 0 || _15->vtable == 0 || _15->vtable == 8589934593 // read of an
  invalid value`: tag 1 with alignment 4 is `1 | 2 << 32`.
- Rust fixtures: `testing_tool.py --timeout 300`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2702/2702, Z3 4.13.3
  2693/2693; 9 are pinned to Bitwuzla. All but the last 4 ran before the last change to the check, which changes the GOTO
  program of no other fixture. Unit tests: 995/995. Built with LLVM 22.1.6.
- Miri (nightly-2026-05-01, Tree Borrows; inputs 0 and 1 for a `bool`, 42 for `_raw_symbolic_fail`): 19/19 agree with Rust's
  rules; the two `KNOWNBUG` ones are valid programs.
- Native oracle: 6/17 agree under both solvers, `dyn_vtable_transparent_fail` and the 5 `_pass` ones. The undefined
  behaviour of the other 11 does not panic. The oracle skips the `KNOWNBUG` ones.
- Kani 0.69.0: 5/17 agree. It does not check vtables, so it proves those 11, and it fails `dyn_vtable_tail_pass`
  because it places an unsized tail without its alignment, as for `struct_dyn_tail_*`.
- Mutation (Bitwuzla), each failing the fixtures named: raw pointers not checked by the driver 6 (`_raw_*_fail`, `_tail_raw_fail`,
  `_upcast_invalid_fail`), or on the C++ side 9; the address of a raw pointer checked `_raw_dangling_pass`; tails skipped 5
  (`_tail_*_fail`, `_rc_fail`, `_arc_fail`); the alignment ignored `_tail_pass`; raw pointers to a tail not checked
  `_tail_raw_fail`; a `Box` not checked `_tail_box_fail`; one concrete type left out 23, among them `_raw_pass`, and
  `_raw_option_pass`; a tag without alignment refused `_transparent_*`, or one with it `_transparent_pass`. One survives: a tag
  without alignment always accepted, since the tail is then read at a misaligned address, which is reported at its use.
- Coverage (gcov, Bitwuzla, these fixtures): 40 of 40 added C++ lines. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped): the GOTO program differs for two,
  `Drop/drop_after_move_closure_call.rs` and `Drop/drop_nested_boxed_dyn.rs`, which verify as on master under both solvers. The
  frontend rejects 39 (4.8%) and rustc 434 (53.6%), as in the table of the `format!` capacity increment; the harnesses with the
  same GOTO program were not run again.
- Limitations: those in the matrix row.
- Next run: a reference or `Rc` to a struct with a `dyn` tail read with other auto traits (the false alarm above); then derived `Debug` in `format!`
  (esbmc#13627) or `BTreeMap::range` over two leaves (esbmc#13657).
## Reuse of a hash table's bucket increment (esbmc#13681)

A false proof, named by the hash table growth and `format!` capacity increments. No irep2 extension, no FFI change, no
C++ change and no shared code, only `collections.rs`.

- Fixtures (new, 17, and `hash_map_bucket_reuse_fail`, now `CORE`): `hash_map_bucket_reuse_*` and `hash_set_bucket_reuse_*`. Master
  proves each of the 10 `_fail` ones, also `_address_fail` and `_usize_fail`, which have no `unsafe` code.
- GOTO (`hash_map_bucket_reuse_fail`): in `HashMap::insert`, `_5=contains_key::<u8>(_6, _7)`, `new=!_5`, `len=grow(self, 1, 1, new)`.
  In `relocate`, `IF moved == 0 THEN GOTO 3`, `3: IF new == 0 THEN GOTO 8`, `_10=slot->discriminant`, then for `Empty`
  `_12=mem::replace(slot, _13)`, `_11=place(_12)`, `FREE(_21->slot.0.pointer.pointer)`, `_22->slot=_11`.
- Why the box is freed: hashbrown takes the first free bucket in an order that depends on random keys, so for each removed
  entry there is a run in which the new one takes its place, where a use of the old pointer is undefined. Choosing the
  bucket arbitrarily instead finds the same bugs, but `hash_map_growth_removed_pass` then exceeds 120 s under Z3 (6 s on master).
- `oracle/run_oracle.py` knows a new mark, `esbmc-oracle: random hasher`: a `_fail` fixture is run until it panics at the reported
  line or a later one, and a passing one 10000 times.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), 4 jobs, after merging master `b589456d2`: Bitwuzla 0.9.0
  2701/2701, Z3 4.13.3 2690/2690; 11 are pinned to Bitwuzla, among them `hash_map_bucket_reuse_symbolic_*`. The driver writes the
  same MIR as master for each fixture without a hash table (2577). Unit tests: 995/995. Built with LLVM 22.1.6.
- Native oracle: 16/16 agree with Bitwuzla, the 9 `_fail` ones not pinned to it also with Z3. The two `KNOWNBUG` ones do not
  panic in 500 runs.
- Miri (nightly-2026-05-01, Tree Borrows, 30 seeds), before `_last_fail`, `_usize_fail` and the `KNOWNBUG` ones were added: 14/14 agree.
- Kani: not run on the fixtures. Its compiler panics on `RandomState::new`.
- Mutation (Bitwuzla): each of 8 mutants fails a fixture: every box replaced and not only the empty ones; `insert` that always or
  never counts as adding an entry; the same two for `entry` and `replace`; `reserve` or `shrink_to_fit` that does; no move when an
  entry is added.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB: 321
  (39.7%) match, 6 (0.7%) differ, 9 (1.1%) are resource-limited, the frontend rejects 39 (4.8%) and rustc 434 (53.6%), as in the
  table of the `format!` capacity increment. No harness uses a hash table.
- Coverage: no C++ line is added; the runtime's is unmeasured.
- Limitations: those in the matrix row.
- Next run: user `Display` impls in `format!` (esbmc#13627).
## `Vec::splice`, `String::retain` and `String::replace_range` increment

No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 28): `vec_splice_*` (14), `string_retain_*` (6), `string_replace_range_*` (5), `user_simd_contains_*` and
  `user_str_searcher_fail`. Removed: `unsupported_vec_splice` and `unsupported_string_replace_range`, which now verify. Master
  rejects those of the first three groups but `string_retain_user_guard_fail`, which it verifies correctly.
- Models by name: `simd_contains` and `StrSearcher::new` were matched by path alone, without the crate. Master proves
  `user_simd_contains_fail`, fails `user_simd_contains_pass` and crashes on `user_str_searcher_fail`.
- GOTO (`string_retain_stateful_pass`, in the guard's `drop`): `_2=_1->idx - _1->del_bytes`, `_3=&_1->s->vec`,
  `Vec::<u8>::set_len(_3, _2)`. In `move_tail` (`vec_splice_pass`): `do_reserve_and_handle`, `ASSERT ((unsigned long int)src & 3)
  == 0 // copy of a misaligned pointer`, the same for `dst`, `ASSERT count <= 2305843009213693951`, `memmove(dst, src, count * 4)`.
- Rust fixtures: the new ones under Bitwuzla 0.9.0 and Z3 4.8.12: 28/28 each. All, `testing_tool.py --timeout 120`, 4 jobs,
  before the check of the crate was added: Bitwuzla 2683/2685, Z3 2676/2676 (9 are pinned to Bitwuzla). `memrchr_rfind_pass` and
  `hash_set_growth_tombstone_fail` (`THOROUGH`) exceeded 120 s beside other jobs and pass afterwards in 74 s and 98 s. Unit tests: 995/995. Built with LLVM 18.1.3.
- The driver writes the same MIR as master's for every older fixture that it lowers.
- Native oracle: 24/28 agree. The two `_oob_fail` fail the same check, but the panic names the library's line; the undefined
  behaviour of the two `_dangling_fail` does not panic, and Miri reports a dangling pointer for both. Kani 0.69.0: 13/28 agree, 5 fail
  at another line or with another message, and 10 have no verdict in 120 s, 4 of them because its macros do not compile in a crate
  with a `mod std`.
- Mutation (Bitwuzla), each failing at least 2 fixtures: `idx + del_bytes`, the operands swapped, a guard that does nothing, no
  body for the guard, no `vec::splice`. Without the check of the crate, `string_retain_user_guard_fail` reads SUCCESSFUL.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.

## User `Display` and `Debug` impls increment

Part of esbmc#13627. `format!`, `to_string` and `write!` to a `String` rejected a value whose type has its own `Display`,
`Debug` or radix impl. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 32): `format_user_*` (16), `string_write_user_*` (6), `to_string_user_*` (4) and 6 rejections. Removed: `unsupported_format_user_display` and `unsupported_write_user_display`, which now get a verdict
  (`format_user_assert_*`, `string_write_user_assert_*`). `unsupported_box_error_to_string` is rejected at another place.
- GOTO (`string_write_user_error_pass`): `_59=esbmc::format::display::<Even>(_65, _64, _66, _67)`, `_68=_59.discriminant`,
  `IF _68 == 0 THEN GOTO 18`, `GOTO 19`, where 18 writes the next text and 19 is the end.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 2714/2714, Z3 4.8.12
  2705/2705; 9 are pinned to Bitwuzla. `memrchr_rfind_pass` exceeded 120 s beside other jobs with Bitwuzla and passes
  alone. The driver writes the same MIR as master for 2662 of the 2682 older fixtures; the others are 19 `string_write_*` and
  the rejection above. Unit tests: 995/995. Built with LLVM 18.1.3.
- Native oracle: 24/26 agree. `to_string_user_error_fail` panics with the same message at a line of alloc. The undefined
  behaviour of `string_write_user_dangling_fail` does not panic; Miri reports it.
- Kani 0.69.0: 11/26 agree, 3 of them with another message (`format_user_error_fail`, `to_string_user_error_fail`,
  `string_write_user_dangling_fail`); the other 15 give no verdict in 120 s.
- Mutation (Bitwuzla): each of 15 mutants fails a fixture: an `Err` that does not end the text, that `format!` or `to_string`
  ignores, or that `write!` does not return; options dropped for the impl, or for a type of core called from it; `pad` without a
  width; `{:x}` as `{}`; `write_str` that writes nothing; wrong `width`, `align` or `alternate`; `Debug` as `Display`; another
  first capacity; a precision accepted.
- Kani suite (Kani checkout `25d30eb`, 809 harnesses, 319 dropped): the MIR differs for one, a `derive(Debug)` enum without
  fields in `FmtDerive/derive_debug.rs`, which was rejected and now verifies under both solvers.

| Outcome (per harness) | master `b589456d2` | this PR |
|---|---|---|
| verdict matches Kani | 321 (39.7%) | 322 (39.8%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 39 (4.8%) | 38 (4.7%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- The master column is that of the previous increments; only the harnesses with another MIR were run again.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A symbolic integer that also selects the text takes minutes. A `#![no_std]` crate that
  calls `core::fmt::Display::fmt` itself, and `to_string` of a `Box` or `Rc` of such a type, are rejected.
- Next run: derived `Debug` of types with fields (`debug_struct_field1_finish` and the like), then a precision and floats.

## Ranges across `BTreeMap` nodes increment (esbmc#13657)

`range` compares pointers to leaf nodes to find its end. For two different nodes that comparison failed the
same-object assertion, a false alarm from 12 entries on. No irep2 extension, no shared code; FFI: `offset_from` has a
variant 3, and `same_address` is the comparison after its variants 2 and 3.

- Fixtures (new, 8): `github_13657_{pass,fail}`, `btree_map_range_nodes_{pass,fail}`, `btree_map_range_enum_pass`,
  `ptr_eq_moved_map_fail`, `ptr_eq_wrapping_null_{pass,fail}`.
- GOTO (`github_13657_pass`), `_30` and `_32` pointing to the two leaves:
  `ASSERT SAME-OBJECT(_30, _32) || _30 == 0 || _32 == 0 || VALID_OBJECT(_30) && POINTER_OFFSET(_30) == 0 &&
  VALID_OBJECT(_32) && POINTER_OFFSET(_32) == 0`, the same as `ASSUME`, then `ASSIGN _25=(SAME-OBJECT(_30, _32) ||
  _30 == 0 || _32 == 0) && (unsigned long int)_30 == (unsigned long int)_32`.
- With the addresses alone, as for `ptr::eq` until now, `btree_map_range_nodes_pass` ran out of memory: symex did not fold
  the comparison, so the loop over the range had no constant bound.
- Native oracle: 7/8 agree with Bitwuzla's and with Z3's counterexamples. The other, `ptr_eq_moved_map_fail`, pins a result
  Rust leaves open, as `ptr_eq_moved_local_fail` does: here the two maps have different addresses. Miri runs the
  `github_13657_*` and `btree_map_range_nodes_*` ones without undefined behaviour, with the expected panics.
- Kani 0.69.0: no verdict in 200 s on `github_13657_*` and `btree_map_range_nodes_fail` (`unwind(13)`); it gives the opposite
  verdict on `ptr_eq_wrapping_null_*`, where the native run decides that the address is 0. The other three were not run.
- Mutation (Bitwuzla): the extents of the matrix row on two objects instead of offset 0 fail `btree_map_range_enum_pass`;
  every type of the module taken as a node makes `ptr_eq_moved_map_fail` verify; the addresses without the care for
  one that wrapped to 0 make `ptr_eq_wrapping_null_fail` verify (under Z3 too). Master fails the first five.
- Rust fixtures, `scripts/ci/rust_regressions.sh`: Bitwuzla 0.9.0 2783/2783, Z3 4.8.12 2772/2772 (11 are pinned to
  Bitwuzla). Unit tests: 995/995. Built with LLVM 18.1.3.
- Coverage: unmeasured.
- Limitations: comparing two maps whose values are raw pointers stops with an internal compiler error, as on master
  (esbmc#13705, fixed below).

## Derived `Debug` increment

Part of esbmc#13627. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 52): those in the matrix row. Removed: `unsupported_format_derived_debug` and
  `unsupported_formatter_debug_struct`, which now verify. `unsupported_box_error_to_string` is rejected one call deeper.
- GOTO (`github_13627_derived_pass`, `DebugTuple::write_field::<&i32>`): `_3=Formatter::alternate(_4)`, `IF _3 == 0 THEN
  GOTO 5`, `write_literal(_28, _8)`, `f=Formatter::deeper(_29)`, `_12=debug_value::<&i32>(value, _13)`; the field is a `signed int * *`.
- A false proof found in review, before the PR was ready: a builder used again after `finish` starts a `PadAdapter` that does
  not follow a newline (`format_builder_reused_*`).
- Short pieces of constant length are pushed byte by byte after one `reserve`, not copied: `copy_nonoverlapping` compares the
  addresses of two objects. `format_derived_struct_pass` takes 7 s under Z3 instead of over 100 s.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2835/2835, Z3 4.13.3
  2824/2824; 11 are pinned to Bitwuzla. `btree_map_remove_pass` and `hash_set_growth_tombstone_fail` (Bitwuzla) and
  `memrchr_rfind_pass` (Z3) exceeded 120 s beside other jobs and pass afterwards, in 29 s, 109 s and 54.2s. Under Bitwuzla,
  the fixtures whose MIR the review's fix does not change ran before it. Unit tests: 995/995. Built with LLVM 22.1.6.
  The MIR is that of master for 2609 older fixtures, and differs for the 26 `format_user_*`, `string_write_user_*` and
  `to_string_user_*` ones.
- Native oracle: 74/76 agree, 48/48 of the new ones. The others are `string_write_user_dangling_fail` and
  `to_string_user_error_fail`, as on master. `oracle/format_options.rs`: 7542678 comparisons agree.
- Kani 0.69.0, on 9 of the new fixtures: 4 agree (`format_derived_capacity_*` before its last change, `format_derived_enum_symbolic_*`), 5
  have no verdict in 100 or 120 s. The other 39 were not run.
- Mutation (Bitwuzla): 26 of 27 mutants fail a fixture. The other drops the check that a cast temporary is used once; the
  program is then still rejected, as a local of type `&dyn Debug` is.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped): the MIR differs for the two harnesses of
  `FmtDerive/derive_debug.rs`. `structs` was rejected; both verify under both solvers.

| Outcome (per harness) | master `8c321d7bc` | this PR |
|---|---|---|
| verdict matches Kani | 322 (39.8%) | 323 (39.9%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 38 (4.7%) | 37 (4.6%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- The rejections of both columns were measured; the other rows of master are those of the user `Display` increment, and only the
  harnesses with another MIR were run again.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A symbolic integer field with text after it takes over 100 s under Z3.
- Next run: `{:?}` of text and `char` (escapes) and `debug_list`, which most derived impls need; then a precision and floats.

## Pointers compared by std for the crate increment (esbmc#13705)

`Lower::identity` walked up the callers named `eq` or `ne` and accepted a comparison of two objects only if it reached the
crate. A closure on the way stopped the driver with an internal compiler error, as it has no name (`BTreeMap`'s `==`,
`contains`, `dedup`), and another function, such as `equal` of slices, gave a false alarm (`==` of two `Vec`s, arrays or
`VecDeque`s, `starts_with`). It now asks only for the name of the function that compares. No irep2 extension, no shared code,
no FFI change.

- Fixtures (new, 7): `github_13705_{pass,fail}`, `pointer_elements_eq_{pass,fail}`, `pointer_elements_past_end_fail`,
  `pointer_elements_dangling_fail`, `pointer_elements_dedup_pass`.
- GOTO (`pointer_elements_eq_fail`), in `eq` of `*const u8`: `ASSERT SAME-OBJECT(_3, _4) || _3 == 0 || _4 == 0 ||
  VALID_OBJECT(_3) && (unsigned long int)(POINTER_OFFSET(_3)) < rust_extent[POINTER_OBJECT(_3)] && VALID_OBJECT(_4) &&
  (unsigned long int)(POINTER_OFFSET(_4)) < rust_extent[POINTER_OBJECT(_4)]`, the same as `ASSUME`, then
  `ASSIGN _0=(SAME-OBJECT(_3, _4) || _3 == 0 || _4 == 0) && (unsigned long int)_3 == (unsigned long int)_4`.
- The driver's output is the same as on master for the other fixtures and for the 5416 crates of `scripts/vrs/`.
- Native oracle: 5/7 agree with Bitwuzla's and with Z3's counterexamples. The other two, `pointer_elements_past_end_fail` and
  `pointer_elements_dangling_fail`, pin a result Rust leaves open: natively the addresses are equal, so the crate's own
  assertion on that line fails instead of ESBMC's. Miri was not run.
- Kani 0.69.0: agrees on `pointer_elements_eq_{pass,fail}` and `pointer_elements_dedup_pass`; verifies the two that pin an open
  result, as its layout keeps the addresses apart; not run on `github_13705_*`: it had no verdict in 60 s on the program of
  esbmc#13705 (`unwind(5)`).
- Mutation (both solvers): without `eq` in the list, `github_13705_pass`, `pointer_elements_eq_{pass,fail}` and
  `pointer_elements_dedup_pass` fail; two objects accepted without their extents fail `pointer_elements_past_end_fail` and
  `pointer_elements_dangling_fail`. Master fails all but `pointer_elements_dangling_fail`.
- Rust fixtures, `scripts/ci/rust_regressions.sh`: Bitwuzla 0.9.0 2790/2790, Z3 4.8.12 2779/2779 (11 are pinned to
  Bitwuzla). Four of them (`memrchr_rfind_pass` under both solvers, `btree_map_remove_pass` and `chars_count_nondet_*` under
  Z3) exceeded 120 s beside a build and passed when run again, in 19 to 72 s, as on master. Unit tests: 995/995. Built with
  LLVM 18.1.3.
- Coverage: unmeasured; no C++ line is added.
- Limitations: `dedup` of a `Vec` of raw pointers needs `--incremental-bmc`: plain BMC gives no verdict in 60 s, while it does
  for integers.

## Struct fields of unions increment

`union_fields` admitted only scalars and arrays of integers. It now admits what `integer_data` accepts: arrays, tuples, structs and
unions of integers that the frontend lays out as rustc does. Skipped before because ESBMC did not track uninitialised bytes, so a read
of padding would have verified. No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 38): those in the matrix row.
- GOTO (`uninit_union_padding_store_fail`), `i` for `arbitrary$21 - (unsigned long int)(POINTER_OFFSET((unsigned char *)(&v)))`:
  `ASSIGN v.padded=_3`, then `ASSIGN rust_uninit=rust_uninit || arbitrary$22 && i < 4 && !(i - 0 < 1 || i - 2 < 2)`, and the same condition
  for `rust_tracked_object` and `rust_tracked_offset`.
- Rust fixtures, `testing_tool.py --timeout 120`, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0
  2889/2889, Z3 4.8.12 2878/2878; 11 are pinned to Bitwuzla. `hash_set_growth_tombstone_fail` exceeded 120 s beside other jobs and passes
  alone in 107 s. The older ones ran before `mem::swap` and
  `MaybeUninit` were handled in a crate with a padded union; the final build gives the same GOTO program for all 2851 of them. Unit
  tests: 995/995. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `0486a02fa` for the older fixtures.
- Miri (pinned toolchain): agrees on all 33 fixtures with a verdict.
- Native oracle: 17/17 agree with Bitwuzla's counterexamples, 4/4 of the `_fail` ones with Z3's. The other 16, `uninit_*_fail`, read padding,
  which a native run does not report. Kani 0.69.0, without `-Z uninit-checks`: 17/17 agree.
- Mutation (both solvers): each of 17 mutants fails a fixture.
- Coverage (gcov, Bitwuzla, the new fixtures and `uninit_stack_union_fail`): 77 of 77 added C++ lines. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped): the driver's output differs only for the 7
  harnesses of `Uninit/fixme_union_copy_padding.rs`. 5 now match under both solvers; `copy_of_constant` and `copy_by_transmute` stay
  rejected.

| Outcome (per harness) | master `0486a02fa` | this PR |
|---|---|---|
| verdict matches Kani | 323 (39.9%) | 328 (40.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 37 (4.6%) | 32 (4.0%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- The rejections of both columns were measured; the other rows of master are those of the derived `Debug` increment.
- Limitation, a wrong SUCCESSFUL: a copy of an enum keeps the padding of its payload, so a raw read of that padding is not reported, as
  on master for `Option<Padded>` without a union. Bytes that are padding in every field of a union are now also such padding.
- Next run: that limitation (padding of the active variant), or `extern` functions, which stop 8 harnesses of the Kani suite.
## `{:?}` of text and `char` increment

Part of esbmc#13627. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 27): those in the matrix row. Removed: `unsupported_format_debug_text` and `unsupported_format_derived_text`,
  which now verify.
- GOTO (`format_debug_char_any_pass`): `in_escaped_range` is `_4=127 <= c`, `_5=c <= 160`, `_3=_4 && _5`, `found=found || _3` for each
  of the 905 ranges, `c` an `unsigned int`; `escape_unicode` keeps `ASSERT _21 // attempt to shift right with overflow` and
  `ASSERT _40 // index out of bounds` before `(*out)[_35]=_10`.
- A binary search in a table took 0.3 s under Bitwuzla and over 55 s under Z3 for a symbolic `char`; a `match` took symex 7 s.
- `write!` appends digits and escapes with one `reserve` and a write for each byte, not a copy for each length. The verdicts of the
  `string_write_*`, `format_derived_*` and `format_user_*` fixtures are the same, in 162 s instead of 208 s in total.
- `oracle/format_options.rs`: 14294248 comparisons of text and capacity with std agree, with every `char` alone, doubled and
  inside text, and every text of up to 5 of 8 characters.
- Rust fixtures, `testing_tool.py --timeout 120`, 4 jobs, `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2867/2867, Z3 4.8.12 2854/2854;
  13 are pinned to Bitwuzla. The formatting fixtures (176 and 172) ran again after a cleanup from review, and the new ones after
  two of the pairs changed. Unit tests: 995/995. Built with LLVM 18.1.3.
- Native oracle, on the new fixtures: 26/26 agree with Bitwuzla's counterexamples, 24/24 with Z3's.
- Kani, on the new fixtures (`unwind(26)`, 40 for `string_write_debug_text_pass`): 12/26 agree, 14 have no verdict (120 s, or
  CBMC runs out of memory).
- Mutation (Bitwuzla): each of 21 mutants fails a fixture: a wrong letter, quote, hex case, digit count, range bound or decoded character;
  an escaped character kept; the ranges ignored; a width applied; growth byte by byte; no `reserve`; room too small.
- Kani suite (`oracle/adapt_kani.py --memlimit 3g`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped), both columns measured in full;
  every harness has the same outcome:

| Outcome (per harness) | master `9ec1d7589` | this PR |
|---|---|---|
| verdict matches Kani | 323 (39.9%) | 323 (39.9%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 37 (4.6%) | 37 (4.6%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- The rejected ones by folder: `ForeignItems` 8, `Uninit` 8, `FunctionSymbols` 4, then at most 2 each. No harness needs `{:?}` of
  text; this increment was chosen because most derived `Debug` impls do.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `debug_list` (`{:?}` of arrays, slices and `Vec`), or `extern` functions, the largest group of rejected harnesses.

## `BTreeMap::values_mut` increment

`*v ^= x` through `values_mut`, `iter_mut` or `range_mut` lowers as before (`ASSIGN *v=*v ^ _33;`), but symex lost the length and
the parent of the node, and the loop did not end. The fix is in `goto_symex_statet::pin_symbolic_updates`; the driver, the FFI and
irep2 are unchanged.

- Fixtures (new, 2): `btree_map_values_mut_{pass,fail}`. In C: `pin_nested_update{,_fail}`, `pin_nested_update_chain`.
- Mutation: master has no verdict on any of the 5 in 20 s or
  40 s. With overwritten updates kept, `pin_nested_update_chain` has none in 40 s. Without the check that the pinned name is a
  symbol, 220 Rust fixtures fail.
- Native oracle: 2/2 agree, the passing one on all 256 inputs. Kani and Miri not run.
- Rust fixtures: Bitwuzla 0.9.0 2853/2853, Z3 4.13.3 2842/2842 (11 are pinned to Bitwuzla). Unit tests: 995/995. Built with
  LLVM 18.1.3.
- `regression/esbmc` 4727 tests and `regression/esbmc-cpp` 3668: 19 and 9 fail, the same as on master; 16 of
  the 19 need Boolector, which this build does not have.
- Coverage: unmeasured.

## Low bits of an address of known alignment increment (PR vrs/fold-address-low-bits)

`align_offset` masks the integer of an address. The simplifier folds `(p + k) & -A`, `(p + k) & m` and `(p + k) % A` for an address
in an object whose base the address model puts on a multiple of A (`object_base_alignment`), so the parts `align_to` returns have
constant lengths and a loop over one ends. Shared code (`src/util/expr/expr_simplifier.cpp`); no irep2 extension, no driver change.

- Fixtures (new, 7): `align_to_loop_{pass,fail}`, `align_offset_loop_{pass,fail}`, `align_offset_unaligned_fail`,
  `string_from_utf16le_lossy_{pass,fail}`; in C (11) `regression/esbmc/address_low_bits_*`.
- VCC (`align_offset_unaligned_fail`, alignment 1, not folded): `aligned_address == ((unsigned long int)(&b[0]) + 1 &
  0xFFFFFFFFFFFFFFFE)`, then `byte_offset == aligned_address - (unsigned long int)(&b[0])`.
- Native oracle: 7/7 agree with Bitwuzla's and with Z3's counterexamples.
- Kani 0.69.0 (CBMC 6.11.0): agrees on 5; `string_from_utf16le_lossy_pass` ran out of memory or of 110 s; it verifies
  `align_offset_unaligned_fail`, as CBMC puts every object on an aligned address, while the native run panics.
- Mutation (both solvers): master has no verdict on `align_to_loop_*`, `string_from_utf16le_lossy_*` and `address_low_bits_loop*`.
  Every alignment taken as known makes `align_offset_unaligned_fail` and three C tests SUCCESSFUL; the offset in the object
  ignored fails `align_offset_loop_pass` and `align_to_loop_pass`. No mutant was found for `align_offset_loop_fail`.
- Without simplification (`--no-simplify`) the solvers give the same verdicts on five of the C tests.
- Merged with master `4845db6e5`: Rust fixtures, Bitwuzla 0.9.0 3414/3414, Z3 4.8.12 3394/3394 (20 are pinned to Bitwuzla).
  Unit tests: 1025/1025. `regression/esbmc` (Bitwuzla): 4885 of 4951 pass and 46 are skipped. Of the other 20, 15 need Boolector,
  which was not built, and 5 fail with master's `expr_simplifier.cpp` too. Built with LLVM 20.1.2.
- Coverage: unmeasured.
- Limitations: nothing is folded under `--ir`, for CHERI, or for an address of unknown alignment.

## `{:?}` of lists and sets increment

Part of esbmc#13627, named next by the derived `Debug` increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 53): those in the matrix row. Removed: `unsupported_format_debug_list`, which now verifies.
- GOTO (`format_debug_list_pretty_pass`, `DebugInner::write_entry::<&[bool; 1]>`): `_3=Formatter::alternate(_4)`, `IF _3 == 0 THEN GOTO 6`,
  `IF _5 == 0 THEN GOTO 1` on `has_fields`, `1: write_literal(_23, _7)` with `{ 10 }`, `2: f=Formatter::deeper(_24)`,
  `_11=debug_value::<&[bool; 1]>(entry, _12)`, and on `Err` a `GOTO 8` past the `,\n`; `6:` writes `, ` if `_18=self->has_fields`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), `CORE`, `KNOWNBUG` and `THOROUGH`: Bitwuzla 0.9.0 2903/2903, Z3 4.8.12
  2890/2890; 13 are pinned to Bitwuzla, 2 of them new. Unit tests: 995/995. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `0486a02fa` for the 2850 older fixtures and the 809 harnesses of the Kani suite
  (`oracle/adapt_kani.py`, Kani checkout `25d30eb`, 319 dropped), so no harness changes outcome.
- Native oracle: 48/48 agree with Bitwuzla's counterexamples, 23/23 with Z3's.
- Kani 0.69.0 (`unwind(26)`, 34 for `format_derived_list_pass`, whose text of 28 bytes Kani's `memcmp` compares in a loop): 32/48 agree, 16
  have no verdict in 100 s, none differs.
- Mutation (Bitwuzla): each of 17 mutants fails a fixture.
- After the merge of `{:?}` of text (#13782), lists of text and `char` verify too: `format_debug_list_text_{pass,fail}`. Both
  agree with the native oracle under both solvers, and both change verdict if the driver asks for no escapes. Kani 0.69.0
  (`unwind(40)`) fails the same assertion of the `_fail` one and runs out of memory (9 GB, beside other jobs) on the `_pass` one.
  A `Vec<String>` of two elements runs out of memory (3 GB under Bitwuzla, 6 GB under Z3).
- With master `3e11afdb5` merged, which has `esbmc::loop_invariant` and the padding of structs and enums, `CORE`, `KNOWNBUG` and
  `THOROUGH`: Bitwuzla 0.9.0 3049/3049, Z3 4.8.12 3033/3033; 16 are pinned to Bitwuzla. Unit tests: 997/997. Native oracle: 50/50 with
  Bitwuzla, 48/48 with Z3.
- Coverage: no C++ line is added; the driver's and the runtime's are unmeasured.
- Limitations: those in the matrix row.
- Next run: `debug_map`, for `{:?}` of `BTreeMap`, then of `HashMap` and `HashSet` in their arbitrary order; or `extern` functions, which
  stop the most harnesses of the Kani suite.

## Padding of structs and enums increment

A false proof, named by the increment on struct fields of unions: a copy of an enum kept the padding of its payload, and
outside of unions no padding was tracked at all, so `unsafe` code that reads it verified. No irep2 extension and no shared code.
FFI: `rust_type_infot::is_bucket`, set for the runtime's `Slot`.

- Fixtures (new, 58): `uninit_enum_padding_*`. Master reads SUCCESSFUL on 28 of the 29 `_fail` ones; `_full_fail` fails an
  assertion on both.
- GOTO (`uninit_enum_padding_none_fail`), after `ASSIGN x={ .discriminant = 0 }`, with `i` for
  `arbitrary$18 - (unsigned long int)(POINTER_OFFSET((unsigned char *)(&x)))`:
  `ASSIGN arbitrary$19=arbitrary$19 && i < 8 && !(i - 0 < 4 || (unsigned int)x.discriminant == 1 && i - 4 < 4)`, then
  `ASSIGN rust_uninit=rust_uninit || arbitrary$19`; the read asserts `!(rust_uninit && ... < 1)`, `read of uninitialised memory`.
- Only types whose padding a pointer cast or a union exposes are tracked. Tracking every type of such a crate took
  `hash_set_growth_tombstone_pass` from 9 s to over 90 s; it now takes 8 s.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), with master `0198c2a01` merged: Bitwuzla 0.9.0 2995/2995,
  Z3 4.13.3 2981/2981; 14 are pinned to Bitwuzla. Those with `unsafe` code or a loop invariant ran on the merged build; the others ran
  before, on builds that give the same GOTO programs. `regression/loop-invariants` passes under Bitwuzla.
  Unit tests: 997/997. Built with LLVM 18.1.3.
- Miri (nightly-2026-05-01): agrees on all 58. Of 400 bytes read from copies of random structs and enums, nested up to 3 deep,
  ESBMC and Miri agree on each (204 initialised, 196 not); 15 more were rejected for their layout.
- Native oracle: 30/58 agree. The other 28, `_fail`, read padding, which a native run does not report.
- Kani 0.69.0 with `-Z uninit-checks`, on the first 50 fixtures: 15 agree, 34 have no verdict, as its check does not support their
  enums, and it alarms on `_raw_slice_pass`, counting the borrow of a slice as a read of all of it, which Miri does not.
- Mutation (both solvers): 14 of 17 mutants fail a fixture. Two of the others change no verdict, only speed (a niche tag not
  counted as data, a cast from a wrapper such as `UnsafeCell` taken to expose padding). The third ignores the target type of a
  cast: rustc's null check of the pointer is a cast from that type.
- Coverage (gcov, Bitwuzla, the new fixtures and three others): 194 of 194 added C++ lines. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py --timeout 30 --memlimit 3g -j 4`, Kani checkout `25d30eb`, 809 harnesses, 319 dropped),
  Bitwuzla, both columns measured in full:

| Outcome (per harness) | master `7004afa10` | this PR |
|---|---|---|
| verdict matches Kani | 328 (40.5%) | 328 (40.5%) |
| verdict differs | 6 (0.7%) | 6 (0.7%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 32 (4.0%) | 32 (4.0%) |
| rejected by rustc | 434 (53.6%) | 434 (53.6%) |

- Limitations: those in the matrix row and the first two under Open limitations.
- Next run: `extern` functions, which stop 8 harnesses of the Kani suite.

## `esbmc::loop_invariant` increment

The driver emits `Op::LoopInvariant` with the closure and a reference to a copy of its environment, since MIR ends the
original's lifetime before the loop. The lowering calls the closure and passes the result to `__ESBMC_loop_invariant`. With an
invariant option on, a loop's blocks are contiguous and its back edges share one jump; without one, nothing changes. No irep2
extension.

Shared code (`goto_loop_invariant.cpp`): a loop that may free memory, or under `--memory-leak-check` allocate it (esbmc#13817),
register an `atexit` handler or move the uninitialised byte the frontend follows, keeps only its base case. The havoc names the
whole object instead of `&a[k]`.

- Fixtures (new): 21 `loop_invariant_*`, `unsupported_loop_invariant_{fn,write}`; in `regression/loop-invariants`,
  `github_13817*` (5), `index_havoc{,_fail}`, `loop_atexit_fail`, `loop_local_array`.
- GOTO (`loop_invariant_count_pass`): `FUNCTION_CALL: invariant$29=rust::main::{closure#0}(const#28)` precedes the base case's
  `ASSERT invariant$29`, the `ASSUME` after the havoc and the inductive step's `ASSERT`.
- Native oracle: agrees on all with a verdict but `loop_invariant_{free,uninit}_fail`, undefined behaviour with no panic; Miri
  reports both. An invariant that is not inductive shows only in Kani.
- Kani 0.69.0 (`-Zloop-contracts`): agrees on `loop_invariant_{count,nested,element,continue,helper}_{pass,fail}`, `raw_pass`,
  `unread_pass`, `base_fail` and `step_fail`. It does not verify `dedup_pass`, as its inferred write set
  rejects the writes, and runs out of memory (15 GB, beside other jobs) on `binary_search_pass`, which it verifies without the
  invariant (`unwind(6)`, at most 16 elements). It has no check for `uninit_fail`.
- Mutation (both solvers): master's shared pass fails `loop_invariant_{element_pass,element_unknown,raw_pass,free_fail,uninit_fail}`
  and all the new C tests but `index_havoc_fail`; MIR's block order fails `loop_invariant_nested_*`; separate back edges fail
  `loop_invariant_continue_pass`; accepting writes fails `unsupported_loop_invariant_write`.
- Rust fixtures, `scripts/ci/rust_regressions.sh`: Bitwuzla 0.9.0 2874/2874, Z3 4.8.12 2862/2862 (12 are pinned to Bitwuzla).
  Unit tests: 995/995. Built with LLVM 18.1.3.
- Coverage: unmeasured.

## `extern` functions increment

Named next by three earlier increments. The driver lowers a call as assignments of `Op::Nondet`.
No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 40): 22 `extern_fn_*`, 18 `unsupported_extern_fn_*`. Removed: `unsupported_extern_fn_call`, whose call now lowers.
- GOTO (`extern_fn_static_order_fail`), the call of `update`: `ASSIGN FIRST=NONDET(unsigned char)`,
  `ASSIGN SECOND=NONDET(signed short int)`, `ASSIGN _3=(unsigned char)(NONDET(_Bool))`. A reference argument (`extern_fn_ref_fail`) is
  read through: `ASSIGN const#14=*const#13`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3034/3034, Z3 4.13.3 3020/3020; 14
  are pinned to Bitwuzla. With master `2e8268ed2` merged, the 40 new ones and the 55 of that merge ran again on the final build: all pass.
  Unit tests: 997/997. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `2e8268ed2` for its 3048 fixtures.
- Native oracle, which now defines each `extern` function: 18/22 agree, with the counterexamples of either solver. The other 4,
  `extern_fn_{freed_ref,uninit_ref,uninit_arg,invalid_ref}_fail`, are undefined behaviour with no panic; Miri (nightly-2026-05-01) reports
  all 4 and accepts `extern_fn_freed_ref_pass`.
- Kani 0.69.0, on a copy with the same definitions: 16/22 agree. It fails `freed_ref_fail` at the read inside the definition, does not
  check the other 3 above, and does not compile the 2 variadic ones, as the copy defines no variadic function.
- Mutation (both solvers): each of 15 mutants fails a fixture. A 16th, no copy of an argument passed by value, changed no verdict, as MIR
  reads it into a temporary first; that copy was removed.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses): the driver's output differs for 9, all in `ForeignItems`.
  4 now get a verdict, under both solvers, and it is not Kani's: `fixme_varadic`, `void_return/check_void_{no_args,with_arg}` assert what a
  C library computes, which the adaptation does not link, and `missing_fn_fail` expects Kani's failure on any function without a body, though
  its assertion holds for every result. Conversion only:

| Outcome (per harness) | master `c7d7488f5` | this PR |
|---|---|---|
| lowered | 345 (42.6%) | 349 (43.1%) |
| rejected by the frontend | 32 (4.0%) | 29 (3.6%) |
| rejected by rustc | 432 (53.4%) | 431 (53.3%) |

- One harness moved from rustc to the frontend: a pointer to an `extern` function made rustc abort.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. Two `extern` calls with equal arguments may return different values.
- Next run: `&mut T` and `*mut T` arguments, whose pointee the call may write; the C sources of `extern` functions need mixed-language
  input, which the frontend rejects.

## `&mut` arguments of `extern` functions increment

Named next by the previous increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 30): 18 `extern_fn_mut_*`, 12 `unsupported_extern_fn_mut_*`. Removed: `unsupported_extern_fn_mut_pointer`, which now lowers.
- GOTO (`extern_fn_mut_struct_fail`), the call of `move_to`: `ASSERT const#17->on <= 1` (`read of an invalid value`),
  `ASSIGN const#19=*const#17`, one nondet value per field (`ASSIGN const#21=NONDET(signed int)`,
  `ASSIGN const#22=(unsigned char)(NONDET(_Bool))`), `ASSIGN const#26={ .tag=const#20, .x=const#21, .on=const#22, .xs=const#25 }`,
  `ASSIGN *const#17=const#26`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3117/3117, Z3 4.8.12 3101/3101; 16 are
  pinned to Bitwuzla. `memrchr_rfind_pass` (Bitwuzla) and `chars_count_nondet_fail` (Z3) passed 120 s beside other jobs and pass in 65 s and
  31 s on a quieter machine. Unit tests: 997/997. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `1550d99d5` for the 3087 older fixtures.
- Native oracle, whose `extern` definitions now write through `&mut`: 15/18 agree, with the counterexamples of either solver. The other 3,
  `extern_fn_mut_{freed,padding,uninit}_fail`, are undefined behaviour with no panic; Miri (nightly-2026-05-01) reports all 3.
- Kani 0.69.0, on a copy with the same definitions: 15/18 agree. It fails `freed_fail` at the read inside the definition and does not check
  the other 2 above.
- Mutation (both solvers): each of 15 mutants fails a fixture.
- Miri, under both aliasing models, accepts a callee that keeps a `&mut` and writes through it in a later call, after the crate has read the
  value in between. That is why the frontend states the assumption in its warning.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses): the driver's output differs for one, `ForeignItems/main`,
  which now fails under both solvers although Kani expects success: it asserts what a C library computes, which the adaptation does not
  link. Conversion only:

| Outcome (per harness) | master `1550d99d5` | this PR |
|---|---|---|
| lowered | 347 (42.9%) | 348 (43.0%) |
| rejected by the frontend | 29 (3.6%) | 28 (3.5%) |
| rejected by rustc | 433 (53.5%) | 433 (53.5%) |

- The rejected ones by folder: `ForeignItems` 4, `FunctionSymbols` 4, `Uninit` 3, then at most 2 each. By first diagnostic: call 9,
  transmute in the crate 5, local type 2, `fn` pointer comparison 2, pointer to an `extern` function 2, argument of an `extern` function 2,
  `unsafe` call 2, constant 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: pointers to `extern` functions (2 harnesses), then `*mut T` arguments, which a callee may keep and use to reach the whole object.
## `{:?}` of maps and hash sets increment

Part of esbmc#13627, named next by the increment on lists and sets. No irep2 extension, no FFI change, no C++ change and no
shared code.

- Fixtures (new, 57): those in the matrix row. Removed: `unsupported_format_debug_map` and `unsupported_format_debug_hash_set`,
  which now verify.
- GOTO (`format_builder_map_pretty_pass`, `DebugMap::key::<u8>`): `IF _5 == 0 THEN GOTO 1`,
  `ASSERT 0 // attempted to begin a new map entry without completing the previous one`, `1: _8=DebugMap::write_key::<u8>(self, key)`.
  `write_key::<()>`: `_4=Formatter::alternate(_5)`, `IF _4 == 0 THEN GOTO 6`, `IF _6 == 0 THEN GOTO 1` on `has_fields`,
  `1: write_literal(_30, _8)` with `{ 10 }`, `2: f=Formatter::deeper(_31)`, `_12=debug_value::<()>(key, _13)`.
- The value continues the line of its key, in core through a `PadAdapter` state that both share; here its `Formatter` starts
  at 0, a length the output never has, so nothing is indented before its first text.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3104/3104, Z3 4.13.3 3084/3084;
  20 are pinned to Bitwuzla, 4 of them new: `format_debug_btree_map_symbolic_fail`, `format_debug_hash_map_order_fail` (no
  verdict in 120 s under Z3) and `format_debug_hash_set_order_{pass,fail}` (70 to 78 s). Unit tests: 997/997. Built with
  LLVM 18.1.3. With master `1550d99d5` merged, which has `extern` functions, the 3103 fixtures from before the merge lower to the
  same MIR; the 57 new ones and the 40 of that merge ran again (Bitwuzla 97/97, Z3 93/93).
- The driver writes the same MIR as master `5d7fc285f` for its 2890 other fixtures that lower and the same rejection for the
  other 157, and the same for the 809 harnesses of the Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 319
  dropped: 342 lowered, 32 rejected by the frontend, 435 by rustc), so no harness changes outcome.
- Native oracle: 54/54 agree with Bitwuzla's counterexamples, 26/26 with Z3's. The order of std's hash tables is random, so
  `format_debug_hash_{map,set}_order_*` are marked `random hasher`: the `_fail` ones ran until a panic, the `_pass` ones 10001 times.
- Kani 0.69.0 (`unwind(40)`, 110 s and 7 GB each): 17/54 agree, one of them (`format_debug_btree_map_fail`) only with 13.5 GB. The 4 that
  fail one of core's assertions on the order of calls fail in Kani at that assertion too, but Kani does not print its message. 33 have
  no verdict: 16 time out, 3 run out of memory, and Kani's compiler panics on `RandomState` in the 14 with a hash table. None contradicts ESBMC.
- Mutation (Bitwuzla): each of 23 mutants fails a fixture: a wrong separator, indent or line end; each assertion dropped, or
  checked after an `Err`; an `Err` ignored, or that ends `entries`; `has_fields` or `has_key` not kept; `finish_non_exhaustive` as `finish`;
  one entry only; a hash table as a list; a fixed iteration order. At first `format_debug_hash_map_order_fail` did not notice the
  last one, as it asserted the order that the model does not take first.
- Coverage: no C++ line is added; the driver's and the runtime's are unmeasured.
- Limitations: those in the matrix row.
- Next run: a precision and floats in `format!` (esbmc#13627).

## `print!` of the types `format!` takes increment

Chosen over a precision and floats in `format!` (esbmc#13627), which the last increments name next: it needs only what
`format!` already has, and stops more ordinary programs. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 34): those in the matrix row. Removed: `unsupported_print_debug_list`, `unsupported_print_user_display` and
  `unsupported_linked_list_debug`, which now lower.
- GOTO (`print_user_display_fail`): `println!` calls `display::<P>` on a `Vec<u8>`, then `printed`: `_3=Result::is_err(_4)`,
  `IF _3 == 0 THEN GOTO 1`, `ASSERT 0 // a formatting trait implementation returned an error when the underlying stream did not`,
  `1: drop_in_place::<Vec<u8>>(const#6)`. A read (`print_uninit_fail`): `ASSIGN _28=*_27`, `ASSIGN _29=*_28`,
  `ASSERT !(rust_uninit && ..) // read of uninitialised memory`, `ASSIGN _30=*_29`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3203/3203, Z3 4.8.12 3183/3183; 20 are pinned
  to Bitwuzla. `hash_map_clone_from_fail`, whose MIR is master's, got no answer from Z3 once beside other jobs and passes alone in 14 s.
  Unit tests: 997/997. Built with LLVM 18.1.3.
- The driver writes the same output as master `debe40132` for 3165 of the 3169 older fixtures (2980 lower, 185 are rejected). The
  other 4 are `print_macros_*`, whose prints are now jumps made by `expand_format`.
- Master verifies `print_invalid_scalar_fail`, `print_uninit_fail` and `print_dangling_str_fail`, which are undefined behaviour.
- Native oracle, the 34 `print_*`: 30 agree, with the counterexamples of either solver. The other 4, those 3 and
  `print_invalid_bool_fail`, do not panic; Miri (nightly-2026-05-01) reports all 4 and accepts their `_pass` fixtures.
- Kani 0.69.0 does not run the impls that a print calls unless `-Zprint-formatting` is given, which `run_oracle.py` now does
  (`unwind(20)`): 25/34 agree. 2 fail the same check at a line inside the library (`print_dangling_str_fail`,
  `print_user_error_fail`), 2 time out (`print_symbolic_length_*`, 120 s), Kani's compiler panics on the `RandomState` of 2
  (`print_derived_*`), and it does not check the other 3 above.
- Mutation (both solvers): each of 14 mutants fails a fixture: every argument skipped; `#[automatically_derived]` or any impl
  taken for a derived one; the fields, elements or type arguments not looked at; values skipped in a crate with `unsafe` code;
  no read, or only of the outer reference; an `Err` ignored; and others that reject too much.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses). `Print/arg_not_moved` and
  `FunctionSymbols/fn_item_address` (`check_print_address`) now lower, and match Kani's verdict under both solvers.
  Conversion only:

| Outcome (per harness) | master `debe40132` | this PR |
|---|---|---|
| lowered | 348 (43.0%) | 350 (43.3%) |
| rejected by the frontend | 28 (3.5%) | 26 (3.2%) |
| rejected by rustc | 433 (53.5%) | 433 (53.5%) |

- The rejected ones by first diagnostic: call 7, transmute in the crate 5, `unsafe` call 2, local type 2, pointer to an `extern`
  function 2, argument of an `extern` function 2, `fn` pointer comparison 2, constant 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's and the runtime's are unmeasured.
- Limitations: those in the matrix row.
- Next run: `dbg!`, whose `&dyn Debug` argument `expand_debug` could undo as it does for the builders; then a precision and floats in
  `format!` (esbmc#13627).

## Hashers other than `RandomState` increment (esbmc#13628)

A `HashMap` or `HashSet` with `BuildHasherDefault<H>` was rejected. Chosen as an open issue: no construct stops more than two
harnesses of the Kani suite. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 41): those in the matrix row. Removed: `unsupported_hash_set_hasher`, which now verifies as `hash_set_default_hasher_pass`.
- GOTO (`github_13628_pass`, `H::write`): `ASSIGN _16_overflow=overflow("*", _15, 31)`, `ASSERT !_16_overflow` (`attempt to multiply
  with overflow`); `write_u8` calls `H::write(self, _3)` with `_3={ .data=&(*_4)[0], .len=1 }`.
- Where std hashes, from hashbrown 0.17 and native runs: `insert`, `entry`, `remove`, `remove_entry`, `replace` and `take` always; `get`,
  `get_mut`, `get_key_value`, `contains_key` and `contains` only if the map is not empty.
- Two false proofs found in review, before merging: a hasher that compares addresses with `ptr::eq`, and one that counts its calls through a raw
  pointer in a constant. `unsupported_hash_map_hasher_{ptr_eq,const_pointer,static_pointer}` pin them.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3212/3212, Z3 4.13.3 3192/3192; 20 are pinned to
  Bitwuzla. Unit tests: 997/997. Built with LLVM 18.1.3. Only programs with a hash table lower differently from master `debe40132`,
  and those without another hasher only in the name of `place`.
- Native oracle: 25/26 agree, with the counterexamples of either solver. The other, `hash_map_hasher_growth_fail`, reads freed memory,
  which does not panic; Miri (nightly-2026-05-01) reports it and accepts `hash_map_hasher_growth_pass`.
- Kani 0.69.0 (`unwind(18)`, 100 s, 7 GB, 3 at a time): 3/26 agree (`entry`, `remove_empty` and `replace`, `_fail`). Of the other 23,
  its compiler panics on the 2 with a `RandomState` and 21 have no verdict in time. None contradicts ESBMC.
- Mutation (both solvers): 20 of 21 mutants fail a fixture: each hash left out, or made for an empty map; each check of `pure_call`
  dropped but those of inline assembly, `const_eval_select` and thread-local places, which no fixture reaches; a `BuildHasher` of the crate admitted; std's hasher run. The other admits `esbmc::any_*` in a hasher, which is rejected all the
  same while `runtime.rs` is built without optimisation, as those functions then export no MIR.
- Z3 gave no verdict in 120 s for `iter` after `extend` and `values_mut` with a symbolic key, with `RandomState` either, so the fixtures
  take these apart.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same MIR as master
  for all: 348 (43.0%) lower, the frontend rejects 28 (3.5%) and rustc 433 (53.5%).
- Coverage: no C++ line is added; the driver's and the model's are unmeasured.
- Limitations: those in the matrix row.
- Next run: a precision and floats in `format!` (esbmc#13627), or pointers to `extern` functions (2 harnesses).

## `concat` and `join` of slices increment

The driver admits alloc's bodies and models the copy of `copy_from_slice` between `MaybeUninit`s of integers, which `join` of
strings makes. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 25): 20 `slice_{concat,join}_*`, 3 `core_uninit_copy_*`, `unsupported_slice_repeat`, `unsupported_uninit_rotate`.
- GOTO (`slice_join_str_fail`, `copy_from_slice_impl::<MaybeUninit<u8>>`): `ASSERT count <= 9223372036854775807`, the
  `copy_nonoverlapping` overlap assertion, `3: IF const#14 >= count THEN GOTO 4`, `ASSIGN dst[const#14]=src[const#14]`,
  `ASSIGN const#14=const#14 + 1`, `GOTO 3`. Before, it was `ASSERT 0 // copy_nonoverlapping is not modelled`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3112/3112, Z3 4.13.3 3096/3096; 16
  are pinned to Bitwuzla. `unsupported_uninit_rotate`, added after that run, passes under both. With master `debe40132` merged, the 25
  new ones, those of that merge and all with `--memory-leak-check` ran again: Bitwuzla 260/260, Z3 256/256. Unit tests: 997/997.
  Built with LLVM 18.1.3.
- The driver writes the same MIR as master `debe40132` for its 3172 fixtures, or the same rejection.
- Native oracle: 21/23 agree, with the counterexamples of either solver. The other 2, `core_uninit_copy_read_fail` and
  `slice_join_dangling_fail`, are undefined behaviour without the same panic; Miri (nightly-2026-05-01) reports both.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`): 17/22 agree. It fails `slice_join_dangling_fail`,
  `slice_concat_len_overflow_fail`, `slice_join_borrow_grows_fail` and `slice_join_len_overflow_fail` too, but names the check
  differently or at a line of the library, and does not check `core_uninit_copy_read_fail`. It has no leak check for
  `slice_concat_leak_fail`.
- Mutation: each of the 8 admitted paths, removed, rejects at least 2 fixtures; without the `MaybeUninit` copies
  `core_uninit_copy_*`, `slice_join_{str,string}_pass` and `slice_join_borrow_grows_fail` fail under both solvers; with them in every core body `unsupported_uninit_rotate` fails.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses): `Refs/main` and `FunctionSymbols/issue1243`
  (`example3`) now lower and match Kani's verdict under both solvers. The others lower to the same MIR. Conversion only:

| Outcome (per harness) | master `debe40132` | this PR |
|---|---|---|
| lowered | 348 (43.0%) | 350 (43.3%) |
| rejected by the frontend | 28 (3.5%) | 26 (3.2%) |
| rejected by rustc | 433 (53.5%) | 433 (53.5%) |

- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: bound the copy loop by the size of the object when a length is symbolic, so that strings held in a `Vec` get a verdict.

## Pointers to `extern` functions increment

Named next by the increment on their `&mut` arguments; no construct stops more harnesses of the Kani suite. No irep2 extension, no FFI change,
no C++ change and no shared code.

- Fixtures (new, 24): 17 `extern_fn_pointer_*`, 7 `unsupported_extern_fn_pointer_*`. Removed: `unsupported_extern_fn_{value,const}`, which now lower.
- GOTO (`extern_fn_pointer_mut_fail`, `rust::fill`): `ASSIGN const#2=_1`, `ASSIGN const#3=*const#2`, `ASSIGN const#4=NONDET(unsigned int)`,
  `ASSIGN *const#2=const#4`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3290/3290, Z3 4.13.3 3270/3270; 20 are pinned to
  Bitwuzla. Unit tests: 1013/1013. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `964de7b23` for the other 3266 fixtures, or the same rejection.
- Native oracle: 15/17 agree. The other 2, `extern_fn_pointer_{freed,uninit}_ref_fail`, are undefined behaviour without a panic; Miri
  (nightly-2026-05-01) reports both and accepts their `_pass` fixtures.
- Kani 0.69.0: 15/17 agree. It fails `freed_ref_fail` at the same line under another name and does not check `uninit_ref_fail`. The oracle's copy
  now defines `extern` functions with C's ABI; the 40 older `extern_fn_*` fixtures agree as before (31).
- Mutation (both solvers): 10 of 11 mutants fail a fixture. The other omits `fn_address` for these pointers and changes nothing: reading
  such an address needs a cast that is rejected in a crate that calls an `extern` function.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): 2 of `ForeignItems/extern_fn_ptr` now lower and fail under both
  solvers although Kani expects success: they assert what a C library computes, which the adaptation does not link. Conversion only:

| Outcome (per harness) | master `964de7b23` | this PR |
|---|---|---|
| lowered | 352 (43.5%) | 354 (43.8%) |
| rejected by the frontend | 24 (3.0%) | 22 (2.7%) |
| rejected by rustc | 433 (53.5%) | 433 (53.5%) |

- The rejected ones by first diagnostic: call 5, transmute in the crate 5, `unsafe` call 2, local type 2, argument of an `extern` function 2,
  `fn` pointer comparison 2, constant 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `dbg!`, or a precision and floats in `format!` (esbmc#13627).

## `dbg!` increment

Named next by an earlier increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 26): those in the matrix row. Removed: `unsupported_print_dbg`, which now verifies as `dbg_value_*`. `unsupported_print_dyn`
  lowered too, as its `&dyn Debug` is cast from one type: it became `print_dyn_variable_*` and now casts from either of two types.
- GOTO (`dbg_user_debug_fail`), where `_16`-`_18` and `_22` are `P * *`: `ASSIGN _19=&tmp`, `ASSIGN _18=&_19`, `ASSIGN _15=&_16`,
  `ASSIGN args={ .0=_15 }`, `ASSIGN _22=&(*_32)`, `FUNCTION_CALL: _35=format::debug::<&&P, Vec<u8>>(_39, _38, _40, _41)`, whose flags
  `_40=1619001376` hold the `#`, `IF _42 == 0 THEN GOTO 5` on its result; then `1: ASSIGN p=tmp`.
- Rust fixtures, `scripts/ci/rust_regressions.sh` (120 s, 300 for `THOROUGH`): Bitwuzla 0.9.0 3292/3292, Z3 4.8.12 3273/3273; 20 are pinned to
  Bitwuzla, and `unsupported_dbg_async`, added during that run, passed under it afterwards. A review then found that a parameter assigned once passed for a temporary (`count_uses`), which no program reaches. With that
  fixed, the 27 new or changed ones ran again under both, and the driver writes the same MIR for the others. Unit tests: 1013/1013. Built with LLVM 18.1.3.
- Before the merge of pointers to `extern` functions, the driver writes the same MIR, or the same rejection, as master `964de7b23` for the 3266 fixtures that this PR does not add or change.
- Native oracle: 21/22 agree, with the counterexamples of either solver. The other, `dbg_uninit_fail`, does not panic; Miri
  (nightly-2026-05-01) reports it and accepts `dbg_uninit_pass`.
- Kani 0.69.0 (`unwind(20)`, 100 s): 13/22 agree. It does not support the write to stderr of std's `dbg!`, so `run_oracle.py` defines
  the macro through `eprintln!`. 7 time out (`dbg_derived_*`, `dbg_generic_*`, `dbg_move_*`, `dbg_empty_pass`), `dbg_error_fail` fails the same
  check at a line of the library, and it does not check `dbg_uninit_fail`. None contradicts ESBMC.
- Mutation (both solvers): each of 6 mutants fails a fixture: no rewrite; the generic argument kept; the first element of the tuple taken for
  each; an argument with two traits rewritten; every value taken to format silently; no read in a crate with `unsafe` code.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses `dbg!`, and the driver writes the same
  MIR as master for all: 352 (43.5%) lower, the frontend rejects 24 (3.0%) and rustc 433 (53.5%).
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, pointer to an `extern` function 2,
  argument of an `extern` function 2, `fn` pointer comparison 2, constant 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: a precision and floats in `format!` (esbmc#13627).

## Precision in `format!` increment (esbmc#13627)

Named next by the `dbg!` increment. Floats, the other half, need a model of core's digit generation and are left for another increment. No
irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 25): those in the matrix row (22) and `print_count_*`. Removed, as they now lower: `unsupported_format_precision`,
  `unsupported_{format,print}_user_precision` and `unsupported_write_precision`. `unsupported_closure_fn_pointer_body` now takes a width
  from an argument.
- A false proof on master, found in review: `println!("{:.*}", 70000, "abc")` read SUCCESSFUL, as `Argument::from_usize` was dropped with the
  other panic metadata. `check_count` in `runtime.rs` now repeats its check (`print_count_fail`, `print_count_user_fail`).
- GOTO (`format_precision_fail`, `append_text::<Text>`): `ASSIGN _8=flags & 268435456`, `ASSIGN truncated=_8 != 0`,
  `FUNCTION_CALL: write_prefix(out, text, _35)`; in it `ASSIGN _8=_9 < count`, `IF _8 == 0 THEN GOTO 4` around the copy of a byte, and
  `ASSERT !_21_overflow` (`attempt to add with overflow`) for the new length.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3336/3336, Z3 4.8.12 3316/3316; 20 are pinned to
  Bitwuzla. `memrchr_rfind_pass` and `hash_set_growth_tombstone_fail` ran out of time beside other jobs and pass in 66 s and 103 s
  without them. The check of `print!` came after that run: the fixtures whose MIR it changes, `print_count_*` and `print_derived_*`, ran with it.
  Unit tests: 1017/1017. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `78960e7a0`, or the same rejection, for 3020 fixtures; the others call the formatting model,
  whose functions have one more parameter.
- `oracle/format_options.rs` compares text, scalars and capacities with std's for 7 precisions too: 26485504 comparisons agree.
- Native oracle: 22/22 agree, with the counterexamples of either solver.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 120 s): 14/22 agree. 6 time out (`format_derived_precision_*`,
  `format_precision_{pass,scalar_pass}`, `format_user_precision_pass`, `print_count_pass`), and `print_count_{,user_}fail` fail at the same panic, reported at its line in core.
- Mutation (both solvers): each of 19 mutants fails a fixture. Driver: precision 0, that of the width, one from an argument accepted, the
  check of `print!` dropped. Model: bytes counted for characters, the width padded for the whole text, `{:.0}` of a `char`, `precision()`
  wrong or `None`, the precision lost in a field, in a nested `write!` or in `fmt` called with a `Formatter`, the capacity of the whole
  text, no indentation in `{:#?}`, `bool` or `pad` not truncated, a copy of symbolic length, a limit of 65534.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses a precision in a construct that was
  rejected. As on master, 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: call 5, transmute in the crate 5, `unsafe` call 2, local type 2, argument of an `extern` function 2,
  `fn` pointer comparison 2, constant 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: a width or precision given by an argument (`{:>w$}`, `{:.*}`) in `format!`, or floats (esbmc#13627).

## `esbmc::loop_invariant` in a callee increment (esbmc#13860)

A loop that called a function whose own loop has an invariant aborted ESBMC, in C too: the pass called `__ESBMC_havoc_object`
without adding it to `function_map`. Functions are converted in the order of their names, so the callee's had to come first.

- Fixtures (new): `loop_invariant_callee_loop_{pass,fail}`; in `regression/loop-invariants`, `callee_loop_havoc{,_fail}`. Without the
  fix all 4 abort under both solvers. The native oracle agrees on the Rust ones; Kani not run.
- Counts at `bbe1c43827` (master `78960e7a04` merged), LLVM 18.1.3, Bitwuzla 0.9.0, Z3 4.8.12.
- Rust fixtures: Bitwuzla 3317/3317, Z3 3297/3297 (20 are pinned to Bitwuzla).
- Tests with a loop-invariant or LLM option, all suites: 400 of 403 under each solver. 2 need the Python frontend, not built, and
  `llm_loop_invariant_wrong_answer` also fails with master's pass.
- `regression/esbmc` (Bitwuzla, 60 s): 4795 of 4858. 46 are skipped (`arm_neon`), 15 need Boolector, not built, and 2 reach the cap:
  `all_witnesses_vla_unsat_fail`, as with master's pass, and `github_302`, which takes 54 s with either pass when run alone.
- Unit tests: 1017/1017.
- Coverage: unmeasured.

## `replace`, `repeat` and ASCII case increment

An earlier increment listed `str::repeat` and `str::replace` among the calls that stop small programs; no construct stops more than 5 harnesses
of the Kani suite. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 23): those in the matrix row. Removed: `unsupported_slice_repeat`, which now lowers.
- GOTO (`slice_repeat_pass`, `<impl [(u8, u16)]>::repeat`): `ASSERT count <= 2305843009213693951` (`copy of more than isize::MAX bytes`),
  `ASSERT !(SAME-OBJECT(src, dst)) || POINTER_OFFSET(src) + count * 4 <= POINTER_OFFSET(dst) || ..` (`copy_nonoverlapping ranges overlap`),
  `10: IF const#100 >= count THEN GOTO 11`, `ASSIGN dst[const#100]=src[const#100]`. `str_replace_ascii_fail`, after `char::is_ascii`:
  `ASSIGN b=(unsigned char)c`, `ASSIGN _56.discriminant=b`, and `to_u8` reads `_60=(unsigned char)ascii_char.discriminant`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3336/3336, Z3 4.13.3 3316/3316; 20 are
  pinned to Bitwuzla. `str_replace_branch_pass`, added after that run, passes under both. With
  master `482f1bc44` merged, the new fixtures and those of `format!` precision, `concat` and `join` ran again: 68/68 under each. Unit tests: 1017/1017. Built with LLVM 18.1.3.
- The driver writes the same output as master `482f1bc44` for the other 3335 fixtures: 3124 lower and 211 are rejected.
- Native oracle: 19/21 agree. `str_repeat_overflow_fail` panics with the same message at a line of alloc, as `repeat` is not
  `#[track_caller]`. `slice_repeat_uninit_fail` is undefined behaviour without a panic; Miri (nightly-2026-05-01) reports it at the same line
  and accepts `slice_repeat_uninit_pass`.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 120 s): 17/21 agree. `str_replace_pass` and `str_replace_char_pass` time out, `str_repeat_overflow_fail` fails
  at a line of the library with Kani's placeholder message, and it does not check `slice_repeat_uninit_fail`. None contradicts ESBMC.
- Mutation: each of 13 mutants fails a fixture: each of the 9 admitted paths removed; the closure of `replace_ascii` not admitted; no
  `ascii::Char`; its discriminant 0 (`str_replace_pass`, both solvers); the copies of `repeat` not modelled (`slice_repeat_*`, both solvers).
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none calls these methods, and the driver writes the
  same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%).
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, `fn` pointer comparison 2, constant 2,
  argument of an `extern` function 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. `CharSearcher` keeps the `char`'s UTF-8 bytes in an array that symex does not fold, so `find` and
  `match_indices` with a `char` return a symbolic index even for constant text; that is why `replace` needs `--incremental-bmc` there.
- Next run: a constant index from a `char` search of constant text, `Cow` (its type is rejected), or a `&String` as a pattern.

## `Cell::swap` increment (esbmc#14080)

A false alarm on safe code, so taken before new constructs; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension,
no FFI change, no C++ change and no shared code.

- Fixtures (new, 10): those in the matrix row.
- A false proof found in review, before merging: a `#![no_std]` crate's own `std::cell::Cell::swap` passed for core's
  (`cell_swap_user_type_fail`).
- GOTO (`github_14080_pass`, `Cell::<u8>::swap`): `ASSIGN _3=(SAME-OBJECT(_4, _5) || _4 == 0 || _5 == 0) && (unsigned long int)_4 ==
  (unsigned long int)_5`, `IF _3 == 0 THEN GOTO 1`; then `ASSIGN diff=other - self` or `self - other`, `ASSIGN _6=diff >= 1`,
  `IF _6 == 0 THEN GOTO 3`, `3: ASSERT 0` with core's message on overlapping cells.
- Rust fixtures, `scripts/ci/rust_regressions.sh` (120 s, 300 for `THOROUGH`): Bitwuzla 0.9.0 3368/3368, Z3 4.13.3 3348/3348; 20 are pinned to
  Bitwuzla. `cell_swap_user_type_fail`, added during that run, passed under Bitwuzla afterwards.
  Unit tests: 1017/1017. Built with LLVM 18.1.3.
- The driver writes the same output as master `6bfe86f61` for the other 3358 fixtures.
- Native oracle: 7/10 agree. `cell_swap_overlap_fail` panics with the same message at a line of core, as `swap` is not `#[track_caller]`.
  `cell_swap_dangling_fail` is undefined behaviour without a panic; Miri (nightly-2026-05-01) reports it at the same line.
  `cell_swap_user_type_fail` pins a result Rust leaves open, as `ptr_eq_one_past_end_fail` does.
- Kani 0.69.0: 7/9 agree, not run on `cell_swap_user_type_fail`. It fails the other 2 too: the overlap at a line of core with a placeholder message, the dangling reference
  at the same line under another name.
- Mutation (both solvers): master fails 6 of the 10 (`github_14080_*`, `cell_swap_{branch,types,zero_sized}_*`); the comparison inverted fails 7 (`cell_swap_branch_fail` only under Z3). With every `==` of raw
  pointers lowered this way, `ptr_eq_constant_fail` and `ptr_eq_zero_sized_fail` fail (Bitwuzla only). Without the check that the function is not the crate's, `cell_swap_user_type_fail` fails.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none calls `Cell::swap`, and the driver writes the same
  output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Next run: that check in `mem::swap`; then a width or precision given by an argument (`{:>w$}`, `{:.*}`) in `format!` (esbmc#13627), or `Cow`.

## Validity of what `mem::swap` exchanges increment

A false proof, so taken before new constructs; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change,
no C++ change and no shared code.

- Fixtures (new, 16): those in the matrix row.
- GOTO (`mem_swap_invalid_second_fail`, `mem::swap::<Pair>`): `ASSERT _3->n.0.0 >= 1 && _3->n.0.0 <= 4294967295 && _3->c <= 1114111 &&
  (_3->c < 55296 || _3->c > 57343)` (`read of an invalid value`), the same of `_4`, the overlap assertion, then `ASSIGN const#7=*_3`,
  `ASSIGN *_3=*_4`, `ASSIGN *_4=const#7`.
- Rust fixtures (120 s, 300 for `THOROUGH`): Bitwuzla 0.9.0 3384/3384, Z3 4.8.12 3364/3364; 20 are pinned to Bitwuzla.
  Unit tests: 1019/1019. Built with LLVM 18.1.3.
- Of the 3368 fixtures on master, the driver writes other MIR for 58, which swap in a crate with `unsafe` code; for the others the same MIR or rejection.
- Native oracle: 9/16 agree. The other 7, the `_fail` ones, are undefined behaviour without a panic; Miri (nightly-2026-05-01) reports each
  at the same line.
- Kani 0.69.0 (120 s): 8/16 agree. `mem_swap_valid_types_pass` times out, and Kani does not check validity by default, so it accepts the 7
  `_fail` ones. With `-Z valid-value-checks` it fails 5 of them for an invalid value and does not support the type of
  `mem_swap_invalid_payload_fail`. It accepts `mem_swap_invalid_element_fail`, as it accepts a plain read of that enum: it takes the
  discriminants 1 and 4 for the range 1 to 4, and 2 is not one of them.
- Mutation (both solvers): master fails the 7 `_fail` fixtures. Checking only `*x` fails 1, only `*y` 6, only the tag 9, skipping types whose
  layout is not rustc's 1 (`mem_swap_invalid_payload_fail`), and checking `ptr::swap` too 1 (`mem_swap_invalid_untyped_pass`).
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for
  all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, `fn` pointer comparison 2, constant 2,
  argument of an `extern` function 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitation, a false proof on master too, which the next increment fixes: a read through a pointer or reference of a type whose layout is not rustc's is not checked.
  `ptr::read` of a `Result<char, String>` whose `char` was overwritten with 0xD800 through a reference to it verifies; Miri reports it.
- Next run: that read (`rust_layout` in `check_validity`, which `mem::swap` does not need); then a width or precision given by an argument
  (`{:>w$}`, `{:.*}`) in `format!` (esbmc#13627), or `Cow`.

## Validity of reads whose layout is not rustc's increment

A false proof, so taken before new constructs; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change,
no C++ change and no shared code: the driver now emits the existing assertion for these types too.

- Fixtures (new, 14): those in the matrix row.
- GOTO (`validity_layout_deref_fail`, `sum`): `ASSERT item->discriminant == 0 && item->Letter.0 <= 1114111 && (item->Letter.0 < 55296 ||
  item->Letter.0 > 57343) || item->discriminant == 1 && item->Number.0 >= 1 && .. && ((unsigned long int)item->Number.0 & 3) == 0 && ..`
  (`read of an invalid value`), before the copy `ASSIGN item=*item`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3397/3398, Z3 4.13.3 3376/3378; 20 are pinned to
  Bitwuzla. The others ran out of time and verify with a longer limit: `memrchr_rfind_pass` in 163 s (Bitwuzla, as with master's
  driver) and 199 s (Z3), `format_debug_hash_map_order_pass` in 172 s (Z3). Unit tests: 1019/1019. Built with LLVM 18.1.3.
- Of the 3384 fixtures on master, the driver writes other MIR for 37, whose verdicts stay as expected; for the others the same MIR or a rejection.
- Native oracle: 8/14 agree. The other 6, the `_fail` ones, are undefined behaviour without a panic; Miri (nightly-2026-05-01) reports each
  at the same read, and no undefined behaviour in the 8 `_pass` ones.
- Kani 0.69.0: 6/14 agree. It accepts 5 `_fail` ones, as it does not check validity by default; with `-Z valid-value-checks` it does not
  support their types. It crashes on `validity_layout_map_pass`, and the oracle's copies of `validity_layout_coroutine_*` do not compile in its default edition.
- Mutation (both solvers): master's driver fails the 6 `_fail` fixtures; without the check of `*p` 5 fail, without that of `read_volatile` 1.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): 355 (43.9%) lower, the frontend rejects 22 (2.7%)
  and rustc 432 (53.4%), the same with master's driver. The MIR of 2 changes, `ThreadLocalRef/main.rs::{test_bool,test_i32}`, which still verify.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: the false alarm in the matrix row. A read of a large array of enums that hold a reference is slower: 21 s instead of 1 s for
  4096 elements.
- Next run: a width or precision given by an argument (`{:>w$}`, `{:.*}`) in `format!` (esbmc#13627), `carrying_add` (esbmc#14130), or `Cow`.

## `carrying_add` and `borrowing_sub` increment (esbmc#14130)

Named next by the last increment; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change, no C++
change and no shared code: the driver takes one more intrinsic from its fallback body in core.

- Fixtures (new, 7): those in the matrix row.
- GOTO (`carrying_add_fail`): `_11=rust::std::intrinsics::disjoint_bitor::<bool>(c1, c2)`, which calls `<bool as DisjointBitOr>`'s body:
  `ASSIGN _4=self && other`, `ASSIGN _3=!_4`, `ASSERT _3` (`assumption of intrinsics::assume violated`), `ASSUME _3`,
  `ASSIGN _0=self || other`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3407/3407, Z3 4.8.12 3387/3387; 20 are pinned to
  Bitwuzla. Unit tests: all pass but `a merge both arms agree on needs no pinning`, which tests symex code this PR does not change. Built with
  LLVM 18.1.3.
- The driver writes the same MIR as master `d72042ef6`, or the same rejection, for the 3400 other fixtures.
- Native oracle: 7/7 agree. Kani 0.69.0: 7/7 agree.
- Mutation (both solvers): master's driver rejects all 7; with the first carry alone for the result 5 fail, with the second alone 4.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses either method, and the driver writes
  the same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, `fn` pointer comparison 2,
  constant 2, argument of an `extern` function 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `assume_init_ref` and `assume_init_mut` on slices of `MaybeUninit` (esbmc#14129), or `Cow`, whose type is rejected.

## `assume_init` of slices increment (esbmc#14129)

Named next by the last increment; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension and no shared code; one new
statement in the FFI, `initialised_slice`.

- Fixtures (new, 22): those in the matrix row.
- GOTO (`assume_init_slice_field_fail`, elements of 8 bytes with data at 0 and at 4 to 7), where `d` is
  `rust_tracked_offset - POINTER_OFFSET(_15.data)`: `ASSERT !(rust_uninit && rust_tracked_object == POINTER_OBJECT(_15.data) &&
  d < _15.len * 8 && d % 8 < 8 && (d % 8 - 0 < 1 || d % 8 - 4 < 4))` (`read of uninitialised memory`), before the call.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3429/3429, Z3 4.13.3 3409/3409; 20 are
  pinned to Bitwuzla.
  Unit tests: 1024/1024. Built with LLVM 18.1.3. Master `ab7d91481` does not build on Linux (`struct iovec` is defined twice for
  `src/c2goto/library/uio.c`), so this build had an `__iovec_defined` guard there, which this PR does not contain.
- The driver writes the same MIR as master `ab7d91481`, or the same rejection, for the 3407 other fixtures.
- Native oracle: 12/21 agree. The other 9, the `_fail` ones without a failed `assert!`, are undefined behaviour without a panic. Miri
  (nightly-2026-05-01) with `-Zmiri-recursive-validation`, which checks what a new reference points to, reports each, and accepts the `_pass`
  ones; by default it reports only `github_14129_fail`, at the read.
- Kani 0.69.0: 12/21 agree. By default it does not check initialisation and accepts the same 9; with `-Z uninit-checks` it fails each of them,
  and does not support `Option<u32>` in `assume_init_slice_types_pass`.
- Mutation (both solvers): master's driver rejects all but `assume_init_slice_user_method_pass` and the unsupported one. Each of 11 mutants fails a fixture: no assertion 8,
  padding counted as data 1, no `modulus2t` 2, the length in elements for that in bytes 3, only the first element 8, each of the three
  methods not admitted 12, 7 and 3, a crate's own trait method taken for core's 1, an element type without values admitted 1,
  the assertion also for a zero-sized `T` 1.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none calls these methods, and the driver writes the
  same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, `fn` pointer comparison 2,
  constant 2, argument of an `extern` function 2, unsize coercion 1, expression 1.
- Coverage: 20 of the 22 executable C++ lines added (gcov, `rust_mir.cpp` alone instrumented); the other 2 report a malformed statement from the
  driver. The driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `write_copy_of_slice` of a slice of `MaybeUninit` (stable since 1.93), which stops at core's `transmute` of `&[T]` to
  `&[MaybeUninit<T>]`, and `write_clone_of_slice`, at the message of its `assert_eq!`; or `Cow`.

## `Cow` and associated types in enums increment

Named next by several increments; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change, no C++ change
and no shared code. The type table took an enum's field types without normalising them, so `Owned(<B as ToOwned>::Owned)` was rejected.

- Fixtures (new, 28): those in the two matrix rows. Replaced: `unsupported_box_error_from_cow` and `unsupported_btree_set_union`, which now lower.
- Two false proofs found in review, before merging: a `HashSet<Cow<View>>` whose `Borrow` impl panics, and the clone of a map that calls the crate's
  `to_owned` in std's order. Both are rejected now (`unsupported_hash_set_cow_borrow`, `unsupported_hash_map_cow_clone`).
- GOTO (`cow_to_mut_pass`, `Cow::<[u8]>::to_mut`): `IF _2 == 0 THEN GOTO 3`, `3: ASSIGN borrowed=self->Borrowed.0`,
  `_5=..::to_owned(borrowed)`, `ASSIGN _4={ .discriminant=1, .., .Owned={ .0=_5 } }`, the drop of `*self`, `ASSIGN *self=_4`,
  `4: ASSIGN owned=&self->Owned.0`, `5: ASSERT 0` (`internal error: entered unreachable code`).
- Rust fixtures (120 s, 300 for `THOROUGH`): Bitwuzla 0.9.0 3433/3433, Z3 4.13.3 3413/3413; 20 are pinned to Bitwuzla. The check of `ToOwned` in
  hash tables came after the full run; the new fixtures ran again with it. Unit tests: 1024/1024. Built with LLVM 22.1.6 and the guard of
  `struct iovec` from #14247, which master `ab7d91481` needs to build on Linux.
- The driver writes the same MIR as master `ab7d91481`, or the same rejection, for the 3405 other fixtures.
- Native oracle: 24/25 agree, with the counterexamples of either solver. `cow_dangling_fail` is undefined behaviour, which natively fails the assertion on the
  same line; Miri (nightly-2026-05-01) reports the dangling reference there, and accepts the 13 `_pass` ones on 3 inputs each.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 120 s): 19/24 agree, not run on `cow_leak_fail` (no leak check). `btree_set_union_pass` and
  `cow_format_pass` time out, its compiler panics on `RandomState` in `hash_map_cow_key_*`, and it fails `cow_dangling_fail` on the same line
  under another name. None contradicts ESBMC.
- Mutation: master's driver fails all 24 fixtures written before the review, and so does a driver without the normalisation. Without the admission of `Cow`'s
  impls 18 fail, without that of `Cow` in `Box<dyn Error>` 2. Under both solvers, `print!` looking only at the borrowed type fails
  `cow_print_effect_fail` (it reads SUCCESSFUL), and each of 6 changes to the bodies in `runtime.rs` fails a fixture. The driver before the review fix reads
  SUCCESSFUL on both hash table fixtures.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses `Cow`, and the driver writes the same output as
  master for all: 355 (43.9%) lower and 454 (56.1%) are rejected by the frontend or rustc. Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix rows. `collect` of `Cow<str>`s into a `String` lowers, but gave no verdict in 60 s.
- Next run: `String::from_utf8_lossy`, which needs a body for core's `Utf8Chunks::next`, or `write_copy_of_slice` of `MaybeUninit`.

## Width and precision arguments increment (esbmc#13627)

Named next by the last three increments; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change, no
C++ change and no shared code.

- Fixtures (new, 13): those in the matrix row but `print_count_*`. Removed, as they now lower: `unsupported_format_width` and
  `unsupported_format_precision_star`. `unsupported_format_precision_argument` now formats a float, and `unsupported_closure_fn_pointer_body` has a
  fill that is not ASCII.
- GOTO (`format_width_argument_fail`): `_31=rust::esbmc::format::count(_13)`, `_34=size(_32, _33)`, `ASSIGN _43=_31`, `<u8 as
  Append>::append::<Size>(_40, _39, _41, _42, _43, _44)`, then the same call for `Text`; in `count`, `IF _2 == 0 THEN GOTO 1`, `ASSERT 0`
  (`Formatting argument out of range`), `1: ASSIGN _7=*count`, `ASSIGN _0=(unsigned short int)_7`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3397/3397, Z3 4.8.12 3377/3377; 20 are pinned to
  Bitwuzla. Unit tests: 1020/1020. Built with LLVM 18.1.3. With master `6886905ef` merged, the fixtures of formatting, `mem::swap` and validity
  ran again: 400/400 and 390/390.
- With master `2717f6ab0` merged: Bitwuzla 3418/3418, Z3 3398/3398, unit tests 1025/1025. With `ab7d91481`, the native oracle agreed on 27/27
  (the fixtures below and the 7 of the last increment). Kani was not run again.
- The driver writes the same MIR as master `6886905ef`, or the same rejection, for the fixtures that this PR does not add or change, but
  `print_count_*` and `print_derived_*`: `print!` now checks a count where its `Argument` is made, as core does.
- `oracle/format_options.rs` compares `Append::append` with std's `format!` for widths and precisions from arguments: 26485504 comparisons agree.
- Native oracle: 18/18 agree (the new fixtures, `print_count_*` and `print_derived_*`).
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 120 s, beside other jobs): 4/18 agree. 8 time out (`format_{precision,width}_argument_pass`, `format_width_argument_fail`,
  `format_width_choice_*`, `format_user_count_pass`, `string_write_count_pass`, `print_count_pass`), the 4 that exceed 65535 fail at the
  same panic, reported at its line in core with a placeholder message, and its compiler panics on `print_derived_*`. None contradicts ESBMC.
- Mutation (both solvers): each of 8 mutants fails a fixture: no range check; 65535 refused; the count cut to 8 bits; the index of a width, or of a
  precision, taken for its value; the two exchanged; the count of the next argument; none converted for `print!`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses such a placeholder, and the driver
  writes the same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, `fn` pointer comparison 2, constant 2,
  argument of an `extern` function 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: floats in `format!` (esbmc#13627), which need a model of core's digit generation, or one of those the last
  increment names.

## `NonZero::from_mut` increment

Challenge 12 of verify-rust-std needs it; the numbers for its crates are in `docs/roadmap/verify-rust-std-challenge-prs.md`. No irep2
extension, no FFI change and no C++ change: the driver admits the feature name and the `unsafe` call.

- Fixtures (new, 6): `nonzero_from_mut_*`. `unsupported_unstable_feature` now uses `core_intrinsics`.
- GOTO (`nonzero_from_mut_unchecked_fail`): `ASSERT 0 // unsafe precondition(s) violated: NonZero::from_mut_unchecked requires the
  argument to dereference as non-zero`, in the `precondition_check` that the `None` arm calls.
- Rust fixtures (120 s, 300 for `THOROUGH`): Bitwuzla 0.9.0 3406/3406, Z3 4.13.3 3386/3386; 20 are pinned to Bitwuzla.
- Unit tests: 1021/1022. "a merge both arms agree on needs no pinning" failed in `pin_symbolic_updates`, which this increment does not touch;
  1025/1025 after merging master `4845db6e50`.
- Native oracle: 5/6 agree. `nonzero_from_mut_raw_zero_fail` is undefined behaviour without a panic; Miri (nightly-2026-05-01) reports
  it at the same read, and nothing if the value written is not zero.
- Kani 0.69.0: 4/6 agree. It fails `nonzero_from_mut_unchecked_fail` at the unreachable code after the precondition, and accepts
  `nonzero_from_mut_raw_zero_fail`, as it does not check validity by default.
- Mutation (both solvers): master's driver fails all 6; without the name `from_mut_unchecked` 2 fail; with a wrong niche value 3; without
  the validity check 1.
- After merging master `606ede5f24` (esbmc#14217): 796/796 of the fixtures on `NonZero`, niches, `unsafe` code, validity, rejections and
  carries, under each solver.
- With master `25659fef2` merged: all Rust fixtures, Bitwuzla 0.9.0 3472/3472, Z3 4.13.3 3452/3452; 20 are pinned to Bitwuzla.
  `memrchr_rfind_pass` exceeded 120 s beside other jobs and passes in 84 s (Bitwuzla) and 90 s (Z3) without them. Unit tests:
  1025/1025. The native oracle, the mutation with master's driver and the 60 `from_mut` crates give the same results as above.
  Kani was not run again.
- Coverage: no C++ line is added; the driver's is unmeasured. The Kani suite was not run again.

## `write_copy_of_slice` and `write_clone_of_slice` increment

Named next by two increments; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change and no shared
code.

- Fixtures (new, 22): those in the matrix row.
- GOTO (`write_copy_of_slice_bool_fail`, `copy_from_slice_impl::<MaybeUninit<bool>>`): `ASSERT count <= 9223372036854775807`, `ASSERT
  !(SAME-OBJECT(src, dst)) || ..` (`copy_nonoverlapping ranges overlap`), `3: IF const#14 >= count THEN GOTO 4`, `ASSIGN (_Bool
  *)dst[const#14]=(_Bool *)src[const#14]`. In `write_clone_of_slice`: `ASSERT 0` (``assertion `left == right` failed: destination and source slices
  have different lengths``).
- Without the cast to `_Bool *`, `write_copy_of_slice_types_pass` made the solver layer throw `irep2_cast_error` in a crate without `unsafe` code,
  whose `bool`s are IREP2 bools, and an array of `bool`s read FAILED. Other copies lower as before.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), with master `25659fef2`: Bitwuzla 0.9.0 3486/3488, Z3 4.13.3 3463/3468; 20 are
  pinned to Bitwuzla. The others ran out of time beside other jobs, and give the
  expected verdict alone: `memrchr_rfind_pass` in 123 s (Bitwuzla) and 127 s (Z3), `btree_map_remove_pass` in 77 s and 69 s, and under Z3
  `chars_count_nondet_fail` in 102 s, `cow_leak_pass` in 97 s and `slice_join_str_pass` in 96 s. With master
  `a5cc740dc`, the 493 fixtures of copies, slices, `Vec`, `Cow`, `MaybeUninit` and `NonZero` pass under both. Unit tests: 1025/1025. Built with LLVM 22.1.6.
- The driver writes the same MIR as master `25659fef2`, or the same rejection, for the 3467 other fixtures.
- Native oracle: 20/21 agree, and 11/12 of the `_fail` ones with Z3's counterexamples. `write_copy_of_slice_partial_fail` is undefined behaviour without
  a panic; Miri (nightly-2026-05-01, `-Zmiri-recursive-validation`) reports it at the same call.
- Kani 0.69.0: 15/20 agree, not run on `write_clone_of_slice_leak_fail`. The two `_len_fail` ones fail at the same panic, reported at its line in core.
  It does not check initialisation (`write_copy_of_slice_partial_fail`). Its verdicts for `write_copy_of_slice_symbolic_*` are wrong: it also fails
  `s[..n].copy_from_slice(&src[..n])` of initialised `f32`s or `u32`s for a symbolic `n`, and proves the same copy of `u8`s, or with `n = 3`.
- Mutation (both solvers): master's driver fails all but `unsupported_transmute_slice_uninit`. Without the store in the copy loop 8 of the 18 fixtures written
  then fail, with only the first element copied 7, without the admission of `copy_from_slice` 10, without the cast to `_Bool *` 2, without the text
  of the `assert_eq!` 1.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none calls these methods, and the driver writes the
  same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- Coverage: every executable C++ line added (gcov, `rust_mir.cpp` alone instrumented). The driver's is unmeasured.
- Limitations: those in the matrix row. `write_clone_of_slice` of `String`s gave no verdict in 60 s under Z3 (Bitwuzla verifies it).
- Next run: `String::from_utf8_lossy`, which needs a body for core's `Utf8Chunks::next`, or floats in `format!` (esbmc#13627).

## `Arc::downgrade` and `sync::Weak::upgrade` increment

`sync::Weak` was the last part of `Arc` of a sized type that common code needs; no construct stops more than 5 harnesses of the Kani suite. No
irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 23): `arc_weak_*` (22) and `rwlock_macro_exchange_fail`. Removed: `unsupported_arc_downgrade`, which now lowers.
- A false proof on master, found in review: the calls that one repetition of a macro makes have the same span, so a
  `compare_exchange_weak` of the crate shared the body lowered for `RwLock::write` beside it, which does not fail spuriously
  (`rwlock_macro_exchange_fail`). `known_instance` now tells the two apart.
- GOTO (`arc_weak_fail`, `atomic_compare_exchange_weak::<usize>` under `downgrade`): `ASSIGN const#51=*dst == old`, `ASSIGN *dst=new`,
  `ASSERT const#51` (`count of an Arc changed by another thread`), `ASSUME const#51`; and in `downgrade`, `IF _3 == 0xFFFFFFFFFFFFFFFF THEN
  GOTO 2`, `2: ASSERT 0` (`deadlock: Arc locked by the current thread`).
- Rust fixtures, `scripts/ci/rust_regressions.sh` (120 s, 300 for `THOROUGH`): Bitwuzla 0.9.0 3488/3488, Z3 4.13.3 3468/3468; 20 are pinned to Bitwuzla.
  `memrchr_rfind_pass` ran out of time beside other jobs and passes in 71 s without them; `arc_weak_no_std_pass`,
  added during that run, passed under both afterwards. Unit tests: 1025/1025. Built with LLVM 22.1.6.
- The driver writes the same MIR as master `b9e5a5cb0`, or the same rejection, for the 3465 other fixtures.
- Native oracle: 20/23 agree, with the counterexamples of either solver. The other 3, `arc_weak_{user,macro}_exchange_fail` and
  `rwlock_macro_exchange_fail`, need a spurious failure, which x86's `cmpxchg` never has (see `atomic_cas_weak_fail`).
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 90 s): 19/22 agree, not run on `arc_weak_leak_fail` (no leak check). It models the weak
  exchange as the strong one, so it accepts the same 3.
- Mutation (both solvers): each of 8 mutants fails a fixture: instances shared as on master (2 read SUCCESSFUL), every weak exchange taken for
  one of `Arc`'s (3 read SUCCESSFUL), the count not changed, the test of the count inverted, a constant failure, the spin a no-op, the loops not
  recognised, or not in a `no_std` crate. The last 3 give no verdict.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses `sync::Weak`, and the driver writes the
  same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: transmute in the crate 5, call 5, `unsafe` call 2, local type 2, `fn` pointer comparison 2,
  constant 2, argument of an `extern` function 2, unsize coercion 1, expression 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `OnceLock` and `LazyLock`, whose calls and type are rejected; or `rotate_left` and `VecDeque` of elements that are not integers,
  which stop at a call in core's `ptr` module.

## `Once`, `OnceLock` and `LazyLock` increment

`OnceLock` and `LazyLock` were named next by the last increment; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension
and no shared code; the FFI's `zero` may now be a statement too.

- Fixtures (new, 55): those in the two matrix rows. `unsupported_static_mut_dyn` now starts as a `&dyn` value, as `None` lowers.
- Two defects found in review, before merging: a crate's own `mod std` whose `Once::wait` panics was replaced by the model, a false proof
  (`once_user_module_fail`), and its `union Data` was taken for `LazyLock`'s (`lazy_lock_user_union_fail`). Both compare the crate now.
- GOTO (`once_lock_reentrant_fail`, `once::call`): `_3=..::Atomic::<u32>::load(state, _4)`, `IF _3 == 0 THEN GOTO 3`, `IF _3 == 1 THEN GOTO 1`,
  the store of 1, `GOTO 2`, `1: ASSERT 0` (`deadlock: Once initialized again by its own closure`), `2:` the call of the closure and the store of 0.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3528/3528, Z3 3508/3508; 20 are
  pinned to Bitwuzla. Unit tests, before the review fix: 1025/1025. With master
  `f9ea151d7` merged, 247 fixtures of these types, statics, locks, copies, `Cow` and `MaybeUninit` pass under both, and with
  `44c754c88` 293 of these types, statics, locks, atomics, `Rc` and `Arc`. Built with LLVM 22.1.6.
- The driver writes the same MIR as master `a5cc740dc`, or the same rejection, for the 3471 other fixtures.
- Native oracle: 49/50 agree, and 20/21 of the `_fail` ones with Z3's counterexamples. `once_lock_uninit_fail` is undefined behaviour without a
  panic; Miri (nightly-2026-05-01) reports it at the same read. The 5 deadlocks (`*_reentrant_fail`, `*_wait_fail`) are not given to the oracle: natively they
  hang (`timeout 3` exits 124), as `mutex_relock_fail` does.
- Kani 0.69.0 (`KANI_UNWIND` and `KANI_ONCE_UNWIND` in `run_oracle.py`, 90 s): 43/48 agree, not run on the 2 `_leak_fail` (no leak check). Its compiler panics on `RandomState` in
  `lazy_lock_map_*` and defines another `std` in the 2 with a `mod std`, and it does not check initialisation (`once_lock_uninit_fail`). The deadlocks end in a
  futex call that it does not support.
- Mutation (both solvers): master's driver rejects every fixture written before the review. Each of 10 mutants fails a fixture: the state never set to running 3,
  running taken for complete 3, never set to complete 32, `wait` without its assertion 2, the closure not called 39, no zeros 2 (`lazy_lock_map_*` get
  no verdict), zeros also with `unsafe` code 1, the regions kept 6, the union's fields held to their types' validity 1, its two fields exchanged 10. The
  driver before the review reads SUCCESSFUL on `once_user_module_fail` and rejects `lazy_lock_user_union_fail` and `lazy_lock_integer_pass`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none uses these types, and the driver writes the same
  output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- Coverage: every executable C++ line added (gcov, `rust_mir.cpp` alone instrumented). The driver's is unmeasured.
- Limitations: those in the matrix rows.
- Next run: `rotate_left` and `VecDeque` of elements that are not integers, which stop at a call in core's `ptr` module, or `{:?}` of `OnceLock` and
  `LazyLock`, which stops at the `format_args!` of `<uninit>`.

## `assume_init` of `Box`, `Rc` and `Arc` increment

Challenges 26, 27 and 29 of verify-rust-std need it; the numbers for their crates are in `docs/roadmap/verify-rust-std-challenge-prs.md`. No irep2
extension, no FFI change and no shared code.

- Fixtures (new, 55, `arc_make_mut_weak_*` after the merge below): those in the matrix row, `rc_make_mut_*`, `arc_make_mut_*`, `rc_from_box_*` and `arc_from_box_*`. Removed, as they now
  lower: `unsupported_box_assume_init`, `unsupported_box_new_zeroed`, `unsupported_rc_make_mut`, `unsupported_arc_make_mut`, which earlier
  entries name.
- GOTO (`rc_assume_init_unread_fail`): `ASSERT !(rust_uninit && rust_tracked_object == POINTER_OBJECT(_3.ptr.pointer + 16) &&
  rust_tracked_offset - POINTER_OFFSET(_3.ptr.pointer + 16) < 4)` (`read of uninitialised memory`), `ASSIGN
  const#12=_3.ptr.pointer->value.value.value.0`, then the call of `assume_init`.
- A null `fn` pointer is now an invalid value at every read. Without that `Box::<fn()>::new_zeroed().assume_init()` verified.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3521/3521, Z3 4.13.3 3501/3501; 20 are pinned to Bitwuzla.
  Unit tests: 1025/1025. With master `44c754c88c` merged: 3567/3567, 3547/3547 and 1025/1025. With
  `a49885632a` merged, 856/856 of the fixtures on `Box`, `Rc`, `Arc`, `Once`, validity, initialisation and rejections under each solver. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `a5cc740dc`, or the same rejection, for the fixtures that this PR does not add or change (checked
  before `from` a `Box` was added).
- Native oracle: 38 of the 49 with a verdict agree. The other 11 are undefined behaviour without a panic; Miri (nightly-2026-05-01,
  `-Zmiri-recursive-validation`) reports each and accepts the `_pass` ones.
- Kani 0.69.0: 38/49 agree; it accepts the same 11. With `-Z uninit-checks` it fails the 7 with uninitialised contents; the other 4 hold an invalid value,
  which it does not check by default. Both agree on `arc_make_mut_weak_*`, run after the merge.
- Mutation (Bitwuzla): master's driver fails 47 of the first 50. Each of 10 mutants fails a fixture: no check 11, no validity check 4, no read 4, no
  assertion for a slice 2, a slice of a `T` without values admitted 1, one count in the layout 20, no `pad_to_align` 12, the copy of
  `make_mut` not modelled 4, the metadata of a thin reference 8, `transmute` to thin pointers only 11. Without the check of a null `fn` pointer 1
  fails. The assertion for a slice of a zero-sized `T`, which the FFI forbids, changes no verdict.
- Coverage: the 2 C++ lines added run in `box_new_zeroed_fn_fail`, which fails without them; gcov was not run. The driver's is unmeasured. The Kani suite was not run again.
- Limitations: those in the matrix row. `new_zeroed_slice` of a symbolic length unwinds without end, as `vec![0; n]` does (since fixed, see "Zeroed allocations of any length increment").

## `VecDeque` of elements that are not integers increment

Named next by the last three increments; no construct stops more than 5 harnesses of the Kani suite. No irep2 extension, no FFI change, no C++
change and no shared code.

- Fixtures (new, 25): those in the matrix row. Removed: `unsupported_vecdeque_box`, which now lowers and which earlier entries name.
- Cause: `core_copy` admitted alloc's `ptr::copy` and `ptr::copy_nonoverlapping` in a `VecDeque` body for integers only.
- GOTO (`vecdeque_rc_pass`, `VecDeque::<Rc<u8>>::copy`): `ASSERT count <= 1152921504606846975` (`copy of more than isize::MAX bytes`), `IF
  SAME-OBJECT(src, dst) && POINTER_OFFSET(dst) > POINTER_OFFSET(src) THEN GOTO 22`, `21: IF const#119 >= count THEN GOTO 24`, `ASSIGN
  dst[const#119]=src[const#119]`, and backward `23: IF const#119 == 0 THEN GOTO 24`, `ASSIGN const#119=const#119 - 1`, the same assignment.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3660/3660, Z3 4.8.12 3638/3640; 20 are pinned to Bitwuzla.
  `cow_leak_pass` ran out of time beside other jobs and passes alone in 84 s. The other 2, `arc_weak_vec_pass` and `format_debug_hash_map_order_pass`,
  exceed 120 s alone too, as with master's driver, and pass in 27 s and 36 s with Z3 4.13.3, as do the 25 new ones.
  Unit tests: 1026/1026. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `7cbe3589e`, or the same rejection, for the 3635 other fixtures.
- Native oracle: 23/25 agree, and 9/11 of the `_fail` ones with Z3's counterexamples. `vecdeque_uninit_fail` and `vecdeque_padding_fail` are
  undefined behaviour without a matching panic; Miri (nightly-2026-05-01, `-Zmiri-recursive-validation`) reports both at the same read and
  accepts `vecdeque_padding_pass`.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`): 22/24 agree, not run on `vecdeque_leak_fail` (no leak check). It does not check
  initialisation (the 2 above).
- Mutation (Bitwuzla): master's driver rejects all 25. Of the first 24, no copy fails 15, source and target exchanged 15, `ptr::copy` taken for a
  disjoint copy 2, only the first element copied 1. An overlapping copy that always runs forward fails `vecdeque_overlap_pass`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses): none stops at a `VecDeque`, and the driver writes the same
  output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- The rejected ones by first diagnostic: transmute in the crate 5, call 4, argument of an `extern` function 2, constant 2, `fn` pointer comparison 2,
  local type 2, `unsafe` call 2, expression 2, unsize coercion 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `make_contiguous` and `Vec::from` a `VecDeque`, once rotation of such slices is supported (#14314), or `{:?}` of `OnceLock` and `LazyLock`.

## Rotation of slices increment

Named next by the last two increments. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 18): `slice_rotate_*`; `slice_rotate_uninit_pass` was `unsupported_uninit_rotate`.
- A false alarm found in review, before merging: `ptr::read` and `ptr::write` lost the initialised padding of a `MaybeUninit<T>`
  (`slice_rotate_padding_pass`), hence `ptr::swap` in a crate with `unsafe` code.
- GOTO (`slice_rotate_box_pass`, `rotation::reverse`): `ASSIGN _9=_10 < _11`, `IF _9 == 0 THEN GOTO 4`, `ASSERT !_21_overflow` (`attempt to
  subtract with overflow`), `element=rust::std::ptr::read::<std::boxed::Box<u8>>(_25)`, `rust::std::ptr::write::<std::boxed::Box<u8>>(b, _30)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3589/3589, Z3 4.13.3 3569/3569; 20 are pinned to
  Bitwuzla. 6 of these runs ran out of time beside other jobs and pass alone in at most 66 s: `memrchr_rfind_pass` (both), `str_replace_char_pass`
  (Bitwuzla), `cow_leak_pass` and `hash_map_drop_order_*` (Z3). The new fixtures ran again with the final driver. Unit tests: 1026/1026. With
  master `7cbe3589e` merged, the 623 fixtures of slices, swaps, copies, padding and initialisation pass under both, and 1026/1026. Built with LLVM 22.1.6.
- The driver writes the same MIR as master `7cbe3589e`, or the same rejection, for the 3635 other fixtures.
- Native oracle: 15/18 agree, and 4/7 of the `_fail` ones with Z3's counterexamples. `slice_rotate_range_fail` has the same panic, at its line in core,
  as `rotate_left` does not track its caller. `slice_rotate_uninit_fail` and `slice_rotate_padding_fail` are undefined behaviour without a panic;
  Miri (nightly-2026-05-01) reports both at the same read.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 120 s): 11/18 agree. The 5 with a symbolic distance or length (`*_symbolic_*`, `*_length_*`,
  `*_range_fail`) ran out of time, and it does not check initialisation (the 2 above).
- Mutation (both solvers): master's driver fails all but `slice_rotate_zst_pass`. Each of 8 other mutants fails a fixture: no final reversal, the
  other direction, an element duplicated, `ptr::swap` copying one way, the last swap lost, no return for zero-sized elements (`slice_rotate_zst_pass`),
  typed copies also with `unsafe` code (`slice_rotate_padding_pass`), untyped ones without (3 fixtures get no verdict in 30 s).
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none rotates a slice, and the driver writes the same
  output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `make_contiguous` and `Vec::from` a `VecDeque`, or `{:?}` of `OnceLock` and `LazyLock`, which stops at the `format_args!` of
  `<uninit>`.

## `{:?}` of cells and locks increment

Named next by the last three increments for `OnceLock` and `LazyLock`; `RefCell`, `OnceCell` and `LazyCell` stopped at the same value. `make_contiguous`
and `Vec::from` a `VecDeque` of boxes, also named, already lower since #14314 and have no fixture. No irep2 extension, no FFI change, no C++ change
and no shared code.

- Fixtures (new, 28): those in the matrix row. Removed: `unsupported_once_lock_format`, `unsupported_dbg_ref_cell`, now `dbg_ref_cell_*`, and
  `unsupported_print_ref_cell`, whose cyclic value prints without end natively; `print_ref_cell_pass` cuts the cycle with a borrow.
- GOTO (`format_debug_ref_cell_fail`, `<RefCell<u8> as Debug>::fmt`): `ASSIGN const#61={ .data=&(*const#60)[0], .len=5 }`, `FUNCTION_CALL:
  _10=rust::esbmc::format::DebugStruct::field::<esbmc::format::Literal>(_11, const#61, _12)`; in `<Literal as Debug>::fmt`, `ASSIGN _3=self->0`,
  `FUNCTION_CALL: _0=rust::esbmc::format::Formatter::write_str(f, _3)`.
- A wrong success found in review, before merging: a function of the crate named `from_str` was taken for `Arguments::from_str`
  (`unsupported_format_args_named`). `format_call` matched by name too; there the program was still rejected (`unsupported_format_named`).
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), 6 GB each: Bitwuzla 0.9.0 3702/3702, Z3 4.13.3 3682/3682; 20 are pinned to
  Bitwuzla. Unit tests: 1026/1026. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `176cbd4a3`, or the same rejection, for the 3674 other fixtures.
- Native oracle: 25/25 agree, and 11/11 of the `_fail` ones with Z3's counterexamples. The 3 rejected ones have no verdict.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, 100 s, 7.5 GB): 16/25 agree, `format_debug_ref_cell_pass` only with 13.5 GB, in 153 s. 7 ran out of
  time (`dbg_ref_cell_*`, `format_debug_ref_cell_pretty_*`, `format_debug_literal_{lines_pass,lines_fail,options_pass}`) and 2 out of memory also with
  13.5 GB (`format_debug_literal_pass`, `format_debug_ref_cell_nested_pass`), which Kani prints as FAILED with 0 failed checks.
- Mutation (Bitwuzla): master's driver fails the 25 that have a verdict. Each of 6 mutants fails a fixture: the text padded, quoted or
  not written, constructors matched by name, only the inlined or only the called `from_str` expanded.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for
  all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only. The rejected ones by first diagnostic: transmute in the
  crate 5, call 4, `unsafe` call 2, local type 2, `fn` pointer comparison 2, expression 2, constant 2, argument of an `extern` function 2, unsize
  coercion 1.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A text whose length depends on the path got no verdict from Z3 in 55 s. `Rc::new(Some(true))` fails
  `the layout's size differs from the allocation's` when dropped, a false failure also on master: `Option<bool>` is larger here than in rustc.
- Next run: that false failure, or the 5 harnesses that stop at a `transmute`.

## Zeroed allocations of any length increment

Challenge 28 of verify-rust-std needs initialised slices of any length; the numbers for its crates are in `docs/roadmap/verify-rust-std-challenge-prs.md`.
No irep2 extension and no shared code. The FFI's `alloc_zeroed` loses its loop index.

- Fixtures (new, 9): those in the matrix row. The seven `*_symbolic_length_*` have at most 2^20 elements so that the oracle can allocate them;
  `flt2dec_exp_str_*` has up to `isize::MAX` bytes.
- GOTO (`alloc_zeroed_symbolic_length_pass`), after the call of `malloc(_3)`: `FUNCTION_CALL: memset((void *)_0, 0, _3)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3645/3645, Z3 4.13.3 3625/3625; 20 are pinned to Bitwuzla. The
  seven ran again under both after their bound was lowered. Unit tests: 1026/1026. Built with LLVM 18.1.3.
  With master `3b049310c` merged: Bitwuzla 3669/3669, and 497/497 of the fixtures on allocations, initialisation and loop invariants under Z3.
- Native oracle: 6 of the 7 agree. `alloc_zeroed_symbolic_length_bounds_fail` reads out of bounds without a panic. The `flt2dec_exp_str_*` allocate more
  than the machine has. Miri (nightly-2026-05-01, `-Zmiri-recursive-validation`) reports these two `_fail` ones and accepts the `_pass` one on 4 inputs.
- Kani 0.69.0: 8/9 agree, the read out of bounds with another message. It accepts `flt2dec_exp_str_fail`, as it cannot check initialisation of a
  `MaybeUninit` of that enum.
- Mutation (Bitwuzla): master gives no verdict on the three `*_symbolic_length_pass` in 60 s. A fill of 1, no fill and a fill one byte short each fail all
  three. Without the assertion for `assume_init_ref` of a slice `flt2dec_exp_str_fail` reads SUCCESSFUL.
- Coverage: unmeasured. The C++ lines added run in every one of these fixtures.
- Limitations: those in the matrix row.
## Size of allocation layouts increment

Named next by the `{:?}` of cells increment (#14351) for `Rc::new(Some(true))`. The check of a freed layout compared rustc's size with the
object's, which is larger for a type whose size here is not rustc's: a false failure. For the same reason it was left out for the drop of a box of such
a type and of an unsized box, which hid undefined behaviour. No irep2 extension and no shared code. FFI: `box_new` takes the layout in `args`.

- Fixtures (new, 17): those in the matrix row. Master proves `unsafe_box_{slice,dyn}_drop_size_fail`, two false proofs, fails 7 others falsely
  or at another check, and agrees on 8.
- GOTO (`unsafe_box_slice_drop_size_fail`): `ASSIGN rust_layout_size[POINTER_OBJECT(_8.0.pointer.pointer)]=4`; in `<Box<[u8]> as Drop>::drop`,
  `ASSERT rust_layout_size[POINTER_OBJECT(unique.pointer)] == layout.size // the layout's size differs from the allocation's`, then `FREE(unique.pointer)`.
- Found while testing: the type table holds the layout of the model that replaces a hash table, but `size_of_val` of a `dyn` value that of
  std's type, so recording the former failed `hash_map_dyn_pass`. The driver now sends std's for both. A review found that `Box::new` of a type without
  values (`?` on a `Result<_, Infallible>` into a `Box<dyn Error>`) was sent without a layout and rejected; `box_new_uninhabited_*` pin it.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3694/3694, Z3 4.13.3 3674/3674; 20 are pinned to Bitwuzla.
  4 of these runs ran out of time beside other jobs and pass with fewer in 32 to 108 s, as on master: `memrchr_rfind_pass` (both), `cow_leak_pass` and
  `slice_join_str_pass` (Z3). The suite ran before the two corrections above. They change the GOTO program of `hash_map_dyn_pass` and
  `box_new_uninhabited_*` only, which failed before and pass since; for the other 3691 it is the same. Unit tests: 1026/1026. Built with LLVM 22.1.6.
- Native oracle: 12/17 agree, all 9 `_pass` ones among them, and 3/8 of the `_fail` ones with Z3's counterexamples. The other 5 are undefined behaviour
  without a panic. Miri (nightly-2026-05-01) reports each of these 5 at the same operation: an incorrect layout on deallocation (3), a free that is not of
  the start of an object, and arithmetic out of bounds in `Rc::from_raw`. It accepts the 9 `_pass` ones on 1 to 4 inputs each.
- Kani 0.69.0: the verdict agrees for 14/17; `arc_enum_pointer_pass` got none in 500 s and `box_new_uninhabited_*` none in 200 s. Of the 7 other `_fail` ones 2 fail at the same check, and 5 at the one of
  Kani's `rust_dealloc` or offset model, which corresponds to ESBMC's.
- Mutation (both solvers): each of 10 mutants fails a fixture: no layout for a type without values (`box_new_uninhabited_*`), no check for unsized boxes (2), the size of the lowered type recorded (9), no size assertion
  (4), `dynamic_size2t` in `rc_raw` (1) or `box_raw` (2), no check for a box of a larger type (1), the old or the enlarged size recorded by
  `realloc` (`vec_option_bool_pass`), the model's layout for a hash table (`hash_map_dyn_pass`).
- Coverage (gcov, the new fixtures, `vec_option_bool_pass`, `github_12851_pass` and `unsafe_realloc_layout_fail`): 28 of the 29 added C++ lines; the other rejects a `box_new` without a
  layout, which the driver never sends. The driver's is unmeasured.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped), Bitwuzla, 30 s, 3 GB. No harness changes outcome.

| Outcome (per harness) | master `176cbd4a3` | this PR |
|---|---|---|
| verdict matches Kani | 332 (41.0%) | 332 (41.0%) |
| verdict differs | 13 (1.6%) | 13 (1.6%) |
| resource-limited | 9 (1.1%) | 9 (1.1%) |
| rejected by the frontend | 22 (2.7%) | 22 (2.7%) |
| rejected by rustc | 433 (53.5%) | 433 (53.5%) |

- Limitations: those in the matrix row. A program that drops an unsized box from before a loop checked with `--loop-invariant-check` got no verdict in 250 s, on
  master neither, so the new check is untested there.
- Next run: a false failure found on the way, also on master. In a crate with `unsafe` code, an or-pattern that binds a pointer in several variants
  (`Side::Left(p) | Side::Right(p) => *p`) gives `p` one instance per arm, and the join keeps the value-set entries of one only, so reading `*p` yields
  any value, or `invalid pointer` fails. The cause is `merge_value_sets` in `src/goto-symex/engine/symex_goto.cpp`, which is shared code. Then byte copies of
  types whose layout is not rustc's (`Box::<Option<bool>>::clone`).
## `Box::new` as a function value increment

Named next by three earlier increments. No construct stops more than 5 harnesses of the Kani suite, so probes chose it: of 59 short programs of
common std idioms, master rejects 22, 6 of them at `Box::new` passed as a function. No irep2 extension, no FFI change, no C++ change and no
shared code.

- `make_contiguous` and `Vec::from` a `VecDeque`, named next by the last increment, already lower on master for integers, tuples, `Box`, `Rc` and `String`.
- Fixtures (new, 15): `box_new_fn_value_*` (14) and `unsupported_box_from_value`.
- GOTO (`box_new_fn_value_fail`, `Option::map`): `_5=rust::std::boxed::Box::<u8>::new(_7.0)`; in `Box::<u8>::new`: `ASSIGN
  _0.0.pointer.pointer=MALLOC(unsigned char, sizeof(unsigned char))`, `ASSUME _0.0.pointer.pointer != 0`, `ASSIGN
  alloc_align[POINTER_OBJECT(_0.0.pointer.pointer)]=1`, `ASSIGN *_0.0.pointer.pointer=_1`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3691/3692, Z3 4.8.12 3670/3672; 20 are pinned to Bitwuzla. The
  other 3 ran out of time and give the expected verdict with a longer limit: `memrchr_rfind_pass` in 52 s (Bitwuzla), and
  `format_debug_hash_map_order_pass` in 240 s and `arc_weak_vec_pass` in 296 s (Z3), which also exceed 120 s with Z3 4.8.12 in an earlier entry.
  Unit tests: 1026/1026. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `176cbd4a3`, or the same rejection, for the 3677 other fixtures.
- Native oracle: 12/14 agree, and 5/7 of the `_fail` ones with Z3's counterexamples. `box_new_fn_value_uninit_fail` and `box_new_fn_value_freed_fail` are
  undefined behaviour without a panic; Miri (nightly-2026-05-01) reports both at the same read.
- Kani 0.69.0: 11/13 agree, not run on `box_new_fn_value_leak_fail` (no leak check). It fails `box_new_fn_value_freed_fail` at the same line, as `deallocated
  dynamic object` where ESBMC says `invalidated`, and does not check initialisation. The oracle compiled Kani's copies for edition 2015, where
  `[x].into_iter()` yields references; it now passes the fixture's edition.
- Mutation (both solvers): master's driver fails all 14. A body without the call fails 11 (Bitwuzla) and 12 (Z3), one that allocates twice
  fails `box_new_fn_value_drop_pass`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none passes `Box::new` as a function, and the driver
  writes the same output as master for all: 354 (43.8%) lower, the frontend rejects 22 (2.7%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `Box::from` a sized value (`impl From<T> for Box<T>`, whose body is `Box::new`), then `io::Write` and `io::Read` of `Vec<u8>` and `&[u8]`, or
  `DefaultHasher`, which the other probes stop at.

## `Rc`, `Arc` and `Box` of slices increment

Challenges 26, 27 and 29 of verify-rust-std need it; the numbers for their crates are in `docs/roadmap/verify-rust-std-challenge-prs.md`. No irep2
extension, no FFI change and no shared code.

- Fixtures (new, 82, `box_from_fn_value_*` after the second merge below): those in the matrix row, `{rc,arc}_assume_init_slice_*`, `{rc,arc}_new_uninit_slice_*` and `{rc,arc}_new_zeroed_slice_*`. Removed, as
  they now lower: `unsupported_rc_from_slice`, `unsupported_{rc,arc}_assume_init_slice`, `unsupported_boxed_slice_from_ref`,
  `unsupported_boxed_str_clone`, `unsupported_vec_macro_clone` and, after that merge, `unsupported_box_from_value`, which earlier entries name.
- GOTO (`rc_from_slice_pass`, `Rc::<[u32]>::copy_from_slice`): `ASSIGN _6={ .data=(unsigned int *)((unsigned char *)ptr.data + 16), .len=ptr.len }`,
  `ASSERT count <= 2305843009213693951` (`copy of more than isize::MAX bytes`), `ASSERT !(SAME-OBJECT(src, dst)) || ...`
  (`copy_nonoverlapping ranges overlap`), the first and last element of both ranges, `memcpy(dst, src, count * 4)`.
- GOTO (`rc_assume_init_slice_fail`): `ASSERT !(rust_uninit && rust_tracked_object == POINTER_OBJECT(const#23.data) && rust_tracked_offset -
  POINTER_OFFSET(const#23.data) < const#23.len * 1)` (`read of uninitialised memory`) before the call.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3734/3734, Z3 4.8.12 3713/3713; 20 are pinned to
  Bitwuzla, and one was removed by the merge below while Z3 ran. With master `176cbd4a3` merged, 235 fixtures of `Rc`, `Arc`, boxed slices and
  rotation pass under both, and the driver differs from that master only on the new fixtures and the same 7. With master
  `cf73517df` merged, 419 related fixtures pass under both, and the driver differs only on the new fixtures and 9 boxed slices of
  `MaybeUninit`. Unit tests: 1026/1026. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `67f8aac21`, or the same rejection, for all but 13 of its 3660 fixtures: the 6 removed and the 7 on `assume_init`
  of a boxed slice, which now borrows the slice before its check.
- Native oracle: 69 of the 78 with a verdict agree. The other 9 are undefined behaviour without a matching panic (`*_assume_init_slice_fail`,
  `*_new_uninit_slice_partial_fail`, `*_from_slice_{oob,uaf}_fail`); Miri (nightly-2026-05-01, `-Zmiri-recursive-validation`) reports each and
  accepts 8 `_pass` ones.
- Kani 0.69.0: 66 of the 75 it ran on agree (not the 3 with `--memory-leak-check` that fail). It fails the 5 `_oob` and `_uaf` ones on the same line with another
  description, and accepts the 4 with uninitialised elements, which it does not check by default.
- Mutation (Bitwuzla): master's driver fails 79 of the 80. Each of 9 mutants fails a fixture: no assertion for a slice 4, any alignment of the
  elements 1, of a wrapper 2, no copy of the elements 36, only `*[T]` built from its parts 22, no unsize to a slice 54, no trait of `alloc::rc` 4, `clone`
  of a `Box<str>` that drops text 1, a `default` that is not empty 1.
- Coverage: the C++ line changed runs in `rc_str_from_pass`; gcov was not run. The driver's is unmeasured. The Kani suite was not run again.
- Limitations: those in the matrix row. An invalid value in a slice, such as a `bool` of 2, is reported when it is read, not at `assume_init`.

## Nested array equality increment

Named next by the `to_string` and global allocator increments. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 8): those in the matrix row. `unsupported_array_eq_nested` is removed, as it now lowers. Slices of such elements lowered before,
  through `compare_bytes`; Open limitations and the matrix still said that they are rejected.
- GOTO (`array_eq_nested_fail`): `_0=rust::esbmc::equality::arrays::<[u16; 2], 2>(a, _3)` in `<[u16; 2] as SpecArrayEq>::spec_eq`; that function calls
  `<u16 as SpecArrayEq<u16, 2>>::spec_eq`, with `ASSIGN const#4={ .data=&(*a)[0], .len=2 }` and
  `ASSIGN _0=const#4.data[const#6] == const#5.data[const#6]` in the slice loop.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3854/3854, Z3 4.8.12 3833/3834; 20 are pinned to
  Bitwuzla. `format_debug_hash_map_order_pass` ran out of time with Z3 and passes alone in 199 s; an earlier entry has the same for this Z3.
  Unit tests: 1028/1028. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `0378cad51`, or the same rejection, for the 3846 other fixtures.
- Native oracle: 7/8 agree, with the counterexamples of either solver, `array_eq_nested_pass` and `array_eq_nonzero_pass` on every input.
  `array_eq_nested_uninit_fail` is undefined behaviour without a panic; Miri (nightly-2026-05-01) reports it at `raw_eq`.
- Kani 0.69.0: 7/8 agree. It does not check initialisation by default, so it accepts `array_eq_nested_uninit_fail`.
- Mutation (both solvers): master's driver fails all 8. Each of 6 mutants of the loop fails a fixture: only the first element compared 6, the first one
  skipped 2, only the last one counted 2, `a` compared with itself 6, a stop at the first difference 1 (`array_eq_nested_uninit_fail`), `b` in reverse 4.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: after a write at a symbolic index to a `[[u64; 16]; 16]`, `==` with a constant took 8 s with Bitwuzla and got no verdict in 60 s with Z3.
- Next run: `io::Write`, `io::Read` and `BufRead` of `Vec<u8>` and `&[u8]`, which with `io::Cursor` and `io::Error` stop 7 of the probes of the
  `to_string` increment.

## Constants of structs under `--incremental-bmc` (esbmc#14367)

Challenge 21 of verify-rust-std needs it; the numbers for its crates are in `docs/roadmap/verify-rust-std-challenge-prs.md`. Shared code
(`goto_symex_state.cpp`), for Rust programs only.

- With `--incremental-bmc` or `--k-induction` symex dropped all constants of a struct once one field got a symbolic value, an enum's tag
  included, and unwound the loops of variants the program never has. It now keeps them, as without these options. The lowering is unchanged.
- Cost: Z3 decides `chars_count_nondet_pass`, `chars_count_nondet_fail` and `string_remove_matches_shift_fail` in 127, 243 and 147 s (14, 43 and 35 s
  before). The first and the third are now `THOROUGH`, the second is pinned to Bitwuzla. The ledger has the narrower rules tried.
- Fixtures (new, 7): `github_14367_pass` and `_fail` also require that the loop of the other variant is not unwound; `github_14367_search_pass` and
  `_fail` are the program of the issue. The passing one is pinned to Bitwuzla, as Z3 gives no verdict in 40 s.
  `github_14367_kinduction_{pass,fail,unknown}` also pass without the fix: a tag kept over the havoc of the inductive step would prove the last.
- The 161 older fixtures with one of the two options, one run of 4 jobs each: Bitwuzla 161/161 before and after, 554 s and 439 s in total; Z3, 5 pinned
  to Bitwuzla, 1129 s and 1536 s, partly beside other jobs. The other fixtures take the same path as before and were not run again.
- Mutation: without the fix `github_14367_{pass,fail}` fail under both solvers, `search_fail` too, and `search_pass` under Bitwuzla.
- Native oracle: the first 4 agree. Kani 0.69.0 agrees on `github_14367_{pass,fail}` and gives no verdict in 120 s on the two `search` ones; the oracle gave
  no result on the `kinduction` ones in 100 s, whose loop has no bound.
- Coverage: unmeasured.


## Global allocator increment

A false proof on master, found by the `to_string` increment (#14397). No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 9): those in the matrix row. The 3 rejected programs read SUCCESSFUL with master's driver under both solvers and panic natively.
- Found in review: the `unsafe fn`s that the attribute generates counted as `unsafe` and exported code of the crate, so a crate with `System` lost
  what the frontend supports only without such code (`print!` of floats, calls of `extern` functions).
- GOTO (`global_allocator_system_extern_pass`): `ASSIGN b.0.pointer.pointer=MALLOC(signed int, sizeof(signed int))`, `ASSUME b.0.pointer.pointer
  != 0`, `ASSIGN *b.0.pointer.pointer=5`, as without the attribute.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3827/3827, Z3 3807/3807; 20 are pinned to Bitwuzla.
  Unit tests: 1027/1027. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `df153f9ba`, or the same rejection, for the 3818 other fixtures.
- Native oracle: 6/6 agree, with the counterexamples of either solver.
- Kani 0.69.0: 4/4 agree. `global_allocator_system_print_*` ran out of time, as `print_symbolic_length_*` does.
- Mutation (both solvers): master's driver fails 7 fixtures. Rejecting `System` too fails 6, taking a `std::alloc::System` of the crate for std's 1,
  counting the generated functions as `unsafe` code 2, or as exported code 2.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): none declares a global allocator, and the driver writes
  the same output as master for all: 355 (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Next run: reject the two false proofs listed first in Open limitations. Then `==` of nested arrays of integers, which stops at core's `raw_eq`.

## `to_string` of integers, `bool` and `char` increment

No construct stops more than 5 harnesses of the Kani suite, so probes chose it: of 132 short programs of common std idioms, master rejects 27.
`to_string` of an integer, also behind `T: ToString`, was the most common of these. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 20): those in the matrix row.
- alloc's MIR for integers and `bool`, with a body for core's `_fmt`, was tried first. Its copies of a symbolic length unwind without bound
  (`to_string_bool_pass`, no verdict in 120 s), hence the body in `runtime.rs`, whose loops end at the length of the longest text.
- GOTO (`to_string_integer_fail`, `specialized_to_string::<i8>`): `_3=rust::std::vec::from_elem::<u8>(0, 4)`, `ASSIGN text={ .room=_3, .len=0,
  .capacity=0 }`, `rust::<i8 as esbmc::format::Append>::append::<esbmc::format::Text>(value, _5, 100, 1610612768, 0, 0)`,
  `_6=rust::<i8 as esbmc::format::Specialized>::capacity(value, _7)`, `ASSIGN text.capacity=_6`, `_0=rust::esbmc::format::string(_8)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3838/3838, Z3 4.13.3 3818/3818; 20 are pinned to
  Bitwuzla. 3 of these runs ran out of time beside other jobs and pass with fewer in 56 to 79 s: `memrchr_rfind_pass` (both) and `float_log_pass`
  (Z3). 6 started while `esbmc` was being linked again and passed when repeated. Unit tests: 1027/1027. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `df153f9ba`, or the same rejection, for the 3818 other fixtures.
- Native oracle: 18/18 agree, 7 of the 9 passing ones on every input (not `to_string_char_pass` and `to_string_wide_pass`), and 9/9 of the `_fail` ones with Z3's counterexamples.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`, at most 150 s): 18/18 agree.
- Mutation (Bitwuzla): master's driver fails all 18 that have a verdict. Each of 8 mutants fails a fixture: the sign not counted in the capacity 5, or
  in the room 4, a signed capacity of the length 2, an unsigned one of the most digits 1, a `bool` capacity of 5 1, or room of 4 2, a `+` 7, hexadecimal 7.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. Z3 gave no verdict in 30 s for `to_string` of any `i64`, for which Bitwuzla took 10 s. With
  `--unsigned-overflow-check`, core's `saturating_sub` in the padding is reported, as for `format!`.
- Next run: reject `#[global_allocator]` (see Open limitations). Then `==` of nested arrays of integers (`[[u8; 2]; 2]`), which stops at core's
  `raw_eq`, and `io::Write`, `io::Read` and `BufRead` of `Vec<u8>` and `&[u8]`, which with `io::Cursor` and `io::Error` stop 7 of the probes.

## Pointers in an assigned array element increment (esbmc#14317)

No irep2 extension, no driver, FFI or `rust_mir.cpp` change. Shared code: `value_set.cpp`.

- Fixtures (new, 5): `github_14317_{pass,fail,read_pass,mut_pass,mut_fail}`. In C, `regression/esbmc/github_14317{,_fail}`.
- GOTO (`github_14317_fail`), unchanged: `ASSIGN _3={ .None = {} }`, `ASSIGN parts={ _3, _3 }`, `ASSIGN _4={ .None={}, .Some={ .0=_5 } }`,
  `ASSIGN parts[_7]=_4`.
- Rust fixtures, `testing_tool.py --timeout 120`: Bitwuzla 0.9.0 3628/3628, Z3 4.13.3 3608/3608; 20 are pinned to Bitwuzla.
  With master `2a2c93fa40` merged: 3641/3641, 3621/3621. With `a3e7c7bef3` merged (300 s for `THOROUGH`): 3852/3852, 3832/3832.
- Unit tests 1026/1026, also after the merge. Bitwuzla only, before it: `esbmc` 4903 pass, 46 skipped, 19 fail; `esbmc-cpp/cpp` 1650 pass, 1 skipped, 8 fail; `cbmc`,
  `extensions`, `field-sensitivity` and `loop-invariants` 778/778. The 27 failures are the same on master in this build (LLVM 18.1.3, no Boolector).
  With `a3e7c7bef3` merged: unit tests 1028/1028; these suites and `incremental-smt` 7499 pass, 47 skipped, 15 fail, all of which ask for Boolector.
- Native oracle: 5/5 agree under both solvers. Kani 0.69.0: 5/5 agree.
- Mutation: without the change 6 of the 7 fixtures fail under each solver; both `github_14317_fail` read SUCCESSFUL. Same with `a3e7c7bef3` merged.
- Coverage: unmeasured.
- Next run: esbmc#14328.

## Start-up code and library symbols increment

The false proofs that #14405 recorded, and others of the same kind found while fixing them. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 18): those in the matrix row. The 14 rejected programs lower with master's driver and fail natively, `bcmp` and `sincos` only
  with `-O`, `unmangled` only without.
- Beyond `.init_array` and `malloc`: `.fini_array`, assembly that writes to such a section, any function that std declares (`write`), those that rustc
  or LLVM calls (`fmodf`, `bcmp`, `sincos`), `__gmon_start__`, names with LLVM's `\x01` prefix, and the result of `main`. The last three groups
  were not on record. Among the undefined symbols of std's archives (`nm -u`), only `bcmp` and `rust_eh_personality` are not declared by a library crate.
- GOTO: a rejected crate has none. `exported_symbol_pass` calls the exported function like any other: `_2=...Atomic::<u8>::fetch_add(_3, 1, _5)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 3865/3865, Z3 3845/3845; 20 are pinned to Bitwuzla.
  Unit tests: 1028/1028. Built with LLVM 18.1.3.
- The driver writes the same MIR as master, or the same rejection, for the 3851 other fixtures.
- Native oracle: 4/4 agree, with the counterexamples of either solver, the 2 passing ones on every input. `run_oracle.py` took the exit status 1 of
  a `main` that returns `Err` for a panic; it no longer does. Kani 0.69.0: 4/4 agree.
- Mutation: each of 18 mutants of the check fails a fixture: 17 a new one, and checking a `main` that returns `()` fails `format_user_debug_pass`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. The list of functions that LLVM calls was checked on x86_64 only.
- Next run: `==` of nested arrays of integers (`[[u8; 2]; 2]`), which stops at core's `raw_eq`.
## Unstable functions of `Box` increment

Most target functions of verify-rust-std Challenge 29 are unstable, and rustc rejected crates that name them. No irep2 extension, no FFI change, no
C++ change and no shared code. The measurement of the challenge is in `docs/roadmap/verify-rust-std-challenge-prs.md`.

- Fixtures (new, 68): those in the matrix row.
- GOTO (`unsafe_box_from_non_null_pass`): `ASSERT is_dynamic[POINTER_OBJECT(const#25)] && VALID_OBJECT(const#25) &&
  rust_layout_size[POINTER_OBJECT(const#25)] == 4 && (unsigned long int)(POINTER_OFFSET(const#25)) == 0`, `ASSERT
  alloc_align[POINTER_OBJECT(const#25)] == 4`, `b=rust::std::boxed::Box::<u32>::from_non_null(_6)`.
- `Box::new_in` had a lowering for the nodes of a `LinkedList`, which allocates also for a zero-sized value, reported as a leak. A call in the crate
  now runs alloc's body (`box_new_in_zero_sized_pass`); std's own calls keep that lowering, as Z3 needs 16 times longer for
  `arc_weak_new_cyclic_pass` without it.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3940/3940, Z3 4.13.3 3920/3920; 20 are pinned to Bitwuzla.
  `memrchr_rfind_pass` ran out of time once beside other jobs (Bitwuzla) and passes alone in 61 s. The runs were made in parts, before and after master
  `fd99e9359` was merged. Unit tests: 1028/1028. Built with LLVM 22.1.6.
- The driver writes the same MIR as master `fd99e9359`, or the same rejection, for the 3872 other fixtures.
- Native oracle: 33 agree. The other 27 are `_fail` fixtures that break a safety contract with no native symptom. Miri reports 15 of them: every read of
  uninitialised memory, freed, misaligned and uninhabited box. It accepts the other 12 (a stack address, an interior pointer, another size or
  alignment, for each of three functions), which only the documented contract of `from_raw` forbids.
- Kani 0.69.0: 27 agree. Of the others, 27 are those without a native symptom, which it does not check by default, and 4 do not compile with its newer rustc.
- Mutation (Bitwuzla): each of 22 mutants of the driver fails a fixture: no assertion for the new `unsafe` functions 21, any allocator accepted 6, only in fields 1,
  `&Global` accepted 1, `new_in` as for a `LinkedList` 1, and each function not admitted 2 to 11.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row, `ThinBox`, `Box::into_unique` and `downcast` of `dyn Any + Send`.
- Next run: `ThinBox` (feature `thin_box`).

## `io::Read` and `io::Write` of byte buffers increment

Named next by the nested array equality increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 33): those in the matrix row, 26 with a verdict and 7 rejected.
- `decode_repr` has a `wrapping_byte_sub`, which made every address of the program a sum of two parts that symex does not fold. It only takes a tag off
  an address that has it, so it now counts as the steps of core's sorts do (`offset_near_object`): the kind of a constant `io::Error` needs no
  solver, where Z3 took 4 s.
- GOTO (`io_error_errno_fail`, `Repr::new_os`): `_4=(unsigned long int)code`, `_3=_4 << ((unsigned long int)((unsigned int)32 & 63))`,
  `n=_3 | 2`, then `_5.pointer=( tag-() { } *)addr.0.0`; `decode_error_kind` starts with `IF _1 == 1 THEN GOTO 1`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 3905/3905, Z3 3885/3885; 20 are pinned to
  Bitwuzla. `memrchr_rfind_pass` ran out of time with Bitwuzla beside other jobs and passes alone in 72 s. Unit tests: 1028/1028. Built with LLVM 18.1.3.
  With #14426 merged: the 101 fixtures of the two PRs pass under both solvers, and the driver writes the same MIR as master for the 3940 others.
- The driver writes the same MIR as master `fed1184f4`, or the same rejection, for the 3872 other fixtures.
- Native oracle: 26/26 agree with Bitwuzla's counterexamples, 13/13 of the `_fail` ones with Z3's. 11 of the 13 passing ones run on every input.
- Kani 0.69.0 (`KANI_UNWIND` in `run_oracle.py`): 26/26 agree.
- Mutation (Bitwuzla): master's driver fails all 26. Each `errno` given the kind of the next one fails 1, std's constant errors given the kind
  `NotFound` 6, every encoded error that kind 5, and `try_reserve` that reserves nothing 2. No fixture fails if the constant `io::Error` that rustc
  folds to an integer gets another kind: it is the `OutOfMemory` of a `Vec` that exceeds `isize::MAX` bytes, which no slice can cause.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower and 454 (56.1%) are rejected by the frontend or rustc. Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. Reading a slice of symbolic length to the end unwinds without bound (`append_elements`), as any `Vec` copy of
  symbolic length does. Z3 is slow if whether there is an error depends on the input: `read_to_string` of one nondet byte took 57 to 103 s.
- Next run: `write!` to a `Vec<u8>` and `io::Cursor`; then `io::Error::new` and `{:?}` of an `io::Error`.

## Trait objects in constants and statics increment

Chosen from 80 one-line probes of core and std constructs on master `06a9e6b2d`: 18 are rejected, and this is the most basic of them in the
language. Trait objects also lead the priority list. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 20): those in the matrix row and `static_mut_dyn_unlowered_*`, 16 with a verdict and 4 rejected. `unsupported_dyn_constant` and
  `unsupported_static_mut_dyn` are removed, as both programs verify now.
- GOTO (`dyn_static_table_fail`): `const#73={ .1=3855, .0=63 }`, `const#75=&#alloc9`, `const#76={ .data=(void *)const#75, .vtable=1 }`,
  `const#77={ .name=const#72, .handler=const#76 }`; the call of `handle` starts with `IF _1.vtable == 0 THEN GOTO 1`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 3958/3958, Z3 4.8.12 3937/3938; 20 are pinned to Bitwuzla.
  `format_debug_hash_map_order_pass` ran out of time with Z3, as on master, and passes alone in 185 s.
  With master `4053fdfc1` merged: the 63 fixtures of this PR and of those merged pass under both solvers, and the driver writes the same MIR as
  master for the 3977 others.
  Unit tests: 1029/1029. Built with LLVM 18.1.3.
- The driver writes the same MIR as master, or the same rejection, for the 3938 other fixtures.
- Native oracle: 16/16 agree with Bitwuzla's counterexamples and 8/8 of the `_fail` ones with Z3's; the passing ones run on every input.
- Kani 0.69.0: 12/16 agree. It does not support the constants of the other 4 (`dyn_constant_{pass,fail}`, `dyn_constant_upcast_*`): `constant fat
  pointer to unsized type dyn Shape is not currently supported by Kani`.
- Mutation (Bitwuzla): master's driver fails the 14 fixtures with a verdict other than `static_mut_dyn_unlowered_*`. Of 7 mutants of the driver,
  each fails a fixture: tag always 0 11, tag not registered as a coercion 14, vtable read from the address word 14, no tag for a mutable static 2, no
  `TypeId` check 1, nested `dyn` admitted 1, coercions of a static that is not lowered kept 2.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 354
  (43.8%) lower, the frontend rejects 21 (2.6%) and rustc 434 (53.6%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A mutable static is initialised even if no code uses it, so the type behind its `dyn` must be one whose
  methods lower, or the crate is rejected.
- Next run: `downcast` of `Box<dyn Error + Send + Sync>`, which stops at alloc's `transmute` between boxes that differ in auto traits
  (`same_vtable` is the condition). Then tuple-struct constructors as `fn` pointers, or `char::is_alphabetic` and `is_numeric`.

## `downcast` of boxed errors with auto traits increment

Named next by the increment above. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 7): those in the matrix row, 6 with a verdict and 1 rejected. `unsupported_box_dyn_error_send_downcast` is removed, as the program
  verifies now.
- GOTO (`box_error_send_sync_downcast_fail`, `downcast::<Code>` of the `Send + Sync` type): `ASSIGN s=self.Err.0`, `ASSIGN _7.0.pointer.pointer={
  .data=(void *)s.0.pointer.pointer.data, .vtable=s.0.pointer.pointer.vtable }`, `ASSIGN _0={ .discriminant=1, .Ok={...}, .Err={ .0=_7 } }`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), with master `ccc00d2f2` merged: Bitwuzla 0.9.0 4013/4013, Z3 4.13.3 3993/3993;
  20 are pinned to Bitwuzla. Unit tests: 1029/1029. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `ccc00d2f2`, or the same rejection, for the 4006 other fixtures.
- Native oracle: 6/6 agree with the counterexamples of either solver; the 3 passing ones run on every input. Kani 0.69.0: 6/6 agree.
- Mutation (both solvers): master's driver fails the 6 with a verdict. A cast that sets the tag to 0 fails 5, and the sixth with Bitwuzla's
  counterexample. Accepting any `transmute` in the crate fails `unsupported_box_dyn_transmute`. No fixture needs the `same_vtable` condition: no other
  `transmute` of alloc's is between boxes of `dyn` types.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Next run: tuple-struct constructors as `fn` pointers, or `char::is_alphabetic` and `is_numeric`.

## `ThinBox` increment

Named next by the `Box` increments above. No irep2 extension, no FFI change and no shared code. The measurement of verify-rust-std Challenge 29 is in
`docs/roadmap/verify-rust-std-challenge-prs.md`.

- Fixtures (new, 25): those in the matrix row, 22 with a verdict and 3 rejected.
- GOTO (`thin_box_dyn_pass`, `<ThinBox<dyn Shape> as Deref>::deref`): `ASSIGN _8=(unsigned long int *)_11`, `ASSIGN _2=*_8`, `ASSIGN _3={ .data=(void *)_4,
  .vtable=_2 }`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4036/4036, Z3 4.13.3 4016/4016; 20 are
  pinned to Bitwuzla. The 2 rejections added after a review ran afterwards, with the other 23 of this increment, under both. Unit tests: 1029/1029. Built
  with LLVM 18.1.3.
- The driver writes the same MIR as master `816cb966a`, or the same rejection, for the 4013 other fixtures.
- Miri (`-Zmiri-recursive-validation`): agrees with the 22. Native oracle: 18 agree; the 4 `unsafe_thin_box_*_fail` have no panic to compare. Kani 0.69.0:
  agrees with 16 of 21 (it has no leak check for the other). It fails `thin_box_zero_sized_pass`, as it has no code for the vtable of a coercion made only in a
  constant, does not check `unsafe_thin_box_uninit_fail`, and reports the other 3 `unsafe_*_fail` at another check.
- Mutation (Bitwuzla): master's driver fails the 25. Of 7 mutants of the driver, each fails a fixture: no function admitted 23 of the first 23, no raw `dyn` pointer from parts 9,
  no `DynMetadata` constant 9, its tag always 0 2, or not a registered one 2, no rejection where memory can be read 1,
  none of a zero-sized value of a large alignment 1.
- Coverage: unmeasured, also for the C++ lines.
- Limitations: those in the matrix row, and `Box::into_unique`.
- Next run: esbmc#14493.

## Constructors as `fn` pointers increment

Named next by the increment above. No irep2 extension, no FFI change, no C++ change and no shared code. The driver had rejected a constructor
by its `DefKind`; rustc builds its body, which now lowers like any function's. The `Aggregate` that the driver built by hand for a
constructor called as a `Fn` value is removed, as the same body serves.

- Fixtures (new, 12): `ctor_fn_pointer_*` (10) and `ctor_fn_item_call_*` (2). `unsupported_ctor_fn_pointer` is removed, as the program verifies now.
- GOTO (`ctor_fn_pointer_variant_fail`, function `rust::E::B`): `ASSIGN _0={ .discriminant=1, .payload={ .B={ .0=_1 } } }`, `RETURN: _0`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4024/4024, Z3 4.8.12 4004/4004; 20 are pinned to Bitwuzla.
  Unit tests: 1029/1029. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `816cb966a`, or the same rejection, for 4001 of the 4012 other fixtures. The 11 others call a constructor as a
  `Fn` value: `ctor_fn_value_*` (3), `array_clone_*` (2), `array_map_pass`, `chars_nth_*` (2), `niche_shared_payload_*` (2) and
  `vec_into_iter_zst_back_pass`.
- Native oracle: 23/23 agree with Bitwuzla's counterexamples (the new fixtures and those whose MIR changed), and the 12 `_fail` ones of
  them also with Z3's. Kani 0.69.0: 20/20 agree; not run for `array_map_pass`, `niche_shared_payload_pass` and `vec_into_iter_zst_back_pass`.
- Mutation (both solvers): master's driver fails the 12. The first variant with as many fields for every constructor fails 10 of the 15 `ctor_fn_*`
  fixtures, reversed arguments of a two-field constructor 5, and no library constructors other than core's 3. `ctor_fn_pointer_variant_fail` reads
  SUCCESSFUL under the first and `ctor_fn_pointer_order_fail` under the second.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): 355 (43.9%) lower, the frontend rejects 21 (2.6%) and
  rustc 433 (53.5%), as on master. The MIR differs from master's for 7, which verify as before (both `FunctionCall/ctor_as_fn_value`, both
  `Uninit/delayed_ub_cross_crate_ctor`, two of `Projection/slice_slice_projection`, `Strings/main`). Otherwise conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitation, also on master: a `fn` pointer read from a `static` is rejected as `unsupported Rust constant`.
- Next run: that limitation, or `char::is_alphabetic` and `is_numeric`.

## Vtable addresses read as integers increment (esbmc#14493)

Named next by the `ThinBox` increment: a false proof. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 17): 13 `unsupported_vtable_address*` and 4 `vtable_address_{kept,erased}_{pass,fail}`. `dyn_vtable_raw_integer_fail` makes a vtable from an
  integer, which is rejected now, and is renamed `unsupported_vtable_address_integer`. `validity_reference_dyn_fail` stores its null reference through a
  `*mut *const dyn Shape` instead of a `*mut usize`; its expected verdict is the same.
- GOTO: a rejected crate has none. `vtable_address_kept_fail` still dispatches on the tag: `IF _1.vtable == 0 THEN GOTO 1`, `IF _1.vtable == 1 THEN GOTO 2`.
- Rust fixtures (`scripts/ci/rust_regressions.sh`): Bitwuzla 0.9.0 4066/4066, Z3 4.8.12 4045/4046; 20 are pinned to Bitwuzla.
  `format_debug_hash_map_order_pass` ran out of its 120 s with Z3, as recorded before, and passes alone in 192 s.
  Unit tests: 1030/1030. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `948230669`, or the same rejection, for the 4047 other fixtures.
- Native oracle: 4/4 agree, the passing ones on every input. The 13 rejected programs lower with master's driver and fail natively: 12 panic, and
  `unsupported_vtable_address_write` crashes. Kani 0.69.0: 4/4 agree; it also fails the assertion of the 4 rejected programs it was run on.
- Mutation (both solvers): master's driver fails the 14 `unsupported_vtable_address*`. The other 4 pin what stays accepted and pass on master.
  Each of 11 mutants of the check fails a fixture: 9 one or two of the rejected ones, counting field pointers that never move
  `immutable_capture_inner_call_fail`, and rejecting every such cast `vtable_address_kept_*` and `validity_reference_dyn_fail`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. The address of a function can still be read through `*const f as *const () as *const usize`, as on master; the one
  program tried reads FAILED, as it should.
- Next run: `char::is_alphabetic` and `is_numeric`, or a `fn` pointer read from a `static`.

## `downcast_unchecked` increment

Named next by verify-rust-std Challenge 29, whose measurement is in `docs/roadmap/verify-rust-std-challenge-prs.md`. No irep2 extension and no shared code; the FFI
gains the statement `has_tag`.

- Fixtures (new, 21): those in the matrix row, 20 with a verdict and 1 rejected.
- GOTO (`box_downcast_unchecked_value_fail`): `ASSIGN const#24=_5.0.pointer.pointer`, `ASSERT const#24.vtable == (unsigned long int)0 // downcast_unchecked to a
  type the value does not have`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4077/4077, Z3 4.8.12 4055/4055; 22 are pinned to Bitwuzla. Unit tests:
  1030/1030. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `5db6ecbe8`, or the same rejection, for the 4056 other fixtures.
- Native oracle: 11/20 agree. The other 9 call a function with a wrong type, which is undefined and has no panic. For 7 of them, a std built with
  debug assertions panics at its `debug_assert!(self.is::<T>())`; for the 2 of `Rc` and `Arc`, Miri reports undefined behaviour. Kani 0.69.0 has the
  verdict of 15 of 20, 4 of them at another check: it verifies the other 5, as it does not check the contract.
- Mutation (Bitwuzla): master's driver fails the 21. Of 5 mutants of the driver, each fails a fixture: no assertion 9, the allocator taken for `T` 5, a
  dispatcher case for a type that is only compared with 2, that type listed at an upcast 1, a coercion after the comparison ignored 2.
- Coverage: unmeasured, also for the C++ lines.
- Limitations: those in the matrix row.
- Next run: the unsafe functions of `Rc` and `Arc` that take an allocator, and `get_mut_unchecked`.

## `Rc` and `Arc` functions that take an allocator increment

Named next by the ledger entry of esbmc#14509. One new statement, `rc_strong`; no irep2 extension and no shared code. The driver allows the
feature `get_mut_unchecked`.

- Fixtures (new, 74): `unsafe_{rc,arc}_*` 54, `{rc,arc}_*_in_*` and `{rc,arc}_new_in_*` 14, `unsupported_{rc,arc}_*` 6. In `unsafe_{rc,arc}_decrement_strong_count_uaf_fail` the
  freed allocation is now reported at the call, as the count is read there.
- GOTO (`unsafe_rc_decrement_strong_count_in_zero_fail`): after the `rc_raw` assertion,
  `ASSERT *((unsigned long int *)((unsigned char *)_12 - 16)) != 0 // the strong count is zero`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4130/4130, Z3 4.8.12 4107/4107; 23 are pinned to Bitwuzla.
  Under Z3 `string_try_reserve_fail` passed in a second run without other jobs, in 64 s, as with master's driver. `from_raw` got `rc_strong` during the run: the
  fixtures whose MIR that changes were run again. Unit tests: 1030/1030. Built with LLVM 18.1.3.
- Native oracle: 28 of the 68 new fixtures with a verdict agree. The other 40 have no native symptom or one at another line. Miri agrees with 58 of the 68: it
  accepts 6 of `Arc` with a strong count of zero and the 2 `_interior_fail`, which break only the documented contract; on the 2
  `_get_mut_unchecked_fail` its one input does not reach the failure, and the native oracle agrees. Kani 0.69.0 (`-Z uninit-checks`) agrees with 56: it accepts
  the same 8, the 2 `_align_fail` and the 2 `_leak_fail`.
- Mutation: without `rc_strong` the 12 `_zero_fail` and 6 other fixtures fail; with it on `Weak` too, the 4 `Weak` `_pass` ones; without `rc_raw`, 29; `alloc_zeroed` as `alloc`, 4;
  no check at `assume_init`, 4; unsized `T` admitted, 4; the allocator `System` admitted, 2; features not allowed, the rest. Master proves the `_zero_fail` ones of the
  functions without an allocator.
- Coverage: unmeasured. By reading, the fixtures run each added C++ line but the `invalid` of a statement that the driver does not write.
- Next run: `UniqueRc`.

## `UniqueRc` and `UniqueArc` increment

Named next by the increment above. The driver allows the feature `unique_rc_arc`. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 58): those in the matrix row, half for each type.
- GOTO (`rc_unique_into_rc_pass`, `UniqueRc::<u32>::into_rc`): `ASSIGN _8=(unsigned long int *)_9`, `ASSIGN *_8=1`, `ASSIGN _4=_2.value.0.ptr`,
  `ASSIGN _0={ .ptr=_4, .phantom=const#10, .alloc=_3 }`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4252/4252, Z3 4.8.12 4228/4228; 24 are pinned to Bitwuzla.
  Under Z3 `memrchr_rfind_pass` and `slice_join_str_pass` ran out of time beside 3 other jobs and pass alone, in 79 and 45 s. The driver writes the same
  output as master `43b3491a6` for the 4194 older fixtures. Unit tests: 1036/1036. Built with LLVM 18.1.3.
- Native oracle: 46 of the 54 with a verdict agree; the other 8 have undefined behaviour or a broken contract and no native symptom at that line. Miri reports
  6 of those 8. It accepts the 2 `unsafe_arc_*_zero_fail`, which break only the documented contract. Kani 0.69.0 (unwind 6, 12 for `debug`; `-Z uninit-checks` for the
  `_uninit_fail`) gives the same verdict for 50: it accepts the same 2 and the 2 `_forget_fail`, as it has no leak check.
- Mutation: without the feature all 58 fail, without `rc_strong` the 4 `_zero_fail`, with the allocator `System` admitted the 2 `unsupported_*`.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Next run: `Default` of `Arc<str>`, `Arc<CStr>` and `Arc<[T]>`.
## Pointers in statics increment

Named next by the increment above. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 26): those in the matrix row, 19 with a verdict and 7 rejected.
- A false proof on master, found in review: a `const` `fn` pointer that a `transmute` gives another signature was accepted if both lower to the same
  types. A function called as `fn() -> !` that returns, or a `u8` of 7 returned as a `bool`, read SUCCESSFUL. Rust signatures and ABIs are now compared.
- GOTO (`static_mut_fn_pointer_fail`): `ASSIGN const#49=(unsigned char (*)(unsigned char))(&rust::half)`. `static_mut_raw_pointer_target_fail`:
  `ASSIGN main::TARGET=const#46`, `ASSIGN const#49=&main::TARGET`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4082/4082, Z3 4.8.12 4058/4059; 23 are pinned to Bitwuzla.
  `format_debug_hash_map_order_pass` ran out of time with Z3, as recorded before, and passes alone in 174 s. All but the last 5 of the new fixtures
  ran before the comparison of signatures was added; the driver writes the same MIR as before for the others.
  Unit tests: 1030/1030. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `70bf7b7f8`, or the same rejection, for the 4056 other fixtures.
- Native oracle: 19/19 agree with Bitwuzla's counterexamples, 11/11 of the `_fail` ones with Z3's. Kani 0.69.0: same verdict for all 19; for
  `static_mut_non_null_dangling_fail` it lists the failed assertion before the invalid dereference on the same line, which it also reports.
- Mutation (Bitwuzla): master's driver fails 20 of the 26; the other 6 pin rejections that it also makes. The pointer read at offset 0 fails 2, null in
  place of an address 1, no comparison of signatures 4, no comparison of ABIs 1.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 356
  (44.0%) lower, the frontend rejects 21 (2.6%) and rustc 432 (53.4%). Conversion only.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A `static mut` is initialised even if no code uses it, so a crate with an unused one that points to a function
  whose body does not lower is now rejected, as for a struct that holds such a pointer.
- Next run: `char::is_alphabetic` and `is_numeric`, which stop at a call in core's `unicode_data.rs`.

## Unicode classes of `char` increment

Named next by the increment above. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 23): those in the matrix row, 20 with a verdict and 1 rejected, and `local_alloc_path_{pass,fail}`.
- A false proof on master, found in review: a function of the crate whose path is that of a function of alloc that `runtime.rs` models, such as
  `alloc::sync::arcinner_layout_for_value_layout`, got the model's body. `body_model` now skips the crate's own functions.
- GOTO (`char_is_numeric_pass`, `unicode_data::n::lookup_slow`, `c` an `unsigned int`), for each range: `ASSIGN _5=178 <= c`, `ASSIGN _6=c <= 179`,
  `ASSIGN _4=_5 && _6`, `ASSIGN found=found || _4`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 4215/4215, Z3 4191/4191; 24 are pinned to Bitwuzla. They ran before
  `body_model` was changed; the driver writes the same output since for all 4215, and the 23 new ones pass again with both solvers. Unit tests: 1036/1036.
  Built with LLVM 18.1.3.
- Of the 4194 older fixtures the driver writes the same output as master, but for a line number of `runtime.rs` in the rejection of `unsupported_to_string_float`.
- Native oracle: 22/22 agree, with the counterexamples of each solver. `oracle/char_classes.rs`: the four tables equal std for all 1111936 characters after ASCII.
  The assertions of the seven `_pass` fixtures with a symbolic `char` also hold natively for each of the 1112064 characters.
- Kani 0.69.0 (180 s, 15 GB): 13 of 22 agree. The other 9, which search core's table of letters for a symbolic `char`, give no verdict: 8 ran out of time and
  1 out of memory. The oracle prints these as disagreements. When it gives up on Kani, `cbmc` keeps running, and the next fixture can then run out of memory and read FAILED.
- Mutation (Bitwuzla): master's driver fails 17 of the 21 `char` and `str` fixtures. Every character of an `every second` range accepted fails 3, letters in place of numeric
  characters 6, upper case in place of lower 2, no `²` and `³` 2, no U+33479 1. Without the change of `body_model` both `local_alloc_path_*` fail.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only. Of the 21, 5 stop at a `transmute` in the crate, 2 at a comparison of
  `fn` pointers, 2 at an argument of an `extern` function and 2 at a constant.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A crate that renames core (`extern crate core as c`) has its `assert!`s rejected.
- Next run: `transmute` in the crate.

## `process::exit` and `process::abort` increment

Chosen from a survey of small std programs: both stop at a call that Rust programs often make. No irep2 extension, no FFI change and no shared code; the only
C++ change rejects `--exit-memory-leak`.

- Fixtures (new, 22): those in the matrix row, 19 with a verdict and 3 rejected.
- GOTO: `ASSUME 0` at the call of `exit` (`process_exit_fail`); `ASSERT 0 // abort`, `ASSUME 0 // abort` (`process_abort_fail`).
- A false proof in the first version, found in review: in a crate named `std`, its own `std::process::exit` was lowered as the library's
  (`process_exit_local_crate_fail`). The driver matches other functions of std, core and alloc by crate name and path too; those were not examined.
- Rust fixtures (`scripts/ci/rust_regressions.sh`): Bitwuzla 0.9.0 4216/4216, Z3 4.8.12 4192/4192; 24 are pinned to Bitwuzla. Unit tests: 1036/1036.
  Built with LLVM 18.1.3.
- Native oracle: 19/19 agree, with the counterexamples of both solvers. Kani 0.69.0: 19/19 agree, where `process::exit` ends the path in its copy, as Kani
  reports it as a failed check. An abort names no line, so for the 2 of `abort` only the abort itself is compared.
- Mutation (Bitwuzla), on the first 20: master's driver fails 16; the other 4 pin what it also does or an option that only C++ checks. `exit` as a panic fails
  8, `abort` without a failure 2, no check that the function is std's 2, no function values 3, no `ExitCode` 2, the option accepted 1. Of the 2 later ones,
  `process_exit_local_crate_fail` fails with the first version.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): each harness has the same outcome as with master's driver: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only.
- Coverage: unmeasured.
- Limitations: `--memory-leak-check` does not report what is lost before a call of `exit`, though LeakSanitizer does. An `abort` or `exit` called through
  a `fn` pointer or `Fn` value is reported at the line that makes the pointer or value. `process::id`, `Command` and `{:?}` of an `ExitCode` are rejected.
- Next run: `ManuallyDrop::drop`, or `sort_by_cached_key`.

## `Default` of unsized `Arc`s increment

Named next by the ledger entry of esbmc#14561. No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 16): those in the matrix row, 15 with a verdict and 1 rejected. `arc_default_crate_alloc_pass` is a crate named `alloc` with a static of
  the same path as alloc's.
- GOTO (`arc_default_slice_fail`): `ASSIGN alloc::sync::STATIC_INNER_SLICE=const#17` once, at entry, and `ASSIGN const#28=&alloc::sync::STATIC_INNER_SLICE`
  at the use. `unsafe_arc_default_decrement_pass`: the assertion on the pointer gains `|| SAME-OBJECT(_8, &alloc::sync::STATIC_INNER_SLICE)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4210/4210, Z3 4.8.12 4186/4186; 24 are pinned to Bitwuzla. 5 runs
  ran out of time beside other jobs and pass alone in 52 to 158 s: `memrchr_rfind_pass` (both), `chars_count_nondet_pass`, `float_log_pass` and
  `float_rem_pass`. The suite ran before the last change to the driver, which writes the same MIR for all but 3 fixtures; those pass with it under both.
  Unit tests: 1036/1036. Built with LLVM 18.1.3.
- Native oracle: 12 agree; 3 have no panic to compare. Of these Miri reports `unsafe_arc_default_decrement_fail` (it frees a static), as Kani does at its
  own line. `unsafe_arc_default_from_raw_value_fail` and `unsafe_rc_from_raw_arc_default_fail` break the documented contract of `from_raw` without undefined
  behaviour: Miri and Kani 0.69.0 accept them. Kani gives the same verdict for the other 12.
- Mutation (Bitwuzla, without the fixture of the crate `alloc`): master's driver fails 15 of 15; the static initialised at each borrow fails 9, no exemption
  in the check of `from_raw` 3, one for a `T` with a size 1, one for `Rc` 1.
- Coverage: unmeasured.
- Found on the way: a read of the padding of a static is not reported (esbmc#14574).

## Padding of statics increment (esbmc#14574)

A false proof, named next by the ledger entry of esbmc#14573. No irep2 extension, no FFI or driver change and no shared code.

- Fixtures (new, 14): those in the matrix row.
- GOTO (`github_14574_fail`), new after `ASSIGN main::X=const#..` at entry: `ASSIGN arbitrary$45=arbitrary$45 && arbitrary$44 - POINTER_OFFSET(&main::X) < 8 &&
  !(.. - 0 < 4 || .. - 4 < 1)`, so bytes 5 to 7 of the 8, and `ASSIGN rust_uninit=rust_uninit || arbitrary$45`. Of 1022 programs compared with master's (the
  fixtures that name `static`, `thread_local` or `Arc`, and the crates of Ch7 and Ch27), 28 older fixtures and the 14 new ones change.
- Rust fixtures, `scripts/ci/rust_regressions.sh`: Bitwuzla 0.9.0 4302/4302, Z3 4278/4278; 24 are pinned to Bitwuzla. `uninit_static_extern_*` came later and pass
  under both. Built with LLVM 18.1.3.
- Miri (the pinned nightly) agrees with the 12 fixtures without an `extern` function, which it cannot run. The native oracle and Kani 0.69.0 agree with the 6 `_pass`
  ones; neither checks for uninitialised memory in the `_fail` ones. With `-Z uninit-checks` Kani reports 4 of these; the other 2 stop at what that check does not support.
- Mutation (both solvers): master's source fails the 6 `_fail` fixtures and `uninit_static_extern_pass`; all bytes of a value as padding fails the 6 other `_pass` ones.
  `uninit_static_extern_fail` passes with both: it guards against hiding that read.
- Coverage: unmeasured.

## `ManuallyDrop::drop` and `take` increment

Named next by three increments above. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 25): those in the matrix row, 23 with a verdict and 2 rejected.
- A false proof in the first version, found in review: `drop` of a freed or misaligned slot read SUCCESSFUL if no drop glue reads the value (`u32`, a slice or `dyn` of it).
- GOTO (`manually_drop_drop_dangling_fail`): `ASSERT (unsigned long int)const#21 >= 1 && ... && (unsigned char *)const#21[0] <= 255 && (unsigned char *)const#21[3] <= 255
  // read of an invalid value`, then `FUNCTION_CALL: rust::std::mem::ManuallyDrop::<u32>::drop(_10)`. `manually_drop_take_pass`: that assertion on `slot->value.0`, then
  `ASSIGN _0=slot->value.0`.
- Rust fixtures (`scripts/ci/rust_regressions.sh`): Bitwuzla 0.9.0 4315/4315, Z3 4.8.12 4291/4291; 24 are pinned to Bitwuzla. Unit tests: 1039/1039. Built with LLVM 18.1.3.
- The driver writes the same output as master `21579692f` for the 4290 older fixtures, and after a merge of
  master `3cd751bf7` for its 4327; the new ones pass again under both solvers. The suite was run before that merge.
- Native oracle: 14 of 23 agree. The other 9 have undefined behaviour and no panic that matches: the 4 `_dangling*` and `_misaligned*` of `drop`, `_drop_twice`,
  `_drop_use_after`, `_take_twice`, `_take_dangling` and `_take_invalid`. Miri agrees with all 23, and reports undefined behaviour for these 9. Kani 0.69.0 was run on
  22, without `_leak_fail`, as it has no leak check: 13 agree, 8 fail with another message or at a line in core, and it accepts `_take_invalid_fail`, as it does not check
  the validity of a `bool` by default.
- Mutation (Bitwuzla): master's driver fails the 23; the 2 rejected ones pin what master also rejects. Without `drop` 16 fail, without `take` 7, with a `drop_in_place`
  that does nothing 7, without the assertion 4, and with a struct that ends in a `dyn` admitted 1.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only. No harness uses the two functions. Of the 21, 5 stop at a `transmute` in the crate.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. Found on the way, and the same on master: a call of `f: F` with `F: FnOnce()` is rejected if the closure only borrows a captured
  value that has a destructor and was stored before it was passed (`let g = move || *b; run(g)` with `b: Box<u32>`; `run(move || *b)` lowers).
- Next run: that call, `sort_by_cached_key`, or `transmute` in the crate.

## `FnOnce` calls of closures that own values increment

Named next by the `ManuallyDrop` increment. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 16): those in the matrix row, 15 with a verdict and 1 rejected. `unsupported_box_dyn_fn_once_shim_glue` is now
  `box_dyn_fn_once_shim_glue_pass`, as the program verifies.
- GOTO (`closure_once_owned_fail`, `<{closure} as FnOnce<(u8,)>>::call_once`): `ASSIGN _3=&_1`, `FUNCTION_CALL: _0=rust::main::{closure#0}(_3, _2.0)`, then the
  closure's `drop_in_place`. `box_dyn_fn_once_shim_glue_pass`: the dispatcher calls that function with `(*_3, _2)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), before master `e5bd580cd` was merged: Bitwuzla 0.9.0 4340/4340, Z3 4.13.3 4316/4316;
  24 are pinned to Bitwuzla. After the merge: the 245 fixtures on closures, `FnOnce`, drops and `Option` pass under both. Unit tests: 1042/1042. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `e5bd580cd`, or the same rejection, for the 4351 other Rust files.
- Native oracle: 13 of 15 agree, the 7 passing ones on every input; the `_fail` ones with the counterexamples of either solver. Kani 0.69.0: 13 of 15 agree. The
  other 2 are the same for both, as they have no panic to compare. `closure_once_unsafe_fail` reads a freed box: nothing shows natively, and Kani fails the
  same line as `deallocated dynamic object`. `closure_once_manually_drop_fail` frees a box twice: glibc aborts, and Kani fails the `free` in the library.
- Mutation (both solvers): master's driver fails the 16. Running only the body, without the drop, in a direct call fails 13, and in the dispatcher the 2
  `box_dyn_*`. `closure_once_owned_fail` fails on neither, as its overflow is in the body.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped), before the merge: the driver writes the same output as master for all: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only. Of the 21, 5 stop at a `transmute` in the crate.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. A `Box<dyn FnOnce>` of a `fn` pointer is rejected (`unsupported Rust dyn call`), as on master.
- Next run: `sort_by_cached_key`, that `Box<dyn FnOnce>`, or `transmute` in the crate.

## `transmute` to `bool`, `char` and enums increment

Named next by two increments above. No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 28): those in the matrix row, 22 with a verdict and 6 rejected. `transmute_bool_fail` replaces `unsupported_unsafe_transmute`.
- A false proof on master, found in review: a struct with a `?Sized` last field, such as `struct S<T: ?Sized> { a: u8, b: u16, t: T }`, was transmuted in
  declaration order where rustc reorders its fields. Every transmute of bytes now needs a type that the frontend lays out as rustc does.
- GOTO (`transmute_bool_fail`): `ASSIGN const#11=(unsigned char)(.. (_6 >> 0) .. << 0)`, `ASSERT const#11 <= 1 // read of an invalid value`,
  `ASSIGN y=(unsigned char)const#11`. `transmute_struct_fields_fail`: `ASSERT const#15.last <= 1 && ((unsigned char)const#15.kind.discriminant == 7 || .. == 9)`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 4377/4377, Z3 4352/4352; 25 are pinned to Bitwuzla.
  The suite ran before the change for `?Sized` fields; since then the driver writes the same output as master `6a4c66da6` for the 4351 older fixtures, and the 28
  new ones pass again under both solvers. After a merge of master `e2149249a`, the 131 fixtures on transmutes, byte conversions, `enum_*` and `FnOnce`
  closures pass under both. Unit tests, before that merge: 1042/1042. Built with LLVM 18.1.3.
- Native oracle: 16 of 22 agree, with the counterexamples of each solver. The other 6 (`transmute_bool_{fail,closure_fail,array_fail}`, `transmute_char_fail`,
  `transmute_struct_{fields,array}_fail`) are undefined behaviour without a panic. Miri agrees with all 22 (one input for each `_pass`) and reports these 6. Kani
  0.69.0 has the same verdict for 21, 5 of them only with `-Z valid-value-checks`; for 2 enums its message differs. It accepts `transmute_struct_fields_fail`:
  it does not check an enum inside a struct.
- `run_oracle.py` accepts the value that rustc appends to its message on an invalid enum.
- Mutation (Bitwuzla): master's driver fails the 22 and 2 of the rejected ones. Without the validity assertion 6 fail, without rustc's enum check 8, without the floats 2, with the
  bytes in big-endian order 6, with the size not compared to rustc's layout 1, with `NonZero` admitted 1. Admitting enums with fields fails none, as the size of their tag rules
  them out too; neither does a check for `unsafe` in place of one for a body of the crate.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): each harness has the same outcome as with master's driver: 355
  (43.9%) lower, the frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only. The 5 that stop at a `transmute` in the crate need structs with padding (2), an enum
  with fields (1), `&[u8]` to a struct that ends in a slice (1) and a union (1).
- Coverage: unmeasured.
- Limitations: those in the matrix row.
- Next run: `transmute` between structs with the same padding (2 harnesses), or `sort_by_cached_key`.
## `dyn Fn` objects of `fn` pointers increment

Named next by the `FnOnce` increment, and widened to `dyn Fn` and `dyn FnMut`, which were rejected at the same line. No irep2 extension, no FFI change, no C++ change and no
shared code.

- Fixtures (new, 18): those in the matrix row, all with a verdict.
- GOTO (`box_dyn_fn_once_fn_pointer_fail`, `<dyn FnOnce(u8) -> u8 as FnOnce<(u8,)>>::call_once`): `IF _1.vtable == 0 THEN GOTO 1`,
  `ASSIGN _3=(unsigned char (*)(unsigned char) *)_1.data`, `FUNCTION_CALL: _0=*(*_3)(_2.0)`; any other tag reaches `ASSERT 0`.
- Rust fixtures (the commands of `scripts/ci/rust_regressions.sh`): Bitwuzla 0.9.0 4385/4385, Z3 4.13.3 4360/4360; 25 are pinned to Bitwuzla. Unit tests: 1042/1042.
  Built with LLVM 18.1.3.
- The driver writes the same MIR as master, or the same rejection, for the 4367 other fixtures.
- Native oracle: 17 of 18 agree, 7 of the 8 passing ones on every input and `dyn_fn_pointer_mixed_pass` on boundary and 10000 random ones. Kani 0.69.0: 14 of 17 agree; `_leak_fail` is not given to it. The others have undefined behaviour and no
  panic to compare. `dyn_fn_pointer_uninit_arg_fail` shows nothing natively, and Kani accepts it, as it does not check for uninitialised memory by default. Kani fails
  `dyn_fn_pointer_dangling_fail` at the same line as `pointer invalid`, and `dyn_fn_pointer_uninit_fail` with a null or invalid pointer. With the counterexamples of Z3,
  the native oracle also disagrees on `dyn_fn_pointer_uninit_fail`: the program crashes, and ESBMC reports the uninitialised read. Miri (one input each) agrees with all
  18 and reports undefined behaviour for these 3.
- Mutation (both solvers): master's driver fails the 18. Of the 16 without `_uninit_arg_*`, swapping the arguments fails 4, one callee for every tag 3, and no call at all
  at least 11.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355 (43.9%) lower, the
  frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only. Of the 21, 5 stop at a `transmute` in the crate and 4 at a library call.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: a loop that calls such an object needs a bound, as k-induction has no inductive step for a call through a pointer.
- Next run: function contracts (esbmc#14656), or `sort_by_cached_key`.

## `transmute` of types with padding increment

Named next by the `transmute` increment above. It gets 2 Kani harnesses past the frontend. No irep2 extension, no FFI change and no shared code.

- Fixtures (new, 13): those in the matrix row, 11 with a verdict and 2 rejected. `unsupported_transmute_padding`, which transmuted `[u8; 8]` to a padded struct, now goes the other way.
- GOTO (`transmute_padding_bytes_pass`, `p` a `{ u8 a; u8 [3] anon_pad#1; u32 b; u16 c; u8 [2] anon_pad#4; }`): `ASSIGN p={ .a=(unsigned char)(0 | .. (_7[0] >> 0) .. << 0),
  .b=(unsigned int)(0 | .. (_7[4] >> 0) .. << 0 | .. (_7[5] >> 0) .. << 8 | ..`. `uninit_transmute_padding_fail`, after the assignment of `p`:
  `ASSIGN arbitrary$18=arbitrary$18 && arbitrary$17 - POINTER_OFFSET(&p) < 8 && !(.. - 0 < 1 || .. - 4 < 4)`, so bytes 1 to 3, and `ASSIGN rust_uninit=rust_uninit || arbitrary$18`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4446/4446, Z3 4.8.12 4420/4420; 26 are pinned to Bitwuzla.
  `unsupported_transmute_padding_length` came later and passes under both. Unit tests: 1042/1042. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `73bed1a84`, or the same rejection, for the 4433 older fixtures.
- Native oracle: 9 of 11 agree, 4 of the 5 passing ones on every input and `transmute_padding_pass` on boundary and 10000 random ones; the `_fail` ones with the counterexamples of each solver. The other 2, `transmute_padding_invalid_fail` and `uninit_transmute_padding_fail`, are undefined behaviour without a panic. Miri (one input each) agrees with
  all 11, reports these 2, and reports undefined behaviour in `unsupported_transmute_padding` and `_offset`. Kani 0.69.0: 9 of 11 agree; it has the expected verdict for the other 2 with `-Z valid-value-checks` and
  `-Z uninit-checks`.
- Random types, not kept as fixtures: 118 nests of structs (`repr(Rust)`, `C`, `packed`, `align`), tuples and arrays, each from bytes and then to a copy of the type. The values that the
  compiled program prints verify, and with one of them negated the program fails (Bitwuzla).
- Mutation (both solvers): master's driver rejects the 11. Without the skip over the result's padding 5 fail, over the source's 2, without the check that data comes from data
  `unsupported_transmute_padding` and `_offset`, without the padding left uninitialised 1, without the validity assertion 1.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): 357 (44.1%) lower against 355 (43.9%) on master, the frontend rejects 19 (2.3%) against 21
  (2.6%) and rustc 433 (53.5%). Conversion only, but for the 2 new ones: `LayoutRandomization/should_succeed` matches, and `should_fail` differs, as its failure needs Kani's
  `--randomize-layout`, which the frontend does not have. Both take 3 s under each solver.
- Coverage of the added C++ lines: 23 of 24, measured with the `*transmute*` fixtures. The other one reports a driver that admits data from padding. The driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: a failed verification in place of the rejection when data comes from padding, or function contracts (esbmc#14656).
- 
## Heap alignment increment (esbmc#14659)

`GlobalAlloc::alloc` returns a pointer aligned as its layout asks; the heap object was taken to be aligned to 16. `malloc` and `realloc` now take the alignment
as their last argument, which goto conversion keeps in `sideeffect2t::arguments` for a Rust program only. Symex gives it to the object as `#exact_alignment`,
or assumes it if it is symbolic or above 2^29. core's `maybe_is_nonoverlapping` has a model in
`runtime.rs` that compares addresses only within one object, with the new FFI operation `same_object`. No irep2 extension. Shared code: goto conversion, migration, `symex_mem` and
`symex_realloc`, and a check in `dereference.cpp` that reported a whole packed struct read from or written to bytes of no alignment.

- Fixtures (new, 14): `github_14659_{pass,fail,zeroed_fail,realloc_fail,vec_fail,vec_read_fail,box_fail,nondet_pass,nondet_fail,larger_element_pass,larger_element_fail,huge_fail}`
  and `copy_from_slice_ranges_{pass,fail}`. In C: `esbmc/packed_struct_in_packed_buffer{,_fail}`, `esbmc/plain_struct_in_packed_buffer_fail`.
- GOTO (`github_14659_realloc_fail`): `ASSIGN _0=MALLOC(signed char, _3, _5._inner_repr_trick.discriminant)`, `ASSIGN _0=REALLOC(ptr.pointer, new_size,
  _9._inner_repr_trick.discriminant)`.
- Rust fixtures, `testing_tool.py --timeout 120`, before master `9dd4a8810` was merged: Bitwuzla 0.9.0 4379/4379, Z3 4.8.12 4353/4354, where `slice_join_str_pass`
  ran out of time, before the model of `maybe_is_nonoverlapping`; 25 are pinned to Bitwuzla. After the merge: 404 fixtures on allocation, alignment, packing and what the merge added pass under both.
  Unit tests pass. Built with LLVM 18.1.3.
- Oracles: the native run agrees with the 7 fixtures that it can decide; the other 7 are misaligned accesses, or an address, that glibc happens to align. Miri
  (`-Zmiri-symbolic-alignment-check`) reports those accesses as undefined behaviour, panics in `vec_fail` for one of its first 5 seeds and agrees with the rest. Kani not run: it has the same gap (model-checking/kani#5129).
- Mutation (Bitwuzla): without the alignment of `malloc` 8 fixtures fail, without that of `realloc` 3, without the assumption `nondet_pass`, without the limit of
  2^29 `huge_fail`, without the lowered element's alignment `larger_element_pass`, without the change in `dereference.cpp` `packed_vec_pass` and the two C tests of packed structs.
  A `maybe_is_nonoverlapping` that is always true fails `copy_from_slice_ranges_fail`, one that requires two objects `copy_from_slice_ranges_pass`.
- Coverage: unmeasured.
- Limitations: those in the matrix row.
- Next run: `Vec` of an enum with one variant in a crate with `unsafe` code (esbmc#14665).
## `sort_by_cached_key` increment

Named next by five increments above. alloc's function is admitted beside the other slice sorts. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 20): those in the matrix row, all with a verdict. They replace `unsupported_sort_by_cached_key`.
- GOTO (`slice_sort_by_cached_key_cycle_pass`), for `while (index as usize) < i`: `ASSIGN _45=_46 < a`, `IF _45 == 0 THEN GOTO 15`, `ASSERT _160 // index out of bounds`,
  `ASSIGN _48=&slice.data[b]`, `ASSIGN b=_48->1`, `GOTO 14`. Each other index has that assertion too, and the `Vec` of keys is dropped at the end. Keys of 8 bytes take
  the instance with `usize` indices, `(u8, usize)` with `unsigned long int` and its padding; narrower ones take `u32`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4453/4453, Z3 4.13.3 4427/4427; 26 are pinned to Bitwuzla. Unit tests: 1042/1042.
  Built with LLVM 18.1.3.
- The driver writes the same MIR as master `9dd4a8810`, or the same rejection, for the 4433 other Rust files.
- Native oracle: 19 of 20 agree, the passing ones on every input but `_wide_pass`, which has boundary and random ones; the 9 `_fail` ones that panic also with the
  counterexamples of Z3. Kani 0.69.0: 18 of 20 agree. `slice_sort_by_cached_key_padding_fail` reads padding, which neither checks; Miri (nightly-2026-05-02) reports it
  at the same line. Kani gives no verdict for `slice_sort_by_cached_key_zst_pass` in 120 s.
- Mutation (Bitwuzla): master's driver fails the 20. Of the 16 without `_padding_fail`, `_zst_pass`, `_unit_key_pass` and `_drop_pass`, core's insertion sort replaced by
  nothing fails 10, and `ptr::swap` replaced by nothing 10.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): the driver writes the same output as master for all: 355 (43.9%) lower, the
  frontend rejects 21 (2.6%) and rustc 433 (53.5%). Conversion only. No Kani test calls the function.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `transmute` between structs with the same padding (2 harnesses), or function contracts (esbmc#14656).

## Formatting of trait objects increment (esbmc#13627)

`e.to_string()` of a `Box<dyn Error>`, the usual way to report an error in Rust, was rejected, as was every other use of a formatting trait through a `dyn`. Of 56 probe
programs over common constructs 24 were rejected; this one was chosen for how often programs use it, and it unblocks one of Kani's 19 rejected harnesses. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures: 48 with a verdict and 3 rejected. 10 that pinned a rejection (`unsupported_{to_string_dyn,dyn_debug_local,box_error_to_string,debug_builder_dyn,debug_map_dyn,debug_list_dyn,print_dyn,print_debug_object_twice,dbg_dyn,dbg_async}`)
  have a verdict now. `unsupported_dyn_core_trait`, `unsupported_recursive_member` and `recursive_static_unlowered_pass` need a type without a lowering, and use `dyn fmt::Pointer` for it.
- GOTO (`format_dyn_display_pass`), in `<dyn Display as Display>::fmt`: `IF _1.vtable == 0 THEN GOTO 1`, `IF _1.vtable == 1 THEN GOTO 2`, `GOTO 4`,
  `1: FUNCTION_CALL: _0=format::forward::<u8, 100>(_3, _2)`, `2: ASSIGN _4=(Celsius *)_1.data`, `FUNCTION_CALL: _0=<Celsius as Display>::fmt(_4, _2)`,
  `4: ASSERT 0 // unreachable MIR block reached`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4583/4583, Z3 4.8.12 4554/4555; 28 are pinned to Bitwuzla. The one without a verdict is
  `vec_sort_by_cached_key_string_fail` (esbmc#14740, pinned on master since). Three fixtures came later and pass under both. After a merge of master the 53 fixtures touched here pass under both. Unit tests: 1044/1044. Built with LLVM 18.1.3.
- The driver writes the same MIR as master `cabfd2024`, or the same rejection, for 4532 of the 4533 other fixtures; the last is `recursive_static_unlowered_pass` before its change.
- Native oracle: 48 of 48 agree, the passing ones on every input, the `_fail` ones with the counterexamples of Bitwuzla.
- Kani 0.69.0: 31 of 48 agree, 24 of them with `#[kani::unwind(50)]` or 20; 2 of the 31 (`box_error_unwrap_fail`, `format_dyn_result_fail`) fail at the same panic, for which Kani has no message. 14 have no
  verdict in 150 s, or 56 s with the bound of 20 (`box_error_from_text_to_string_*`, `box_error_to_string_*`, `format_builder_map_dyn_*`, `format_dyn_{debug,display,effect,options}_*`).
  `error_source_pass` and `error_display_fixed_*` differ: Kani runs the library of a beta of 2026-12-22, where a `TryFromIntError` reads "number too large to fit in target type". The pinned
  one prints "out of range integral type conversion attempted", as ESBMC has it. That text in `errors` must change with the pinned toolchain.
- Mutation (Bitwuzla): master's driver rejects the 45 fixtures with a verdict that existed then. Of these, with every `&dyn Debug` in core as panic metadata 18 fail, with `formats_itself` blind to a `dyn` 16, without `StringError` 7,
  with its `Debug` as `Display` 4, without the `&dyn Debug` fallback of `expand_debug` 6. A dispatcher that always takes the first type fails all 7 tried. `local_alloc_error_*` fail without the check that
  `StringError` is alloc's: a review found that false proof before the merge.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): 358 (44.3%) lower against 357 (44.1%) on master, the frontend rejects 18 (2.2%) against 19 (2.3%) and rustc 433
  (53.5%). Conversion only, but for the new one: `DynTrait/boxed_debug_cast` matches under both solvers. The 18 stop at: `transmute` in the crate 3, fn pointer comparisons 2, arguments of an extern function 2,
  constants 2, unsafe calls 2, local types 1, and a call, coercion or expression of the library 6 (paths and `OsStr` 3, `catch_unwind`, a closure's coercion, `str::parse`).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row. Two texts of different lengths behind one `dyn` need `--incremental-bmc`, as for a `String` in one `Result` on master.
- Next run: fields of type `bool`, `char`, enum, reference and `MaybeUninit` in a `union`, with the check of validity on reads; 6 of the probes stop at a `union`.

## Immutable statics in contracts and loop invariants increment

A false rejection found while checking the fixtures of esbmc#14703 against the contracts of esbmc#14715: a clause or an invariant that reads an immutable static was rejected
as one that may write memory, and so was replacing a function that reads one. The lowering stores the initializer of a static before each borrow, which
`may_write_memory` counted. No irep2 extension, no driver change and no shared code.

- Fixtures (new, 9): those in the matrix row, 6 with a verdict and 3 rejected.
- GOTO (`contract_clause_static_pass`), in the closure of `requires`: `ASSIGN main::LIMITS=const#8`, `ASSIGN const#10=&main::LIMITS`, `ASSERT _6 // index out of bounds`;
  in `index`: `FUNCTION_CALL: contract_clause$0=rust::index::{contract clause}(x)`, `ASSUME contract_clause$0 // contract requires`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4554/4554, Z3 4.13.3 4526/4526; 28 are pinned to Bitwuzla. Unit tests: 1044/1044.
  Built with LLVM 18.1.3.
- Native oracle: 6 of 6 agree, the 2 contract ones that fail also with the counterexamples of Z3; passing ones on boundary and 10000 random inputs, or with no input. Kani
  0.69.0: 6 of 6 agree. The 4 contract ones need the oracle of esbmc#14703.
- Mutation: master fails the 6 with a verdict under both solvers. With a `may_write_memory` that is always false, the 3 rejected ones fail (Bitwuzla).
- Kani suite: not measured again. `oracle/adapt_kani.py` writes no contract and no loop invariant, and nothing else calls `may_write_memory`.
- Coverage: unmeasured.
- Limitations: those in the matrix row.
- Next run: `transmute` between structs with the same padding (2 harnesses), if esbmc#14692 left any, or `old` and `assigns` in contracts.
## Oracle of function contracts (esbmc#14656)

`oracle/run_oracle.py` could not compile a fixture that calls `esbmc::requires` or `esbmc::ensures`. It now checks each clause natively where ESBMC does
(`oracle/contracts.py`), and gives it to Kani as `#[kani::requires]`, `#[kani::ensures]`, `#[kani::proof_for_contract]` and `#[kani::stub_verified]`. Test
infrastructure only.

- Native oracle on the 32 `contract_*` fixtures: 24 of 24 agree, with 10000 random inputs where the inputs are not exhausted. The other 8 follow from a contract that
  the body does not match or that is weaker than it, marked `esbmc-oracle: abstracted`, so only Kani can check them.
- Kani 0.69.0 (`-Zfunction-contracts`), 31 of them, without `contract_slice_replace_pass`: 23 agree, 6 of the 8 abstracted ones among them. 6 have no verdict, as Kani needs `Arbitrary` for a
  slice parameter or a struct result, and the copy does not name methods or closures: `contract_{closure_enforce_fail,generic_method_fail,generic_method_pass}` and
  `contract_{slice_replace_fail,struct_replace_fail,struct_replace_pass}`. 2 fail for a reason of the copy: `contract_mut_pass` needs `#[kani::modifies]`, and in
  `contract_guarded_pass` the proof of one function runs the other without its precondition.
- Not checked by either: `contract_slice_replace_fail` and `contract_struct_replace_fail`.
- Next run: contracts with `old` and `assigns`.
## `Rc<[T]>` and `Arc<[T]>` from raw pointers increment

Named by the verify-rust-std ledger: 8 of the 12 unsafe functions of Challenges 26 and 27. The FFI statement `rc_raw` takes the size of the allocation as its first operand, constant for a
sized `T`. A static shared by empty `Arc`s is accepted only for a value without bytes. No irep2 extension and no shared code.

- Fixtures (new, 34): `unsafe_{rc,arc}_slice_raw_new_padding_fail`, `unsafe_{rc,arc}_from_raw_padding_fail`, `unsafe_{rc,arc}_slice_raw_{pass,in_pass,length_pass,value_fail,length_fail,length_wrap_fail,padding_fail,interior_fail,foreign_fail,null_fail,align_fail,zero_fail,freed_fail,weak_count_fail}`
  and `unsafe_arc_slice_raw_{static_pass,static_length_fail}`. The `in_pass` ones were `unsupported_{rc,arc}_from_raw_in_slice`.
- GOTO (`unsafe_rc_slice_raw_length_pass`, a `[u32]`): `ASSERT !overflow("+", const#41, 23)`, `ASSIGN const#43=const#42 & 0xFFFFFFFFFFFFFFF8`, `ASSERT
  rust_layout_size[POINTER_OBJECT(const#44)] == const#43 && alloc_align[POINTER_OBJECT(const#44)] == 8 && POINTER_OFFSET(const#44) == 16 || const#44 == 0xFFFFFFFFFFFFFFFF`,
  `ASSERT *((unsigned long int *)((unsigned char *)const#44 - 16)) != 0`.
- Rust fixtures, `scripts/ci/rust_regressions.sh` (limit 120 s, 300 s for `THOROUGH`): Bitwuzla 0.9.0 4522/4522, Z3 4.8.12 4493/4494; 28 are pinned to Bitwuzla. The one without a
  verdict, `vec_sort_by_cached_key_string_fail`, has none in 200 s on master either, with the same GOTO program (esbmc#14740). Unit tests: 1044/1044. Built with LLVM 18.1.3.
  That was before the padding fix below; after it and a merge of master, the 390 fixtures that name one of these functions or a contract pass: 776 runs, 4 are pinned to Bitwuzla.
- False proof fixed on the way, on master for a sized `T`: `Rc::new` and `Arc::new` move the value in without a cast, so the padding at the end of the allocation counted as initialised and
  a read of it through `from_raw` of a larger type verified. In a crate that calls these functions the padding of every type is tracked now. Miri reports the 4
  fixtures `*_{new_padding,from_raw_padding}_fail` too; without the fix they read SUCCESSFUL. The same read through the raw pointer alone, without `from_raw`, is still missed (esbmc#14742).
- Oracles, for the other 30: of the 22 `_fail` fixtures, the native run agrees with the 4 that panic in the crate. Miri reports undefined behaviour in the other ones but `unsafe_arc_slice_raw_zero_fail` and
  `unsafe_arc_slice_raw_static_length_fail`, which break the documented contract of the functions ("the strong count must be at least 1", the same size as the original value) where alloc
  happens to do nothing undefined. Kani 0.69.0 gives the expected verdict for 23 of 30; it has no check for the other accesses of `padding`, `align` and `static_length`, and ran out of 120 s on
  `unsafe_arc_slice_raw_{pass,zero_fail}`. Native run and Miri agree with the 8 passing ones.
- Mutation (Bitwuzla): each conjunct of the check, the overflow assertion, the count check, the rounding, the static and its restriction to values without bytes, replaced by true or removed,
  fails at least one fixture.
- Coverage: unmeasured.
- Limitations: those in the matrix row.
- Next run: esbmc#14742, then `Box<[T]>::from_raw` and `Box<str>::from_raw` (Challenge 29), then the `dyn` forms.

## UTF-8 contract increment (PR vrs/any-length-slice-operations)

Crates of verify-rust-std challenges 26, 27 and 29 need a `str` of any length. The crate's calls of the `unsafe` functions that make a `str` go to `utf8` in `runtime.rs`.
No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 21): `unsafe_utf8_*` (16) and `unsafe_str_get_unchecked_*` (5). `unsupported_unsafe_closure_call` now calls `String::as_mut_vec`, which is still rejected.
- GOTO (`unsafe_utf8_any_length_pass`, `utf8::check`): `ASSIGN i=NONDET(unsigned long int)`, `ASSIGN _3=(unsigned char)(i < _4)`, `FUNCTION_CALL: _5=rust::esbmc::utf8::valid_at(text, i)`,
  `ASSERT 0 // from_utf8_unchecked requires valid UTF-8`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4566/4566, Z3 4.8.12 4537/4538; 28 are pinned to Bitwuzla. `vec_sort_by_cached_key_string_fail` runs out of time under
  Z3 4.8.12, with master's driver too, which writes the same GOTO program. The suite ran before
  `utf8_model` matched by definition; the 29 fixtures that name these functions pass after it. Unit tests: 1044/1044. Built with LLVM 18.1.3.
- Oracles: the native run agrees with the 5 passing fixtures. std does not check the contract, so it cannot replay the 16 `_fail` ones; with `from_utf8` and `get` in place of the unchecked functions
  each of them panics for some input, and no passing one does. Kani 0.69.0 (unwind 6) agrees with the 5 passing ones. It does not check the contract either: it verifies 15 of the
  `_fail` ones and fails `unsafe_str_get_unchecked_oob_fail` at the pointer instead.
- Mutation (Bitwuzla): 18, each failing at least one fixture: the assertion, each bound on the first and the second byte, the third and the fourth byte, the end of the text, the two rules on a
  continuation byte, and each of the redirected functions.
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: as in the ledger.
## `bool` and `char` union fields increment

Named next by the increment above. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 26): those in the matrix row, 24 with a verdict and 2 rejected. They replace `unsupported_union_bool` and `unsupported_union_struct_bool`.
- GOTO (`union_bool_match_invalid_fail`): `ASSIGN b.byte=_2`, `ASSERT b.flag <= 1 // read of an invalid value`, `IF b.flag == 0 THEN GOTO 1`.
  `union_struct_bool_invalid_fail` has `ASSERT b.flags.on <= 1` before the struct is read.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4610/4610, Z3 4.8.12 4581/4581; 29 are pinned to Bitwuzla.
  `memrchr_rfind_pass` ran out of time under Bitwuzla on a loaded machine and passes alone in 58 s; its GOTO program is that of master's driver. Unit tests: 1044/1044. Built with LLVM 18.1.3.
- Oracles: the native run agrees with 12 of 24, the 9 passing ones (6 on every input, `union_char_pass`, `_char_array_pass` and `union_struct_bool_pass` on boundary and 10000
  random ones) and the 3 `_fail` ones that panic. The other 12 have undefined behaviour and no panic; Miri (nightly-2026-05-02, one input each) reports all 12, and nothing in
  the 9. Kani 0.69.0 agrees with the same 12 of 24. With `-Z valid-value-checks -Z uninit-checks` it also fails `union_bool_ref_invalid_fail`, `union_char_uninit_fail` and
  `union_struct_char_padding_fail` for the same reason; it has no check of a union's field read by name.
- Mutation (both solvers): master's driver fails the 24. Without the check of a union's field 8 fail, with `char` taken as valid for any bits 2.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): each harness has the same outcome as with master's driver `d65a84ca9`: 358 (44.3%) lower,
  the frontend rejects 18 (2.2%) and rustc 433 (53.5%). Conversion only. The 18 stop at a call (6, 2 of them `unsafe`), a `transmute` in the crate (3), a local's type (1), a comparison of `fn` pointers (2),
  an argument of an `extern` function (2), a constant (2), an unsize coercion (1) and another expression (1).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: enums without fields and `NonZero` in a `union`, which need the same check, or constants of union type.

## `realloc` of any length increment

Challenges 17, 23, 24 and 25 of verify-rust-std need a `Vec` of any length; the numbers for their crates are in
`docs/roadmap/verify-rust-std-challenge-prs.md`. No frontend change: the change is in `copy_memory_content` of `goto-symex`, shared with C.

- Fixtures (new, 10): those in the matrix row, and 8 C tests `regression/esbmc/realloc24_any_size*`.
- GOTO (`unsafe_realloc_any_length_pass`, `std::alloc::realloc`): `ASSIGN _0=REALLOC(ptr.pointer, new_size);`, `ASSUME _0 != 0`, then
  `ASSIGN rust_layout_size[POINTER_OBJECT(_0)]=new_size;`. The same as on master.
- Rust fixtures: Bitwuzla 0.9.0 4375/4375, Z3 4.13.3 4350/4350; 25 are pinned to Bitwuzla. Under Z3, 3 failed in the loaded run and pass alone
  (`chars_count_nondet_pass` in 123 s, as on master). Run before master was merged; the 8 new ones pass again after it.
- Native oracle and Kani 0.69.0: both agree on 6 of 8. `unsafe_realloc_any_length_{oob,uninit}_fail` do not panic natively, and Miri (nightly-2026-05-01)
  reports both on concrete lengths; Kani fails the first at its value assertion, not at the access.
- Mutation (Bitwuzla): with master's symex the 3 `_pass` fixtures fail. The index bound, the guard and the contents of the new part are pinned by the C tests.
- Z3 4.8.12, the version of the CI job, needs 141 s for `vec_reserve_any_length_pointers_pass`, over the limit of 120 s, and 61 s with at most 64 elements. It is pinned to
  Bitwuzla (4 s). `unsafe_realloc_any_length_pointers_{pass,fail}` (new) call `realloc` itself and keep the property under Z3 (2 s). Both agree with the native oracle; Kani
  was not run on them. With the copy bounded to 128 bytes `_pass` is FAILED under Bitwuzla (no verdict from Z3 in 60 s); with the later bytes zeroed `_fail` is SUCCESSFUL under both.
- `vec_reserve_any_length_fail` had no verdict in 170 s there; its wrong property now also has `v.capacity() > n`, as in `_pass` (45 s, and the native oracle agrees). It is pinned to Bitwuzla too, as the time
  of Z3 4.13.3 for its first form went from 14 s to over 200 s between two builds.
- Z3 4.8.12 had no verdict for `format_debug_binary_heap_fail` (`unknown: incomplete`) while the copy was a quantified axiom; it is a lambda of Z3 before 4.8.15 now. Later ones keep the axiom, as they give up on the lambda in `vec_sort_by_fail`. See the ledger.
- Coverage: unmeasured.
- Limitations: those in the matrix row.

## Padding reached without a cast increment (esbmc#14742)

A read of padding through a pointer stepped out of a field was verified, as only pointer casts turned on the tracking of padding. So was one through a `dyn` pointer cast to `*const u8`: the cast did not count for the type of the value. No irep2 extension, no FFI or driver change and no shared code.

- Fixtures (new, 21): `github_14742_{,rc_}{pass,fail}`, `uninit_step_{as_ptr,element,copy,enum,slice_tail,sibling,array}_{pass,fail}`, `uninit_dyn_padding_{pass,fail}` and
  `unsupported_contract_padding`, which master verifies.
- GOTO (`github_14742_fail`), new after `ASSIGN s={ .a=1, .b=2, .c=3 }`: `ASSIGN rust_tracked_object=arbitrary$25 ? POINTER_OBJECT((unsigned char *)(&s)) : rust_tracked_object` and
  `ASSIGN rust_uninit=rust_uninit || arbitrary$25`, where `arbitrary$25` holds only for a byte of `s` outside its fields; before `ASSIGN x=*_4`:
  `ASSERT !(rust_uninit && rust_tracked_object == POINTER_OBJECT((unsigned char *)_4) && rust_tracked_offset - POINTER_OFFSET((unsigned char *)_4) < 1) // read of uninitialised memory`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`), 4 jobs: Bitwuzla 0.9.0 4703/4703, Z3 4.8.12 4672/4672; 31 are pinned to Bitwuzla. Unit tests: 1044/1044. Built with LLVM 18.1.3.
- Time: the 1972 fixtures whose source has `unsafe` take 12% longer over both solvers; the slowest to change is `hash_set_growth_tombstone_fail`, 65 s to 88 s.
- Oracles: Miri (`-Zmiri-tree-borrows`, the nondeterministic inputs replaced by constants) reports a read of uninitialised memory in the 10 `_fail` fixtures and nothing in the 10 passing ones. The native run
  and Kani 0.69.0 have no such check: they agree with the passing ones and verify the `_fail` ones.
- Mutation (both solvers): on master the 10 `_fail` fixtures read SUCCESSFUL. Without the rule for `dyn`, `uninit_dyn_padding_fail` does. Without the rule for borrows 8 do, without the one for the unsize coercion `uninit_step_slice_tail_fail`, with the type of
  the whole value only and not of its parts `uninit_step_sibling_fail`, with an index inside a field taken as the start of the value `uninit_step_element_fail`. No fixture tells the exclusion of
  enum payloads from that start: a payload's type has rustc's padding. The one of wrappers saves time only (21 hash table and lazy fixtures: 90 s with it, 110 s without).
- Coverage: each added C++ line runs in these fixtures (gcov of `rust_mir.cpp` at `-O0`).
- Next run: as in the ledger.

## Enum and `NonZero` union fields increment

Named next by the `bool` and `char` increment. `discrete_data` in the driver accepts enums without fields and pattern types. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 28): those in the matrix row, 25 with a verdict and 3 rejected. They replace `unsupported_union_enum` and `unsupported_union_non_zero`.
- GOTO (`union_enum_gap_invalid_fail`, variants 1 and 4): `ASSERT (unsigned char)b.level.discriminant == 1 || (unsigned char)b.level.discriminant == 4 // read of an invalid value`,
  `ASSIGN level=b.level`. `union_non_zero_invalid_fail` has `ASSERT (unsigned short int)b.value.0.0 >= 1 && (unsigned short int)b.value.0.0 <= 65535` before the read.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4708/4708, Z3 4.8.12 4677/4677; 31 are pinned to Bitwuzla. Unit tests: 1045/1045. Built with LLVM 18.1.3.
- Oracles: the native run agrees with 13 of 25, the 11 passing ones (on every input, but `union_enum_array_pass`, `union_struct_enum_pass`, `union_struct_enum_padding_pass` and
  `union_duration_pass` on boundary and 10000 random ones) and the 2 `_fail` ones that panic. The other 12 have undefined behaviour that native code does not report; Miri
  (nightly-2026-05-02, one or two inputs each) reports all 12 for the reason ESBMC gives, and nothing in the 11. Kani 0.69.0 agrees with the same 13 of 25. With `-Z valid-value-checks -Z
  uninit-checks` it also fails `union_enum_ref_invalid_fail` and `union_struct_enum_padding_fail` for the same reason (not run on the `duration` and `align` ones); it has no check of a union's field read by name.
- Mutation: master's driver fails the 25 under both solvers. Under Bitwuzla, without the check of a union's field 7 fail, with enums that have fields accepted 2, with enums of size zero accepted 1,
  without pattern types 6.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `b08ec60`, 809 harnesses, 319 dropped): each harness has the same outcome as with master's driver: 358 (44.3%) lower, the frontend rejects 18 (2.2%)
  and rustc 433 (53.5%). Conversion only. The 18 stop at a call (6, 2 of them `unsafe`), a `transmute` in the crate (3), a comparison of `fn` pointers (2), an argument of an `extern` function (2),
  a constant (2), a local's type (1), an unsize coercion (1) and another expression (1).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: constants of union type and `transmute` of a union, which stop both rejected harnesses of `Uninit/fixme_union_copy_padding.rs`.

## Constants and `transmute` of unions increment

Named next by the increment above. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 45): those in the matrix row, 41 with a verdict and 4 rejected. They replace `unsupported_union_constant` and `unsupported_union_transmute`.
- GOTO (`union_transmute_to_fail`, `[u8; 4]` to a union with a `u32`): `ASSIGN const#15=&const#14`, `ASSIGN const#16=(unsigned char [4] *)const#15`, `ASSIGN *const#16=_7`, `ASSIGN u=const#14`.
  `union_transmute_bool_invalid_fail` reads in the other direction: `ASSERT !(rust_uninit && ...) // read of uninitialised memory`, `ASSIGN const#11=(unsigned char)(*const#10)`,
  `ASSERT const#11 <= 1 // read of an invalid value`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4764/4764, Z3 4.13.3 4733/4733; 31 are pinned to Bitwuzla. 4 of these runs ran out of time beside other jobs and pass alone in 53 to 192 s:
  `memrchr_rfind_pass` (both), and `float_log_pass` and `string_remove_matches_shift_fail` (Z3). That was before the last 8 of the 45 and a merge of master; after it 434 fixtures, those on unions, `transmute`, constants, statics and `from_raw` of a `Box`, pass under both. Unit tests: 1047/1047. Built with LLVM 18.1.3.
- The driver writes the same MIR as master's, or the same rejection, for the other 4724 fixtures.
- Oracles: the native run agrees with 31 of 41, the 20 passing ones (on every input, but those with wider inputs on boundary and 10000 random ones) and the 11 `_fail` ones that panic, these also with the counterexamples of Z3.
  The other 10 have undefined behaviour and no panic; Miri (nightly-2026-05-02, one to four inputs each) reports all 10 for the reason ESBMC gives, and nothing in the 20.
  Kani 0.69.0 agrees with the same 31 of 41: `union_transmute_enum_invalid_fail` fails at the same check, which Kani words differently.
- Mutation (Bitwuzla): master's driver fails the 41. Each of these fails at least 2: no check of validity after a `transmute`, the source always the object whatever the alignments, the first field of integers constructed
  whatever its data, a field constructed whatever bytes are initialised, no field constructed, uninitialised bytes copied as any others, an array of structs read through the pointer.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `5dce05b`, 809 harnesses): 360 (44.5%) lower against 358 (44.3%) on master, the frontend rejects 16 (2.0%) against 18 (2.2%) and rustc 433 (53.5%). Conversion only, but
  for `Uninit/fixme_union_copy_padding`: its 7 harnesses, 2 of them new, fail as the file says they should, under both solvers. The 16 stop at a call (6, 2 of them `unsafe`), a comparison of `fn` pointers (2), an argument of an
  `extern` function (2), a `transmute` in the crate (2), a constant (1), a local's type (1), an unsize coercion (1) and another expression (1).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: comparison of `fn` pointers, or arguments of `extern` functions, which stop 2 harnesses each.

## Copies with several targets increment (PR vrs/copy-several-targets)

- 4 fixtures, `vec_extend_symbolic_length_{pass,fail}` and `unsafe_copy_several_targets_{pass,fail}`, and 12 tests in C (`regression/esbmc/github_14390_*`).
- On master none of the 4 has a verdict in 60 s: symex unwinds the byte loop of the copy. Each has its expected verdict with this PR, in at most 5 s.
- Native oracle: agrees on 4 of 4. Kani 0.69.0 agrees on the 2 `unsafe_copy_*` ones; it was not run on the `vec_*` ones.
- `vec_extend_symbolic_length_fail` is pinned to Bitwuzla: Z3 4.13.3 finds no counterexample in 60 s. Its `_pass` twin and the 12 C tests have the same verdict under both solvers.
- Rust fixtures, limits of `scripts/ci/rust_regressions.sh`, 4 jobs: Bitwuzla 0.9.0 4707/4707, Z3 4.13.3 4675/4675; 32 are pinned to Bitwuzla.
- Coverage: unmeasured.

## Case mappings of `char` increment

Chosen by probes, as no construct stops more than 4 harnesses of the Kani suite: of 57 short programs of common std calls 15 were rejected, and this is the smallest of them that is
not a new type. No irep2 extension, no FFI change, no C++ change and no shared code.

- Fixtures (new, 12): those in the matrix row. They replace `unsupported_char_to_uppercase`.
- GOTO (`char_to_lowercase_pass`, `unicode_data::conversions::to_lower`, `c` an `unsigned int`), for each range: `ASSIGN _9=65 <= c`, `ASSIGN _10=c <= 90`,
  `ASSIGN _8=_9 && _10`, `ASSIGN _7=_8 ? 32 : _11`, `ASSIGN offset=_7`; in `char::from_u32`:
  `ASSERT (unsigned int)i <= 1114111 && ((unsigned int)i < 55296 || (unsigned int)i > 57343) // transmute to an invalid char`.
- Rust fixtures, `testing_tool.py --timeout 120` (300 for `THOROUGH`): Bitwuzla 0.9.0 4766/4766, Z3 4.13.3 4735/4735; 31 are pinned to Bitwuzla. Unit tests: 1047/1047. Built with LLVM 18.1.3.
  That was before a merge of master with the union increment; after it the driver writes the same output as master's for the other 4794 fixtures, and the 235 on `char`, `str` classes and unions pass again
  under both solvers.
- Native oracle: 12 of 12 agree, and the 6 `_fail` ones also with the counterexamples of Z3. `oracle/char_classes.rs`: both mappings equal std's for all 1112064 characters. The
  assertions of the four `_pass` fixtures with a symbolic `char` also hold natively for each of them.
- Kani 0.69.0 (120 s): 3 of 12 agree, `char_case_iterator_{pass,fail}` and `char_case_string_fail`. The other 9 ran out of time and give no verdict: 8 search core's tables for a symbolic `char`, and `char_case_string_pass` builds four strings.
- Mutation (Bitwuzla): master's driver fails the 12. Each of these fails at least one: no mapping of `a` to `z`, a range one short, every character of an `every second` range, no
  second character, no third one, no mapping of U+0130, `to_upper` in place of `to_lower`, `next` in place of `next_back`. A mapping of U+10428 to U+1044F left out fails no fixture,
  but `oracle/char_classes.rs`.
- Kani suite (`oracle/adapt_kani.py`, Kani checkout `5dce05b`, 809 harnesses, 319 dropped): before that merge each harness had the same outcome as with master's driver: 358 (44.3%) lowered, the frontend
  rejected 18 (2.2%) and rustc 433 (53.5%). Conversion only; none calls a case mapping. The 18 stop at a call (6, 2 of them `unsafe`), a `transmute` in the crate (3), a comparison of
  `fn` pointers (2), an argument of an `extern` function (2), a constant (2), a local's type (1), an unsize coercion (1) and another expression (1).
- Coverage: no C++ line is added; the driver's is unmeasured.
- Limitations: those in the matrix row.
- Next run: `str::to_uppercase` and `to_lowercase` (the latter maps a final sigma by its context), then the other rejected probes: `String::from_utf8_lossy`, `CString::new`, `io::Cursor`,
  `io::Error::new`, `DefaultHasher::new`, `str::parse` of a float or an `Ipv4Addr`, `format!` of a float, `Condvar`, `mpsc`, `catch_unwind`, `Path`, `OsString`.
