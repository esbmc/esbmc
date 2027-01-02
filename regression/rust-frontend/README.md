# Experimental Rust frontend regressions

This experimental frontend supports standalone Rust files on native
Linux x86_64 and macOS arm64. `--rust-edition` sets their edition, 2021 by default. ESBMC runs the pinned Rust compiler in a separate
process, `esbmc-rust-driver`, which writes the typed MIR to a temporary file.
The frontend lowers that MIR to IREP2 function
bodies for shared GOTO conversion. It is off by default.
It handles `bool`, `()`, 8- to 128-bit integer locals with Rust's
arithmetic panics, `f32` and `f64` (IEEE 754 arithmetic including `%` (fmod), comparisons and
saturating `as` casts, and the exactly specified methods `abs`, `sqrt`,
`mul_add`, `floor`, `ceil`, `trunc`, `round`, `copysign`, `min` and `max`, and `sin` and `cos` as a sound enclosure: NaN for a NaN or an infinity, exact at zero, otherwise any value in [-1, 1]; `exp`, `exp2`, `ln`, `log2` and `log10` as intervals around the result; `powi` and `powf` as a sign enclosure), tuples, structs (also `repr(packed)` ones of alignment 1), enums (also recursive ones, such as linked lists and trees), unions of integers, `bool`, `char`, `f32`, `f64`, `()`, `NonZero`, `Duration` and enums without fields, and of arrays, tuples, structs and unions of these other than floats and `()`, and fixed-size arrays of them (`==` on arrays of
scalars and on nested arrays, `array::from_fn`, `map`, `each_ref`, `each_mut`, `clone`), shared and
mutable references, slices borrowed from arrays (indexing, `.len()`, slice
and subslice patterns, range slicing, iteration (also over zero-sized elements) with `iter`, `iter_mut` and
core's iterator adaptors, `sort`, `sort_by`, `sort_by_key` and their `_unstable`
forms, the stable ones on at most 20 elements unless they are scalars; `sort_by_cached_key`; `concat` and `join` of strings, slices, arrays and `Vec`s; `repeat`; `rotate_left` and `rotate_right`), `char` classes (`is_alphabetic`, `is_numeric`, `is_alphanumeric`, `is_lowercase`, `is_uppercase`, `is_whitespace`, also as `str` patterns), string slices (`&str` literals, `len`, `as_bytes`,
`bytes`, `chars`, range slicing, `char::encode_utf8`, `split` and `match_indices` with a `char` or `&str` pattern, `find`, `rfind`, `contains`, `replace`, `replacen`, `repeat`, `to_ascii_uppercase`, `to_ascii_lowercase`), `CStr` built from byte slices (`from_bytes_with_nul`, `from_bytes_until_nul`, and its safe methods), thin raw pointer comparisons by address
(`==` and `!=` also between different live objects, `ptr::eq`, `Rc::ptr_eq`), constant
references (to scalars, aggregates and slices), tuple, struct, enum and array
constants, immutable statics, `assert_eq!` and `assert_ne!`, formatted panic messages
(`panic!`, `assert!`, `assert_eq!` and `unreachable!` with format arguments,
reported with each placeholder as `{}`), and calls to free functions,
`impl` methods and trait default methods of the same crate, generic ones
lowered once per instantiation, including derived `==`, `PartialOrd` and
`Ord`, `Clone` of tuples and closures, closures called
directly or through `Fn`, `FnMut` and `FnOnce` bounds, function pointers
(fn items, tuple-struct and variant constructors and non-capturing closures coerced to `fn`, `fn` pointer constants and statics, calls through them, fn items and pointers passed
as `Fn` bounds, tuple-struct and variant constructors as `Fn` values, `Box::new` as either), and calls into
`core` functions whose MIR rustc exports (integer methods, operator traits,
`Option` methods, `Result::unwrap` and `expect`, and `const fn`s that export only their const-evaluation MIR such as `str::from_utf8`), once per call site, and `&dyn Trait` calls on crate-local
traits, on core traits other than `fmt::Pointer` and `fmt::Write` (`dyn Iterator`, `dyn Error`) and on `Fn`/`FnMut` (closures, fn items and `fn` pointers), also through a `&dyn Trait` in a constant or static, `dyn` of auto traits (`Box<dyn Send>`), `TypeId` equality and the downcasts of `dyn Any` and `dyn Error`, `Box<T>` (allocation, dereference, drop, `==`, `<` and `cmp` of the contents, `Box::default`, `Box::clone`, `Box::write` of `Box::new_uninit`, `new_zeroed`, `new_uninit_slice`, `new_zeroed_slice`; also its unstable functions, such as `new_in`, `try_new`, `into_array` and in `unsafe` code `from_non_null`, with the allocator `Global` only), `ThinBox` (of a `dyn` only if no `unsafe` code of the crate uses raw pointers), `Box<[T]>` and `Box<str>` from a slice, a `str`, an array, a `Vec`, a `String` or an iterator and back (`into_boxed_slice`, `into_boxed_str`, `collect`, `into_vec`, `into_string`), `From` for `Box<dyn Error>` (`?`) from an error type, a `String`, a `Cow<str>` or a `&str`, `Box<dyn Trait>` (with upcasts to supertraits) of
crate-local traits, those core traits and `Fn`/`FnMut`/`FnOnce` (dynamic calls, drop with the concrete type's destructor), drop glue (boxes inside
`Option`, structs, enums, tuples and arrays, user `Drop` impls), `Vec<T>` of sized elements, also with drop glue
(`new`, `with_capacity`, `vec![a, b]`, `vec![x; n]`, `push`, `pop`, `insert`, `remove`, `swap_remove`, `split_off`, `drain` and `splice`, `len`, `is_empty`, `spare_capacity_mut`, `extend_from_within`, `retain`, `dedup`, indexing, loops over `v`, `&v` and `&mut v`, drop; the allocator is modelled as
`malloc`, `realloc` and `free` and never fails), `VecDeque<T>` of sized elements, also with drop glue (`new`, `with_capacity`, `push_back`, `push_front`, `pop_back`, `pop_front`, `len`, `front`, `back`, indexing, `insert`, `remove`, `drain`, `append`, `split_off`), `LinkedList<T>` of sized elements (its stable methods), `BTreeMap` and `BTreeSet` of sized elements, `HashMap` with std's hasher and keys whose `Hash` and `Eq` are derived or std's own (an iteration order is any permutation; not `capacity` or `extract_if`), `HashSet` likewise (also its set operations), both also with `BuildHasherDefault` of a hasher that allocates nothing and depends only on the key, `Rc<T>` and `rc::Weak<T>` of sized `T`, `Arc<T>` and `sync::Weak<T>` of sized `T` (`Rc` and `Arc` also from `new_uninit` and `new_zeroed`), `UniqueRc` and `UniqueArc` (feature `unique_rc_arc`, with the allocator `Global` only), `Rc`, `rc::Weak`, `Arc`, `sync::Weak`, `Pin<Box>` and `Pin<Rc>` of the `dyn` types above, also inside a `RefCell` or `Mutex` (`Rc<RefCell<dyn Trait>>`), structs whose last field is a slice, `str` or `dyn` value behind a pointer, `Rc<[T]>` and `Arc<[T]>` coerced from arrays or built from a slice, an array, a `Vec`, a `Box`, a string or an iterator (of elements aligned to at most 16 bytes), with `new_uninit_slice`, `new_zeroed_slice` and `make_mut`, `default` of `Arc<[T]>`, `Arc<str>` and `Arc<CStr>`, `*const [u8]` cast to a struct of integers with a slice or `str` tail, `Mutex<T>` and `RwLock<T>` of sized `T` without contention (`lock`, `try_lock`, `read`, `write`, `get_mut`, `into_inner`; locking a held mutex fails the verification as a deadlock, and no mutex is ever poisoned), `Once`, `OnceLock<T>` and `LazyLock<T>` of sized `T` on Linux (their stable methods; running the initializer again from itself, or waiting for a `Once` that has not run, fails the verification as a deadlock), `String` (`String::from(&str)`, `to_owned`, `to_string`, `len`, `as_str`, `push`, `push_str`, `pop`, `drain`, `retain`, `replace_range`, `clone`, `clone_from`, `==` with `&str`, drop; `from_utf16`, `from_utf16_lossy` and the `le` and `be` forms of both (`from_utf16le_lossy` lowers, but rarely gets a verdict); `<[T]>::to_vec`; `ToOwned` of slices and `Clone` types), `Cow` of strings, slices and sized types (`to_mut`, `into_owned`, `clone`, comparisons, `+`, `+=`, conversions, formatting; not `String::from_utf8_lossy`), `to_string` of integers, `bool`, `char`, strings and types with a `Display` impl in the crate, `format!` with `{}` of integers, `bool`, `char`, `str` and `String`, `{:?}` of integers, `bool`, `char`, `str` and `String`, `{:x}`, `{:X}`, `{:o}` and `{:b}` of integers, and references to those, also with a constant width, a constant precision, an ASCII fill, an alignment, `+`, `#` and `0`, `write!` and `writeln!` of the same to a `String`, all of these also of types with their own `Display`, `Debug` or radix impl, also a derived `Debug` or one written with `debug_struct`, `debug_tuple`, `debug_list`, `debug_set` and `debug_map` (also `{:#?}`), and `{:?}` of `Option`, `Result`, tuples, `()`, `Box`, `Rc`, `Arc`, arrays, slices, `Vec`, `VecDeque`, `LinkedList`, `BTreeSet`, `BTreeMap`, `HashSet` and `HashMap` of these, and of `Cell`, `RefCell`, `OnceCell`, `LazyCell`, `OnceLock` and `LazyLock`, `format_args!` of a literal as a `&dyn Debug`, `to_string` of types with their own `Display` impl, single-threaded atomics (`AtomicBool` and the integer atomics:
`load`, `store`, `swap`, `fetch_*`, `compare_exchange`, fences), and
`transmute` and `to_`/`from_{le,be,ne}_bytes` between integers and arrays, tuples and structs of integers (with padding only where no integer of the result would come from it), `transmute` in the crate also to and from `bool`, `char` and enums without fields, alone or in such arrays, tuples and structs, and between `f32` or `f64` and the unsigned integer of its width, `unsafe` pointer arithmetic (`offset`, `add`, `sub`, `offset_from`), `from_utf8_unchecked` of `str` and `String` and `str::get_unchecked` in `unsafe` code, with their contracts asserted, `ptr as usize`, `usize as *const T`, functions as raw pointers and addresses (`f as *const ()`, `f as usize`) and the `transmute` of a thin raw pointer to a `fn` pointer, null raw pointers (`ptr::null`, `null_mut`), raw pointer constants (`!0 as *mut T`), `static mut` thin raw pointers, `static mut` (read and written in `unsafe` through its address), `extern` statics of scalar type (an arbitrary value), calls of `extern` functions with an integer, float, `bool` or `()` result and arguments that hold no pointer but a shared reference, or a `&mut` one to integers, floats and `bool`s in structs, tuples and arrays (an arbitrary result; each call may also write what its `&mut` arguments point to, which it is assumed not to keep, and every `extern` `static mut`; also through a `fn` pointer to one that is not variadic) and statics with interior mutability, `async fn` and `async` blocks (with `.await`, polled through `Future::poll`, also as `Pin<Box<dyn Future>>`), `thread_local!` statics of types without drop glue (`with`, `try_with` and the `Cell` and `RefCell` methods of `LocalKey`), creating raw pointers (`&raw const`), and `for` loops over integer and
`io::Write` of `Vec<u8>` and `&mut [u8]`, `io::Read` and `BufRead` of `&[u8]`, `Read` and `Write` of `VecDeque<u8>` and of impls in the crate, and `io::Error` from an `ErrorKind` or an `errno` (not `Error::new`, `read_line`, `lines`, `Cursor`, `dyn Read` or the standard streams),
`char` ranges (`a..b`, `a..=b`, `.rev()`) with core's unsafe-precondition
checks enabled,
`std::process::exit`, which ends the run without a failure whatever the status, `std::process::abort`, which fails the verification, and `ExitCode::from`,
and `print!`, `println!`, `eprint!`, `eprintln!` and `dbg!` of scalars, text, collections and values with a derived or user `Display` or `Debug` impl, which runs if it can have an effect (output is not modelled);
`esbmc::any_<type>()` returns a nondet value of that scalar type and
`esbmc::assume` restricts it; `esbmc::loop_invariant(|| condition)` right before a loop of
the crate states what holds whenever control reaches its head, which `--loop-invariant-check`
proves and then uses in place of unwinding (one call per loop: join conditions with `&&`). `esbmc::requires(|| condition)` and
`esbmc::ensures(|result: &T| condition)` at the start of a function state its contract, which
`--enforce-contract` proves and `--replace-call-with-contract` uses in place of the body, if the
function writes no memory and returns plain data. Cargo projects, std and alloc calls other than those, `fn`
pointers to a library `unsafe fn`, core
functions without exported MIR, polymorphic recursion deeper than 8 instances of one function, diverging user
calls, a `#[global_allocator]` other than `System`, assembly, items in a section that the C runtime may read (`.init_array`),
definitions of a symbol that the library declares or rustc calls (`malloc`, `write`, `fmod`),
a result of `main` in a crate with its own `Termination` or handwritten `Debug` impl, or `Drop` impl if it is dropped,
`str` comparison, `fn`
pointer comparisons, raw pointers through which the vtable's address in a `dyn` pointer could be read or written as another value, `dyn` of `fmt::Pointer` and `fmt::Write`, ordering or hashing a `TypeId`, `Box<str>::from` of a `String`,
`make_contiguous` of a `VecDeque` of elements that are not integers, other `Vec` methods, comparing wide raw pointers, threads, `unsafe` code other than raw pointer dereferences and calls to `mem::zeroed` (of types whose all-zero pattern is valid), `NonZero::new_unchecked`, `NonZero::from_mut_unchecked`, `MaybeUninit::assume_init` (also `_read`, `_ref`, `_mut` and `_drop`; the last three also of a slice of them, which `write_copy_of_slice` and `write_clone_of_slice` fill), `assume_init` of a `Box`, `Rc` or `Arc` of one or of a slice of them, `ManuallyDrop::drop` and `take`, `downcast_unchecked` of a `Box`, `Rc` or `Arc` of `dyn Any`, `downcast_unchecked_ref` and `downcast_unchecked_mut`, `hint::assert_unchecked`, `ptr::add`, `sub`, `offset`, `byte_add`, `byte_sub`, `byte_offset`, `byte_offset_from`, `read`, `write`, `copy_nonoverlapping`, `copy`, `copy_to`, `copy_from` and their `_nonoverlapping` forms, `write_bytes`, `split_at_unchecked`, `split_at_mut_unchecked`, `as_chunks_unchecked`, `as_chunks_unchecked_mut`, `align_to` and `align_to_mut` between integer types, `get_disjoint_unchecked_mut` of `usize`, `Range<usize>` and `RangeInclusive<usize>` indices, `swap`, `replace`, `read_volatile`, `write_volatile`, `offset_from_unsigned`, `unchecked_shl`, `unchecked_shr`, `f32::to_int_unchecked` and `f64::to_int_unchecked` (targets of at most 64 bits) and the atomic types' `from_ptr`, `Vec::set_len`, `Vec::from_raw_parts` and `Rc::from_raw`, `Rc::increment_strong_count`, `Rc::decrement_strong_count`, the same three of `Arc`, `rc::Weak::from_raw`, the forms of all these that take the allocator `Global`, those of `Rc`, `Arc` and their `Weak` of a sized pointee, a slice or a `str`, and `get_mut_unchecked` of `Rc` and `Arc` (not in a program with one of a `str` of which the function writes another type) and `Box::from_raw`, both of a sized pointee, a slice or a `str` (in the crate), and the integer `unchecked_add`, `unchecked_sub`, `unchecked_mul` and `unchecked_neg`, `ptr::without_provenance`, comparing wide raw pointers, threads, `unsafe` code other than raw pointer dereferences and calls to `mem::zeroed` (of types whose all-zero pattern is valid), `NonZero::new_unchecked`, `NonZero::from_mut_unchecked`, `hint::assert_unchecked`, `ptr::add`, `sub`, `offset`, `byte_add`, `byte_sub`, `byte_offset`, `byte_offset_from`, `read`, `write`, `copy_nonoverlapping`, `copy`, `copy_to`, `copy_from` and their `_nonoverlapping` forms, `write_bytes`, `split_at_unchecked`, `split_at_mut_unchecked`, `as_chunks_unchecked`, `as_chunks_unchecked_mut`, `align_to` and `align_to_mut` between integer types, `CStr::from_bytes_with_nul_unchecked`, `get_disjoint_unchecked_mut` of `usize`, `Range<usize>` and `RangeInclusive<usize>` indices, `swap`, `replace`, `read_volatile`, `write_volatile`, `offset_from_unsigned`, `unchecked_shl`, `unchecked_shr`, `f32::to_int_unchecked` and `f64::to_int_unchecked` (targets of at most 64 bits) and the atomic types' `from_ptr`, `Vec::set_len`, `Vec::from_raw_parts` and `Rc::from_raw`, `Rc::increment_strong_count`, `Rc::decrement_strong_count`, the same three of `Arc`, `rc::Weak::from_raw`, the forms of all these that take the allocator `Global`, those of `Rc`, `Arc` and their `Weak` of a sized pointee, a slice or a `str`, and `get_mut_unchecked` of `Rc` and `Arc` (not in a program with one of a `str` of which the function writes another type) and `Box::from_raw`, both of a sized pointee, a slice or a `str` (in the crate), and the integer `unchecked_add`, `unchecked_sub`, `unchecked_mul` and `unchecked_neg`, and other uses of
`fmt::Arguments` (`write!` to another writer, a fill in `format!` that is not ASCII, `{:?}` of floats) are not supported. In a crate with
`unsafe` code, reading an invalid `bool`, `char`, enum or `NonZero` through a pointer or reference, or from a local whose address was taken, or exchanging one with `mem::swap`, fails the
verification (`read of an invalid value`); so does reading
a dangling reference or `Box` of a sized value, slice or `dyn` (`dereference failure`), any pointer to a `dyn` or to a struct that ends in one with the
vtable of another trait (`read of an invalid value`), one of an
uninhabited type (`read of an invalid value`) and memory
that was never written or is padding (`read of uninitialised memory`). `COVERAGE.md`
records the feature matrix and Kani results.

Install the toolchain yourself, then add these options to a normal ESBMC build:

```sh
rustup toolchain install nightly-2026-05-01 --profile minimal -c rustc-dev -c llvm-tools
cmake -S . -B build -G Ninja -DENABLE_RUST_FRONTEND=ON \
  -DRUSTC="$(rustup which --toolchain nightly-2026-05-01 rustc)" \
  -DENABLE_BITWUZLA=ON -DENABLE_Z3=ON
cmake --build build
```

With the frontend enabled, the fixtures are registered with CTest.
From the repository root:

```sh
ctest --test-dir build -R '^regression/rust-frontend/' --output-on-failure
```

To run each fixture with both solvers (one pinned to Bitwuzla runs once):

```sh
ESBMC="$PWD/build/src/esbmc/esbmc"
export LOG_DIR="$(mktemp -d)"
for solver in "" --z3; do
  for descriptor in regression/rust-frontend/*/test.desc; do
    [ -n "$solver" ] && grep -q -- --bitwuzla "$descriptor" && continue
    name=$(basename "$(dirname "$descriptor")")
    python3 regression/testing_tool.py --tool="\"$ESBMC\" $solver" \
      --regression=rust-frontend --file="$name" --modes CORE KNOWNBUG THOROUGH \
      --timeout 300 || exit 1
  done
  grep -A 20 '^\[Counterexample\]' "$LOG_DIR/rust-frontend_symbolic_sum_fail"
done
```

The runner checks each `test.desc` and saves output under `LOG_DIR`. After each
solver run, inspect `rust-frontend_symbolic_sum_fail`: the concrete values for
`x` and `y` must sum to 42; no particular pair is required. The atomic static
must be rejected by the frontend, malformed source must produce a compiler diagnostic
without a verification verdict, and the successful loop must report an
inductive-step solution rather than finish unwinding.

The normal Rust parse lifecycle rejects incompatible verification options,
including integer/real encoding, depth limits, disabled assertions or unwinding
assertions, partial loops, isolated k-induction phases and witness validation;
each guard has a `reject_*` fixture. Mixed-language inputs are not supported.
The shared driver handles `--preprocess` before language selection: it invokes
the C preprocessor when the old frontend is enabled and otherwise emits no
preprocessed source. Neither result is a Rust verification.

The `Linux / Rust frontend regressions` PR job runs every fixture under both
solvers.

`oracle/run_oracle.py` checks each expected verdict independently of ESBMC's
translation: it runs the fixture natively against a test-only `esbmc` crate
(`oracle/esbmc.rs`), replaying ESBMC's counterexample for a `_fail` fixture
and enumerating inputs for a passing one, and with `--kani` also verifies a
mechanical Kani copy. Every new or changed fixture must agree:

```sh
python3 regression/rust-frontend/oracle/run_oracle.py --esbmc "$ESBMC" \
  --rustc "$(rustup which --toolchain nightly-2026-05-01 rustc)" \
  [--esbmc-flag=--z3] [--kani "$(command -v kani)"] [fixture ...]
```

`oracle/float_bounds.rs` checks the intervals of `exp`, `exp2`, `ln`, `log2`,
`log10` and `powf` against the platform's libm (the unary ones on every `f32`):

```sh
rustc --edition=2021 -O regression/rust-frontend/oracle/float_bounds.rs -o build/float_bounds
build/float_bounds
```

`oracle/char_classes.rs` compares the character ranges in `classes.rs` with std's methods for
every `char`, and writes that file's tables; its first lines say how to build it.

`oracle/format_options.rs` compares the formatting in `runtime.rs` with std's for the
options of a `format!` placeholder; its first lines say how to build it.
