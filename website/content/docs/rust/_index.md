---
title: Rust
weight: 127
---

ESBMC has an **experimental** frontend for Rust. It verifies one standalone
Rust source file: a pinned nightly `rustc`, run in a helper program,
compiles the file, and the frontend translates rustc's typed MIR
(mid-level intermediate representation) into ESBMC's GOTO program. From there
the usual pipeline applies: symbolic execution, SMT encoding and solving.

{{< callout type="warning" >}}
The frontend runs on Linux x86_64 and macOS arm64 only. It covers a subset of
Rust. A construct outside that subset is rejected with an `unsupported Rust ...`
error and no verdict; it is not silently approximated.
The semantic caveats of the supported subset are listed under
[Semantics and caveats](#semantics-and-caveats).
{{< /callout >}}

To verify Rust code through Kani instead, ESBMC can read the goto-binary Kani
writes; see [Reading a CBMC goto-binary](/docs/usage#reading-a-cbmc-goto-binary).

## Installing

From ESBMC 9.0, the Linux x86_64 and macOS arm64 archives of the
[GitHub release](/docs/setup#github-release) include the frontend; the Windows
and Linux ARM64 ones do not. Unpack the archive, keep `esbmc-rust-driver` next
to `esbmc`, and install the Rust compiler that ESBMC runs:

```sh
rustup toolchain install nightly-2026-05-01 --profile minimal
release/bin/esbmc main.rs
```

If that toolchain is missing, ESBMC stops with an error that names this command.
On Linux the frontend needs glibc 2.34 or later.

## Building from source

A source build leaves the frontend out by default. Install the pinned toolchain,
then add the Rust options to a normal ESBMC build (see the
[Build Guide](/docs/development/building)):

```sh
rustup toolchain install nightly-2026-05-01 --profile minimal -c rustc-dev -c llvm-tools
cmake -S . -B build -G Ninja -DENABLE_RUST_FRONTEND=ON \
  -DRUSTC="$(rustup which --toolchain nightly-2026-05-01 rustc)" \
  -DENABLE_BITWUZLA=ON -DENABLE_Z3=ON
cmake --build build
```

Configuration stops with an error unless `RUSTC` is the absolute path of a
`rustc` built from commit `f53b654a8` (nightly-2026-05-01) with the `rustc-dev`
component installed.

## Running

ESBMC selects the Rust frontend by the `.rs` extension. The entry point is
`fn main()`:

```sh
build/src/esbmc/esbmc main.rs
```

Only one source file is accepted: Cargo projects, extra crates and
mixed-language inputs are rejected. The file is compiled with
`-Coverflow-checks=on` and `-Cpanic=abort`. A compile error is reported as
rustc's diagnostic followed by `ERROR: Rust compilation failed`, with no
verdict.

The edition is 2021. `--rust-edition` sets another one:

```sh
build/src/esbmc/esbmc main.rs --rust-edition 2024
```

ESBMC runs rustc in a helper program, `esbmc-rust-driver`, which must stay next
to `esbmc`. It needs one exact toolchain: the one ESBMC was built with if it is
still there, otherwise the one in `RUSTUP_HOME` (by default `~/.rustup`):

```sh
rustup toolchain install nightly-2026-05-01 --profile minimal
```

### Nondeterministic inputs

The frontend provides an `esbmc` crate; no `use` or `extern crate` line is
needed.

| Function | Meaning |
|---|---|
| `esbmc::any_bool()`, `esbmc::any_char()` | Any `bool`; any valid `char` (a Unicode scalar value) |
| `esbmc::any_u8()` ... `esbmc::any_u128()`, `esbmc::any_usize()` | Any value of that unsigned type |
| `esbmc::any_i8()` ... `esbmc::any_i128()`, `esbmc::any_isize()` | Any value of that signed type |
| `esbmc::any_f32()`, `esbmc::any_f64()` | Any value of that float type |
| `esbmc::assume(cond)` | Keep only the executions where `cond` holds |

`esbmc::loop_invariant` is described under [Loop invariants](#loop-invariants).

There is no `any` function for aggregates (structs, enums, arrays); build them
from scalar inputs. A Kani harness can be adapted by renaming its
`#[kani::proof]` function to `main` and replacing `kani::any()` on a scalar
with `esbmc::any_<type>()` and `kani::assume` with `esbmc::assume`; other Kani
APIs have no equivalent.

## Example: arithmetic overflow

```rust
fn average(a: u8, b: u8) -> u8 {
    (a + b) / 2
}

fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let m = average(a, b);
    assert!(m <= a || m <= b);
}
```

```sh
esbmc average.rs
```

`a + b` can exceed 255. ESBMC reports rustc's overflow panic (output trimmed):

```
Violated property:
  file average.rs line 2 function rust::average
  attempt to add with overflow
  !_6_overflow


** Results:
average.rs, function rust::average
  FAILED       [rust::average.assertion.1]  line 2  attempt to add with overflow
  PASSED       [rust::average.assertion.2]  line 2  attempt to divide by zero
average.rs, function rust::main
  NOT CHECKED  [rust::main.assertion.1]     line 9  assertion failed: m <= a || m <= b

** 1 of 3 properties failed, 1 passed, 1 not checked
   (this mode stops at the first violation; use --multi-property for a verdict on every property)

VERIFICATION FAILED
```

The counterexample gives the inputs (Bitwuzla chose `a = 255`, `b = 255`; Z3
chose `a = 141`, `b = 128`). Trace states also show MIR temporaries such as
`_4` and `_6_overflow`. Widening before the addition,
`((a as u16 + b as u16) / 2) as u8`, gives `VERIFICATION SUCCESSFUL` with all
three properties passed. This program has no loop, so that result covers every
input.

## Loops and recursion

Plain BMC sets no unwinding bound for Rust, and `--unwind`, `--unwindset` and
`--unwindsetname` are rejected in that mode. A loop or recursion whose
iteration count depends on a nondeterministic value is therefore unwound
without bound and the run does not terminate. Use `--incremental-bmc` or
`--k-induction` for such programs:

```rust
fn main() {
    let n = esbmc::any_u32();
    let mut i: u32 = 0;
    while i < n {
        i += 1;
    }
    assert!(i == n);
}
```

| Command | Result (Bitwuzla and Z3) |
|---|---|
| `esbmc count.rs` | Unwinds the loop without end; stopped after 60 s |
| `esbmc count.rs --unwind 5` | `ERROR: Rust does not support this unwind bound` |
| `esbmc count.rs --incremental-bmc` | `VERIFICATION UNKNOWN` after k = 50 (the `--max-k-step` default) |
| `esbmc count.rs --k-induction` | `VERIFICATION SUCCESSFUL`, `Solution found by the inductive step (k = 2)` |

`--incremental-bmc` finds every violation reachable within its current bound;
if none exists and the loop can run longer, it reports `VERIFICATION UNKNOWN`,
not success. `--k-induction` proves the property for every `n` when its
inductive step succeeds. A call through a `fn` pointer turns off the inductive
step, so such programs can only be proved by the bounded checks.

### Loop invariants

`esbmc::loop_invariant(|| condition)`, placed right before a loop, states what
holds whenever control reaches the loop's head. With `--loop-invariant-check`,
ESBMC proves the invariant and then uses it in place of unwinding, so the result
covers any number of iterations. Use one call per loop and join conditions with
`&&` ([#13814](https://github.com/esbmc/esbmc/pull/13814)):

```rust
fn main() {
    let n = esbmc::any_u32();
    let mut i: u32 = 0;
    esbmc::loop_invariant(|| i <= n);
    while i < n {
        i += 1;
    }
    assert!(i == n);
}
```

```sh
esbmc count.rs --loop-invariant-check    # VERIFICATION SUCCESSFUL
```

As in C, this does not prove that the loop ends; see
[Loop Invariants](/docs/loop-invariants).

A loop whose bound is a constant, or that ends within the range of its counter
type, needs no option. The frontend also rejects `--no-unwinding-assertions`
and `--partial-loops`, so a Rust run never drops the executions beyond a
bound.

## Properties checked

| Source of the failure | Example message |
|---|---|
| `assert!`, `assert_eq!`, `assert_ne!`, `debug_assert!` | `assertion failed: z != 42` |
| `panic!`, `unreachable!`, `Option::unwrap` on `None`, `RefCell` borrow conflicts | ``called `Option::unwrap()` on a `None` value`` |
| Integer overflow of `+`, `-`, `*`, unary `-`, `/` and `%`, and shifts by the type's width or more | `attempt to add with overflow`, `attempt to divide with overflow` |
| Division or remainder by zero | `attempt to divide by zero` |
| Array and slice index out of bounds | `index out of bounds` |
| Preconditions of `unsafe` core functions (core's UB checks are enabled) | `unsafe precondition(s) violated: ...` |
| Invalid dereference of a raw pointer in `unsafe` code, or of a dangling reference or `Box` | `dereference failure: NULL pointer` |
| Read, or exchange with `mem::swap`, of an invalid `bool`, `char`, enum or `NonZero`, or of a null or misaligned reference, in a crate with `unsafe` code | `read of an invalid value` |
| Read of memory that was never written, or of padding, in a crate with `unsafe` code | `read of uninitialised memory` |
| Locking a `Mutex` the current thread already holds | `deadlock: Mutex locked by the current thread` |
| Leaked heap memory, with `--memory-leak-check` | `dereference failure: forgotten memory: dynamic_1_value` |

A panic with format arguments is reported with `{}` in place of each
placeholder; `RefCell::borrow_mut` on a borrowed cell, for example, reports
`{}`. Because panics abort, the statements after a failed check are not
explored on that path, as in a Rust program built with `panic = "abort"`.

## Rejected options

Besides the unwinding options above, the frontend rejects `--depth`,
`--function`, `--no-assertions`, `--forward-condition`, `--inductive-step`,
`--k-induction-parallel`, `--ir` and `--ir-ieee` (integer and real encodings),
`--validate-correctness-witness`, `--validate-violation-witness` and the
parse-tree and symbol-table dumps. Each prints
`Rust does not support option ...` (or a similar message) and gives no verdict.

## Supported subset

The summary below follows the frontend's developer notes. The full feature
matrix, with the test fixture for each entry and its soundness notes, is in
[`regression/rust-frontend/COVERAGE.md`](https://github.com/esbmc/esbmc/blob/master/regression/rust-frontend/COVERAGE.md);
[`regression/rust-frontend/README.md`](https://github.com/esbmc/esbmc/blob/master/regression/rust-frontend/README.md)
lists what is supported and what is not.

**Types.** `bool`, `()`, `char`, integers of 8 to 128 bits (`usize` and
`isize` are 64 bits), `f32` and `f64`, tuples, structs, enums (including
recursive ones such as linked lists and trees), unions of integers, floats
and structs of integers, and fixed-size arrays.

**Floating point.** IEEE 754 arithmetic, `%`, comparisons and saturating `as`
casts, and the methods with exactly specified results: `abs`, `sqrt`,
`mul_add`, `floor`, `ceil`, `trunc`, `round`, `copysign`, `min`, `max`. Other
functions return any value in a range that contains the true result: `sin` and
`cos` in [-1, 1] for a finite nonzero argument (exact at zero, NaN for NaN or
infinity); `exp` and `exp2` within a few per cent of it; `ln`, `log2` and `log10`
in a small interval around it; `powi` and `powf` fix only the sign, so
`2.0f64.powf(2.0) == 4.0` cannot be proved. Each call returns an independent
value, so `x.sin() == x.sin()` can fail. `f16` and `f128` are rejected.

**References and pointers.** Shared and mutable references; slices borrowed
from arrays (indexing, `len`, slice patterns, range slicing, `iter`,
`iter_mut` and core's iterator adaptors); `&str` literals with `len`,
`as_bytes`, `bytes`, `chars`, range slicing, `split` and `match_indices`
on a `char` or `&str`,
`replace`, `replacen`, `repeat` and the ASCII case conversions
([#14078](https://github.com/esbmc/esbmc/pull/14078)); `concat` and
`join` of slices ([#13901](https://github.com/esbmc/esbmc/pull/13901)); thin raw pointers, with dereference and a listed set of `unsafe`
operations (pointer arithmetic, `ptr::read`/`write`/`copy` and related
functions, `mem::zeroed`, unchecked integer arithmetic).

**Functions and traits.** Free functions, `impl` methods and trait default
methods of the crate; generic functions, lowered once per instantiation;
derived `PartialEq`, `PartialOrd` and `Ord`; closures through `Fn`, `FnMut`
and `FnOnce`; function pointers; `&dyn Trait` and `Box<dyn Trait>` of
crate-local traits and of core traits other than `fmt::Pointer` and `fmt::Write`; `dyn Any`
downcasts; `async fn` and `async` blocks with `.await`, polled by the program. A
loop that polls until a future is ready may need `--incremental-bmc`.

**Extern functions.** A call of an `extern` function returns any value of its
integer, float, `bool` or `()` result type and may write any `extern` `static
mut`. ESBMC assumes that the function returns and does nothing undefined, and
warns that it has no body. A `&mut` argument to integers, floats and `bool`s, of
at most 4096 bytes, holds any value after the call. The function is assumed not
to keep that reference, so a later write through it is missed. Calls through a
pointer to a non-variadic `extern` function are supported; raw writable pointer
arguments are rejected
([#13870](https://github.com/esbmc/esbmc/pull/13870),
[#13883](https://github.com/esbmc/esbmc/pull/13883),
[#13992](https://github.com/esbmc/esbmc/pull/13992)).

**Library.** Calls into `core` whose MIR rustc exports (integer methods,
operator traits, `Option` methods, `Result::unwrap` and `expect`). From `std`
and `alloc`: `Box`, `Vec` (a listed set of methods), `VecDeque` (not
`make_contiguous` of elements that are not integers), `LinkedList`, `BinaryHeap`, `BTreeMap`, `BTreeSet`, `HashMap`
and `HashSet` with the default hasher or with `BuildHasherDefault` of a hasher that
depends only on the key
([#13929](https://github.com/esbmc/esbmc/pull/13929)), basic `String` operations,
`format!`, `write!` to a `String` and `to_string`, `Cow` ([#14253](https://github.com/esbmc/esbmc/pull/14253)), `Rc`, `Arc` and
their `Weak` ([#14300](https://github.com/esbmc/esbmc/pull/14300)), `Rc<[T]>`, `Arc<[T]>` and `Box<[T]>` ([#14342](https://github.com/esbmc/esbmc/pull/14342)), `ThinBox`
([#14483](https://github.com/esbmc/esbmc/pull/14483)), `Mutex` and `RwLock` without contention, `thread_local!` statics,
single-threaded atomics, drop glue and user `Drop` impls. `Once`, `OnceLock` and
`LazyLock` are supported on Linux only ([#14308](https://github.com/esbmc/esbmc/pull/14308)). `io::Read` and `io::Write`
work on byte buffers, but not `Cursor`, `read_line` or the standard streams
([#14438](https://github.com/esbmc/esbmc/pull/14438)).

**Formatting.** The placeholders are `{}`, `{:?}`, `{:#?}`, `{:x}`, `{:X}`, `{:o}`
and `{:b}`, with a fill, alignment, sign, width and precision. An argument can give
the width or precision, as in `{:>w$}`; a width that is not constant needs
`--incremental-bmc` ([#14180](https://github.com/esbmc/esbmc/pull/14180)). The values
are integers, `bool`, `char`, text, collections, and types with a derived or
user-written `Display` or `Debug` impl, whose code runs
([#13811](https://github.com/esbmc/esbmc/pull/13811),
[#13874](https://github.com/esbmc/esbmc/pull/13874),
[#14070](https://github.com/esbmc/esbmc/pull/14070)). `print!`,
`println!`, `eprint!`, `eprintln!` and `dbg!` take the same values, and in a crate
without `unsafe` code also floats. The output itself is not modelled
([#13932](https://github.com/esbmc/esbmc/pull/13932),
[#14011](https://github.com/esbmc/esbmc/pull/14011)).

**Statics.** Immutable statics, `static mut` accessed in `unsafe` code,
statics with interior mutability, and `extern` statics of scalar type, which
start with an arbitrary value.

**Not supported** (rejected), among others: threads; `write!` to a writer other
than a `String` or `Formatter`; `format!` of a float; `std` and `alloc` APIs not listed above; `core` functions
without exported MIR; comparing wide raw pointers or `fn` pointers; `char` and
`str` methods that need Unicode tables, such as `to_uppercase`.

ESBMC starts at `main` and uses its own models of the allocator and the C
library. It therefore also rejects a crate with a `#[global_allocator]` other
than `System` ([#14405](https://github.com/esbmc/esbmc/pull/14405)), code that runs before `main`, assembly, and
definitions of symbols that the library declares, such as `malloc`
([#14412](https://github.com/esbmc/esbmc/pull/14412)). Casts through which the vtable address of a `dyn` pointer could be
read as an integer are rejected too, including some harmless ones
([#14506](https://github.com/esbmc/esbmc/pull/14506)).

A supported operation can still be too hard to verify. Text whose length ESBMC
cannot compute, such as the `concat` of strings held in a `Vec`, unwinds without
bound.

## Function contracts

`esbmc::requires` states what the callers of a function must ensure, and
`esbmc::ensures` what holds of its result. Write them at the start of the
function:

```rust
fn add_one(x: u32) -> u32 {
    esbmc::requires(|| x < 100);
    esbmc::ensures(|r: &u32| *r == x + 1);
    x + 1
}

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 100);
    assert!(add_one(x) == x + 1);
}
```

```bash
esbmc main.rs --enforce-contract rust::add_one
esbmc main.rs --replace-call-with-contract rust::add_one
```

- `--enforce-contract` checks the function: it assumes each `requires`, runs the
  body and asserts each `ensures`. It does so for the calls that `main` reaches,
  with their arguments, so pass `esbmc::any_<type>()` values to cover all of
  them. A call that breaks a `requires` is **not** reported.
- `--replace-call-with-contract` uses the contract in place of the body: each call
  asserts the `requires` and returns any value that satisfies every `ensures`. It
  does not check that the body meets the contract, so enforce it in another run.

Functions are named as in ESBMC's output, such as `rust::Counter::<u8>::next`, and
`"*"` stands for every function with a contract. If two functions have the same path,
the later ones have a suffix such as `#5`, and the name without it means only the
first. Without one of the two options, ESBMC ignores the clauses, but still rejects
the unsupported ones listed below.

A clause may call functions of the crate. If such a function has a contract of its own
that is enforced in the same run, as with `"*"`, its `requires` is assumed there too:
an input that breaks it is then not checked against the clause.

A function may have several clauses of each kind. They are ordinary closures: `&&`
and `||` short-circuit, a panic in one, such as an overflow, fails the
verification, and the argument of an `ensures` closure needs its type. In an
`ensures`, a parameter has the value it was passed, even if the body assigns to it,
but memory behind a reference is read after the body has run. There is no
counterpart of `__ESBMC_old` or `__ESBMC_assigns`.

ESBMC rejects, with a message that names the clause or the function:

- a clause after other code of the function, or one that reads a local variable. Code
  that the compiler puts first counts: a clause cannot dereference a `Box` (call a
  function that does), and the function cannot be `async` or have a pattern as a
  parameter;
- two clauses whose closures come from the same expression;
- a clause that may write memory, which includes one that reads an atomic;
- an `ensures` that reads a parameter which the body drops, such as a `Vec` passed
  by value;
- a contract in a crate that may read uninitialised memory;
- replacing the calls of a function that may write memory (through `&mut` or a
  `Cell`, by allocating, or by dropping a value), or whose result is or contains a
  reference, a pointer, an enum such as `Option`, a `char`, a `NonZero` or, in a
  crate with `unsafe` code, a `bool`.
  Enforcing the contract of a function that calls itself has the same limits, since
  the calls in its own body are replaced.

See [Function Contracts](/docs/function-contracts) for the C and Python forms.

## Semantics and caveats

- **Overflow checks are always on.** Arithmetic overflow is a property even
  where a release build would wrap. Use `wrapping_*` or `checked_*` methods
  for intended wrap-around.
- **Panics abort.** Unwinding is not modelled: after a panic no destructor
  runs.
- **Allocation never fails.** `Box`, `Vec` and the other allocating types
  model the allocator as `malloc`, `realloc` and `free` without failure.
- **No concurrency.** Threads are rejected; atomics behave as sequentially
  consistent single-threaded memory, and a `Mutex` is never contended or
  poisoned.
- **Raw pointer comparisons across objects** fail a same-object assertion,
  even where Rust defines the result, because ESBMC's memory layout cannot
  reproduce the cases where two addresses are natively equal.
- **Polymorphic recursion** is rejected once a chain holds 8 instances of one
  generic function.
