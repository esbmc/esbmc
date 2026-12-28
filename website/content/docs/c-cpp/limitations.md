---
title: C++ Limitations
---

> **Note**: The limitations below apply to the current version of ESBMC's C++
> frontend. Many are actively being addressed — check the
> [`C++` issue label](https://github.com/esbmc/esbmc/issues?q=is%3Aissue+is%3Aopen+label%3AC%2B%2B)
> for the latest status. For what *is* supported, see
> [C++ Support](/docs/c-cpp/supported-features).

## Constructor and destructor ordering

The order in which constructors and destructors run is not correct in every
case, tracked by the umbrella issue
[#940](https://github.com/esbmc/esbmc/issues/940). The affected cases are:

- Virtual destructors
- Base initialization for the most-derived class
- Order of destruction under object composition (part-whole relationships)

A program whose correctness depends on one of these orderings may verify when it
should not, or vice versa.

## Containers

- **`insert` on a nested `std::vector` does not converge under an unbounded
  strategy.** `std::vector<std::vector<int>>` now constructs its elements
  correctly, and `push_back` converges under `--incremental-bmc`, but the
  element copy-constructor loop that `insert`'s shift runs unwinds indefinitely.
  Use a bounded `--unwind N` run for that case.
- **`deque(iterator, iterator)` has no allocator-taking form.** Every other
  `list` and `deque` constructor now pairs with one ([list.cons], [deque.cons]),
  so `std::list<int, A> c(a)` parses. The iterator-pair `deque` constructor is
  held back because its size has a separate off-by-one: accepting the standard
  spelling would turn a compile error into a silently wrong answer.
- **Comparing two `std::list` iterators with `<` is rejected**, as it is against
  libc++: a list iterator is not random-access, so the ordering has to come from
  a user-declared `operator<`, which argument-dependent lookup finds.
- **Iterator validity checks are partial.** Several containers check an
  iterator when it is dereferenced, but the ordered associative containers,
  `deque` and `basic_string` compare only its position with the current size,
  and `vector` iterators get only the heap bounds check. An invalidated
  iterator that still points in range can be dereferenced without a report; see
  [Iterator and element-access checks](/docs/c-cpp/supported-features#iterator-and-element-access-checks).
- Some STL container regression tests remain marked `KNOWNBUG`
  ([#4400](https://github.com/esbmc/esbmc/issues/4400)); the `regression/esbmc-cpp`
  suites are the authoritative record of which specific cases fail.

## Exceptions

- In a program that throws or catches, a `pthread` start routine reached
  through a computed function pointer, or one that is both called directly and
  used as a start routine, cannot be given a sound per-function uncaught-escape
  check, so exception lowering declines the program with `ERROR: exception
  lowering: cannot lower ...`. Declining is sound: ESBMC never validates a
  buggy program as a result, it reports that it cannot analyse it.
- A handler installed with `std::set_terminate` is not run when an exception
  escapes a `noexcept` function: ESBMC reports `noexcept specification
  violated` even if the handler exits cleanly
  (`regression/esbmc-cpp/try_catch/lower-exceptions_noexcept_custom_terminate`,
  `KNOWNBUG`).
- The other exception-handling cases that still fail are pinned as `KNOWNBUG`
  under `regression/esbmc-cpp/try_catch/` and in
  `regression/esbmc-cpp/cpp/try-catch_08`.

## Inheritance and polymorphism

Base-subobject displacements (the override thunk adapting a `Base*` receiver,
both arms of `dynamic_cast`, and derived-to-base conversions under a virtual
base) are taken from ESBMC's own class layout rather than Clang's
`ASTRecordLayout`. When no virtual base in the program is polymorphic, classes
nest their bases and store each virtual base once
([#12200](https://github.com/esbmc/esbmc/pull/12200)). A polymorphic virtual
base anywhere in the program, as in the stream models, keeps the flattened
layout, since dispatch through such a base needs per-object thunks. In the nested
layout, `sizeof` of a class with a virtual base is the size of that layout,
which can differ from the size the compiler gives: for `struct D : B, C` with
`B` and `C` sharing a `virtual V`, all with one `int` member, clang on arm64
macOS gives 40 bytes and `assert(sizeof(D) == 40)` fails under ESBMC.

Converting `&Base::f` itself to a pointer to member of a derived class adjusts
`this` to the `Base` subobject. Two conversions still only retag the pointer,
so the call runs on the start of the derived object when `Base` is not its
first base: a member-function pointer converted from a variable
(`int (B::*q)() = &B::get; int (C::*pm)() = q;`), and a pointer to a variadic
member function. Both are pinned as `KNOWNBUG`
(`regression/esbmc-cpp/cpp/github_9379_variable`, `github_9379_ellipsis`).

## Expressions

A conditional over pointers to members, such as
`int Foo::*pm = c ? &Foo::a : &Foo::x;`, is unsupported: dereferencing `pm`
aborts with `pointer-to-member: constant propagation failed`. An lvalue
conditional over reference-returning calls or reference variables works
([#6717](https://github.com/esbmc/esbmc/issues/6717)).

## Standard library

- The headers listed under
  [Not modelled](/docs/c-cpp/supported-features#not-modelled) (`<ranges>`,
  `<format>`, `<print>`, `<coroutine>`, `<generator>`, `<barrier>`,
  `<stdfloat>`, `<stacktrace>` and `<spanstream>`) have no operational model. `--mix-cpp-host-headers` lets an unmodelled include fall
  through to your host header, but ESBMC then has to verify the real
  implementation, which is frequently intractable.
- Three modelled headers decline to compute what they describe, so a property
  that depends on the result cannot be proved: `<regex>` answers every match
  nondeterministically, `<syncstream>` transfers no characters, and `<codecvt>`
  performs no conversion. `<charconv>` has the integral overloads only, and
  `<concepts>` omits the cross-type `_with` concepts and the `invocable` family
  rather than approximate them.
- `<version>` promises only the eight feature-test macros ESBMC can honour. A
  program that branches on a macro it leaves undefined takes the
  feature-unavailable path, which is the conservative answer but not always the
  one a host build takes.
- `<latch>`, `<semaphore>` and `<stop_token>` leave out the `constexpr`
  constructors, the timed acquires (there is no clock to time them against) and
  `jthread`.
- Mixing the operational models with host headers can produce ambiguity errors
  for names defined by both, such as `char_traits` and `istream`
  ([#3387](https://github.com/esbmc/esbmc/issues/3387)).
- The operational models are deliberately simplified abstractions of the real
  library ([#965](https://github.com/esbmc/esbmc/issues/965)). They are written
  for verification tractability, so their performance characteristics and
  internal representations do not match a production standard library.
- `std::filesystem::directory_iterator` yields a bounded, nondeterministic
  number of synthesised entries — nothing reads a real filesystem, so symbolic
  execution terminates. The cap is an *assumption* rather than an assertion, so
  a defect needing more entries than it allows is excluded silently, where the
  container models assert instead and report `capacity exceeded`.

## Time and clocks

`system_clock::now()` and `steady_clock::now()` read a shared counter that
advances by a non-negative nondeterministic step, so a reading is not wall-clock
time and the gap between two readings is unconstrained. Checking a program
against a particular instant needs an `__ESBMC_assume` on the value, and one
whose correctness depends on how much real time passed cannot be checked at all.
`system_clock::period` follows the target platform, so the range a `time_point`
represents — and the point at which it saturates — differs between Linux, Apple
and Windows.

Because the counter is shared, `system_clock` is monotone too, even though its
`is_steady` is false as the standard allows. A defect that needs the system
clock to jump backwards — an NTP correction, an operator resetting the clock —
is therefore outside what the model can produce.

Calendar and time-zone facilities are absent: the C++20 types
(`year_month_day`, `zoned_time`, `utc_clock`), the `chrono_literals` suffixes
(`10ms`), and the `floor` / `ceil` / `round` / `abs` duration helpers.
`std::this_thread::sleep_for` and `sleep_until` are absent too — ESBMC already
interleaves at every step, so a sleep would not constrain the schedule it
explores.

## Standard version

Without `--std`, the standard is the default of the Clang ESBMC was built with
(C++17 for recent Clang releases; see
[At a glance](/docs/c-cpp/supported-features#at-a-glance)). C++20 and C++23
features require an explicit `--std`, for example `--std c++20`. The operational models honour `--std` only where a
version guard has been added by hand — see
[Standard-version guards](/docs/c-cpp/supported-features#standard-version-guards) for the
headers that have one; the models are not systematically versioned
([#1678](https://github.com/esbmc/esbmc/issues/1678)).

## Bounded verification

These are properties of bounded model checking rather than of the C++ frontend,
but they shape what a C++ result means:

- Loops are unwound to a finite bound. An `--unwind N` run whose unwinding
  assertions (on by default) pass covers every execution; with
  `--no-unwinding-assertions` it covers only executions within `N`
  iterations. `--incremental-bmc` raises the bound until the unwinding
  assertions pass, a bug is found or its iteration limit is reached, and `--k-induction` seeks a proof for
  loops that no bound covers.
- ESBMC targets the host's architecture and operating system by default; the
  `--i386-linux`, `--i386-macos`, `--i386-win32` and `--ppc-macos` options
  select another. There is no generic option for other targets yet
  ([#1585](https://github.com/esbmc/esbmc/issues/1585)). A target clang
  rejects, such as `--ppc-macos`, whose triple clang reports as unknown, is
  reported as `PARSING ERROR` with clang's own diagnostic.
