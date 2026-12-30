---
title: What's New
weight: 1
---

This page summarises the user-visible changes merged into `master` after
[ESBMC v9.0.1](https://github.com/esbmc/esbmc/releases/tag/v9.0.1), up to
29 December 2026. They are not in a release yet: to use them,
[build ESBMC from source](/docs/development/building). Earlier releases are
[listed below](#earlier-releases).

Most of these changes fix wrong verdicts. A program that verified with v9.0.1
can now fail because ESBMC models more of what the C, C++ or Python language
allows, so read [Changes that can affect your results](#behaviour-changes)
first.

## Changes that can affect your results {#behaviour-changes}

- **`--schedule` is removed** ([#13988](https://github.com/esbmc/esbmc/pull/13988)). It encoded every interleaving in one
  formula that grew exponentially with `--context-bound`. Without the option,
  ESBMC explores the interleavings one by one. The prototype
  [`--partial-order`](/docs/theory/concurrency#partial-order-encoding) encodes
  them in one formula, for the constructs it supports.
- **File and socket calls can fail.** `open`, `read` and `write` may return -1
  with valid arguments, and `write` may write fewer bytes than asked ([#13890](https://github.com/esbmc/esbmc/pull/13890)). A
  failed call sets `errno` to any positive value, or to `EBADF` for a negative
  descriptor ([#13869](https://github.com/esbmc/esbmc/pull/13869)). `fputs` and `fputc` may succeed or fail ([#13858](https://github.com/esbmc/esbmc/pull/13858)). Code that
  ignores these results is now reported:

  ```c
  int fd = open("log.txt", O_WRONLY);
  assert(fd >= 0);                      /* now FAILED */
  ```

- **C++ input can end or be malformed.** `std::cin >> v` may set `failbit` or
  `eofbit` ([#13974](https://github.com/esbmc/esbmc/pull/13974)), and reading into a `char` buffer or a `std::string` stores
  arbitrary text ([#13972](https://github.com/esbmc/esbmc/pull/13972), [#13973](https://github.com/esbmc/esbmc/pull/13973)). Test the stream before you use the value.
- **A weak compare-and-exchange can fail** although the values match, as C11
  allows ([#13832](https://github.com/esbmc/esbmc/pull/13832)). Call it in a loop, or use the strong form.
- **Some library models cost more.** `mktime` now normalises the date in an
  unknown time zone, which can take the solver much longer ([#13824](https://github.com/esbmc/esbmc/pull/13824)). A loop over
  the name that `setlocale` returns may need `--unwind` ([#13853](https://github.com/esbmc/esbmc/pull/13853)).

## Verification algorithms

- **More termination proofs.** `--termination` can now find a ranking function
  that the loop guard does not suggest ([#13789](https://github.com/esbmc/esbmc/pull/13789)). This program is proved to
  terminate:

  ```c
  unsigned x = nondet_uint(), y = nondet_uint();
  __ESBMC_assume(x < 1000 && y < 1000);
  while (x > 0 || y > 0)
  {
    if (x > 0) x--;
    else y--;
  }
  ```

  Only linear and lexicographic measures are tried, and programs that start
  threads are not ranked. See
  [Termination](/docs/theory/termination#pipeline).
- **Interval bounds can be proved before k-induction assumes them.**
  `--check-interval-bounds` protects a proof by induction from an error in the
  interval analysis, at the price of extra solver queries ([#13788](https://github.com/esbmc/esbmc/pull/13788)). See
  [Interval Analysis](/docs/theory/interval-analysis#tuning-the-domain).
- **Products, quotients and remainders can be abstracted in the inductive
  step** with `--abstract-nonlinear-step` ([#13787](https://github.com/esbmc/esbmc/pull/13787), [#13875](https://github.com/esbmc/esbmc/pull/13875)). A
  proof by induction that needs the exact value of a product can be lost, for
  example one that relies on `1 * b == b`. See
  [Verification Strategies](/docs/usage#verification-strategies).
- **Large steps of `k` can be limited.** With `--k-step-max-jump N`,
  `--k-step-factor` applies only while every path is still inside a loop, and `k`
  grows by at most `N` at a time ([#13786](https://github.com/esbmc/esbmc/pull/13786)).
- **Loop invariants can name several targets of a pointer**, as in
  `p == &a || p == &b` ([#13928](https://github.com/esbmc/esbmc/pull/13928)). See
  [Loop Invariants](/docs/loop-invariants).

## C

- **`constructor`, `destructor` and `cleanup` attributes** are honoured: the
  functions they name now run ([#13822](https://github.com/esbmc/esbmc/pull/13822)).
- **Inline assembly outputs** take an arbitrary value instead of keeping the old
  one. Writes to memory are still not modelled ([#13831](https://github.com/esbmc/esbmc/pull/13831)).
- **`free`, `malloc` and `realloc` through a function pointer** behave as direct
  calls, so a use after free is found ([#13873](https://github.com/esbmc/esbmc/pull/13873)):

  ```c
  void (*release)(void *) = free;
  int *p = malloc(sizeof *p);
  if (!p) return 0;
  *p = 1;
  release(p);
  return *p;                            /* now FAILED */
  ```

- **Fortified string functions**, such as the `__builtin___memset_chk` that
  `_FORTIFY_SOURCE` uses, are modelled; the `sprintf` ones are not ([#14170](https://github.com/esbmc/esbmc/pull/14170)).
- **Library models**: `strtod` reads hexadecimal numbers, `inf` and `nan`
  ([#13889](https://github.com/esbmc/esbmc/pull/13889)); the `libm` models handle extreme arguments ([#13888](https://github.com/esbmc/esbmc/pull/13888)); `scanf` supports
  `%ms` ([#13893](https://github.com/esbmc/esbmc/pull/13893)); `getopt_long` writes `*flag` and `*longindex` ([#13856](https://github.com/esbmc/esbmc/pull/13856)); `write`
  checks its buffer ([#13840](https://github.com/esbmc/esbmc/pull/13840)).

Details: [C / C++](/docs/c-cpp).

## C++

- **By-value parameters** are destroyed by the called function, so moving a
  `std::unique_ptr` out of a parameter is no longer reported as a double free
  ([#14083](https://github.com/esbmc/esbmc/pull/14083)).
- **A defaulted `<=>`** also provides `==` and `!=` ([#14043](https://github.com/esbmc/esbmc/pull/14043)).
- **Direct calls of `operator new` and `operator delete`** allocate and free
  memory ([#14044](https://github.com/esbmc/esbmc/pull/14044)).
- **Arrays of class type** can be copied as part of a struct, a lambda capture
  or a structured binding ([#14029](https://github.com/esbmc/esbmc/pull/14029)).
- **Containers**: writes through a `map` iterator reach the map ([#13968](https://github.com/esbmc/esbmc/pull/13968)); `erase`
  returns the next iterator ([#14118](https://github.com/esbmc/esbmc/pull/14118), [#14006](https://github.com/esbmc/esbmc/pull/14006)); `insert` takes an initializer list
  ([#14121](https://github.com/esbmc/esbmc/pull/14121)); `forward_list` ([#14020](https://github.com/esbmc/esbmc/pull/14020)) and `valarray` ([#13976](https://github.com/esbmc/esbmc/pull/13976), [#13977](https://github.com/esbmc/esbmc/pull/13977), [#13978](https://github.com/esbmc/esbmc/pull/13978)) have their
  missing operations; moving a `vector` empties the source ([#13999](https://github.com/esbmc/esbmc/pull/13999)).
- **Vocabulary types**: `std::expected` has assignment, comparison and the
  monadic operations, and reports a read of a missing value ([#14065](https://github.com/esbmc/esbmc/pull/14065), [#14066](https://github.com/esbmc/esbmc/pull/14066), [#14064](https://github.com/esbmc/esbmc/pull/14064)); `optional` holds move-only types ([#14032](https://github.com/esbmc/esbmc/pull/14032)); a `variant` converts the value
  given to it ([#14027](https://github.com/esbmc/esbmc/pull/14027)).
- **Algorithms and functions**: `std::bind`, `mem_fn` and `not_fn` ([#14021](https://github.com/esbmc/esbmc/pull/14021)), the
  C++17 scans ([#13998](https://github.com/esbmc/esbmc/pull/13998)), `min` and `max` with a predicate ([#13995](https://github.com/esbmc/esbmc/pull/13995)), and
  `back_inserter` ([#13956](https://github.com/esbmc/esbmc/pull/13956)).
- **Strings and time**: `std::stoi` and its siblings throw ([#14037](https://github.com/esbmc/esbmc/pull/14037)); numbers in
  streams are formatted as `printf` does ([#14036](https://github.com/esbmc/esbmc/pull/14036)); the `<chrono>` literals and
  `floor`, `ceil`, `round` and `abs` are modelled ([#14055](https://github.com/esbmc/esbmc/pull/14055), [#14056](https://github.com/esbmc/esbmc/pull/14056)).

Still missing are, among others, `<ranges>`, `<format>`, `<coroutine>`,
`std::jthread`, `std::this_thread::sleep_for` and `enable_shared_from_this`. See
[C++ Support](/docs/c-cpp/supported-features) and
[C++ Limitations](/docs/c-cpp/limitations).

## Rust (experimental)

- **Loop invariants.** `esbmc::loop_invariant` with `--loop-invariant-check`
  proves a loop for any number of iterations ([#13814](https://github.com/esbmc/esbmc/pull/13814)). See
  [Loop invariants](/docs/rust#loop-invariants) for an example.
- **`extern` functions** can be called, also through a pointer. The result is
  arbitrary, and ESBMC assumes that the function does nothing undefined
  ([#13870](https://github.com/esbmc/esbmc/pull/13870), [#13883](https://github.com/esbmc/esbmc/pull/13883), [#13992](https://github.com/esbmc/esbmc/pull/13992)).
- **Formatting**: `{:?}` of collections, a constant precision, user-written
  `Display` and `Debug` impls in `print!`, and `dbg!`
  ([#13811](https://github.com/esbmc/esbmc/pull/13811), [#13874](https://github.com/esbmc/esbmc/pull/13874), [#14070](https://github.com/esbmc/esbmc/pull/14070), [#13932](https://github.com/esbmc/esbmc/pull/13932), [#14011](https://github.com/esbmc/esbmc/pull/14011)). Formatting a float with `format!` is
  still rejected.
- **Strings and collections**: `concat` and `join` ([#13901](https://github.com/esbmc/esbmc/pull/13901)), `str::replace`,
  `repeat` and ASCII case conversion ([#14078](https://github.com/esbmc/esbmc/pull/14078)), and hash tables with
  `BuildHasherDefault` ([#13929](https://github.com/esbmc/esbmc/pull/13929)).
- **More undefined behaviour is found** in crates with `unsafe` code: reads of
  padding ([#13857](https://github.com/esbmc/esbmc/pull/13857)) and `mem::swap` of an invalid value ([#14117](https://github.com/esbmc/esbmc/pull/14117)).

The frontend covers a subset of Rust and rejects the rest; see
[Rust](/docs/rust).

## Python

- **Errors are raised where CPython raises them**: `TypeError` for an unhashable
  key ([#13921](https://github.com/esbmc/esbmc/pull/13921)), for an operator the operands lack ([#13949](https://github.com/esbmc/esbmc/pull/13949)) and for an argument of a
  wrong type ([#13938](https://github.com/esbmc/esbmc/pull/13938)); `ValueError` for a date that does not exist ([#13914](https://github.com/esbmc/esbmc/pull/13914)), an empty
  `randint` range ([#13821](https://github.com/esbmc/esbmc/pull/13821)) and an unknown format code ([#13937](https://github.com/esbmc/esbmc/pull/13937)); `OverflowError` from
  `int.to_bytes` ([#13916](https://github.com/esbmc/esbmc/pull/13916)). For example:

  ```python
  d = {}
  d[[3]] = 4      # now FAILED: uncaught TypeError
  ```

- **Classes**: `super()` follows the class of the object ([#13908](https://github.com/esbmc/esbmc/pull/13908)), private names
  are mangled per class ([#13820](https://github.com/esbmc/esbmc/pull/13820)), frozen dataclasses refuse writes ([#13918](https://github.com/esbmc/esbmc/pull/13918)), and
  `__init_subclass__` runs ([#13909](https://github.com/esbmc/esbmc/pull/13909)). A class that defines `__setattr__`,
  `__delattr__`, `__instancecheck__`, `__subclasscheck__` or `__set_name__` is
  now refused, because ESBMC ignored these methods ([#13909](https://github.com/esbmc/esbmc/pull/13909)).
- **Evaluation order**: a comprehension ([#13902](https://github.com/esbmc/esbmc/pull/13902)) or the default of `dict.get`
  ([#13943](https://github.com/esbmc/esbmc/pull/13943)) runs exactly when Python runs it, a `for` over a generator takes one
  item at a time ([#13906](https://github.com/esbmc/esbmc/pull/13906)), and `finally` runs when a handler raises ([#13818](https://github.com/esbmc/esbmc/pull/13818)).
- **Sets and lists**: `|=`, `&=`, `-=`, `^=` and `*=` update the same object
  ([#13827](https://github.com/esbmc/esbmc/pull/13827)), and lists of tuples are sorted item by item ([#13819](https://github.com/esbmc/esbmc/pull/13819)).
- **No definite answer where ESBMC does not know it**: a regular expression the
  model does not read ([#13904](https://github.com/esbmc/esbmc/pull/13904)), `isdigit` and its siblings beyond ASCII ([#13947](https://github.com/esbmc/esbmc/pull/13947)), and
  `os.path.exists` ([#13922](https://github.com/esbmc/esbmc/pull/13922)) can now have either result.

See [Supported Features](/docs/python/supported-features) and
[Limitations](/docs/python/limitations).

## Concurrency and memory

- **`--data-races-check` checks every access of a statement**, so the read of
  `d[0]` in `d[2] = d[0]` is no longer hidden by the write ([#13837](https://github.com/esbmc/esbmc/pull/13837)). Accesses
  through a cast and to an escaped thread-local are checked too ([#13835](https://github.com/esbmc/esbmc/pull/13835)).
- **A thread-local object ends with its thread**, so reading it later through a
  pointer is reported, except under `--partial-order` ([#13847](https://github.com/esbmc/esbmc/pull/13847)).
- **`--no-reachable-memory-leak` has fewer false alarms**: it follows addresses
  kept in integers ([#13845](https://github.com/esbmc/esbmc/pull/13845)) and in heap tables of symbolic size, if the program
  stores to at most 8 of their indices ([#13934](https://github.com/esbmc/esbmc/pull/13934)).
- **C++ threads**: `std::thread` takes any callable ([#14046](https://github.com/esbmc/esbmc/pull/14046)), and `std::scoped_lock`
  and `std::call_once` are modelled ([#14047](https://github.com/esbmc/esbmc/pull/14047)).

See [Concurrency](/docs/theory/concurrency) and
[Memory Model](/docs/theory/memory-model).

## Fixes in the engine and the solvers

- **`--termination` reported some loops that run forever as terminating**, for
  example when an unsigned counter wraps. Repeat termination proofs made with
  v9.0.1 or earlier ([#13780](https://github.com/esbmc/esbmc/pull/13780)).
- **`--interval-analysis` could give a wrong `VERIFICATION SUCCESSFUL`** for
  recursive functions, for comparisons with NaN and after a `printf` with `%n`
  ([#13897](https://github.com/esbmc/esbmc/pull/13897), [#13899](https://github.com/esbmc/esbmc/pull/13899), [#13896](https://github.com/esbmc/esbmc/pull/13896)).
- **`--scalarize-structs` lost the padding bytes** of a copied struct ([#13982](https://github.com/esbmc/esbmc/pull/13982)).
- **`--all-witnesses` repeated witnesses** that differed only in padding ([#13936](https://github.com/esbmc/esbmc/pull/13936)).
- **Runs with Z3 could hang after `--timeout`** in Python and Rust. macOS and
  glibc before 2.34 are not covered by the fix ([#13985](https://github.com/esbmc/esbmc/pull/13985)).
- **Pointers computed from integers are solved faster** in some programs, for
  example `(int *)((uintptr_t)g + 4 * i)` with a bounded `i` ([#13859](https://github.com/esbmc/esbmc/pull/13859), [#13868](https://github.com/esbmc/esbmc/pull/13868)).
- **Solver probes can have their own time limit**, with
  `--smt-symex-probe-time-limit` (used with `--smt-during-symex`) ([#13841](https://github.com/esbmc/esbmc/pull/13841)).

## Installation

- The [Docker image](/docs/setup#docker) installs v9.0.1 ([#13987](https://github.com/esbmc/esbmc/pull/13987)).

## Earlier releases {#earlier-releases}

The release notes give the full list of changes.

| Release | Date | Highlights |
|---|---|---|
| [v9.0.1](https://github.com/esbmc/esbmc/releases/tag/v9.0.1) | 29 December 2026 | Fixes after v9.0 |
| [v9.0](https://github.com/esbmc/esbmc/releases/tag/v9.0) | 26 December 2026 | [Rust frontend](/docs/rust) in the Linux x86_64 and macOS binaries, `--rust-edition`, [`__ESBMC_loop_decreases`](/docs/loop-invariants#loop-variants-__esbmc_loop_decreases) |
| [v8.9](https://github.com/esbmc/esbmc/releases/tag/v8.9) | 16 December 2026 | Rust frontend in source builds, [`--partial-order`](/docs/theory/concurrency#partial-order-encoding), `--static-race-check`, field-sensitive SSA by default |
| [v8.8](https://github.com/esbmc/esbmc/releases/tag/v8.8) | 23 November 2026 | [Kani goto-binaries](/docs/usage#reading-a-cbmc-goto-binary) verified by k-induction, BTOR2 export |
| [v8.7](https://github.com/esbmc/esbmc/releases/tag/v8.7) | 20 November 2026 | Termination witnesses, IC3/PDR (`--ts-pdr`), Lean 4 export (prototype), `--scalarize-structs` |

For the changes up to October 2026, see the
[development updates](/news).
