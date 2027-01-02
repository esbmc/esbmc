---
title: What's New
weight: 1
---

This page summarises the user-visible changes in ESBMC since
[v9.0.1](https://github.com/esbmc/esbmc/releases/tag/v9.0.1), up to
1 January 2027:

- [Not yet released](#unreleased): merged into `master` after v9.0.3. To use
  these changes, [build ESBMC from source](/docs/development/building).
- [Version 9.0.3](#v9-0-3), the latest release.
- [Version 9.0.2](#v9-0-2).
- [Earlier releases](#earlier-releases).

Most of these changes fix wrong verdicts. A program that verified before can now
fail, and a proof can become `VERIFICATION UNKNOWN` or take longer. Read the
changes that can affect your results first: [not yet released](#behaviour-changes),
[in v9.0.3](#v9-0-3-behaviour) and [in v9.0.2](#v9-0-2-behaviour).

## Not yet released {#unreleased}

### Changes that can affect your results {#behaviour-changes}

These changes remove wrong `VERIFICATION SUCCESSFUL` results. If you rely on a
proof that used one of these options or features, repeat it.

- **k-induction.** The inductive step assumed too much in some programs:
  - with `--claim`, a claim after a loop could be proved although it fails, and with
    `--multi-property` a claim could be reported `PASSED` after a check such as
    `if (!c) { reach_error(); abort(); }` had failed. `--show-claims` and `--claim`
    no longer count the copies of claims that k-induction adds, so the numbers can
    differ from before;
  - a library function such as `strcpy` that writes through a pointer loaded
    from the heap now turns the step off ([#14480](https://github.com/esbmc/esbmc/pull/14480));
  - a pointer whose targets are not all known is no longer assumed to point to
    a known one ([#14514](https://github.com/esbmc/esbmc/pull/14514)). Some proofs about linked lists now need the forward
    condition or end as `VERIFICATION UNKNOWN`;
  - `--k-induction-parallel` with `--k-step` above 1 could accept a proof before
    the base case had covered it ([#14073](https://github.com/esbmc/esbmc/pull/14073));
  - `--forward-condition` beside a strategy such as `--k-induction` dropped the
    assertions ([#14419](https://github.com/esbmc/esbmc/pull/14419)), and `--inductive-step` or `--forward-condition` with
    `--multi-property` ran the base case by mistake ([#14407](https://github.com/esbmc/esbmc/pull/14407));
  - with `--multi-property`, a claim could be reported `PASSED` because of a
    pointer check that was itself not proved ([#14454](https://github.com/esbmc/esbmc/pull/14454), [#14496](https://github.com/esbmc/esbmc/pull/14496));
  - an address kept in a `double` or a `char` array now turns the step off
    ([#14068](https://github.com/esbmc/esbmc/pull/14068)).
- **Recursion inside a loop.** Each call counts its own loop iterations against
  `--unwind`. The calls shared one count, which gave false unwinding assertions
  and, with `--no-unwinding-assertions`, missed bugs ([#14226](https://github.com/esbmc/esbmc/pull/14226)).
- **Threads.** `--context-bound` now turns partial-order reduction off, because
  the schedule that the reduction keeps can need more switches than the bound
  allows ([#14441](https://github.com/esbmc/esbmc/pull/14441)). Safe programs can take much longer. `--state-hashing` and
  `--sleep-sets` also dropped schedules that show a violation ([#14435](https://github.com/esbmc/esbmc/pull/14435), [#14441](https://github.com/esbmc/esbmc/pull/14441)),
  and so did the default reduction for some accesses through local pointers
  ([#14425](https://github.com/esbmc/esbmc/pull/14425)). See [Partial-order reduction](/docs/theory/concurrency#partial-order-reduction).
- **`--interval-analysis`** missed states of functions called through a pointer
  ([#14014](https://github.com/esbmc/esbmc/pull/14014)), of shifts with `--interval-analysis-bitwise` ([#14512](https://github.com/esbmc/esbmc/pull/14512)) and of
  truncated values with `--interval-analysis-wrapped` ([#14101](https://github.com/esbmc/esbmc/pull/14101)).
- **`new` without an initializer** leaves the value indeterminate; ESBMC stored
  zero ([#14304](https://github.com/esbmc/esbmc/pull/14304)). A write to `new[]` storage in one branch no longer applies on
  both ([#14284](https://github.com/esbmc/esbmc/pull/14284)).

  ```cpp
  int *p = new int;
  assert(*p == 0);                      /* now FAILED; new int() gives 0 */
  ```

- **`--havoc-undefined-functions`** also changes the globals that the missing
  function may write ([#14254](https://github.com/esbmc/esbmc/pull/14254)). See
  [Functions without a body](/docs/theory/non-determinism).
- **Pointers in nested members.** A pointer stored in a struct inside an array
  element lost its target when it was read at a symbolic index, so a write
  through it was ignored ([#14318](https://github.com/esbmc/esbmc/pull/14318)).
- **A `va_list` copied into a struct** could make `vsnprintf` and similar
  functions use the wrong arguments ([#14436](https://github.com/esbmc/esbmc/pull/14436)).
- **Packed structs and unions.** A struct under `#pragma pack(n)` that a
  function returns counted as aligned for its size, so a misaligned access to
  it was missed and ESBMC could report `VERIFICATION SUCCESSFUL` ([#14517](https://github.com/esbmc/esbmc/pull/14517)).
  Aligned accesses to packed types in `malloc` or `new` memory, and thrown
  packed objects, no longer give false alarms ([#14402](https://github.com/esbmc/esbmc/pull/14402), [#14517](https://github.com/esbmc/esbmc/pull/14517)).
- **Constant folding.** A chain of bitwise operations with negative constants
  ([#14104](https://github.com/esbmc/esbmc/pull/14104)) and `true` stored in a signed 1-bit field ([#14182](https://github.com/esbmc/esbmc/pull/14182)) were evaluated
  wrongly.
- **Contracts** now report more violations; see [below](#unreleased-algorithms).

### Verification algorithms {#unreleased-algorithms}

- **Claims can be proved without unwinding.** `--static-reachability-check` asks
  the interval analysis whether any claim can fail, and then exits ([#13778](https://github.com/esbmc/esbmc/pull/13778)). It
  answers "no claim can fail" or "unknown", never "failed", and needs
  `--no-pointer-check`. See
  [Interval Analysis](/docs/theory/interval-analysis#static-reachability).
- **Function contracts.** Calls through a function pointer are replaced by the
  contract too ([#14093](https://github.com/esbmc/esbmc/pull/14093)). `--enforce-contract` reports an exception that leaves
  the function ([#14098](https://github.com/esbmc/esbmc/pull/14098)) and a write to an unlisted field of `*g` ([#14096](https://github.com/esbmc/esbmc/pull/14096)), and
  treats a C++ reference parameter as one object ([#14094](https://github.com/esbmc/esbmc/pull/14094)). A replaced call
  changes the whole object that an `assigns` pointer points to ([#14095](https://github.com/esbmc/esbmc/pull/14095)). See
  [Function Contracts](/docs/function-contracts).
- **Loop invariants.** A loop no longer takes the invariant of a neighbouring
  loop ([#13964](https://github.com/esbmc/esbmc/pull/13964)), and writes made by the functions it calls are covered in more
  cases ([#13930](https://github.com/esbmc/esbmc/pull/13930), [#14225](https://github.com/esbmc/esbmc/pull/14225)). See [Loop Invariants](/docs/loop-invariants).
- **`--partial-order`** tells the fields of a struct in an array apart when it
  looks for data races ([#14549](https://github.com/esbmc/esbmc/pull/14549)).
- **Data races in library calls.** `--data-races-check` also checks the memory
  behind the pointers given to `memcpy` and similar functions, `fwrite` and
  `printf`. Some of them check only the first or last byte; see
  [Concurrency](/docs/theory/concurrency) ([#13948](https://github.com/esbmc/esbmc/pull/13948)).
- **`--restrict-check`** reports a `memcpy` between overlapping ranges ([#13895](https://github.com/esbmc/esbmc/pull/13895)).
  See [restrict](/docs/usage#checking-restrict-pointer-aliasing).
- **`--all-witnesses`** treats the contents of a heap block that the program
  reads before writing as inputs ([#14250](https://github.com/esbmc/esbmc/pull/14250)).
- **Recursion that ends in a helper that calls `exit`** is no longer labelled
  `uncontrolled recursion` ([#14244](https://github.com/esbmc/esbmc/pull/14244)).
- **Inline assembly in a loop**: two loops that write an output through the same
  helper function keep the inductive step ([#14216](https://github.com/esbmc/esbmc/pull/14216)).
- **More loops end without `--unwind`**, because ESBMC evaluates bit operations
  on constants wider than 64 bits ([#14166](https://github.com/esbmc/esbmc/pull/14166)), the bits of a constant float
  ([#14167](https://github.com/esbmc/esbmc/pull/14167)), and the low bits of an address of known alignment ([#13828](https://github.com/esbmc/esbmc/pull/13828)).
- **Pointers computed from integers are solved faster** when a condition bounds
  the index ([#14112](https://github.com/esbmc/esbmc/pull/14112), [#14320](https://github.com/esbmc/esbmc/pull/14320)), and on macOS, programs that use `signbit` or `pow`
  finish under `--ir-ieee` ([#14466](https://github.com/esbmc/esbmc/pull/14466)).

### C {#unreleased-c}

- **New library models.** Most of these functions could return any value before
  and left their buffers unchanged:
  - files: `fcntl` ([#14276](https://github.com/esbmc/esbmc/pull/14276)), `statvfs` and `statfs` ([#14269](https://github.com/esbmc/esbmc/pull/14269)), `mkostemp`,
    `mkstemps` and `mktemp` ([#14272](https://github.com/esbmc/esbmc/pull/14272)), `pipe2` and `dup3` ([#14274](https://github.com/esbmc/esbmc/pull/14274)), `basename`
    and `dirname` ([#14273](https://github.com/esbmc/esbmc/pull/14273));
  - processes and users: `wait3`, `wait4` and `waitid` ([#14270](https://github.com/esbmc/esbmc/pull/14270)), `getpwuid` and
    `getpwnam` ([#14264](https://github.com/esbmc/esbmc/pull/14264)), `ttyname_r`, `getlogin_r` and `confstr` ([#14271](https://github.com/esbmc/esbmc/pull/14271));
  - messages: `sendmsg` and `recvmsg` ([#14275](https://github.com/esbmc/esbmc/pull/14275)), `accept4` ([#14274](https://github.com/esbmc/esbmc/pull/14274)), `msgget`,
    `msgsnd`, `msgrcv` and `msgctl` ([#14265](https://github.com/esbmc/esbmc/pull/14265));
  - random numbers: `drand48` and its relatives ([#14261](https://github.com/esbmc/esbmc/pull/14261)), `getentropy`,
    `getrandom` and `arc4random` ([#14268](https://github.com/esbmc/esbmc/pull/14268));
  - text: `wcstol`, `wcstod` and their variants ([#14260](https://github.com/esbmc/esbmc/pull/14260)), `getsubopt` ([#14267](https://github.com/esbmc/esbmc/pull/14267)),
    and `<regex.h>` ([#14262](https://github.com/esbmc/esbmc/pull/14262));
  - tables and lists: `lfind`, `lsearch`, `insque` and `remque` ([#14266](https://github.com/esbmc/esbmc/pull/14266)).

  Many of these models are approximate. For example, `regexec` does not interpret
  the pattern: any string may match.
- **Existing models allow more results**: `pipe` and `lseek` may fail, and
  `nanosleep` may be interrupted ([#13887](https://github.com/esbmc/esbmc/pull/13887)).
- **Headers.** More programs compile with the bundled `<pthread.h>` ([#14190](https://github.com/esbmc/esbmc/pull/14190)),
  `<sched.h>` ([#14191](https://github.com/esbmc/esbmc/pull/14191)), `<sys/time.h>` ([#14203](https://github.com/esbmc/esbmc/pull/14203)) and `<sys/socket.h>` ([#14204](https://github.com/esbmc/esbmc/pull/14204)). On
  macOS, `<dirent.h>` ([#14161](https://github.com/esbmc/esbmc/pull/14161)) and several combinations of system headers
  ([#14156](https://github.com/esbmc/esbmc/pull/14156), [#14157](https://github.com/esbmc/esbmc/pull/14157), [#14158](https://github.com/esbmc/esbmc/pull/14158), [#14159](https://github.com/esbmc/esbmc/pull/14159), [#14160](https://github.com/esbmc/esbmc/pull/14160)) now compile.
- **Bit-fields** are laid out as the System V ABIs require ([#14122](https://github.com/esbmc/esbmc/pull/14122)), and a byte
  shared by two of them can be accessed ([#14123](https://github.com/esbmc/esbmc/pull/14123)).
- **Conversions.** `u %= -4` with an `unsigned short` ([#14105](https://github.com/esbmc/esbmc/pull/14105)), `&a[1] - &a[0]`
  for the rows of an array ([#14106](https://github.com/esbmc/esbmc/pull/14106)) and the type of `s -= 1u` ([#14307](https://github.com/esbmc/esbmc/pull/14307)) follow
  the standard.
- **Two files may each define their own `struct s`** ([#14169](https://github.com/esbmc/esbmc/pull/14169)).
- **False alarms and aborts removed**: writing a member of a `#pragma pack` struct
  through a pointer ([#14125](https://github.com/esbmc/esbmc/pull/14125)), the value of `++s.f` for a bit-field ([#14115](https://github.com/esbmc/esbmc/pull/14115)),
  `>>=` on a `_Bool` ([#14114](https://github.com/esbmc/esbmc/pull/14114)), an array as the initializer of a pointer in a
  union ([#14348](https://github.com/esbmc/esbmc/pull/14348)), and `memcpy` of symbolic length past an empty object
  ([#14387](https://github.com/esbmc/esbmc/pull/14387)).
- **`--preprocess`** prints the preprocessed C or C++ program; it printed nothing
  before ([#14099](https://github.com/esbmc/esbmc/pull/14099)). See [Include paths and macros](/docs/usage#include-paths-and-macros).

Details: [C / C++](/docs/c-cpp).

### C++ {#unreleased-cpp}

- **Iterators of unordered containers** become invalid when an insertion can
  rehash ([#14074](https://github.com/esbmc/esbmc/pull/14074)), when the container is assigned to ([#14469](https://github.com/esbmc/esbmc/pull/14469)), and when a new
  element takes the place of an erased one ([#14374](https://github.com/esbmc/esbmc/pull/14374)). An erased slot that is
  reused exactly 4, 8, … times is still missed. `vector::clear` invalidates
  iterators too ([#14231](https://github.com/esbmc/esbmc/pull/14231)).
- **Language**: default member initializers can read other members ([#14086](https://github.com/esbmc/esbmc/pull/14086)),
  `using F::operator()...;` is accepted ([#14085](https://github.com/esbmc/esbmc/pull/14085)), `c ? f : g` works for two
  functions ([#14009](https://github.com/esbmc/esbmc/pull/14009)), and an aggregate base can be initialised with `A{x}`
  ([#14243](https://github.com/esbmc/esbmc/pull/14243)).
- **Temporaries** under `&&`, `||` or `?:` in a `return` are destroyed if the value
  is not of class type ([#14109](https://github.com/esbmc/esbmc/pull/14109)), and classes that use each other no longer crash
  ESBMC ([#14084](https://github.com/esbmc/esbmc/pull/14084)).
- **Exceptions**: an object whose construction threw is no longer destroyed
  ([#14082](https://github.com/esbmc/esbmc/pull/14082)), and `std::lock` and `std::scoped_lock` release their locks correctly
  when one throws ([#14242](https://github.com/esbmc/esbmc/pull/14242), [#14256](https://github.com/esbmc/esbmc/pull/14256)).
- **`std::string`**: `substr`, `swap` and `+=` keep embedded NUL characters
  ([#14173](https://github.com/esbmc/esbmc/pull/14173)).
- **`std::vector::insert`** accepts a range of any input iterator ([#14404](https://github.com/esbmc/esbmc/pull/14404)).
- **Alignment and pointer helpers**: `std::align`, `std::pointer_traits` for raw
  pointers, `std::is_swappable_with` (C++17) and `std::to_address` (C++20); and
  `std::fill_n` returns its iterator ([#14427](https://github.com/esbmc/esbmc/pull/14427)).
- **Aborts removed**: `p = operator new(n)` followed by a change of `n`
  ([#14346](https://github.com/esbmc/esbmc/pull/14346)), and a cast between pointers to structs with the same members,
  which could also fail a correct program ([#14295](https://github.com/esbmc/esbmc/pull/14295)).
- **`std::map`** is solved faster, because its storage can no longer be null
  ([#14343](https://github.com/esbmc/esbmc/pull/14343)).

See [C++ Support](/docs/c-cpp/supported-features) and
[C++ Limitations](/docs/c-cpp/limitations).

### Rust (experimental) {#unreleased-rust}

- **False proofs removed.** ESBMC now rejects crates whose code runs outside
  `main` or replaces a library function ([#14412](https://github.com/esbmc/esbmc/pull/14412)), crates with their own global
  allocator ([#14405](https://github.com/esbmc/esbmc/pull/14405)), and reads of a vtable address as an integer ([#14506](https://github.com/esbmc/esbmc/pull/14506)). It
  ignored the effects of this code before. The size of freed memory is checked
  for boxed slices and trait objects as well ([#14369](https://github.com/esbmc/esbmc/pull/14369)).
- **Smart pointers**: `Arc::downgrade` and `sync::Weak::upgrade` ([#14300](https://github.com/esbmc/esbmc/pull/14300)),
  `Rc<[T]>`, `Arc<[T]>` and `Box<[T]>` built by `alloc` ([#14342](https://github.com/esbmc/esbmc/pull/14342)), `ThinBox`
  ([#14483](https://github.com/esbmc/esbmc/pull/14483)) and the unstable functions of `Box` ([#14426](https://github.com/esbmc/esbmc/pull/14426)).
- **Cells and lazy values**: `Once`, `OnceLock` and `LazyLock`, on Linux
  ([#14308](https://github.com/esbmc/esbmc/pull/14308)).
- **Trait objects and function pointers** in constants and statics ([#14451](https://github.com/esbmc/esbmc/pull/14451),
  [#14519](https://github.com/esbmc/esbmc/pull/14519)), constructors such as `E::B` used as functions ([#14481](https://github.com/esbmc/esbmc/pull/14481)), and
  `downcast` of boxed errors with `Send` or `Sync` ([#14470](https://github.com/esbmc/esbmc/pull/14470)).
- **Strings and formatting**: `Cow` ([#14253](https://github.com/esbmc/esbmc/pull/14253)), `to_string` of integers, `bool` and
  `char` ([#14397](https://github.com/esbmc/esbmc/pull/14397)), and a width or precision taken from an argument ([#14180](https://github.com/esbmc/esbmc/pull/14180)).
- **Collections and slices**: `VecDeque` of elements with a destructor ([#14321](https://github.com/esbmc/esbmc/pull/14321)),
  rotation of any slice ([#14314](https://github.com/esbmc/esbmc/pull/14314)) and `==` of nested arrays ([#14424](https://github.com/esbmc/esbmc/pull/14424)).
- **`io::Read` and `io::Write` of byte buffers** ([#14438](https://github.com/esbmc/esbmc/pull/14438)). `Cursor`, `read_line`
  and the standard streams stay rejected.
- **Fewer runs out of time or memory**: zeroed allocations of symbolic length
  need no loop ([#14325](https://github.com/esbmc/esbmc/pull/14325)), and enums keep their variant under `--incremental-bmc`
  and `--k-induction` ([#14406](https://github.com/esbmc/esbmc/pull/14406)).

The frontend covers a subset of Rust and rejects the rest; see
[Rust](/docs/rust).

### Python {#unreleased-python}

- **Strings count characters, not bytes**, so `'éa'.index('a')` is 1 ([#14279](https://github.com/esbmc/esbmc/pull/14279),
  [#14354](https://github.com/esbmc/esbmc/pull/14354), [#14239](https://github.com/esbmc/esbmc/pull/14239)).
- **Dictionaries**: an empty `Optional[dict]` is false ([#14245](https://github.com/esbmc/esbmc/pull/14245)), a `dict`
  parameter may be `None` ([#14356](https://github.com/esbmc/esbmc/pull/14356)), and `d.get(k)` of a list gives the list or
  `None` ([#14364](https://github.com/esbmc/esbmc/pull/14364)).
- **Lists of mixed types**: the type of an element is checked when it is read, so
  a `pop` that runs only sometimes no longer gives it a wrong type ([#14277](https://github.com/esbmc/esbmc/pull/14277)).
- **Lists**: the list is no longer read from its literal after a change ([#13923](https://github.com/esbmc/esbmc/pull/13923)),
  the base of a subscript such as `rows.pop()[0]` runs once ([#14363](https://github.com/esbmc/esbmc/pull/14363)), and the
  step of a slice may be a variable ([#14165](https://github.com/esbmc/esbmc/pull/14165)).
- **Strings as arguments**: an object that stores a `str` argument keeps its value
  when the caller's variable takes the value of another one ([#14352](https://github.com/esbmc/esbmc/pull/14352)). Before,
  ESBMC could prove false claims about it.
- **More types are inferred**: values of a dictionary returned by `-> dict`
  ([#14323](https://github.com/esbmc/esbmc/pull/14323)), a parameter rebound to another type ([#14331](https://github.com/esbmc/esbmc/pull/14331)), lists built by
  `extend` ([#14350](https://github.com/esbmc/esbmc/pull/14350)) and lists from `and` or `or` ([#14355](https://github.com/esbmc/esbmc/pull/14355)).
- **Generators**: a generator expression or `reversed()` bound to a name is empty
  after it was read ([#14311](https://github.com/esbmc/esbmc/pull/14311)).
- **Errors**: an invalid literal pattern raises `re.error` ([#14353](https://github.com/esbmc/esbmc/pull/14353)), and
  `assert t == (1, 2)` fails as an assertion if the lengths differ ([#14220](https://github.com/esbmc/esbmc/pull/14220)).
- **`math.fsum`** rounds once, from the exact sum ([#14301](https://github.com/esbmc/esbmc/pull/14301)).
- **Sets** have `difference_update`, `intersection_update` and
  `symmetric_difference_update` ([#13965](https://github.com/esbmc/esbmc/pull/13965)).

See [Supported Features](/docs/python/supported-features) and
[Limitations](/docs/python/limitations).

### CBMC goto-binaries {#unreleased-cbmc}

- **Uninterpreted functions** (`__CPROVER_uninterpreted_*`) can be called
  ([#14499](https://github.com/esbmc/esbmc/pull/14499)).
- **False alarms removed** for trailing arrays followed by padding ([#14478](https://github.com/esbmc/esbmc/pull/14478)) and
  for the arithmetic inside an overflow test ([#14409](https://github.com/esbmc/esbmc/pull/14409)).

See [Reading a CBMC goto-binary](/docs/usage#reading-a-cbmc-goto-binary).

## Version 9.0.3 {#v9-0-3}

Released on 1 January 2027. The
[release notes](https://github.com/esbmc/esbmc/releases/tag/v9.0.3) have the full
list of changes and the benchmark results.

### Changes that can affect your results {#v9-0-3-behaviour}

- **`--schedule` is removed** ([#13988](https://github.com/esbmc/esbmc/pull/13988)). It encoded every interleaving in one
  formula that grew exponentially with `--context-bound`. Without the option,
  ESBMC explores the interleavings one by one. The prototype
  [`--partial-order`](/docs/theory/concurrency#partial-order-encoding) encodes
  them in one formula, for the constructs it supports.
- **File and socket calls can fail.** `open`, `read` and `write` may return -1
  with valid arguments, and `write` may write fewer bytes than asked ([#13890](https://github.com/esbmc/esbmc/pull/13890)). A
  failed call sets `errno` to any positive value, or to `EBADF` for a negative
  descriptor ([#13869](https://github.com/esbmc/esbmc/pull/13869)). `fprintf`, `dprintf` and `vfprintf` may fail too
  ([#13892](https://github.com/esbmc/esbmc/pull/13892)). Code that ignores these results is now reported:

  ```c
  int fd = open("log.txt", O_WRONLY);
  assert(fd >= 0);                      /* now FAILED */
  ```

- **More POSIX calls change their arguments.** A buffer or struct that kept its
  old contents after a call now holds any value the call can store there. See
  [the new library models](#v9-0-3-c).
- **C++ input can end or be malformed.** `std::cin >> v` may set `failbit` or
  `eofbit` ([#13974](https://github.com/esbmc/esbmc/pull/13974)), and reading into a `char` buffer or a `std::string` stores
  arbitrary text ([#13972](https://github.com/esbmc/esbmc/pull/13972), [#13973](https://github.com/esbmc/esbmc/pull/13973)). Test the stream before you use the value.
- **`--abstract-nonlinear-step` can lose proofs.** If a step fails with only
  products abstracted, it is no longer solved again exactly ([#13875](https://github.com/esbmc/esbmc/pull/13875)). A proof by
  induction that needs the exact value of a product can be lost, for example one
  that relies on `1 * b == b`. See
  [Verification Strategies](/docs/usage#verification-strategies).
- **Threads**: the default schedule reduction could miss a violation on one side
  of a branch when another thread had to run first ([#14380](https://github.com/esbmc/esbmc/pull/14380)).
- **Memory shared after `fork`** is not modelled. A program that keeps a
  `MAP_SHARED` mapping across a `fork` now gets a warning and
  `VERIFICATION UNKNOWN` instead of a proof ([#14341](https://github.com/esbmc/esbmc/pull/14341)).

### C {#v9-0-3-c}

- **New library models.** ESBMC now models these functions, most of which could
  return any value before and left their buffers unchanged:
  - files: `stat` and its relatives ([#14149](https://github.com/esbmc/esbmc/pull/14149)), `access`, `unlink`, `mkdir` and
    similar calls ([#14206](https://github.com/esbmc/esbmc/pull/14206)), `mkstemp`, `remove` and `rename` ([#14197](https://github.com/esbmc/esbmc/pull/14197)), `pread`
    and `pwrite` ([#14199](https://github.com/esbmc/esbmc/pull/14199)), `readv` and `writev` ([#14211](https://github.com/esbmc/esbmc/pull/14211)), `dup` ([#14207](https://github.com/esbmc/esbmc/pull/14207)),
    `getcwd` and `readlink` ([#14155](https://github.com/esbmc/esbmc/pull/14155)), `realpath` ([#14201](https://github.com/esbmc/esbmc/pull/14201));
  - streams: `tmpfile`, `freopen` and `ungetc` ([#14196](https://github.com/esbmc/esbmc/pull/14196)), `getdelim` ([#14198](https://github.com/esbmc/esbmc/pull/14198)),
    `popen` ([#14205](https://github.com/esbmc/esbmc/pull/14205));
  - processes and signals: `fork` and the `exec` functions ([#14208](https://github.com/esbmc/esbmc/pull/14208)), `wait` and
    `waitpid` ([#14150](https://github.com/esbmc/esbmc/pull/14150)), `sigaction` ([#14153](https://github.com/esbmc/esbmc/pull/14153)), `sigwait` ([#14214](https://github.com/esbmc/esbmc/pull/14214)), `quick_exit`
    ([#14202](https://github.com/esbmc/esbmc/pull/14202));
  - system: `mmap` and `munmap` ([#14210](https://github.com/esbmc/esbmc/pull/14210)), `sysconf` ([#14213](https://github.com/esbmc/esbmc/pull/14213)), `getrlimit`
    ([#14152](https://github.com/esbmc/esbmc/pull/14152)), `uname` ([#14151](https://github.com/esbmc/esbmc/pull/14151)), `gettimeofday` ([#14148](https://github.com/esbmc/esbmc/pull/14148)), `sleep` ([#14209](https://github.com/esbmc/esbmc/pull/14209));
  - strings: `strtok_r` ([#14140](https://github.com/esbmc/esbmc/pull/14140)), `strcoll` and `strxfrm` ([#14143](https://github.com/esbmc/esbmc/pull/14143)), the wide and
    multibyte functions ([#14144](https://github.com/esbmc/esbmc/pull/14144), [#14145](https://github.com/esbmc/esbmc/pull/14145), [#14146](https://github.com/esbmc/esbmc/pull/14146));
  - network: `inet_ntop` ([#14200](https://github.com/esbmc/esbmc/pull/14200)), and `recv` now fills its buffer ([#14187](https://github.com/esbmc/esbmc/pull/14187));
  - `<fenv.h>` ([#14195](https://github.com/esbmc/esbmc/pull/14195)) and the attributes of threads, mutexes and other
    synchronisation objects ([#14192](https://github.com/esbmc/esbmc/pull/14192), [#14193](https://github.com/esbmc/esbmc/pull/14193), [#14194](https://github.com/esbmc/esbmc/pull/14194)).

  Files, processes and mappings are modelled only in part. For example, `access`
  may fail after `mkdir` succeeds, and memory that `fork` shares between two
  processes is not modelled.
- **`longjmp` ends the locals of the blocks it leaves**, so a later read of one
  through a pointer is reported ([#13846](https://github.com/esbmc/esbmc/pull/13846)).
- **A program's own `sqrt`** is used instead of the library's ([#13952](https://github.com/esbmc/esbmc/pull/13952)).
- **Fortified string functions**, such as the `__builtin___memset_chk` that
  `_FORTIFY_SOURCE` uses, are modelled; the `sprintf` ones are not ([#14170](https://github.com/esbmc/esbmc/pull/14170)).
- **Mathematical functions**: the `libm` models handle extreme arguments
  ([#13888](https://github.com/esbmc/esbmc/pull/13888), [#14189](https://github.com/esbmc/esbmc/pull/14189)), and `strtod` reads hexadecimal numbers, `inf` and `nan`
  ([#13889](https://github.com/esbmc/esbmc/pull/13889)).

Details: [C / C++](/docs/c-cpp).

### C++ {#v9-0-3-cpp}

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

### Rust (experimental) {#v9-0-3-rust}

- **Pointers to `extern` functions** can be called ([#13992](https://github.com/esbmc/esbmc/pull/13992)).
- **Formatting**: a constant precision, user-written `Display` and `Debug` impls
  in `print!`, and `dbg!` ([#14070](https://github.com/esbmc/esbmc/pull/14070), [#13932](https://github.com/esbmc/esbmc/pull/13932), [#14011](https://github.com/esbmc/esbmc/pull/14011)). Formatting a float with
  `format!` is still rejected.
- **Strings and collections**: `concat` and `join` ([#13901](https://github.com/esbmc/esbmc/pull/13901)), `str::replace`,
  `repeat` and ASCII case conversion ([#14078](https://github.com/esbmc/esbmc/pull/14078)), and hash tables with
  `BuildHasherDefault` ([#13929](https://github.com/esbmc/esbmc/pull/13929)).
- **Integers**: `carrying_add` and `borrowing_sub` ([#14217](https://github.com/esbmc/esbmc/pull/14217)).
- **More undefined behaviour is found** in crates with `unsafe` code:
  `mem::swap` of an invalid value ([#14117](https://github.com/esbmc/esbmc/pull/14117)), and reads of an invalid value from
  types such as `Result<char, String>` ([#14137](https://github.com/esbmc/esbmc/pull/14137)).

The frontend covers a subset of Rust and rejects the rest; see
[Rust](/docs/rust).

### Python {#v9-0-3-python}

- **Errors are raised where CPython raises them**: `TypeError` for an unhashable
  key ([#13921](https://github.com/esbmc/esbmc/pull/13921)), for an operator the operands lack ([#13949](https://github.com/esbmc/esbmc/pull/13949)) and for an argument
  of a wrong type ([#13938](https://github.com/esbmc/esbmc/pull/13938)); `ValueError` for a date that does not exist ([#13914](https://github.com/esbmc/esbmc/pull/13914))
  and an unknown format code ([#13937](https://github.com/esbmc/esbmc/pull/13937)); `OverflowError` from `int.to_bytes`
  ([#13916](https://github.com/esbmc/esbmc/pull/13916)). For example:

  ```python
  d = {}
  d[[3]] = 4      # now FAILED: uncaught TypeError
  ```

- **Classes**: `super()` follows the class of the object ([#13908](https://github.com/esbmc/esbmc/pull/13908)), frozen
  dataclasses refuse writes ([#13918](https://github.com/esbmc/esbmc/pull/13918)), and `__init_subclass__` runs ([#13909](https://github.com/esbmc/esbmc/pull/13909)). A
  class that defines `__setattr__`, `__delattr__`, `__instancecheck__`,
  `__subclasscheck__` or `__set_name__` is now refused, because ESBMC ignored
  these methods ([#13909](https://github.com/esbmc/esbmc/pull/13909)).
- **Evaluation order**: a comprehension ([#13902](https://github.com/esbmc/esbmc/pull/13902)) or the default of `dict.get`
  ([#13943](https://github.com/esbmc/esbmc/pull/13943)) runs exactly when Python runs it, and a `for` over a generator takes
  one item at a time ([#13906](https://github.com/esbmc/esbmc/pull/13906)).
- **Dictionaries that hold lists**: `get`, `pop`, `setdefault` and `==` use the
  contents of the list, not its address ([#13969](https://github.com/esbmc/esbmc/pull/13969)).
- **No definite answer where ESBMC does not know it**: a regular expression the
  model does not read ([#13904](https://github.com/esbmc/esbmc/pull/13904)), `isdigit` and its siblings beyond ASCII ([#13947](https://github.com/esbmc/esbmc/pull/13947)), and
  `os.path.exists` ([#13922](https://github.com/esbmc/esbmc/pull/13922)) can now have either result.

See [Supported Features](/docs/python/supported-features) and
[Limitations](/docs/python/limitations).

### Engine and solvers {#v9-0-3-engine}

- **Loop invariants can name several targets of a pointer**, as in
  `p == &a || p == &b` ([#13928](https://github.com/esbmc/esbmc/pull/13928)). See
  [Loop Invariants](/docs/loop-invariants).
- **Loops bounded by a constant argument** are unrolled by `--goto-unwind`
  ([#14069](https://github.com/esbmc/esbmc/pull/14069)).
- **`--no-reachable-memory-leak` follows addresses in heap tables of symbolic
  size**, if the program stores to at most 8 of their indices ([#13934](https://github.com/esbmc/esbmc/pull/13934)).
- **C++ threads**: `std::thread` takes any callable ([#14046](https://github.com/esbmc/esbmc/pull/14046)), and `std::scoped_lock`
  and `std::call_once` are modelled ([#14047](https://github.com/esbmc/esbmc/pull/14047)).
- **`--interval-analysis` could give a wrong `VERIFICATION SUCCESSFUL`** for
  mutually recursive functions and after a `printf` with `%n` ([#13899](https://github.com/esbmc/esbmc/pull/13899), [#13896](https://github.com/esbmc/esbmc/pull/13896)).
- **A cast of infinity to `float`** under directed rounding could give `FLT_MAX`
  ([#13917](https://github.com/esbmc/esbmc/pull/13917)).
- **`--scalarize-structs` lost the padding bytes** of a copied struct ([#13982](https://github.com/esbmc/esbmc/pull/13982)).
- **`--all-witnesses` repeated witnesses** that differed only in padding ([#13936](https://github.com/esbmc/esbmc/pull/13936)).
- **Runs with Z3 could hang after `--timeout`** in Python and Rust. macOS and
  glibc before 2.34 are not covered by the fix ([#13985](https://github.com/esbmc/esbmc/pull/13985)).
- **Constants of nested structs are kept** where two branches merge, so loops
  that depend on them can end ([#13894](https://github.com/esbmc/esbmc/pull/13894)). Pointers computed from integers are
  solved faster in more programs ([#13859](https://github.com/esbmc/esbmc/pull/13859)).

## Version 9.0.2 {#v9-0-2}

Released on 29 December 2026. The
[release notes](https://github.com/esbmc/esbmc/releases/tag/v9.0.2) have the full
list of changes and the benchmark results.

### Changes that can affect your results {#v9-0-2-behaviour}

- **`--termination` reported some loops that run forever as terminating**, for
  example when an unsigned counter wraps. Repeat termination proofs made with
  v9.0.1 or earlier ([#13780](https://github.com/esbmc/esbmc/pull/13780)).
- **`--interval-analysis` could give a wrong `VERIFICATION SUCCESSFUL`** for
  recursive calls that swap arguments and for comparisons with NaN ([#13897](https://github.com/esbmc/esbmc/pull/13897)).
- **Inline assembly outputs** take an arbitrary value instead of keeping the old
  one. Writes to memory are still not modelled ([#13831](https://github.com/esbmc/esbmc/pull/13831)). When ESBMC cannot tell
  which object a loop writes this way, it turns off the inductive step, so some
  proofs by k-induction are lost
  ([#14179](https://github.com/esbmc/esbmc/issues/14179)).
- **`fputs` and `fputc`** may succeed or fail ([#13858](https://github.com/esbmc/esbmc/pull/13858)).
- **A weak compare-and-exchange can fail** although the values match, as C11
  allows ([#13832](https://github.com/esbmc/esbmc/pull/13832)). Call it in a loop, or use the strong form.
- **Some library models cost more.** `mktime` now normalises the date in an
  unknown time zone, which can take the solver much longer ([#13824](https://github.com/esbmc/esbmc/pull/13824)). A loop over
  the name that `setlocale` returns may need `--unwind` ([#13853](https://github.com/esbmc/esbmc/pull/13853)).

### Verification algorithms {#v9-0-2-algorithms}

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
  step** with `--abstract-nonlinear-step` ([#13787](https://github.com/esbmc/esbmc/pull/13787)). See
  [Verification Strategies](/docs/usage#verification-strategies).
- **Large steps of `k` can be limited.** With `--k-step-max-jump N`,
  `--k-step-factor` applies only while every path is still inside a loop, and `k`
  grows by at most `N` at a time ([#13786](https://github.com/esbmc/esbmc/pull/13786)).
- **Solver probes can have their own time limit**, with
  `--smt-symex-probe-time-limit` (used with `--smt-during-symex`) ([#13841](https://github.com/esbmc/esbmc/pull/13841)).
- **Pointers computed from integers are solved faster** in some programs, for
  example `(int *)((uintptr_t)g + 4 * i)` with a bounded `i` ([#13868](https://github.com/esbmc/esbmc/pull/13868)).

### C and C++ {#v9-0-2-c}

- **`constructor`, `destructor` and `cleanup` attributes** are honoured: the
  functions they name now run ([#13822](https://github.com/esbmc/esbmc/pull/13822)).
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

- **Library models**: `scanf` supports `%ms` ([#13893](https://github.com/esbmc/esbmc/pull/13893)), `getopt_long` writes
  `*flag` and `*longindex` ([#13856](https://github.com/esbmc/esbmc/pull/13856)), and `write` checks its buffer ([#13840](https://github.com/esbmc/esbmc/pull/13840)).
- **`std::string`**: `replace`, `insert`, `append` and `copy` no longer hide
  errors ([#13836](https://github.com/esbmc/esbmc/pull/13836), [#13879](https://github.com/esbmc/esbmc/pull/13879)).
- **Unordered containers**: `++` on an erased or end iterator is reported
  ([#13848](https://github.com/esbmc/esbmc/pull/13848)).

### Rust (experimental) {#v9-0-2-rust}

- **Loop invariants.** `esbmc::loop_invariant` with `--loop-invariant-check`
  proves a loop for any number of iterations ([#13814](https://github.com/esbmc/esbmc/pull/13814)). See
  [Loop invariants](/docs/rust#loop-invariants) for an example.
- **`extern` functions** can be called. The result is arbitrary, and ESBMC
  assumes that the function does nothing undefined ([#13870](https://github.com/esbmc/esbmc/pull/13870), [#13883](https://github.com/esbmc/esbmc/pull/13883)).
- **Formatting**: `{:?}` of arrays, slices and collections ([#13811](https://github.com/esbmc/esbmc/pull/13811), [#13874](https://github.com/esbmc/esbmc/pull/13874)).
- **Reads of padding** in crates with `unsafe` code are reported ([#13857](https://github.com/esbmc/esbmc/pull/13857)).

### Python {#v9-0-2-python}

- **Private names** are mangled per class ([#13820](https://github.com/esbmc/esbmc/pull/13820)).
- **`finally`** runs when a handler raises ([#13818](https://github.com/esbmc/esbmc/pull/13818)).
- **Sets and lists**: `|=`, `&=`, `-=`, `^=` and `*=` update the same object
  ([#13827](https://github.com/esbmc/esbmc/pull/13827)), and lists of tuples are sorted item by item ([#13819](https://github.com/esbmc/esbmc/pull/13819)).
- **An empty `randint` range** raises `ValueError` ([#13821](https://github.com/esbmc/esbmc/pull/13821)).

### Concurrency and memory {#v9-0-2-concurrency}

- **`--data-races-check` checks every access of a statement**, so the read of
  `d[0]` in `d[2] = d[0]` is no longer hidden by the write ([#13837](https://github.com/esbmc/esbmc/pull/13837)). Accesses
  through a cast and to an escaped thread-local are checked too ([#13835](https://github.com/esbmc/esbmc/pull/13835)).
- **A thread-local object ends with its thread**, so reading it later through a
  pointer is reported, except under `--partial-order` ([#13847](https://github.com/esbmc/esbmc/pull/13847)).
- **`--no-reachable-memory-leak` follows addresses kept in integers**, so it has
  fewer false alarms ([#13845](https://github.com/esbmc/esbmc/pull/13845)).

See [Concurrency](/docs/theory/concurrency) and
[Memory Model](/docs/theory/memory-model).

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
