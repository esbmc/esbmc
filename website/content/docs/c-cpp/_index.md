---
title: C and C++
weight: 100
---

C and C++ are ESBMC's primary frontends, built on Clang/LLVM. ESBMC verifies C
(up to C23) and C++ (up to C++20, with selected C++23 features). It checks
memory safety, arithmetic overflow, pointer safety, concurrency properties and
user assertions, and reports a counterexample for a violation it finds. A
successful run proves their absence only up to the loop unwinding bound,
unless the unwinding assertions hold or k-induction closes the proof.

To get started, see the [Usage](/docs/usage) guide and the
[Constructs](/docs/constructs) reference for the verification annotations. The
pages below cover C/C++-specific tooling and support.

## C language and library support

Beyond standard C, the frontend handles the GNU extensions that appear in real
code — statement expressions, `__attribute__`, `typeof`, computed `goto`
(`goto *label_ptr` over a `void *` label array), and `__label__` local label
declarations.

`-f` flags are passed on to Clang: `-f unsigned-char` (or `--funsigned-char`)
makes plain `char` unsigned, as `-funsigned-char` does for a compiler, and
`-f ms-extensions` (or `--fms-extensions`) accepts Microsoft extensions such as
a struct member of a named struct type with no member name.

`==` and `!=` on `_Complex` operands compare the real and imaginary parts as
real numbers, so `-0.0` equals `+0.0` and a NaN part compares unequal. A real
operand of complex `+`, `-`, `*` or `/` applies to each part, and `*` and `/`
recover the infinities that C17 G.5.1p4 requires, where the textbook formulas
give NaN. A `sizeof` operand of variable length array type is evaluated (C17
6.5.3.4p2), so for `int a[n][n]`, `sizeof(a[i++])` increments `i`. Its size
expressions are evaluated as written, so `sizeof(int[0 * n++])` increments `n`
and `sizeof(int[0 & 1 / z])` reports a division by zero when `z == 0`. A
variable length array initialised with `= {}` (C23) is zero-filled. Under
`--volatile-check`, every read of a volatile object, including a struct member
and a read through a volatile-qualified pointer, returns a fresh
nondeterministic value.

Under `--overflow-check`, a signed left shift with a non-negative left operand
overflows in C when the result does not fit the signed type (C11 6.5.7p4), so
`1 << 31` on a 32-bit `int` is reported. In C++ before C++20 it overflows only
when the result does not fit the corresponding unsigned type (CWG 1457), so
`1 << 31` is defined and `2 << 31` is reported; from C++20 every such shift is
defined.

Arithmetic and compound assignment on two `_BitInt(N)` operands run at width
`N`, since C23 6.3.1.1p2 exempts bit-precise integers from the integer
promotions, so `--overflow-check` tests the `_BitInt(N)` range rather than
`int`'s. Shifts still promote. An integer literal wider than 64 bits, such as
`0x10000000000000000uwb`, keeps all its bits
([#12268](https://github.com/esbmc/esbmc/pull/12268)).

A compound literal in an unbraced `if`, `else`, `for`, `while` or `do` body
lives only as long as that body (C11 6.8.4p3, 6.8.5p5), so in
`if (c) p = (int[]){1, 2};` a later `*p` is reported as a dereference of an
expired pointer ([#12728](https://github.com/esbmc/esbmc/pull/12728)).

`#pragma comment(...)` directives are ignored in C and C++, since they only
pass information to the linker.

See [Arguments of `main`](/docs/usage#arguments-of-main) for how `argv` and
`envp` are modelled.

Functions marked `__attribute__((constructor))` run before `main`, by priority,
and those marked `destructor` run in reverse order at exit, after the `atexit`
handlers. The function named by `__attribute__((cleanup(f)))` runs whenever the
variable goes out of scope
([#13822](https://github.com/esbmc/esbmc/pull/13822)).

ESBMC does not interpret inline assembly. Each output operand of a GCC-style
`asm` statement takes a nondeterministic value. If the template is empty, a
`"+"` operand keeps its value and an output tied to an input takes that input's
value. Writes to memory are not modelled, and a non-empty template with a
`"memory"` clobber prints a warning, so a proof about such memory is not
reliable ([#13831](https://github.com/esbmc/esbmc/pull/13831)).

On the library side, C11 concurrency is modelled as well as POSIX threads:
`<threads.h>` (`thrd_*`, `mtx_*`, `cnd_*`, `tss_*`) has an operational model
lowered onto the same pthread model, and the `__c11_atomic_*` builtins behind
`<stdatomic.h>` are modelled directly. The pthread model itself covers barriers,
spinlocks, read/write locks, and the recursive and error-checking mutex kinds
selected through `pthread_mutexattr_settype`. `pthread_mutex_unlock` on a
recursive mutex the caller does not hold returns `EPERM` and releases nothing
([#12746](https://github.com/esbmc/esbmc/pull/12746)).
`pthread_mutex_timedlock` and the read/write timed locks take a free lock at
once; on a held lock they either fail with `ETIMEDOUT` or wait and take it,
chosen nondeterministically, so the timeout value is not modelled. `pthread_key_delete`
(and `tss_delete`) removes the key's destructor
([#12738](https://github.com/esbmc/esbmc/pull/12738)). A thread with a pending
`pthread_cancel` ends with `PTHREAD_CANCELED` at `pthread_join`, `sem_wait`,
`nanosleep`, `clock_nanosleep` and a timed-out `sem_timedwait`
([#12767](https://github.com/esbmc/esbmc/pull/12767)). See
[Concurrency](/docs/theory/concurrency).

Clang's `__builtin_` spellings of the memory and string routines — including
`__builtin_memset`, `__builtin_memcmp`, `__builtin_strncpy` and
`__builtin_calloc` — are rewritten to the names ESBMC models, so they behave as
the plain calls do instead of going nondeterministic. A rewritten call costs
what the plain call does: where its model is a loop (for example `strncpy`, or a
`memcpy` beyond the [directly encoded](/docs/constructs#bulk-memory-operations)
sizes), a large object needs an adequate `--unwind`. The same holds for the
`__builtin_` spellings of `<math.h>`
functions (`__builtin_frexp` writes its exponent), and `__builtin_abs`,
`__builtin_labs`, `__builtin_llabs`, `__builtin_popcountg`, `__builtin_clrsb`,
the `__builtin_rotateleft*`/`rotateright*` and `__builtin_bitreverse*` families
are computed exactly. The `__atomic_<op>_fetch`, `__sync_<op>_and_fetch`,
`__sync_bool_compare_and_swap`, `__sync_val_compare_and_swap`,
`__sync_lock_test_and_set`, `__sync_lock_release` and `__atomic_exchange`
builtins update the object atomically and return the value C11 and GCC specify.
A weak compare-and-exchange may fail although the values match, as C11
7.17.7.4 allows, so it belongs in a loop
([#13832](https://github.com/esbmc/esbmc/pull/13832)).

`free`, `malloc` and `realloc` behave the same when called through a function
pointer ([#13873](https://github.com/esbmc/esbmc/pull/13873)). The
`__builtin___*_chk` forms that `_FORTIFY_SOURCE` puts in place of `memcpy`,
`memmove`, `memset`, `strcpy`, `stpcpy`, `strncpy`, `strcat` and `strncat`
assert that the destination is large enough and then act as the plain function.
The fortified `sprintf` family is not covered
([#14170](https://github.com/esbmc/esbmc/pull/14170)).

These `<arm_neon.h>` intrinsics are modelled, with their `q` forms:

- loads and stores: `vld1`–`vld4` and `vst1`–`vst4` with their `_x2`–`_x4`
  forms, and `vld1_dup`
- lanes and permutes: the lane gets and sets of 8- to 64-bit integer and
  `float`/`double` lanes, `vbsl`, `vext`, `vzip`, `vuzp`, `vtrn`, and the table
  lookups `vtbl`, `vqtbl` and `vqtbx`
- arithmetic: `vmax`/`vmin` on 8- to 32-bit integer and `float`/`double`
  lanes, the reductions `vaddv`, `vmaxv` and `vminv`, the widening sum
  `vaddlv`, the pairwise sums `vpadd`, `vpaddl`, `vpadal` and `vpaddd`, `vabs`,
  `vqabs`, `vabd`, `vqadd`, `vqsub`, `vfma`, `vqdmulh` and `vqrdmulh`
- compares: `vceqz`, `vcgtz`, `vcltz`, `vtst`, and the absolute compares
  `vcagt`, `vcage`, `vcalt` and `vcale`
- widening, narrowing and shifts: `vmovl`, `vshll_n`, the 8- to 32-bit integer
  forms of `vmull`, `vshl_n`, `vshr_n`, `vmovn`, `vqmovn`, `vqmovun`, and the
  plain, rounding and saturating narrowing shifts (`vshrn_n` to `vqrshrun_n`)
- conversions: `vcvt` between float and integer lanes in each rounding mode
  (`vcvta`, `vcvtm`, `vcvtn`, `vcvtp`), the fixed-point `vcvt_n`, the float
  width conversions `f32`↔`f64` and `f16`↔`f32`, and `vrnd` in each mode

A load reads memory, a store writes it, and each lane a load or store moves is
bounds-checked. Loads and stores need no alignment, so a lane in a packed
struct member is moved without an alignment report
([#11140](https://github.com/esbmc/esbmc/pull/11140),
[#11178](https://github.com/esbmc/esbmc/pull/11178),
[#11468](https://github.com/esbmc/esbmc/pull/11468); the other models come
from #11617–#11621, #11623, #11624, #11626, #11632 and #11633). A modelled
builtin called on an element type its model does not cover fails with
`unsupported NEON element type`. Any other NEON builtin, such as the
single-lane loads and stores (`vld1q_lane_s32`, `vst1q_lane_s32`), the scalar
conversions (`vcvts_s32_f32`) and `vcvtx`, has no model: ESBMC warns
`no body for function __builtin_neon_...`, the call returns a nondeterministic
value, and it writes no memory, so an assertion on what an unmodelled store
should have written can be reported as holding. `--havoc-undefined-functions`
makes such a call write a nondeterministic value to each object its non-const
pointer arguments may point to.

These C library functions gained operational models, so a call reads and
writes memory and returns the value the standard specifies rather than a
nondeterministic one:

- `qsort` (an insertion sort that swaps whole elements) and `bsearch`. A
  comparator whose parameter types do not match the call is reported as
  undefined behaviour (C11 6.3.2.3p8)
- `strnlen`, `strndup` (copies at most `n` bytes into a `malloc`ed buffer, so
  an over-read or a leaked copy is caught), `strcasecmp`, `strncasecmp`
- `stpcpy`, `strlcpy` and `memccpy`
  ([#11031](https://github.com/esbmc/esbmc/pull/11031))
- `log10` and `cbrt`/`cbrtf` from musl, `cbrtl`, and `ilogb`/`logb` with their
  `f` and `l` forms; `atof` as `strtod(nptr, NULL)`
- `pthread_once`, which C11 `call_once` delegates to: one caller runs the
  routine and the others wait for it to finish
- `strcasecmp_l`, `strncasecmp_l` and the `<ctype.h>` functions that take a
  `locale_t` (`isalpha_l` to `isxdigit_l`, `tolower_l`, `toupper_l`). Each
  behaves as its locale-free counterpart: only the C locale is modelled
- `nextafterl`, `nexttoward`, `nexttowardf` and `nexttowardl`
- `sem_trywait`, which takes an available semaphore or fails with `EAGAIN`
  without blocking, and `sem_timedwait`, which takes the semaphore, waits as
  `sem_wait` does, or fails with `ETIMEDOUT`. The timeout value is not modelled
- `sem_getvalue`, which stores the semaphore's count, or 0 while threads wait
  ([#11306](https://github.com/esbmc/esbmc/pull/11306))
- glibc's `__ctype_b_loc`, which the `<ctype.h>` macros call in preprocessed
  glibc programs. It returns glibc's C-locale class table, so `isspace(c)` in
  such a program is not reported as a `NULL` dereference

Much of the POSIX interface is modelled as well: files and directories
(`stat`, `open`, `dup`, `fcntl`, `mkstemp`, `realpath`), processes (`fork`, the
`exec` functions, `waitpid`), memory mappings (`mmap`), messages (`sendmsg`,
`msgsnd`), users (`getpwuid`) and regular expressions (`regcomp`, `regexec`).
[What's New](/docs/whats-new) lists the functions that each version added.

These models are approximate. A call may fail or return any result that it can
produce, and ESBMC does not keep a file system: `access` may fail after `mkdir`
succeeds, and `regexec` may match any string. A false alarm is therefore
possible. Memory that `fork` shares between two processes is not modelled; a
`fork` after a `MAP_SHARED` mapping gives a warning and `VERIFICATION UNKNOWN`
([#14341](https://github.com/esbmc/esbmc/pull/14341)).

Several existing models were corrected: `strtol` and its siblings parse digits
by base and set `endptr` and `errno` as C11 7.22.1.4 requires; `strtod` rounds
correctly when the digits and decimal exponent are exact, and it reads
hexadecimal numbers, `inf` and `nan` and sets `ERANGE` on overflow
([#13889](https://github.com/esbmc/esbmc/pull/13889)); `atan2`, `hypot`,
`ldexp`/`scalbn`, `nextafter` and `fesetround` follow C11 for signed zeros,
infinities, NaNs, subnormals, overflow and unrecognised modes; and `frexpl`,
`ldexpl` and their relatives read `long double` in the binary128 layout ESBMC
encodes. `timegm` normalises every `struct tm` field, recomputes `tm_wday` and
`tm_yday`, and returns the exact `time_t`, or -1 when the result does not fit.
Under `--fixedbv`, `fmod`, `remainder`, `remquo` and `nearbyint` have exact
fixed-point bodies, and `sqrt` keeps its C body instead of being rewritten to
the floating-point `ieee_sqrt`
([#12538](https://github.com/esbmc/esbmc/pull/12538)). `pow(x, -n)` for an
integral `n` that fits 32 bits is computed as `1 / x^n` rather than
`(1/x)^n`, so `pow(10, -2)` equals `1 / 100.0`
([#12513](https://github.com/esbmc/esbmc/pull/12513)).
`pthread_exit` runs the cleanup handlers pushed with `pthread_cleanup_push`
outside its atomic section, so other threads can interleave with them.

Other models now keep error and end-of-input paths reachable and check the
memory they touch:

- `calloc` returns `NULL` when `nmemb * size` wraps `size_t`, instead of
  pruning the path
- `aligned_alloc` sets the program's `errno` to `EINVAL` or `ENOMEM` when it
  fails, and leaves it unchanged when it succeeds
  ([#11452](https://github.com/esbmc/esbmc/pull/11452))
- `posix_memalign` returns `EINVAL` only for an alignment that is not a power
  of two multiple of `sizeof(void *)` and places no condition on the size, so
  `posix_memalign(&p, 16, 24)` can succeed
- `fgets` returns `NULL` when end-of-file comes before any character, and
  `read` may return 0
- `getopt` returns a nondeterministic option, so every `case` of the usual
  `while ((c = getopt(...)) != -1) switch (c)` loop is explored
- `asctime`, `ctime` and their `_r` forms return a 25-character string in the
  C17 7.27.3.1 layout
- `fwrite` and `fputs` read their buffer, and `memcmp` checks that all `n`
  bytes of both objects can be read, so an over-read or a use-after-free
  through them is reported. `write` makes the same check
  ([#13840](https://github.com/esbmc/esbmc/pull/13840))
- `open`, `read` and `write` may return -1 with valid arguments, and `write` may
  write fewer bytes than asked
  ([#13890](https://github.com/esbmc/esbmc/pull/13890)). `fputs` and `fputc` may
  succeed or fail, and each stream has its own error indicator
  ([#13858](https://github.com/esbmc/esbmc/pull/13858))
- a failed file or socket call sets `errno` to any positive value, or to `EBADF`
  for a negative descriptor, and each thread has its own `errno`
  ([#13869](https://github.com/esbmc/esbmc/pull/13869))
- `getopt_long` writes `*flag` and `*longindex`, and `optarg` may point inside an
  argument such as `--out=file`. The model reads at most 64 table entries and 16
  characters of an argument
  ([#13856](https://github.com/esbmc/esbmc/pull/13856))
- `strftime` stores nondeterministic text and `strptime` may stop at any position
  ([#13862](https://github.com/esbmc/esbmc/pull/13862)); `mktime` normalises
  every field and assumes an unknown time zone, which can make a program that
  calls it slow to verify
  ([#13824](https://github.com/esbmc/esbmc/pull/13824)); `strerror` returns
  arbitrary text ([#14010](https://github.com/esbmc/esbmc/pull/14010))

ESBMC interprets the `printf` family itself. The value a call returns and the
characters `sprintf` and `snprintf` store follow C11 7.21.6.1: `%n` writes the
count so far through its pointer, a `*` width or precision reads its `int`
argument, `%e` and `%g` of a constant `double` use a two-digit exponent and the
`%g` style rule, `%ls` of an ASCII wide string literal prints one byte per
character, and integer and `%s` conversions store their exact characters even
for a nondeterministic argument (up to 64 output characters). `snprintf` of an
infinity or a NaN with `%f` counts the three characters of `inf` or `nan`
([#13891](https://github.com/esbmc/esbmc/pull/13891)). In the `scanf` family,
the POSIX conversions `%ms`, `%m[` and `%mc` allocate the string, so the leak
check sees it ([#13893](https://github.com/esbmc/esbmc/pull/13893)). `vsprintf` and
`vsnprintf` format their `va_list` arguments, on targets whose `va_list` is a
`char *` (such as macOS on Apple silicon) and with x86_64's array-of-struct
`va_list`, when the call sits in the variadic function that started the
`va_list` and no `va_arg` has read from it yet. A `va_list` received as a
parameter, filled by `va_copy` or assignment, or whose address is taken leaves
the output nondeterministic
([#10983](https://github.com/esbmc/esbmc/pull/10983)). When ESBMC cannot bound
what a `sprintf`, `snprintf`, `vsprintf` or `vsnprintf` call stores, for
example because the format is not a string literal, every byte of the
destination object becomes nondeterministic; other objects keep their values
([#11701](https://github.com/esbmc/esbmc/pull/11701)).

By default ESBMC checks that a non-literal format string and each `%s`
argument without a precision or length modifier can be read, so `printf(p)`
after `free(p)` or a `%s` of an expired stack buffer is reported as a
dereference failure. `--printf-check` adds stricter checks: every pointer
argument is dereferenced, `%s` and `%p` must receive a pointer, the format may
not name more conversions than there are arguments, and a `%s` argument without
a precision or length modifier must hold a NUL within its object:

```c
#include <stdio.h>
int main(void)
{
  char tag[3] = {'a', 'b', 'c'};
  printf("%s\n", tag);
  return 0;
}
```

```sh
esbmc tag.c                  # VERIFICATION SUCCESSFUL
esbmc tag.c --printf-check   # VERIFICATION FAILED
                             # printf %s argument is not NUL-terminated within its object
```

The NUL check applies when the argument points at a constant offset into one
byte array with at most 1024 bytes from there to its end. The default `%s`
check and the `--printf-check` checks also cover the arguments that `vprintf`,
`vfprintf`, `vsprintf`, `vsnprintf` and `vasprintf` receive through a
`va_list`, under the same conditions as for `vsprintf` above; any other
`va_list` is skipped
([#10983](https://github.com/esbmc/esbmc/pull/10983)).

`setjmp` and `longjmp` transfer control: `setjmp` returns 0 when called
directly, and a later `longjmp(env, v)` resumes after the matching `setjmp`,
which then returns `v` (or 1 if `v` is 0), returning through the frames in
between; code after the `longjmp` is unreachable
([#8312](https://github.com/esbmc/esbmc/pull/8312)). `sigsetjmp`,
`siglongjmp`, `_setjmp` and `_longjmp` are lowered the same way, as is a
`longjmp` called through a function pointer, and the lowering also runs under
`--enable-unreachability-intrinsic`. A `longjmp` to a `jmp_buf` whose `setjmp`
is no longer active, because its frame has returned or it was never set, fails
with `longjmp to a jmp_buf whose setjmp is not active`. A `jmp_buf` set by
another thread is not covered by this check.

A call to a function with no body returns a nondeterministic value and the path
goes on. If the function is declared `_Noreturn`, `__attribute__((noreturn))`
or `[[noreturn]]`, the path ends at the call instead, since the function does
not return to its caller. `longjmp`, `pthread_exit` and `thrd_exit` are the
exceptions: control goes on at `setjmp` or in the other threads.

When `main` returns or the program calls `exit`, the handlers registered with
`atexit` run, and in C++ the destructors of objects with static storage
duration run after them, skipping namespace `std` (order as in
[C++ Support](/docs/c-cpp/supported-features#constructors-and-destructors)).
An assertion in either is therefore checked, and a global that frees memory in
its destructor is not reported as a leak
([#8339](https://github.com/esbmc/esbmc/pull/8339)).

{{< cards >}}
  {{< card link="/docs/c-cpp/supported-features" title="C++ Support" subtitle="Which C++ language and STL features ESBMC supports." >}}
  {{< card link="/docs/c-cpp/limitations" title="C++ Limitations" subtitle="What ESBMC's C++ frontend does not yet handle, and the workarounds." >}}
  {{< card link="/docs/c-cpp/esbmc-cpp-workflow-and-resources" title="C++ Workflow and Resources" subtitle="Maintainer workflow and benchmark tracking for the C++ frontend." >}}
  {{< card link="/docs/c-cpp/ctest-gen" title="CTest Test Generation" subtitle="Materialise reached witnesses as runnable CTest cases." >}}
  {{< card link="/docs/c-cpp/html-reports" title="HTML Report Generation" subtitle="Generate browsable HTML reports of verification results." >}}
  {{< card link="/docs/c-cpp/reducing-c-programs" title="Reducing C Programs" subtitle="Shrink a failing C program to a minimal reproducer." >}}
{{< /cards >}}
