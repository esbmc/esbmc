---
title: Modeling with Non-determinism
weight: 10
---

ESBMC extends C with several modeling primitives for introducing
non-determinism and constraining the explored state space.

## Modeling primitives

`__ESBMC_assert(cond, msg)` reports a property violation when `cond` is false:

```c
void __ESBMC_assert(_Bool cond, const char *msg);

__ESBMC_assert(x > 0, "x must be positive");
```

`nondet_X()` returns a non-deterministic, side-effect-free value of type `X`.
ESBMC forward-declares a convenience set where `X` is one of `bool`, `char`,
`schar`, `uchar`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`,
`longlong`, `ulonglong`, `float`, `double`, conceptually defined as:

```c
X nondet_X() { X val; return val; }
```

The same functions are also available under the SV-COMP `__VERIFIER_nondet_X`
spelling. More generally, **any function whose body is unavailable returns a
fresh non-deterministic value of its return type**, so an external function that
is declared but not defined behaves like a `nondet_` call. Such a call writes no
memory, unless `--havoc-undefined-functions` is given: then each object its
non-const pointer arguments may point to also gets a non-deterministic value,
and so does each non-const C or C++ global with external linkage and what a
pointer global points to. Not modelled: a write through a pointer held in a
struct, an array or another pointer, and one through a pointer that an earlier
call kept.
A call to a function with no body that is declared `_Noreturn`,
`__attribute__((noreturn))` or `[[noreturn]]` ends the path instead
([#12247](https://github.com/esbmc/esbmc/pull/12247)); see
[C and C++](/docs/c-cpp) for the exceptions. A call through a function pointer
that matches no function in the program is skipped, and its result is non-deterministic in the same way, unless
`--closed-world-fnptr` makes such a call unreachable.

`__ESBMC_assume(e)` ignores the current execution when `e` is false, and is a
no-op otherwise (also available as `__VERIFIER_assume`):

```c
void __ESBMC_assume(_Bool e);
```

`__ESBMC_atomic_begin()` / `__ESBMC_atomic_end()` model the atomic execution of
a sequence of statements in a multi-threaded environment:

```c
__ESBMC_atomic_begin();
// shared memory
__ESBMC_atomic_end();
```

`__ESBMC_init_object(void *p)` gives the object `p` points to a
non-deterministic value:

```c
my_complex_type T = {0, 0, 0};
__ESBMC_init_object(&T);  // T's members may now hold any value
```

## Example

The following program uses non-determinism to search for a Pythagorean triple:

```c
int main() {
  int x = nondet_int(), y = nondet_int(), z = nondet_int();
  __ESBMC_assume(x > 0 && y > 0 && z > 0);
  __ESBMC_assume(x < 16384 && y < 16384 && z < 16384);
  assert(x*x + y*y != z*z);
  return 0;
}
```

Invoke ESBMC with `esbmc file.c`, and it produces a counterexample (the values
depend on the solver; this run used Bitwuzla, the default):

```
[Counterexample]


State 1 file file.c line 2 column 3 function main thread 0
----------------------------------------------------
  x = 8192 (00000000 00000000 00100000 00000000)

State 2 file file.c line 2 column 3 function main thread 0
----------------------------------------------------
  y = 6144 (00000000 00000000 00011000 00000000)

State 3 file file.c line 2 column 3 function main thread 0
----------------------------------------------------
  z = 10240 (00000000 00000000 00101000 00000000)

State 6 file file.c line 5 column 3 function main thread 0
----------------------------------------------------
Violated property:
  file file.c line 5 column 3 function main
  assertion x * x + y * y != z * z
  x * x + y * y != z * z

...

VERIFICATION FAILED
```
