---
title: "Integer vs. Bit-Vector Encoding"
---

ESBMC encodes arithmetic as bit-precise bit-vectors by default. The `--ir`
option switches to an integer/real (`Int`/`Real` sort) encoding instead. The
integer encoding has no width, which can make solving cheaper, but only the
bit-vector encoding captures fixed-width overflow, so a `VERIFICATION
SUCCESSFUL` under `--ir` is not a proof for the C program. What each encoding
models is described under
[Integer and real encodings](/docs/theory/smt-formula-generation#ir). The
examples below show both sides of that tradeoff and a manual workflow for
combining them.

## Example 1: Checking the Pythagorean Theorem

Consider the following C program that resembles the Pythagorean theorem in
mathematics:

```C
#include <assert.h>

int main() {
  _BitInt(128) a = nondet_int();
  _BitInt(128) b = nondet_int();
  _BitInt(128) c = nondet_int();

  __ESBMC_assume(a > 0 && b > 0 && c > 0);

  assert((a * a) + (b * b) == (c * c));
}
```

This program checks whether the values of `a`, `b`, and `c` satisfy the
equation `a^2 + b^2 = c^2`. Under `--ir` (which selects Z3), the solver returns
small integers as a counterexample:

```
[Counterexample]


State 1 file example1.c line 4 column 3 function main thread 0
----------------------------------------------------
  a = 2

State 2 file example1.c line 5 column 3 function main thread 0
----------------------------------------------------
  b = 1

State 3 file example1.c line 6 column 3 function main thread 0
----------------------------------------------------
  c = 3

State 5 file example1.c line 10 column 3 function main thread 0
----------------------------------------------------
Violated property:
  file example1.c line 10 column 3 function main
  assertion (a * a) + (b * b) == (c * c)
...

VERIFICATION FAILED
```

The default bit-vector encoding also refutes the assertion in under a second
here, with Bitwuzla (`a = b = c = 2147483647`) and with Z3 (`a = 1518046455`,
`b = 1922864607`, `c = 527422178`): the operands are 128-bit values, the widest `_BitInt` the C
frontend accepts in this build (wider ones are rejected with `signed _BitInt of
bit sizes greater than 128 not supported`).

## Key takeaways

- Both encodings refute this assertion; the integer encoding's counterexample
  uses small values that are easy to read and to turn into a test case.
- The cost of bit-vector arithmetic depends on the operand width, while the
  integer encoding has none; which encoding is faster depends on the program
  and the solver.

## Example 2: Handling Overflow in Integer Addition

However, let's now consider that we have this C program:

```C
#include <assert.h>

int main() {
  int a = nondet_int();
  int b = nondet_int();

  __ESBMC_assume(a > 0 && b > 0);

  assert((a + b) > 0);
}
```

The bit-vector encoding (Bitwuzla here) produces this counterexample, in which
`a + b` overflows:

```
[Counterexample]


State 1 file example2.c line 4 column 3 function main thread 0
----------------------------------------------------
  a = 2147483647 (01111111 11111111 11111111 11111111)

State 2 file example2.c line 5 column 3 function main thread 0
----------------------------------------------------
  b = 2147483647 (01111111 11111111 11111111 11111111)

State 4 file example2.c line 9 column 3 function main thread 0
----------------------------------------------------
Violated property:
  file example2.c line 9 column 3 function main
  assertion (a + b) > 0
...

VERIFICATION FAILED
```

The integer encoding reports `VERIFICATION SUCCESSFUL` for the same program,
because `a + b` cannot overflow an unbounded integer. That verdict is wrong for
C. Under `--ir`, `--overflow-check` adds the overflow claims back and reports
`arithmetic overflow on add` with `a = 2147483647`, `b = 1`. The same check can
also be written as an explicit assertion:

```C
#include <assert.h>
#include <limits.h>  // For INT_MAX and INT_MIN

int main() {
  int a = nondet_int();
  int b = nondet_int();

  __ESBMC_assume(a > 0 && b > 0);

  // Check for overflow before asserting the sum is positive
  assert(a <= INT_MAX - b);  // This checks for potential overflow in a + b
  assert((a + b) > 0);  // Check if the sum is greater than 0

  return 0;
}
```

With the added overflow check, the integer encoding now produces a
counterexample indicating an overflow:

```
[Counterexample]


State 1 file example3.c line 5 column 3 function main thread 0
----------------------------------------------------
  a = 2147483647

State 2 file example3.c line 6 column 3 function main thread 0
----------------------------------------------------
  b = 1

State 4 file example3.c line 11 column 3 function main thread 0
----------------------------------------------------
Violated property:
  file example3.c line 11 column 3 function main
  assertion a <= INT_MAX - b
...

VERIFICATION FAILED
```

We can write an executable test case to confirm this assertion violation:

```
#include <assert.h>
#include <limits.h>  // For INT_MAX and INT_MIN

int main() {
  // Set a and b to values that trigger the assertion failure
  int a = 2147483647;  // INT_MAX, the maximum value for a 32-bit integer
  int b = 1;           // Small positive integer

  // Check for overflow before asserting the sum is positive
  // This assertion will fail since a = INT_MAX and b = 1
  assert(a <= INT_MAX - b);  // Check for potential overflow in a + b

  // This second assertion will not be reached due to the failure above
  assert((a + b) > 0);  // Check if the sum is greater than 0

  return 0;
}
```

```
$ clang example3-test.c -o example3-test
$ ./example3-test
example3-test: example3-test.c:11: int main(): Assertion `a <= INT_MAX - b' failed.
Aborted (core dumped)
```

## Key observations

- Bit-vector encoding detects the overflow directly.
- The integer encoding misses it unless overflow is checked, by
  `--overflow-check` or by explicit assertions; it does not model unsigned
  wrap-around at all.

## A Manual Refinement Workflow

ESBMC does not perform predicate-abstraction CEGAR internally; integer encoding
(`--ir`) and bit-vector encoding are simply two solver back-ends you select. The
pseudocode below sketches a *manual* loop that combines them: add overflow
checks, verify under integer encoding, validate each counterexample against a
compiled test case, and discard spurious ones with an `assume` before
re-running.

```
Function VerifyProgram(c_program):
    # Step 1: Add assertions to check for arithmetic overflow
    program_with_overflow_checks = AddOverflowAssertions(c_program)

    # Step 2: Invoke ESBMC with the options --z3, --ir, --fixedbv
    esbmc_output = RunESBMC(program_with_overflow_checks, "--z3 --ir --fixedbv")

    # Step 3: Check if verification failed
    if VerificationFailed(esbmc_output):
        # Step 4: Extract counterexample from ESBMC output
        counterexample = ExtractCounterexample(esbmc_output)

        # Step 5: Create an executable test case from the counterexample
        test_case = CreateTestCase(counterexample)

        # Step 6: Compile and run the test case
        result = RunTestCase(test_case)

        # Step 7: Check if the assertion is violated
        if AssertionViolated(result):
            # Verification is complete (counterexample is valid)
            Print("Verification complete. Assertion violated.")
        else:
            # Step 8: Add an assume statement to the original program to remove a spurious counterexample
            updated_program = AddAssumeStatement(c_program, counterexample)

            # Go back to Step 2 with the updated program
            VerifyProgram(updated_program)  # Re-run ESBMC with the updated program
    else:
        # Step 9: If verification succeeded, print success message
        Print("Verification succeeded.")
```
