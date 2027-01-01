---
title: Usage
weight: 2
---

## Prerequisites

ESBMC-Python requires Python 3.10 or later. ESBMC runs the interpreter to parse
the program: it uses the first of `python3` and `python` on `PATH`, or the one
given with `--python <path>`, and stops with an error if that interpreter is
Python 2. `ast2json` is bundled with ESBMC (vendored in the source tree since
[#3790](https://github.com/esbmc/esbmc/pull/3790)), so verification needs no
extra packages. `--python-typecheck` additionally needs `mypy`.

## Basic Invocation

Pass a `.py` file directly to `esbmc`:

```bash
esbmc main.py
```

ESBMC will parse the file, convert it to a GOTO program, and run bounded model
checking. By default no unwind bound is set: each loop is unrolled until it
exits, which never ends for a loop whose iteration count is unbounded. Use
`--unwind N` to unroll each loop at most `N` times:

```bash
esbmc main.py --unwind 10
```

With a bound, ESBMC adds an unwinding assertion that fails if a loop can run
more than `N` iterations, so `VERIFICATION SUCCESSFUL` still covers every
execution. `--no-unwinding-assertions` drops that check, and the result then
covers only executions within the bound.

## Useful Flags

| Flag | Description |
|---|---|
| `--unwind N` | Set the global loop unwind bound to N iterations |
| `--incremental-bmc` | Increase the unwind bound incrementally until a bug is found or the bound is reached |
| `--multi-property` | Continue verification after the first failure, reporting all violated properties |
| `--k-induction` | Prove the properties for any number of loop iterations rather than up to a bound (see [Proving properties with k-induction](#proving-properties-with-k-induction)) |
| `--enforce-contract NAME` | Check that function `NAME` satisfies its `__ESBMC_requires` / `__ESBMC_ensures` / `__ESBMC_assigns` clauses (see [Function Contracts](/docs/python/supported-features#function-contracts)) |
| `--replace-call-with-contract NAME` | Replace each call to `NAME` with its contract: check `requires` at the call, then assume `ensures` |
| `--strict-types` | Enable strict type checking for function arguments at verification time |
| `--python-typecheck` | Type-check the input with `mypy --strict` and print the report. The check is opt-in: it used to run on every verification whether or not it was wanted |
| `--python-no-fold` | Disable NumPy constant folding in the Python frontend, forcing SMT encoding (useful for differential testing of the folding paths) |
| `--python-all-model-functions` | Convert every function of an imported operational model (`numpy`, `math`, ...). By default a model's top-level functions that the program cannot reach are not converted ([#11228](https://github.com/esbmc/esbmc/pull/11228)) |
| `--python-ignore-assertions` | Treat the program's own `assert` statements as assumptions, while keeping the exception checks of the frontend and the operational models. `--no-assertions` drops both |
| `--python-check-exceptions T1,T2,...` | Report only an uncaught exception whose type is one of the listed types or a subclass of one, as `except` would match it. Any other uncaught exception ends its path unreported, and the program's `assert` statements become assumptions unless `AssertionError` is covered |
| `--python-math-ulps N` | How many ulps the result of a `math` or NumPy transcendental function (`exp`, `log`, `sin`, …) of a run-time argument may lie from the C library's value (default 8). `0` assumes a correctly rounded C library (see [Supported Features — Math](/docs/python/supported-features#math-module-math)) |
| `--branch-coverage` | Instrument branch-coverage properties (useful with `--generate-pytest-testcase`) |
| `--k-path-coverage[=N]` | Instrument k-path coverage with prefix length `N` (see [Coverage](/docs/coverage#k-path-coverage)). Use with `--generate-pytest-testcase` for higher-coverage test discovery. |
| `--k-path-witness-depth=D` | Cap post-simplification guard depth for k-path witnesses (default 8). |
| `--k-path-max-goals=M` | Per-function goal cap for k-path coverage (default 10000). |
| `--check-false-alarms` | Run the program in Python on the inputs of the counterexample, and report `VERIFICATION FAILED` only if the violation happens there too (see [Checking for false alarms](#checking-for-false-alarms)) |
| `--generate-pytest-testcase` | Generate pytest test cases from counterexamples (see [Pytest Test Generation](/docs/python/pytest-testgen)) |
| `--python <path>` | Python interpreter binary to use (searched in `$PATH`; by default the first of `python3` and `python` found there). It must be Python 3 — ESBMC errors out on a Python 2 interpreter. |
| `--no-python-typed-lists` | Keep every list in one untyped cell per element. By default (`--python-typed-lists`), a list whose every element is an `int` is stored in an `int64` array ([#10611](https://github.com/esbmc/esbmc/pull/10611)) |
| `--function <name>` | Verify a single function instead of the entire file. Module-level and function-local imports are processed, so calls through imported modules resolve as they do at module scope. An unannotated function it calls takes its parameter types from the calls, with one copy per combination of argument types ([#12490](https://github.com/esbmc/esbmc/pull/12490), [#12566](https://github.com/esbmc/esbmc/pull/12566)) |
| `--ir`, `--ir-ieee` | Encode `int` as an unbounded integer instead of a 64-bit bit-vector, and `float` as a real (see [Integer and float semantics](#integer-and-float-semantics)) |
| `--nondet-str-length N` | Maximum length of a nondeterministic string (default 16) |
| `--nondet-collection-size N` | Size bound of a `nondet_list()` / `nondet_dict()` call that gives none (default 8; see below) |
| `--python-list-compare-depth N` | Maximum nesting depth for comparing lists (default 4) |
| `--override-return-annotation` | Use the inferred return type of a function instead of its annotation |

## Writing Verification Harnesses

Use `__ESBMC_assume` to constrain inputs and `assert` to express properties:

```python
def divide(a: int, b: int) -> int:
    return a // b

b: int = __VERIFIER_nondet_int()
__ESBMC_assume(b != 0)
assert divide(10, b) >= 0
```

`nondet_int()` and `__VERIFIER_nondet_int()` model Python's unbounded `int` as a 64-bit value and leave out `-2**63`, so they return a value in `[-(2**63 - 1), 2**63 - 1]` and `abs()` of one is always representable. A property that fails only outside that range is reported `VERIFICATION SUCCESSFUL`. Under `--ir` and `--ir-ieee` the value is an unbounded integer, so `-2**63` and values beyond the 64-bit range are included ([#9923](https://github.com/esbmc/esbmc/pull/9923)).

`nondet_bool()` is `True` or `False`. In the default mode `nondet_float()` is any IEEE 754 double, NaN and the infinities included, so `x == x` can fail. `nondet_str()` returns a string of 0 to `--nondet-str-length` characters (default 16), each of them printable ASCII (`0x20` to `0x7E`) or ASCII whitespace (`0x09` to `0x0D`) ([#12327](https://github.com/esbmc/esbmc/pull/12327)). A property that fails only on a longer string or on other characters, such as non-ASCII text, is therefore reported `VERIFICATION SUCCESSFUL`.

`nondet_list()` and `nondet_dict()` return a collection of 0 to 8 elements. `--nondet-collection-size N` changes that bound for every call that does not give its own size (`nondet_list(5)` or `max_size=5`), in imported modules too, so the bound can stay out of the program under test; a negative `N` is an error. A list's first 8 elements come from a fully unrolled loop and the rest from an ordinary loop, so a list of more than 8 elements needs an `--unwind` bound that covers the `N - 8` further iterations, and that loop counts toward k under `--k-induction`. A dict is always built in an ordinary loop, so `nondet_dict()` needs an `--unwind` bound whatever its size. A dict with `str` keys holds at most 8 entries, and ESBMC warns when `N` is larger.

Use `__ESBMC_cover()` with `--multi-property` to check reachability of specific program points:

```python
x: int = __VERIFIER_nondet_int()
if x > 0:
    __ESBMC_cover(x > 100)   # Is this branch reachable?
```

## Integer and float semantics

Python's `int` is unbounded and its `float` is an IEEE 754 double. ESBMC
encodes them in one of three ways:

| Mode | `int` | `float` |
|---|---|---|
| default | 64-bit two's-complement bit-vector. Arithmetic that leaves the 64-bit range wraps without any report | IEEE 754 double, bit-precise, with NaN, infinities and signed zeros |
| `--ir` | Unbounded integer | Real number. Arithmetic is exact: no rounding, no NaN, no infinity. A result beyond the largest finite double is clamped to it, and a nonzero result no larger than half the smallest subnormal becomes 0 |
| `--ir-ieee` | Unbounded integer | Real number, with constraints that enclose the IEEE 754 rounding error of each operation and track NaN and infinities |

`--ir` and `--ir-ieee` need a solver with integer and real arithmetic. They
use Z3 when no solver is named, and stop with an error if `--bitwuzla` or
`--boolector` is given. Under either option the operational models are
converted from source rather than loaded precompiled (see
[Overview](/docs/python/overview#operational-models)).

**Integer literals.** In the default mode, an integer literal of `2**63` or
more, or a constant expression that folds past that range such as `3**40`, stops
conversion with `ERROR: Python int overflow: ... does not fit in 64-bit int`
([#4642](https://github.com/esbmc/esbmc/issues/4642) tracks arbitrary-precision
ints). Under `--ir` and `--ir-ieee` both are accepted up to 512 bits, so
`x = 18446744073709551616` and `x: int = 2**64` verify as in CPython
([#12000](https://github.com/esbmc/esbmc/pull/12000)); a wider value, such as
`2**1000`, is refused with the same error. Such a value stays exact through
`&`, `|` and `^`, `str()`, and storage in a list or dict, and true division
(`10**20 / 10**19`) rounds it to a `float`
([#12050](https://github.com/esbmc/esbmc/pull/12050),
[#12126](https://github.com/esbmc/esbmc/pull/12126),
[#12424](https://github.com/esbmc/esbmc/pull/12424),
[#12934](https://github.com/esbmc/esbmc/pull/12934)).

`int()` of a text parses any length under `--ir` and `--ir-ieee`. In the default
mode a value outside the 64-bit range is reported as the violated property
`int() conversion overflow`. `--overflow-check` applies the 64-bit limits in
every mode.

**What each mode gets wrong.** Constant float expressions are folded with IEEE
754 double semantics in all three modes, so `0.1 + 0.2 == 0.30000000000000004`
holds everywhere. The modes differ on values known only at run time, such as
`nondet_int()` and `nondet_float()` inputs. These results were observed with
this release (default mode with Bitwuzla and Z3, the other modes with Z3):

| Property | CPython | default | `--ir` | `--ir-ieee` |
|---|---|---|---|---|
| `x = 2**62`; `x * 4 == 0` | fails | SUCCESSFUL (wraps) | FAILED | FAILED |
| `x > 0` assumed; `x + x > 0` | holds | FAILED (wraps) | SUCCESSFUL | SUCCESSFUL |
| `0.25 <= a <= 0.75`, `1e15 <= b <= 1e16` assumed; `(a + b) - b == a` | can fail | FAILED | SUCCESSFUL | FAILED |
| `a * 0.0 == 0.0` for any float `a` | can fail (`inf`, NaN) | FAILED | SUCCESSFUL | FAILED |
| `1.0 <= a, b <= 2.0` assumed; `d = a - b`; `d + b == a` | holds (exact subtraction) | SUCCESSFUL | FAILED | SUCCESSFUL |
| `0.1 <= a <= 0.1`, `0.2 <= b <= 0.2` assumed; `a + b == 0.30000000000000004` | holds | SUCCESSFUL | FAILED | FAILED |

In short:

- The default mode is exact for floats, but its integers are not Python's: a
  program whose integers leave the 64-bit range can get a spurious
  counterexample or a `VERIFICATION SUCCESSFUL` for a property that fails in
  CPython. `--overflow-check` reports each arithmetic overflow of the 64-bit
  range as a violated property (`arithmetic overflow on mul`), which shows
  where the 64-bit model departs from CPython; CPython itself raises no error
  there.
- `--ir` is exact for integers, but its floats ignore rounding, NaN and
  infinities, so it can prove float properties that fail in CPython and report
  counterexamples that CPython cannot produce.
- `--ir-ieee` is exact for integers and over-approximates float rounding, so
  float properties that depend on exact rounding can be reported `VERIFICATION
  FAILED` although they hold. Check such a counterexample against the default
  mode.

## Proving properties with k-induction

Bounded model checking only covers runs up to the unwind bound. `--k-induction`
proves a property for every number of loop iterations. It increases k from 1
and at each k checks a base case (no violation in the first k iterations), a
forward condition (no loop runs more than k times) and an inductive step (k
iterations that satisfy the property are always followed by one more that does),
stopping at the first that settles the property
([k-induction](/docs/theory/verification-algorithms#k-induction)). `--max-k-step
N` caps k (default 50), and `--unlimited-k-steps` removes the cap.

```python
def main() -> None:
    n: int = nondet_int()
    i: int = 0
    x: int = 0
    while i < n:
        assert x % 2 == 0
        x = x + 2
        if x > 100:
            x = 0
        i = i + 1
    assert x % 2 == 0


main()
```

`esbmc main.py --k-induction` reports `Solution found by the inductive step (k =
2)` and `VERIFICATION SUCCESSFUL`, which holds for every `n`. A violation is found
by the base case and reported with a counterexample, as under plain BMC.
`VERIFICATION UNKNOWN` means no k up to the cap settled the property; it does
not mean the property fails.

- The inductive step starts the loop from an arbitrary state, so an assertion
  placed only after the loop is rarely proved. Without the `assert` inside the
  loop above, the result is `VERIFICATION UNKNOWN`. State the invariant inside
  the loop body.
- A loop whose condition contains a call, such as `while nondet_bool():` or
  `while more(i, n):`, is converted to a loop that evaluates the call before
  each test of the condition, which the inductive step can prove
  ([#11862](https://github.com/esbmc/esbmc/pull/11862)). The loop above written
  as `while nondet_bool():` is also proved at k = 2.

---

## Checking for false alarms

ESBMC checks a model of the program, and the model can differ from Python: an
`int` wraps around at 64 bits, for example. `--check-false-alarms` runs the
program in Python on the inputs of the counterexample before ESBMC reports it:

```python
# discount.py
def discount(price: int, percent: int) -> int:
    return price - price * percent // 100

price: int = nondet_int()
percent: int = nondet_int()
__ESBMC_assume(price > 0 and price <= 1000)
__ESBMC_assume(percent >= 0 and percent <= 150)
assert discount(price, percent) >= 0
```

```bash
esbmc discount.py --check-false-alarms
```

```
The violation happens in Python with price = 11, percent = 130: AssertionError (line 9)

VERIFICATION FAILED
```

The verdict is `VERIFICATION FAILED` only if the program ends with the
exception that the violated property stands for: `AssertionError` for an
`assert`, `ZeroDivisionError` for a division by zero, or the uncaught exception
ESBMC names. Otherwise it is `VERIFICATION UNKNOWN`, with the reason, and never
`VERIFICATION SUCCESSFUL`. For `x = nondet_int()` and `assert x * x >= 0`:

```
The violation does not happen in Python with x = -4611686018427387905: the program ends normally

VERIFICATION UNKNOWN
```

{{< callout type="warning" >}}
This option executes the program, with your permissions. It is not a sandbox:
use one for code you do not trust.
{{< /callout >}}

The replay runs in a temporary directory with a small set of environment
variables, for at most 20 seconds and, where the system can limit it, 2 GB of
memory. It uses the interpreter that parses the program (see `--python`).
`nondet_int()`, `nondet_bool()`, `nondet_float()`, `nondet_str()`,
`nondet_list()`, `nondet_dict()` and the assume intrinsics return the values of
the counterexample. An input it leaves open is 0, `False` or empty; ESBMC does
not record every `nondet_bool()`, so up to five of them are tried with both
values.

- A confirmed violation happens in Python. A replay cannot tell whether the
  asserted property, a reference implementation in the program or the assumed
  inputs are right.
- A real bug is reported as unknown when it cannot be replayed: the program uses
  another intrinsic, takes its inputs from `random` or from a module of its own,
  reads a file by a relative path, depends on the order of its threads or runs
  for too long.
- The search stops at the first violation, so a false alarm can hide a real bug.
  Here ESBMC reports the `assert` in `f`, whose exception the program catches.
  The verdict is unknown, although `x = 7` fails the last line:

  ```python
  def f(x: int) -> int:
      assert x != 5
      return x

  x: int = nondet_int()
  try:
      f(x)
  except AssertionError:
      pass
  assert x != 7
  ```

- With `--z3`, the value recorded for `nondet_str()` is empty, so a real bug that
  needs another string is reported as unknown. The default solver, Bitwuzla,
  records the string.
- An unconfirmed violation is left out of the files written by
  `--witness-output`, `--sarif-output`, `--generate-html-report` and
  `--generate-json-report`. The counterexample is still printed.
- The option cannot be combined with `--function`, `--multi-property` or the
  options that turn it on, such as `--all-witnesses` and `--parallel-solving`,
  with the coverage options, `--k-induction-parallel`, `--termination`,
  `--incremental-context-bound` or the transition-system strategies.

## Examples

### Example 1: Division by Zero

The following Python program fails for one of the 20 input combinations that `random.randint` can return, so a test run seldom reaches it. ESBMC explores every combination and reveals the division by zero.

```python
import random as rand

def div1(cond: int, x: int) -> int:
    if (not cond):
        return 42 // x
    else:
       return x // 10

cond: int = rand.randint(0, 1)
x: int = rand.randint(0, 9)

assert div1(cond, x) != 1
```

```bash
esbmc main.py
```

```
[Counterexample]


State 5 file main.py line 5 column 15 function div1 thread 0
----------------------------------------------------
Violated property:
  file main.py line 5 column 15 function div1
  uncaught exception: ZeroDivisionError
  !(c:@__ESBMC_exc_thrown && c:@__ESBMC_exc_typeid == 30)

VERIFICATION FAILED
```

The only failing path takes `cond == 0` and `x == 0`. Those values give a concrete failing test:

```python
def div1(cond: int, x: int) -> int:
    if not cond:
        return 42 // x
    else:
        return x // 10

print(div1(0, 0))      # ZeroDivisionError
```

---

### Example 2: Lambda Expression Verification

```python
def test_lambda_expressions():
    add_ten = lambda x: x + 10
    result1: int = add_ten(5)
    assert result1 == 15

    calculate_volume = lambda length, width, height: length * width * height
    volume: float = calculate_volume(2.0, 3.0, 4.0)
    assert volume == 24.0

    absolute_diff = lambda a, b: a - b if a > b else b - a
    diff1: int = absolute_diff(10, 3)
    diff2: int = absolute_diff(3, 10)
    assert diff1 == 7
    assert diff2 == 7

    is_in_range: bool = lambda x, lower, upper: lower <= x <= upper
    assert is_in_range(5, 1, 10) == True
    assert is_in_range(15, 1, 10) == False

test_lambda_expressions()
```

```bash
esbmc main.py
```

```
VERIFICATION SUCCESSFUL
```

---

### Example 3: Exception Handling

ESBMC can verify that exception-handling paths behave correctly.

```python
def safe_divide(a: int, b: int) -> int:
    try:
        result = a // b
        return result
    except ZeroDivisionError as e:
        return -1

def test_exception_handling() -> None:
    assert safe_divide(10, 2) == 5
    assert safe_divide(10, 0) == -1
    assert safe_divide(8, 0) == 0   # Bug: should be -1

test_exception_handling()
```

```bash
esbmc main.py --multi-property
```

```
Violated property:
  file main.py line 11 column 4 function test_exception_handling
  assertion return_value$_safe_divide$3 == 0
  return_value$_safe_divide$3 == 0

VERIFICATION FAILED
```

Without `--multi-property`, a run stops at the first exception that can escape,
so other exception types are left `NOT CHECKED`. `--python-check-exceptions`
asks about one family at a time
([#8522](https://github.com/esbmc/esbmc/pull/8522)):

```python
def f(xs: list[int], i: int, d: int) -> int:
    assert i >= 0
    return xs[i] // d

def main() -> None:
    i: int = nondet_int()
    d: int = nondet_int()
    __ESBMC_assume(i >= -1 and i <= 3)
    f([1, 2, 3], i, d)

main()
```

```bash
esbmc main.py --python-check-exceptions ZeroDivisionError
```

```
Violated property:
  file main.py line 3 column 11 function f
  uncaught exception: ZeroDivisionError
```

With `--python-check-exceptions LookupError` the same run reports the
`IndexError`, a subclass. The `assert` on line 2 is reported only when
`AssertionError` is in the list; `--python-ignore-assertions` turns it into an
assumption while every exception type stays checked
([#8287](https://github.com/esbmc/esbmc/pull/8287)).

---

### Example 4: List Bounds Checking

```python
def access_list_element(index: int) -> int:
    my_list = [10, 20, 30, 40, 50]
    return my_list[index]

def test_bounds() -> None:
    assert access_list_element(2) == 30
    result = access_list_element(10)  # Out-of-bounds access
    assert result == 0

test_bounds()
```

```bash
esbmc main.py --multi-property
```

```
Violated property:
  file main.py line 3 column 11 function access_list_element
  uncaught exception: IndexError
  !(c:@__ESBMC_exc_thrown && c:@__ESBMC_exc_typeid == 28)

VERIFICATION FAILED
```

---

### Example 5: New Built-ins (`pow`, `zip`, `reversed`, `filter`, `callable`, `issubclass`)

The following snippet exercises builtins added in [#4711](https://github.com/esbmc/esbmc/pull/4711). Three-argument `pow` performs exact `BigInt` modular exponentiation for constant integer operands; `zip`, `reversed`, and `filter` are lowered to index-based loops in `for` form; `callable` and `issubclass` resolve at compile time.

```python
# Modular exponentiation: exact BigInt for constant integer args
assert pow(2, 10, 1000) == 24
assert pow(7, 30, 13) == 12

# zip / reversed / filter in for-loops
a = [1, 2, 3]
b = [10, 20, 30]
total = 0
for x, y in zip(a, b):
    total += x * y
assert total == 1 * 10 + 2 * 20 + 3 * 30

seen = []
for x in reversed([1, 2, 3]):
    seen.append(x)
assert seen == [3, 2, 1]

def is_even(n: int) -> bool:
    return n % 2 == 0

evens = []
for x in filter(is_even, [1, 2, 3, 4]):
    evens.append(x)
assert evens == [2, 4]

# callable / issubclass
class Animal: pass
class Dog(Animal): pass
assert issubclass(Dog, Animal)
assert callable(is_even)
```

```bash
esbmc main.py
```

```
VERIFICATION SUCCESSFUL
```

---

### Example 6: Missing Return Statement Detection

```python
def calculate_grade(score: int) -> str:
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    # Missing return for score < 60!

def safe_divide(a: int, b: int) -> int:
    if b == 0:
        return 0
    else:
        return a // b

score = 50
result = calculate_grade(score)
```

```bash
esbmc main.py --multi-property
```

```
Violated property:
  Missing return statement detected in function 'calculate_grade'

VERIFICATION FAILED
```

> **Note**: Missing return detection only applies to functions with explicit non-void return type annotations. Constructors (`__init__`) are automatically excluded.
