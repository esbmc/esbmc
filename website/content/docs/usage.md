---
title: Usage
weight: 2
---

This page shows how to run ESBMC and what its options do. The first three
sections are worked examples: a floating-point loop proved by k-induction, a
pointer-safety check and a concurrent program. Each section after them covers
one feature or group of options.

## Floating-point arithmetic and k-induction

```c
#include <assert.h>	
#include <math.h>
unsigned char nondet_uchar();
double nondet_double();
int main() {
unsigned char N = nondet_uchar();
double x = nondet_double();

if(x <= 0 || isnan(x))
  return 0;

unsigned short i = 0;

__VERIFIER_assume(x < 5);

double x_0 = x;  // Store initial value

__VERIFIER_assume(N >= 0 && N < 2);

// Loop invariant: 0 ≤ i ≤ N and x = x_0 * 2^i and x > 0
while(i < N) {
  __VERIFIER_assume(x > 0);
  __VERIFIER_assume(x == x_0 * pow(2, i));
  __VERIFIER_assume(0 <= i && i <= N);

  x = (2 * x);
  ++i;
}

assert(x > 0);
  return 0;
}
```

`esbmc file.c --k-induction` checks this program with the k-induction proof
rule. `float` and `double` are encoded with the SMT floating-point theory
(`--floatbv`, the default). With the default solver (Bitwuzla), the output ends
with:

```
Checking forward condition, k = 2
Starting Bounded Model Checking
Unwinding loop 25 iteration 1   file file.c line 21 column 1 function main
...
Not unwinding loop 25 iteration 2   file file.c line 21 column 1 function main
...
** Results:
...
file.c, function main
  PASSED       [main.assertion.1]              line  21  unwinding assertion loop 25
  PASSED       [main.assertion.2]              line  30  assertion x > 0

** 0 of 5 properties failed, 5 passed

VERIFICATION SUCCESSFUL

Solution found by the forward condition; all states are reachable (k = 2)
```

Because `N < 2`, the loop runs at most once. At k = 2 the forward condition
shows that no execution needs more iterations, so the result holds for every
execution, not only up to a bound. The other three properties are in the
`expm1` and `frexp` operational models that `pow` reaches.

## Pointer safety

```c
#include <stdlib.h>
int *a, *b;
int n;
#define BLOCK_SIZE 128
void foo () {
  int i;
  for (i = 0; i < n; i++)
    a[i] = -1;
  for (i = 0; i < BLOCK_SIZE - 1; i++)
    b[i] = -1;
}
int main () {
  n = BLOCK_SIZE;
  a = malloc (n * sizeof(*a));
  b = malloc (n * sizeof(*b));
  *b++ = 0;
  foo ();
  if (b[-1]) { free(a); free(b); }
  else { free(a); free(b); }
  return 0;
}
```

```sh
esbmc file.c --memory-leak-check
```

`--memory-leak-check` adds memory-leak checks to the default pointer and
bounds checks. The program has more than one defect, and ESBMC stops at the
first violation it finds. With the default solver (Bitwuzla), the
counterexample is:

```
[Counterexample]


State 1 file file.c line 14 column 3 function main thread 0
----------------------------------------------------
  a = (signed int *)(&dynamic_1_array[0])

State 2 file file.c line 15 column 3 function main thread 0
----------------------------------------------------
  b = (signed int *)(&dynamic_2_array[0])

State 3 file file.c line 16 column 4 function main thread 0
----------------------------------------------------
  b = &dynamic_2_array[0] + 1

State 1289 file file.c line 19 column 19 function main thread 0
----------------------------------------------------
Violated property:
  file file.c line 19 column 19 function main
  Operand of free must have zero pointer offset
  CWE: CWE-590, CWE-761
```

States 1 and 2 show the two allocations (`dynamic_1_array` and
`dynamic_2_array`). State 3 shows `b++`, which moves `b` one element past the
start of its block, and the last state shows the violation: `free(b)` receives
a pointer that does not point to the start of the block. The `CWE:` line gives
the matching [CWE identifiers](/docs/cwe-mapping).

Which violation is reported first depends on the solver. With `--z3`, ESBMC
instead reports `dereference failure: NULL pointer` at line 16: `malloc` may
return NULL, and `*b++ = 0` dereferences `b` without checking it.
`--force-malloc-success` assumes that allocations succeed. Add
`--multi-property` to get a verdict on every property in one run (see
[Multiple Property Verification](#multiple-property-verification)).

## Concurrent programs

```c
#include <assert.h>	
#include <pthread.h>
int n=0; //shared variable
pthread_mutex_t mutex;
void* P(void* arg) {
  int tmp, i=1;
  while (i<=10) {
    pthread_mutex_lock(&mutex);
    tmp = n;
    n = tmp + 1;
    pthread_mutex_unlock(&mutex);
    i++;
  }
  return NULL;
}
int main (void) {
  pthread_t id1, id2;
  pthread_mutex_init(&mutex, NULL);
  pthread_create(&id1, NULL, P, NULL);
  pthread_create(&id2, NULL, P, NULL);
  pthread_join(id1, NULL);
  pthread_join(id2, NULL);
  assert(n == 20);
}
```

Threads `id1` and `id2` both run `P`. They share `n`, which a mutex protects,
and `main` joins both before the assertion.

`esbmc file.c --context-bound 2` limits each thread to two context switches.
ESBMC explores the thread interleavings one at a time, printing an
`Unwinding loop` line per loop iteration and a `Thread interleavings N` line per
interleaving, and ends with (Bitwuzla):

```
...
file.c, function main
  PASSED       [main.assertion.1]  line  23  assertion n == 20
...
** 0 of 30 properties failed, 30 passed

VERIFICATION SUCCESSFUL
Schedule reduction: peak_threads 3, schedules_explored 2522, pruned_by_mpor 0, pruned_by_hash 0, pruned_by_sleep 0, pruned_by_cs_bound 502700
```

The loops have a constant bound of 10 and are fully unwound, but the result
covers only the schedules with at most two context switches per thread
(`pruned_by_cs_bound` counts what the bound pruned). Without
`--context-bound` (the default, `-1`, sets no bound) ESBMC explores every
schedule, at a higher cost. The other properties are ESBMC's checks inside its
pthread operational models.

ESBMC also offers a [partial-order encoding](#partial-order-encoding-options)
that encodes the threads as one formula with no context bound, instead of
enumerating interleavings.

`--sv-comp`, which the SV-COMP wrapper sets, chooses the configuration for
concurrent programs itself. After building the GOTO program, ESBMC checks
whether `main` can start a thread. If it can, and `--termination` is not set,
ESBMC prints `The program can start a thread: verifying its schedules`, drops
`--interval-analysis` and `--goto-unwind`, and replaces `--k-induction` with
`--incremental-bmc` (except when validating a correctness witness). It first
looks for a violation with the context bound raised from 1 to 3
(`--falsify-context-bound 3`, unless you give a value or `--multi-property`); a
violation found there is genuine. The run that follows sets no context bound of
its own, so its `VERIFICATION SUCCESSFUL` is not limited to schedules with few
context switches ([#10279](https://github.com/esbmc/esbmc/pull/10279)).
On a `no-data-race` task, unless it is validating a witness, the wrapper first
runs [`--static-race-check`](/docs/theory/concurrency#concurrency-properties)
with a 120-second limit and answers `TRUE` only on its `Static race check: no
data race` line; any other outcome goes on to the run above
([#11328](https://github.com/esbmc/esbmc/pull/11328)).
On an `unreach-call` task it runs
[`--static-reachability-check`](/docs/theory/interval-analysis#static-reachability)
first in the same way.

### Partial-order encoding options

`--partial-order` is a prototype that encodes a concurrent program as one
formula ordering its shared accesses, with no context bound; its scope and
checks are described under
[Concurrency](/docs/theory/concurrency). Three options refine it, and each one
stops with an error without `--partial-order` or with `--deadlock-check`. The
two that bound the turns also reject `--data-races-check` and
`--data-races-check-only`. As in every BMC run, a `VERIFICATION SUCCESSFUL`
verdict also holds only up to the unwinding bound.

- `--rounds K` checks only the executions in which the threads take turns in
  thread-number order, for at most `K` rounds
  ([#11441](https://github.com/esbmc/esbmc/pull/11441)). The formula is smaller
  than under plain `--partial-order`, but it is an under-approximation: a
  `VERIFICATION FAILED` verdict comes from a real execution, while
  `VERIFICATION SUCCESSFUL` covers only executions that fit in `K` rounds.
  `K` must be at least 1, and `--rounds` cannot be combined with
  `--infer-rounds`.
- `--infer-rounds` runs the same round model with a bound that every execution
  of the unwound program fits in, and prints it (`--infer-rounds: N rounds`),
  so its verdict matches plain `--partial-order`
  ([#11461](https://github.com/esbmc/esbmc/pull/11461)). The bound counts
  events rather than paths and can be large, so this mode may be slower than
  plain `--partial-order`.
- `--spin-loop-reduction` ends each iteration of a loop that writes no shared
  global and leaves the loop's locals unchanged with an assumption that the
  iteration does not happen; the next iteration would start from the same
  state. An iteration that leaves the loop is kept. A wait loop such as
  `while (ready == 0) seen = ready;` then needs no unwinding beyond its
  productive iterations, but a thread that would wait forever halts instead,
  so the reduction cannot show that a thread never gets past a wait
  ([#11451](https://github.com/esbmc/esbmc/pull/11451)). Loops with inner
  loops, writes through pointers or to locals whose address is taken, or calls
  other than to loop-free functions that write only their own locals, are left
  unchanged. ESBMC prints `--spin-loop-reduction replaced N loops`.

For example, two threads that each run `x = x + 1;` on a shared `x = 0`, joined
before `assert(x == 2)`, lose an update only when one thread runs between the
other's read and write:

```sh
esbmc file.c --partial-order               # VERIFICATION FAILED
esbmc file.c --partial-order --rounds 2    # VERIFICATION SUCCESSFUL
esbmc file.c --partial-order --rounds 3    # VERIFICATION FAILED
esbmc file.c --partial-order --infer-rounds  # 7 rounds; VERIFICATION FAILED
```

Without `--partial-order`, the same program gives `VERIFICATION SUCCESSFUL`:
the default interleaving runs `x = x + 1` as one step. `--atomicity-check`
reports the lost update there (`atomicity violation on assignment to c:@x`).

## Verifying Python Programs

ESBMC has a dedicated Python frontend. See the [Python](/docs/python) section for
how to verify Python programs, the supported features, and worked examples.

## Witness Generation

When ESBMC refutes a property, it can also write the counterexample as a
violation witness in the exchange formats of the software verification
competitions, so that other tools can validate or display it. In this program
`x` and `y` are 10-bit integers and the assertion `x == y` can fail:

```c
#include <assert.h>

int nondet_int(void);

int main() {
  _BitInt(10) x = nondet_int();
  _BitInt(10) y = nondet_int();
  assert(x == y);
  return 0;
}
```

`--witness-output-graphml main.graphml` writes the witness in GraphML
(`creationtime` will differ, and another solver may choose other values):

```sh
esbmc main.c --witness-output-graphml main.graphml
```

```xml
<?xml version="1.0" encoding="utf-8"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <key id="frontier" attr.name="isFrontierNode" attr.type="boolean" for="node">
    <default>false</default>
  </key>
  <key id="cwe" attr.name="cwe" attr.type="string" for="node"/>
  <key id="violation" attr.name="isViolationNode" attr.type="boolean" for="node">
    <default>false</default>
  </key>
  <key id="entry" attr.name="isEntryNode" attr.type="boolean" for="node">
    <default>false</default>
  </key>
  <key id="sink" attr.name="isSinkNode" attr.type="boolean" for="node">
    <default>false</default>
  </key>
  <key id="cyclehead" attr.name="cyclehead" attr.type="boolean" for="node">
    <default>false</default>
  </key>
  <key id="sourcecodelang" attr.name="sourcecodeLanguage" attr.type="string" for="graph"/>
  <key id="programfile" attr.name="programfile" attr.type="string" for="graph"/>
  <key id="programhash" attr.name="programhash" attr.type="string" for="graph"/>
  <key id="creationtime" attr.name="creationtime" attr.type="string" for="graph"/>
  <key id="specification" attr.name="specification" attr.type="string" for="graph"/>
  <key id="architecture" attr.name="architecture" attr.type="string" for="graph"/>
  <key id="producer" attr.name="producer" attr.type="string" for="graph"/>
  <key id="sourcecode" attr.name="sourcecode" attr.type="string" for="edge"/>
  <key id="originfile" attr.name="originFileName" attr.type="string" for="edge"/>
  <key id="startline" attr.name="startline" attr.type="int" for="edge"/>
  <key id="startoffset" attr.name="startoffset" attr.type="int" for="edge"/>
  <key id="control" attr.name="control" attr.type="string" for="edge"/>
  <key id="invariant" attr.name="invariant" attr.type="string" for="node"/>
  <key id="invariant.scope" attr.name="invariant.scope" attr.type="string" for="node"/>
  <key id="assumption" attr.name="assumption" attr.type="string" for="edge"/>
  <key id="assumption.scope" attr.name="assumption" attr.type="string" for="edge"/>
  <key id="assumption.resultfunction" attr.name="assumption.resultfunction" attr.type="string" for="edge"/>
  <key id="enterFunction" attr.name="enterFunction" attr.type="string" for="edge"/>
  <key id="returnFromFunction" attr.name="returnFromFunction" attr.type="string" for="edge"/>
  <key id="endline" attr.name="endline" attr.type="int" for="edge"/>
  <key id="endoffset" attr.name="endoffset" attr.type="int" for="edge"/>
  <key id="threadId" attr.name="threadId" attr.type="string" for="edge"/>
  <key id="createThread" attr.name="createThread" attr.type="string" for="edge"/>
  <key id="witness-type" attr.name="witness-type" attr.type="string" for="graph"/>
  <graph edgedefault="directed">
    <data key="producer">ESBMC 8.9.0</data>
    <data key="sourcecodelang">C</data>
    <data key="architecture">64bit</data>
    <data key="programfile">main.c</data>
    <data key="programhash">a9d93c2537b088fa2a5ed9085ab0f9067d1ceb27a965c3fa1e13f04f223cbc56</data>
    <data key="specification">CHECK( init(main()), LTL(G ! call(__VERIFIER_error())) )</data>
    <data key="creationtime">2026-12-23T12:15:35+00:00</data>
    <data key="witness-type">violation_witness</data>
    <node id="N0">
      <data key="entry">true</data>
    </node>
    <node id="N1"/>
    <edge id="E0" source="N0" target="N1">
      <data key="enterFunction">main</data>
      <data key="createThread">0</data>
    </edge>
    <node id="N2"/>
    <edge id="E1" source="N1" target="N2">
      <data key="startline">6</data>
      <data key="assumption">x == -2;</data>
      <data key="threadId">0</data>
    </edge>
    <node id="N3"/>
    <edge id="E2" source="N2" target="N3">
      <data key="startline">7</data>
      <data key="assumption">y == -1;</data>
      <data key="threadId">0</data>
    </edge>
    <node id="N4">
      <data key="violation">true</data>
    </node>
    <edge id="E3" source="N3" target="N4">
      <data key="startline">8</data>
      <data key="threadId">0</data>
    </edge>
  </graph>
</graphml>
```
    
Both witness formats are specified in the
[exchange format for violation and correctness witnesses](https://github.com/sosy-lab/sv-witnesses).

`--witness-output-yaml PATH` writes the witness in the YAML format instead, and
`--witness-output NAME` writes both, to `NAME.graphml` and `NAME.yml`. YAML
witnesses declare `format_version: "2.1"`, except violation witnesses that need
a `thread_id`, which 2.1 lacks: those declare `"2.2"`, the first version with a
numeric `thread_id`, which CPAchecker also parses
([#12788](https://github.com/esbmc/esbmc/pull/12788)). Data-race witnesses
declare `"2.4"`, the first version with `thread_id: any`. In a violation witness
for a program that starts threads, each `pthread_create` on the path
gets a `function_enter` waypoint that registers the new thread, and the
waypoints of a spawned thread carry its `thread_id`
([#10766](https://github.com/esbmc/esbmc/pull/10766)). A data-race witness
marks both racing targets `thread_id: any`
([#10755](https://github.com/esbmc/esbmc/pull/10755)). In a violation witness, each
`__VERIFIER_nondet_*()` call on the path gets a `function_return` waypoint at
the call's closing `)`, with a constraint such as `\result == 2147483647` in
`ext_c_expression` format.

A correctness witness from a run that proves `__ESBMC_loop_invariant`
annotations, for example under `--loop-invariant-check`, lists each proved
invariant as a `loop_invariant` at its loop head. An invariant is left out when
its base case or inductive step was not discharged, when the run is bounded
(`--context-bound`, `--partial-loops`, `--no-unwinding-assertions`, or the
hidden `--depth` option),
starts outside `main`, is not C or uses `--ir`, or when the invariant is not
plain C over unshadowed variables
([#10874](https://github.com/esbmc/esbmc/pull/10874); see
[Loop Invariants](/docs/loop-invariants#invariants-in-correctness-witnesses)).

A GraphML trace step that comes from a header or from one of ESBMC's operational
models is emitted with an `originfile` naming the file it came from, and keeps
that file's own line numbers instead of having them resolved against the
verified file. `originfile` is not a key the exchange format defines, so a
conforming validator ignores it; the edges it appears on were unmatchable to a
validator before, either way. YAML witnesses have no equivalent, so there a
waypoint is hoisted to its innermost call site inside an input file and one that
cannot name an input file is dropped, as `README-YAML.md` requires.

`--witness-producer NAME` puts `NAME` in place of `ESBMC` as the producer in
either format. `--witness-programfile PATH` sets the `programfile` of a GraphML
witness; the YAML `input_files` keep the name of the file that was verified.

### Validating a witness

ESBMC can also check a YAML witness against the program, with the witness
given by `--witness FILE`, which must end in `.yaml` or `.yml`.
`--validate-violation-witness` follows the witness's waypoints: `VERIFICATION
FAILED` confirms the violation, and `VERIFICATION SUCCESSFUL` means the witness
does not lead to it. For the program above:

```sh
esbmc main.c --witness-output-yaml main.yml
esbmc main.c --validate-violation-witness --witness main.yml
```

The second run fails the same `assertion x == y`.
`--validate-correctness-witness` checks each `loop_invariant` of a correctness
witness by k-induction: `VERIFICATION SUCCESSFUL` confirms them, and an
invariant that does not hold fails a `loop invariant base case` or
`loop invariant inductive step` claim.

## Unwinding Assertions

ESBMC unwinds loops: it replaces each loop by guarded copies of its body; the
same happens for backward `goto`s and recursive functions. `--unwind N` bounds
every loop, and `--unwindset` bounds individual loops. After the last copy,
ESBMC inserts an *unwinding assertion* that the loop condition is false, that
is, that no execution needs more iterations than were unwound. Consider:

```c
unsigned int x=∗;
while ( x>0) x−−;
assert ( x==0);
```

The loop in line 2 runs an unknown number of times, depending on the initial
nondeterministic value of `x`, and the assertion in line 3 holds for every
initial value. Unwound _k_ times, the fragment becomes:

```c
unsigned int x=∗;
if(x>0)
  x−−;   // k copies
  ...
assert (!(x>0));
assert(x==0);
```

The unwinding assertion in line 5 fails if _k_ is too small:

```c
#include <assert.h>
unsigned int nondet_uint();
int main() {
  unsigned int x=nondet_uint();
  while(x>0) x--;

  assert(x==0);
  return 0;
}
```

```sh
esbmc file.c --unwind 3
```

```
[Counterexample]


State 1 file file.c line 4 column 3 function main thread 0
----------------------------------------------------
  x = 4294967295 (11111111 11111111 11111111 11111111)

State 2 file file.c line 5 column 14 function main thread 0
----------------------------------------------------
  x = 4294967294 (11111111 11111111 11111111 11111110)

State 3 file file.c line 5 column 14 function main thread 0
----------------------------------------------------
  x = 4294967293 (11111111 11111111 11111111 11111101)

State 4 file file.c line 5 column 3 function main thread 0
----------------------------------------------------
Violated property:
  file file.c line 5 column 3 function main
  unwinding assertion loop 3
```

A failed unwinding assertion means the bound is too small, not that the program
is wrong. Under `--unwind N` the loop body runs at most `N` times, and
properties inside the body are checked on each of those iterations. The
unwinding assertion sits at the end of the `N`-th iteration, before the loop
condition is tested again, so it fails even if the loop would exit at that
test. Code after the loop is therefore reached only on paths that leave the
loop within `N - 1` iterations, and a loop whose body runs exactly 3 times needs
`--unwind 4` for its unwinding assertion to hold.

What a verdict means depends on how loops are bounded:

- **Unwinding assertions on (the default).** `VERIFICATION SUCCESSFUL` means
  that no property fails and that every loop was fully unwound, so the result
  is not limited to the bound. Other bounds still apply, such as
  `--context-bound` for threads.
- **No `--unwind`.** ESBMC unwinds each loop until symbolic execution shows
  that its condition is false. This terminates for loops with a constant bound,
  but not for the loop above, whose iteration count depends on an input. Use a
  bound, or one of the [verification strategies](#verification-strategies).
- **`--no-unwinding-assertions`.** ESBMC assumes the loop condition false after
  the last copy instead of asserting it, so paths that need more iterations are
  dropped without a report. `VERIFICATION SUCCESSFUL` then holds only up to the
  bound, and a run whose loops were cut short says so above the verdict:

  ```
  ** 0 of 1 properties failed, 1 passed
  WARNING: the unwinding bound cut a loop or recursion short while unwinding checks were disabled, so paths past the bound were assumed away rather than verified; this result holds only up to that bound

  VERIFICATION SUCCESSFUL
  ```

  If the bound is too small to reach an assertion at all, the assertion is
  reported as passed: a loop `for (i = 0; i < 3; i++) n++;` followed by the
  false `assert(n == 99)` gives `VERIFICATION SUCCESSFUL` with
  `--unwind 3 --no-unwinding-assertions` and `VERIFICATION FAILED` with
  `--unwind 4`.
- **`--partial-loops`.** ESBMC neither asserts nor assumes anything after the
  last copy, so paths continue past the loop with its condition still true.
  `VERIFICATION SUCCESSFUL` holds only up to the bound, and no warning is
  printed. A violation may be spurious: on the program above,
  `--unwind 3 --partial-loops` reports `assertion x==0` as failed, although it
  holds on every real execution.

Under `--k-induction` the base case and the inductive step run without
unwinding assertions. A proof by the inductive step covers the paths past the
bound, so ESBMC does not print the warning after
`Solution found by the inductive step`
([#12012](https://github.com/esbmc/esbmc/pull/12012)).

### Bounding individual loops

`--show-loops` names each loop twice, by a number across the whole program and
by its function and its position in that function, counted from 0:

```c
int main(void)
{
  int s = 0;
  for (int i = 0; i < 3; i++)
    s++;
  for (int j = 0; j < 10; j++)
    s++;
  __ESBMC_assert(s == 13, "s is 13");
  return 0;
}
```

```
goto-loop Loop 2 (main:0):
 file file.c line 4 column 3 function main

goto-loop Loop 3 (main:1):
 file file.c line 6 column 3 function main
```

`--unwind 4` is enough for the first loop, but the unwinding assertion of the
second fails. `--unwindset 3:11` raises the bound of loop 3 alone;
`--unwindsetname main:1:11` names the same loop by function and position, a
name that stays the same when loops are added elsewhere, such as in the C
library models. Both runs verify:

```sh
esbmc file.c --unwind 4 --unwindsetname main:1:11
```

When ESBMC reads a CBMC goto-binary, `f:N` is the loop that CBMC calls `f.N`.

A bound of 1 for a loop disables the inductive step of `--k-induction` and of the
other modes that run it, as the step needs two iterations of every loop.

Separate several entries with commas. `esbmc --help` lists the qualified
forms of the function name, such as `N@ns@func` for a function in a namespace
and `S@Class@method` for a method.

## Unrolling bounded loops before symbolic execution

`--goto-unwind` unrolls, in the GOTO program, each loop whose number of
iterations is a constant, such as `for (int i = 0; i < 10; i++)`, so symbolic
execution runs straight-line code and prints no `Unwinding loop` lines. It
unrolls a loop of at most 1000 iterations and leaves a longer one to symbolic
execution; `--unlimited-goto-unwind` lifts that limit, and does nothing without
`--goto-unwind`. Both are ignored when `--unwind` is given. The bound may also
be a parameter that the function never changes, if every call passes it the same
constant and the function is never called through a pointer.

```c
#include <assert.h>

int main(void)
{
  int s = 0;
  for (int i = 0; i < 2000; i++)
    s += 2;
  assert(s == 4000);
  return 0;
}
```

`--goto-functions-only` shows `main` with its loop by default and with
`--goto-unwind`, and with 2000 copies of the body and no loop under
`--goto-unwind --unlimited-goto-unwind`, which also removes the 2000
`Unwinding loop` lines from a verification run. With the bound at 10,
`--goto-unwind` alone unrolls the loop.

## Verification Strategies

ESBMC offers several incremental strategies that control how loops are unwound
and whether correctness can be proven. For an in-depth explanation of how each
algorithm works, see
[Verification Algorithms](/docs/theory/verification-algorithms).

| Flag | Strategy | Proves correctness? |
|---|---|---|
| `--falsification` | Iteratively unwind, looking only for bugs | No (bug-finding only) |
| `--incremental-bmc` | Iteratively unwind; also detect full unrolling | Yes, once all loops fully unwind |
| `--k-induction` | Base case + forward condition + inductive step | Yes, when the forward condition or the inductive step succeeds |

Each strategy raises k from `--base-k-step` (default 1) until it finds a
violation or a proof. If neither happens by `--max-k-step`, the run ends
`VERIFICATION UNKNOWN`; a `VERIFICATION SUCCESSFUL` verdict from these
strategies is not limited to the unwinding bound (other bounds, such as
`--context-bound`, still apply). For example, the loop in
[Unwinding Assertions](#unwinding-assertions) ends `VERIFICATION UNKNOWN` under `--incremental-bmc` (it never fully unwinds)
and is proved under `--k-induction` (`Solution found by the inductive step
(k = 2)`). If the base case runs out of memory, the run stops with
`The base case ran out of memory at k = N` and `VERIFICATION UNKNOWN`, since no
larger k could finish either
([#11593](https://github.com/esbmc/esbmc/pull/11593)).

`--max-k-step N` caps the unwind bound (default 50); `--k-step N` changes the
increment granularity. ESBMC stops with an error if `--k-step` or
`--base-k-step` is not smaller than `--max-k-step`, or if `--base-k-step` is
below 1.

`--k-step-factor F` multiplies k by F before adding `--k-step`, so
`--k-step-factor 2` checks k = 1, 3, 7, 15, ... and reaches k = 1023 in ten
steps. No violation is missed between them: the base case at a bound also
checks every shorter execution. It helps when a bug or a proof needs a large
k, such as a loop over a 1000-byte buffer, and keeps the small bounds that a
large `--k-step` would skip. With a factor above 1, k also stops at
`--max-inductive-step` and `--max-k-step`. `--k-induction-parallel` rejects a
factor other than 1 ([#13445](https://github.com/esbmc/esbmc/issues/13445)).

`--k-step-max-jump N` restricts the factor to where it skips nothing useful.
ESBMC then multiplies k only after a base case that ended with every path still
inside a loop, as in the first iterations of `for (i = 0; i < 300; i++)`, and
raises it by at most N; after any other base case k grows by `--k-step`. With
`--k-step-factor 2 --k-step-max-jump 1000`, a bug at k = 2 outside such a loop
is still found at k = 2. The limit N is there because memory use grows with k
([#13762](https://github.com/esbmc/esbmc/issues/13762)).

Under `--no-pointer-check`, the inductive step fails at a write through a pointer
whose target a loop may have changed beyond what ESBMC tracks, such as two heap
pointers swapped in a loop. With `--multi-property` it is disabled there. The base
case and the forward condition still run.

Under `--k-induction`, `--bidirectional` carries each failed inductive step
into the next. When the step's counterexample violates an assertion inside a
loop, ESBMC reads the value each of the loop's variables had where the
counterexample entered the loop, and inserts before the loop's back edge an
assertion that the loop does not reach that state. Only the inductive step
checks it, so it is never reported as a property of the program
([#10784](https://github.com/esbmc/esbmc/pull/10784)). No assertion is added
when one of those variables is an array or a pointer.

`--abstract-nonlinear-step` runs each inductive step first with every product,
quotient and remainder of two non-constant integers as an uninterpreted
function: equal operands give equal results, and nothing else is known. A proof
of that step holds for the program. If there is none and a quotient or remainder
was replaced, ESBMC runs the step again with exact arithmetic. If only products
were replaced, it moves on to the next bound, because a step over exact products
can take the solver longer than unrolling the loop. The base case and the
forward condition are always exact. The option helps when a claim needs only
that equal factors have equal products, and can lose a proof by induction that
needs more, such as `1 * b == b`. It has no
effect with `--termination`, `--multi-property`, `--bidirectional`,
`--show-cex` or `--k-induction-parallel`
([#13763](https://github.com/esbmc/esbmc/issues/13763)).

A forward condition or an inductive step that fails prints no counterexample,
since it starts from a state the program may never reach. `--show-cex` prints
it, which shows why a property is not yet proved. Under `--k-induction` this
program ends `VERIFICATION UNKNOWN`:

```c
unsigned int nondet_uint(void);
int main(void)
{
  unsigned int i = 0, n = nondet_uint();
  while (i < n)
    i = i + 2;
  __ESBMC_assert(i != 7, "never 7");
  return 0;
}
```

With `--show-cex`, each forward condition's counterexample picks an `n` for
which the loop is still running at the bound, and each inductive step's enters
the loop with `i = 5` and leaves it with `i = 7`: nothing in the step says that
`i` stays even. `--show-cex` also prints the forward condition's
counterexamples under `--incremental-bmc`.

### Extracting a transition system (experimental)

```sh
esbmc file.c --ts-check
esbmc file.c --ts-check --ts-dump
```

`--ts-check` applies the k-induction transformation, recognises a single
unbounded loop in `main` (in `ld::scan_loop` for a Ladder Diagram program, which
has no C `main` ([#10968](https://github.com/esbmc/esbmc/pull/10968))), and
extracts it as a transition system: the initial state, a one-iteration step
relation, the loop's inputs and the bad-state conditions, sliced to what the
properties depend on. Code after the loop is checked in the step that leaves it
([#11057](https://github.com/esbmc/esbmc/pull/11057)). Under `--ts-check`,
`--ts-bmc`, `--ts-pdr` or `--ts-btor2`, a C `main` with several loops, or with a
jump into a loop past its head, is first rewritten into one loop where it can
be, and ESBMC prints
`Flattened main into one loop over N cut points`
([#11115](https://github.com/esbmc/esbmc/pull/11115)). It prints one `TS-CHECK`
line saying whether extraction succeeded (`TS-CHECK accepted ...` or
`TS-CHECK rejected`) and stops with `VERIFICATION UNKNOWN`; it proves nothing
([#8081](https://github.com/esbmc/esbmc/pull/8081)).

```sh
esbmc file.c --ts-bmc --max-k-step 20
```

`--ts-bmc` runs bounded model checking over the extracted system: it unrolls
the step relation one bound at a time, up to `--max-k-step` (or without limit
under `--unlimited-k-steps`), and reports `VERIFICATION FAILED` with a
counterexample at the first bound that reaches a bad state. A run that passes
the last bound without one ends `VERIFICATION UNKNOWN`. A solver that cannot
decide the code before the loop or a bound stops the run with an error rather
than a verdict
([#10947](https://github.com/esbmc/esbmc/pull/10947)). A program that is not a
transition system ends `VERIFICATION UNKNOWN` unless `--ts-fallback` selects
another engine ([#8655](https://github.com/esbmc/esbmc/pull/8655)). Related
options:

- `--ts-fallback <none|bmc|bidirectional>` — what to run when the program is
  not a transition system, or PDR is inconclusive. `none` (default) reports
  `VERIFICATION UNKNOWN`, `bmc` runs BMC without the inductive step, and
  `bidirectional` runs bidirectional k-induction on the program as it was
  before the transition-system transformation. `bidirectional` is refused with
  options whose checks are added after that point (function contracts, the
  data-race and `restrict` options, `--ltl`, assertion and condition coverage,
  `--atomicity-check`). `bmc` and `bidirectional` cannot be combined with
  `--ts-check` or `--ts-btor2`, which stop before any engine runs. `--ts-bmc`
  falls back only when extraction fails. Replaces `--ts-no-fallback`.
- `--llm-pdr-cti` — when a PDR frame keeps finding counterexamples to
  induction, ask the `--llm-command` model for lemmas that exclude one, at
  most `--llm-max-rounds` times. A lemma is kept only if it holds when the
  loop is first reached and is inductive; the invariant PDR reports is checked
  again in a fresh solver. Needs a build with `-DENABLE_LLM=On`.
- `--ts-no-live-filter` — keep every havocked variable as state rather than
  slicing the system to the properties' cone of influence.
- `--ts-fresh-solver` — solve each bound as one formula in a new solver,
  instead of one incremental solver queried under assumptions.
- `--ts-push-pop` — query the incremental solver with push/pop instead of
  assumptions; meant as a cross-check.
- `--ts-dump` — with any other `--ts` option, also print the extracted system.

```sh
esbmc file.c --ts-pdr --max-k-step 20
```

`--ts-pdr` runs IC3/PDR over the extracted system, with `--max-k-step` as the
limit on the number of frames. It needs every state variable to be a
bit-vector of at most 64 bits, and bit-vector encoding. A `VERIFICATION
SUCCESSFUL` verdict is given only after the inductive invariant PDR found passes
a check in a separate solver; a violation is replayed with BMC before
`VERIFICATION FAILED` is reported. When the program is not a transition
system, or PDR is inconclusive (for example, it reaches the frame limit), the
run ends `VERIFICATION UNKNOWN` unless `--ts-fallback bmc` or
`--ts-fallback bidirectional` names an engine to run instead
([#11631](https://github.com/esbmc/esbmc/pull/11631)). `--ts-pdr` cannot be combined with `--ts-bmc`, `--ts-fresh-solver` or
`--ts-push-pop`.

```sh
esbmc file.c --ts-btor2 model.btor2
```

`--ts-btor2` writes the extracted system to a file as a BTOR2 safety problem
with one `bad` property, for hardware model checkers such as rIC3 or btormc, and
stops with `VERIFICATION UNKNOWN`. It uses a validity latch rather than a BTOR2
`constraint`, since a constraint would also have to hold in the violating step
and would hide a violation followed by a loop exit. Only scalar bit-vector and
boolean terms are exported: floats, pointers and arrays that remain after
slicing are rejected with an error. With `--ts-check`, a failed export prints
`TS-CHECK rejected: BTOR2 export: ...`. A program that is not a transition
system writes no file and ends `VERIFICATION UNKNOWN` without falling back to
BMC.

ESBMC stops with an error when `--ts-check`, `--ts-bmc`, `--ts-pdr` or
`--ts-btor2` is combined with `--termination`
([#10814](https://github.com/esbmc/esbmc/pull/10814)), or with
`--k-induction-parallel` or `--incremental-context-bound`, whose drivers run
before the transition-system strategy and would never reach it
([#10427](https://github.com/esbmc/esbmc/pull/10427)).

## Skipping repeated assertions

Before the solver runs, ESBMC drops an assertion whose condition was already
asserted on a path that this one extends: the earlier claim implies it. The
log reports how many were dropped. In this program the claim is the same in
each of the three iterations:

```c
#include <assert.h>

int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  __ESBMC_assume(x > 0 && x < 100);
  for (int i = 0; i < 3; i++)
    assert(x + 1 > 1);
  return 0;
}
```

```
Caching time: 0.000s (removed 2 assertions)
Generated 3 VCC(s), 1 remaining after simplification (5 assignments)
```

`--no-cache-asserts` keeps every assertion, so all three reach the solver
(`3 remaining after simplification`) and the `Caching time` line is not
printed. The cache is also off under `--k-induction`, `--forward-condition` and
`--ltl`, and under `--multi-property` or `--check-vacuity` it drops only an
assertion repeated under the same path condition, since those decide each claim
on its own.

## Reusing common subexpressions

`--gcse`, off by default, stores a subexpression shared between assignments in
an intermediate variable, so symbolic execution builds it once rather than at
every use. Whether a rewrite is safe depends on what the program's pointers can
address, which an inclusion-based (Andersen) whole-program points-to analysis
over the GOTO program decides. The analysis is coarse, and where it cannot
determine an expression's targets, the rewrite is not made.

The available-expressions analysis is sequential, so `--gcse` is skipped with a
warning on a program that may create threads: another thread can write a
variable between two reads that the analysis treats as equal
([#8072](https://github.com/esbmc/esbmc/pull/8072)).

## Interval-based pruning during symbolic execution

Symbolic execution tracks variable intervals as it runs and stops unwinding a
loop once the intervals prove the loop exits, which keeps the SMT formula
smaller. This is on by default; `--no-interval-symex-guard` turns it off. ESBMC
also turns it off under `--k-induction`, `--k-induction-parallel`,
`--incremental-bmc`, `--termination`, `--base-case`, `--forward-condition`,
`--inductive-step` and the function-contract options `--enforce-contract`,
`--enforce-all-contracts`, `--replace-call-with-contract` and
`--replace-all-contracts`, whose transformations a single shared interval
state cannot follow. `--interval-symex-assert`, off by default, also skips
assertions that the tracked intervals prove true.

## Constant propagation

Symbolic execution replaces a variable that holds a constant by that constant,
so a property that holds for constant values is often decided before the
solver runs. For this program ESBMC prints `Generated 1 VCC(s), 0 remaining
after simplification` and calls no solver:

```c
int inc(int v) { return v + 1; }
int main(void)
{
  int a = 1;
  int b = inc(a);
  __ESBMC_assert(b == 2, "two");
  return 0;
}
```

`--no-propagation` turns this off: the assertion reaches the solver as
`b == 2`, and `--program-only` lists the assignments to `a`, `v`, the return
value and `b` that it depends on. It is not supported for programs that create
threads, because the pthread model needs constant thread ids; ESBMC stops with
`ERROR: __ESBMC_set_thread_internal_data received nonconstant thread id`.

## Summarising array loops

Before loops are unwound, ESBMC replaces a counting loop such as
`for (; i < hi; i++)` whose body only writes `a[i]` (a constant, affine or
nondet value, possibly under a condition) by its effect: one iteration at a
nondet index in `[i, hi)`, so every check in the body still applies to each
index, followed by a single update of the whole array. The loop then needs no
unwinding, and ESBMC prints `Summarised N array loop(s)`. This is on by default
([#10563](https://github.com/esbmc/esbmc/pull/10563)):

- `--no-summarize-array-loops` turns it off.
- `--summarize-array-loops` also summarises counting loops that write no array,
  such as a loop whose body only asserts, directly or through
  `__VERIFIER_assert`.

The pass is skipped for programs that may create threads, for coverage runs,
and under `--uninitialised-vars-check`, `--goto2c`, `--loop-invariant`,
`--loop-invariant-check`, `--generate-testcase`, `--generate-ctest-testcase` and
`--generate-pytest-testcase`. A summarised loop leaves no per-iteration steps in
the counterexample, so test generation skips it to keep the nondet inputs the
loop reads ([#10825](https://github.com/esbmc/esbmc/pull/10825)).

## Splitting struct variables into fields

Writing one field of a struct normally makes a new value of the whole struct.
Two mechanisms avoid that for structs whose address is never taken
([#7521](https://github.com/esbmc/esbmc/issues/7521)):

- `--scalarize-structs` is a GOTO pass that gives each field of such a struct
  variable a variable of its own, shown as `s.f` in traces. A parameter, an
  extern, a call result, or a variable assigned an expression that reads it or
  has another type keeps its struct. The pass does nothing on a program that
  may create threads ([#10527](https://github.com/esbmc/esbmc/pull/10527)).
- Field-sensitive SSA does the same inside symbolic execution, giving each
  field of a local, parameter or return slot its own SSA name. It is on by
  default ([#11957](https://github.com/esbmc/esbmc/pull/11957));
  `--no-field-sensitive-ssa` turns it off. It does not apply to programs that
  may create threads, under `--all-witnesses` or the test-generation options,
  or under `--stack-limit` or `--total-stack-limit`. Giving
  `--field-sensitive-ssa` explicitly prints a warning when one of the first
  three cases makes it ineffective
  ([#10778](https://github.com/esbmc/esbmc/pull/10778)).

## Selecting the floating-point rounding mode

Under `--floatbv`, every floating-point operation reads its rounding mode from
the global `__ESBMC_rounding_mode`, which starts at round-to-nearest-even. Five
flags change that initial value:

| Flag | IEEE 754 mode |
|---|---|
| `--round-to-nearest`, `--round-to-even` | Nearest, ties to even (default) |
| `--round-to-plus-inf` | Toward +∞ |
| `--round-to-minus-inf` | Toward −∞ |
| `--round-to-zero` | Toward zero (truncation) |

```sh
esbmc file.c --floatbv --round-to-zero
```

Only the initial value is rewritten, so a program calling `fesetround()` still
changes the mode from that point on.

## Taylor series in the `exp` and `log` models

ESBMC's models of `exp`, `expm1`, `log`, `log1p` and `log2` compute a truncated
Taylor series, and so do the models built on them, such as `pow`, `sinh` and
`acosh`. `--fp-taylor-terms N` sets the number of terms, from 2 to 12 (default
8). More terms are more accurate and cost more to solve.

Too few terms can change a verdict. For `double y = exp(0.5);` followed by
`assert(y > 1.6487 && y < 1.6488);` (e^0.5 = 1.64872...), ESBMC reports
`VERIFICATION FAILED` with `--fp-taylor-terms 2` and `VERIFICATION SUCCESSFUL`
with 3 or more.

## Floating-point to integer conversion

C11 6.3.1.4p1 and [conv.fpint]/1 make a conversion undefined when the integral
part of the floating value is not representable in the destination integer type.
`--overflow-check` checks it:

```c
double d = 1e300;
long long x = (long long)d;      /* undefined */
```

```
  FAILED       [main.assertion.1]  line 7  floating-point conversion out of range of signedbv on typecast
VERIFICATION FAILED
```

Before [#7622](https://github.com/esbmc/esbmc/pull/7622), only the integer
encoding (`--ir`) had this check, and the default bit-vector mode reported
`VERIFICATION SUCCESSFUL` here. Truncation is toward zero,
so the representable operands are exactly `[MIN, MAX + 1)`; a NaN operand fails
both comparisons, which is correct — that conversion is equally undefined.

`--no-fp-conversion-check` turns just this check off and leaves the rest of
`--overflow-check` in place.

`--overflow-check` also checks that floating-point `+`, `-`, `*` and `/` on
finite operands do not produce an infinity
(`arithmetic overflow on floating-point ieee_mul`).
`--no-fp-overflow-check` turns just that check off; integer overflow is still
checked. The SV-COMP wrapper passes both `--no-fp-conversion-check` and
`--no-fp-overflow-check` for the no-overflow property, which covers
signed-integer arithmetic only; `--sv-comp` on its own disables neither check.
`--fp-overflow-check` turns on just that floating-point check, without the
integer ones.

The integer check splits into halves: `--signed-underflow-check` reports only a
signed result below the type's minimum (`arithmetic underflow on sub`), and
`--unsigned-underflow-check` only unsigned subtraction or negation past zero.
Neither checks the other half, so `--signed-underflow-check` accepts a signed
sum that wraps above the maximum. Left shifts are not underflow-checked; their
overflow is `--ub-shift-check`'s.

## Taking the address of an array element

C11 6.5.6p8 allows a pointer into an array to point at most one past its last
element. ESBMC checks this when `&a[i]` is formed, even if the pointer is never
dereferenced: it claims `0 <= i <= size` for `&a[i]`, and `i < size` when the
element itself is named, as in `&a[i].f`
([#10803](https://github.com/esbmc/esbmc/pull/10803)):

```c
struct { int a[1]; int end; } b;
int main()
{
  int c = 2;
  int *p = &b.a[c];   /* two past the start of b.a: undefined */
  return 0;
}
```

```
  FAILED       [main.pointer-arithmetic-out-of-bounds.2]  line 5  pointer arithmetic out of bounds: array upper bound
```

`--no-pointer-arith-check` turns just this check off, and `--no-bounds-check`
also disables it. The SV-COMP wrapper turns it off for the memory-safety
properties. `b.a + 2` is not checked.

## Verifying one function

`--function f` starts verification at `f` instead of `main`. Its parameters get
nondeterministic values, and globals keep their initial values:

```c
int g;
int f(int x)
{
  __ESBMC_assert(x != 5, "x is not 5");
  return x + g;
}
int main(void) { return f(0); }
```

`esbmc file.c` verifies, since `main` only passes 0. `esbmc file.c --function f`
fails:

```
  FAILED       [f.assertion.1]  line 4  x is not 5
```

In C++, when several namespaces or classes define the function, `--function f`
stops with ``main symbol `f' is ambiguous``. `--class b --function f` picks
`b::f`.

`--assign-param-nondet` also gives the parameters nondeterministic values at
every entry to the function, not only the first, so a recursive call does not
pass on its arguments. A pointer parameter may then point to a fresh object.

## Function-pointer calls with no target

A call through a function pointer whose value matches no function in the program
is, by default, assumed to reach some external definition, so ESBMC keeps the
path alive. `--closed-world-fnptr` instead treats such a call as unreachable:

```sh
esbmc file.c --closed-world-fnptr
```

Use it only when the program under verification is the whole program, with no
dynamic loading and no implementations supplied by the linker, so that a
pointer with no compatible target cannot be called. It is off by default
because, when the world is not closed, it prunes real behaviour.

A call whose target is in the program but has a type incompatible with the
pointer's (C11 6.3.2.3p8), such as a two-parameter function called through a
one-parameter pointer, is a different case: in C it fails with
`function called through an incompatible type`, a pointer check that
`--no-pointer-check` turns off
([#12395](https://github.com/esbmc/esbmc/pull/12395); see
[Memory Model](/docs/theory/memory-model)).

## Arguments of `main`

For `main(int argc, char **argv)`, ESBMC gives `argc` a nondeterministic value
of at least 1 and backs `argv[0]` to `argv[4]` with separate nondeterministic
strings of up to 256 bytes, including the null terminator. For
`main(int argc, char **argv, char **envp)`, the first five `envp` entries are
backed the same way, and `envp[0]` may be NULL, as it is for an empty
environment. Two options change the bounds:

- `--argv-max-args N`: number of `argv` (and `envp`) entries backed with
  strings (default 5).
- `--argv-max-strlen N`: maximum length of each backed string, including the
  null terminator (default 256).

Reading an `argv` entry past the bound is reported as a dereference failure
even when the real program would read a valid string, so raise
`--argv-max-args` if the program reads more arguments. Higher values make the
SMT formula larger.

```c
int main(int argc, char **argv)
{
  if (argc == 6)
    return argv[4][0] + argv[5][0];
  return 0;
}
```

`esbmc file.c` reports a dereference failure on `argv[5]`
(`invalid pointer` with Bitwuzla, `NULL pointer` with Z3);
`esbmc file.c --argv-max-args 6` reports `VERIFICATION SUCCESSFUL`.

## Choosing the target machine

The widths of `long` and of pointers, the byte order, and so every `sizeof`
come from the target machine. By default that is the machine ESBMC runs on,
with 64-bit `long` and pointers (32-bit `long` on a Windows target).

| Option | Target |
| --- | --- |
| `--32` | 32-bit `int`, `long` and pointers |
| `--64` | 64-bit `long` and pointers (the default) |
| `--little-endian`, `--big-endian` | that byte order, whatever the processor |
| `--i386-linux`, `--i386-macos`, `--i386-win32`, `--ppc-macos` | that processor and operating system |

```c
int main(void)
{
  __ESBMC_assert(sizeof(long) == 8, "long is 64 bits");
  __ESBMC_assert(sizeof(void *) == 8, "pointers are 64 bits");
  return 0;
}
```

`esbmc file.c --multi-property` passes both assertions. With `--32` both fail:

```
  FAILED       [main.assertion.1]  line 3  long is 64 bits
  FAILED       [main.assertion.2]  line 4  pointers are 64 bits
```

A processor option does not change the word width: `--i386-linux` alone keeps
64-bit `long` and pointers, so pass `--32 --i386-linux` for 32-bit x86 Linux.
`--i386-win32` alone fails the first assertion and passes the second, since
Windows keeps `long` at 32 bits. Only one of these options may be given.

The byte order decides which byte a narrower read sees:

```c
int main(void)
{
  unsigned int x = 0x01020304;
  unsigned char *p = (unsigned char *)&x;
  __ESBMC_assert(*p == 0x04, "lowest byte first");
  return 0;
}
```

This verifies on a little-endian host and fails with `--big-endian`. A model
can test the byte order with
[`__ESBMC_is_little_endian()`](/docs/constructs#endianness).

## Verifying modules that span multiple files

ESBMC can verify code that relies on existing infrastructure. Consider a program
whose `mul` function lives in a separate library:

```c
#include "lib.h"
// esbmc main.c --overflow-check -I lib/ lib/lib.c
int main() {
  int64_t a, b, r;
  if (mul(a, b, &r)) {
    __ESBMC_assert(r == a * b, "Expected result from multiplication");
  }
  return 0;
}
```

Invoke ESBMC with the include path and the implementation file:

```sh
esbmc main.c --overflow-check -I lib/ lib/lib.c
```

where `--overflow-check` enables arithmetic over-/underflow checks and `-I path`
sets the include path. The library under `lib/` is:

```c
// lib.h
#include <stdint.h>
_Bool mul(const int64_t a, const int64_t b, int64_t *res);
```

```c
// lib.c
#include "lib.h"
_Bool mul(int64_t a, int64_t b, int64_t *res) {
  if ((a == 0) || (b == 0)) { *res = 0; return 1; }
  else if (a == 1)          { *res = b; return 1; }
  else if (b == 1)          { *res = a; return 1; }
  *res = a * b;   // there exists an overflow
  return 1;
}
```

ESBMC reports the overflow at the unguarded multiplication:

```
[Counterexample]


State 1 file main.c line 4 column 3 function main thread 0
----------------------------------------------------
  a = 4 (00000000 00000000 00000000 00000000 00000000 00000000 00000000 00000100)

State 2 file main.c line 4 column 3 function main thread 0
----------------------------------------------------
  b = -9223372036854775807 (10000000 00000000 00000000 00000000 00000000 00000000 00000000 00000001)

State 3 file lib/lib.c line 7 column 3 function mul thread 0
----------------------------------------------------
Violated property:
  file lib/lib.c line 7 column 3 function mul
  arithmetic overflow on mul
  CWE: CWE-190, CWE-191
  !overflow("*", a, b)
...
VERIFICATION FAILED
```

### Include paths and macros

ESBMC parses C with clang, and these options reach clang's preprocessor:

- `-I path` (`--include`) searches `path` before the system headers.
- `--idirafter path` searches `path` after them, so it can supply a header the
  host lacks without hiding one it has. With `stubs/linux/limits.h` and
  `stubs/stdint.h`, `--idirafter stubs` lets a program that includes
  `<linux/limits.h>` parse on macOS and still reads the system `<stdint.h>`;
  `-I stubs` would read the stub `<stdint.h>` instead.
- `-D NAME` or `-D NAME=VALUE` (`--define`) defines a macro, as a compiler's
  `-D` does.
- `--sysroot path` reads the system headers from `path/usr/include` instead of
  the sysroot ESBMC was built with (on macOS, the SDK found at build time or,
  if that is missing, the one `xcrun` reports).
- `--nostdinc` drops the system headers. ESBMC's own headers for its C library
  models (`stdio.h`, `stdlib.h`, `string.h`, `pthread.h` and others) and
  clang's (`stdint.h`, `stddef.h`, `float.h` and others) are still found; any
  other, such as `assert.h` or `unistd.h`, must come from `-I` or
  `--idirafter`.
- `-W` passes a warning option to clang: `-Wno-array-bounds` silences that
  warning, and `-Werror=return-type` makes it an error, which stops the run
  with `PARSING ERROR`. `-Wc,OPT1,OPT2` passes each option after `c,` to clang
  unchanged.

`--verbosity clang:9` prints the clang command line and the order in which it
searches the include directories.

A macro can pick the configuration to verify:

```c
// buf.c
#ifndef BUF_SIZE
#define BUF_SIZE 4
#endif
int main(void)
{
  char buf[BUF_SIZE];
  for (int i = 0; i < 8; i++)
    buf[i] = 0;
  return buf[0];
}
```

```sh
esbmc buf.c                 # VERIFICATION FAILED: array `buf' upper bound
esbmc buf.c -D BUF_SIZE=8   # VERIFICATION SUCCESSFUL
```

`--preprocess` prints a C or C++ file as it looks after preprocessing, with
these options applied, and stops. This shows what a macro or an `#if` became:

```sh
esbmc file.c -DBUF_SIZE=8 --preprocess
```

## Library models, string literals and nested functions

`--no-library` leaves out ESBMC's models of the C library, so a call to a
library function such as `strlen` has no body and returns an unconstrained
value. Like any call to a function with no body, it writes no memory unless
`--havoc-undefined-functions` is given, which makes it write a nondeterministic
value to each non-const object its pointer arguments may point to, to each
non-const global with external linkage and to what a pointer global points to (see
[Modeling with Non-determinism](/docs/theory/non-determinism)). ESBMC warns
about each symbol left without a definition
(`WARNING: no definition for external symbol __ESBMC_alloc ...`). This check
passes by default and fails with `--no-library`
(`FAILED [main.assertion.1] line 7 assertion strlen(s) == 3`):

```c
#include <assert.h>
#include <string.h>

int main()
{
  char s[] = "abc";
  assert(strlen(s) == 3);
  return 0;
}
```

`--no-string-literal` replaces each string literal with an array of zeros of
the same size, which suits a program whose strings only fill buffers whose
contents do not matter. A check that reads the string then fails: with the
option, `const char *msg = "ready"; assert(msg[0] == 'r');` fails. The text of
an assertion is a string literal too, so the results list the failed assertion
without it (`FAILED [main.assertion.1] line 6 assertion`).

`--gcc-nested-functions` accepts GCC's nested functions, which clang rejects.
Before clang parses the file, ESBMC moves each nested function to file scope
and gives it pointers to the enclosing variables it uses. GCC's `__label__`
declarations are not supported, and ESBMC warns that the results may be
unsound when it meets one.

```c
// nested.c
#include <assert.h>

int main()
{
  int base = 10;
  int add(int x)
  {
    return x + base;
  }
  assert(add(5) == 15);
  return 0;
}
```

Without the option ESBMC stops at the nested definition:

```
nested.c:7:3: error: function definition is not allowed here
ERROR: PARSING ERROR
```

With `--gcc-nested-functions` the program verifies successfully.

## Reading a CBMC goto-binary

`--binary` reads a goto-binary instead of source code, including one written by
CBMC or by a tool built on it, such as Kani. ESBMC's own additions are linked in
unless `--no-cprover-additions` is given. With the additions linked, the
binary needs an entry point: `__CPROVER__start`, which goto-cc writes, or a
harness named with `--function`. Without either, ESBMC stops with `CBMC
goto-binary has no entry point`
([#11366](https://github.com/esbmc/esbmc/pull/11366)).

Kani tags its informational assertions with the `reachability_check` and
`cover` property classes; CBMC reports them as failures and Kani's driver
discounts them. `--ignore-property-class CLASS` skips the assertions tagged with
`CLASS`, and may be repeated. Without it ESBMC keeps CBMC's verdict
([#8157](https://github.com/esbmc/esbmc/pull/8157)):

```sh
esbmc harness.goto --binary --function <harness> \
  --ignore-property-class reachability_check --ignore-property-class cover
```

`--report-property-class CLASS` (`reachability_check`, `cover` or `panic`,
repeatable) checks those assertions instead and lists them after the property
table, apart from the verdict: a reachability check or a panic as `REACHABLE` or
`UNREACHABLE`, a cover as `SATISFIED` or `UNSATISFIABLE`, and any of them as
`UNDECIDED` when the run could not settle it. An `UNREACHABLE` or
`UNSATISFIABLE` answer becomes `UNDECIDED` when not every path was explored, for
example when a loop was cut at the unwinding bound. The flag implies
`--multi-property` and needs a single BMC run: it is refused with k-induction
and the other verification strategies, with the coverage modes, `--ltl`,
`--dead-code-check` and the loop-invariant modes, and for a class that is also
given to `--ignore-property-class`
([#10877](https://github.com/esbmc/esbmc/pull/10877)):

```sh
esbmc harness.goto --binary --function <harness> --unwind 10 \
  --report-property-class reachability_check --report-property-class cover
```

`--should-panic` checks a harness Kani marks `#[kani::should_panic]`, which
holds when it panics. It implies `--report-property-class panic`, so the panics
are kept apart and the verdict covers every other assertion. The run is
`VERIFICATION SUCCESSFUL` only when a panic is reachable, no panic is left
undecided and no other assertion fails, and a line before the verdict gives the
reason, e.g. `should_panic: a panic is reachable` or `should_panic: no panic is
reachable`. Pass `--ignore-property-class reachability_check
--ignore-property-class cover` with it, or Kani's own reachability and cover
checks count as failing assertions. Besides the restrictions of
`--report-property-class`, it refuses `--claim`. Kani records the attribute in
the harness metadata, not in the goto-binary, so the caller passes the flag for
each such harness.
It needs a Kani that tags panics with the `panic` property class
([model-checking/kani#4230](https://github.com/model-checking/kani/pull/4230),
after 0.68.0): an older Kani tags them `assertion`, which `--should-panic`
counts as an assertion other than a panic, so such a harness reports
`VERIFICATION FAILED`.

ESBMC changes two defaults for a CBMC goto-binary that comes from Kani:

- If a symbol in the binary is named with Kani's `__KANI_` prefix, ESBMC
  assumes that `malloc` and `realloc` succeed, as Kani's own CBMC run does, under
  every strategy. Paths on which an allocation of a feasible size returns NULL
  are therefore not explored ([#10975](https://github.com/esbmc/esbmc/pull/10975)).
- If the binary contains the text `__KANI_` and the command line chooses no
  strategy, unwinding bound (`--unwind`, `--unwindset`), `--multi-property`,
  `--report-property-class`, `--should-panic`, `--loop-invariant`,
  `--synthesise-loop-invariants`,
  `--llm-invariants`, `--incremental-context-bound`, `--dead-code-check`,
  coverage mode, print-only mode or witness validation, ESBMC verifies by
  `--k-induction --unlimited-k-steps
  --max-inductive-step 3`. `--max-k-step` and `--max-inductive-step` override
  their part; without `--max-k-step` the run is bounded only by `--timeout`
  ([#10942](https://github.com/esbmc/esbmc/pull/10942)). If the binary also
  carries a loop contract, ESBMC uses `--loop-invariant-check --incremental-bmc`
  instead, which cuts each contracted loop at its invariant and unwinds the
  other loops ([#11077](https://github.com/esbmc/esbmc/pull/11077)). ESBMC logs
  which default it chose, e.g. `Kani goto-binary: verifying by k-induction`.

goto-cc and Kani store a loop contract's invariant on the loop's back edge.
Under `--loop-invariant`, `--loop-invariant-check` or
`--synthesise-loop-invariants`, ESBMC applies it as it would an
`__ESBMC_loop_invariant` (see [Loop Invariants](/docs/loop-invariants)); without
those flags the loop is unwound as before. An invariant that uses
`__CPROVER_loop_entry` or `__CPROVER_old`, that ESBMC cannot convert, or whose
side effect not every evaluation reaches, is dropped with a warning, and its
loop is handled as if it had none
([#11017](https://github.com/esbmc/esbmc/pull/11017),
[#11055](https://github.com/esbmc/esbmc/pull/11055)).

`--reserve-first-page` places no object below address 4096, as CBMC does, so a
pointer made from a small integer never aliases a real object
([#8288](https://github.com/esbmc/esbmc/pull/8288)). ESBMC turns it on for every
CBMC goto-binary ([#10910](https://github.com/esbmc/esbmc/pull/10910)); for
other input it is off by default, because some SV-COMP harnesses accept an
allocation only at a low address.

CBMC adds no implicit alignment check on a dereference; a producer that needs
one asserts it in the binary, as Kani does. On a CBMC goto-binary ESBMC
therefore leaves out most of its own implicit alignment claims, while keeping
the assertions the binary carries
([#10902](https://github.com/esbmc/esbmc/pull/10902)).

ESBMC writes a goto-binary of its own with `--output-goto FILE`: it converts the
program, writes `FILE` and stops without verifying. `esbmc FILE --binary` then
verifies it without parsing the source again. A check such as
`--overflow-check` can be given either when the file is written or when it is
read.

## Translating the GOTO program back to C

`--goto2c` prints the GOTO program as C and stops without verifying.
It shows what the frontend made of the source and of ESBMC's own C library
models, whose functions (`__ESBMC_atexit_handler`, `__VERIFIER_nondet_memory`,
...) appear next to yours. Each statement ends with a comment naming the GOTO
instruction it came from. `--output FILE` writes the translation to `FILE`
instead of standard output.

```c
int nondet_int(void);

int main(void)
{
  int x = nondet_int();
  int y = 0;
  while (x > 0)
  {
    y += 2;
    x--;
  }
  __ESBMC_assert(y % 2 == 0, "y is even");
  return 0;
}
```

```sh
esbmc file.c --goto2c --output file.goto.c
```

By default a loop is printed as labels and `goto`s. This is `main` in
`file.goto.c`:

```c
int  main()
{
int x; //  // DECL
int return_value__nondet_int_1; //  // DECL
return_value__nondet_int_1=__VERIFIER_nondet_int(); //  // ASSIGN
x=return_value__nondet_int_1; //  // ASSIGN
int y; //  // DECL
y=0; //  // ASSIGN
__ESBMC_goto_label_1:; // Target
if(!(x > 0)) goto __ESBMC_goto_label_2; //  // GOTO
y=y + 2; //  // ASSIGN
x=x - 1; //  // ASSIGN
goto __ESBMC_goto_label_1; //  // GOTO
__ESBMC_goto_label_2:; // Target
assert(y % 2 == 0); // y is even // ASSERT
return 0; //  // RETURN
// main; //  // END_FUNCTION
}
```

With `--goto2c-structured-loops` the same loop is printed as a C statement:

```c
__ESBMC_goto_label_1:; // Target
while(x > 0)
{
y=y + 2; //  // ASSIGN
x=x - 1; //  // ASSIGN
}
__ESBMC_goto_label_2:; // Target
```

`--goto2c-structured-loops` also prints a forward branch as `if`. A block that
would cut across a variable's scope stays as labels and `goto`s.

The translation is meant to be read, not compiled or verified again:

- it includes `<esbmc_intrinsics.h>`, a header that exists only inside ESBMC,
  and prints some expressions as names no C compiler knows, such as
  `__ESBMC_INF_SIZE` for an array of unbounded size and `pointer_offset`;
- an `__ESBMC_assume` is printed as a comment, `// assume(...)`, so the
  printed program allows executions that the original excludes.

## Checking `restrict` pointer aliasing

The C `restrict` qualifier promises the compiler that, for the lifetime of the
pointer, the object it points to is accessed *only* through that pointer.
Calling a function with two `restrict` parameters that alias the same object,
when at least one access is a write, is undefined behaviour (C11 6.7.3.1).
Compilers optimise on this promise, so a violation can be miscompiled without
any warning.

The opt-in `--restrict-check` flag turns the promise into a checked property.
At the entry of every function with two or more `restrict`-qualified pointer
parameters, ESBMC asserts that their pointed-to element footprints
(`sizeof(*p)` bytes each) do not overlap within a shared object:

```c
void f(int *restrict a, int *restrict b) {
  *a = 1;
  *b = 2;
}

int main(void) {
  int x = 0;
  f(&x, &x);   // a and b alias the same object
  return 0;
}
```

```sh
esbmc file.c --restrict-check
```

ESBMC reports the aliasing at the function entry:

```
[Counterexample]

State 1 file file.c line 2 column 3 function f thread 0
----------------------------------------------------
Violated property:
  file file.c line 2 column 3 function f
  restrict pointer aliasing
  !(a != 0 && b != 0 && SAME-OBJECT(a, b) && (signed _ExtInt(128))(POINTER_OFFSET(a)) < (signed _ExtInt(128))(POINTER_OFFSET(b)) + 4 && (signed _ExtInt(128))(POINTER_OFFSET(b)) < (signed _ExtInt(128))(POINTER_OFFSET(a)) + 4)
...
VERIFICATION FAILED
```

The footprint is an *under-approximation* of the accessed region, so two pointers
into the same object whose element ranges are disjoint are never flagged:
`f(&arr[0], &arr[2])` verifies successfully. For the same reason, an overlap
past the first element is missed: if `f` writes `a[1]` and `b[0]`,
`f(&x[0], &x[1])` also verifies successfully, although both writes reach
`x[1]`. Null parameters designate no object and are exempt.

`memcpy(dst, src, n)` is checked with a footprint of `n` bytes for both
pointers, so `memcpy(buf + 2, buf, 6)` is reported.

The check is **off by default**; without `--restrict-check` the program above
verifies successfully. Its scope and known limitations:

- Only function-parameter aliasing is checked; there is no whole-program
  "based-on" tracking of derived pointers.
- It over-approximates the *modification* clause of 6.7.3.1p4: the assertion
  fires on overlap regardless of whether the body performs a modifying access,
  and `const`-qualified targets are not exempt (a `const` access path is still
  undefined once the shared object is modified by any means).

### Assuming the contract instead of checking it

`--restrict-assume` is the dual of `--restrict-check`: instead of asserting the
contract, it *assumes* the entry function's `restrict` pointer parameters do not
alias. Use it when verifying a function in isolation, where non-aliasing is a
precondition the callers must honour rather than something the function can
establish:

```sh
esbmc file.c --function f --restrict-assume
```

The assumption is scoped to the entry point only, and it does not imply the
parameters are distinct pointers: `f(NULL, NULL)` is a conforming call
(C11 6.7.3.1p4), so `a != b` still does not follow.

## Other opt-in checks

Each of these options adds claims that a default run does not make:

| Option | Fails when | Violation text |
| ------ | ---------- | -------------- |
| `--unchecked-return-value-check` | the result of a call that can fail is used before it is tested (CWE-252) | `unchecked return value of <function>: <variable>` |
| `--ub-shift-check` | a shift count is negative or at least the operand's width, or a left shift overflows; `--overflow-check` checks these too | `undefined behavior on shift operation` or `arithmetic overflow on shl` |
| `--signed-underflow-check` | a signed sum, difference or product wraps below the type's minimum (CWE-191); `--overflow-check` checks this too | `arithmetic underflow on <expr>` |
| `--unsigned-underflow-check` | an unsigned subtraction or negation wraps below zero (CWE-191); `--unsigned-overflow-check` checks this too | `arithmetic underflow on <expr>` |
| `--fp-overflow-check` | a floating-point `+`, `-`, `*` or `/` on finite operands produces an infinity; `--overflow-check` checks this too | `arithmetic overflow on floating-point <expr>` |
| `--clz-zero-check` | `__builtin_clz` or `__builtin_ctz` is given zero | `__builtin_clz/ctz of zero is undefined` |
| `--struct-fields-check` | a read that starts at a struct field is wider than the field | `dereference failure: Over-sized read of struct field` |
| `--is-instance-check` | a Python variable holds a value that is not of its annotated type | `Expected '<variable>' to be of type '<type>'` or `Type annotation check for '<variable>'` |
| `--unknown-method-args-check` | a pointer variable passed to a function with no body is dereferenced after the call | `dereference failure: invalid pointer` |

`--unchecked-return-value-check` knows a fixed list of functions and what
success means for each: a non-NULL pointer (`fopen`, `calloc`, `strdup`,
`getenv`, ...), a non-negative integer (`read`, `write`, `open`, ...) or zero
(`pthread_mutex_lock`, `pthread_create`, ...). A use of the result before any
branch or `__ESBMC_assume` on it is flagged:

```c
#include <stdio.h>

int main(void)
{
  FILE *f = fopen("data.txt", "r");
  int c = fgetc(f);
  fclose(f);
  return c;
}
```

```sh
esbmc file.c --unchecked-return-value-check
```

```
Violated property:
  file file.c line 6 column 11 function main
  unchecked return value of fopen: f
  CWE: CWE-252
  return_value$_fopen$1 != 0
```

Without the option ESBMC reports `VERIFICATION SUCCESSFUL` for this program.
With `if (f == NULL) return 1;` after the call it reports success with the
option as well. The check looks only within one function, and it skips a call
whose result is not stored.

`--unknown-method-args-check` assumes nothing about what a function with no
body does with a pointer it is given: after the call, each pointer variable
passed to it is invalid, so a later dereference through it fails:

```c
void consume(int *p);

int main(void)
{
  int x = 1;
  int *p = &x;
  consume(p);
  return *p;
}
```

```sh
esbmc file.c --unknown-method-args-check
```

```
Violated property:
  file file.c line 8 column 3 function main
  dereference failure: invalid pointer
  CWE: CWE-416, CWE-822, CWE-824, CWE-908
```

Without the option the program verifies. Only a pointer held in a variable is
invalidated: `consume(&x)` does not make `x` invalid.

Two options take a check away instead. `--no-unlimited-scanf-check` stops
`--overflow-check` from reporting `buffer overflow on scanf` for a `%s` or `%[`
conversion with no field width. `--no-abnormal-memory-leak` limits
`--memory-leak-check` to normal termination, so memory still allocated when the
program calls `abort()` is not reported as leaked.

`--memory-leak-check` does not check for leaks when the program calls `_exit()`,
or `exit()` with no `atexit` handler registered, since the system reclaims the
memory. `--exit-memory-leak` adds the check to both.

`--conv-assert-to-assume` assumes some checks instead of asserting them, so a
path that would fail one is dropped rather than reported. It covers the checks
on a dereference through a pointer (including the bounds of the array it points
into), the checks on `free`, and the claims of `--uninitialised-vars-check`. A
bounds check on a direct `a[i]` is still asserted. A `VERIFICATION SUCCESSFUL`
under it says nothing about the dropped paths:

```c
#include <assert.h>
_Bool nondet_bool(void);
int main(void)
{
  int x;
  if (nondet_bool())
    x = 1;
  int y = x;
  assert(y == 1);
  return 0;
}
```

`esbmc file.c --uninitialised-vars-check` fails `use of uninitialized variable:
x` and `assertion y == 1`; adding `--conv-assert-to-assume` drops the path that
skips `x = 1`, and the run reports `VERIFICATION SUCCESSFUL`.

## Checking that a label is unreachable

`--error-label L` turns each statement labelled `L`, in any function, into an
assertion that fails, so a run that reaches one ends `VERIFICATION FAILED` with
the property `error label`. The program's other properties are still checked:

```c
int nondet_int(void);
int main(void)
{
  int x = nondet_int();
  if (x > 10 && x < 5)
  {
  unreachable:;
  }
  if (x == 42)
  {
  reached:;
  }
  return 0;
}
```

`--error-label unreachable` verifies this program successfully, and
`--error-label reached` fails with `x = 42` in the counterexample. ESBMC does
not check that some label is named `L`, so a misspelt label also verifies
successfully.

## Per-property results

Every verification run ends with a `** Results:` block naming each property,
grouped by file and function in source order. It is printed whatever the
strategy — plain BMC, `--incremental-bmc`, `--k-induction` — and `--result-only`
keeps it while suppressing the rest of the output (a coverage run reports its
own goals instead):

```sh
esbmc file.c --result-only
```

```
** Results:
file.c, function main
  PASSED       [main.assertion.1]  line 5  A1
  FAILED       [main.assertion.2]  line 6  A2

** 1 of 2 properties failed, 1 passed

VERIFICATION FAILED
```

A property is reported `NOT CHECKED` rather than `PASSED` when the run never
separated it. A default run stops at the first violation, so the properties
after it were never decided, and saying they passed would be wrong:

```
  PASSED       [main.assertion.1]  line 5  addition commutes
  FAILED       [main.assertion.2]  line 8  a is not one
  NOT CHECKED  [main.assertion.3]  line 9  a is not two

** 1 of 3 properties failed, 1 passed, 1 not checked
   (this mode stops at the first violation; use --multi-property for a verdict on every property)
```

Adding `--multi-property` decides all three, and appends the solver and its
decision-procedure time to the summary.

A claim that no path reaches within the bound is left out of the table by
default. `--report-unreached-claims` lists each one as passed, marks it
`(never reached)` and counts it in the summary, so an assertion that is dead
under the bound is not mistaken for a proved one
([#8875](https://github.com/esbmc/esbmc/pull/8875)). Under `--incremental-bmc`
or `--k-induction` a larger k may still reach the claim, so it is listed as
passed only once the run proves the program:

```
  PASSED       [main.assertion.1]  line 6  assertion 0 (never reached)
  PASSED       [main.assertion.2]  line 7  assertion x == 0

** 0 of 2 properties failed, 2 passed (1 never reached)
```

Each id has the form `<function>.<class>.<n>`, numbered per function and
property class in source order. `--claim N` checks only the claim that
`--show-claims` lists as `Claim N`, and the table names it by the id it has in
a full run ([#11278](https://github.com/esbmc/esbmc/pull/11278)). The two
numberings differ, since `--show-claims` counts every claim: `--claim 3` can
report `[main.division-by-zero.1]`.

A check that already simplifies to true is dropped before it becomes a claim:
in `int a[2]; a[1] = 0;` the index is in bounds, so `--show-claims` lists
nothing. `--all-claims` keeps such checks, and the table then reports them as
passed:

```
  PASSED       [main.array-bounds-violated.1]  line 4  array bounds violated: array `a' lower bound
```

## Exit status

| Status | Meaning |
|---|---|
| 0 | `VERIFICATION SUCCESSFUL` or `VERIFICATION UNKNOWN`; also a coverage run, and an option that prints and stops, such as `--show-claims`, `--show-loops` or `--goto2c` ([#12309](https://github.com/esbmc/esbmc/pull/12309)) |
| 1 | `VERIFICATION FAILED`; also an option combination ESBMC refuses once it has read the program, such as `--proof-cache` without `--multi-property` or a `--k-step` not smaller than `--max-k-step` |
| 6 | the input could not be opened or parsed (`PARSING ERROR`) |
| 7 | `--claim N` names no claim |
| 64 | invalid command line, such as an unknown option |
| 70 | internal error: an exception escaped ESBMC |

Status 0 does not mean that the program was verified: `VERIFICATION UNKNOWN`
exits 0 too. A script that needs a proof must read the verdict line.

## Showing the calls behind a violation

`--show-stacktrace` prints the call stack at the violated property, below
the property's description, so those lines read the same as without it.
`--show-funccall-trace` instead prints every function call on the
counterexample path, in the order the calls were made, including calls that had
already returned:

```c
#include <assert.h>
int nondet_int(void);
int g;
void setup(int v) { g = v; }
void check(void) { assert(g != 3); }
int main(void)
{
  setup(nondet_int());
  check();
  return 0;
}
```

```sh
esbmc file.c --show-funccall-trace
```

```
Violated property:
  file file.c line 5 column 20 function check
  assertion g != 3
  !((_Bool)((signed long int)(!(g != 3))))
Function call trace:
  main at file file.c line 6 column 1
  setup at file file.c line 8 column 3 function main
  check at file file.c line 9 column 3 function main
```

When the violated property lies inside one of ESBMC's operational models, the
counterexample also names the innermost call site in your code
([#11603](https://github.com/esbmc/esbmc/pull/11603)):

```
Violated property:
  file /esbmc-vfs/libc/library/string.c line 406 column 3 function memset
  called from file file.c line 4 column 32 function clear_state
  dereference failure: memset of memory segment of size 4 with 8 bytes
  CWE: CWE-120, CWE-125, CWE-787
```

Two options shorten the counterexample. `--cex-only` prints only the state
with the violated property, without the assignments that lead to it.
`--simplify-trace` drops assignments to variables that do not come from the
input files and heads each state with `file F line N function f` only.
`--compact-trace`, despite its name, lengthens it: it is the same as
`--no-slice`, which turns off slicing, so the trace keeps every assignment on
the path, including those the violated property does not depend on.

`--show-call-sites` lists every call in the GOTO program, one per line as
`caller -> callee(arguments) [file:line]`, including the calls inside ESBMC's
operational models, and stops without verifying.

## Keeping a variable in the counterexample

Slicing drops every assignment that the checked properties do not depend on,
and the counterexample leaves those out too. `--no-slice-name` keeps one
variable's assignments while the rest is still sliced. It takes the symbol id
that `--symbol-table-only` prints after `Symbol......:`. For `sl.c`:

```c
#include <assert.h>

int main()
{
  int debug = 42;
  int x = 1;
  assert(x == 2);
  return 0;
}
```

```sh
esbmc sl.c --no-slice-name 'c:sl.c@36@F@main@debug'
```

Without the option the counterexample holds only the violated assertion; with
it, a state before that records the assignment:

```
State 1 file sl.c line 5 column 3 function main thread 0
----------------------------------------------------
  debug = 42 (00000000 00000000 00000000 00101010)
```

A global's id is `c:@NAME`. A local's id holds the file name and the byte offset
of its declaration, so it changes when the file is edited. Marking the
declaration keeps working after edits:

```c
int debug __attribute__((annotate("__ESBMC_no_slice"))) = 42;
```

`--no-slice-id` keeps a single SSA version of a variable instead: its symbol id
followed by the suffix that `--program-only` prints, such as
`'c:sl.c@36@F@main@debug?1!0&0#1'` for `debug?1!0&0#1 == 42`. Both options can
be given more than once.

## Bounding the stack

```sh
esbmc file.c --stack-limit 8192
esbmc file.c --total-stack-limit 65536
```

`--stack-limit` bounds a *single* stack frame, so a deep recursion whose
individual frames each fit never trips it. `--total-stack-limit` bounds the
combined size of all live frames instead, which is what a real stack budget
constrains. ESBMC's own operational models are excluded from the total, so the
bound stays calibratable against the program's own frames.

Both bounds are given in **bits**, not bytes. The total is accounted per
symbolic path at declaration points, and over-approximates for spawned threads.
A violation names the declaration that crossed the bound:

```
Total stack limit property was violated when declaring buf
```

Both count declared objects, including the caller's temporary for a returned
value, as if the callee built that value in place. `--no-return-value-opt` also
adds the returned value to the frame at each `return` and checks the bound
there. With `--stack-limit 1000`:

```c
struct big { char data[64]; }; /* 512 bits */

struct big make(void)
{
  struct big b = {0};
  return b;
}

int main(void)
{
  make();
  return 0;
}
```

passes on its own; with `--no-return-value-opt` the `return b;` takes `make`'s
frame to 1024 bits and fails (`[make.assertion.2] line 6 Stack limit property
was violated`).

## Limiting ESBMC's memory

```sh
esbmc file.c --memlimit 2g
```

`--memlimit` caps the memory ESBMC itself may use, so a run that would exhaust
the machine stops with `ERROR: Out of memory` instead. The value takes a suffix
`b`, `k`, `m` or `g`; a bare number is in megabytes, and any other suffix stops
the run with `ERROR: Unrecognized memlimit suffix`. ESBMC applies it as the
process's data-segment limit (`RLIMIT_DATA`). ESBMC does not support it on
Windows (`Can't memlimit on Windows, sorry`), and macOS refuses every value:

```
Couldn't set memory limit: Invalid argument
```

After a bad suffix or a refused limit, ESBMC exits with status 1 instead of
verifying.

## Copying a `realloc` of symbolic size

ESBMC copies the old block into the new one whole, whatever its size. For
memory from `malloc`, whose elements are bytes, this also holds when the size is
not a constant, so the following program verifies:

```c
#include <assert.h>
#include <stdlib.h>

int main()
{
  size_t n, i;
  __ESBMC_assume(n >= 1 && n < 1000000 && i < n);
  int *p = malloc(n * sizeof(int));
  if (!p)
    return 0;
  p[i] = 7;
  int *q = realloc(p, (n + 1) * sizeof(int));
  if (q)
    assert(q[i] == 7);
  return 0;
}
```

When the size is not a constant, ESBMC copies at most 128 elements, and leaves
the rest of the new block unconstrained, if the elements are not integers, as for
a typed allocation in a goto binary, or if the solver is not Bitwuzla, Z3 or
cvc5, or `--array-flattener` is set.
`--max-symbolic-realloc-copy N` raises or lowers that bound. A larger bound adds
a guarded copy per element to the formula.

## Multiple Property Verification

```sh
esbmc file.c --multi-property
```

By default ESBMC stops at the first violated property. Under
`--multi-property` it decides every claim within the bound and reports each
violation, so a run can find several bugs; like any bounded run, it finds
none that needs more iterations than were unwound. Relevant options:

- `--multi-property` — verify all claims of the current bound (also activates `--no-remove-unreachable`).
- `--multi-fail-fast N` — stop after the first `N` violations.
- `--multi-property-interleavings N` — for concurrent programs, keep exploring thread interleavings after a violation until `N` consecutive ones reach a verdict on no new property (default 100, must be positive).
- `--keep-verified-claims` — do not skip verified claims (assertions inside a loop body are then re-verified during unwinding).
- `--all-witnesses` — after a property is violated, enumerate further inputs that also violate it (implies `--multi-property`; see below).
- `--max-witnesses N` — cap witnesses per property (default 16; 0 = unlimited).
- `--full-traces` — print every trace state per witness instead of the 50 nearest the failure (only meaningful with `--all-witnesses`).
- `--parallel-solving`: solve the VCCs in parallel on a bounded pool of worker threads (implies `--multi-property`). It cannot be combined with `--smt-during-symex` or the flags that imply it (`--smt-thread-guard`, `--smt-symex-guard`, `--smt-symex-assert`, `--smt-symex-assume`); ESBMC stops with an error instead.
- `--parallel-solving-threads N` — solve at most `N` VCCs at once under `--parallel-solving`. The default is one per CPU the process may run on, which on Linux follows its CPU affinity mask (as set by `taskset` or BenchExec) but not a cgroup CPU quota; a value below 1 means 1. Each worker holds its own solver, so fewer threads use less memory ([#11047](https://github.com/esbmc/esbmc/pull/11047), [#11064](https://github.com/esbmc/esbmc/pull/11064)).

A claim the solver never decided (an error, or a formula handed off without an
answer under `--smt-formula-only`) never counts toward
`VERIFICATION SUCCESSFUL`; a solver error additionally names the claim it failed
on.

Verdicts accumulate across the whole run and each property is reported exactly
once at the end, with *failed* dominating *unknown* dominating *passed* — so a
property discharged under one schedule and violated under another is reported as
violated rather than printing contradictory lines. For a concurrent program,
exploration continues past the first violation until
`--multi-property-interleavings` consecutive interleavings decide nothing new; a
run that stops early states that its report is partial.

### Under the verification strategies

`--multi-property` works with plain BMC and with the k-step strategies; two
strategies reject it:

| Strategy | Per-property result |
|---|---|
| `--unwind N` | Every violated claim `FAILED`, the rest `PASSED` |
| `--k-induction`, `--incremental-bmc` | `FAILED` at the k where a base case finds the violation, `PASSED` once the forward condition (or, under `--k-induction`, the inductive step) proves the remaining claims, `UNKNOWN` if neither happens by `--max-k-step` |
| `--falsification` | `FAILED` as above; nothing is proved, so a claim not violated by `--max-k-step` is `UNKNOWN` |
| `--k-induction-parallel` (except with `--termination`), `--falsify-context-bound` | Rejected with an error |

This holds whether `--multi-property` is given or implied by
`--parallel-solving` or `--all-witnesses`. Under a k-step strategy the run
keeps going past a violation and prints one table at the end, with property ids
that stay the same across k. Running out of k steps after a violation was
recorded ends `VERIFICATION FAILED` ([#7913](https://github.com/esbmc/esbmc/pull/7913));
a run that neither violated nor proved anything ends `VERIFICATION UNKNOWN`.
`--falsification` does not stop after a violation, because a larger k can raise
claims that no smaller k did; with `--unlimited-k-steps` it runs until killed
and prints no table, so give it `--max-k-step`.

`--multi-stop-at-violation` ends a k-step run at the first k with a violated
property instead. Every property violated at that k is reported, and a claim no
k up to it reached is listed `UNKNOWN`
([#12548](https://github.com/esbmc/esbmc/pull/12548)). It has an effect only
with `--multi-property`; the default for a Kani goto-binary sets both. In this
loop, `early` fails at k = 3 and `deep` only at k = 6:

```c
_Bool nondet_bool(void);

int main(void)
{
  unsigned x = 0;
  while (nondet_bool())
  {
    x = x + 1;
    __ESBMC_assert(x < 3, "early: x stays below 3");
    if (x == 6)
      __ESBMC_assert(0, "deep: reached only after six iterations");
  }
  return 0;
}
```

```
$ esbmc main.c --k-induction --max-k-step 8 --multi-property --multi-stop-at-violation
  FAILED       [main.assertion.1]  line  9  early: x stays below 3
  UNKNOWN      [main.assertion.2]  line 11  deep: reached only after six iterations
VERIFICATION FAILED
```

Without `--multi-stop-at-violation`, the run goes on to k = 7 and reports both
claims `FAILED`.

Two assertions at the same position with the same description, such as the two
bound checks of `a[i] + a[j]`, get one row each, and rows that would otherwise
read the same end with their condition, e.g. `[(signed long int)j < 4]`
([#7923](https://github.com/esbmc/esbmc/pull/7923)). The dereference checks of
two pointers, such as those of `*p + *q`, end with the pointer, e.g. `[p]`. Two
other claims of one kind that symbolic execution raises at one instruction still
share a row ([#7900](https://github.com/esbmc/esbmc/discussions/7900)).

### Enumerating all violating inputs

```sh
esbmc file.c --all-witnesses
esbmc file.c --all-witnesses --max-witnesses 4
```

By default `--multi-property` reports a single counterexample per failing
property. `--all-witnesses` instead enumerates *distinct concrete input vectors*
that violate the same property, until the set is exhausted (UNSAT) or the
`--max-witnesses` cap is reached — useful for fault localisation, test-case
mining, and characterising the failing-input sub-domain.

```c
#include <assert.h>
int main(void) {
  int x;                 // nondet
  if (x > 0) x--; else x++;
  assert(x != 0);        // violated by x == 1 AND x == -1
  return 0;
}
```

`esbmc file.c --all-witnesses` reports both witnesses:

```
[Counterexamples - 2 witnesses]

  Inputs by witness:
    #1 : [0] = -1
    #2 : [0] = 1

  ┌─ Witness 1 of 2 ─────────────────────────────
  │  Inputs : [0] = -1
  │  Trace  :
  │    ...
  └──────────────────────────────────────────────

  ┌─ Witness 2 of 2 ─────────────────────────────
  │  Inputs : [0] = 1
  │  Trace  :
  │    ...
  └──────────────────────────────────────────────

Summary: 2 distinct input tuples violate this property (enumeration stopped: UNSAT after 2 witnesses)
```

Internally the same SMT instance is re-solved with a blocking clause over the
nondet input symbols, so enumerating *N* witnesses is much cheaper than running
ESBMC *N* times. Floating-point inputs are handled specially (the NaN
equivalence class is excluded as a whole; other values use bit-pattern equality,
so `+0` and `-0` are distinct). The footer states why enumeration stopped; only
*UNSAT after N* means the witness set is complete.

The inputs include a nondet value that reaches the claim only through an
assumption, assertion or branch guard on the trace outside library code, such as
an array element or
struct member whose store symbolic execution sliced away
([#10927](https://github.com/esbmc/esbmc/pull/10927)). An array or struct input
is blocked element by element, and a multi-dimensional array is printed by rows,
e.g. `[0] = { { 0, 1, 2 }, { 10, 11, 12 } }`. Where the solver cannot return
the whole value, ESBMC warns that the model value is incomplete and shows the
rest as zero; witnesses that differ only there may repeat
([#11267](https://github.com/esbmc/esbmc/pull/11267)). For an array of more than
2^17 elements, or one with a size that is not a constant, such as `char a[n]`,
only the elements the program reads are shown, e.g. `[0] =
ARRAY_OF(0) WITH [549755813888:=5]`, and inputs that differ only in the others
count as one.

**Implementation notes.** Blocking clauses are scoped to a single SMT context
frame (`push_ctx`/`pop_ctx`) per claim, so the feature is safe under
`--smt-during-symex` and does not leak between claims. Under `--multi-property`
each counterexample gets a witness id `<phase>-k<K>-<N>` — `<phase>` is the
verification phase (`base`/`fwd`/`bmc`), `<K>` the unwind bound, and `<N>` a
decimal increasing from zero — and the machine-readable artifacts are named
after it, one file per witness: `--cex-output`, `--witness-output-graphml` and
`--witness-output-yaml` prefix the file name with `<id>-`,
`--generate-testcase` writes `testcase-<id>.xml` and `--generate-html-report`
writes `report-<id>.html`. `--generate-json-report` instead appends one entry
per witness to `report.json` in the current directory, with the witness id in
its `id` field (`"1"` outside `--multi-property`)
([#11299](https://github.com/esbmc/esbmc/pull/11299)); an existing,
well-formed `report.json` is appended to, not replaced. The append is
serialised, so no
entry is lost under `--parallel-solving`, although entries then appear in the
order the claims finish ([#11155](https://github.com/esbmc/esbmc/pull/11155)).
Counterexamples found in different k-induction phases or k-steps do not
overwrite each other. Enumeration is skipped during the
inductive step of k-induction (a SAT result there means UNKNOWN, not a real
counterexample).

**Reading a multi-witness report.** Every witness's inputs are collected in the
`Inputs by witness:` block under the header, before the first trace, since that
is what differs between them; if the list was cut short by `--max-witnesses`,
the header says so rather than leaving it to the footer. Each trace is then
truncated to the 50 states nearest the failure, with a count of what was
dropped — pass `--full-traces` for the whole trace. If you only need the
violating inputs, that first block is usually enough, and the machine-readable
per-witness files give the full data without the noise.

Formally this is *bounded projected model enumeration* for a fixed property: the
blocking-clause loop from SAT all-solutions algorithms, lifted to SMT and
projected onto the nondet input symbols. See McMillan, *Applying SAT Methods in
Unbounded Symbolic Model Checking*, CAV 2002
([doi](https://doi.org/10.1007/3-540-45657-0_19)), and Grumberg, Schuster,
Yadgar, *Memory Efficient All-Solutions SAT Solver and Its Application for
Reachability Analysis*, FMCAD 2004
([doi](https://doi.org/10.1007/978-3-540-30494-4_20)). It complements
dynamic-symbolic-execution test generation (KLEE, DART, SAGE), which varies the
path condition to maximise coverage; `--all-witnesses` instead fixes the failure
path and enumerates input vectors on it.

## Suppressing assertions inside the operational models

```sh
esbmc file.c --no-library-assertions
```

ESBMC's operational models assert their own API preconditions (for example
`"Sem is not initialized"`). `--no-library-assertions` drops those claims while
keeping every assertion in the program under verification — useful when a model
precondition is deliberately violated in code you do not own.

It hides genuine API misuse the models report, so it is off by default. It also
leaves the checks ESBMC *generates* inside model code (those are controlled by
`--no-standard-checks`), renumbers `--claim` indices, and is unsupported for
Python.

## Writing the output to a file

`--file-output FILE` writes ESBMC's messages to `FILE` instead of the terminal.
This includes what the clang frontend prints, such as compiler warnings and the
`-v` output shown under `--verbosity clang:9`. A path that cannot be opened is
reported as `ERROR: Cannot open FILE` and the run stops
([#10781](https://github.com/esbmc/esbmc/pull/10781)).

## Printing statistics

```sh
esbmc file.c --statistics
```

`--statistics` prints counts about the run, one per line, so a tool such as
BenchExec can read them from the log
([#700](https://github.com/esbmc/esbmc/issues/700)):

```
GOTO loops (user): 1
GOTO loops (library): 2
```

A loop is a backwards `GOTO`, the definition `--show-loops` uses. `library`
counts the loops in ESBMC's operational models and the loops with no source
file, such as the one in the entry point of a JBMC goto-binary. `user` counts
the rest. That includes library code a `--binary` input brings with it, since
its paths are the producer's and ESBMC cannot tell it from the program. The
count is taken from the GOTO program as generated, before any later pass
transforms it, so it includes loops in functions that are never called.
`--statistics` cannot be combined with `--k-induction-parallel`.

## Printing the intermediate representations

Each stage of the pipeline can be printed. The `-only` form prints it and
stops; the `-too` form prints it and then verifies the program as usual:

| Stage | Print and stop | Print and verify |
|---|---|---|
| Clang parse tree | `--parse-tree-only` | `--parse-tree-too` |
| Symbol table | `--symbol-table-only` | `--symbol-table-too` |
| GOTO program | `--goto-functions-only` | `--goto-functions-too` |
| SSA program after symbolic execution and slicing | `--program-only` | `--program-too` |
| SMT formula | `--smt-formula-only` | `--smt-formula-too` |

The SSA program lists one numbered constraint per step, each under the GOTO
instruction number and source location it came from. Two options add to it:

- `--ssa-sliced` also prints the steps the slicer removed.
- `--ssa-symbol-table` prints the symbol table before the constraints.

`--smt-model` prints the model the solver returns when it finds a violation,
for the solvers that support it, as SMT-LIB `define-fun` lines.

`--show-vcc` prints the verification conditions that remain after
simplification and stops before the solver runs. Each is listed under its
claim's location and description: the constraints it depends on, numbered
`{-1}`, `{-2}`, and so on, then a line of dashes and the claim itself as `{1}`:

```
file main.c line 10 column 3 function main
assertion *p == 7
{-1} alloc&0#1 == ARRAY_OF(0)
...
|--------------------------
{1} execution_statet::\guard_exec?0!0 => ...
```

Three more views of the GOTO program print and stop:

- `--dump-goto-cfg` writes the control-flow graph of every function to a
  Graphviz file, `cfg_<function id>.dot`, in the current directory.
- `--show-goto-value-sets` prints the points-to sets that the value-set
  analysis computes at each GOTO instruction.
- `--show-ileave-points` prints the instructions that access a global
  variable, which are the points where threads can interleave.

Before verifying, ESBMC removes the GOTO instructions that do nothing: each
`SKIP`, such as the one an empty statement leaves, and each jump to the next
instruction, such as a `break` at the end of a loop body. `--no-remove-no-op`
keeps them. For this program, `--goto-functions-only` prints 6 instructions in
`main`; with `--no-remove-no-op` it prints 11, four `SKIP`s and the `GOTO` of
the `break` among them:

```c
int main()
{
  int x = 0;
  if (x)
    ;
  for (;;)
    break;
  return x;
}
```

## Tracing symbolic execution and encoding

These options print each step as it happens, so the output is large even for a
small program:

| Option | Prints |
|---|---|
| `--symex-trace` | each GOTO instruction as symbolic execution runs it |
| `--show-symex-value-sets` | the same, each instruction preceded by the value sets that hold before it runs |
| `--symex-ssa-trace` | each SSA step as symbolic execution creates it; a debug message of the `ssa` module, so it needs `--verbosity ssa:9` |
| `--ssa-trace` | each SSA step as it is encoded |
| `--ssa-smt-trace` | the SMT-LIB term encoded for each step |

`--ssa-guards` adds each step's guard (`Guard: ...`) to the steps that
`--ssa-trace` and `--symex-ssa-trace` print.

A long solver call prints nothing until it returns. `--enable-keep-alive`
prints `Solver is still solving... Total Time: Ns` every 60 seconds while the
solver runs, and `--keep-alive-interval N` changes the period to `N` seconds.

## Debugging ESBMC itself

These options help when working on ESBMC rather than on the program under
verification:

| Option | Effect |
|---|---|
| `--double-assign-check` | after symbolic execution, check that no SSA name is assigned twice; a duplicate stops the run with an internal error |
| `--check-guard-subsumption` | turn every branch decision that symbolic execution takes from the path guard into a claim (`path-guard subsumption decision holds`), so the solver checks it and a wrong decision fails with a trace |
| `--abort-on-recursion` | call `abort()` when symbolic execution enters a recursive call, to stop there under a debugger |
| `--break-at N` | raise a debugger trap when symbolic execution reaches GOTO instruction `N`, the number `--goto-functions-only` prints; on x86 and x86-64 outside Windows only, elsewhere ESBMC aborts with an error |
| `--enable-core-dump` | allow a core dump on a crash; ESBMC otherwise sets the core size limit to 0 (not on Windows) |
| `--non-supported-models-as-zero` | when a value of the counterexample cannot be read from the solver, warn and use 0 instead of stopping |
| `--no-goto-merge` | stop with an error when, after a context switch, two paths would be merged at the same instruction |
| `--memstats` | print `/proc/self/status` at the end of the run (Linux only) |
| `--z3-debug` | with `--z3`, log every Z3 API call to `z3.log`, or to the file `--z3-debug-dump-file` names, and write the formula in SMT-LIB to `log.smt2`, or to the file `--z3-debug-smt-file` names |

### Inspecting values in a debugger

A debugger shows most of ESBMC's data as addresses. An IRep2 expression or type
(`expr2tc`, `type2tc`) is a reference-counted handle whose only member, `ptr_`,
points to the node. An `irept` (`exprt`, `typet`, `codet`) also keeps its
contents behind a reference-counted pointer. To see the contents, call the
printing methods from the debugger. The `call` and `p` commands below are
spelled the same in gdb and lldb:

| Object | Command | Shows |
|---|---|---|
| `expr2tc e` or `type2tc t` | `call e.ptr_->dump()` | the node's kind, one `* field : value` line per field and, for an expression, its type |
| | `p e.ptr_->pretty(0)` | the same text, returned as a `std::string` |
| an `irept` `x` | `call x.dump()`, `p x.pretty(0)` | the irep's id, then its named and numbered subtrees |

- Go through `ptr_` rather than calling `e->dump()`. If the node is shared,
  the non-const `->` of a handle copies it first.
- A debugger does not fill in default arguments, so give `pretty` its indent
  (`0`).
- `dump()` prints at the status level of ESBMC's log, so it prints nothing if
  `--verbosity` is set below the default.
- In a build without `NDEBUG`, such as `-DCMAKE_BUILD_TYPE=Debug`, the IRep2,
  `symbolt` and `contextt` `dump()` methods are marked `used`, so the linker
  keeps them even where no code calls them.

`symbolt`, the symbol table (`contextt`), `goto_programt` and its instructions,
`value_sett` and `guard2tc` also have a `dump()`.

To stop at a given point in symbolic execution:

1. Run `--goto-functions-only` with the same options and note the number `N`
   on the `// N` line above the instruction.
2. Run ESBMC under the debugger with `--break-at N` added. It traps every time
   symbolic execution reaches that instruction. `--break-at 0` sets no trap.
3. Go `up` to the frame `execution_statet::symex_step` and call
   `instruction.dump()`, `state.value_set.dump()` and `state.guard.dump()`.
   They show the instruction, the points-to sets and the path guard.

The trap is an `int3` instruction, so it works only on x86 and x86-64 outside
Windows. Elsewhere ESBMC prints `Can't trap on this platform, sorry` and calls
`abort()`. A debugger still stops there, but the run cannot continue.

## When an option value swallows another option

`boost::program_options` takes the next token as a value-taking option's value,
whatever it looks like, so `--witness-output --show-loops` makes
`"--show-loops"` the witness path: the swallowed option never runs and the
witness is written to files named `--show-loops.graphml` and
`--show-loops.yml`. ESBMC still does this, but warns when an option value names
a registered option, on the command line and in `ESBMC_OPTS` alike
([#7538](https://github.com/esbmc/esbmc/pull/7538)):

```
WARNING: '--witness-output' takes a value, so '--show-loops' was read as that value rather than as an option
```

A bare `-` (stdout) is not treated as a match.

## Printing the version

`--version` prints the version line and exits:

```
ESBMC version 8.9.0 64-bit aarch64 macos
```

`--git-hash` prints the target, then the commit ESBMC was built from, with the
build time and the user and host that built it, and then the same version line:

```
Target: 64-bit little-endian aarch64-unknown-macos with esbmclibc
ESBMC built from  6ce00a736dedddcdb6c2cd4c9714608588de61b3 2026-12-22 21:51:16.775556 by <user>@<host>
ESBMC version 8.9.0 64-bit aarch64 macos
```

## When ESBMC itself crashes

A SIGSEGV or SIGBUS inside ESBMC is an internal error, not a verification
result, and is reported as one rather than leaving the exit status as its only
trace:

```
ESBMC caught SIGSEGV: this is an internal error, not a verification result.
Re-run with --segfault-handler for a backtrace.
Please report it at https://github.com/esbmc/esbmc/issues
```

The report needs no flag and runs on an alternate signal stack, so a crash from
stack exhaustion is reported too. A handler installed by another component is
left alone, so an AddressSanitizer build keeps its own report.
`--segfault-handler` replaces this reporter with one that prints a backtrace
and the process memory map, also covers `SIGABRT`, and is installed even when
another handler is present.

## Supported SMT backends {#smt-backends}

ESBMC integrates several SMT solvers directly via their APIs, and on Unix can
also drive an external solver process, either interactively over a pipe or in
one-shot batch mode:

| Backend | Option |
|---|---|
| Bitwuzla | `--bitwuzla` (default) |
| Boolector | `--boolector` |
| Z3 | `--z3` |
| MathSAT | `--mathsat` |
| CVC4 | `--cvc4` (or `--cvc`) |
| CVC5 | `--cvc5` |
| Yices | `--yices` |
| SMTLIB | `--smtlib --smtlib-solver-prog CMD` |
| Bitwuzllob | `--bitwuzllob` |
| NeuroSym | `--neurosym` |

A backend works only if it was built into the binary: `--list-solvers` prints
the ones a binary has, and [SMT solvers](/docs/setup#smt-solvers) lists them for
each release archive. Only the SMTLIB, Bitwuzllob and NeuroSym backends run an
external program; the others never use a solver executable on `PATH`.

Bitwuzllob and NeuroSym are one-shot subprocess backends: ESBMC renders the
formula to an SMT-LIB2 file and runs an external program on it in batch mode —
`mallob` in mono mode (Bitwuzla on the massively parallel Mallob platform) for
Bitwuzllob, and the NeuroSym neural-guided solver (GAN with Z3 fallback,
QF_BV only) for NeuroSym. The external command is set with
`--bitwuzllob-prog CMD` / `--neurosym-prog CMD` (every `%f` is replaced by the
formula file), and counterexamples are reconstructed by a local interactive
SMT-LIB2 solver given via `--bitwuzllob-model-prog CMD` /
`--neurosym-model-prog CMD` (e.g. `"z3 -in"`). Neither backend is ever picked
implicitly, and NeuroSym rejects `--ir` and incremental strategies.

`--bitwuzla-opt name=value` passes an option to Bitwuzla, spelled as on
Bitwuzla's command line without the leading dashes, e.g.
`--bitwuzla-opt rewrite-level=1`. It may be repeated, and an option Bitwuzla
does not recognise is reported as a Bitwuzla error
([#8655](https://github.com/esbmc/esbmc/pull/8655)).

`--z3-opt name=value` does the same for Z3's solver parameters, e.g.
`--z3 --z3-opt relevancy=2`. It is applied after ESBMC's own defaults
(`relevancy=0`, `model=true`, `proof=false`), so it can override them, and a
parameter Z3 does not recognise is reported as a Z3 error.

`--smt-symex-probe-time-limit ms` gives each solver check that symbolic
execution makes under `--smt-thread-guard`, `--smt-symex-guard`,
`--smt-symex-assert` or `--smt-symex-assume` at most `ms` milliseconds. A check
that runs out of time keeps both of its outcomes, as one the solver cannot
decide does, so only its pruning is lost; the final check has no such limit.
Bitwuzla and Z3 apply it, and the other backends ignore it. A time limit given
with `--bitwuzla-opt` or `--z3-opt` still applies to every check. The option is
off by default ([#12432](https://github.com/esbmc/esbmc/issues/12432)).

Floating-point arithmetic is encoded with the SMT floating-point theory
(`fp.add`, `fp.lt`, …) on every backend that offers it — Bitwuzla, Z3, MathSAT,
CVC4/CVC5 — and lowered to bit-vectors elsewhere. `--fp2bv` forces the
bit-vector lowering on any backend, which is the encoding to reach for when a
property depends on the sign of a NaN: the theory cannot represent it
([#7021](https://github.com/esbmc/esbmc/issues/7021)). `fmod`, `remainder` and
`remquo` are always lowered through a bit-vector round-trip, since the theory's
`fp.rem` is far slower to solve. When reachable code uses a floating-point
format the selected solver cannot build natively, such as the 96-bit
`long double` of `--32 --i386-linux` under Bitwuzla, ESBMC switches that run to
the bit-vector lowering and says so:

```
The program uses a floating-point format bitwuzla does not support natively; encoding floating-point as bit-vectors
```

Structs, including the object-and-offset pair that represents a pointer, are
encoded as the solver's own datatypes on Z3 and Yices, which `--smt-formula-only`
shows as `declare-datatypes`; every other backend flattens each struct into
bit-vectors. Two options pick the flattening on any backend:

- `--tuple-node-flattener` uses the default flattening, so on Z3 the
  `declare-datatypes` lines disappear.
- `--tuple-sym-flattener` declares a symbol for each field instead, such as
  `smt_conv::tuple_create::0.start`; when both options are given, the node
  flattener is used.

Arrays use the solver's array theory. `--array-flattener` replaces it with
ESBMC's own array encoding.

An alternative default solver can be set with `--default-solver SOLVER` (the
name without the `--`), which suits a shell alias or the `ESBMC_OPTS`
environment variable. The `CMD` for the SMTLIB backend is interpreted by the
shell, so it can include options or chain commands (the tools must be on
`PATH`):

- `boolector --incremental`
- `z3 -in`
- `tee formula.smt2 | z3 -in | tee output.txt`
- `yices-smt2 --incremental`
- `cvc5 -L smt2 -m`

Remember to quote the `CMD` string when invoking ESBMC.

A backend that cannot decide a goal says so rather than ending the run without a
verdict. Z3 solves a goal in pure bit-vector logic with its `qfbv` tactic
([#12502](https://github.com/esbmc/esbmc/pull/12502)) and any other goal with
its `smt` tactic. Under the integer/real encoding (`--ir`, `--ir-ieee`) `smt`
is incomplete for nonlinear real arithmetic, so the tactic chain falls back to
`qfnra-nlsat` on exactly the goals `smt` abandoned, and declines anything
outside QF_NRA. Bitwuzla returns a query term unchanged when evaluating it would
need a quantifier it never registered; that is reported as an unknown value, as
the Z3 backend already did.

### Symmetry breaking

Symmetric formulas — most often a running maximum or minimum folded over an
uninitialised array — make the backend solver enumerate equivalent case splits.
ESBMC recognises those max/min folds and asserts the redundant bounds they imply
before solving, which cuts the search. This is **on by default**; pass
`--no-symmetry-breaking` to disable it if the extra constraints hurt on a
particular benchmark.
