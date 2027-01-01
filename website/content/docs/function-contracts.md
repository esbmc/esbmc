---
title: "Function Contracts"
date: 2026-04-08T00:00:00Z
draft: false
weight: 5
---

Function contracts let you state what a function requires from its callers and
what it promises to deliver — as machine-checkable annotations rather than prose
comments. ESBMC uses these annotations in two ways: to **verify** that a
function's implementation lives up to its promise, and to **replace** a function
call with its promise so that callers can be verified without re-analyzing the
function body.

## Your first contract

Suppose you have a function that increments a counter:

```c
int counter = 0;

void increment(void) {
    counter++;
}
```

You believe `counter` increases by exactly one each time. Turn that belief into
a contract:

```c
int counter = 0;

void increment(void) {
    __ESBMC_requires(counter >= 0);
    __ESBMC_ensures(counter == __ESBMC_old(counter) + 1);

    counter++;
}
```

Two new lines appeared:

- `__ESBMC_requires(cond)` — the **pre-condition**: what the caller must
  guarantee before calling this function.
- `__ESBMC_ensures(cond)` — the **post-condition**: what the function guarantees
  when it returns.

Now ask ESBMC to check whether the implementation satisfies the contract:

```bash
esbmc file.c --enforce-contract increment --function increment
```

The `--function increment` flag tells ESBMC to start verification at `increment`
instead of `main`. ESBMC will treat every parameter and every global variable as
an arbitrary value (subject to the `requires` constraint) and then check that
`ensures` holds after the body runs.

{{< callout type="info" >}} Always pair `--enforce-contract func` with
`--function func`. Without it, ESBMC follows the call chain from `main`, which
limits the range of inputs the function is tested against. If `main` never
calls `func`, nothing is checked and the run reports `VERIFICATION SUCCESSFUL`
whatever the body does. ESBMC warns when it can see that `main` makes no direct
call to `func` (it stays silent when an indirect call leaves this open):

```
WARNING: --enforce-contract: 'increment' is never called from 'main', so its
contract is checked nowhere and this run verifies it vacuously; add --function
increment to check it on its own
```
{{< /callout >}}

### Referring to the return value

When a function returns a value, use `__ESBMC_return_value` inside `ensures`:

```c
#include <limits.h>

int add_one(int n) {
    __ESBMC_requires(n < INT_MAX);
    __ESBMC_ensures(__ESBMC_return_value == n + 1);

    return n + 1;
}
```

In C++ `__ESBMC_return_value` has the function's return type, so an `ensures`
can compare a returned pointer (`__ESBMC_return_value == &g`) or read a member
of a returned struct (`__ESBMC_return_value.x`).

### Capturing the value at entry: `__ESBMC_old`

The counter example above used `__ESBMC_old(counter)`. This captures the value
of an expression _at the moment the function was called_ — before the body runs.
It is only meaningful inside `ensures`.

Without `__ESBMC_old`, writing `counter == counter + 1` would be a tautology
(the left and right `counter` both refer to the post-call value). With it, you
can say "the post-call value is one more than the pre-call value":

```c
__ESBMC_ensures(counter == __ESBMC_old(counter) + 1);
```

`__ESBMC_old` works on any expression: a global variable, a field of a struct,
or a value reachable through a pointer. On an array, `__ESBMC_old(a)` copies
the whole array, so `__ESBMC_old(a)[1]` is the entry value of `a[1]`; the same
holds for an array reached through a cast pointer, as in
`__ESBMC_old(*(uint8_t (*)[4])c)[1]`
([#12318](https://github.com/esbmc/esbmc/pull/12318)).

It also works under a quantifier, as `__ESBMC_old(r->coeffs[j])` inside an
`__ESBMC_forall` over `j`. A quantified index cannot be snapshotted one element
at a time — the snapshot is taken once, before the body runs, while `j` still
ranges — so the whole region is copied at entry and indexed afterwards. An array
wrapped in a struct and an array named directly both work, and so does a bare
`int r[N]` parameter under `--enforce-contract`: the region's extent is taken
from the pointer's own `__ESBMC_requires(__ESBMC_is_fresh(r, N * sizeof(int)))`
clause and copied element-wise at entry, which is what makes an element-wise
postcondition such as

```c
__ESBMC_ensures(__ESBMC_forall(&j, !(j < N) || (r[j] == __ESBMC_old(r[j]) + 1)));
```

expressible on a function that takes its array the usual way.

Three shapes are rejected with an `ERROR` naming the reason: an extent that is
not stated by an unconditional, direct `__ESBMC_is_fresh` on the parameter; a
zero-size element type, from which no element count can be derived; and the
same pointer used both as `__ESBMC_old(ptr)` and as a per-element
`__ESBMC_old(ptr[j])` in one contract. An `int (*r)[N]` parameter works:
`__ESBMC_old((*r)[j])` snapshots `*r`. Under `--replace-call-with-contract` the
extent is taken from the callee's own `__ESBMC_is_fresh(r, N)`, with `N` bound
to the call's argument, but a per-element `__ESBMC_old(r[j])` inside an
`ensures` quantifier still aborts with `Non-pointer op being interpreted as
pointer without cast`; it is pinned as `KNOWNBUG`
([#7057](https://github.com/esbmc/esbmc/issues/7057)).

## What a function may modify: `__ESBMC_assigns`

Consider a function that is supposed to update one global and leave another
untouched:

```c
int value = 0;
int other = 100;

void modify_value(void) {
    __ESBMC_assigns(value);
    __ESBMC_ensures(value == __ESBMC_old(value) * 2);

    value = value * 2;
    /* other must not be touched */
}
```

`__ESBMC_assigns(value)` declares that `modify_value` is only allowed to change
`value`. It does two things depending on which mode ESBMC is running:

**In enforce mode** (`--enforce-contract`): ESBMC checks that the function body
actually only modifies the declared targets. If the body writes to `other`
without `other` being listed, ESBMC reports a verification failure.

**In replace mode** (`--replace-call-with-contract`): when ESBMC replaces a call
to `modify_value` with its contract, it _havocs_ (assigns an arbitrary value to)
only the listed targets. `other` keeps its concrete value, giving callers
stronger guarantees.

### Assigns targets you can declare

| Syntax                                      | What it covers                     |
| ------------------------------------------- | ---------------------------------- |
| `__ESBMC_assigns(x)`                        | A scalar variable or global        |
| `__ESBMC_assigns(p->field)`                 | A field via pointer                |
| `__ESBMC_assigns(p->m.f)`                   | A sub-member of a field; the other sub-members of `p->m` stay checked ([#11945](https://github.com/esbmc/esbmc/pull/11945)) |
| `__ESBMC_assigns(*p)`                       | Whatever a pointer points to       |
| `__ESBMC_assigns(arr[i])`                   | A single array element             |
| `__ESBMC_assigns(arr)`                      | Every element of the array         |
| `__ESBMC_assigns(p->sub->field)`            | A path through more than one pointer, rooted at a parameter |
| `__ESBMC_assigns(*(uint8_t (*)[n])p)`       | A byte view of `n` bytes at `p` (CBMC's `memory_slice(p, n)`); it covers `*p` when `n >= sizeof(*p)` ([#12132](https://github.com/esbmc/esbmc/pull/12132)) |
| `__ESBMC_assigns(x, y, z)`                  | Multiple targets (up to 16)        |
| `__ESBMC_assigns()`                         | Nothing: declares a pure function |

More than sixteen targets fail with the static assertion `__ESBMC_assigns
takes at most 16 targets`. `__ESBMC_assigns(0)` is a parse error, since the
macro takes the address of each target.

For a pointer parameter `p`, `__ESBMC_assigns(p)` makes
`--replace-call-with-contract` havoc the whole object a pointer variable passed
for it points to at the call. This includes a `void *` parameter, whether the
argument is a converted typed pointer (`wipe(&x)`) or a `void *` variable
(`wipe(v)`)
([#11816](https://github.com/esbmc/esbmc/pull/11816),
[#11822](https://github.com/esbmc/esbmc/pull/11822)).

An index in an assigns target is read **in the pre-state**: `__ESBMC_assigns(buf[head], head)`
grants the element `head` denoted on entry, so the ring-buffer idiom that writes
`buf[head]` and then advances `head` complies, while a body that advances `head`
first and writes the next element does not. This holds for a global array and
for a pointer parameter alike.

### What enforce mode checks against the clause

Under `--enforce-contract`, the wrapper snapshots state before the call and
asserts after it that everything the clause does not name is unchanged. A
violation reports `assigns compliance: <object> not in assigns clause`. The
snapshots cover:

- every global variable the clause does not name. For a pointer-typed global
  `g`, `__ESBMC_assigns(g)` allows `g = 0` and `__ESBMC_assigns(*g)` does not;
- the fields of `*p` for each pointer parameter `p` whose extent is known (see
  [Known limitations](#known-limitations));
- for each pointer-typed global `g` that no target mentions, the object `*g`
  points at on entry ([#12600](https://github.com/esbmc/esbmc/pull/12600)). If
  every target that mentions `g` goes through a member of `*g`, as `g->x` does,
  the other members are checked, except arrays;
- for each pointer field of a parameter's struct, followed up to three
  pointer fields deep (`p->f`, `p->f->g`, `p->f->g->h`), the object it points
  at on entry, unless a target writes through that path, as
  `__ESBMC_assigns(p->f->x)` does for `p->f`
  ([#12891](https://github.com/esbmc/esbmc/pull/12891),
  [#12977](https://github.com/esbmc/esbmc/pull/12977)). A struct type already
  on the path, as in a linked list, ends the walk, so in
  `struct node { int v; struct node *next; }` a write to `n->next->v` is
  checked and a write to `n->next->next->v` is not.

A write that none of these snapshots covers is not reported.

### What happens when there is no `assigns` clause?

In **replace mode**, ESBMC havocs every non-`const` variable with static
storage duration (globals and static locals) and every object a pointer
argument may point into, not only the element it points at
([#12130](https://github.com/esbmc/esbmc/pull/12130)):

```c
#include <assert.h>

int g = 1;

void f(int *p)
{
  __ESBMC_requires(p != 0);
  __ESBMC_ensures(1);
}

int main(void)
{
  int a[2] = {0, 0};
  f(a);
  assert(a[1] == 0);   /* fails: f may write anywhere in a */
  assert(g == 1);      /* fails: f may write any global */
  return 0;
}
```

With `--replace-call-with-contract f --multi-property`, both assertions fail.
This is sound but imprecise: after the call the caller knows nothing about
those objects, which can produce spurious failures. Adding an `assigns` clause,
even a coarse one, limits the havoc to what it names. An array target whose
size is not known at compile time, such as a flexible array member `p->d` or a
variable length array, is havocked as its whole object
([#12397](https://github.com/esbmc/esbmc/pull/12397)).

In **enforce mode**, there is no frame to check: the function may modify
anything, and a write to any global passes. Frame checking starts once the
function declares a clause, including an empty `__ESBMC_assigns()`.

## Two modes: enforce and replace

### Enforce — "does the function keep its promise?"

```bash
esbmc file.c --enforce-contract <function> --function <function>
```

ESBMC builds a checking harness:

1. Allocates fresh, unconstrained values for all parameters and globals.
2. **Assumes** the `requires` clause (restricts the space of inputs).
3. Runs the function body symbolically.
4. **Asserts** that no exception leaves the function, the `ensures` clause and
   assigns compliance.

Step 1 is unconstrained in the extent of pointer parameters too, **in
entry-harness mode only**. That is, when the enforced function is also the
`--function` entry point, so ESBMC has to invent the arguments. Under a plain
`--enforce-contract f` the pointer parameters come from the real caller and
nothing below applies.

In entry-harness mode a pointer parameter is backed by an object whose size is
nondeterministic, so the body may only dereference it as far as the `requires`
clause justifies. State the extent with
[`__ESBMC_is_fresh`](#memory-freshness-__esbmc_is_fresh):

```c
void f(int *p) {
    __ESBMC_requires(__ESBMC_is_fresh(p, 21 * sizeof(int)));
    p[20] = 1;   // in bounds: the contract says p addresses 21 ints
}
```

Without that clause, `p != NULL` alone says nothing about how many elements `p`
addresses, so `p[20]` is reported as an out-of-bounds write. ESBMC emits a
warning naming any pointer parameter whose extent the contract leaves unstated.

If every path through the body satisfies the postcondition and the assigns
frame, the result is `VERIFICATION SUCCESSFUL`. Otherwise, ESBMC reports a
counterexample showing which input values and which execution path caused a
violation.

A contract describes a normal return, and a replaced call always returns. An
exception that leaves the function is therefore reported as
`contract returns without an exception`, in C++ and in Python, also when the
caller catches it. If the function throws for some arguments, exclude them in
the `requires` clause.

Loops in the body are unwound as in any BMC run. A loop whose bound depends on
an input needs `--unwind` (without it, symbolic execution keeps unrolling), and
the result covers every path only if the unwinding assertions, checked by
default, pass. To avoid unrolling a loop, give it an invariant and use
`--loop-invariant-check` (see [Loop Invariants](/docs/loop-invariants)).

### Replace — "trust the promise, skip the body"

```bash
esbmc file.c --replace-call-with-contract <function>
```

At each call site, ESBMC replaces the call with three steps:

1. **Asserts** the `requires` clause (the caller must have satisfied it).
2. **Havocs** the targets in `assigns` (models all possible side effects).
3. **Assumes** the `ensures` clause (takes the postcondition as given).

A call through a function pointer does the same, but a violated `requires` is
reported at the function rather than at the call.

The function body is never unrolled. This keeps the verification of the caller
fast, at the cost of trusting the contract. If the contract is wrong, the caller
verification may produce a false result — which is why enforce mode exists.

{{< callout type="warning" >}} Replace mode is an over-approximation. Havocing
introduces nondeterminism that may not occur in the real implementation. A
failure in replace mode does not always correspond to a real bug — examine the
counterexample to see whether the havoced values are actually reachable under
the concrete body. If they are not, tighten the `ensures` clause or narrow the
`assigns` targets. {{< /callout >}}

### Using both together

The two modes combine: enforce one function while replacing its callees.

```bash
esbmc file.c --enforce-contract caller \
             --replace-call-with-contract callee \
             --function caller
```

`caller`'s body is verified using `callee`'s contract as a trusted abstraction.
Each function is verified in isolation.

## Compositional verification

The following TLV (Tag-Length-Value) parser has three levels of calls:

```
parse_message → parse_header → validate_tag
```

Each function is annotated with a contract. The verification proceeds bottom-up:
leaf functions first, then their callers, then `main`.

Each pointer parameter states its extent with `__ESBMC_is_fresh`, which also
implies it is non-null; without that, the entry harness of Step 1 below reports
the first dereference as out of bounds.

```c
typedef unsigned char u8;
typedef unsigned int  u32;

/* Leaf: check that a tag byte is in range */
int validate_tag(u8 tag)
{
    __ESBMC_ensures(__ESBMC_return_value == 0 || __ESBMC_return_value == -1);
    __ESBMC_ensures(__ESBMC_return_value != 0 || (tag >= 0x01 && tag <= 0x04));

    if (tag >= 0x01 && tag <= 0x04)
        return 0;
    return -1;
}

/* Mid: parse the 2-byte header */
int parse_header(const u8 *buf, u32 buf_len,
                 u32 *hdr_len, u32 *payload_len)
{
    __ESBMC_requires(buf_len > 0);
    __ESBMC_requires(__ESBMC_is_fresh(buf, buf_len));
    __ESBMC_requires(__ESBMC_is_fresh(hdr_len, sizeof(u32)));
    __ESBMC_requires(__ESBMC_is_fresh(payload_len, sizeof(u32)));
    __ESBMC_assigns(*hdr_len, *payload_len);
    __ESBMC_ensures(__ESBMC_return_value == 0 || __ESBMC_return_value == -1);
    __ESBMC_ensures(__ESBMC_return_value != 0 || *hdr_len == 2);
    __ESBMC_ensures(__ESBMC_return_value != 0 || *payload_len <= 127);
    __ESBMC_ensures(__ESBMC_return_value != 0 || *hdr_len + *payload_len <= buf_len);

    if (buf_len < 2) return -1;
    if (validate_tag(buf[0]) != 0) return -1;
    u8 len_byte = buf[1];
    if (len_byte & 0x80) return -1;
    *hdr_len    = 2;
    *payload_len = len_byte;
    if (*hdr_len + *payload_len > buf_len) return -1;
    return 0;
}

/* Top: parse a complete message */
int parse_message(const u8 *buf, u32 len, u32 *consumed)
{
    __ESBMC_requires(len > 0 && len <= 128);
    __ESBMC_requires(__ESBMC_is_fresh(buf, len));
    __ESBMC_requires(__ESBMC_is_fresh(consumed, sizeof(u32)));
    __ESBMC_assigns(*consumed);
    __ESBMC_ensures(__ESBMC_return_value == 0 || __ESBMC_return_value == -1);
    __ESBMC_ensures(__ESBMC_return_value != 0 || (*consumed > 0 && *consumed <= len));

    u32 hdr = 0, payload = 0;
    if (parse_header(buf, len, &hdr, &payload) != 0) return -1;
    *consumed = hdr + payload;
    return 0;
}

int main(void) {
    u8 buffer[128];
    u32 len, consumed;
    __ESBMC_assume(len > 0 && len <= 128);

    int ret = parse_message(buffer, len, &consumed);
    if (ret == 0) {
        __ESBMC_assert(consumed > 0, "consumed > 0 on success");
        __ESBMC_assert(consumed <= len, "consumed <= len on success");
    }
    return 0;
}
```

**Step 1 — Verify each function in isolation.**

Start at the leaves. Each run replaces the target's callees with their
contracts, so that only the target function's body is unrolled:

```bash
# No callees — verify the leaf directly
esbmc tlv.c --function validate_tag \
            --enforce-contract validate_tag

# parse_header calls validate_tag — replace it
esbmc tlv.c --function parse_header \
            --enforce-contract parse_header \
            --replace-call-with-contract validate_tag

# parse_message calls parse_header — replace it
esbmc tlv.c --function parse_message \
            --enforce-contract parse_message \
            --replace-call-with-contract parse_header
```

**Step 2 — Verify the system property using only contracts.**

Replace every annotated function so that `main` is verified without unrolling
any callee bodies:

```bash
esbmc tlv.c --replace-call-with-contract "*"
```

Each function is analyzed once, independently. The cost of re-unrolling the same
callee at every call site is eliminated.

Step 2 trusts every contract it replaces, so its `VERIFICATION SUCCESSFUL`
carries over to the real program only when each replaced contract was enforced
in Step 1, each of those runs was complete for its function (no loop bounded
with `--no-unwinding-assertions`), and none relies on a frame or aliasing case
that enforcement does not check (see [Known limitations](#known-limitations)).

## Recursion depth and stack exhaustion

A recursive function whose depth is driven by input can exhaust the stack
(CWE-674). Proving a bound on it normally needs the recursion unwound to its
maximum depth, which does not scale when that depth is keyed to an attacker's
input. Contracts avoid the unwinding, through two built-ins:

- `__ESBMC_stack_used` — a ghost holding the cumulative stack size, in bits, of
  the recursive frames on the current path. Use it in `__ESBMC_requires`,
  `__ESBMC_ensures` and `__ESBMC_old` like any other global.
- `__ESBMC_frame_size` — the current function's own frame size in bits,
  substituted by the engine with the exact amount it charges to
  `__ESBMC_stack_used` on entry. It is the same per-frame byte count ESBMC's
  `--stack-limit` accounting uses, so you never write a byte literal.

On entry to an enforced function the engine charges `__ESBMC_stack_used` by that
function's real frame size. At a contract-replaced recursive call it havocs the
ghost, so the callee's `ensures` is the only thing that bounds it, and the whole
folded subtree is admitted without unwinding.

```c
static void descend(unsigned len)
{
    char buf[1024];
    buf[0] = 0;
    /* descend(len) enters len/2 + 1 frames; the engine supplies the per-frame
     * size, you supply how depth follows the input. */
    __ESBMC_ensures(
        __ESBMC_stack_used <=
        __ESBMC_old(__ESBMC_stack_used) + (len / 2u + 1u) * __ESBMC_frame_size);
    if (len < 2)
        return;
    descend(len - 2);
}

int main(void)
{
    unsigned len = nondet_uint();
    __ESBMC_assume(len <= 65535u);
    descend(len);
    __ESBMC_assert(__ESBMC_stack_used <= 1000000u, "stack budget");
    return 0;
}
```

```bash
esbmc descend.c --enforce-contract descend --replace-call-with-contract descend
```

The `ensures` is proven compositionally (one level), and the top-level budget
assert fails for a large enough `len`, pinpointing the stack-exhaustion path
with no `--unwind`. Bounding `len` instead (`__ESBMC_assume(len <= 4)`) makes the
same budget hold, so the check tells a bounded recursion from an unbounded one.

The depth-to-input relation (here `len / 2 + 1`) is your inductive invariant;
the engine supplies the byte-accurate per-frame size and does the accounting.

## Loop contracts and the frame rule

`__ESBMC_loop_assigns` and `--loop-frame-rule` extend loop invariants with a
frame claim — which variables a loop may change — and check that all others are
untouched. These are documented in the
[Loop Invariant Support](/docs/loop-invariants) section.

## Quantified conditions

For properties over all elements of an array, use `__ESBMC_forall` or
`__ESBMC_exists` inside `requires` or `ensures`:

```c
#define N 10

int find_min(int *a, int n)
{
    int i;
    __ESBMC_requires(n > 0 && n <= N);
    __ESBMC_requires(__ESBMC_is_fresh(a, N * sizeof(int)));
    __ESBMC_requires(
        __ESBMC_forall(&i, !(i >= 0 && i < n) || (a[i] >= -100 && a[i] <= 100))
    );
    __ESBMC_ensures(__ESBMC_return_value >= -100);
    __ESBMC_ensures(__ESBMC_return_value <= 100);

    int m = a[0];
    for (int j = 1; j < n; j++)
        if (a[j] < m) m = a[j];
    return m;
}
```

The `__ESBMC_forall(&i, body)` reads: "for all values of `i`, `body` holds." The
variable must be declared in scope and passed by address. The loop bound `n`
is an input, so the run needs an `--unwind` that covers `N`:

```bash
esbmc file.c --enforce-contract find_min --function find_min --unwind 11
```

{{< callout type="warning" >}} `__ESBMC_forall` and `__ESBMC_exists` require a
solver that supports quantifiers: Bitwuzla (the default), Z3 or CVC5, and not
Boolector or the other backends. {{< /callout >}}

## Memory freshness: `__ESBMC_is_fresh`

`__ESBMC_is_fresh(ptr, size)` asserts that `ptr` points to a valid, freshly
allocated block of at least `size` bytes that does not alias any existing
memory.

In `requires`: the caller must provide a pointer to a block of its own. In
`ensures`: the function promises to return a freshly allocated block.

"Fresh" is about separation and extent, not about the heap: a caller can
discharge a `requires`-side `__ESBMC_is_fresh(p, n)` by passing the address of
an object with automatic storage, as long as that object really is disjoint
from the other arguments and really does extend `n` bytes.

Because a fresh block aliases nothing, a `requires`-side `__ESBMC_is_fresh` is
also how a contract states that a pointer parameter is separate from the
others. Enforcement grants it: the parameter gets its own allocation, and is
excluded from the aliasing described under "Pointer parameters may alias"
below. Replacement therefore checks it at each call, as two obligations on the
caller:

- **Extent.** The object the argument points into extends at least `size`
  bytes past it. The object decides this, not how the call site spells it:
  `buf`, `&buf[0]`, a local `int *q = buf` and a pointer forwarded through a
  parameter are all checked, whatever the storage class of `buf`.
- **Separation.** The argument shares no object with any other pointer
  argument, nor with a global the contract names. The one exception is
  another `__ESBMC_is_fresh` argument whose byte range does not overlap: two
  rows of one array, `absorb(seed[0], seed[1])` with 8-byte extents, are
  separate, while `absorb(seed[0], &seed[0][4])` fails with
  `__ESBMC_is_fresh argument must not alias another pointer argument`
  ([#12317](https://github.com/esbmc/esbmc/pull/12317)).

Two consequences worth knowing:

- An `__ESBMC_is_fresh` under a disjunction is owed only where the clause
  needs it. In `__ESBMC_requires(a == b || __ESBMC_is_fresh(b, n))`, a call
  `g(&p, &p, 1)` satisfies the first disjunct, so `b` may alias `a`; a call
  where `a != b` must pass a separate `b`
  ([#12171](https://github.com/esbmc/esbmc/pull/12171)). Enforcement likewise
  does not treat a conditionally fresh parameter as separate from the others.
- This is stronger than CBMC's `__CPROVER_is_fresh`, which separates a pointer
  only from other fresh pointers in the same contract. A ported contract that
  marks one parameter fresh and leaves another as a plain pointer will be
  rejected here if a caller passes the same object to both.

```c
void create_buffer(char **out, int n) {
    __ESBMC_requires(n > 0);
    __ESBMC_ensures(__ESBMC_is_fresh(*out, n));

    *out = malloc(n);
}

void fill_buffer(char *buf, int n) {
    __ESBMC_requires(__ESBMC_is_fresh(buf, n));
    __ESBMC_requires(n > 0);
    __ESBMC_ensures(buf[0] == 'A');

    buf[0] = 'A';
}
```

## Bulk annotation with `__ESBMC_contract`

When many functions carry contracts, it is convenient to mark them once and
process them all together. The `__ESBMC_contract` attribute does this:

```c
__ESBMC_contract
void increment(void) {
    __ESBMC_requires(counter >= 0);
    __ESBMC_assigns(counter);
    __ESBMC_ensures(counter == __ESBMC_old(counter) + 1);
    counter++;
}

__ESBMC_contract
void reset(void) {
    __ESBMC_assigns(counter);
    __ESBMC_ensures(counter == 0);
    counter = 0;
}
```

Then enforce or replace all annotated functions in one command:

| Option                    | Effect                                                       |
| ------------------------- | ------------------------------------------------------------ |
| `--enforce-all-contracts` | Enforce every `__ESBMC_contract`-annotated function          |
| `--replace-all-contracts` | Replace calls to every `__ESBMC_contract`-annotated function |

These options only affect explicitly annotated functions. Non-annotated
functions are left untouched.

**Difference from the `"*"` wildcard.** The `"*"` argument to
`--enforce-contract` and `--replace-call-with-contract` is broader: it matches
every function that has at least one contract clause, whether annotated or not.
`--enforce-all-contracts` and `--replace-all-contracts` match only annotated
functions.

## Quick reference

| Construct                       | Where                  | Purpose                               |
| ------------------------------- | ---------------------- | ------------------------------------- |
| `__ESBMC_requires(cond)`        | Function body          | Pre-condition                         |
| `__ESBMC_ensures(cond)`         | Function body          | Post-condition                        |
| `__ESBMC_assigns(t1, t2, ...)`  | Function body          | Modification frame                    |
| `__ESBMC_return_value`          | Inside `ensures`       | Return value of the function          |
| `__ESBMC_old(expr)`             | Inside `ensures`       | Value of `expr` at function entry     |
| `__ESBMC_is_fresh(ptr, size)`   | `requires` / `ensures` | Memory freshness                      |
| `__ESBMC_stack_used`            | `requires` / `ensures` | Cumulative recursive-frame stack, bits |
| `__ESBMC_frame_size`            | `requires` / `ensures` | This function's frame size, bits       |
| `__ESBMC_forall(&var, body)`    | `requires` / `ensures` | Universal quantifier (needs a quantifier-capable solver) |
| `__ESBMC_exists(&var, body)`    | `requires` / `ensures` | Existential quantifier (needs a quantifier-capable solver) |
| `__ESBMC_loop_invariant(cond)`  | Before loop            | Loop invariant                        |
| `__ESBMC_loop_assigns(v1, ...)` | Before loop            | Loop modification frame               |
| `__ESBMC_loop_decreases(e)`     | Before loop            | Loop variant (termination)            |
| `__ESBMC_contract`              | Function attribute     | Marks function for bulk processing    |

| Option                             | Purpose                                                                              |
| ---------------------------------- | ------------------------------------------------------------------------------------ |
| `--enforce-contract <f>`           | Verify `f` against its contract                                                      |
| `--replace-call-with-contract <f>` | Replace calls to `f` with its contract                                               |
| `--enforce-all-contracts`          | Enforce all `__ESBMC_contract`-annotated functions                                   |
| `--replace-all-contracts`          | Replace calls to all `__ESBMC_contract`-annotated functions                          |
| `--loop-invariant-check`           | Enable loop invariant checking (see [Loop Invariant Support](/docs/loop-invariants)) |
| `--loop-frame-rule`                | Enable loop frame rule (requires `--loop-invariant-check`)                           |

A name these flags cannot act on is an error, not a silent no-op:

```
ERROR: --enforce-contract: cannot use 'typoo': no function of that name,
or the name is ambiguous
```

The same applies to a function with no body, a function with no contract
clause, a comma-separated list where one name is expected, and
`--enforce-all-contracts` / `--replace-all-contracts` when nothing matches. A
typo used to report `VERIFICATION SUCCESSFUL` for a run that applied no contract
at all.

`__ESBMC_is_fresh(EXPR, n)` likewise rejects a non-pointer `EXPR` rather than
lowering into an incoherent allocation.

## Contracts in Python

Contracts work on Python functions too. The clauses are written as ordinary
calls at the top of the function body, with no import and no declaration:

```python
def double(x: int) -> int:
    __ESBMC_requires(x > 0 and x < 1000)
    __ESBMC_ensures(__ESBMC_return_value > x)
    return 2 * x
```

```
$ esbmc double.py --enforce-contract double --function double
VERIFICATION SUCCESSFUL
```

As in C, pair `--enforce-contract` with `--function` (or call the function from
the module): a run that never reaches the function checks nothing and reports
`VERIFICATION SUCCESSFUL`. The upper bound on `x` matters because `int` is a
64-bit bit-vector by default; with `x > 0` alone, `2 * x` wraps and the
`ensures` fails (see [Python limitations](/docs/python/limitations)).

Both modes work, and the diagnostics name the clause that failed:

```
Violated property:
  contract ensures
  return_value > x
```

`__ESBMC_return_value` takes its type from the return annotation. Methods are
addressed by their bare name, or by a full symbol ID when the name is
ambiguous. `--function` rejects a method that is not a `@staticmethod`, so
enforce such a method through a call site:

```python
class Counter:
    def add(self, k: int) -> int:
        __ESBMC_requires(k > 0)
        __ESBMC_ensures(__ESBMC_return_value > 0)
        return k

c = Counter()
c.add(nondet_int())
```

```
$ esbmc counter.py --enforce-contract add
$ esbmc counter.py --enforce-contract "py:counter.py@C@Counter@F@add"
```

### `__ESBMC_old` over scalars

Python passes scalars by value, so a parameter named in `ensures` already
denotes its value at entry, even when the body reassigns it:

```python
def bump(x: int) -> int:
    __ESBMC_requires(x > 0)
    __ESBMC_ensures(__ESBMC_return_value == x + 1)   # x is the entry value
    x = x + 1
    return x
```

`__ESBMC_old` is therefore unnecessary for a parameter, but it is available, and
it is what a clause over a *global* needs — a global does change under the body:

```python
count: int = 0

def bump(k: int) -> int:
    global count
    __ESBMC_requires(k > 0)
    __ESBMC_ensures(count == __ESBMC_old(count) + k)
    count = count + k
    return count
```

It works under both `--enforce-contract` and `--replace-call-with-contract`, and
snapshots `int`, `float` and `bool`. Anything else is named and refused rather
than snapshotted as something it is not:

```
ERROR: __ESBMC_old at line 3 takes 'l', which is not an int, float or bool;
       only scalars can be snapshotted by the Python frontend yet
```

`__ESBMC_old` in a `requires` is likewise rejected — a precondition already
speaks about the pre-state.

### `__ESBMC_assigns`

`__ESBMC_assigns(...)` declares the frame as in C. A target must be a
module-level global or an attribute; a local or a parameter is rejected. An
empty `__ESBMC_assigns()` declares that the function writes nothing. Under
`--replace-call-with-contract` only the listed targets are havocked, and under
`--enforce-contract` a write outside the frame is reported
([#8753](https://github.com/esbmc/esbmc/pull/8753)):

```python
g: int = 0

def pure(n: int) -> int:
    __ESBMC_requires(n > 0)
    __ESBMC_assigns()
    __ESBMC_ensures(__ESBMC_return_value == n)
    return n

def main() -> None:
    global g
    g = 5
    v: int = pure(3)
    assert g == 5 and v == 3   # holds with --replace-call-with-contract pure

main()
```

### A clause must be a pure expression

A clause is lowered into a single assumption or assertion, so it has to survive
as one expression. Three constructs do not, and each is rejected with the line
and the reason rather than verified as something else:

| Written | Rejected because |
| --- | --- |
| `__ESBMC_requires(sum(l) > 0)` | a call binds to a temporary local to the body, leaving the clause over a free symbol |
| `__ESBMC_ensures(__ESBMC_return_value == l[i])` | a subscript with a variable index expands into a bounds-check branch, collapsing the clause to a constant |
| `__ESBMC_requires(o > 0)` where `o` has no inferable type | an untyped parameter is a `void *`, so the comparison is on a pointer |

Over a `list` parameter, `len(l)` and a subscript with a constant index, such
as `l[1]` or `l[-1]`, are admitted: they lower to direct reads of the list
object ([#8767](https://github.com/esbmc/esbmc/pull/8767)). `len` of a `str`
is still rejected as a call.

```
ERROR: __ESBMC_requires clause at line 2 contains a function call; a contract
clause must be a pure expression
```

The call restriction is the one users hit first, and it is not specific to
Python ([#6941](https://github.com/esbmc/esbmc/issues/6941)): in C, a clause
that calls a function stops the run with `a contract clause calls '<function>',
whose result the clause cannot name outside the function body`.

Note that the restriction is on the **clause**, not on the signature. A `list`
or `str` parameter is fine as long as the clause itself is pure:

```python
def take(l: list, n: int) -> int:
    __ESBMC_requires(n > 0)                          # accepted
    __ESBMC_ensures(__ESBMC_return_value == n)
    return n
```

An unannotated parameter is likewise fine when the frontend infers its type
from a call site; it is rejected only when the type really could not be
determined. `__ESBMC_return_value` is rejected in a `requires` and on a
function annotated `-> None`.

### What Python supports today

| Construct | Status |
| --- | --- |
| `__ESBMC_requires` / `__ESBMC_ensures` | supported, several of each per function |
| `__ESBMC_return_value` | supported, typed from the return annotation |
| `and`, `or`, `not` in a clause | supported |
| `--enforce-contract` / `--replace-call-with-contract` | supported |
| parameters annotated `int`, `float`, `bool` | supported |
| `list`, `str`, class instances, unannotated parameters | supported when the clause does not mention them, except `len(l)` and `l[k]` with a constant `k` over a `list` |
| methods | supported |
| globals in a clause | supported |
| `__ESBMC_old` | supported over `int`, `float` and `bool`, in `ensures` only; not needed for parameters (above) |
| `__ESBMC_assigns` | supported over module-level globals and attributes (above) |
| `__ESBMC_is_fresh` | not supported |
| `__ESBMC_forall` / `__ESBMC_exists` | not supported |
| `--enforce-all-contracts` / `--replace-all-contracts` | not supported, no Python equivalent of the `__ESBMC_contract` attribute |

Every unsupported construct reports what it is rather than failing obscurely:

```
ERROR: __ESBMC_requires clause at line 2 contains a function call; a contract
clause must be a pure expression (__ESBMC_is_fresh is not supported by the
Python frontend yet)
```

Without a contract flag the clauses state nothing and are dropped, so an
annotated file verifies exactly as it did before it was annotated.

The umbrella issue for Python contracts,
[#6938](https://github.com/esbmc/esbmc/issues/6938), is closed; the table above
lists what remains unsupported.

## Known limitations

The following cases are not yet fully supported. KNOWNBUG regression tests
document each one explicitly.

**The array-assigns witness index falls back to 100 elements when the extent is
unknown.** For `__ESBMC_assigns(arr[i])` the nondet witness index is clamped to
the array's real extent, `n / sizeof(elem)` when the pointer came from
`__ESBMC_is_fresh(a, n)`. Where no extent is recorded, such as a global pointer
or a run without `--function`, the bound falls back to
`WITNESS_IDX_FALLBACK_ELEMS = 100`, which can over-bound the index and report a
spurious bounds violation on a smaller array. The bound is a clamp rather than
an assumption: assuming the index range would force the extent to be at least
one element, and for a zero extent it would be an assumption of false, which
discharges the whole wrapper vacuously.

**Pointer parameters with no stated extent are not checked against the assigns
clause.** Proving that `*p` is unchanged means reading `*p` in the harness, and
against an unstated extent that read is itself out of bounds. Such parameters
are skipped rather than reported, so a contract that wants frame checking for a
pointer must state its extent with `__ESBMC_is_fresh`. The warning names the
parameters this applies to.

**A C++ `this` or reference parameter addresses exactly one object.** Calling a
member function requires `this` to point at an object of its class, and a
reference is bound to an object of its type, so the harness backs each with
one object rather than a nondet extent. Struct pointer parameters get no such
exception: like any other pointer, `s->field` needs
`__ESBMC_requires(__ESBMC_is_fresh(s, sizeof(*s)))`.

**Pointer parameters may alias, and not every aliasing is explored.** A
contract that needs two pointer parameters to be separate has to say so, with
`__ESBMC_requires(p != q)` or `__ESBMC_is_fresh`; enforcement otherwise lets
them refer to the same object, because nothing in the contract rules it out and
nothing checks it at a call site. The aliasing offered is not exhaustive: it
relates parameters of identical pointer type only, so differently typed
parameters, `void *` and byte buffers are still assumed separate, as are
interior aliases such as `f(&s->a, &s->b)` or `f(buf, buf + 1)`, and aliasing
between a parameter and a global. A contract relying on any of those keeps an
assumption that is granted but never discharged.

**`__ESBMC_is_fresh` on anything but a bare parameter is not discharged at a
call.** `__ESBMC_is_fresh(g, n)` for a global, or `__ESBMC_is_fresh(s->p, n)`,
is honoured when enforcing — the lvalue gets its own allocation — but
replacement keys the separation obligation on a parameter position and emits
nothing for these forms.

**A two-dimensional global past the element-wise cap keeps the whole-array
check.** `__ESBMC_assigns(global[i])` is checked element-wise up to a cap on the
array's extent. Past the cap ESBMC falls back to asserting the whole array
unchanged, which the write the clause itself names then falsifies — so a large
`int m[300][4]` with `__ESBMC_assigns(m[i])` reports a spurious frame violation.
The element-wise form cannot be used there because it would read an
array-typed element back out of a snapshot, the gap tracked in
[#7057](https://github.com/esbmc/esbmc/issues/7057). Below the cap,
and for one-dimensional globals, the element-wise check applies.

**A multi-level assigns target exempts the whole path it writes through.**
`__ESBMC_assigns(o->sub->a)`, for a pointer parameter `o`, holds every other
field of `*o` unchanged, so a write to `o->x` is caught. Because the target
writes through `o->sub`, the object `o->sub` points at is not snapshotted: a
write to `o->sub->b` is not reported, and neither is a body that reassigns
`o->sub` itself. When `o->sub` points at a global object, that global's own
check still applies and reports the permitted write to `o->sub->a` as a
violation. For a global pointer, a target that mentions `g` at all, such as
`__ESBMC_assigns(g->sub->a)`, turns off the check of `*g`, so writes to `g->x`
and `g->sub->b` are not reported.

**Quantifiers need a solver that supports them**; see [Quantified
conditions](#quantified-conditions).
