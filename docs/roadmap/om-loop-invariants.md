# Loop invariants for operational models

Plan and progress record for giving ESBMC automatically generated, solver-checked
invariants for the loops of its operational models (OMs). The goal is to prove
more properties of programs that call OMs without weakening any verdict.

Measured on 2026-12-31 at `816cb966a`, Linux x86-64, 4 cores, LLVM 18,
Bitwuzla 0.9.0 and the bundled Z3. Every result in §2 and §5 is one run, so the
times are indicative only.

## Progress

| step | content | state |
|---|---|---|
| A | this document and `scripts/om_loop_inventory.py` | merged, #14482 |
| 0h | the havoc of `--loop-invariant` misses writes through pointers (soundness) | merged, #14694 |
| 0j | without pointer checks the invariant havoc loses later writes (soundness) | merged, #14737 |
| 0 | library loops decide the inductive step (soundness) | merged, #14480 |
| 0k | writes the inductive step drops without pointer checks (soundness) | merged, #14761 |
| 0b | unknown pointer targets in the inductive step (soundness) | merged, #14514 |
| 0d | claims on inserted instructions as hypotheses (soundness) | merged, #14568 |
| 0c | a call whose target a havoc drops disables the inductive step (soundness) | merged, #14515 |
| 0e | no-op-cycle guards no reachable state satisfies, under `--termination` (soundness) | merged, #14602 |
| 0f | entry conditions no reachable state satisfies, under `--termination` (soundness) | merged, #14616 |
| 0g | an assumption on where a dereferenced pointer points (soundness) | merged, #14675 |
| 1 | no property checks on the entry condition k-induction assumes, and its tests in program order (1a) | merged, #14796 |
| 2 | lockstep equalities, checked before the step assumes them | started, branch `omi/lockstep-invariants`, no pull request; needs 0m (#14820) |
| 3 | lockstep for pointers and for loops in callees | not started; needs 2 |
| 0i | the inductive step of a loop bounded to one iteration (soundness) | merged, #14697 |
| 4 | nested loops | not started; needs 2 |
| 0l | a solver failure in the base case of `--k-induction-parallel` reads as no bug (soundness) | merged, #14764 |
| 5 | evaluation (Phase C) and stop-or-continue decision | not started; needs 2 |

## Findings

1. For the search loops of `string.c` the obstacle is not a missing invariant.
   k-induction adds an `ASSUME` of the loop's entry condition after its havoc,
   and symex checks the memory reads in it. For `while (s[len] != 0)` that check
   is on an arbitrary `len`, so it always fails and so does the step. Skipping it
   proved five of the fifteen caller programs below at k = 2 that had been
   UNKNOWN, and changed no verdict to a wrong one in 650 regression tests.
2. What is still unproved needs one kind of invariant: two variables that advance
   in lockstep, such as `count == p - s`.
3. The place for OM invariants is the inductive step, not the cut of
   `--loop-invariant-check`: the cut havocs a pointer without its target.
4. Letting `--synthesise-loop-invariants` into hidden functions gains nothing:
   with the hiding removed it matches none of the 61 loops in `string.c`,
   `strings.c` and `wchar.c`.

## 1. Assessment

### How an OM loop reaches the solver

- **Linking.** C models are compiled by `c2goto` into GOTO binaries inside the
  ESBMC executable. `add_cprover_library` (`src/c2goto/cprover_library.cpp`)
  adds the symbols a program needs. C++ models are headers compiled with the
  program, and Python models are converted with it.
- **Hiding.** A body with an `__ESBMC_HIDE` label gets `body.hide`
  (`goto_convert_functionst::hide`, `src/goto-programs/goto_convert_functions.cpp`).
  In symex that sets `frame.hidden` (`symex_function.cpp`), which affects the
  trace. Some passes also use it as "not user code": `goto_invariant_synthesis`,
  `goto_termination`, `goto_recurrent_state` and `remove_library_assertions`.
  For Python, imported user modules are hidden too, so there it does not mean
  "model".
- **Symex.** An OM loop is unwound like any other (`symex_goto.cpp`), and it gets
  an unwinding assertion. `--show-vcc` shows its bounds checks at
  `string.c` lines, `called from` the user's call.
- **Intrinsics.** `memcpy`, `memmove`, `memset` and `memchr` go through
  `builtin_functions/memory_ops.cpp` and reach the `__mem*_impl` loop only when
  the intrinsic cannot do the operation. `memcpy` and `memset` of a symbolic size
  below were proved at k = 1 without a loop.

### What infers or checks invariants today

| mechanism | why it is sound | gap for OM loops |
|---|---|---|
| `--synthesise-loop-invariants` (`goto_invariant_synthesis.cpp`) | the schema asserts each candidate before assuming it | skips `body.hide`; needs `i < B` or `i <= B` as the guard, so no terminator search; cuts the loop |
| `--loop-invariant-check` (`goto_loop_invariant.cpp`) | base case, havoc, assume, one iteration, assert | cuts the loop; loses the target of a pointer that is only read (§5) |
| `--loop-invariant` (`goto_loop_invariant_combined`) | the same check in a separate branch, then k-induction assumes it | its branch also raises the body's own claims, so the invariant must imply memory safety |
| `--interval-analysis` | the analysis is trusted | no relation between variables; it proved nothing extra on the programs below |
| `--check-interval-bounds` (`interval_bound_checks.cpp`) | each bound is proved inductive first, the others are dropped, and program claims are removed from that check | only sees interval bounds |
| k-induction havoc (`goto_k_induction.cpp`) | havocs all the loop writes, or disables the step | finding 1 |
| claims as hypotheses (`inductive_claims.cpp`) | only when the base case checked the claim on the same iterations | loops entered more than once get none |
| `assume_reachable_loop_states` (`src/esbmc/non_termination.cpp`) | enumerates the reachable states | small finite state only |
| `goto_array_loop_summary` | replaces the loop by its exact effect | counting loops over `a[i]` |
| `--llm-invariants` | the schema of `--loop-invariant-check` | needs a model; cuts the loop |

The source does not say why synthesis skips hidden functions. Of the 78
`regression/esbmc/synth_loop_invariant_*` tests, none contains a hidden function.
Since finding 4 leaves no reason to relax the skip, it stays.

## 2. Inventory

`python3 scripts/om_loop_inventory.py` classifies loops by their source text. It
is a triage aid: macros are not expanded and each loop gets one class.

| class | C | C++ | Python | total |
|---|---|---|---|---|
| constant bound | 46 | 89 | 0 | 135 |
| container traversal | 2 | 164 | 10 | 176 |
| floating-point | 15 | 22 | 24 | 61 |
| terminator search | 71 | 33 | 0 | 104 |
| two-pointer walk | 19 | 83 | 0 | 102 |
| copy or fill | 137 | 201 | 47 | 385 |
| accumulator | 21 | 24 | 0 | 45 |
| bounded counter | 67 | 255 | 106 | 428 |
| other | 6 | 7 | 1 | 14 |
| **all** | 384 | 878 | 188 | 1450 |
| inside another loop | 51 | 121 | 17 | 189 |
| break, return, goto or throw inside | 109 | 208 | 26 | 343 |

What the caller needs after the loop, and whether an invariant helps:

| class | the caller needs | does an invariant help? |
|---|---|---|
| constant bound | the result | rarely: unwinding is complete once `--unwind` covers the constant |
| bounded counter | `i == n` at the exit | yes, if `n` is symbolic; the guard often suffices |
| terminator search | the index is in bounds, the element there, none before | the first two follow from k = 2 (finding 1); the third needs a quantifier |
| two-pointer walk | both pointers at the same offset | yes, lockstep |
| copy or fill | the contents | needs a quantifier or a summary; memory safety does not |
| accumulator | the sum | only if each step adds a constant |
| container traversal | the iterator stays in the container | lockstep with the size; not tested here |
| floating-point | a range | intervals; no equality survives rounding |
| nested | the inner loop's effect | yes, on both levels |

### What the tests reach

`--reach` lists the loops linked and reachable in a test after the GOTO passes,
which does not show that symex enters them.

| suite | sampled | listed | reach an OM loop other than `exit()`'s | most often |
|---|---|---|---|---|
| `regression/esbmc` | 424 (every 12th) | 413 | 56 | `__memcpy_impl` 21, `tsd_destructor_pass` 13, `__memset_impl` 11, `pthread_exit` 10, `strlen` 6 |
| `regression/esbmc-cpp/cpp` | 282 (every 6th) | 277 | 140 | `strlen` and the `ostream` number formatting 130, `strtoul` and `__memcpy_impl` 77 |
| `regression/python` | 158 (every 80th) | 142 | 70 | `__memcpy_impl` 59, `__memcmp_impl` 31, `strlen` 17, `strcmp` 10 |

`strlen` is near the top in all three suites, so terminator searches come first,
then two-pointer walks (`strcmp`, `__memcmp_impl`, `__memchr_impl`).

### Properties of callers

Each program allocates `s` with `n` bytes, `1 <= n <= 1000`, any contents and
`s[n - 1] = 0`:

```c
#include <assert.h>
#include <stdlib.h>
#include <string.h>
unsigned nondet_uint(void);
int main(void)
{
  unsigned n = nondet_uint();
  __ESBMC_assume(n >= 1 && n <= 1000);
  char *s = malloc(n);
  __ESBMC_assume(s != 0);
  s[n - 1] = 0;
  size_t l = strlen(s);
  assert(l < n);
}
```

`esbmc file.c --k-induction`, limit 20 s. "Step 1" is master with the change of
§7, step 1.

| call | property | master | step 1 |
|---|---|---|---|
| `l = strlen(s)` | `l < n` | UNKNOWN, 6 s | proved, k = 2 |
| `l = strlen(s)` | `s[l] == 0` | UNKNOWN, 8 s | proved, k = 2 |
| `l = strlen(s)` | writing `s[l - 1]` is safe | UNKNOWN, 7 s | proved, k = 2 |
| `p = strchr(s, 'x')` | `!p \|\| (p >= s && p < s + n)` | UNKNOWN, 12 s | proved, k = 2 |
| `p = strchr(s, 'x')` | `!p \|\| *p == 'x'` | UNKNOWN, 14 s | proved, k = 2 |
| `strncpy(d, s, 15)` | memory safety | proved, k = 16 | proved, k = 2 |
| `strcpy(d, s)`, `d` of `n` bytes | memory safety | proved, k = 2 | proved, k = 2 |
| `memcpy`, `memset` of `n` bytes | contents | proved, k = 1 | proved, k = 1 |
| `memchr(s, 'x', n)` | in bounds | UNKNOWN | UNKNOWN |
| `strcmp(s, s)` | `== 0` | UNKNOWN | UNKNOWN |
| `strspn(s, "ab")` | `< n` | timeout | timeout |
| `strcpy`, then `strlen`; `strdup`; `atoi` | the copy is terminated; memory safety | timeout | timeout |

With `--interval-analysis` added, master gives the same verdicts. The `strcpy` then
`strlen` property is `d[n - 1] == 0 || strlen(s) < n - 1`, and the `strdup` one is
`d[strlen(s)] == 0`.

## 3. Paper

M. A. A. Pirzada, A. Bhayat, L. C. Cordeiro and G. Reger, "LLM-Generated
Invariants for Bounded Model Checking Without Loop Unrolling", ASE 2024,
<https://doi.org/10.1145/3691620.3695512>. Read in full as the accepted
manuscript, from which the citation is taken; DBLP and Crossref were not
reachable.

**Method (its section 3).** A loop is replaced by a node that assumes the
invariants proved for it and the negated loop condition. ESBMC gives each
candidate to the first-order prover Vampire twice: it must follow from the program
before the loop, and one iteration from a havoced state must preserve it.
Invariants already proved are premises for the next ones, and the candidates are
tried again until none is added. If none is proved, the run aborts. The candidates
come from GPT-3.5, which is asked again when verification does not succeed.

**Claims.** The transformation is sound for proofs. It is incomplete, and a
counterexample after a replaced loop may be spurious, so the paper restricts
itself to proving correctness.

**Results (its section 5).** 133 Code2Inv programs, each with one loop and at most
53 lines, 600 s. The 101 are those solved by at least one of six configurations;
the best single one solves 79.

| tool | solved |
|---|---|
| ESBMC v7.1, BMC | 16 |
| ESBMC v7.1, k-induction with intervals | 46 |
| VeriAbs | 73 |
| the paper's tool, best of six configurations | 101 |
| SeaHorn | 115 |

The two older ESBMC modes together solve 5 programs that the paper's tool does not.
None of these numbers is about library code, pointers or memory safety.

**What carries over**

- A candidate is untrusted until a solver has proved both obligations.
- Proving candidates one after another from those already proved is sound. It
  misses candidates that are inductive only together; dropping the refuted ones
  from the whole set and checking again, as in step 2, finds those too.
- The study it cites (Furia et al.) sorts invariants into bounds and variations of
  the postcondition. The bound conjunct of §5 is of the first kind. Candidates
  built from the caller's claim are a source to try if lockstep is not enough.
- Quantified invariants such as `forall x < i: res[x] == a[x] + b[x]` (its section
  6.2) are what the contents of a copy or fill loop need. The paper shows two
  examples and calls this ongoing work.
- Run the cheap modes first.

**What does not**

- Replacing the loop: the paper itself gives up bug-finding there. Here the base
  case stays.
- Aborting when nothing is proved. Here the run falls back to plain k-induction.
- The prover. Vampire has no bit-vectors, and the paper names machine integers and
  pointer-based data as open. OM loops are about both, and §6 requires
  machine arithmetic, so the obligations stay with the SMT solver.
- The model. The facts missing in §2 can be read off the loop body, and a model
  makes runs costly and hard to repeat.

## 4. Recent changes

Merged since 2026-11-01, with what each means here:

- #10155 pins havoced pointers a loop only reads through. It is why k-induction
  proves pointer walks that the cut cannot.
- #11191, #11863, #13285 use a claim as hypothesis only when that is sound, and
  drop unproved ones. The step-1 proofs rest on this.
- #9857, #10860, #10873, #11371, #11388, #13453 decide which pointer writes the
  havoc covers. OM copy loops depend on it.
- #11204, #11212 fix unsound invariant checks (rounding mode, entry past the
  head). The checker of step 2 has to decline the same loops.
- #13342, #12593 havoc what a reassigned pointer points to, in the cut schema.
- #12027 turns interval analysis off when the program creates threads. Step 2
  needs the same rule.
- #11220 adds `scripts/loop_invariant_sweep.py`, a gate for steps 1 to 4.

#14480 makes library loops decide the inductive step (step 0).

Open: #12335 is the lost pointer target of §5. #13877 and #13930
are about a callee that copies its pointer parameter. #4210, a draft, adds a
linear-equality domain; see §5.

## 5. Strategy

### Where to use an invariant

This copy of `strcmp`'s loop, called as `f(s, s)` with `s` as in §2, always
returns 0. The invariant is true and inductive:

```c
int f(const char *p1, const char *p2)
{
  const unsigned char *s1 = (const unsigned char *)p1;
  const unsigned char *s2 = (const unsigned char *)p2;
  unsigned char c1, c2;
  __ESBMC_loop_invariant(
    __ESBMC_POINTER_OFFSET(s1) == __ESBMC_POINTER_OFFSET(s2) &&
    __ESBMC_same_object(s1, s2) && __ESBMC_same_object(s1, p1) &&
    __ESBMC_POINTER_OFFSET(s1) < __ESBMC_get_object_size(p1));
  do
  {
    c1 = *s1++;
    c2 = *s2++;
    if (c1 == 0)
      return c1 - c2;
  } while (c1 == c2);
  return c1 - c2;
}
```

`--loop-invariant-check --unwind 4` and `--loop-invariant` both report
`VERIFICATION FAILED` for `assert(f(s, s) == 0)`. The counterexample reads two
values from one address: the havoc assigns `NONDET` to `s1`, and a read through a
pointer with no known target returns any value. This is a false alarm, not a false
proof. k-induction keeps the target (`pin_havoced_pointers`), and it also keeps
the base case, so bugs are still found. OM invariants therefore belong in the
inductive step.

### Lockstep closes what is left

Hand-written invariants on copies of the loops, checked with both solvers unless
noted:

| loop | invariant | `--loop-invariant-check --unwind 4` | `--loop-invariant` with step 1 |
|---|---|---|---|
| `j++; t += 2` while `s[j]` | `t == 2 * j && j < size` | proved | proved, k = 2 |
| the same | `t == 3 * j && j < size` (wrong) | FAILED | FAILED |
| `__memchr_impl` (Bitwuzla only) | `n <= n0 && buf == b0 + (n0 - n)` | proved | proved, k = 2 (master: UNKNOWN) |
| `strspn` | `p == s + count && count < size` | proved | UNKNOWN since step 0h; before it FAILED, a false alarm |
| `strcmp` | above | FAILED, a false alarm | FAILED, a false alarm |

`size` is `__ESBMC_get_object_size(s)`. Without that conjunct the first and the
fourth are UNKNOWN: the body's own bounds check fails in the branch that checks
the invariant. `--check-interval-bounds` removes the program's claims from its
check, so a lockstep equality alone would do there. The two false alarms are the
open questions of steps 3 and 4.

### Comparison

| approach | applicability to OM loops | cost | verdict |
|---|---|---|---|
| intervals | nothing gained on §2 | low | keep as is |
| linear equalities by abstract interpretation (#4210) | would find lockstep | a new domain; draft since April | revisit if templates miss too much |
| **templates read off the loop body** | lockstep: each path adds a constant to each variable | linear in the body | **recommended** |
| Houdini over many guesses | the same facts | #7454: 87 correct verdicts against 269 for k-induction, 124 timeouts | not again; use only its drop-and-recheck rule |
| CEGIS, SMT-based inference | more general | many solver calls | no evidence that it is needed |
| strengthening by k | already proves §2 after step 1 | none | step 1 |
| invariants proved once per OM | reusable | needs a check of the preconditions at each call | later, if step 5 shows the check dominates |

**Recommendation.** Fix the step first (step 1). Then generate lockstep
equalities, prove them with the design of `--check-interval-bounds`, and let the
inductive step assume the survivors. This adds a generator and reuses the check.

## 6. Correctness

**Step 1.** Before a loop the step records `flag = g(s0)` for the state s0 that
reaches it, havocs only if the flag holds, and assumes `!flag || g(s)` of the
state s after the havoc. The guard g joins, in program order, the tests that an
iteration must pass to reach the back edge, rewritten over the values at the head.
The `ASSUME` is not part of the program. Dropping its checks loses no claim, and it
excludes no state the step has to cover:

- Take a run that violates a claim for the first time, and let r be its state at
  the head k iterations earlier. The iteration from r reaches the back edge, so the
  program itself evaluates every test of g there, and g skips a read behind `||` or
  `&&` where the program does. None of the reads is a violation, as the first one
  comes later. So g(r) is the value the program sees, and it is true. This needs a
  dereference to assume nothing of its own, which step 0g provides.
- A run with fewer iterations of the loop enters it in s0. If g(s0) is false, the
  flag is too, and s0 is kept. If it is true, the havoc covers s0 and the `ASSUME`
  holds of it. Without the flag the `ASSUME` could drop s0: a read outside a
  zero-initialised array yields 0, not an arbitrary value.
- The checks on the assignment to the flag stay, and none is a hypothesis (step
  0d). They can fail where the program makes no such read, because a test on what
  the loop leaves alone is dropped from g. That costs a proof, not soundness.
- The `ASSUME` also holds the exit tests that stay false at every later head. They
  contain no dereference (`head_guards`), so they have no check to lose.
- The havoc has to cover every state at the head. Where it does not, the step is
  already disabled (steps 0 to 0c).

The base case and the forward condition do not execute these instructions
(`execution_state.cpp`).

**Step 2.** For a loop whose every path from head to back edge adds the constant
c to u and d to v, the candidate is `c * (v - v0) == d * (u - u0)` in the width of
the variables, where u0 and v0 are the values on entry.

- *Initiation and consecution* are both given to the solver on the program under
  verification: assert at every entry, havoc, assume, run one iteration, assert.
  The derivation above only suggests the candidate.
- *Dropping.* A candidate that fails, times out or ends in unknown or an error is
  removed, and the rest is checked again until nothing is removed. So no kept
  invariant rests on a dropped one.
- *Program claims* are not in that check, so none is a premise.
- *Havoc.* Loops whose writes the havoc cannot cover are declined, as today.
- *Arithmetic.* Unsigned and two's-complement equalities hold modulo the width.
  The added expressions are not claims, so they raise no overflow report.
  Floating-point variables are declined.
- *Writes the check could lose.* The check runs without pointer checks, where symex
  drops a write through a pointer that the havoc left without an object. The claim of
  step 0k fails there, and then every candidate is dropped.
- *Declined:* loops entered past the head, which covers irreducible ones. With
  threads the step is disabled, so nothing is assumed.
- *Vacuity.* A kept equality holds in every state in which the loop is entered, so
  assuming it drops none of them, and it excludes no state that the program reaches
  at the head. It therefore cannot make the step vacuous, and the check does not run
  with `--check-vacuity`.
- *Reporting.* The check has its own result and never prints a violation.

**The three notions.** *Soundness of the invariants* is what the check above
establishes. *The generator is incomplete:* it finds constant-step lockstep only,
and finding nothing says nothing about the property. *The whole procedure* keeps
the guarantees of k-induction: the base case is unchanged, so every bug it finds
today is still found at the same k. The added checks and the now longer step
cost time, so a run near its limit can still lose a verdict; step 5 measures it. Without
`--k-induction` nothing changes.

## 7. Plan

Each step is one PR with passing and `_fail` tests under Bitwuzla and Z3, the
gates of `docs/agents/`, and a sweep of `regression/k-induction` in which no
expected FAILED becomes SUCCESSFUL.

**Step 0h. One havoc for both invariant schemas.** `--loop-invariant` checks an
invariant in a branch of its own, whose havoc covered only the variables the loop
names. An object written through a pointer or by a callee kept its value from before
the loop, so the check saw the first iteration only, and a wrong invariant such as
`x <= 1` over `*p = *p + 1` was accepted and then assumed. Under
`--add-symex-value-sets`, which `--k-induction` sets, both schemas also left
reassigned pointers out. The branch now uses the havoc of `--loop-invariant-check`
and declines the loops that schema declines. Steps 2 and 3 need the same coverage.
Two more loops were checked in part: a `do`-`while` whose body starts with an `if`,
and a loop that calls its own function, which is now declined.

- *Cost.* Of 342 annotated programs under `--loop-invariant --k-induction
  --max-k-step 5`, three correct ones with a weak pointer invariant go from
  SUCCESSFUL to UNKNOWN. A list walk `p = p->next` with an exact invariant goes to
  FAILED, a false alarm that `--loop-invariant` alone already gave.
- *Still open.* `sprintf` in a loop writes a buffer that neither schema havocs, and
  locals of a C++ function with a class parameter are not havocked (#9701).

**Step 0j. Lost writes without pointer checks.** The havoc takes the target
from every pointer it covers, and symex drops a write through a pointer without one.
A pointer check reports that. Under `--no-pointer-check` or `--no-standard-checks` nothing did, so both
schemas accepted `a[3] == 0` over `*p = 1; p++`, and lost writes after a loop that
only moves a pointer. There, a loop is now declined when the havoc covers a pointer
that outlives the iteration, or an object that holds one (`unchecked_*`).

- *Cost.* A declined loop is unwound or left to k-induction. With `--no-pointer-check`
  added to the annotated tests, five with long loops (`github_11995*`,
  `github_13310_other_global`) go over 15 s, two of which found a bug before.
- *Tried first.* Giving such a pointer its targets back keeps more invariants, but
  misses a pointer that the loop moves and later code writes through, and the
  snapshot of a `malloc` result aborts the encoding. Step 3 needs a complete version
  of this, since SV-COMP runs reachability without pointer checks.
- *Also fixed.* Since step 0h, a loop that writes what it allocates, `p = malloc(4);
  *p = i`, aborted under `--loop-invariant`, as the havoc took the allocation for an
  address.
- *Still open.* An address kept in an integer, and a struct written through a pointer
  to another member (#14721).

**Step 0f. Termination with entry flags.** Under `--termination` the inductive
step shows that no execution that completes an iteration ends. It used to assume
the entry condition of every user loop, and when no state satisfied one, no loop
exit was reachable and the step claimed non-termination (#14603).

- User loops now have an entry flag, as library loops have. A loop that is skipped
  keeps its state, and its exit marker does not fail.
- An execution that iterates no loop fails no marker, so the step could hold of a
  program without such executions. It is therefore used only after the forward
  condition found an execution that exceeds the bound.
- A flag set at every back edge guards the markers that belong to no flagged loop:
  the loop over the `atexit` handlers, and `abort()`, `_Exit()` and the other
  library functions that end the program. These last had no marker, so a loop that
  ends in a function it calls was reported as non-terminating.

Still open, and the same before this step:

- A callee that ends the program in another way, such as `__builtin_trap()`,
  `errx()`, `raise(SIGKILL)` or a `noreturn` function without a body, has no marker,
  so a loop that ends only there is reported as non-terminating.
- `get_entry_cond_rec` passes over a jump back to the head inside the body, so for
  `if (r == 4) { n--; goto head; }` it takes `r != 4` for an entry condition. No wrong
  verdict was found, under `--termination` or `--k-induction`.

**Step 0g. No assumption on where a pointer points.** Each dereference in the step
assumed that the pointer reaches an object of its value set. For a pointer made from
an integer the set names where the integer came from, so the step dropped states the
program reaches (`kind_integer_pointer_fail`). The assumption is removed. No test of
`k-induction`, `k-induction-parallel`, `loop-invariants`, `termination` or
`synth_loop_invariant_*` needs it.

**Step 1. No property checks on the assumed entry condition.** `goto_k_induction`
marks the `ASSUME` of a loop that has an entry flag, and `symex_assume` raises no
property check for its reads. `guardst` is ordered by the place of a test in the
body, so a test comes before the reads it protects (step 1a). §6 has the argument.
The mark is written for every such `ASSUME`, since the location it is copied from can
be that of another loop's.

It waited for step 0g, as it turned that defect into more false proofs: the failing
check on the `ASSUME` had hidden them (`kind_entry_integer_pointer_fail`).

Measured on 2027-01-02, at `938d6e2f9` with and without this step, in a build with
assertions:

- *Gain.* The first five rows of §2, and the loop of step 1a below, are proved at
  k = 2 under both solvers; without the step all six are `UNKNOWN`
  (`kind_entry_strlen_*`, `kind_entry_strchr_*`, `kind_entry_test_order`).
- *Verdicts.* All 1185 tests of `k-induction`, `k-induction-parallel`,
  `loop-invariants`, `termination` and `synth_loop_invariant_*` pass under Bitwuzla
  with a 45 s limit. Under Z3 four exceed it, and alone they take as long without the
  step. On 484 C tests that call a string or memory function, run with
  `--k-induction --max-k-step 12` (8 s, Bitwuzla), no expected failure is proved that
  was not before, three more programs are (`fputs_unlocked`, `github_2312`,
  `github_2312_1`), and six proofs move from the forward condition to the inductive
  step.
- *The flag is needed.* Without it in the `ASSUME`, `kind_entry_skipped_loop_fail` and
  `kind_entry_flag_claim_fail` are proved under both solvers.
- *`--termination` keeps the checks*, as dropping them there changed no verdict. The
  new order of the tests applies there too.
- *Without pointer checks* the `ASSUME` raised no checks before either, so only the
  order changes.
- *Not solved.* A loop entered more than once gets no hypothesis
  (`find_single_instance_loops`), so a second `strlen` in the program can leave the
  property of the first row `UNKNOWN`. So does a search that follows another loop.
  Under `--ts-check` and the other `--ts-*` strategies loops have no flag and keep
  the checks.

The loop of step 1a, with `i` arbitrary and `p` of `n` bytes:

  ```c
  while (1)
  {
    if (p[0] == 7)
      break;
    if (i >= n)
      break;
    if (p[i] == 1)
      break;
    i++;
  }
  assert(p[0] == 7 || i >= n || p[i] == 1);
  ```

It applies directly, without an option (maintainer's decision, 2026-12-31).

**Step 0e. No-op-cycle guards.** Under `--termination` this drops the assumption
of a no-op-cycle guard over variables. A constant guard (`if (1)` at the end of a
loop body) still gives a wrong verdict: `regression/termination/github_6031`
depends on it, so it needs a maintainer's decision.

**Step 2. Integer lockstep.** Behind an option, under `--k-induction`. Acceptance:
`t == 2 * j` above is proved; `t == 3 * j` is not; candidates that are wrong on one
path, wrap, or start unequal are dropped and leave the verdict of plain
k-induction.

State on 2027-01-02. `--lockstep-invariants` is implemented on the branch and its
tests pass under both solvers. The work stopped there for step 0m (#14820).

- *Reuse.* The candidates are `ASSUME`s like the interval bounds, and the checker of
  `--check-interval-bounds` proves or drops them. They are added right before that
  check, so none can be assumed unchecked.
- *Two corrections to this plan.* Equalities that wrap are kept, as they hold modulo
  the width. So are those of variables that start unequal, as they relate distances.
- *Gain so far.* In `regression/k-induction`, `count_up_down`, `sum01` and
  `cpp_sum_class` go from `UNKNOWN` to proved under both solvers, and no expected
  failure is proved.
- *A false proof found in review.* k-induction's copy of `check(c)` at a loop head
  hid the iteration that breaks a candidate. The checker now leaves copies out
  (`lockstep_restated_claim_*`).
- *Limits seen.* When no step divides the other, the top bit of the relation is lost.
  Some proofs also need a bound on the variables.
- *Doubt about the goal.* In `string.c` a text search found no loop that moves two
  integers; the pairs are pointers. The gain for OMs may have to come from step 3.
- *Left to do.* Merge 0m and check the `--claim` number in
  `lockstep_restated_claim_fail`. Run the sweep again, as it predates the last
  changes, then the other suites, the unit tests and an assertions build. Count the
  candidates in OM loops with `--verbosity lockstep:9`.

*Measured on 2027-01-02*, on a local merge of master `4c2ed1295`, this branch, #14809,
#14820 and #14824. The count of candidates left to do above is done:

- *C: none in a library loop.* 62 small programs, each with one call to a string,
  `wchar`, `stdlib`, `stdio` or `math` function, ran the check. `qsort` and `bsearch`
  did not, as their step is disabled.
- *C++: 22, all dropped.* They are in `_ostream_utoa_base`, `_ostream_general` and
  `_ostream_fixed`, in every 12th test of `regression/esbmc-cpp/cpp`. The first is
  true and is proved in a C copy of the function. 13 of the 14 tests report the
  step as disabled, so nothing can be proved there; the last one, `ch2_21`, finds its
  bug before the step starts.
- *Python: 2, both proved*, in `__python_str_concat` (every 160th test).
- *Suites.* `k-induction*`, `loop-invariants`, `synth_loop_invariant_*` and the unit
  tests pass under Bitwuzla. Under Z3 (without `k-induction-parallel`)
  `cpp_priority_queue_size_bug` exceeds 200 s; §9 has it over 100 s.
- *Sweep.* `scripts/loop_invariant_sweep.py` over `regression/k-induction`
  (Bitwuzla, 10 s): the three proofs above gained, no wrong proof.

Two limits of the step come before any invariant, and decide whether steps 2 and 3
can gain anything for OMs:

1. *An indirect call disables the step for the whole program.* One `std::cout << 1u`
   after a loop is enough, as `ostream` calls its virtual `_discard`, and so is one
   virtual call in user code. In the C++ sample, run with `--max-k-step 2`, the step
   is disabled in 54 of 140 tests: 26 for an indirect call, and 26 because the havoc
   cannot cover a write through a pointer (a test can have both).
2. *A loop that writes through a pointer does not exit at the bound.* `havoc_loop`
   sets `exits_at_bound` only when the loop writes named variables alone. Otherwise
   the step goes on after the loop from a state that has not left it, and no claim
   that needs the exit condition can be proved. This is `UNKNOWN` with its
   equality proved:

   ```c
   #include <assert.h>
   unsigned nondet_uint(void);
   int main(void)
   {
     char b[70], *s = b;
     int n = nondet_uint() % 66, n0 = n, i = 0;
     while (n > 0)
     {
       s[i++] = 1;
       --n;
     }
     assert(i == n0);
   }
   ```

   With `exits_at_bound` forced on, in an experiment that is not sound in general,
   it is proved at both solvers, also with the loop in a callee. It is not proved
   without the equality, nor when the callee is called more than once.

So the order should change: first find when a loop that writes through a pointer may
exit at the bound, which needs a havoc that covers the write exactly. Copy and fill
loops, the largest named class of §2 after bounded counters, depend on it. Step 2
alone gains nothing measurable for C models.

**Step 3. Pointers and callees.** `buf` against `n`, `s1` against `s2`, `p` against
`count`. Offsets are compared only within one object. Acceptance: `memchr` and
`strcmp(s, s)` from §2 are proved through the library functions; overlapping and
unequal strings are not.

**Step 0k. Writes lost by the inductive step.** The havoc of a loop can leave a
pointer without an object that symex resolves: one that may hold a heap address, or
one kept in a union or array, gets none back (`pin_havoced_pointers`). Symex drops a
write through it. A pointer check reports that; under `--no-pointer-check`, as in
SV-COMP's reachability runs, nothing did, and `--k-induction` proved false claims at
k = 2 (`kind_lost_write*`). Two heap pointers swapped in a loop are enough.

- *Fix.* The step now checks, at the write, that the pointer is in an object it
  resolves. The check sits there and not on later claims, because the lost value can
  also close the branch that leads to a claim (`kind_lost_write_branch_fail`). It is
  never a hypothesis, as the base case does not make it. With `--multi-property` the
  step is disabled instead.
- *Exempt.* A write that no address flows into, which the base case drops too, and a
  write in a loop that the step traces to a pointer it resolves at the head. Being in
  a loop that the havoc covers is not enough: an earlier loop may have lost the
  pointer (`kind_lost_write_later_loop_fail`).
- *Cost.* No verdict of an existing test changes in `regression/k-induction` or in 871
  tests of other suites that induct, with a limit of 15 s, nor in `k-induction` with
  `--no-pointer-check` added to every test (10 s).
- *Still open.* `scanf` makes no claim on an unresolved destination (#14758), so
  there the step proves too much with pointer checks on as well.
- *For step 3.* A lockstep equality over pointers does not say which object they are
  in, so the pin has to cover heap pointers before it can gain anything here.

**Step 4. Nested loops.** Acceptance: `strspn` from §2. First find out why its
true invariant fails in the combined mode.

**Step 5. Evaluation.** A script with a fixed program list: feature on, feature
off, plain k-induction, three runs each. If step 2 or 3 proves nothing in the
regression suites or SV-COMP that step 1 does not, stop there and say so here.

**Step 0i. Loops bounded to one iteration.** With `--k-induction --unwindset 2:1`
this program was proved, although the claim fails for `n == 3`.
`--k-induction-parallel`, `--loop-invariant` and `--unwindsetname main:0:1` gave the
same verdict, and so did `--inductive-step --unwind 1`
and, without an option, `__ESBMC_unroll(0)`:

```c
unsigned nondet_uint(void);
int main(void)
{
  unsigned n = nondet_uint(), x = 0;
  while (x < n)
    x++;
  __ESBMC_assert(x != 3, "");
  return 0;
}
```

The step starts in a state that enters the loop. Cut after one iteration, a loop
tested at its head reaches neither its exit nor the next evaluation of the guard, so
the step has nothing to refute. The step is now disabled when it cuts a loop at a bound of 1 without an
unwinding assertion. The base case and the forward condition still run.

- *Measured.* With `--unwindsetname main:0:1` added to the 490 tests of
  `regression/k-induction` (8 s), master proves 25 tests that expect `FAILED` under
  Bitwuzla and 24 under Z3; now none is proved.
- *Cost.* Valid proofs are lost too, as the rule does not look at the shape of the
  loop: a `do`-`while` does reach its exit in one iteration. A bound of 2 is enough.
- *Not affected.* The transition-system extractor runs the step with `--unwind 1`,
  but keeps the unwinding assertion and models the back edge itself.
- *Tried first.* Dropping only the assumed entry condition is not enough: a loop
  entered at its test never runs its body in the step
  (`kind_single_iteration_past_head`).
- *For step 1.* Its argument needs the iteration before the violation, and so a
  bound of at least 2 for every loop. This step provides that.

## 8. Not covered

- C++ containers and Python lists: counted, but no property was tried.
- Contents after a copy loop: they need quantifiers or summaries.
- SV-COMP: not run.
- Peak memory: not measured.

## 9. Step 1 measured on top of the open steps

On 2027-01-02, with master at `55f391029`, steps 0g (#14675), 0i (#14697) and 0j
(#14737) merged, and the diff of step 1 applied. This repeats the measurement that
step 1 was waiting for.

- The first five programs of the table in §2, and the loop of step 1a, are proved at
  k = 2 under Bitwuzla and Z3. Without step 1 none is proved (limit 25 s).
- Variants of the five with no terminator when `n == 7`, and variants with a false
  claim, stay `FAILED` under both solvers.
- `k-induction`, `loop-invariants` and `synth_loop_invariant_*`: all 901 tests pass
  under Bitwuzla. Under Z3 900 pass, and `cpp_priority_queue_size_bug` runs over 100 s
  with step 1 and without it.
- Without the entry flag in the `ASSUME`, `while (n != 7) n++; while (a[n] != 0)
  { *p = *p + 1; n++; }` over `char a[7]` is proved, so the flag has to stay.
- Not measured: the C tests that call string functions, and step 0k (#14761), which
  was opened later.
