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
| 0h | the havoc of `--loop-invariant` misses writes through pointers (soundness) | in review, #14694 |
| 0 | library loops decide the inductive step (soundness) | merged, #14480 |
| 0b | unknown pointer targets in the inductive step (soundness) | merged, #14514 |
| 0d | claims on inserted instructions as hypotheses (soundness) | merged, #14568 |
| 0f | entry conditions no reachable state satisfies, under `--termination` (soundness) | merged, #14616 |
| 1 | no property checks on the entry condition k-induction assumes | tried twice, not opened; needs 0f and the changes in §7 |
| 2 | lockstep equalities, checked before the step assumes them | not started; needs 1 |
| 0e | no-op-cycle guards no reachable state satisfies, under `--termination` (soundness) | merged, #14602 |
| 1a | entry tests joined in program order; part of step 1 | tried, not opened; needs 0f |
| 3 | lockstep for pointers and for loops in callees | not started; needs 2 |
| 0i | the inductive step of a loop bounded to one iteration (soundness) | in review, branch `omi/kind-single-iteration-entry` |
| 4 | nested loops | not started; needs 2 |
| 5 | evaluation (Phase C) and stop-or-continue decision | not started; needs 2 |
| 0c | a call whose target a havoc drops disables the inductive step (soundness) | merged, #14515 |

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

**Step 1.** Let the havoced state at the loop head be s and the guard g. The
program evaluates g at the head, and that instruction keeps its checks in every
iteration. The `ASSUME(g)` is not part of the program: it only leaves out states
in which the loop would exit at once. Its checks are therefore not claims of the
program, and dropping them loses none. A read of g outside its object yields an
unconstrained value, so the `ASSUME` excludes no state on that account. The base
case and the forward condition do not execute the instruction
(`execution_state.cpp`). Whether a claim at the head may serve as hypothesis is
still decided by `inductive_claims.cpp`.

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
- *Declined:* threads, loops entered past the head, irreducible loops.
- *Vacuity.* An equality that holds on entry cannot contradict the entry states;
  the check of the kept set runs with `--check-vacuity`.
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

This replaces the exemption that step 1 needed for `--termination` because user
loops had no flag. Whether step 1 can now apply there is to be measured.

**Step 1. No property checks on the assumed entry condition.** In
`goto_symext::symex_assume`, pass `block_assertions` to `dereference` for an
`inductive_step_instruction`, as is done for `ends_path`. The experiment was
exactly that:

```diff
-  dereference(cond, dereferencet::READ, ends_path);
+  dereference(cond, dereferencet::READ,
+    ends_path || cur_state->source.pc->inductive_step_instruction);
```

Applied alone, this diff is unsound. On master before step 0b, a walk of a heap
list with `while (p->v != 0)` that ends in a NULL dereference became `SUCCESSFUL`:
the step saw only the node before the loop, and the check on the `ASSUME` was what
kept it from deciding. With step 0b the walk is `FAILED` again, and the first five
rows of §2 are still proved. Two more changes are needed:

- *`--termination` keeps the checks.* It gives user loops no entry flag, so the
  `ASSUME` is unconditional and can exclude every state. This program terminates
  at once, but the diff reports it as non-terminating:

  ```c
  char a[1000];
  int main(void)
  {
    unsigned i = 0, x = 0;
    unsigned *p = &x;
    char *s = a;
    for (unsigned j = 0; j != 1000; j++)
      while (s[i] != 0)
        i++;
    return 0;
  }
  ```

- *The argument of §6 needs correcting.* A read outside a zero-initialised array
  yields 0, not an unconstrained value, so the `ASSUME` can exclude the state. The
  entry flag is what makes that harmless: a state that fails the condition skips
  the havoc and the `ASSUME`. With the flag removed, a loop
  `while (a[n] != 0) { *p = *p + 1; n++; }` entered at `n == 1000` for
  `char a[1000]`, after a loop that counts to 1000, is proved safe. Pin it as
  `UNKNOWN` with `--max-k-step 4`. The argument also needs the havoc to cover every
  state at the head.

A second attempt (2027-01-01) marked the `ASSUME` only where the loop has an entry
flag, and not under `--termination`. Both programs above then keep their `UNKNOWN`,
and the first five rows of §2 are proved at k = 2 under both solvers. It stopped
at a false proof that master has too, which step 0d fixes: the check on the
assignment to the flag, on which the argument of §6 rests, could itself be a
hypothesis. What the next attempt has to settle:

- *The order of the guards.* `guardst` is unordered, so the flag and the `ASSUME`
  can read `p[i]` before the test `i >= 2` that protects it. Such a read is no
  access of the program. Join the guards in program order, and correct §6, which
  takes every read of g for one the program makes.
- *`--termination --loop-invariant`* gives user loops a flag, so that combination
  needs its own exemption.
- *A model loop called from two places* gets no hypothesis
  (`find_single_instance_loops`), so a second `strlen` in the program leaves the
  property of the first row `UNKNOWN`.

Evidence from before these findings, with a 10 s limit unless noted:

- all 432 comparable tests of `regression/k-induction`: no verdict changes, under
  Bitwuzla or Z3;
- 218 C tests that call string functions, run with `--k-induction` added (8 s,
  Bitwuzla): no wrong verdict, six proofs move from the forward condition to the
  inductive step, one timeout becomes UNKNOWN;
- 14 programs with a real defect (a missing terminator, one bad length out of
  1000, an overflowing `strcpy`, false claims about each result) stay FAILED,
  and the five new proofs of §2 hold, under both solvers.

Acceptance: the first five rows of the table in §2 as tests, each with a `_fail`
variant; a guard that dereferences a list pointer; two loops in sequence; a loop
entered twice. This changes `--k-induction` itself, so the PR needs
`needs-svcomp-run`. It applies directly, without an option (maintainer's decision,
2026-12-31).

**Steps 0e and 0f. Termination without empty assumptions.** Under `--termination`
the inductive step claims non-termination when no loop exit can be reached. An
assumption that no state satisfies therefore gives a wrong verdict.

- *Step 0e* drops the assumption of a no-op-cycle guard over variables. A constant
  guard (`if (1)` at the end of a loop body) still gives a wrong verdict:
  `regression/termination/github_6031` depends on it, so it needs a maintainer's
  decision.
- *Step 0f* is the entry condition of a user loop that is never entered. This
  program terminates and was reported as non-terminating:

  ```c
  char a[1000];
  int main(void)
  {
    unsigned i = 0, n = 1000;
    for (unsigned j = 0; j != 5; j++)
      while (i < n && a[i] != 0)
        i++;
    return 0;
  }
  ```

  The fix is described under step 0f above.

**Step 1a. Entry tests in program order.** `guardst` is a hash map keyed on
instruction addresses, so the flag and the `ASSUME` can read `p[i]` ahead of
`i >= n`, and an unrelated option such as `--z3` can change the order, and with it
the verdict. The change tried on 2027-01-01 keys it on the place in the body:

```diff
-using guardst = std::unordered_map<const instructiont *, guard2tc>;
+using guardst = std::map<size_t, guard2tc>;
...
+      const size_t position = conditions.positions.at(branch);
-        true_branch_guard[branch].add(g);
+        true_branch_guard[position].add(g);
-        false_branch_guard[branch].add(g);
+        false_branch_guard[position].add(g);
```

- *Gain.* With `i` arbitrary and `p` of `n` bytes, this loop is proved at k = 2,
  and is `UNKNOWN` without the change, under both solvers:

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

- *Why it waits for 0f.* The failing check on `p[i]` can hide the empty entry
  condition of step 0f, so this change alone adds wrong non-termination verdicts.
- *Step 0d is still needed with it.* A test that reads nothing the loop writes is
  dropped (`remove_unrelated_loop_cond`) and protects no later read.

**Step 2. Integer lockstep.** Behind an option, under `--k-induction`. Acceptance:
`t == 2 * j` above is proved; `t == 3 * j` is not; candidates that are wrong on one
path, wrap, or start unequal are dropped and leave the verdict of plain
k-induction.

**Step 3. Pointers and callees.** `buf` against `n`, `s1` against `s2`, `p` against
`count`. Offsets are compared only within one object. Acceptance: `memchr` and
`strcmp(s, s)` from §2 are proved through the library functions; overlapping and
unequal strings are not.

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
