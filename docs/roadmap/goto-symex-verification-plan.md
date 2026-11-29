# GOTO-SYMEX Formal Verification Plan

**Subsystem:** `src/goto-symex` — ESBMC's symbolic execution engine: the stage
that turns a GOTO program into an SSA formula (`symex_target_equationt`) for the
SMT backend.
**Verifier:** ESBMC itself (BMC + k-induction) on extracted kernels; Catch2
property/differential tests on the real classes (`unit/goto-symex/`);
whole-tool metamorphic oracles over `regression/`; sanitizers for the rest.
**Status (2026-11-29; body last revised 2026-10-01, `791ed8d1b8`):** **M0–M9 closed** as milestones (§10).
"§15 M9 (…)" has since become the running defect log: every soundness fix adds
a §9.2 row and a §15 entry under that heading, and the register now runs to
R75. §6.4 records the tier-ordering rule M1 produced. Except where §15 records a discharged
result, every harness below is a *proposal* and nothing here asserts a proof.
Findings not marked discharged in §9.2 remain *hypotheses with cited evidence*,
not confirmed end-to-end bugs.

M9 closed the §7.3 assumption register (H-A8 was its last live row), pinned all
three of R9's approximation claims, and fixed R10 and R15. Three rows were
**re-characterised rather than fixed**, which is the milestone's more useful
output: R4's unchecked lookups have no witness in 352 corpus inputs, so guarding
them would add branches nothing can show reachable; R8's "missed-bug direction"
is false, because stack lifetime is checked by `is_live_variable` and the
disabled block is superseded; and R29 — found by M9's own access-shape census —
is a **new High-severity false SUCCESSFUL**, partly fixed, with its residual
traced out of this subsystem into `src/pointer-analysis`.

**Still open (2026-10-01):**

- Not fixed, by the row's own record: **R4** (unchecked `*ns.lookup`, now 10
  sites, no witness), **R8** (the `#if 0` block in `symex_valid_object.cpp`
  is a dead-code candidate), and the **R25/R38** `--force-malloc-success` /
  `--force-realloc-success` exemption, open by decision and pinned KNOWNBUG by
  `force_malloc_success_unrepresentable` and
  `ptr_rel_huge_object_force_success`. H-A6 / R29 completeness stays open by
  design.
- Residuals recorded in the rows of R44, R49, R52, R54, R55, R60, R61, R64,
  R65, R68/R74, the second R69, R70 and R75. Each row says what is left.
- Self-verification: WI-4, WI-5 and WI-6 (§13.6).
- Scale (2026-11-28): symex is still quadratic at loop exits, in a store
  through an integer-derived pointer, and in the encoder's pairwise layouts.
  §16 measures each and plans Q1 to Q7.

Three identifiers each name two rows. **R37** has an "Open" row and a later
"FIXED" row; the fixed one is current (`ptr_rel_huge_object` is CORE). **R50**
has two rows whose residuals are both closed, the 3-D bound by R51 (#7490) and
`expand_row_stores` as bounded (#7591). **R69** names two different findings,
both fixed. R30 carries no FIXED marker but was fixed by #6783. R62, R63 and
R73 were never assigned.

R29's two bare-struct-member shapes were closed on 2026-08-12 (§15 M9 (R29
residual)). R6 got its witness and its fix (#6785); A6.4, carried since M6, is
discharged by the run-order invariant the engine now checks in release.

**Self-verification.** G12 and G13 are fixed (#7702, #7801, #7938), as are
G14–G17 (#7979, #7980); G14 was a symex abort from a frontend naming collision
that also gave a false SUCCESSFUL on ordinary C++ (**R53**, fixed).
`irep2_type.h` and `renaming.h` reach `VERIFICATION SUCCESSFUL` with an empty
`main`, which covers only their static initialisers. WI-4 is still open, and
G12 is no longer what blocks it: a driver that constructs a
`renaming::level1t` does not finish in 60 s, unwinding inside immer's HAMT
(§15 M9, WI-4 re-measured 2026-09-25). Whether `goto_symex_state.h` parses
depends on the host's fmt and immer headers: the log records it verifying on
macOS, and on Linux with fmt 10 it is a `PARSING ERROR`.

**Paths.** `src/goto-symex` was partitioned on 2026-09-10 (#7695). Paths and
line numbers written before then are pre-partition; §3 already says to treat
the symbol name as authoritative. Map a bare file name as follows:

| files | now under |
|---|---|
| `symex_{main,assign,goto,function,other,dereference,stack,valid_object}`, `dynamic_allocation`, `goto_symex.h`, `builtin_functions/` | `engine/` |
| `goto_symex_state`, `renaming` | `state/` |
| `execution_state`, `reachability_tree{,_cin}` | `scheduler/` |
| `symex_target{,_equation}`, `slice`, `symex_symmetry`, `features`, `ssa_step_algorithm` | `equation/` |
| `goto_trace`, `build_goto_trace`, `printf_formatter`, `xml_goto_trace`, `html`, `json`, `sarif` | `trace/` |
| `witnesses` | `witness/` |
| `ctest`, `pytest`, `test_gen_guard` | `testgen/` |

`symex_invariant` and `waypoint.h` stay at the top level. `level1_map.h` no
longer exists: since #7606 both renaming levels store their names in
`persistent_map` (`src/util/persistent_map.h`, an immer HAMT), so the
`std::unordered_map` container that §3, §4.1, the R3 row and §13.4 E1 describe
is not the shipped one, and R3's rehash argument does not apply to it.

Three follow-ups of the partition are not done, and no other document records
them: `util/ssa/{cache,fingerprint,goto_expr_factory}.h` and
`util/base/yaml_parser.h` still include goto-symex headers; `engine/goto_symex.h`
is still one file; and `engine/builtin_functions/io.cpp` includes
`trace/printf_formatter.h`, so only `testgen/` is unreachable from `symex_step`.

**Audience:** An engineer who will implement the harnesses and run the
verification tasks directly from this document.
**Companion:** none. `docs/irep2-verification-plan.md` was deleted on
2026-07-14 (`e6a384080e`) and its branch is gone; the references to it in
§2.4, §7.3 and §14 resolve only in git history. Its H-B4 harness is on master
as `unit/irep2/guard_algebra.test.cpp`. This document does **not** re-verify
irep2 internals.

> **Framing.** goto-symex is the last stage at which a defect is still
> *invisible*. Everything downstream — SMT encoding, the solver — faithfully
> answers the question symex asked. If symex asks the wrong question (a dropped
> guard conjunct, a stale SSA index, a sliced-away assignment, a pruned
> interleaving), the solver's answer is *correct* and ESBMC's verdict is
> *wrong*, with no diagnostic anywhere. Two failure modes, asymmetric in cost:
>
> | Mode | Symptom | Cost |
> |---|---|---|
> | **Unsound** — lost behaviour | `VERIFICATION SUCCESSFUL` on a buggy program | Silent. No user-visible signal. **P0.** |
> | **Incomplete** — added behaviour | `VERIFICATION FAILED` with a spurious counterexample | Noisy, triageable. P1. |
>
> This plan treats goto-symex as safety-critical and adopts the conservative
> stance: **assume subtle unsoundness exists until formally disproven.**

---

## 1. Verification objectives

1. **SSA well-formedness.** Every symbol written to the equation carries a
   fresh, monotonically increasing L2 index for its (base name, L1 activation,
   thread) key; no two assignment steps define the same SSA name; every symbol
   *read* is either previously defined, a declared free/nondet symbol, or a
   global with an initialiser. A violation silently aliases two distinct program
   values.
2. **Path-condition soundness.** The guard attached to every emitted step, and
   the guard produced by every merge (`merge_state_guards`, `phi_function`),
   must be *logically equivalent* to the disjunction of the concrete paths it
   represents — never stronger (lost behaviour) and never weaker (spurious
   behaviour).
3. **Merge completeness.** Every deferred path snapshot pushed into
   `framet::merge_state_map` is consumed by exactly one `merge_gotos` at its
   join point. No path is dropped, none is merged twice.
4. **Transformation equisatisfiability.** Every equation-level transformation
   that *removes* information — the slicer (`symex_slicet`, `simple_slice`,
   `claim_slicer`), constant propagation, `do_simplify` — preserves the
   satisfiability of every retained claim.
5. **Memory safety and absence of ESBMC-checkable UB** in the engine itself:
   no null dereference (the unchecked `*ns.lookup(...)` family), no dangling
   reference into a rehashed container, no container underflow
   (`previous_frame`), no unsigned wrap in counters/bounds.
6. **Abstraction soundness.** Every documented over-/under-approximation
   (value-set filtering, uninterpreted-function fallback, POR/MPOR pruning,
   state hashing, interval-domain guard pruning) must be *proven to be in the
   claimed direction*. An "over-approximation" that actually removes behaviour
   is an unsoundness wearing a comment.
7. **Determinism.** Two symex runs over the same GOTO program in the same
   configuration must produce byte-identical equations. Non-determinism
   (iteration order over pointer-keyed containers) makes every other result
   unreproducible and invalidates regression pinning. Held only modulo object
   numbering until R15 was fixed (§15 M9 (R15)); the wording is now literal.
8. **Release-mode enforcement.** Invariants that matter must hold in the
   *shipped* binary, not only under `assert()`. See **R1**.
9. **Regression durability.** Each discharged property is pinned by a
   check-in-able artefact (Catch2 case, `regression/` harness, or CI oracle)
   that fails if the property is re-broken.

---

## 2. Verification scope definition

### 2.1 The reach of ESBMC on this codebase — measured, not assumed

Two probes were run against `build/src/esbmc/esbmc` (ESBMC 8.4.0, this tree):

| Probe | Input | Result |
|---|---|---|
| **P-1** | `std::unordered_map<std::string, POD>` + `std::make_shared` + `assert`, `--unwind 4` | `VERIFICATION SUCCESSFUL`, 2132 VCCs, 4.6 s. ESBMC's C++ operational models cover a useful STL subset. |
| **P-2** | `#include <goto-symex/renaming.h>` with the real include paths | **`ERROR: PARSING ERROR`** — `no template named 'is_standard_layout' in namespace 'std'`, raised inside `immer/detail/combine_standard_layout.hpp` (pulled in by `level1_map.h`). |
| **P-2′** | same, re-run 2026-09-06 on 8.5.0 | **Parses with zero errors.** The row above is closed; the blocker is now conversion, not parsing — see §13.2 (G12/G13) and §15 M9 (self-verification re-measure). The paragraph below still holds, for that different reason. |

`src/goto-symex` is compiled `-std=gnu++23` (`build/compile_commands.json`) and
links `immer`, `fmt`, Boost, `BigInt`, `yaml-cpp` and the whole of `irep2`.
ESBMC's own C++ frontend regression tops out at C++20 (`regression/esbmc-cpp20`).
**Verifying a real goto-symex translation unit in place is not possible today**,
and claiming otherwise would produce vacuous "proofs".

P-2 is not merely a caveat to work around: it is a **bounded, enumerable
backlog of ESBMC operational-model gaps**, measured in §13. Closing it is
scheduled work in this plan (§13.6), because it converts part of Tier A from
*transcription* (which carries drift risk, §9.1) into direct verification of the
real code. §13 also records what closing it does **not** buy — the tractability
measurements there show whole-TU verification stays out of reach regardless.

The plan therefore splits targets into four honest tiers.

### 2.2 Tiers

| Tier | What it covers | Technique | Why this technique |
|---|---|---|---|
| **A — ESBMC-verifiable kernels** | Self-contained algorithmic cores lifted out of the template/library layer: SSA counter algebra, guard-merge selection, merge-queue conservation, slicer dependency closure, unwind-bound selection, MPOR dependency relation, frame lifecycle, equation context stack | Standalone reduced C/C++ harnesses driven by `nondet_*()` and `__ESBMC_assume`, verified with the full property flag-set | Once lifted, these are ordinary imperative code. ESBMC excels here and returns a *deterministic witness* on failure. |
| **B — Property / differential tests on the real classes** | Contracts that need the genuine engine: SSA well-formedness of produced equations, slicer equisatisfiability, renaming round-trip, phi-count laws, value-set merge monotonicity, run-to-run determinism | Catch2 in `unit/goto-symex/`, driving real symex via `unit/testing-utils/goto_factory.h` | The engine cannot be reduced without losing fidelity, but its *observable output* (the equation) is a first-class inspectable object. |
| **C — Whole-tool metamorphic / differential oracles** | Properties of the composed pipeline: transformation parity, solver parity, unwind monotonicity, POR parity, multi-property parity | Scripted sweeps over the existing `regression/` corpora comparing verdicts under semantically-equivalent flag pairs | These catch *composition* bugs that no unit test sees, at zero modelling cost, over the 1400 `CORE` inputs already in `regression/esbmc`. |
| **D — Not effectively verifiable here** | `immer` internals, `BigInt`/`fmt` internals, `std::atomic` ordering in irep2, the value-set/pointer-analysis fixpoint (`src/pointer-analysis`), the SMT backends | Sanitizers (the existing sanitizer job in `.github/workflows/ci-weekly.yml`), hand proof, the sibling irep2 plan | Documented, **not** claimed as proven. See §14. |

### 2.3 Prioritised component scope

The areas named in the verification brief, mapped to this tree and ranked. `P0`
= a defect is silently unsound; `P1` = wrong-but-visible or unsound only under a
non-default flag; `P2` = localised; `P3` = diagnostic only.

| Area (brief) | Primary code | Rank | Rationale |
|---|---|---|---|
| **Core symbolic execution logic** | `symex_main.cpp` (`symex_step`, `claim`, `assume`, `do_simplify`, `replace_nondet`), `symex_other.cpp` | **P0** | The dispatch that decides what becomes a VCC at all. |
| **State management** | `goto_symex_state.{h,cpp}`, `renaming.{h,cpp}`, `level1_map.h` | **P0** | SSA naming *is* the value semantics of the formula. |
| **Assignment / expression handling** | `symex_assign.cpp` (`symex_assign` + 13 `symex_assign_*` recursors) | **P0** | Structural lvalue decomposition; a wrong byte-extract/concat/bitfield update writes the wrong bits. |
| **Path exploration & merging** | `symex_goto.cpp` (`symex_goto`, `merge_gotos`, `merge_state_guards`, `phi_function`, `loop_bound_exceeded`, `get_unwind`) | **P0** | Lost path = missed bug, with no signal. |
| **Constraint generation** | `symex_target_equation.{h,cpp}`, `slice.{h,cpp}` | **P0** | The slicer is the only stage that *deletes* constraints. |
| **Function-call handling** | `symex_function.cpp`, `symex_stack.cpp` | **P1** | Frame/argument binding, recursion bounds, function-pointer target enumeration. |
| **Memory modelling** | `dynamic_allocation.cpp`, `symex_valid_object.cpp`, `symex_mem`/`symex_free`/`symex_realloc` in `symex_main.cpp` | **P1** | Allocation validity arrays; documented gaps (R8, R9). |
| **Pointer reasoning** | `symex_dereference.cpp` + `symex_dereference_statet` | **P1** | Consumes `src/pointer-analysis`; the *use* is in scope, the analysis is Tier D. |
| **Concurrency handling** | `execution_state.{h,cpp}`, `reachability_tree.{h,cpp}`, `symex_symmetry.cpp` | **P0 (when enabled)** | POR/MPOR, state hashing and symmetry reduction all *prune* interleavings. |
| **Solver-interface interaction** | `runtime_encoded_equationt` (`--smt-during-symex`), `symex_goto`'s `dual_unsat_exception` path | **P1** | Symex asking the solver mid-flight; a wrong `tvt` prunes a live branch. |
| **Trace / witness output** | `goto_trace.cpp`, `build_goto_trace.cpp`, `witnesses.cpp`, `sarif.cpp`, `html.cpp`, `json.cpp`, `ctest.cpp`, `pytest.cpp` | **P3** | ~6.8 kLOC. Wrong output is visible and non-load-bearing for the verdict. Explicitly **out of scope** except where a trace crash masks a verdict. |

Size context: ~22.4 kLOC total in `src/goto-symex`; ~10.2 kLOC is the execution
core listed above, the remainder is counterexample/trace/witness rendering.

### 2.4 Boundary with the irep2 plan

`guard2tc`'s set-algebra (`operator-=`, `operator|=`, the O(Δ) prefix walk) lives
in `src/irep2/irep2_guard.cpp` and is owned by `docs/irep2-verification-plan.md`
(H-A9/H-B4 there). **This plan verifies goto-symex's *use* of it** — that
`merge_state_guards` composed with `phi_function`'s `tmp_guard -= cur_guard`
yields a sound path condition *given* the algebra's contract (H-A2 below).
Likewise `expr2tc` lifetime/CRC/ordering are irep2's obligations. Where a
harness needs both, this document states which contract it *assumes* and cites
the irep2 harness that discharges it (§7.3).

---

## 3. Architecture overview

```
 goto_functionst ──► reachability_treet            (interleaving search: DFS over
                          │                         execution states; POR, state
                          │                         hashing, context bound)
                          ▼
                    execution_statet : goto_symext (one per explored interleaving;
                       │      │                     owns N thread states + the
                       │      │                     shared L2 renaming + value set)
                       │      └── threads_state[]  ──► goto_symex_statet  (per thread:
                       │                                 pc, guard, call_stack of
                       │                                 framet{level1, merge_state_map,
                       │                                 local_variables, va_*}, value_set)
                       │
                       ▼  goto_symext operations
        symex_step ─► symex_assign* / symex_goto / symex_function_call /
                      symex_decl / symex_dead / symex_assume / symex_assert /
                      symex_malloc|free|realloc / run_intrinsic
                       │
                       ▼  symex_targett interface (assignment/assumption/
                       │   assertion/branching/renumber/output)
              symex_target_equationt          (list<SSA_stept>)
                   or runtime_encoded_equationt (--smt-during-symex: push/pop
                       │                          straight into a live smt_convt)
                       ▼
             ssa_step_algorithm passes: symex_slicet / simple_slice / claim_slicer
                       ▼
                  smt_convt  (solvers/)
```

**Anchor convention.** Every reference names the enclosing symbol
(`Class::member` or free function) alongside a line hint. Treat the **symbol
name as authoritative** and the line number as a hint; re-`grep` before relying
on a line.

| Mechanism | Source of truth | One-line contract |
|---|---|---|
| L1 renaming (activation records) | `renaming::level1t::rename` / `::get_ident_name`, `renaming.cpp:96,43` | L0 symbol → per-frame instance; globals → `level1_global`, `__thread` globals → per-thread L1. |
| L1 storage | `persistent_map` (immer HAMT), `level1_map.h` | O(1) copy of `framet` on every branch snapshot; `find` returns a pointer into shared storage **invalidated by the next mutation**. |
| L2 renaming (SSA) | `renaming::level2t::make_assignment` / `::rename` / `::coveredinbees`, `renaming.cpp:344,155,230` | `make_assignment` bumps `entry.count`, publishes the new index and caches a propagated constant. |
| L2 key | `level2t::name_record`, `renaming.h:143` | `(base_name, rlevel, l1_num, t_num)` with a derived `hash` used as the primary compare key. |
| Constant propagation | `goto_symex_statet::constant_propagation{,_reference}`, `goto_symex_state.cpp` | An L2 entry may hold a `constant` that `rename` substitutes *in place of* the SSA symbol. |
| Branch split | `goto_symext::symex_goto`, `symex_goto.cpp:~200-291` | Push a `merge_statet` snapshot at the join pc; add `guard_expr` to one side and `!guard_expr` to the other. |
| Join | `goto_symext::merge_gotos` + `merge_state_guards` + `phi_function` + `merge_locality` + `merge_value_sets`, `symex_goto.cpp:326,293,393,370,382` | Disjoin guards, emit `ite` phi assignments for every variable whose L2 index differs, union locals and value sets. |
| Loop bound | `goto_symext::get_unwind` / `loop_bound_exceeded`, `symex_goto.cpp:525,497` | Precedence: loop-specific > function-specific > global; on exhaustion emit an unwinding *assertion*, or (with `--no-unwinding-assertions`) an *assumption* that truncates the path. |
| Equation | `symex_target_equationt::SSA_stept`, `symex_target_equation.h:94` | Flat list; `ignore` = sliced, `hidden` = suppressed from trace, `cond` = the encoded formula. |
| Slicing | `symex_slicet::run` + `slice_assignment`, `slice.h:101`, `slice.cpp:~230-300` | Reverse reverse-taint closure over `depends`; additionally elides array stores to indices proven never read (`index_reads`, `array_disqualified`). |
| Interleaving search | `reachability_treet`, `reachability_tree.{h,cpp}` | DFS over `execution_statet` clones; prunes by POR, `hit_hashes` state hashing, `--context-bound`. |
| POR | `execution_statet::check_mpor_dependency` / `calculate_mpor_constraints`, `execution_state.cpp` | Drops an interleaving when the last transitions of two threads are independent (no WW/RW/WR intersection). |
| State hashing | `state_hashing_level2t::make_assignment` / `generate_l2_state_hash`, `execution_state.cpp:~1342,1359` | Fingerprints (variable → value-hash); equal fingerprint ⇒ prune. Keyed by **L0** name (see R6). |
| Live solver queries | `runtime_encoded_equationt::ask_solver_question`, `symex_target_equation.h:307` | `--smt-during-symex`; `symex_goto` prunes a branch when the solver proves the guard constant. |

---

## 4. Component analysis

### 4.1 Classes, data structures, algorithms

**C1. `renaming::level1t` / `level2t`** (`renaming.{h,cpp}`, `level1_map.h`).
L1 = `persistent_map<name_record, unsigned>`; L2 = `std::unordered_map<name_record, valuet>`
where `valuet = {count, constant, node_id}`. Operations: `rename`,
`get_ident_name`, `get_original_name`, `make_assignment`, `coveredinbees`,
`current_number`, `rename_to_record`, `clone`.

**C2. `goto_symex_statet`** (`goto_symex_state.{h,cpp}`). Per-thread state:
`guard`, `global_guard`, `source`, `call_stack`, `num_instructions`,
`loop_iterations`, `function_unwind`, `realloc_map`, references to the shared
`level2` and `value_set`. Methods: `rename`, `rename_address`, `rename_type`,
`assignment`, `constant_propagation*`, `fixup_renamed_type`, `gen_stack_trace`.

**C3. `goto_symex_statet::framet`** — one activation record: `level1`,
`merge_state_map`, `local_variables`, `declaration_history`, `return_value`,
`entry_guard`, `va_index`/`va_cursor`, `stack_frame_total`, function-pointer
target list. **C3′. `merge_statet`** — the deliberately-narrower deferred-path
snapshot (`level2` clone, `value_set`, `guard`, `num_instructions`,
`thread_id`, `local_variables`, `interval_snapshot`).

**C4. `goto_symext`** (`goto_symex.h`, ~1455 lines of declarations). The
operation set: `symex_step`, `symex_assign` + 13 `symex_assign_*` members (the
`_rec` dispatcher plus 12 structural cases: `symex_assign_{symbol,structure,
array_structure,union,extract,typecast,array,member,if,byte_extract,concat,
bitfield}`), `symex_goto`, `symex_function_call*`,
`symex_decl`/`symex_dead`, `symex_assume`/`symex_assert`/`claim`,
`symex_malloc`/`alloca`/`realloc`/`free`/`cpp_new`/`cpp_delete`, `symex_va_arg`,
`symex_printf`, `run_intrinsic` (22 `intrinsic_*` members incl. `memset`/`memcpy`/
`memmove`/`memcmp`/`memchr`, thread primitives, atomics).

**C5. Merge machinery** — `merge_gotos`, `merge_state_guards`, `phi_function`,
`merge_locality`, `merge_value_sets`, `record_branch_sibling`.

**C6. Loop/recursion bounding** — `get_unwind`, `get_unwind_recursion`,
`loop_bound_exceeded`, `unwind_set` / `unwind_func_set` /
`loop_id_to_func_index`.

**C7. `symex_target_equationt`** — the SSA step list, `convert` (incl. the
`vacuity_mode` encoding), `clear_assertions`, `push_ctx`/`pop_ctx`,
`reconstruct_symbolic_expression`/`replace_rec`, `check_for_duplicate_assigns`,
`clone`. **C7′. `runtime_encoded_equationt`** — incremental variant with
`scoped_end_points`, `cvt_progress`, `ask_solver_question`.

**C8. Slicers** (`slice.{h,cpp}`) — `symex_slicet` (reverse taint + per-index
array-store elision), `simple_slice`, `claim_slicer`.

**C9. `execution_statet`** — N-thread container, `ex_state_level2t` /
`state_hashing_level2t`, thread creation/termination, atomic sections, monitors,
MPOR bookkeeping (`thread_last_reads`/`writes`, `dependency_chain`),
`get_expr_globals`, `analyze_assign`/`analyze_read`.

**C10. `reachability_treet`** — DFS over execution states, `hit_hashes`,
`ever_written_globals`, `address_taken_globals`, `--schedule` mode,
`setup_next_formula`.

**C11. Memory model** — `dynamic_allocation.cpp`
(`default_replace_dynamic_allocation`: `valid_object`, `deallocated_object`,
`dynamic_size`, `invalid_pointer` lowering against `__ESBMC_alloc` /
`__ESBMC_is_dynamic`), `symex_valid_object.cpp`, `track_new_pointer`,
`dynamic_memory` list, `add_memory_leak_checks`.

**C12. Pointer handling** — `symex_dereference_statet` (`dereference_failure`,
`get_value_set`, `has_failed_symbol`, `is_live_variable`, `rename`),
`goto_symext::dereference`.

**C13. Symmetry reduction** — `symex_symmetry.cpp` (thread symmetry over the
produced equation).

### 4.2 Representation invariants — the properties to assert

| ID | Invariant | Established / relied on by | Enforcement **today** |
|---|---|---|---|
| **I1** | For a fixed `name_record`, `valuet::count` is strictly increasing across `make_assignment` calls; every published L2 index is used by exactly one defining step. | `level2t::make_assignment` | `assert(entry.count <= count)` in `coveredinbees` — **debug only** |
| **I2** | An L2 `name_record` key is *stable* across the `rename(lhs,count)` call inside `make_assignment` — i.e. the callee's `current_names[...]` resolves to the caller's entry, so the index `coveredinbees` stores is the one `entry.count` then publishes. | `make_assignment` → `coveredinbees` | **unenforced** in code; comment "This'll update entry beneath our feet" (R3). Pinned by `unit/goto-symex/renaming.test.cpp` (§15 M1) |
| **I3** | `rename` is idempotent: a symbol already at `level2`/`level2_global` is returned unchanged. | `level2t::rename` early-return | by construction |
| **I4** | `get_original_name` ∘ `rename` = identity on the L0 form; renaming level never decreases along a path. | `renaming_levelt::get_original_name` | **unenforced** |
| **I5** | Constant propagation is semantics-preserving: substituting `valuet::constant` for the SSA symbol yields an equisatisfiable formula. | `level2t::rename` (`expr = it->second.constant`) | **unenforced** |
| **I6** | Every `merge_statet` pushed at pc *P* is consumed by exactly one `merge_gotos` at *P*; `pop_frame` never discards a non-empty `merge_state_map`. | `symex_goto`, `merge_gotos`, `framet::merge_state_map` | `assert(call_stack.back().merge_state_map.size()==0)` in `pop_frame` — **debug only** (R2) |
| **I7** | Post-merge guard ≡ (guard_cur ∨ guard_merge); the phi `ite` selects `merge` value exactly under the merge path condition. | `merge_state_guards`, `phi_function` | **unenforced** |
| **I8** | A phi assignment is emitted iff the variable's L2 index differs between the two states **and** the variable exists in both; the excluded names (`goto_symex::guard!`, `symex::invalid_object`) are provably safe to skip. | `phi_function` filter chain | **unenforced** |
| **I9** | `merge_value_sets` produces a **superset** of both inputs (over-approximation direction). | `merge_value_sets` → `value_sett::make_union` | **unenforced** |
| **I10** | No two assignment steps in an equation define the same SSA name. | whole engine | `check_for_duplicate_assigns` **logs** a message; never fails (R5) |
| **I11** | Slicing preserves equisatisfiability of every retained claim: a step marked `ignore` is not read by any retained step. | `symex_slicet::run_on_*` | **unenforced** |
| **I12** | Array-store elision precondition: index *i* of array version *v* is never read downstream **and** *v* is not disqualified. | `slice_assignment`, `index_reads`, `array_disqualified` | **unenforced** |
| **I13** | `push_ctx`/`pop_ctx` on the equation are LIFO and restore the exact step-list prefix. | `symex_target_equationt::push_ctx`, `scoped_end_points` | **unenforced** |
| **I14** | POR drops an interleaving only when the two transitions are genuinely independent (`check_mpor_dependency` false ⇒ commutative). | `check_mpor_dependency`, `calculate_mpor_constraints` | **unenforced** |
| **I15** | State-hash equality implies concrete-state equality (no false collision ⇒ no over-pruning). | `generate_l2_state_hash`, `hit_hashes` | **unenforced**; hash keyed by L0 name (R6) |
| **I16** | `previous_frame()` is called only with `call_stack.size() ≥ 2`. | `goto_symex_statet::previous_frame` (`*(--(--end()))`) | **unenforced** (R7) |

### 4.3 Criticality ranking

Classified along the four axes named in the brief.

| Rank | Component | Soundness | Completeness | Performance | Solver interaction |
|---|---|---|---|---|---|
| **P0** | C1 renaming / SSA (I1–I5) | ✱ silent aliasing of distinct values | — | — | wrong terms |
| **P0** | C5 merge / phi (I6–I9) | ✱ lost path, wrong `ite` | spurious CE | — | wrong path condition |
| **P0** | C8 slicer (I11, I12) | ✱ dropped constraint ⇒ SAT where UNSAT | — | ✱ the whole point | fewer/wrong asserts |
| **P0** | C4 `symex_assign_*` recursors | ✱ wrong bits written | — | — | wrong encoding |
| **P0** | C9/C10 POR, state hashing, symmetry (I14, I15) | ✱ pruned interleaving | — | ✱ the whole point | — |
| **P1** | C6 unwind bounding | truncation under `--no-unwinding-assertions` | ✱ bounded by design | ✱ | assumption steps |
| **P1** | C7′ `runtime_encoded_equationt` | branch pruned on a wrong `tvt` | — | ✱ | ✱ direct |
| **P1** | C11/C12 memory & pointers | over-/under-approx (R8, R9) | ✱ | — | validity arrays |
| **P2** | C2/C3 frame lifecycle (I16) | crash, not wrong answer | — | — | — |
| **P3** | trace/witness renderers | — | — | — | — |

---

## 5. Property catalogue

Every Tier-A harness runs the full property flag-set. Mapping of the brief's
required property list onto ESBMC flags and goto-symex targets.

| # | Property | Why it matters here | Applies to | ESBMC flag / encoding |
|---|---|---|---|---|
| **P1** | Memory safety (bounds, invalid deref, UAF, leak) | The engine crashes mid-verification ⇒ no verdict; worse, a masked crash under `NDEBUG` ⇒ corrupt verdict | C1 (`persistent_map::find` pointer lifetime), C2/C3 (`previous_frame`), C11 | bounds/deref checks **on by default**; `--memory-leak-check` |
| **P2** | Absence of null dereference | 8 unchecked `*ns.lookup(...)` sites (R4) | `phi_function`, `symex_function_call_code`, `dynamic_allocation`, `symex_valid_object` | default deref check; model `lookup` as returning nondet-null |
| **P3** | Bounds safety | index math in intrinsics (`memcpy`/`memcmp` byte loops), `dependency_chain[t][t]`, `threads_state[i]` | C4 intrinsics, C9 | default; `--unsigned-overflow-check` for index arithmetic |
| **P4** | Invariant preservation (I1–I16) | These *are* the correctness argument of symex | all P0 components | `assert` in harness; §4.2 table is the checklist |
| **P5** | State consistency | A `merge_statet` must stay consistent with the state it snapshotted (L2 clone vs shared `value_set`) | C3′, C5 | modelled state pair + `assert` after each op |
| **P6** | Correct symbolic-state updates | `assignment()` must update L2 **and** value set **and** emit exactly one step | C1, C2 | conservation assertions (counts before/after) |
| **P7** | Correct path-condition propagation | Objective 2 | C5, C6 | equivalence to a naive reference over all valuations |
| **P8** | Correct SSA generation | Objective 1 | C1, C7 | freshness/monotonicity assertions; Tier-B validator |
| **P9** | Preservation of symbolic-expression semantics | Constant propagation, `do_simplify`, `fixup_renamed_type` must not change meaning | C2, `do_simplify` | differential: with/without `--no-simplify` (H-C2) |
| **P10** | Deterministic behaviour under equivalent inputs | Objective 7 | whole engine | H-B2 (in-process double run), H-C timestamped reruns |
| **P11** | Internal consistency of generated constraints | No duplicate SSA definition; no use-before-def; guard symbols defined before use | C7 | Tier-B equation validator (H-B1) |
| **P12** | Arithmetic overflow / underflow | `count + 1`, `num_instructions`, `stack_frame_total`, unwind counters, `idx - it` style index math | C1, C6, C4 | `--overflow-check --unsigned-overflow-check` |
| **P13** | Division / modulo by zero | element-size divisions in `memcpy`/`memset`/byte-extract lowering | C4 | on by default |
| **P14** | Uninitialised data | `level2t::name_record`'s defaulted ctor leaves `lev`/`l1_num`/`t_num`/`hash` indeterminate (R10) | C1 | model read-before-write explicitly; MSan for the real class |
| **P15** | UB (shift, conversion, lifetime) | hash combining, `renaming_level` enum casts, reference-into-container lifetime | C1, C9 | `--ub-shift-check`, `--overflow-check` |
| **P16** | Termination of engine loops | the slicer worklists, `run_next_function_ptr_target`, MPOR fixpoint | C8, C4, C9 | `--k-induction` **with convergence** (never `--no-unwinding-assertions`) |

---

## 6. Harness design strategy

### 6.1 Rules (each is a review gate)

1. **Lift, don't inline the world.** For a Tier-A kernel, transcribe the exact
   arithmetic/indexing/decision logic from the cited symbol into a
   self-contained `.c`/`.cpp` file, driven by `nondet_*()`. Model `expr2tc` as
   an integer handle, `irep_idt` as an integer, a guard as a conjunct bitmask.
   Fidelity is only required for what the property observes.
2. **Every assumption cites a source.** Each `__ESBMC_assume(...)` in a Tier-A
   harness carries a comment naming the `file:symbol` that establishes it. An
   assumption with no citation is a defect in the harness.
3. **Every Tier-A assumption is discharged by a Tier-B check.** This is the
   central anti-over-constraining device: if H-A1 assumes "the L2 key is stable
   across `rename`", then a Tier-B Catch2 case must assert that the *real*
   engine never violates it over the `regression/` corpus. Undischarged
   assumptions are listed in §7.3 as an explicit debt register.
4. **Bound the shape, not the values.** Cap sequence lengths / thread counts /
   variable counts with a small nondet bound (`__ESBMC_assume(n <= K)`), prove
   at `K`, then re-run at `K+1`; for the unbounded claim, switch to
   `--k-induction` and **require convergence**.
5. **One passing + one failing harness per property.** The `_fail` twin
   perturbs the kernel (removes the guard, drops the `+1`) and must produce
   `VERIFICATION FAILED`. A property whose `_fail` twin still passes has no
   discriminating power and is rejected.
6. **Reachability probe in every harness.** End each Tier-A harness body with a
   `__ESBMC_assert(0, "reachability probe")` behind a nondet flag, or run a
   companion `--unwind`-identical variant asserting `0` at the same point; the
   probe **must** report `FAILED`. This is what distinguishes "proved" from
   "the code was never reached".
7. **Never pair `--no-unwinding-assertions` with a reachability or
   unbounded-safety claim** (repo rule; empirically yields false SUCCESSFUL on
   truncated loops).
8. **Dual-solver agreement** (Bitwuzla + Z3) for every P0 result.

### 6.2 Verification boundaries and stub inventory

| Stub | Replaces | Fidelity kept | Fidelity dropped | Justification |
|---|---|---|---|---|
| `sym_t = {name:int, l1:int, tid:int, l2:int}` | `symbol2t` / `expr2tc` | the four identity fields the L2 key uses | type, operands, refcounting | The SSA property is a property of *names*; operand structure is irep2's obligation. |
| `map_t` = fixed-capacity array + linear probe | `std::unordered_map<name_record, valuet>` | key equality semantics, insert/find/erase, **rehash-invalidates-references** | bucket policy, allocator | Reference invalidation is exactly what I2/R3 is about; a faithful model must keep it. |
| `guard_t` = `unsigned` bitmask over ≤ 6 conjunct literals | `guard2tc` | conjunction, disjunction, difference, `is_false` | expression sharing, simplification | Path-condition *logic* is what P7 asserts; the algebra's implementation is irep2's H-A9/H-B4. |
| `step_t = {kind, lhs, rhs_reads[], guard, ignore}` | `SSA_stept` | dependency structure and `ignore` flag | source locations, traces, output payloads | The slicer's contract is purely dependency-structural. |
| `solver_answer()` → nondet `{TRUE,FALSE,UNKNOWN}` | `ask_solver_question` | the three-valued contract | actual satisfiability | Models a *correct* solver; a wrong solver is out of scope. Under-constraining here is deliberate: it forces symex to be correct for every legal answer. |
| `lookup(name)` → nondet `sym*` **including null** | `namespacet::lookup` | nullability | symbol table contents | Nullability is the property under test (R4). Assuming non-null would be the classic unrealistic assumption. |

### 6.3 Avoiding over-constraint: what harnesses must *not* assume

A forbidden-assumption list, enforced at review:

- ✗ `assume(lookup(n) != NULL)` — that is R4's bug.
- ✗ `assume(call_stack_size >= 2)` before `previous_frame` — that is R7's bug,
  unless the caller-side precondition is *itself* cited and separately proven.
- ✗ `assume(guard_cur && guard_merge` are disjoint`)` — true for a 2-way `if`,
  **false** for N-way merges at a shared join and for function-pointer merges.
- ✗ `assume(array indices are constant)` in the slicer harness — the
  `array_disqualified` path exists precisely for symbolic indices.
- ✗ `assume(single thread)` in any harness whose property is claimed for
  concurrent runs.

### 6.4 Tier B first — a rule learned from M1

The tier table in §2.2 lists A before B, and M0/M1 read that as an ordering.
It is not one. **Tier A proves things about a transcription; only Tier B and
Tier C observe the shipped C++.** A Tier-A harness is therefore justified only
when a property cannot be observed from outside the engine — and §15's M1 entry
shows the cost of ignoring that: the moment H-A1's stub grew from an array index
to the real `name_record` key behind a hash-probed map, it went from 163 VCCs
and 4 s to 4371 VCCs and no verdict inside the plan's own 30 s budget. Fidelity
to the real key and ESBMC-tractability pull in opposite directions, so a Tier-A
harness faithful enough to be worth trusting is often one ESBMC cannot discharge.

The rule for every remaining harness in §7:

1. **Ask what the equation already shows.** Any property expressible over the
   `symex_target_equationt` the engine actually produced — SSA well-formedness,
   phi counts, slicer equisatisfiability, determinism — belongs in
   `unit/goto-symex/`, with zero modelling and zero drift.
2. **Then ask what a whole-tool oracle shows** (§7.4), for composition
   properties over the 1400 `regression/esbmc` CORE inputs.
3. **Only then write Tier A**, for internal decisions the equation does not
   expose (the held-reference hazard of R3, a `previous_frame` precondition, an
   MPOR independence relation), and keep the stub at the smallest fidelity the
   property observes — a Tier-A harness that times out proves nothing at all.

§11.3's acceptance criteria already say "timed out is never SUCCESSFUL". This
section says the same thing one step earlier: prefer the tier that cannot time
out, and cannot drift.

---

## 7. Proposed harnesses

Each entry: **target**, **preconditions**, **assertions**, **invocation**,
**anti-vacuity twin**. Code is a faithful sketch; the implementer transcribes the
cited symbol exactly.

### 7.1 Tier A — ESBMC-verifiable kernels

#### H-A1 — SSA freshness & monotonicity (P0, I1)
**Target:** `renaming::level2t::make_assignment` + `::coveredinbees`
(`renaming.cpp:344,230`).
**Model:** `map_t` keyed by `(name,l1,tid)`, `valuet{count,node}`; a nondet
sequence of ≤ K assignments to nondet keys; a `seen[]` set of published
`(name,l1,tid,l2)` quadruples.
**Assertions:**
- `A1.1` after each `make_assignment`, `count_after == count_before + 1` and no
  unsigned wrap;
- `A1.2` the published quadruple was never published before (freshness);
- `A1.3` two distinct keys never publish the same quadruple (injectivity);
- `A1.4` `coveredinbees`' `assert(entry.count <= count)` holds as a *proved*
  postcondition, not a debug assert.
**Invocation:** `--overflow-check --unsigned-overflow-check --memory-leak-check`
(+ a `--k-induction` variant for unbounded K).
**Twin (`_fail`):** replace `entry.count + 1` with `entry.count` → A1.2 fails.

#### H-A2 — Merge guard & phi selection soundness (P0, I7/I8)
**Target:** `merge_state_guards` + `phi_function`'s selection chain
(`symex_goto.cpp:293,393`).
**Model:** guards as bitmasks over ≤ 6 nondet boolean literals; `-=` modelled by
its *contract* (difference such that `(g_cur ∨ g_mrg) → (diff ↔ g_mrg)`, the
obligation discharged by irep2 H-A9), `|=` as union; two nondet values
`v_cur`,`v_mrg`; the three-way selection exactly as coded.
**Assertions:** for every valuation of the literals,
- `A2.1` `g_cur ∧ ¬g_mrg → merged == v_cur`;
- `A2.2` `g_mrg ∧ ¬g_cur → merged == v_mrg`;
- `A2.3` `g_cur ∧ g_mrg → merged ∈ {v_cur, v_mrg}` and matches the *later*
  writer under the code's own ordering;
- `A2.4` post-merge guard ≡ `g_cur ∨ g_mrg`, **including** the
  `merge_state_guards` shortcut branches (one side false ⇒ return the other);
- `A2.5` no valuation satisfies the post-merge guard but neither input guard
  (no invented path).
**Twin:** drop the `state.guard.is_false()` special case in
`merge_state_guards` → A2.4 fails on the truncated-path input.
**Note:** A2.3 is the highest-value assertion in this plan; N-way merges are
exercised by parameterising the harness to 3 incoming states.

#### H-A3 — Merge-queue conservation (P0, I6)
**Target:** `symex_goto`'s push into `framet::merge_state_map`, `merge_gotos`'
reverse drain + `erase`, `goto_symex_statet::pop_frame`.
**Model:** map pc → list; nondet interleaving of push/drain/pop-frame ops.
**Assertions:** `pushed == drained` at end; no drain of an empty list; **a
`pop_frame` with a non-empty map is a violation** (promoting the debug-only
`assert` to a proved obligation — R2).
**Twin:** allow `pop_frame` to discard → conservation fails.

#### H-A4 — Slicer dependency closure & dead-store elision (P0, I11/I12)
**Target:** `symex_slicet::slice_assignment` / `slice_assume` /
`slice_renumber` / `collect_dependencies` / `scan_array_uses`
(`slice.cpp`, `slice.h:101-252`).
**Model:** ≤ 6 `step_t`s over ≤ 3 scalars and 1 array of ≤ 4 constant indices,
plus one symbolic-index read to exercise `array_disqualified`; two evaluators —
*full* (all steps) and *sliced* (steps with `ignore` skipped, elided stores
rewritten to identity).
**Assertions:** for all nondet inputs, the retained assert's truth value is
identical under both evaluators (equisatisfiability, `A4.1`); no retained step
reads a symbol defined only by an ignored step (`A4.2`); `index_reads`
propagation is monotone (`A4.3`).
**Twin:** delete the `array_disqualified` consultation → `A4.1` fails on the
symbolic-index input.

#### H-A5 — Unwind-bound selection & truncation semantics (P1, C6)
**Target:** `goto_symext::get_unwind`, `loop_bound_exceeded`
(`symex_goto.cpp:525,497`).
**Assertions:** precedence loop-specific > function-specific > global (`A5.1`);
`max_unwind == 0` ⇒ never stop (`A5.2`); in `loop_bound_exceeded`, exactly one
of {unwinding assertion, unwinding assumption, partial-loops no-op} is taken,
and the assumption branch is taken **only** when `no_unwinding_assertions`
(`A5.3`); after either branch the state guard is strengthened by
`¬cond` (`A5.4`).
**Twin:** swap the loop-specific / function-specific precedence → A5.1 fails.

#### H-A6 — MPOR independence relation (P0, I14)
**Target:** `execution_statet::check_mpor_dependency` +
`calculate_mpor_constraints`.
**Model:** T ≤ 3 threads, V ≤ 3 variables, nondet read/write sets as bitmasks.
**Assertions:** `A6.1` symmetry `dep(j,l) == dep(l,j)`; `A6.2` **completeness**:
if a genuine conflict exists (WW, WR, or RW on a shared variable) then `dep` is
true — a missed dependency is the unsound direction; `A6.3` read-read never
forces a dependency (the optimisation is retained and justified); `A6.4` the
`dependency_chain` update preserves transitive closure.
**Twin:** delete the "we wrote what that reads" clause → A6.2 fails.

#### H-A7 — Frame lifecycle & va_list cursor (P2, I16)
**Target:** `framet` ctor, `new_frame`, `pop_frame`, `previous_frame`,
`va_index`/`va_cursor` (`goto_symex_state.h:151-244,301-322`), `argument_assignments`.
**Assertions:** `previous_frame` is never evaluated with size < 2 (`A7.1` — the
`*(--(--end()))` UB); `va_cursor ≥ va_index` monotone and never wraps (`A7.2`);
`local_variables` of a popped frame are removed from L2 exactly once (`A7.3`);
`stack_frame_total` accumulation does not overflow (`A7.4`).
**Twin:** call `previous_frame` on a 1-frame stack → deref failure.

#### H-A8 — Equation context stack LIFO (P1, I13)
**Target:** `symex_target_equationt::push_ctx`/`pop_ctx`,
`runtime_encoded_equationt::scoped_end_points`/`cvt_progress`.
**Assertions:** balanced push/pop restores the exact step prefix (`A8.1`);
`pop_ctx` without a matching `push_ctx` is a violation (`A8.2`);
`cvt_progress` never points past the list end (`A8.3`).
**Twin:** pop one extra context → A8.2 fails.

#### H-A9 — Reference-into-container lifetime (P0-mem, I2/R3)
**Target:** the `valuet &entry` reference in `make_assignment` held across the
virtual `rename(lhs,count)` call.
**Model:** the `map_t` stub with an explicit `rehash-on-insert` that invalidates
outstanding references (modelled as a generation counter); the callee either
re-keys (insert ⇒ possible rehash) or hits the same key.
**Assertions:** `A9.1` the callee's key equals the caller's key (I2); `A9.2` if
`A9.1` is violated, the subsequent `entry.count`/`entry.constant` write is a
use-after-invalidation — the harness *demonstrates* the failure mode, pinning
why I2 must be asserted.
**Twin:** the harness's `_fail` variant is the re-keying callee.

#### H-A10 — Null-safe symbol lookup (P2/R4)
**Target:** the eight `*ns.lookup(...)` sites (`phi_function` `symex_goto.cpp:433`;
`symex_function.cpp:159`; `symex_valid_object.cpp:47`; `dynamic_allocation.cpp:66,92,105,118,143`).
**Model:** `lookup` returns nondet-null; the surrounding decision logic as coded.
**Assertions:** no null dereference on any path (`A10.1`); for each site, the
*claimed* precondition ("the name is always in the symbol table") is stated as a
citation or the site is reported as a defect.
**Twin:** none needed — the unfixed transcription *is* the failing variant; land
as `KNOWNBUG` until the fix, per §11.

### 7.2 Tier B — property / differential tests on the real engine (`unit/goto-symex/`)

All use `goto_factory::get_goto_functions` (`unit/testing-utils/goto_factory.h`)
to build real GOTO programs from C source strings, then run real symex and
inspect the produced `symex_target_equationt`.

| ID | Property | Method | Detects |
|---|---|---|---|
| **H-B1** | **SSA well-formedness validator** (P8/P11, I10) | Walk `SSA_steps`: (a) every assignment `lhs` is a `symbol2t` at `level2`/`level2_global`; (b) no SSA name is defined twice — promote `check_for_duplicate_assigns` from `log_status` to a hard check (R5); (c) every symbol read is previously defined, a `nondet$`/`NULL`/`INVALID` free symbol, or a global; (d) guard symbols are defined before use | The entire class of stale-index / aliasing bugs. **Highest-value single artefact in this plan** — reusable as an assertion inside every other Tier-B test. |
| **H-B2** | **Determinism** (P10) | Run symex twice in one process over the same program; compare the two equations step-for-step (kind, `crc` of `cond`, `guard`, `ignore`). **Qualified, §15 M4 (H-B2)**: strict equality holds only for programs creating no dynamic/invalid object; elsewhere the comparison must canonicalise object numbering (R15) | Iteration-order nondeterminism over pointer-keyed containers (`std::set<expr2tc>` in `thread_last_reads/writes`; the `generate_l2_state_hash` comment already concedes cross-run instability) |
| **H-B3** | **Slicer equisatisfiability** (P0, I11) | Build equation; clone; slice the clone; solve both per-claim with the real backend; assert identical per-claim verdicts on ≥ 30 small programs incl. arrays with symbolic indices. **Discharged by H-C1 instead, §15 M5 (H-A4/H-B3)**: 1328 corpus inputs at 0 divergences beats 30 programs; the per-claim residue moves to H-C7 | Slicer unsoundness on real formulas — the honest complement to H-A4 |
| **H-B4** | **Renaming round-trip** (I3/I4) | For each `SSA_stept`, `get_original_name` of `lhs` equals the L0 symbol; `rename` is idempotent; the level never decreases along the step list | `fixup_renamed_type` / `rename_address` regressions |
| **H-B5** | **Phi laws** (I8) | For 2-branch programs: the set of *program variables* receiving a phi == the set written by at least one arm; **zero** phi for untouched variables. **Corrected, §15 M4 (H-B5)**: this row originally said "written *differently* in both", which the code does not do — `phi_function` filters on the L2 index differing, not the value | Over- and under-generation of phi nodes |
| **H-B6** | **Value-set merge monotonicity** (I9) | After `merge_value_sets`, assert the result ⊇ both inputs (using `value_sett` API). **Run, §15 M9: I9 discharged, no defect** — `unit/goto-symex/value_set_merge.test.cpp`; an *intersecting* `make_union` is caught by 3 of 5 cases, while *deleting* the union is caught by none, and cannot be | An accidental intersection — a silent unsoundness |
| **H-B7** | **Assumption-discharge suite** (§6.1 rule 3) | For each Tier-A assumption in §7.3, an assertion on the real engine that it holds over the corpus | Over-constrained Tier-A proofs |
| **H-B8** | **Incremental-equation parity** (I13) | Same program with and without `--smt-during-symex`; assert identical claim count and per-claim verdicts. **Run at Tier C instead, §15 M7: 1358 agreed, 3 diverged → R19**, a per-property false PASSED | `runtime_encoded_equationt` ctx-stack bugs |

**Infrastructure note (blocking).** `unit/goto-symex/CMakeLists.txt` currently
has its single `new_unit_test(...)` **commented out** ("Our current CMake is
having some weird dependencies… It makes no sense for this test to depend on
solvers"). Tier B cannot start until this is fixed: the link set
`symex;solvers;gotoalgorithms;pointeranalysis;util_esbmc;langapi` must build.
This is milestone **M0** and is a genuine prerequisite, not boilerplate.

### 7.3 Undischarged-assumption register

Maintained as the harnesses land; an entry may not be closed without a Tier-B
discharge or an explicit, reviewed waiver.

| Assumption used by | Statement | Discharged by |
|---|---|---|
| H-A1, H-A9 | The L2 `name_record` key is stable across `make_assignment`'s inner `rename` (I2) | **Discharged**, §15 M9 (H-B7) — `renaming.test.cpp`'s "make_assignment publishes a fresh increasing L2 index" asserts the entry `coveredinbees` updated is the one keyed by the caller's key, over five successive publications |
| H-A2 | `guard2tc::operator-=` satisfies `(g_cur ∨ g_mrg) → (diff ↔ g_mrg)` | **irep2 plan** H-A9/H-B4 — cross-document dependency |
| H-A2 | Incoming merge guards may overlap (no disjointness assumed) | by construction (not assumed) |
| H-A4 | Every `with2t` store the slicer elides has a `symbol2t` source and constant index | **Discharged**, §15 M9 (H-B7) — `assumption_discharge.test.cpp` checks it on every elided store and censuses the excluded shapes; struct member stores are excluded by their `constant_string2t` field, which the census now pins |
| H-A6 | `thread_last_reads/writes` contain *all* accesses of the last transition, including through pointers | **Refuted twice.** R11 → **R18** (one-level resolution losing a nested dereference) was fixed by **#6550**. The completeness this row asks for is now *checked* rather than assumed — a 21-shape census, §15 M9 (H-A6) — and it failed: five shapes holding the pointer in an aggregate were missed, recorded as **R29**. R29 is now fixed (§15 M9 (R29 fix), (R29 residual)) and the census re-runs **21/21 agreeing with `--no-por`**, dual-solver, §15 M9 (H-A6 re-census). The row stays **refuted**: extending the same census by two shapes immediately found **R31** (`int **pp = &s.p; **pp = 1`, a false SUCCESSFUL on ordinary C) plus a struct-punning shape that is UB. R31 is now fixed and the census runs **27/28**, §15 M9 (R31 fix) — but that round also showed the 21/21 above was over-stated, since an array element reached through a pointer into the array was failing all along under a spelling the enumeration had recorded as passing. R31's own section then declared its one remaining gap witnessless, and the next probe witnessed it as **R32** (a symbolic array index, false SUCCESSFUL on both solvers, §15 M9 (R32)). Every extension of this census has found a defect, one extension falsified the census's own result, and one falsified the *closing claim* of the round that made it — which is the argument against ever discharging this row by enumeration. **R33** sharpens that argument from the other side: code review of R31's fix found a false SUCCESSFUL on `&s.v[1]`, a shape more common than several the census does cover, which all twenty-eight enumerated shapes walked past. Enumeration is bounded by the model of failure that generates it; reading the neighbouring branch is not. With R31, R32 and R33 fixed the repository's 22 shapes all agree with `--no-por`, §15 M9 (census re-run) — the first round whose count is reproducible from the tree rather than from a scratch directory. The only divergences left are two strict-aliasing shapes that C11 6.5p7 leaves undefined |
| H-A8 | `push_ctx`/`pop_ctx` calls are balanced by the caller (`reachability_treet`) | **Discharged**, §15 M9 (H-A8) — `context_stack.test.cpp` on a real `runtime_encoded_equationt` over a real solver: an exhausted 49-interleaving exploration lands back on depth 0, having reached 9. Deleting the setup `push_ctx` fails it *and* SIGSEGVs, which is the UB the row's failure mode predicted |
| all Tier A | `nondet` solver answers are *sound* (no wrong TRUE/FALSE) | out of scope — solver backends are Tier D |

### 7.4 Tier C — whole-tool metamorphic oracles

Scripted sweeps over existing corpora. Each is a *pure verdict comparison*: no
modelling, no assumptions, and a divergence is always a real bug in one of the
two configurations.

| ID | Relation | Corpus | Detects |
|---|---|---|---|
| **H-C1** | verdict(default) == verdict(`--no-slice`) | `regression/esbmc` CORE (1430 of 1574 dirs) | Slicer unsoundness/incompleteness end-to-end. **Run, §15 M5: 1328 agreed, 0 diverged**, 67 inconclusive, 35 skipped |
| **H-C2** | verdict(default) == verdict(`--no-simplify`) | same, minus tests selecting an approximate arithmetic encoding | Simplifier / constant-propagation semantic drift (P9). **Run, §15 M5: 1174 agreed, 11 diverged** — R16 (10, incompleteness) and R17 (1, false SUCCESSFUL, since **fixed**; the `--no-slice` composition turned out to be a symptom, and its residual is R25). **Re-measured §15 M9 (R16): 1198 agreed, 3 diverged**, 206 inconclusive, 55 skipped, 42 abstract — seven of the M5 entries agree again, and what is left is `github_252` (R16) plus the `github_1257` pair (**R28**). The relation's premise fails for `--ir`/`--ir-ieee`/`--fixedbv`, where the encoding rather than the simplifier decides the verdict, and the oracle now reports those as `abstract` rather than comparing them. The inconclusive count is **not** the loaded machine it was first attributed to: it is `--no-simplify` costing two orders of magnitude more on the inputs it strands, so no practical bound recovers them — §15 M9 (H-C2 residue). **Re-measured whole-corpus after #6781 and #6783, §15 M9 (H-C2 re-measured): 1299 agreed, 2 diverged, 120 inconclusive** (37 no-verdict, 83 timeout), 55 skipped, 42 abstract. 101 inputs the relation had never been able to compare now agree and **no new divergence appeared**, so the residue concealed no defect; the 2 are R28's `github_1257` pair, and R16's `github_252` now agrees |
| **H-C3** | verdict(bitwuzla) == verdict(z3) | same | Encoding assumptions that only one solver tolerates. **Run, §15 M7: 1269 agreed, 0 diverged** |
| **H-C4** | verdict(default) == verdict(`--no-por`) and == verdict(`--state-hashing`) | `regression/esbmc-unix`, `regression/esbmc` concurrency tests | POR / state-hashing over-pruning (I14, I15). **Run, §15 M6: 258/0 and 255/0 — clean, but the R18 witness is a program the corpus does not contain** |
| **H-C5** | verdict(default) == verdict(`--no-interval-symex-guard`) | `regression/esbmc`, `regression/k-induction` | Interval-domain guard pruning (the documented hazard at `symex_goto.cpp:57-79`). **Run, §15 M7: 1360 agreed, 0 diverged** |
| **H-C6** | **Unwind monotonicity**: FAILED at `--unwind k` ⇒ FAILED at every `k' > k` | loop-bearing subset | Lost counterexamples when the bound grows — a pure soundness relation, no oracle needed |
| **H-C7** | per-claim verdicts under `--multi-property` == the individual `--claim N` runs | `regression/esbmc` multi-assert tests | Claim/slice interaction bugs (cf. recent `multi_property_check` fixes). **Run, §15 M7 (cont.): 326 compared, 1 diverged** (`github_1655` = R19); the 4 first reported were oracle artefacts |

**Cost control.** H-C1/C2/C3 are the cheap wins (one extra run per test).
Run them as a scheduled (nightly/weekly) CI job, not per-PR; H-C6 needs 2–3 runs
per test and should be scoped to a curated ~200-test subset.

---

## 8. Property matrix

Rows = components (§4.1); columns = the brief's property list. Cell = harness
ID(s). `—` = not applicable; `§14` = deferred with rationale.

| Component ＼ Property | Mem-safety | Null-deref | Bounds | Invariant | State consistency | Symbolic update | Path condition | SSA | Expr semantics | Determinism | Constraint consistency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **C1** renaming / L2 | H-A9 | — | — | H-A1 | H-A1 | H-A1,H-B4 | — | **H-A1,H-B1** | H-B4 | H-B2 | H-B1 |
| **C2** `goto_symex_statet` | H-A7 | — | — | H-B4 | H-B4 | H-A1 | — | H-B1 | H-C2 | H-B2 | H-B1 |
| **C3/C3′** frames / merge_statet | **H-A7** | — | H-A7 | H-A3 | H-A3 | — | — | — | — | — | — |
| **C4** `symex_assign_*` + intrinsics | H-A10 | H-A10 | H-A10 | — | — | H-B1 | — | H-B1 | H-C2 | H-B2 | H-B1 |
| **C5** merge / phi | — | **H-A10** | — | **H-A2** | H-A3 | H-B5 | **H-A2** | H-B5 | — | H-B2 | H-B1 |
| **C6** unwind bounding | — | — | — | H-A5 | — | — | H-A5 | — | — | — | H-C6 |
| **C7** equation | H-A8 | — | H-A8 | H-A8 | H-A8 | — | — | **H-B1** | — | H-B2 | **H-B1** |
| **C7′** runtime-encoded | H-A8 | — | H-A8 | H-A8 | H-B8 | — | — | — | — | — | H-B8 |
| **C8** slicer | — | — | H-A4 | **H-A4** | — | — | H-A4 | — | — | — | **H-B3,H-C1** |
| **C9** execution_state / POR | — | — | H-A6 | **H-A6** | H-A6 | — | — | — | — | H-B2 | H-C4 |
| **C10** reachability_tree | — | — | — | H-A6 | — | — | — | — | — | H-B2 | H-C4 |
| **C11** memory model | H-A10 | **H-A10** | — | R8/R9 | — | — | — | — | — | — | — |
| **C12** pointer / deref | — | — | — | H-B6 | H-B6 | H-B6 | — | — | — | — | — |
| **C13** symmetry reduction | — | — | — | §14 | — | — | — | — | — | — | H-C4 |

**Coverage summary.** Every P0 component has at least one Tier-A *and* one
Tier-B/C artefact. The pointer analysis behind C12, the SMT backends, and
symmetry reduction's algebraic argument are explicitly deferred (§14), not
silently claimed.

---

## 9. Soundness risk assessment

### 9.1 Risks intrinsic to the harnesses

| Risk | Concrete failure mode in *this* subsystem | Mitigation | Detection |
|---|---|---|---|
| **Over-constraining** | H-A2 assumes incoming merge guards are disjoint (true for a 2-way `if`, false at an N-way join or a function-pointer combine) ⇒ the `ite` selection bug is unreachable in the model and "proved" | Rule 2 (cite every assumption) + Rule 3 (Tier-B discharge) + §6.3 forbidden list; parameterise the merge arity to 3 | H-B7 asserts the shapes actually occurring; if a shape appears that the model excluded, the harness is invalid |
| **Under-constraining** | H-A1 lets `count` start anywhere ⇒ a counterexample at `count = UINT_MAX` that real symex cannot reach; triage pressure then weakens the property | Triage every CE by trying to realise it as a C input; only tighten with a *cited* precondition | CE-realisation log; an unrealisable CE that cannot be excluded by a cited precondition is escalated, not silently assumed away |
| **Missed reachable behaviour** | Modelling only 2 threads (real POR bugs need 3); only constant array indices (the `array_disqualified` path needs a symbolic one); only forward gotos (backward = loops) | Bound-and-increment (Rule 4): prove at K, re-prove at K+1, k-induct for the general case; explicitly include one symbolic index and one backward goto in every relevant harness | A property that holds at K but fails at K+1 is reported as *bound-dependent*, never as proved |
| **Unrealistic assumptions** | `assume(ns.lookup != NULL)`; assuming `assert()` is active (it is **not** — R1); assuming single-threaded symex | §6.3 forbidden list is a review gate; every harness states its build mode and must be reasoned about under `NDEBUG` | Review checklist (§11.4) |
| **Masking defects (transcription drift)** | A Tier-A kernel is a *copy*; the real `phi_function` changes and the harness keeps proving the old code | Each harness header records `file:symbol` **plus a checksum of the cited region**; a CI job recomputes it and fails when the region changes without the harness being touched | `scripts/verification/symex/drift_check.py` (deliverable D7) |
| **Vacuous proofs** | `assume(false)` from contradictory preconditions; the assert sits after an unreachable branch; `--no-unwinding-assertions` truncates the loop and everything after is unreachable | Mandatory `_fail` twin (Rule 5); mandatory reachability probe (Rule 6); banned flag pairing (Rule 7); **reject any run whose log shows `0 remaining` VCCs after simplification** | Acceptance criteria §11.3 parse the `Generated N VCC(s), M remaining` line |
| **Cross-document gap** | H-A2 assumes the irep2 guard-algebra contract; if the irep2 plan is never executed the assumption is load-bearing and unproven | §7.3 register lists it as a *cross-document dependency*; it may not be closed locally | Register review at each milestone |
| **False assurance from Tier C** | Tier-C parity passing means "the two configurations agree", **not** "both are correct" (a bug present in both is invisible) | State this in every Tier-C report; pair with Tier A/B, never cite Tier C alone as a soundness proof | Report template |

### 9.2 Code-level findings (hypotheses with cited evidence)

Ranked by (impact × likelihood). **None is confirmed as a live end-to-end bug by
this document** — each is a prioritised target for the cited harness.

| ID | Severity | Finding / hypothesis | Evidence | Harness | Recommended action |
|---|---|---|---|---|---|
| **R1** | **High (systemic)** — discharged, §15 M3 | **The shipped binary enforces none of goto-symex's invariants.** There are **113 `assert(...)` in `src/goto-symex/*.cpp` and 5 in the headers**, and **all 674 TUs in this build carry `-DNDEBUG`** (`build/compile_commands.json`, RelWithDebInfo). Every invariant in §4.2 marked "debug only" — including `pop_frame`'s merge-map emptiness (I6) and `coveredinbees`' monotonicity (I1) — is a **no-op in release**. A violation is silent and unbounded. | `grep -c 'assert(' src/goto-symex/*.cpp`; `-DNDEBUG` in all 674 compile commands | H-A1, H-A3 | Introduce a release-checked `SYMEX_INVARIANT(cond, msg)` (CBMC's `INVARIANT` pattern) and promote the ~10 load-bearing asserts (I1, I2, I6, I16) to it. Measure the cost; gate the rest behind an `--expensive-asserts` build option. |
| **R2** | **High (soundness)** — enforced, §15 M3 | `pop_frame` discards `merge_state_map` under a debug-only `assert`. In release, a frame popped with pending merges **silently drops those paths** ⇒ missed bug, no diagnostic. | `goto_symex_statet::pop_frame`, `goto_symex_state.h:310` | H-A3 | Promote to `SYMEX_INVARIANT`; add H-B1-adjacent runtime check counting pushed vs merged snapshots per frame. |
| **R3** | **Medium (soundness) — re-characterised, §15 M1** | `make_assignment` holds `valuet &entry` — a reference **into** `current_names` (`std::unordered_map`) — across the virtual call `rename(lhs_symbol, entry.count + 1)`, which reaches `coveredinbees` and performs `current_names[key]`. This is safe *only because* the recomputed key is identical (the symbol is still L1 at that point, as `make_assignment` sets `symbol.rlevel` only *after* the call), so `operator[]` finds rather than inserts. **The invariant is unasserted.** The originally-hypothesised consequence — rehash ⇒ dangling `entry` ⇒ use-after-free — **does not hold**: [unord.req.general]/9 states rehashing "does not invalidate pointers or references to elements", and only erasing an element invalidates references to it, which `coveredinbees` never does. The real consequence of a re-keying callee is a **correctness** one: `coveredinbees` would bump a different entry, `make_assignment` would then publish the caller's *stale* `entry.count`, and two distinct program values would share an SSA name — an I1/I10 violation, silently unsound. | `renaming::level2t::make_assignment`; `::coveredinbees`; comment "This'll update entry beneath our feet"; [unord.req.general]/9 | `unit/goto-symex/renaming.test.cpp` (Tier B, discharged) | Severity downgraded from memory safety to soundness. The invariant still deserves an assertion — promote to `SYMEX_INVARIANT` with R1 (M3). No restructure needed: re-`find`ing after the call would buy nothing the standard does not already give. |
| **R4** | **Medium (crash → no verdict)** — swept, no witness, §15 M9 (R4) | **Eight unchecked `*ns.lookup(...)` dereferences.** `namespacet::lookup` returns `nullptr` on miss (as `renaming.cpp:15-21` itself demonstrates by checking). A miss ⇒ null deref ⇒ SIGSEGV mid-verification. `phi_function`'s site is the most exposed: it filters only `goto_symex::guard!` and `symex::invalid_object` before looking up an arbitrary merged variable's base name. | `symex_goto.cpp:433`; `symex_function.cpp:159`; `symex_valid_object.cpp:47`; `dynamic_allocation.cpp:66,92,105,118,143` | H-A10 | Add checked lookups with a diagnostic (`log_error` + controlled abort) or prove the precondition per site and record it as a cited comment. |
| **R5** | **Medium (soundness detector disabled)** — discharged, §15 M4 | `check_for_duplicate_assigns` — the *only* in-tree checker for the core SSA invariant I10 — merely `log_status`es duplicates and then reports "Checked N insns". It never fails, and nothing calls it in a normal run. | `symex_target_equationt::check_for_duplicate_assigns`, `symex_target_equation.cpp` | H-B1 | Turn it into a validator returning a bool; run it under a debug/CI flag over the whole regression corpus. |
| **R6** | **Medium (unsound pruning, opt-in flag)** — mechanism pinned, §15 M6 (cont.); witnessed and **FIXED** by **#6785**, §15 M9 (R6) | `state_hashing_level2t::make_assignment` keys `current_hashes` by the **L0** original name, acknowledged in-code ("XXX — consider whether to use l1 names instead. Recursion, reentrancy."). Two states that differ only in the L1 activation of a recursive local therefore fingerprint identically ⇒ `hit_hashes` prunes a genuinely different state ⇒ missed interleaving. Severity is bounded by `--state-hashing` being opt-in. | `execution_state.cpp:~1342-1378`; `reachability_treet::hit_hashes`, `reachability_tree.h:352` | H-A8-style model + **H-C4** | Key by the L1 name record (or mix call-stack depth into `generate_hash`). The unproven step is the "equal fingerprints are bisimilar" claim at `reachability_tree.cpp:420`: the fingerprint omits call-stack depth, so two states at one pc with equal L0→value maps but different recursion depths collide while resuming into different continuations. H-C4's state-hashing leg is clean (255/0) and four targeted programs produced no verdict-changing prune, so a witness must make the bug reachable *exclusively* behind the colliding state. **Witness found and fixed, §15 M9 (R6): recursion is not required.** One function called from two sites stands at one pc with one L0 map and returns to different places, which collides just as well and is far easier to build; `f(); f(); assert(0);` behind a cswitch point is missed under `--state-hashing` and reported without it, on both solvers. Depth would not have separated those two states either — they sit at equal depth — so the remedy this row proposed is insufficient, and **#6785** mixes each frame's `calling_location` instead. |
| **R7** | **Low–Medium (UB) — refined, §15 M1** | `previous_frame()` computes `*(--(--call_stack.end()))` with no size check. `call_stackt` is a `std::vector<framet>`, so at size 1 this evaluates `--begin()`, forming a pointer before the start of the array — undefined by [expr.add]/4 **whether or not it is dereferenced**, not merely a bad read. The second clause of the original finding ("returns a reference a subsequent `pop_frame` invalidates") does **not** hold: `pop_back` invalidates only the reference to the erased last element, and `previous_frame` returns the second-to-last. The precondition holds today by construction — the sole call site does `new_frame(...)` on the preceding line — but nothing states it in the shipped binary (R1). | `goto_symex_statet::previous_frame`; sole caller `goto_symext::symex_function_call_code`; [expr.add]/4 | `unit/goto-symex/frame_lifecycle.test.cpp` (Tier B, discharged) | Add a release-checked precondition **as part of R1's `SYMEX_INVARIANT` work in M3**, so the macro lands once with its cost measured; index (`call_stack[size() - 2]`) rather than decrementing an iterator. |
| **R8** | **Medium (documented model gap)** — **re-characterised, §15 M9 (R8): the missed-bug clause is false** | `is_valid_object` returns `false` for **every** non-static, non-dynamic symbol: the stack-scope branch is `#if 0`'d out with "XXX re-enable to be able to check for stack-var-out-of-scope problems". Stack-object validity is therefore not modelled, and `dynamic_allocation.cpp` compensates by *assuming* `invalid_pointer` applies only to dynamic objects ("we never update `__ESBMC_alloc` for stack ptrs"). Net effect on stack-lifetime bugs (use-after-scope) is a **missed-bug** direction. | `goto_symext::is_valid_object`, `symex_valid_object.cpp:85-118`; `dynamic_allocation.cpp:110-116` | H-A10 + a targeted `regression/esbmc` use-after-scope corpus | Quantify with a dedicated corpus before attempting a fix; the fix is a model change, not a patch. |
| **R9** | **Low–Medium (approximation direction unproven)** — **all three pinned**, §15 M9 (R9) and M9 (R9 cont.) | Three documented "sound over-approximation" claims are unproven: value-set filtering after a pointer havoc (`symex_assign.cpp:554-576`), the non-scalar uninterpreted-function fallback (`symex_function.cpp:418-449`), and the function-pointer target enumeration over an over-approximated value set (`symex_function.cpp:806-839`). Each *argues* the direction in a comment; none was checked. | cited lines; `unit/goto-symex/overapproximation.test.cpp` | H-B6 + H-C1/H-C3 | All three are now Tier-B predicates over the produced equation, each mutation-confirmed: disabling the compatibility filter, and dropping its empty-list guard, fail one case apiece. **Claim 1 is pinned too** — the `pc->inductive_step_instruction` gate is reachable after all, since `goto_k_induction` is a free function a fixture can run over a `goto_factory` program (§15 M9 (R9 cont.)). Its two cases separate three mutants: keeping the sinks, keeping only the sinks, and deleting the `!filtered.empty()` guard, the last of which silently costs a dereference its safety checks. |
| **R10** | **Low (latent UB)** — **FIXED**, §15 M9 (R10) | `renaming::level2t::name_record`'s `name_record() = default` leaves `lev`, `l1_num`, `t_num` **and the derived `hash`** indeterminate (contrast `level1t::name_record`, which initialises `base_name("")`). No current default-construction site was found, but a future one (`std::optional`, map default-insert, array of records) would read indeterminate memory in `compare`/`hash`. | `renaming.h:143-214` | `unit/goto-symex/renaming.test.cpp` (Tier B, discharged) | **Fixed.** Default member initialisers on all four fields, and the hash computation factored into a private `compute_hash()` both constructors call — the fix has to give `hash` a value *consistent with* the fields, not merely a defined one, because `compare()` short-circuits on it. Not latent in the weak sense the row implied: with the original `= default`, a test that merely default-constructs a record **traps** (SIGTRAP, exit 133). |
| **R11** | **Confirmed — mechanism corrected, see R18, §15 M6** | MPOR's independence decision consumes `thread_last_reads`/`thread_last_writes`, populated via `get_expr_globals`, which resolves pointer operands through the *current* value set. If a write through a pointer whose value set is incomplete (or whose entry is `unknown`) is missed, the dependency is missed and an interleaving is dropped — **unsound**. `get_expr_globals` also early-returns entirely under `--data-races-check-only`. | `execution_statet::get_expr_globals`, `check_mpor_dependency`; `reachability_treet::ever_written_globals`/`address_taken_globals` | H-A6 (relation) + **H-C4** (end-to-end) | **Answered.** An `unknown` entry does not force a conservative dependency — the `dest` loop skips anything that is not an `object_descriptor2t` over a `symbol2t`, with no fallback. But that is *not* the reachable defect: the witness in R18 shows the missed dependency comes from resolving only **one** pointer level, so a nested dereference is recorded against the intermediate pointer. R11's suspicion was right and its stated mechanism was wrong. Superseded by R18. |
| **R13** | **Medium (silent under-verification) — confirmed and fixed, §15 M2 (cont.)** | **`--unwindsetname` never matched a loop.** `unwind_func_set` was keyed by `user_name_to_usr(name)`, which appends a `#` terminator (clang's C++ USR spelling), while `loop_id_to_func_index` was keyed by the goto function-map id, which for a C function is `c:@F@f` with no terminator. The `count(unwind_key)` in `get_unwind` therefore always missed and the global `--unwind` silently won, so a user raising the bound for one function got the lower global bound and a verdict covering less than they asked for. A second defect in the same option: the `name:index:bound` field split scanned left-to-right, so the documented USR form (`c:@F@f#:0:11`) split inside the `c:` prefix. Neither was caught because all five `unwindsetname` regression tests ran without a global `--unwind` and so passed vacuously. | `goto_symext::goto_symext`, `symex_assign.cpp:66-120`; `get_unwind`, `symex_goto.cpp:525`; `user_name_to_usr`, `usr_utils.cpp:29` | `unit/goto-symex/unwind.test.cpp` (Tier B, discharged) | Fixed: both sides now key on the name `--show-loops` prints (`usr_to_user_name`), and the field split scans from the right. Three non-vacuous regression tests added; `unwindsetname_03_priority` corrected to the loop number the program actually has. |
| **R14** | **High (missed bug, default configuration)** — I10 violated on a real input, found by R5's repaired detector, §15 M4; **FIXED** by **#6650** | With `--double-assign-check` made to fail, `regression/esbmc/github_286_3` produces an equation that **defines one SSA name twice**: `…@F@getNumbers2@numbers2?1!0&0#1`, the L2 index 1 of a local array in a function that returns a dangling pointer to it. Two definitions of one name are two constraints `x#1 == e1` and `x#1 == e2` on the same variable; where the right-hand sides disagree the conjunction is unsatisfiable, which silently removes that path from the formula — the missed-bug direction. One input in ~900 swept. Not yet characterised: which two steps emit it, and whether the two right-hand sides can differ. | `symex_target_equationt::check_for_duplicate_assigns` under `--double-assign-check`; `regression/esbmc/double_assign_check_local_array` (CORE since #6650) | H-B1 | **Fixed by #6650.** The scope exit was the emitter, as this entry guessed: `pop_frame` *erased* the local's L2 record rather than retiring it, so the counter restarted and a later write through the returned dangling pointer re-issued the index the declaration had already used. The fix advances the counter on frame exit, leaving reads through the dangling pointer unconstrained. Re-measured 2026-08-03: the pin is CORE and `github_286_3 --double-assign-check` matches its `test.desc`. |
| **R15** | **Low (reproducibility, latent collision)** — found by H-B2, §15 M4 (H-B2); **FIXED**, §15 M9 (R15) and §15 M9 (R15 regression) | **Object numbering leaks across symex runs in one process.** `execution_statet::dynamic_counter` and `dereferencet::invalid_counter` are `static thread_local` and reset nowhere, so a second exploration in the same process names its objects from where the first stopped: the same program under the same options yields `symex_dynamic::dynamic_1_array` on the first run and `dynamic_2_array` on the second. The sibling `nondet_count` is a plain instance member the constructor zeroes, so the asymmetry is unintended rather than a design choice. The equation is therefore not a function of (program, options) alone. No wrong verdict follows — the names only need to be *fresh*, and monotonic counters are fresh — so this is a reproducibility defect, and objective 7's "byte-identical" wording is unachievable as stated. **Latent second-order risk:** `thread_local` means two threads each start at 0, so if symex is ever parallelised (§14.6) two threads would mint *colliding* object names into a shared context. | `execution_state.cpp:21`, `execution_state.h:583`; `dereference.cpp:23,538`, `dereference.h:281`; contrast `nondet_count` reset at `execution_state.cpp:104` | `unit/goto-symex/determinism.test.cpp` (Tier B, pinned) | **Fixed**, and the first placement of the fix was wrong in the way the prescription predicted it would not be. `reset_dynamic_counter()` and `reset_object_counter()` are called from `setup_for_new_explore` rather than the `execution_statet` constructor, but unguarded that regressed `--incremental-bmc`: `bmct::run` calls `setup_for_new_explore` once per k iteration while the symbol state persists, so iteration k+1 re-mints a name iteration k bound at another type and Bitwuzla aborts on a sort-width mismatch in `mk_eq`. The reset is therefore taken only when the context holds no `symex_dynamic::` object yet (`reachability_tree.cpp`, `!context_has_objects`), which is where an *independent* run begins rather than where any exploration does — landed with #6774. The predicted `test.desc` churn did not materialise: nothing in the corpus matches `dynamic_[0-9]+` or `invalid_object[0-9]+`, so the numbering was never pinned. Objective 7's "byte-identical" wording is achievable and the determinism harness asserts it strictly |
| **R27** | **High (missed bug, default configuration)** — found by M8 triage, §15 M8 (cont. 6); filed as **#6558**, fixed by **#6571**; **renumbered from R23**, which §15 uses for the compound-assignment defect | **A real race is lost when the guarded branch writes its own guard variable back to the falsifying value.** Nine lines: `t1` loops twice over `if (receive) { assert(i < 1); receive = 0; }` while `main` sets `receive = 1` after `pthread_create`. The racy schedule — `i=0` reads 0 and skips, `main` writes 1, `i=1` reads 1 and the assertion fires — is explored and reported when the branch body is empty, writes a *different* variable, or writes `receive = 1`. Only `receive = 0` loses it. **On that schedule the added write never executes before the violation**, since the body is skipped at `i=0` and the assertion fires before reaching the write at `i=1`, so provably-unexecuted code is removing a counterexample. **No flag recovers it:** `--no-por`, `--context-bound 8`, `--state-hashing`, `--no-slice` and `--no-interval-symex-guard` all still report SUCCESSFUL, which rules out POR, the context bound, state hashing, the slicer and the interval-domain guard pruning that was the natural suspect. **Narrowed further, §15 M8 (cont. 7):** the loss needs all three of — `t1` guards on X, `t1` writes X in the guarded body, and `main` writes X *exactly once*. Splitting the guard from the written variable in either direction restores detection, and so does giving `main` a second, redundant `receive = 1`. Since a duplicated identical write cannot change the formula's meaning but does add a scheduling point, the incompleteness is in the **interleaving set**, not the encoding. The GOTO programs of the detected and missed variants are instruction-for-instruction identical apart from the assignment target, so nothing upstream of symex differs. Mechanism still unknown. | discriminator table above; `regression/esbmc-unix/race_guard_self_clear` (CORE since #6571) and `race_guard_other_write` (CORE, different variable, caught today); `regression/esbmc-unix/03_circular_reduce` (pre-existing KNOWNBUG) | M8 triage | **Violability proven, gate hypothesis retracted, §15 M8 (cont. 8–9):** under `--data-races-check` the program reports FAILED **on the assertion itself**, so the schedule is reachable and the claim genuinely violable — the miss is a real incompleteness, not a modelling artefact. The `main_thread_ended` cutoff in `check_if_ileaves_blocked` was proposed as the cause and is **refuted**: keeping `main` alive past its write, with up to four further global writes, still reports SUCCESSFUL. `--data-races-check` both bypasses that gate *and* adds race instrumentation, so it does not isolate either. **Fixed by #6571**, which found three composing defects in the branch-merge path and flipped the pin to CORE. |
| **R29** | **High (false SUCCESSFUL, default configuration)** — found by the H-A6 shape census, §15 M9 (H-A6); **renumbered from R28** on merging master, which uses that number for the `--no-simplify` truncation defect; this branch's commit titles predate the renumbering | **A pointer held in an aggregate defeats MPOR's access resolution.** `get_expr_globals` gates its pointer-chain resolution on `is_symbol2t(expr)`, so a pointer reached through any aggregate step never enters it: the write is keyed on the *aggregate* while another thread keys on the target, MPOR calls the two transitions independent and prunes the racy interleaving. `*(s.p) = 1` against a concurrent `g = 2` reports **SUCCESSFUL** by default and **FAILED** under `--no-por`, both under Bitwuzla and Z3. Five shapes reproduce it — struct member (`s.p`), arrow (`sp->p`), array element (`pa[0]`), nested struct (`o.in.p`), union member (`u.p`) — and the boundary is exact: copying the pointer to a local first (`int *lp = s.p;`) restores detection, so the gate is syntactic, not a value-set limitation. This is **R18/#6539 generalised**: that fix followed chains of *symbols*, and an aggregate step between the pointer and its name was left outside. | census of 21 access shapes, 16 + 5 boundary probes; `regression/esbmc-unix/mpor_aggregate_ptr_race` (KNOWNBUG when filed, now CORE) and `..._local` (CORE control) | H-A6 | **Fixed.** §15 M9 (R29 fix) closed the array-element, arrow and union shapes with a `dereference2t` arm; §15 M9 (R29 residual) closed the two bare struct-member shapes in `src/pointer-analysis`. The cause was neither the arm asymmetry nor the `get_reference_set` count this row first recorded — constant propagation leaves the aggregate a `constant_struct2t`, whose members' values sit in the expression itself, so there is no suffixed symbol to key on. Review of that fix found two further false SUCCESSFULs, both fixed: splitting the value-set suffix on `.` breaks clang's anonymous member names, and the constant-union arm never consumed its suffix. `mpor_aggregate_ptr_race` is **CORE**, joined by `_nested`, `_anon`, `_prefix` and `_union_struct`; the census re-runs 21/21 dual-solver, §15 M9 (H-A6 re-census). |
| **R26** | **Medium–High (missed check, non-default flag)** — found by M8 triage, §15 M8 (cont. 3); **renumbered from R22**, which §15 uses for the return-value interleaving defect | **`--overflow-check` does not check arithmetic on a bitfield member.** `struct { int a : 3; } b = {3}; b.a += nondet_int();` reports **SUCCESSFUL**, though `3 + INT_MAX` overflows. The same statement on a *plain* member of the same struct is checked and reports FAILED, as is a plain local (`int x = 3; x += nondet_int()`). The gap is the bitfield, not the union, the sign, or the operand: struct and union bitfields, signed and unsigned, all miss it, while struct and union plain members are all checked. Attributes the pre-existing `github_162_fail` KNOWNBUG. | boundary probes above; `regression/esbmc/overflow_bitfield_member` (CORE, flipped from KNOWNBUG by R23's fix) and `overflow_plain_member` (CORE, plain member, caught today); `regression/esbmc/github_162_fail` (pre-existing KNOWNBUG) | M8 triage | Done, as a side effect of R23: the compound assignment was narrowing `b.a` to its 3-bit type before the addition, so the overflow claim was unfalsifiable. Performing the operation in the computation type emits `!overflow("+", (signed int)b.a, a)` and the check fires. |
| **R21** | **Medium (incompleteness, default configuration)** — found by M8 triage, §15 M8 (cont.); filed as **#6545** | **Multiplying an address-derived integer loses object identity, so the reconstructed pointer is rejected.** `uintptr_t u = (uintptr_t)&s; u *= 2; u -= (uintptr_t)&s; *(int *)u = 3;` recovers `&s` exactly, yet reports **FAILED**. The boundary: an *additive* round-trip (`u += 4; u -= 4`) is tracked, multiplying a *pure integer* offset and adding it to an address is tracked, and `u = u * 1` folds away — only a genuine multiplication of an address-derived term defeats recovery. `offsetof` counts as address-derived, since it expands to `(size_t)&((S *)0)->m`: the same program with a literal `4` in place of `offsetof(struct S, y)` verifies, with `offsetof` it does not. Attributes three pre-existing KNOWNBUGs to one cause — `github_426_2` (multiplies an `offsetof`), `github_426_3` and `github_426_4` (multiply an address). Noisy direction, so P1: a spurious counterexample, not a missed bug — and the exact complement of R20, which *accepts* a computed address it should reject. | boundary probes above; `regression/esbmc/ptr_int_multiply_roundtrip` (KNOWNBUG) and `ptr_int_additive_roundtrip` (CORE); `regression/esbmc/github_426_{2,3,4}` (pre-existing KNOWNBUGs) | M8 triage; H-A10's `symex_dereference` obligation | First closed as a stated limitation, then **FIXED by #6905**, §15 M9 (R21 re-measured). The limitation reading held only while the fix was taken to be dropping the `unknown`; unioning it into the result instead recovers the object *and* keeps the `invalid pointer` property. `ptr_int_multiply_roundtrip` and the four `github_426_*` tests are CORE, and `docs/design/pointer-integer-provenance.md` records what object recovery is now — a may-approximation with a nondet offset, not an exact reconstruction. |
| **R20** | **Medium–High (missed bug, default configuration)** — found by M8 triage, §15 M8 (cont.); filed as **#6544** | **A dereference through a constant non-null integer address is unchecked.** One line reproduces it: `int *p = (int *)65; return *p;` reports **`VERIFICATION SUCCESSFUL`**. The boundary is narrow and is what makes this a defect rather than a modelling choice: `(int *)0` is caught by the null check, `(int *)nondet_ulong()` is caught, and `(int *)(unsigned long)&x` is correctly accepted as a valid round-trip — only the *constant* non-null address escapes, for reads and for writes alike. Attributes two pre-existing KNOWNBUGs to one cause: `github_1175_9` casts `'A'` (65) and `github_1175_11` casts a constant-folded `strlen("Hello")` (5). **The obvious mechanism is refuted:** `--no-propagation` and `--no-simplify`, together and separately, leave the verdict SUCCESSFUL, so constant propagation is not what loses the check. | one-line reproducer above; `regression/esbmc/deref_constant_int_address` (KNOWNBUG) and `deref_nondet_int_address` (CORE, nondet address, caught today); `regression/esbmc/github_1175_{9,11}` (pre-existing KNOWNBUGs) | M8 triage; belongs to H-A10's `symex_dereference` obligation | **Fixed by #6554**, which compares object ids in the invalid-pointer check. Re-measured 2026-08-03: `(int *)65` now reports FAILED and `deref_constant_int_address` is CORE. |
| **R19** | **High (per-property false PASSED, non-default flag pair)** — **confirmed with a minimal reproducer** by H-B8, §15 M7; filed as **#6540** | **With `--multi-property --smt-during-symex`, a violable claim that is not the last property is individually reported as `✓ PASSED`.** Seven lines reproduce it: two non-trivial properties where the violable one comes first. ESBMC prints `✓ PASSED` for the violable claim, `Properties: 2 verified ✓ 2 passed`, and `VERIFICATION SUCCESSFUL`. Swapping the two assertions so the violable one is **last** restores `FAILED`, so the defect is positional. Neither flag alone loses the counterexample — `--multi-property` alone and `--smt-during-symex` alone both report FAILED — making this a flag *composition* defect like R17. This is I13 exactly as H-B8 hypothesised it: the per-claim solve reuses a `runtime_encoded_equationt` whose context stack still carries the preceding claim's state, so a non-final claim is discharged against the wrong formula. Worse than a verdict flip: the per-property report actively asserts the claim holds. | `oracle_flag_parity.py --b=--smt-during-symex` (3 corpus divergences: `github_1408`, `github_1890_1`, `github_2629`, all `--multi-property` tests); reproducer in #6540; **no portable regression pin** — see §15 M7 (CI) | **H-B8** | **Fixed by #6565**, which scoped the per-claim solves on the shared runtime solver — exactly the `push_ctx`/`pop_ctx` pairing this entry named. Re-measured 2026-08-03: both claim orderings now report the violable claim FAILED. |
| **R22** | **High (false SUCCESSFUL, default configuration)** — **confirmed with a minimal reproducer** by M8 triage, **confirmed and fixed**, §15 M8 (cont. 6) | **A shared write performed by a function's return-value assignment creates no interleaving point.** Six lines reproduce it: one thread runs `x = notify(); x = 2;` (`notify` returns `1`), another asserts `x != 1`. Default reports **SUCCESSFUL** — no schedule can observe the intermediate value, because no context switch is offered between the two writes. Three controls make the boundary exact: writing `x = 1; x = 2;` inline reports FAILED; splitting the call off the shared write (`int v = notify(); x = v; x = 2;`) reports FAILED; and inserting *any* other shared write between them (`x = notify(); g = 5; x = 2;`) reports FAILED. The value therefore reaches the equation — `x = notify();` alone reports FAILED, and an in-thread `assert(x == 1)` after it holds — so what is lost is the *scheduling point*, not the write. Not POR (`--no-por` unchanged), not the context bound (`--context-bound 10` unchanged), and not constant propagation (the split control propagates identically and still catches it). `x = notify()` lowers to a `FUNCTION_CALL` instruction carrying the lhs, so the write is performed by the `RETURN` case's `make_return_assignment` path; `execution_statet::symex_step` calls `analyze_assign(assign)` there **after** `symex_return(thecode)`, whose last statement is `cur_state->guard.make_false()`, and `analyze_assign` early-returns on a false guard. That is the same mistake #6558 fixed at `symex_goto`, and instrumentation confirms the reorder does exactly what the argument predicts — the `RETURN` step goes from `writes=0 cswitch=false` to `writes=1 cswitch=true`. **It is still not sufficient**, and the second half is now identified: `execute_guard` emits `assume(false)` and kills the interleaving whenever a switch is taken away from a thread whose guard is false, which `symex_return` guarantees at a return boundary. That is **#6558's defect at a second boundary** — the `last_transition.branch` arm chains the pre-branch guard for gotos and nothing does so for returns. Both halves must be fixed together; see §15 M8 (cont. 4) and (cont. 5). **Fixed in §15 M8 (cont. 6)**, where the two halves collapse into one change: a return parks its continuation exactly as a branch parks its sibling arm, so `symex_return` now records that parked path through the same hook `symex_goto` uses, and the existing branch arms in `execute_guard` and `preserve_last_paths` cover returns unchanged. Fixing only the first two halves exposed a third — the returning thread was marked `thread_ended` at the boundary — which the same change removes. | reproducer and controls above; `execution_statet::execute_guard`, `execution_state.cpp:712-755`; `execution_statet::symex_step` `RETURN` case, `execution_state.cpp:339-356`; `goto_symext::symex_return`, `symex_function.cpp:1041-1066`; `execution_statet::analyze_assign`, `execution_state.cpp:819-838`; `regression/esbmc-unix/symex_return_value_cswitch` (CORE, flipped from KNOWNBUG by the fix), `..._split` (CORE) and `..._resume` (CORE, added by the fix to pin the thread-survival half) | M8 triage; **H-A6**'s A6.2 completeness obligation | Done. All three pins are CORE and the whole `esbmc-unix` suite is clean. |
| **R18** | **High (false SUCCESSFUL, default configuration)** — **FIXED**, §15 M6 (fix); filed as **#6539**, fixed by **#6550** | **POR drops a racy interleaving when the write goes through a nested dereference.** `get_expr_globals` resolves *one* pointer level (`get_reference_set` on a single `dereference2tc`), so a write spelled `*(*gpp) = 1` is recorded against the intermediate pointer `gp` rather than its target `g`. A second thread writing `g` directly records `g`, the two keys do not alias, `check_mpor_dependency` returns *independent*, and the interleaving is pruned — **a real race missed in the default configuration, with no diagnostic**. Twelve lines reproduce it: writer does `*(*gpp) = 1`, `main` does `g = 2; seen = g;`, and `assert(seen == 2)` is reachable. Default reports **SUCCESSFUL**; `--no-por` reports FAILED. The mechanism is pinned by a decisive pair: with *both* threads using the nested form the race is found again (matching keys), while writer-nested/main-direct misses it. Splitting the nested access into `int *q = *gpp; *q = 1;` also restores detection, so the key depends on the syntactic nesting depth of the access rather than on the object touched. This is precisely the completeness direction H-A6's A6.2 names — a missed dependency — and it is **not** in the relation but upstream in the key construction feeding it. | `execution_statet::get_expr_globals`, `execution_state.cpp:868-918`; `check_mpor_dependency`, `:1050`; `mpor_set_conflicts`, `:231`; `regression/esbmc-unix/mpor_nested_deref_race` (KNOWNBUG) and `..._nopor` (CORE) | **H-A6**, **H-C4** | **Fixed in #6550** by following the chain and recording every shared object along it. The cost gate the entry called for was run: H-C4 agreement *rose* (258→259 on `--no-por`, 255→257 on `--state-hashing`) at 0 divergences, and the concurrency suite timing was unchanged (24.10 s vs 24.12 s). |
| **R16** | **Medium (incompleteness under a non-default flag)** — found by H-C2, §15 M5 (H-C2); **re-measured, all but one entry retired**, §15 M9 (R16) | **`--no-simplify` is not verdict-preserving: 10 corpus inputs where the default proves SUCCESSFUL and `--no-simplify` does not.** Nine report a spurious counterexample (`github_1174_{hex,lmod,oct,pass}`, `github_2341_3`, `github_2357_5`, `github_2566_1`, `github_785-2`, `realloc13`) and one returns UNKNOWN (`github_252`, under `--k-induction`). In every case the *default* leg matches the verdict the test's own `test.desc` expects, so the fault is in the `--no-simplify` configuration, not the default. Spot-confirmed on `github_2341_3`: `--no-simplify` reports a violated `assert(temp != NULL)` the default discharges. The noisy direction — P1 — but it means `do_simplify` is load-bearing for *correctness of the encoding*, not merely for formula size, which is not how an "optimisation" flag reads. | `oracle_flag_parity.py --b=--no-simplify` over `regression/esbmc` CORE | **H-C2** | **Re-measured, §15 M9 (R16).** Seven of the nine spurious-counterexample entries agree on a current binary. #6660, #6675 and #6676 all landed in the interval and each removed a modelling decision gated on `do_simplify` — the shape this whole list turned out to share — but the per-test attribution was not re-derived, so treat that as the likely cause rather than a measured one. Two more are not the simplifier's doing at all: `github_2357_5` and `github_2566_1` select `--ir`, and `github_562` (which the original list missed) selects `--fixedbv`; dropping the encoding flag makes both legs agree again in all three, so the oracle now excludes approximate encodings rather than comparing them. What is left of R16 proper is `github_252` — UNKNOWN under `--k-induction`, the sound direction. **Closed by #6781** (§15 M9 R16 closed): the forward condition could not close because the loop it reasoned about never exited under the flag, so the last R16 entry was a symptom of #6778 rather than a simplifier gap of its own, and its baseline entry is removed. The re-run also surfaced a divergence pair the original list did not contain, which is **R28**. |
| **R28** | **Medium (false SUCCESSFUL, non-default flag combination)** — **confirmed with a ten-line reproducer** by H-C2, §15 M9 (R16) | **`--no-simplify` can put a bounded loop back where the default folded it away, and with `--no-unwinding-assertions` the resulting truncation discharges every claim on the path in silence.** `calloc`'s model ends in `memset(res, 0, total_size)`. With a constant `total_size` the default folds that to the byte-wise `gen_value_by_byte` form and no loop survives; under `--no-simplify` it takes `__memset_impl`'s loop, which needs `total_size` iterations. `github_1257-memcleanup` pins `--unwind 1` and passes `--no-unwinding-assertions`, so the truncation becomes an `assume(false)` that cuts every path through `calloc`, and a genuine CWE-401 leak reports **SUCCESSFUL** where the default reports FAILED. Ten lines reproduce it — `p = calloc(100, 8); if (!p) abort(); *p = 5; g = p;` — and the discriminator is exactly `calloc`: the same leak spelled `malloc(800)` is caught under both legs, because no memset is involved. Three controls pin the mechanism rather than the leak logic: raising the bound to `--unwind 801` reports the leak again and names `dynamic_2_array`, the object `calloc`'s non-zero path allocates; leaving unwinding assertions **on** turns the same run into `unwinding assertion loop 3` in `__memset_impl`; and the sibling `github_1257-memsafety`, which differs only by keeping them on, is the same mechanism surfacing honestly as a bound complaint (`SUCCESSFUL` → FAILED, the sound direction). Not a new unsoundness in symex — it is the documented truncated-loop hazard — but the route to it is a flag pair a user would not expect to change loop *structure*, an `--unwind` calibrated against the default program silently under-covers the `--no-simplify` one, and nothing warns. **Wider than the flag pair, §15 M9 (H-C2 residue):** the lost constant is what bounds the loop at all, so with *no* `--unwind` the same mechanism does not truncate — it fails to terminate, and that is what H-C2's 206 "inconclusive" results are. Confirmed on `__memcpy_impl` (`string.c:284`) and on two loops outside `string.c` entirely — a test's own `myMemcpy` and `__ESBMC_atexit_handler` (`stdlib.c:38`) — so the rule is any loop whose trip count `do_simplify` folds, not the string models. | `oracle_flag_parity.py --b=--no-simplify`; `regression/esbmc/github_1257-memcleanup` and `github_1257-memsafety`; `calloc` in `src/c2goto/library/stdlib.c`; `__memset_impl` at `src/c2goto/library/string.c:304` | **H-C2** | Filed as **#6778**; the guard-fold gate is fixed by **#6781** (300 CORE tests, measured against an unpatched build: 49 non-terminating -> 18, 238 agreed -> 269, no new divergence). **The diagnostic half is done, §15 M9 (R28 diagnostic):** an `--unwind` that truncates a loop while `--no-unwinding-assertions` is set now says so on the SUCCESSFUL path, since the two flags together turn every over-bound path into a vacuous proof. **The unbounded form is closed too, §15 M9 (R28 unbounded):** the trip count now survives the flag, because `constant_propagation` never knew `sizeof2t` or any arithmetic beyond `add`, so `sizeof(a)/sizeof(a[0])` was not propagated and the guard compared against a bare symbol. Eleven census shapes decide where they used to hang; what is left is a genuinely symbolic bound, which is `--smt-symex-guard`'s job. Baselined meanwhile — see `baselines/simplify-parity.txt`. |
| **R30** | **Medium–High (no verdict, default configuration)** — **confirmed with a five-line reproducer**, §15 M9 (R30) | **A loop whose trip count is statically determined but not *syntactically* a constant node never terminates, with no flags set.** `symex_goto` decides a branch by `is_false(new_guard)` (`symex_goto.cpp:23`), a syntactic test that only holds once `do_simplify` has folded the renamed guard to a literal, and nothing else in the default configuration can decide a loop exit: `--smt-symex-guard` asks the solver but is off, and the interval guard prunes only when the guard is provably *true* and never sets `new_guard_false`, by design. So the default configuration terminates exactly on the loops `simplify()` happens to fold. Five lines find one it does not — a pointer difference between two constant offsets into the same object: `int a[5]; int *p=&a[0], *q=&a[4]; unsigned n=q-p; for (unsigned i=0;i<n;i++) s++;` reaches **iteration 867405 in 20 s** and is still unwinding. The value is not in doubt: `assert(n == 4)` on its own proves SUCCESSFUL, the same program with the bound written `4` proves SUCCESSFUL, and adding `--smt-symex-guard` stops the loop at `iteration 4` in 0.004 s. This is R28's mechanism reached without `--no-simplify`, so the flag was never the cause — it only widened the set of guards that fail to fold. Not unsoundness: the tool returns no verdict rather than a wrong one, but a five-line program with a statically known bound hanging under default flags is a completeness defect a user meets as a hang. | `symex_goto.cpp:20-23`; `do_simplify` at `symex_assign.cpp:221`; reproducer above | **H-C2** | Filed as **#6779**, fixed by **#6783** (fold `&base[i] - &base[j]` to `i - j`, per C23 6.5.6p9). Same fix direction as R28's unbounded form: the exit decision should not rest on whether an *optimisation* folded the guard — either fold unconditionally for that decision, or fall back to the solver question `--smt-symex-guard` already implements. |
| **R17** | **High (false SUCCESSFUL, default configuration)** — found by H-C2, §15 M5 (H-C2); **FIXED**, §15 M5 (R17 root cause) | **An allocation the address space cannot lay out is encoded as a contradiction instead of a failed allocation, so the whole formula goes UNSAT and every assertion is discharged vacuously.** Found as `void *b = malloc(-4); assert(0);` returning **`VERIFICATION SUCCESSFUL`** under `--no-simplify --no-slice`, and first recorded as a flag-*composition* defect. It is not one, and the sign is not the trigger: `malloc(0xFFFFFFFFFFFFFFFCUL)` reproduces it under `--no-slice` alone. `--no-simplify` merely disabled the pre-existing negative-size guard (`do_simplify` is a no-op under it, so the guard never saw a constant) and `--no-slice` merely kept the otherwise-dead allocation in the equation. The real boundary is a layout limit and is exact: `1UL<<63` is fine, every size `>= 2^64 - 16` is vacuous, because `init_pointer_obj` asserts `end == start + size` **and** `end >= start` while `start` is past the NULL object at address 0 and aligned to `max_alignment()` (16). Reached in the corpus via `github_1631_compact`, whose `--compact-trace` sets `no-slice` implicitly (`command_line_options.cpp:410`). **No flag is needed at all**: an underflowing size such as `malloc(len - 4)` with `len < 4` widens to a huge `size_t`, and when the result is *used* the slicer keeps the allocation, so plain `esbmc file.c` goes vacuous. `default_underflow_malloc` pins that. | `smt_memspace.cpp` `init_pointer_obj`; fixed in `symex_mem`, `src/goto-symex/builtin_functions/memory_alloc.cpp`. `regression/esbmc/no_simplify_no_slice_huge_malloc` (KNOWNBUG → **CORE**), `default_underflow_malloc` (CORE, default flags), `no_slice_unrepresentable_malloc` (CORE, positive literal), `..._malloc` (CORE control) | **H-C2** | Fixed: classify the request on an unconditionally simplified copy so `--no-simplify` cannot blind it, and fail any allocation the address space cannot lay out by returning NULL, as real allocators do. Residual **R25** covers the symbolic-size form. |
| **R23** | **High (false SUCCESSFUL *and* false FAILED, default configuration)** — **confirmed with a two-line reproducer** by M8 triage, §15 M8 (cont. 7); filed as **#6589** | **Compound assignment narrows the right operand to the left operand's type before the operation.** C11 **6.5.16.2p3**: "A compound assignment of the form E1 op= E2 is equivalent to the simple assignment expression E1 = E1 op (E2), except that the lvalue E1 is evaluated only once". ESBMC violates that equivalence for every left operand narrower than `int`. `char b; b += a;` emits `!overflow("+", (signed int)b, (signed int)((signed char)a))` — the right operand cast to `char` — where `b = b + a` correctly emits `!overflow("+", (signed int)b, a)`. Both directions are reachable and both are wrong: with `b = 3, a = INT_MAX`, `b += a` reports **SUCCESSFUL** (the overflow claim is unfalsifiable, a **missed bug**) while `b = b + a` reports FAILED; and with `char b = 100; int a = 256`, `b /= a` reports **FAILED "division by zero"** because the divisor narrows to `(char)256 == 0`, where C gives `100 / 256 == 0` and gcc/UBSan agree. Not bitfield-specific — `char`, `short`, struct members and bitfields all reproduce; the discriminator is *narrower than the promoted type*, not the member/bitfield spelling. `github_162_fail` is where it was found, and its claim is vacuous for exactly this reason — but that entry is a *wrong test* independently of R23, see §15 M8 (cont. 8). **Frontend, not goto-symex**, so it is outside §2.3's scope, but it is a soundness defect in extremely common C. **Fixed, §15 M8 (cont. 8).** | `clang_c_convertert::get_compound_assign_expr`, `clang_c_convert.cpp:4258-4343`, specifically the unconditional `gen_typecast(ns, rhs, lhs.type())`, together with `goto_convertt::remove_assignment`, `goto_sideeffects.cpp:1714-1870`, which took the operation's type from `expr.op0()`. `regression/esbmc/compound_assign_narrow_overflow`, `..._explicit` (control) and `compound_assign_narrow_divzero`, all CORE | M8 triage | Done. The frontend records clang's `getComputationResultType()` on the side effect; `remove_assignment` performs the operation there and converts the result back on assignment. |
| **R24** | **Medium (spurious counterexample, default configuration)** — **confirmed with a reproducer** by M8 triage, §15 M8 (cont. 10); **FIXED**, §15 M8 (R24) | **`memset` does not constrain a struct's bitfield padding bits, so a type-punned read of the object is partly nondeterministic.** For `struct { int x : 12, y : 8; } s;`, `memset(&s, 0, sizeof s); s.x = -1; s.y = -1;` then reading `*(int *)&s` gives a value whose low 20 bits are correct — `(v & 0xFFFFF) == 0xFFFFF` verifies — but whose 12 padding bits are unconstrained: `(v >> 20) == 0` **fails**. gcc gives `0x000fffff` exactly, so the declared fields are laid out right and only the `memset`'s effect on the bits above them is lost. This is the direction an over-approximation produces (a false alarm, never a missed bug), and it is reachable with **no flags at all**, which is what separates it from the four flag-inadequacy entries triaged alongside it. Explains `github_732-1-1`, whose `sizeof(s) == 4` and `s.y == -1` assertions both hold and only whose type-punned assertion fails. | `regression/esbmc/bitfield_padding_memset`, `..._fields`, `..._fill` and `..._fail`, and `regression/esbmc/github_732-1-1` — all CORE, the first and last flipped from KNOWNBUG by the fix | M8 triage | Fixed: the optimised `memset` charged each member `type_byte_size()` bytes, which over-counts a bitfield, so a 4-byte struct's trailing member was written with zero bytes and kept its old value. `gen_value_by_byte` now declines any struct with a sub-byte member and leaves it to `__memset_impl`, whose byte-wise model gets the padding right. |
| **R25** | **High (false SUCCESSFUL, default configuration)** — found while root-causing R17, §15 M5 (R17 root cause); **FIXED**, §15 M5 (R25); its `--force-malloc-success` residual is **still open** — §15 M9 (R37) first claimed to close it, then retracted that on measurement; now R38 | **The R17 vacuity is also reachable through a *symbolic* allocation size, and no flag is needed.** `size_t n = nondet_size(); __ESBMC_assume(n >= 0xFFFFFFFFFFFFFFF0UL); char *b = malloc(n); if (b) b[0] = 1; assert(0);` reported **`VERIFICATION SUCCESSFUL`** on default flags — the pointer is used, so the slicer keeps the allocation. The R17 fix could not see it: no constant is available at symex time. Worse than R17's shape, because the address-space constraint does not merely kill the path — `end == start + n` with `end >= start` silently *constrains the program variable `n`*, so **every** symbolic allocation quietly discarded its top 16 sizes, not just ones an assumption forced there. | `smt_memspace.cpp` `init_pointer_obj:409-421`; fixed in `symex_mem`. `regression/esbmc/symbolic_unrepresentable_malloc` and `no_slice_symbolic_unrepresentable_malloc` (CORE), `symbolic_malloc_bounds_preserved` (CORE, anti-vacuity), `force_malloc_success_unrepresentable` (KNOWNBUG — the residual is still open; see R38) | R17 root-causing | Fixed: give the object size zero on the branch where the request does not fit, so it is always layable, and return NULL there. `--force-malloc-success` is exempted, stating the bound as an assumption to avoid a case split. §15 M9 (R37) removed that exemption and had to put it back: the branch costs 21 s → >400 s on `github_1352-success-32bit`, and ablation shows the `fits` machinery is only cheap when absent entirely. What changed is *which* bound is assumed — layability, not the cap — which is enough to keep `github_1631_nondet_compact` honest. |
| **R31** | **High (false SUCCESSFUL, default configuration)** — found by extending the H-A6 census immediately after R29's fix closed it at 21/21, §15 M9 (H-A6 re-census) | **An `address_of` in front of the aggregate step defeats MPOR's access resolution.** `int **pp = &s.p; **pp = 1;` against a concurrent `g = 2` reports **SUCCESSFUL** by default and **FAILED** under `--no-por`, both under Bitwuzla and Z3. This is **not** punning: `&s.p` is a well-defined `int **`, so the false SUCCESSFUL is on ordinary C. The boundary is syntactic in R29's way — copying the pointer to a local first (`int *lp = *pp;`) restores detection — which places the gate in the resolution, not the value set. `record_aggregate_held_target` *is* entered (the inner `dereference2t` is not a `symbol2t`), so the loss is further down. `--show-symex-value-sets` pins it exactly: `c:@pp = { <s, 0, 8, struct S { signed int * p; }> }` names the **struct symbol**, with the suffix erased into a byte offset, while the entry that holds the answer — `c:@s.p = { <g, 0, 1, signed int> }` — is present and correct. Resolving `**pp` therefore needs the descriptor's constant offset mapped back to `.p` before the second lookup can find it. The information is not missing, only unaddressable. **The component this row first named was wrong**, and instructively: it read the local-copy boundary as placing the gate "in the resolution, not the value set" and pointed at `mpor_lock_array_key` as the precedent. The local copy works because symex's dereference pass has already rewritten `*pp` into the `member2t` `s.p` by the time `value_sett::assign` records `lp`, so the member arm keys `c:@s.p` directly; MPOR hands the value set a *synthetic* `dereference2t` it built itself, which never passed through that rewrite and so lands in the dereference arm, where the member survives only as a byte offset. The boundary separates *rewritten by symex* from *raw*, not MPOR from the value set, and the fault was in the value set on both sides. A struct-to-struct punning shape (`((struct B *)&a)->q`) prunes identically but is strict-aliasing UB and carries no soundness claim | `regression/esbmc-unix/mpor_aggregate_ptr_race_addrof` (KNOWNBUG → **CORE**) with `..._addrof_local` (CORE control), the pairing R29 was filed under, joined by `..._addrof_offset`, `..._addrof_nested`, `..._addrof_union`, `..._array_decay` and `..._addrof_merged`, one per arm of the descent and each pinned by its own mutant, plus `..._addrof_locked` (CORE, the passing direction) and `mpor_aggregate_ptr_zero_size_element` (CORE, pinning the `esize > 0` guard against a `BigInt` abort), both added when the coverage gate blocked the first cut | H-A6 | **Fixed**, §15 M9 (R31 fix): `get_value_set_rec`'s dereference arm now walks the descriptor's constant byte offset back into a field path and asks again under it, accumulating in bits as `member_offset_bits` does so the walk inverts the one that built the descriptor. The unrefined lookup stays, so the change only ever adds objects to a value set. The cheap alternative the first diagnosis suggested — a `simplify()` in `resolve_pointer_target` — was built and measured, and fixes **none** of the six shapes in either placement: there is no constant to fold, because the member was erased before the pointer's value set was ever written |
| **R32** | **High (false SUCCESSFUL, default configuration)** — found by probing the one gap R31's fix section had just declared witnessless, §15 M9 (R32) | **A symbolic offset erases the aggregate step exactly as a constant one did, and R31's walk has nothing to spell back out.** `int *a[2] = {&g, &g}; ap = &a[i];` with `i` nondeterministic and assumed in bounds, then `**ap = 1` against a concurrent `g = 2`, reports **SUCCESSFUL** by default under both Bitwuzla and Z3 and **FAILED** under `--no-por`. Replacing `a[i]` with `a[1]` reports FAILED, so the symbolic index is the whole discriminator. Well-defined C — the index is assumed in range — so unlike the punning shape this carries a full soundness claim. `--show-symex-value-sets`: `c:@ap = { <a, *, 8, signed int * [2]> }`, the `*` being the unset offset, against `c:@a[] = { <g, 0, 1, signed int> }` which holds the answer. R31's `offset_paths` requires `offset_is_set` and skips, so the unrefined lookup of `c:@a` misses `c:@a[]` and returns empty — read by every consumer as "points at nothing" | `regression/esbmc-unix/mpor_aggregate_ptr_race_symbolic_offset` and `..._symbolic_struct_member` (CORE, one per arm of the unknown route), `..._symbolic_offset_locked` (CORE, the passing direction) and `..._array_decay` the constant-index control | H-A6 | **Fixed**, §15 M9 (R32 fix): a second walk, `collect_typed_paths`, takes every path of the dereferenced type instead of the one an offset selects, and `offset_paths` dispatches on whether the descriptor carries an offset. No size is consulted there, there being no offset to place -- which incidentally keeps a target inside a variable-length element reachable, where the offset walk has to drop it. Monotone for the same reason R31's walk is, and measured at +1.1% worst case on a verdict-matched comparison. The array arm alone did not pin it: a mutant descending into member 0 only left all 21 tests passing |
| **R33** | **High (false SUCCESSFUL, default configuration)** — found by code review of R31's fix, not by the census, §15 M9 (R33) | **A constant member offset and a constant element offset would not compose, so the descriptor arrived with no offset at all.** `struct S { long pad; int *v[2]; }; int **pp = &s.v[1];` then `**pp = 1` against `g = 2` reported **SUCCESSFUL** by default, **FAILED** under `--no-por`. Each half works alone — `&s.v[0]` (base 8, index 0) and a member at a nonzero offset both detect the race — and only the composition failed, which is what makes it a distinct defect from R31 rather than another shape of it. The index arm of `get_reference_set_rec` added a constant element offset only when the base offset was **zero**, and otherwise fell to the unknown-offset branch and cleared `offset_is_set`; R31's walk then had nothing to spell back out. Reaching byte offset 16 by two members instead (`&s.v.b`) detects the race, which pins the route rather than the offset as the discriminator. The member arm one screen below already composed with `o.offset += offset_in_bytes` | `regression/esbmc-unix/mpor_aggregate_ptr_race_member_index` (CORE), with `..._addrof_offset` and `..._array_decay` the two halves that always worked | code review of R31 | **Fixed**: the index arm composes when the base offset is set (`o.offset += index_offset`) instead of requiring it to be zero. Identical on the old domain — `offset_is_zero()` already implied `offset_is_set`, and adding to a zero offset is assignment — so only the previously-abandoned case changes. Increases precision rather than widening: the descriptor gains a definite offset where it used to carry none |
| **R34** | **High (missed bug, default configuration)** — found by #7126's attempt to remove `offsetof`'s expansion, §15 M9 (R34) | **Subtracting a constant from a `void *` moved the value set *forwards*.** `void *p = &s.f2; *(int *)(p - 8) = 42;` wrote at offset 16, not 0, so `s.f0 == 0` held and `s.f4 == 0` failed. The pointer model was right the whole time — ESBMC proves `__ESBMC_POINTER_OFFSET(p - 8) == 0` for the same expression — and only the dereference address was wrong, which is why the GOTO is byte-identical to the working `char *` spelling. `get_value_set_rec`'s add/sub arm applies the sign inside its `try` block, but a `void *` never reaches that line: an empty subtype throws `symbolic_type_excp` at the element-size step, and the handler that recovers the byte offset assigned the magnitude and stopped. Where the flipped address stays inside the object the store is silently misdirected; where it leaves, it surfaces as a spurious out-of-bounds instead | `value_sett::get_value_set_rec`'s add/sub arm, `src/pointer-analysis/value_set.cpp`; issue #7127 | `regression/esbmc/github_7127{,_fail}` | **Fixed**: the sign is applied once, after the handlers, so both arms share it. The issue's "base is a member address" clause is **withdrawn** — `void *p = (char *)&s + 8` fails identically; a member base only keeps the wrong address in bounds |
| **R35** | **High (missed bug, default configuration)** — found by R34's controls, §15 M9 (R34); **FIXED**, §15 M9 (R35) | **A write below an object's base is neither performed nor flagged.** `char *base = (char *)&s; *(int *)(base - 4) = 42;` on a 16-byte stack struct reports `VERIFICATION SUCCESSFUL`: the `object-out-of-bounds` claim **passes**, the struct is unchanged, and a neighbouring local is unchanged — the store lands nowhere. The symmetric overflow `*(int *)(base + 16) = 42` **is** caught, so the bound is checked on one side only. Independent of R34: it reproduces through `char *`, which never had the sign defect, and the pointer model again disagrees with the check — `__ESBMC_POINTER_OFFSET` is `-4` and `__ESBMC_same_object` holds | the sign is discarded by `value_sett::to_expr`'s `gen_ulong`, but the wrapped constant is not flagged either; probes in the §15 M9 (R34) entry | `regression/esbmc/deref_negative_offset{,_fail}` (both CORE) | **Fixed**: the check is rearranged to `offset > data_sz - access_sz`, equivalent over the integers and free of the wrap. The unsigned reading is kept — a negative offset stays "a huge address", it is simply now compared without an addition that can carry it back into range. The pre-fix symptom was LP64-only — the wrap needed a 64-bit `unsigned long` — so the pin no longer needs `REQUIRES lp64_host` |
| **R36** | **High (no verdict, then spurious counterexample, default configuration)** — found by code review of R35's fix, §15 M9 (R36) | **Relational comparison read pointer offsets unsigned, so a pointer below its object sorted above the base.** `char *b = a; char *below = b - 1;` gives `below >= b` — `assert(!(below >= b))` fails while `__ESBMC_POINTER_OFFSET(below) == -1` verifies on the same expression. The consequence is that `for (p = end; p >= begin; p--)` **never terminates**: the guard stays true below the base, so the loop exhausts its unwinding bound and then dereferences out of bounds — one unwinding-assertion failure and one spurious out-of-bounds report on a program gcc runs clean. `convert_ptr_cmp` did `typecast2tc(uint, pointer_offset2tc(sint, side))`; the stated reason was that an object larger than half the address space would flip the sign of its upper offsets, but that object is already unrepresentable in the signed `pointer_offset2t` every other consumer reads | `src/solvers/smt/smt_memspace.cpp`, `convert_ptr_cmp`; the cast dates to `79c621ff20` (#1537), which changed the cross-object arm and carried the unsigned reading in unremarked | `regression/esbmc/ptr_rel_below_base{,_fail}` | **Fixed**: drop the two typecasts and compare the signed offsets. The lexicographic object-id step is untouched, so cross-object ordering — the only thing #1537 was about — is unchanged, and it is still a total order |
| **R37** | **Low (spurious counterexample and missed bug, but unreachable below an 8 EiB allocation)** — found by code review of R36's fix, §15 M9 (R36) | **An offset at or above `2^63` reads negative in the pointer comparator.** `char *p = malloc(n); char *q = p + n; assert(q >= p);` — defined by C11 6.5.8p5 — reports `FAILED` with `n = 0x8000000000000000`. The signed reading R36 installs is a *convention*: `pointer_struct`'s offset member is `ptraddr_type2()`, full unsigned width, and `memory_alloc.cpp` caps allocations just under `2^64`, so the huge object is representable and reachable. Both error directions exist — a guarded branch on such a pointer is pruned instead. This is the residual R36 knowingly accepts, the two readings being mutually exclusive | `src/solvers/smt/smt_memspace.cpp` `convert_ptr_cmp`; `pointer_struct` in `smt_solver.cpp`; the allocation cap in `memory_alloc.cpp` | `regression/esbmc/ptr_rel_huge_object` (KNOWNBUG) | Open: capping allocations at `PTRDIFF_MAX` would make the signed reading exact — C11 6.5.6p9 already requires `ptrdiff_t` to represent any in-object difference, and the model computes that difference signed. Verify the glibc precedent before citing it |
| **R43** | **Medium–High (no verdict, default configuration)** — found by a loop-bound spelling census, §15 M9 (R43); **FIXED**, same entry | **A loop whose end is spelled `&a[n]` never terminates.** `for (int *p = a; p != &a[4]; ++p)` unwinds forever under default flags: `expr2t::simplify` returned nil for every `address_of`, so `&a[4]` never became `&a[0] + 4` and the guard was never decided against the `a + k` the induction variable carries. Spelling the same bound `a + 4` folds, which is why the shape survived — one spelling of the idiom works and the other hangs | `expr2t::simplify`'s `address_of_id` early return, `src/util/expr/expr_simplifier.cpp`; the skipped fold is `address_of2t::do_simplify` in the same file | `regression/esbmc/addressof_index_bound{,_fail}` | **Fixed**: normalise `&base[c]` to `&base[0] + c` on the operands of `equality2t`/`notequal2t` only, so the two spellings of a bound meet at the comparison that has to decide them. The `address_of_id` early return stays — running the fold on *every* address_of costs the value-set analysis the concrete offset and k-induction stops converging, see the entry |
| **R45** | **Medium–High (no verdict, default configuration)** — found by a trip-count *bound* census rather than an address one, §15 M9 (R45); **FIXED**, same entry | **A pointer difference stops folding as soon as a cast or a member is involved.** R30's fold (#6783) matched a bare `address_of` of an `index2t`, so `(char *)&a[4] - (char *)&a[0]` — the idiomatic byte distance — and `&p.b - &p.a` both stayed unfolded and a loop bounded by either never exited. The value is available throughout: `assert(n == 4)` on the same bound proves on an unpatched build | `fold_index_difference`, `src/util/expr/expr_simplifier.cpp`; 16-shape bound census plus 8 difference-shape probes | `regression/esbmc/{member,byte}_address_difference{,_fail}` | **Fixed**: decompose both operands into root object plus constant byte offset, through casts and members alike, and divide the distance by the operands' own pointee type. Residual: `offsetof` lowers to `POINTER_OFFSET(&0->b)`, and `pointer_offset2t` over a constant-offset address has no fold at all |
| **R46** | **Medium (no verdict, default configuration)** — R45's named residual, closed the next hour, §15 M9 (R46); **FIXED**, same entry | **A loop bounded by `offsetof` never exits.** `offsetof` lowers to `(char *)(struct S *)NULL + k`, and `pointer_offset2t`'s NULL arm folded to zero only when the pointee was *not* a symbol type — which is every struct and union, so the only shape `offsetof` produces was the only shape the fold refused. The guard arrived with the arm in #2803 with no rationale recorded, and NULL is object 0 at offset 0 whatever it points to | `pointer_offset2t::do_simplify`, `src/util/expr/expr_simplifier.cpp`; 8-shape `offsetof` census | `regression/esbmc/offsetof_loop_bound{,_nested,_fail}` | **Fixed**: drop the pointee restriction. Removing a live guard is not a C-Dead obligation — the census names the five shapes that change and the suite sweep shows nothing else does |
| **R44** | **Medium–High (no verdict, default configuration)** — found by R43's own open census row, §15 M9 (R44); **FIXED**, same entry | **A flat walk across a 2-D array never terminates.** `address_of2t::do_simplify` rebases only the innermost subscript, so `&a[1][2]` becomes `&(a[1])[0] + 2` while a pointer started at `&a[0][0]` carries `&(a[0])[0] + k`; the two bases differ and the guard is never decided. Two addresses in the same row already met, which is what made the shape read as a rank problem. R43's `<` row (c08) was also unmeasured: the ordered relations never had the normalisation at all | `normalize_addressof_index` and `simplify_relations`, `src/util/expr/expr_simplifier.cpp`; R43's own c06 census row | `regression/esbmc/nested_index_bound{,_lt,_fail}`, `nested_member_index_bound{,_fail}` | **Fixed**: rebase both operands on a chain with every subscript zeroed, counting the offset in the pointer's own pointee type so member steps join the same rewrite; reach it through pointer arithmetic so both sides move together; and give the ordered relations the normalisation `equality2t`/`notequal2t` already had. Residual: a walk whose two ends reach *different* members does not share a base |
| **R47** | **Medium (no verdict, default configuration)** — found by a guard-*shape* census rather than a bound one, §15 M9 (R47); **FIXED**, same entry | **Every descending pointer walk hangs; every ascending twin folds.** The guard is `add(&a[4], k) != &a[0]`: the add's base keeps its own subscript, so it never meets the bare bound beside it. A decrement also never reaches the `base + offset` shape an increment has. Four other mechanisms were measured and refuted first, including a real missing `sub2t` arm in `constant_propagation` that changes no verdict | 18-shape guard census; `sub2t::do_simplify`, `src/util/expr/expr_simplifier.cpp` | `regression/esbmc/descending_pointer_walk{,_fail}` | **Fixed**, in two steps: `p - c -> p + (-c)` for a signed constant gives a decrementing walk the shape an incrementing one has, and giving `flatten_addressof_under_add` the single-subscript fallback the top level already had rebases the `&a[4]` inside `&a[4] + k`. 18/18 of the census folds |
| **R48** | **Medium–High (no verdict, default configuration)** — found by a bound-*storage* census extending R42–R47, §15 M9 (R48); **FIXED**, same entry | **A nested member write into a struct with no propagated value drops the whole struct.** `struct S{struct I in;}; struct S x; x.in.n = 4;` then `for (i = 0; i < x.in.n; i++)` never terminates under default flags, while the flat `x.n = 4` spelling of the same program proves `SUCCESSFUL` in 0.4 s. `constant_propagation`'s struct arm walks the `with` chain and then requires its base not to be a `member2t`, and a nested member write spells that base as exactly that — `x#1.in`, the old value of the field being updated — so the inner update is refused, the outer one becomes non-constant, and the bound stays symbolic. The equation is right: a bare `assert(x.in.n == 4)` on the same program proves. Only `symex_goto`'s syntactic exit decision (R30) cannot see the value. | the 20-shape storage census and its 6 controls, §15 M9 (R48); `goto_symex_state.cpp:322`; `regression/esbmc/nested_member_loop_bound{,_fail}` | **H-C2** | Fixed by removing the clause. The base is already renamed, so the propagated value is as self-contained as the flat `with(x#1, n, 4)` the same arm already keeps, and the array arm added by the same commit (#2845) never carried the restriction. Eight nested shapes hang on the base build and decide on the patched one. |
| **R49** | **Medium–High (no verdict, default configuration)** — found by probing the sibling arms of R48's fix, §15 M9 (R49, R50); **FIXED**, same entry | **A union `with` chain touching two fields is refused, so a bound stored in the last-written field never folds.** `union U{int a; short b;}; u.b=1; u.a=4;` then `for (i = 0; i < u.a; i++)` never terminates. The arm requires every update in the chain to name the same field, reasoning that union members alias — which is true and already enforced by `member2t::do_simplify`, which refuses to step past a `with` whose source is a union. The gate was denying itself a value the simplifier handles correctly. | seven before/after probes, §15 M9 (R49, R50); `goto_symex_state.cpp:351-393`; `regression/esbmc/union_mixed_field_{bound,bound_fail,aliased_fail}` | **H-C2** | Fixed by dropping the same-field requirement. Every read aliased by a *later* sibling write still refuses to fold, at all three widths probed (`int` over `int`, `short` over `int`, a `char[4]` byte over `int`), so the relaxation buys termination and not a wrong answer. The residual is a struct-typed update into a union, which the arm still declines because it gates on `is_constant_expr` where the struct arm gates on `constant_propagation`. |
| **R50** | **Medium (no verdict, default configuration; a wrong answer and a solver abort behind a correct guard)** — found beside R49, §15 M9 (R49, R50); **FIXED at two dimensions**, §15 M9 (R50); deeper nesting is the open residual | **A bound stored in a multi-dimensional array never folds, because propagating the array would break the encoder.** `int a[2][2]; a[1][1]=4;` looped to `a[1][1]` hangs. `array_may_propagate` declined any multi-dimensional array that is not wholly constant. Ablating that clause makes the bound fold **and** breaks the encoder two ways: a read of the updated row at a nondet index aborts with `bitwuzla: error: ... expected array term at index 0`, and a row carrying **two** stores silently loses the older one, because `decompose_store_chain` walks only the newest update's spine. The gate's own comment named both modes; R50's row recorded only the aborts, because only the aborts had been measured. The second failure is a wrong answer, not a crash: `a[1][0]=5; a[1][1]=4;` read back through a row pointer returns `FAILED` on a correct program, and so does a `memcpy` between two rows. | the three-configuration mutation matrix, §15 M9 (R50); `array_may_propagate` at `goto_symex_state.cpp:148`; `decompose_store_chain` at `smt_solver.cpp:2724`; `regression/esbmc/nested_array_{loop_bound,row_alias,row_phi_merge,row_via_pointer,row_memcpy,plane_memcpy,vla_row}{,_fail}` | **H-C2** | Fixed in the encoder first, exactly as this row's earlier recommendation required, and only then in the gate. `lower_flattened_row_select` gives a read out of a row an encoding by pushing it inside the `with` (select-over-store); `decompose_stores` normalises a whole chain — including every store a row carries — into flat element stores. The gate relaxes to **two** dimensions only: past that, a nested row's leaves are a two-level index chain that `decompose_select_chain` flattens straight past the enclosing `with`, and the same programs abort. The 3-D bound is **R51**, closed the same day; `expand_row_stores`' element enumeration, which is quadratic and not bounded by R42's cap, stays open. A further consequence, **R52**, surfaced while gating the 3-D fix: the propagated chain this row creates is a DAG, and the walks over it were unmemoised. |
| **R51** | **Medium (no verdict, default configuration)** — R50's named residual, closed the same day, §15 M9 (R51); **FIXED**, same entry | **A bound stored three dimensions deep never folds.** `int a[2][2][2]; a[1][1][1] = 4;` looped to `a[1][1][1]` never terminates, while the 2-D spelling R50 fixed proves in 0.4 s. R50 left the propagation gate bounded at two dimensions because lifting it aborted every solver: a read out of a *nested* row roots its select chain at a row-valued `with`, and `convert_ast` has no term for one. The gate was the only producer, so the gap was latent — the hang was not. | the three-column mutation matrix, §15 M9 (R51); `lower_flattened_row_select` at `smt_solver.cpp:2825`; `array_may_propagate` at `goto_symex_state.cpp:126`; `regression/esbmc/nested_array_{3d_loop_bound,3d_outer_read,3d_middle_read,3d_row_pointer,3d_phi_merge,3d_row_memcpy,4d_outer_read}{,_fail}` | **H-C2** | **Fixed**, encoder first and gate second, as R50's sequence required. `lower_flattened_row_select` becomes `push_row_read`, which pushes a subscript through a row's own structure at every level rather than only the outermost: select-over-store for a `with`, distribution over an `ite`, and the inner read first when the row is itself read out of a deeper one. The last arm fires only when the chain roots at a row, so no 2-D read reaches it -- measured; the `ite` recognition does widen the entry gate for 2-D too, which can only replace an abort. With no row left unencodable the gate's dimension clause goes entirely — four dimensions decide as readily as three — and R42's 256-element cap is the only bound left. R50's own fix to `expand_row_stores` turns out to need no change: the reads it names lower through the same arms. |
| **R50** | **Medium (no verdict, default configuration; a wrong answer and a solver abort behind a correct guard)** — found beside R49, §15 M9 (R49, R50); **FIXED at two dimensions**, §15 M9 (R50); deeper nesting is the open residual | **A bound stored in a multi-dimensional array never folds, because propagating the array would break the encoder.** `int a[2][2]; a[1][1]=4;` looped to `a[1][1]` hangs. `array_may_propagate` declined any multi-dimensional array that is not wholly constant. Ablating that clause makes the bound fold **and** breaks the encoder two ways: a read of the updated row at a nondet index aborts with `bitwuzla: error: ... expected array term at index 0`, and a row carrying **two** stores silently loses the older one, because `decompose_store_chain` walks only the newest update's spine. The gate's own comment named both modes; R50's row recorded only the aborts, because only the aborts had been measured. The second failure is a wrong answer, not a crash: `a[1][0]=5; a[1][1]=4;` read back through a row pointer returns `FAILED` on a correct program, and so does a `memcpy` between two rows. | the three-configuration mutation matrix, §15 M9 (R50); `array_may_propagate` at `goto_symex_state.cpp:148`; `decompose_store_chain` at `smt_solver.cpp:2724`; `regression/esbmc/nested_array_{loop_bound,row_alias,row_phi_merge,row_via_pointer,row_memcpy,plane_memcpy,vla_row}{,_fail}` | **H-C2** | Fixed in the encoder first, exactly as this row's earlier recommendation required, and only then in the gate. `lower_flattened_row_select` gives a read out of a row an encoding by pushing it inside the `with` (select-over-store); `decompose_stores` normalises a whole chain — including every store a row carries — into flat element stores. The gate relaxes to **two** dimensions only: past that, a nested row's leaves are a two-level index chain that `decompose_select_chain` flattens straight past the enclosing `with`, and the same programs abort. **One residual stays open** — the 3-D bound. `expand_row_stores`' element enumeration is quadratic but **is** bounded by R42's cap, at 65,408 stores and 0.67 s, §15 M9 (R50 residual); the belief that the `memcpy` layer bypasses the cap was wrong. A third consequence, **R52**, surfaced while gating the 3-D fix: the propagated chain this row creates is a DAG, and three walks over it were unmemoised. |
| **R52** | **Medium (no verdict, `--no-simplify`)** — found while gating R51's fix, §15 M9 (R52); **FIXED**, same entry | **A propagated multi-dimensional array is walked as a tree, and it is a DAG.** Each store references the chain twice — once as the `with` source, once inside the `index` of the row it updates — so a walk that does not memoise visits paths exponential in the store count. `int a[8][8]` with 32 element writes under `--no-simplify` does not terminate: 131 s and 18.4 GB and still climbing, against 0.27 s and 84 MB once memoised. The default configuration is unaffected, because the simplifier folds the chain before any of these walks see it. R50's fix is what creates the shape, so this row is its consequence and not a pre-existing defect; R51 only widens which programs reach it. | a store-count ladder against three binaries, §15 M9 (R52); `get_original_name` at `renaming.cpp:347`, `pre_register_addresses` at `symex_target_equation.cpp:30`, `get_value_set_rec` at `value_set.cpp:603`; `regression/esbmc/nested_array_no_simplify_scale{,_fail}` | **H-C2** | Fixed by memoising all three walks. `get_original_name` caches **shared nodes only** — caching every node holds the original alive, which forces `irep_container::detach()` to clone even an unshared one and breaks the in-place rewrite `goto_symex_statet::assignment` relies on. A depth cap is **not** the fix: 2-D at 64 stores and 3-D at 256 stores both exhaust memory, so the wall is the store count, not the nesting. The fourth walk, `migrate_expr_back`, is memoised too, §15 M9 (R52 residual). **One residual stays open**, and it is no longer a walk: the text `--ssa-trace` and `--show-vcc` print is itself exponential in the store count, because the format expands a DAG into a tree. |
| **R59** | **Medium–High (no verdict, default configuration)** — R44's residual, measured on well-defined C, §15 M9 (R59); **FIXED**, same entry | **A byte-wise walk bounded by another member's address never exits.** `for (char *p = (char *)&s.a[0]; p != (char *)&s.a[1]; ++p)` reads the object representation, which C allows, and has a constant trip count, yet symex unwinds it without end: the guard `(char *)&s.a[0] + k != (char *)&s.a[1]` never folds, because the relation normalisation saw no address under the casts. Walking between two members, over an array of structs, a union or a packed struct fails the same way; `--unwind` or `--smt-symex-guard` decide it at once. | `byte_address_on_root`, `cancel_shared_pointer_base`, `src/util/expr/expr_simplifier.cpp`; `regression/esbmc/char_walk_{one_member,members,arrays}{,_fail}`, `char_view_through_pointer{,_fail}` | — | **Fixed**: a byte view of a member/index chain over a named struct, union or non-byte array becomes one canonical `(char *)&root` anchor plus a constant byte offset, so both ends cancel, and a bare byte base compares as `base + 0`. |
| **R64** | **High (a constructor called on no object, and a surplus destructor, default configuration)** — found driving WI-4, §15 M9 (G18, R64, WI-4); **FIXED**, same entry | **A class member initialised from a prvalue of its own class got a second object.** `C impl_ = C::make();` copied a temporary into the member and destroyed it; `C impl_ = C{&x};` called the constructor with no object and copied a nondet temporary in; `M() : impl_{C::make(&x)}` was read as aggregate init, storing the temporary's address. immer's `impl_t impl_ = impl_t::empty();` is the converting-constructor form, and its surplus `~champ` freed the static empty node. | `member_result_object`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/member_init_{prvalue_dtor,prvalue_value,braced_prvalue,const_prvalue,functional_cast,elided_copy,converting_ctor}{,_fail}` | — | **Fixed**: the member is the prvalue's result object ([dcl.init]/17.6.1), so the constructor or call builds it directly. |
| **R67** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found probing R65's array residual, §15 M9 (R67); **FIXED** for scalar elements, same entry | **An array new-expression's braced list was dropped.** `new int[2]{1, 2}` left both elements nondet, so `p[1] == 2` failed: goto-convert reads a `cpp_new[]` initializer only for an element constructor, and a scalar list has none. The empty forms `()` and `{}` were already handled (#6588). With a replaced `operator new[]`, whose storage keeps its bytes, `p[1] != 8` after `new int[2]{7, 8}` was SUCCESSFUL. | `cpp_new_init_list`, `src/goto-programs/builtin_functions.cpp`; `regression/esbmc-cpp/cpp/array_new_init_list{,_partial,_runtime,_replaced}{,_fail}` | — | **Fixed**: the elements are zeroed and the list is stored in order ([dcl.init.aggr]/5); a string-literal or class-element list is still dropped. |
| **R65** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found driving WI-4, §15 M9 (R65); **FIXED**, same entry | **A placement new whose address has a side effect was modelled as an allocating new.** The lowering names the address twice, so for any call (`std::addressof(*it)`, immer's `uninitialized_copy`) the frontend warned and fell back: the object was built in fresh memory, the buffer kept its old bytes, and the address expression never ran. `*(int *)buf != 42` after `new (std::addressof(buf)) int(42)` was SUCCESSFUL. | `get_placement_new`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/placement_new_{call_address,address_once,class_call_address,no_initializer,recursive_mem_init,recursive_label}{,_fail}` | — | **Fixed**: the address is bound once, before the initializer, to a local of a statement expression. |
| **R66** | **High (a crash, default configuration)** — found reviewing R65, §15 M9 (R66); **FIXED**, same entry | **R59's byte-view normalisation never terminated on an array of byte arrays.** The anchor of `unsigned char pool[8][32]` is `(char *)&pool[0]`, itself a byte view of the first row, and rewriting it again gives anchor + 0: `(char *)e == (char *)pool[0]`, a byte walk `for (q = pool[0]; q != pool[1]; ++q)`, and the same one level deeper all died with SIGBUS. | `byte_address_on_root`, `src/util/expr/expr_simplifier.cpp`; `regression/esbmc/{byte_view_row_anchor,byte_walk_row,byte_view_3d_anchor}{,_fail}` | — | **Fixed**: an operand that already is the anchor is left alone. |
| **R68** | **High (a crash, default configuration)** — found by the C++ H-C1 census, §15 M9 (R68); **FIXED**, same entry | **A folded pointer difference kept its offset's type.** `sub2t::do_simplify` rewrote `(a + k) - a` to `k` under an `is_bv_type` guard that a pointer difference also passes, so the result had the offset's width, not `ptrdiff_t`'s. `ptrdiff_t n = k; if (c) n = (a + 3) - a;` aborted both solvers at the merge, and an unused difference kept by `--no-slice` aborted `mk_eq` (`heap_cxx03_fail`, through `std::make_heap`). The neighbouring `x - (x + y)` and `x - (x - y)` rules had the same defect, so `a - (a + j)` and `p - (p - j)` aborted with no branch at all. | `sub2t::do_simplify`, `src/util/expr/expr_simplifier.cpp`; `regression/esbmc/pointer_diff_{branch,unused,neg_add,sub_sub,unsigned}{,_fail}` | — | **Fixed**: the folded operand is cast to the difference's type, before any negation. |
| **R62** | **Medium (false FAILED, default configuration)** — R61's residual, §15 M9 (R62, R63); **FIXED** by R82 (renaming) and R99 (dereference) | **A VLA size inside a pointer type, or three levels deep, reaches the formula unrenamed.** `rename_type` renames an array-typed expression's size and its direct array subtypes only, so `int (*p)[n] = a + 1; (*p)[1]` and `int b[n1][n2][n3][n4]` leave `n` and `n4` as free L0 symbols, and the solver picks a stride that fails a true assertion. | `rename_type`, `src/goto-symex/state/goto_symex_state.cpp` | — | **Fixed**: R63 fixes each size at its declaration, R82 renames sizes inside pointer subtypes, and R99 lets `dereference_type_compare` accept pointer types that differ only in a VLA size. |
| **R63** | **High (false SUCCESSFUL, default configuration)** — found while fixing R62, §15 M9 (R62, R63); **FIXED**, same entry | **A variably modified type's size was read where it was used, not where it was declared.** C fixes it at the declaration (C11 6.7.6.2p5). `int (*p)[n] = a; n = 5; assert(p[1][0] != 7)` and `typedef int row[n]; n = 5; row x;` gave false SUCCESSFUL, a size changed in a loop gave the next iteration's, and `int a[2][n]; n = 5; a[1][0] = 7;` aborted `assert_type_compat_for_with`. | `snapshot_vla_sizes`, `get_vla_size`, `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc/vla_size_{fixed_pointer,fixed_typedef,fixed_loop,fixed_array,same_declaration,label_goto,loop_pointer}{,_fail}`, `esbmc-cpp/cpp/vla_size_type_alias{,_fail}` | — | **Fixed**: each block-scope declarator's VLA size is bound to a local just before the declarator, and every type that names it reads that local. |
| **R69** | **High (false SUCCESSFUL, default configuration)** — found probing R67's residual, §15 M9 (R69); **FIXED**, same entry | **A class-element list ran its first constructor on every element, and an array list's filler was zeroed.** For `new C[2]{C(1), C(2)}`, goto-convert took the first constructor it found in the list and ran it in a loop, so `p[1].v == 1` was SUCCESSFUL. The frontend ignored every `InitListExpr` array filler, so `S s[2]{S{1, 2}}` with `int a = 5;` in `S` left `s[1].a` zero (`s[1].a == 0` SUCCESSFUL), and `C c[3]{C(1)}` did not call `C()` on the tail. Nested lists (`new int[2][2]{{1, 2}, {3, 4}}`) and aggregate lists were dropped as in R67. | `cpp_new_init_list`, `src/goto-programs/builtin_functions.cpp`; `get_array_filler`, `src/clang-c-frontend/clang_c_convert.cpp`; `cpp_new` migration, `src/util/irep/migrate.cpp`; `regression/esbmc-cpp/cpp/array_new_init_list_{class,virtual,aggregate,nested,filler,filler_runtime}{,_fail}`, `array_init_list_filler{,_fail}`, `github_6588_multidim` | — | **Fixed**: each element runs its own initializer in place, and the filler fills the rest; a string-literal row and a nondet count with struct elements are still wrong. |
| **R70** | **High (false SUCCESSFUL, default configuration, C and C++)** — found probing R69's string-literal residual, §15 M9 (R70); **FIXED** for declarations, same entry | **A braced string literal initialised one element with the literal's address.** `char a[4] = {"ab"}` went through the list conversion as a one-element list: the literal decayed to `&"ab"[0]`, was cast to `char` into `a[0]`, and the rest was zeroed, so `a[1] == 0` was SUCCESSFUL. | InitListExpr arm of `get_expr`, `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc/string_literal_brace_init{,_fail}`, `regression/esbmc-cpp/cpp/string_literal_brace_init{,_fail}` | — | **Fixed**: a string-literal list initialises the whole array from the literal (C11 6.7.9p14); `new char[4]{"ab"}` is still dropped by `cpp_new_init_list`. Fixed as R80. |
| **R80** | **High (false FAILED, default configuration, C++)** — R70's open note, §15 M9 (R80); **FIXED**, same entry | **A string literal initialising a new-expression's array was dropped.** For `new char[4]{"ab"}` the frontend hands `cpp_new_init_list` the literal as one `string-constant` of type `char[4]`, which it did not count as a list, so neither it nor the constructor loop stored anything and every element stayed nondet: `p[0] == 'a'` FAILED. `new wchar_t[5]{L"hi"}` and a count only known at run time went the same way. | `cpp_new_init_list`, `cpp_new_store_element` and `is_splittable_list`, `src/goto-programs/builtin_functions.cpp`; `regression/esbmc-cpp/cpp/new_array_string_literal{,_fail}` | — | **Fixed**: a string literal is a list of its characters and the zeros padding it to its array type; the filler covers any elements past it. |
| **R72** | **High (a crash, default configuration)** — found probing R69's residual, §15 M9 (R72); **FIXED**, same entry | **A struct store at a dynamic offset was taken as a store to the element's base subobject.** `new D[2]()` for a class `D : B` with a vtable zero-fills each element through `*(p + i)`. `construct_struct_ref_from_dyn_offs_rec` matched the element, then recursed into its members, and `dereference_type_compare` accepts the `B` base (its `is_subclass_of` call is inverted on purpose), so both candidates were guarded by `offs == 0` and the base won. Symex then aborted in `symex_assign_typecast` assigning a `D` through `(struct D)element.@base`. | `construct_struct_ref_from_dyn_offs_rec`, `src/pointer-analysis/dereference.cpp`; `regression/esbmc-cpp/cpp/new_value_init_polymorphic{,_fail}` | — | **Fixed**: an exact match is the whole object, so its members are not searched. |
| **R73** | **High (a crash and false FAILED, default configuration)** — found probing R69's residual, §15 M9 (R73); **FIXED**, same entry | **`new T[n][m]` of a class was lowered one row at a time.** Any element type that is an array of structs aborted ("Symbolic type id in size_typet::size_bits"): C++ keeps a class as a symbol below the top level of a type, and `do_cpp_new` and `symex_cpp_new` resolved only the outermost one. Past the crash, the constructor loop stepped through rows, so only `p[i][0]` was built, and `delete[]` attached no destructor, since clang's destroyed type is the row. | `do_cpp_new`, `cpp_new_initializer`, `src/goto-programs/builtin_functions.cpp`; `convert_cpp_delete`, `src/goto-programs/goto_convert.cpp`; `symex_cpp_new`, `src/goto-symex/engine/builtin_functions/cpp_memory.cpp`; `CXXDeleteExpr`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/new_multidim_class{,_fail}` | — | **Fixed**: every level is resolved, and construction and destruction step through the class elements. |
| **R69** | **High (false SUCCESSFUL and false FAILED, `--std c++11`/`c++14`)** — R64's residual, §15 M9 (R69); **FIXED**, same entry | **Before C++17 an elided copy was built anyway.** Clang marks the copy in `C c = C::make();`, `C c = C(5);` and `return C(x);` elidable and elides it; ESBMC ran the copy constructor and destroyed a second object. `{ C c = C::make(3); } assert(dtors == 2);` was SUCCESSFUL, and the program aborts natively. | `elided_copy_source`, `src/clang-c-frontend/clang_c_convert.cpp`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/cxx14_elided_copy_{local,static,temporary}{,_fail}` | — | **Fixed**: a variable's initializer and a returned value are converted from the elided copy's source, the C++17 form. |
| **R95** | **High (false SUCCESSFUL and false FAILED, `--std c++11`/`c++14`)** — R69's residual, §15 M9 (R95); **FIXED**, same entry | **The elided copy of a by-value argument was built.** In `int r = take(C::make(3));` clang wraps the argument in an elidable copy and elides it before C++17; `elided_copy_source` was applied only to initializers and returned values, so ESBMC ran the copy constructor and destroyed two objects. `assert(dtors == 2)` after the call was SUCCESSFUL, and the program aborts natively. | `elided_copy_source`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; the argument loops there and in `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc-cpp/cpp/cxx14_elided_copy_argument{,_fail}` | — | **Fixed**: arguments of free, member and operator calls and of constructor calls go through `elided_copy_source`, which looks through the argument's bound temporary. |
| **R85** | **High (false FAILED, `--std c++11`/`c++14`)** — R69's residual, §15 M9 (R85); **FIXED**, same entry | **A thrown temporary was copied, and the copy destroyed before the throw.** Before C++17 clang wraps `throw C(5);` in an elidable copy. ESBMC built `C(5)`, copied it into a second temporary, destroyed both, and threw the destroyed copy, so a handler reading `*c.p` through a pointer member that `~C` frees reported a use after free, and `catch (C c)` left `ctors == dtors` FAILED. | `get_expr` (`CXXThrowExprClass`), `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/cxx14_elided_copy_throw{,_fail}` | — | **Fixed**: the throw operand is converted from the elided copy's source, the C++17 form. |
| **R71** | **High (false FAILED, default configuration)** — found probing R69's residual, §15 M9 (R71); **FIXED**, same entry | **A C++ local's renaming was misread, and an array new's object had two types.** `sym_name_to_symbol` took the first `#` and `&` in a symbol name as its renaming suffix, but a clang USR has `#` in its base name, so a renamed C++ local like `main#@n?1!0` came back from the legacy form as L2 `n#0`. `symex_cpp_new` referenced its object with the type it built but stored the round-tripped one in the context, so with a count such as `new S[n]` the solver saw two arrays, and Bitwuzla's tuple flattener read the one nothing wrote. | `sym_name_to_symbol`, `src/util/irep/migrate.cpp`; `symex_cpp_new`, `src/goto-symex/engine/builtin_functions/cpp_memory.cpp`; `unit/util/migrate.test.cpp`, `regression/esbmc-cpp/cpp/new_array_runtime_count{,_fail}` | — | **Fixed**: the suffix is found after the `?`, and the object's references use the context's type. |
| **R84** | **High (false FAILED and false SUCCESSFUL, default configuration, C++)** — found beside R83, §15 M9 (R84); **FIXED**, same entry | **A variable initialised from a braced class prvalue was copied out of a temporary that was then destroyed.** `A a = A{1};`, `auto a = A{1};` and the closure of `auto f = [m] { ... };` reached `convert_decl_initializer` as a `temporary_object` holding the aggregate (clang's `CXXBindTemporaryExpr`), so the variable was assigned from a temporary destroyed at the end of the declaration and destroyed again at scope exit. With an aggregate that frees a pointer in its destructor, every later dereference was a false FAILED (invalidated dynamic object) and scope exit a double free; `assert(dtors == 1)` right after the declaration, which aborts natively, was a false SUCCESSFUL. | `elide_prvalue_temporary`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/aggregate_prvalue_variable{,_fail}` | — | **Fixed**: a `temporary_object` with no constructor wrapping a value that is not a side effect initialises the variable directly ([dcl.init]/17.6.1). A lambda's by-copy capture of a class still has its capture-copy temporary destroyed (R83's path, open PR #8113). |
| **R88** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found by a native-differential probe battery, §15 M9 (R88); **FIXED**, same entry | **The `<op>_fetch` atomics did nothing, and nand was and.** `__atomic_<op>_fetch` and `__sync_<op>_and_fetch` were instantiated with an empty body that returned a nondet value and left the object unchanged: `x = 1; __atomic_add_fetch(&x, 1, 5); assert(x == 1);` was SUCCESSFUL. `__atomic_fetch_nand` and `__sync_fetch_and_nand` stored `old & val` instead of `~(old & val)`. | `fetch_op_expr`, `instantiate_read_modify_write`, `src/clang-c-frontend/clang_c_adjust_polymorphic_functions.cpp`; `regression/esbmc/atomic_op_fetch{,_fail}`, `atomic_fetch_nand{,_fail}` | — | **Fixed**: one body serves both orders and returns the old or the stored value; nand negates. The CAS, exchange and lock builtins still listed `// TODO` are open. |
| **R121** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R113's untriaged `sprintf`/`snprintf` note, §15 M9 (R121); **FIXED** for a constant output, same entry | **`sprintf` and `snprintf` never wrote their destination.** `do_printf` lowers the call to a `printf` side effect and `symex_printf` only computes its return value, so the buffer kept its old contents and an overflowing write went unchecked: `char b[4]; sprintf(b, "%s", "hello");` was SUCCESSFUL. The formatter also printed `%c` as a decimal number, so `snprintf(c, 3, "%c%u", 'q', 123u)` returned 6, not 4. | `symex_sprintf_store` and `exact_printf_output`, `src/goto-symex/engine/builtin_functions/io.cpp`; `printf_formattert`, `src/goto-symex/trace/printf_formatter.cpp`; `regression/esbmc/sprintf_stores_output{,_fail}` | — | **Fixed** when the format and every argument are constants: the output is stored byte by byte through checked dereferences. Any other output still leaves the destination unchanged, as do `vsprintf` and `vsnprintf`. The `+`, ` ` and `#` flags still give a wrong length. |
| **R112** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R88's unreduced `va_arg` probe, §15 M9 (R112); **FIXED**, same entry | **`va_arg` on a `va_list` passed to another function read that function's arguments.** `symex_va_arg` took the variadic arguments and the cursor from the current frame. In a helper `int take(va_list ap)` there are none, so every `va_arg` read 0 and `take` of `3, 4` returned 0, not 7. If the helper was variadic itself, it read its own arguments: `mid(0, ap, 9)` returned 9 where the caller passed 3, so `assert(g(1, 3) == 9)` was SUCCESSFUL. | `goto_symext::symex_va_arg`, `va_list_frame`, `src/goto-symex/engine/builtin_functions/va_arg.cpp`; `regression/esbmc/va_arg_callee_va_list{,_fail}` | — | **Fixed**: the arguments and cursor come from the frame that declared the `va_list`, found through the value set when the operand is a pointer. A `va_list` copied into the callee's own local is open. |
| **R113** | **High (false FAILED, default configuration)** — found by a native-differential probe battery, §15 M9 (R113); **FIXED**, same entry | **`memcpy` from an integer into an uninitialised `float` or `double` lost bytes.** `uint64_t u = 0x4000000000000000; double d; memcpy(&d, &u, 8); assert(d == 2.0);` was FAILED. `gen_byte_memcpy` declined operands of different types, so the copy fell back to `__memcpy_impl`'s byte loop, which updates `d` one byte at a time. Each `byte_update` reads the current value's bits, and floating-point theory has a single NaN: when an intermediate value is a NaN, its bits are free, so bytes already written are lost. | `gen_byte_memcpy`, `src/goto-symex/engine/builtin_functions/memory_ops.cpp`; `regression/esbmc/memcpy_int_to_float{,_fail}` | — | **Fixed** for a copy of a whole primitive object: it is a bitcast. A partial copy, or a byte loop the program writes, still builds intermediate values and can lose bytes. |
| **R75** | **High (a crash, default configuration)** — R60's residuals, §15 M9 (R75); **FIXED**, same entry | **Two SMT paths had no vector case.** `flatten_to_bitvector` handled arrays but not vectors, so reading a union holding `v4i a[2]` through its bytes aborted ("Unrecognized type vector when flattening to bytes"). The tuple-node flattener's `make_free` gave a vector member no element sort, so an array of structs holding a vector, written at a symbolic index, aborted Bitwuzla in `mk_fresh`; past that, `tuple_get_rec` could not build its counterexample. | `flatten_to_bitvector`, `src/solvers/smt/smt_bitcast.cpp`; `tuple_node_smt_ast::make_free`, `src/solvers/smt/tuple/smt_tuple_node_ast.cpp`; `tuple_get_rec`, `src/solvers/smt/tuple/smt_tuple_node.cpp`; `regression/esbmc/vector_union_bytes{,_fail}`, `regression/esbmc/vector_struct_array{,_fail}` | — | **Fixed**: a vector is treated as a fixed-size array at all three sites. |
| **R87** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found probing R64's [except.ctor] residual, §15 M9 (R87); **FIXED**, same entry | **An exception leaving a callee skipped the caller's destructors.** `convert_throw` unwinds the automatic objects of the function that throws, but `remove_exceptions` lowered a call to a may-throw callee as a bare `if (thrown) goto dispatch` after the call, so every frame the exception passed through kept its locals alive. `void f() { Guard g; thrower(); }` caught in `main` never ran `~Guard`; a buffer freed again in the handler, a double free natively, verified. | `goto_convertt::record_exception_unwind`, `src/goto-programs/goto_convert.cpp`; `wire_call`, `src/goto-programs/remove_exceptions.cpp`; `regression/esbmc-cpp/try_catch/throw_dtor_unwind_callee{,_fail}` | — | **Fixed**: record the destructor-stack slice on each call and destroy it on the call's exceptional edge. |

| **R89** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R82's open note (PR #8110), §15 M9 (R89); **FIXED** outside short-circuit operands, same entry | **A temporary in a statement's condition outlived it.** `if (C(true).ok())`, `while (C(n < 2).ok())`, and the conditions of `for` and `do`/`while` ran `~C` at the end of the enclosing block rather than at the end of the condition ([class.temporary]/4). A loop condition built its temporary on every iteration and destroyed one. `assert(dtors == 1)` inside the `if` was FAILED, `assert(dtors < 3)` after the loop SUCCESSFUL. | `generate_conditional_branch`, `convert_ifthenelse`, `convert_for` and `convert_dowhile`, `src/goto-programs/goto_convert.cpp`; the `for` and `do`/`while` arms of `convert_native_rec`, `src/goto-programs/goto_convert_functions.cpp`; `regression/esbmc-cpp/cpp/condition_temporary{,_fail,_legacy}` | — | **Fixed**: `remove_condition_sideeffects` copies the condition into a temporary and destroys the condition's temporaries before the branch. Operands of `&&`, `\|\|` and `?:` kept block scope; fixed as R140. |
| **R94** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R89's sibling (PR #8125), §15 M9 (R94); **FIXED**, same entry | **A temporary in a `switch` condition outlived it.** `convert_switch` lowered the value with `remove_sideeffects`, so `switch (T(1).v)` ran `~T` at the end of the enclosing block, or at a `return` from a case, rather than before the case label ([class.temporary]/4). `k = dtors;` under `case 1:` stored 0, so `assert(k == 0)` was SUCCESSFUL and `assert(k == 1)` FAILED. | `convert_switch`, `src/goto-programs/goto_convert.cpp`; the switch arm of `convert_native_rec`, `src/goto-programs/goto_convert_functions.cpp`; `regression/esbmc-cpp/cpp/switch_condition_temporary{,_fail,_legacy}` | — | **Fixed**: the switch value is lowered through R89's `remove_condition_sideeffects`. |


| **R90** | **High (false SUCCESSFUL, default configuration)** — found probing the symex memory builtins' pointer checks after R77, §15 M9 (R90); **FIXED**, same entry | **`memcmp` never checked its operands for NULL.** `memcmp_resolve_operand` dereferences in INTERNAL mode, which drops a NULL target without a claim, so an operand that is `a` or NULL resolved to `a` alone and the fast path compared `a`. `memset`, `memcpy`, `memmove` and `memchr` add a NULL claim after resolving; `memcmp` did not. `p = c ? a : NULL; memcmp(p, b, 4)` verified, and segfaults natively. | `claim_nonnull_operand` and `intrinsic_memcmp`, `src/goto-symex/engine/builtin_functions/memory_ops.cpp`; `regression/esbmc/memcmp_null_operand{,_fail}` | — | **Fixed**: claim each operand non-NULL unless `n` is zero, matching `__memcmp_impl`, which reads nothing for `n == 0`. |
| **R86** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R79's open note (PR #8108), §15 M9 (R86); **FIXED**, same entry | **A temporary in one arm of a conditional was destroyed whichever arm ran.** Lowering `c ? a : b` scheduled the destructor of every temporary materialized in either arm for the end of the full-expression, unconditionally. `int x = c ? P(6).v : 0;` ran `~P` on an object never constructed when `c` was false; so did the right operand of `&&` and `||`, which are lowered as conditionals. A destructor count read afterwards was wrong in both directions. | `goto_convertt::remove_sideeffects` (the `if` arm) and `guard_arm_destructors`, `src/goto-programs/goto_sideeffects.cpp`; `regression/esbmc-cpp/cpp/conditional_arm_temporary{,_fail}` | — | **Fixed**: save the condition in a fresh flag before either arm runs and guard each arm's destructors by it. |
| **R91** | **High (false SUCCESSFUL and false FAILED, `--big-endian`; also the default configuration)** — found probing R76's byte order at the memory intrinsics, §15 M9 (R91); **FIXED**, same entry | **A constant-length `memset` or `memcpy` on a scalar placed its bytes little-endian.** `gen_byte_expression` and `gen_byte_memcpy` build the new value with shifts, putting byte `k` of the range at bit `8k` whatever the byte order. Under `--big-endian`, `memset(&x, 0xff, 1)` on an `unsigned` made `x == 0xff`, which verified, and `memcpy(&x, &y, 1)` copied `y`'s low byte. The pointer arm wrote through a little-endian `byte_update`. R76 did not reach these sites because they never build a `byte_extract` or `byte_update`. Separately, on any target, a `memset` starting inside an element or member handed it more bytes than were left in it and dropped them from the next: `memset((char *)a + 3, 0x11, 2)` over `unsigned a[2]` left `a[1] == 0`. | `byte_shift`, `gen_byte_expression`, `gen_byte_expression_byte_update` and `gen_byte_memcpy`, `src/goto-symex/engine/builtin_functions/memory_ops.cpp`; `gen_value_by_byte`; `regression/esbmc/big_endian_memset{,_fail}`, `big_endian_memcpy{,_fail}`, `memset_offset_span{,_fail}` | — | **Fixed**: on a big-endian target a range of `n` bytes at byte `k` of a `w`-byte scalar is shifted by `w - k - n` bytes instead of `k`, and the pointer arm passes the target's byte order to `byte_update`; `gen_value_by_byte` gives an element or member at most the bytes after the offset and carries the rest to the next. |
| **R105** | **High (false SUCCESSFUL and false FAILED, default configuration, C)** — found probing the `$vector-cmp$` residual of §15 M9 (R65), §15 M9 (R105); **FIXED**, same entry | **A compound literal was initialised where its declaration was hoisted, not where it is evaluated.** The C frontend pushed the literal's declaration, initialiser included, into the enclosing block ahead of the statement being converted. In an unbraced loop body that runs once, before the loop; in an unbraced `if` body it runs whether or not the branch is taken; before a `case` label it is unreachable and is dropped, so the literal reads nondet. `for (i = 0; i < 3; i++) hit += (int[]){i}[0] == 2;` left `hit` at 0. | `CompoundLiteralExprClass` in `clang_c_convertert::get_expr`, `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc/compound_literal_per_evaluation{,_fail}` | — | **Fixed**: the declaration stays in the enclosing block, which is the literal's lifetime (C17 6.5.2.5p5), and the literal becomes `(cl = init, cl)`, so it is initialised each time it is evaluated. |
| **R89** | **High (false SUCCESSFUL and false FAILED, default configuration)** — PR #8122's open note, §15 M9 (R89); **FIXED**, same entry | **Five atomic builtins had no body.** `instantiate_gcc_polymorphic_builtin` opened the atomic section for `__sync_bool_compare_and_swap`, `__sync_val_compare_and_swap`, `__sync_lock_test_and_set`, `__sync_lock_release` and the generic `__atomic_exchange`, then emitted nothing: the object kept its value, the result was nondet, and the atomic section was never closed, so the calling thread could not be preempted again. The two compare-and-swap names also had each other's return type. | `instantiate_gcc_polymorphic_builtin`, `instantiate_sync_compare_and_swap` and `is_gcc_polymorphic_builtin`, `src/clang-c-frontend/clang_c_adjust_polymorphic_functions.cpp`; `regression/esbmc/sync_swap_builtins{,_fail}`, `sync_lock_release_race_fail` | — | **Fixed**: give each its GCC semantics inside the atomic section and close it; `bool` for the bool variant, the object's type for the val variant. |
| **R78** | **High (wrong program verified, `--big-endian`/`--little-endian`)** — R76's open note, §15 M9 (R78); **FIXED**, same entry | **An endianness option did not reach the preprocessor.** `--big-endian` and `--little-endian` replace the target's byte order in `config.ansi_c.endianess`, but clang is given the target triple and predefines that triple's `__BYTE_ORDER__` and `__LITTLE_ENDIAN__`/`__BIG_ENDIAN__`. A program that selects its layout or its expectations by those macros compiled the variant for the other byte order. | `configt::ansi_ct::endianess_overrides_target`, `src/util/config/config.cpp`; `clang_c_languaget::build_compiler_args`; `regression/esbmc/big_endian_byte_order_macros{,_fail}` | — | **Fixed**: when the option contradicts the target, redefine the three macros on the clang command line. |
| **R77** | **High (a crash, default configuration)** — found by code review of R76's fix (PR #8084), §15 M9 (R77); **FIXED**, same entry | **`memcmp`, `memchr` and a symbolic-length `memcpy` byte-addressed a whole array.** `memcmp_resolve_operand` accepts any fixed-size array as byte-extractable, and the callers built `byte_extract` and `byte_update` on it directly. `convert_byte_extract` asserts its source is not an array; only arrays of single bytes survived, because the simplifier rewrites those into element reads. `memcmp(b, &words[1], 4)` over an `unsigned` array aborted. | `object_byte` and `update_object_byte`, `src/goto-symex/engine/builtin_functions/memory_ops.cpp`; `regression/esbmc/mem_intrinsics_multibyte_array{,_fail}`, `mem_intrinsics_struct_array_be{,_fail}` | — | **Fixed**: index any array other than one of byte-wide integers down to the element holding the byte, reading through `index2t` and writing through `with2t`. Sound under `--big-endian` only with R76, whose struct layout the struct-element bytes read. |
| **R97** | **Low (a test that pins nothing, default configuration)** — found looking for a live KNOWNBUG to work, §15 M9 (R97); **FIXED** for the two `fam_*` tests, same entry | **Two KNOWNBUG tests stopped at a PARSING ERROR.** `fam_false_2` and `fam_true_4` declare `main()` with an implicit `int`, which clang now rejects without `-Wno-error=implicit-int`. `testing_tool.py` treats any KNOWNBUG run whose output misses the expected verdict as the bug still being live, so both passed in a third of a second without verifying anything. Behind the parse error the bug `fam_false_2` pinned was already fixed, and `fam_true_4` expected SUCCESSFUL for a write past the end of a copied flexible array member. | `regression/esbmc/fam_false_2`, `fam_true_4`; `FAIL_MODES`, `regression/testing_tool.py` | — | **Fixed**: both are CORE with the siblings' `-Wno-error` flags; `fam_true_4` reads the element through the heap object instead of the copy. Six more C/C++ KNOWNBUG tests stop at a parse error and are left open (see the entry). |
| **R86** | **High (false SUCCESSFUL and false FAILED, `--std c++11`/`c++14`)** — R69's residual, §15 M9 (R86); **FIXED**, same entry | **A class conditional's branches kept their elidable copies.** Before C++17 clang wraps each branch of `b ? C(1) : C(2)` in an elidable copy of a bound temporary. `get_conditional_class_prvalue` built the result in place but converted each copy, so the copy constructor ran and the branch's source was destroyed as well. | `get_conditional_class_prvalue`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/cxx14_elided_copy_conditional{,_fail}` | — | **Fixed**: each branch is converted from the elided copy's source, the C++17 form. |

| **R117** | **High (false FAILED and false SUCCESSFUL, default configuration, C++)** — found probing class prvalues in declarations, §15 M9 (R117); **renumbered from R105** on merging master, which uses that number twice; this branch's commit message predates the renumbering; **FIXED**, same entry | **A comma's class prvalue result was copied out of a destroyed temporary.** `T x = (e, T(2));` reached `convert_decl_initializer` as a `comma`, which none of its in-place paths recognised, so the generic path built `T(2)` in a `tmp$` object, assigned `x` from it and destroyed it. With a class that deletes a pointer in its destructor, every later read through `x` was a false FAILED (invalidated dynamic object); `assert(dtors == 1)` after the declaration, which aborts natively, was a false SUCCESSFUL. C++14, C++17 and C++20 behave the same. | `discard_comma_operands`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/comma_initializer_in_place{,_fail}` | — | **Fixed**: the left operands are converted as discarded-value expressions and the right operand initialises the variable ([expr.comma]/1). A left operand's temporaries are still destroyed at the comma, not at the end of the declaration (see the entry). |
| **R93** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R69's open note on throwing initializers, §15 M9 (R93); **FIXED** for bases and members, same entry | **A constructor left by an exception did not destroy the subobjects it had built.** [except.ctor]/3 destroys every base and member whose initialization completed, newest first, before the exception leaves the constructor. ESBMC destroyed none: for `P() : a(1), b(0)` where `C(0)` throws, `~C` never ran for `a`, so `assert(dtors == 0)` after the handler was SUCCESSFUL and aborts natively; a throw from the constructor's body left every member alive in the same way. | `unwind_constructed_subobjects`, `subobject_destructors`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `initializer_block`, `src/clang-cpp-frontend/clang_cpp_adjust_code_gen.cpp`; `regression/esbmc-cpp/try_catch/ctor_subobject_unwind{,_fail,_thread}` | — | **Fixed**: in a translation unit whose own code throws or catches, a constructor that may throw, of a class with a base or member whose destructor is non-trivial, runs its initializers and body in a try block whose catch-all destroys the subobjects already built, then rethrows. A delegating constructor, virtual bases and a partly built array member are not covered. |
| **R88** | **Medium (no verdict, default configuration)** — R49's residual, §15 M9 (R88); **FIXED**, same entry | **A struct-typed write into a union never propagated, so a loop bounded by it never terminated.** `union U { struct P a; int b; } u; u.a.n = 4;` is `u WITH [a := u.a WITH [n := 4]]`, and the union arm accepted only literal or immutable updates, so `i < u.a.n` never folded and the loop unwound forever. Reached through a struct (`x.u.a.n`) it was the same. | `goto_symex_statet::constant_propagation`, `src/goto-symex/state/goto_symex_state.cpp`; `regression/esbmc/union_struct_member_bound{,_fail}` | **H-C2** | **Fixed**: the union arm gates each update with `update_may_propagate`, as the struct arm does. A read of a sibling member still does not fold, so it terminates no more often than before and answers nothing differently. |
| **R96** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R93's open note on array new, §15 M9 (R96); **FIXED**, same entry | **An array new left its constructed elements alive when a later element's initialization threw.** [except.ctor]/3 destroys the elements whose initialization completed, newest first, before the exception leaves the new-expression. ESBMC destroyed none: in `new C[3]` whose third constructor throws, `assert(dtors == 0)` after the handler was SUCCESSFUL and aborts natively, and the same held for a listed element or the filler of `new C[n]{...}`. | `convert_cpp_new_elements`, `user_code_throws`, `cpp_new_init_list`, `src/goto-programs/builtin_functions.cpp`; `regression/esbmc-cpp/try_catch/array_new_unwind{,_fail}` | — | **Fixed**: in a program whose own code throws or catches, the element construction of an array new of a class with a destructor runs in a try block whose catch-all destroys the elements already built and rethrows. The storage is not freed ([expr.new]/26), and `delete[]` still destroys elements in increasing order. |
| **R115** | **Medium (false FAILED, default configuration, C and C++)** — open PR #8122's note, §15 M9 (R115); **FIXED**, same entry | **The rotate builtins had no model.** `__builtin_rotateleft{8,16,32,64}` and `__builtin_rotateright*` reached symex as bodyless calls, so each returned a nondet value and `assert(__builtin_rotateleft32(0x80000001u, 1) == 3)` was FAILED; the program passes natively. Only the CBMC `--binary` path lowered them (`rol`/`ror` in `cbmc_adapter.cpp`). | `goto_symext::run_builtin`, `src/goto-symex/engine/builtin_functions/run_builtin.cpp`; `regression/esbmc/builtin_rotate{,_fail}` | — | **Fixed**: `run_builtin` lowers each call to two shifts and an or, with the distance and its complement taken modulo the width. |
| **R120** | **High (false FAILED and false SUCCESSFUL, default configuration)** — R113's list of assertions violated after `qsort` and `bsearch`, §15 M9 (R120); **FIXED**, same entry | **`qsort` and `bsearch` had no model.** Both reached symex as bodyless calls: `qsort` left the array as it was and `bsearch` returned a nondet pointer, so `assert(a[0] == 1)` after sorting `{3, 1, 4, 2}` was FAILED, and a comparator called through an incompatible type, which C11 6.3.2.3p8 leaves undefined, verified. Giving them a body exposed a symex abort: an argument whose type cannot be converted to the parameter's stopped the run with `type mismatch`. | `qsort`, `bsearch`, `src/c2goto/library/stdlib.c`; `goto_symext::argument_value`, `src/goto-symex/engine/symex_function.cpp`; `regression/esbmc/qsort_bsearch{,_fail}`, `qsort_compar_incompatible` | — | **Fixed**: `qsort` is an insertion sort that swaps whole elements with `memcpy`, and `bsearch` a binary search whose loop is bounded by a concrete halving count. An argument symex cannot convert is claimed undefined and passed as a nondet value. |
| **R104** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — #8141's open note, §15 M9 (R104); **FIXED**, same entry | **A declaration's constructor or by-value call kept its argument temporaries to block exit.** `D d(C(6));`, `D e{C(1), C(2)};`, `D h = D(C(7));` and `D m = make(C(4));` for a destructible `D` built `d` in place, and the temporaries their arguments created were destroyed at the end of the enclosing block, not of the declaration ([class.temporary]/4). `assert(live == 0)` after the declaration was FAILED, and a pointer kept from the argument, `Q q(P(3)); *q.q` with `~P` deleting it, read freed memory natively and verified. | `convert_decl_initializer`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/decl_argument_temporary{,_fail}` | — | **Fixed**: all three initializer paths destroy the temporaries they created when the declaration ends; only the generic assignment path did. That exposed a second defect: `typeid` built its `type_info` as a temporary, so `std::type_index i(typeid(int));` (the CORE `typeindex_model`) then read a dead object, as `const std::type_info *p = &typeid(int);` already did on master. `typeid` now refers to a static object, one per type, or per site for a polymorphic operand ([expr.typeid]/1; `typeid_object`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/typeid_static_storage{,_fail}`). |
| **R109** | **Medium (false FAILED, default configuration, C and C++)** — found probing builtins, §15 M9 (R109); **FIXED**, same entry | **`__builtin_abs`, `__builtin_labs` and `__builtin_llabs` had no model.** `is_abs_builtin_name` matched `abs`, `labs`, `llabs` and every spelling of `fabs`, but not the integer builtins, so their calls stayed bodyless (`no body for function __builtin_abs`), returned a nondet value, and `assert(__builtin_abs(-3) == 3)` was FAILED; the program passes natively. | `is_abs_builtin_name`, `src/clang-c-frontend/builtin_names.cpp`; `regression/esbmc/builtin_abs{,_fail}` | — | **Fixed**: the three names lower to the `abs` node as `abs` does, in both adjust passes. |
| **R105** | **High (false SUCCESSFUL, `--loop-invariant-check`)** — found reading the loop summary behind R97's C++ residual, §15 M9 (R105); **FIXED**, same entry | **A callee's write through a pointer it was not handed escaped the loop invariant's havoc.** A loop that calls a function writing through a pointer havocs only what the call's pointer arguments point to. A callee that writes through a global pointer, or calls through a function pointer, left the written object at its pre-loop value, so `assert(x == 0)` after ten calls of `*gp = 1` was SUCCESSFUL. | `goto_loopst::compute_function_summary`, `summarise_call`, `goto_loops.cpp` | `regression/loop-invariants/callee_global_pointer{,_fail}`, `callee_function_pointer{,_fail}` | **Fixed**: a callee write counts as covered only through a parameter the callee never reassigns, and a call through a function pointer is never covered; otherwise the invariant is checked at its base case and the loop is left to the unwinder. |
| **R114** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found by a native-differential probe battery, §15 M9 (R114); **FIXED**, same entry | **Every va_list in a frame shared one cursor.** `symex_va_arg` read the frame's `va_cursor` whichever va_list it was given, and `va_start` and `va_copy` only marked a list started. A `va_copy` taken before the first `va_arg`, a second `va_start` on the same list, and a second list started in the same frame each read the argument after the one native code reads: `va_start(ap, n); va_copy(aq, ap); a = va_arg(ap, int); b = va_arg(aq, int);` gave `b` the second argument. | `goto_symext::symex_va_arg`, `va_list_mark_started`, `src/goto-symex/engine/builtin_functions/va_arg.cpp`; `run_builtin.cpp`; `regression/esbmc/va_list_own_cursor{,_fail}` | **H-A7** | **Fixed**: `va_started` keeps each started local va_list's own cursor; `va_start` sets it, `va_copy` copies it, `va_arg` reads and advances it. A list whose cursor is unknown (a parameter, or copied from one) still reads the frame's. A `va_arg` under a nondet branch is still counted on both paths. |
| **R108** | **Medium (false FAILED, default configuration, C and C++)** — open PRs #8122's and #8166's notes, §15 M9 (R108); **FIXED**, same entry | **`__builtin_clrsb` had no model.** `__builtin_clrsb`, `clrsbl` and `clrsbll` reached symex as bodyless calls, so each returned a nondet value and `assert(__builtin_clrsb(-1) == 31)` was FAILED; the program passes natively. | `build_bit_scan` and `goto_symext::run_builtin`, `src/goto-symex/engine/builtin_functions/run_builtin.cpp`; `bit_scan_builtin`, `src/util/lang/c_builtins.h`; `goto_checkt::clz_zero_check`; `regression/esbmc/builtin_clrsb{,_fail}` | — | **Fixed**: clrsb joins the `clz`/`ctz`/`ffs` encoding as `clz(x ^ (x >> (W - 1))) - 1`, which gives `W - 1` at 0 and -1; `--clz-zero-check` does not claim its operand non-zero. |
| **R106** | **High (false SUCCESSFUL and false FAILED, default configuration)** — the KNOWNBUG `github_7707-array`, §15 M9 (R106) | **An array of packed structs got no alignment claim on its base, and a packed object got one on its offset alone.** `build_reference_to` sends an array to `bounds_check`, which claims no alignment, and `construct_from_array` walks into a struct element without one, so `*(uint64_t *)&arr[1].b` was SUCCESSFUL although the array's base is free. `check_pointer_alignment` claims the offset before the object is known, assuming an aligned base, so with `b` at offset 1 and `(uintptr_t)p % 8 == 0` assumed the load was FAILED. | `dereferencet::construct_from_array`, `check_pointer_alignment`, `src/pointer-analysis/dereference.cpp` | — | **Fixed**: an access into an array of structs whose base alignment is below the access width is claimed on the whole address, and the offset-only pre-check skips such objects, leaving the claim to the object-aware sites. |
| **R101** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R90's open note, §15 M9 (R101); **FIXED**, same entry | **The symex memory builtins dropped an invalid target.** `memset`, `memcpy`, `memmove`, `memcmp` and `memchr` resolve their pointers with an INTERNAL dereference, which skips an unknown or invalid value-set entry without a claim. A pointer that held `(char *)0x1000` or `a` resolved to `a` alone: `memset(p, 0, 4)` verified, where `p[0]` reports an invalid pointer. `memchr(p, c, 0)` left its result unassigned on the dropped path, so `memchr(p, 3, 0) == NULL` failed. | `claim_valid_operand`, `memcpy_finish`, `intrinsic_memcmp`, `intrinsic_memchr` and `intrinsic_memset`, `src/goto-symex/engine/builtin_functions/memory_ops.cpp`; `regression/esbmc/mem_intrinsics_invalid_pointer{,_fail}` | — | **Fixed**: when an operand's value set holds an unknown or invalid entry, claim `n == 0 \|\| !INVALID_POINTER(p)`, as a READ dereference would; `memchr` assigns NULL before the per-target results. |
| **R107** | **High (false SUCCESSFUL and false FAILED, `--loop-invariant-check`)** — found reading `havoc_pointees` while working R97's loop-invariant residual, §15 M9 (R107); **FIXED**, same entry | **A pointee too wide to havoc kept its pre-loop value past the invariant.** `havoc_pointees` skipped a written pointee wider than 1024 bits, or one with no static width, but the inductive step still ran, so `p->a[0] = 5` in a loop over `struct { int a[64]; } *p` left `a[0]` at 0 after the loop, and a pointer to a VLA was skipped alike. | `goto_loop_invariantt::havoc_pointees`, `src/goto-programs/goto_loop_invariant.cpp`; `regression/loop-invariants/{wide,vla}_pointee_write{,_fail}` | — | **Fixed**: such a pointee leaves the loop to the unwinder after the base case, as an unresolvable pointer already does. A cheap havoc of a wide pointee stays open (#7502). |
| **R97** | **High (a crash, default configuration)** — found building master against LLVM 18, §15 M9 (R97); **FIXED**, same entry | **`__atomic_test_and_set` and `__atomic_clear` through a `void *` aborted.** The body `clang_c_adjust` generates for them dereferenced the pointer argument at its own pointee type and stored `gen_zero` of it, so a `void *` operand gave a store of nil to a `void` object and goto conversion crashed. Clang before 20 passes every call's pointer as `volatile void *`, so there both builtins crashed on any operand; clang 20 and later pass the operand's own type, and only a `void *` variable crashed. Separately, `clang_c_convert.cpp` named `AtomicExpr::AO__atomic_test_and_set` and `AO__atomic_clear`, which clang 18 and 19 do not define, so master did not compile against the minimum LLVM `CMakeLists.txt` declares. | the `is_atomic_flag_builtin` arm of `clang_c_adjust::instantiate_gcc_polymorphic_builtin`, `src/clang-c-frontend/clang_c_adjust_polymorphic_functions.cpp`; `atomic_has_value_operand` and `get_atomic_expr`, `clang_c_convert.cpp`; `regression/esbmc/atomic_flag_void_pointer{,_fail}`, `github_7642{,_fail}` | — | **Fixed**: a `void` pointee is read and written as `unsigned char`, the byte GCC's documentation names, and the two enumerators are compiled only for clang 20 and later. |
| **R92** | **High (false SUCCESSFUL and false FAILED, `--std c++11`/`c++14`)** — R69's residual, §15 M9 (R92); **FIXED**, same entry | **Only the outermost elided copy was elided.** In `C c = C(C(1));` and `return C(C(x));` clang marks each copy elidable and elides all of them; `elided_copy_source` peeled one, so ESBMC ran the inner copy constructor and destroyed a second object. `{ C c = C(C(1)); } assert(dtors == 2);` was SUCCESSFUL, and the program aborts natively. | `elided_copy_source`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/cxx14_elided_copy_nested{,_fail}` | — | **Fixed**: keep peeling through the bound temporary and the functional cast to the innermost elided copy's source. |
| **R86** | **Medium (false FAILED, default configuration, C++)** — R73's residual, §15 M9 (R86); **FIXED**, same entry | **A value-initialised `new T[n][m]` was not zeroed.** `cpp_new_zero_fill` skipped an array element type, because symex rejects a dereference that yields an array, so `new S[2][3]()` for `struct S { int a = 1; int b; }` left `b` nondet and `assert(p[1][2].b == 0)` was FAILED while the native program passes ([dcl.init]/9). | `goto_convertt::cpp_new_zero_fill`, `src/goto-programs/builtin_functions.cpp`; `regression/esbmc-cpp/cpp/new_multidim_value_init{,_fail}` | — | **Fixed**: the fill steps over n * m leaves through a pointer to the leaf type, as the constructor loop does. The failing half is FAILED on master too, since a nondet member covers every value the fill could store. |
| **R76** | **High (false SUCCESSFUL, `--big-endian`)** — R75's open note, §15 M9 (R76); **FIXED**, same entry | **Big-endian aggregates were flattened little-endian.** `flatten_to_bitvector` put element and member 0 in the low bits whatever the byte order, while `byte_extract`/`byte_update` read byte address 0 from the most significant bits on a big-endian target. `union { short a[4]; short b[4]; }` stored to `a[1]` read back at `b[2]`, so `assert(u.b[1] != 5)` verified; a member shorter than its union read the low bits instead of address 0; a byte read at a symbolic offset into a struct of 16-bit members got each member's bytes swapped. #4108 compensated for the layout in `dereferencet`, for byte-sized members only. | `flatten_to_bitvector`, `convert_bitcast_to_struct`, the array arm of `convert_bitcast` and `flattened_in_struct`, `src/solvers/smt/smt_bitcast.cpp`; `constant_union2t`, `with2t` on a union, `convert_member` and the union case of `get_by_ast`, `smt_solver.cpp`; the struct byte path in `src/pointer-analysis/dereference.cpp`; `regression/esbmc/big_endian_{union_array_lane,union_short_member,struct_byte_access}{,_fail}`, `big_endian_union_trace_fail`, `github_571_{1,2,3}`, `github_571_1_fail` | — | **Fixed**: on a big-endian target the lowest address sits in the most significant bits everywhere a bit-vector stands for an object, and #4108's compensation is removed. `regression/cheri-128`, all `--big-endian`, needs a CHERI build and was not run. |
| **R99** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R102's open note, §15 M9 (R99); **FIXED**, same entry | **A braced list in a mem-initializer or a class temporary still built each class element twice.** `V() : w{M(5)} {}` and `a = W{M(5)};` constructed `M(5)` in a `tmp$`, copied it into the element and destroyed the `tmp$`, so the element's destructor ran once more than its constructor. | `remove_sideeffects`, `remove_temporary_object`, `src/goto-programs/goto_sideeffects.cpp`; `convert_assign`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/braced_list_member_init{,_fail}`, `braced_list_temporary{,_fail}` | — | **Fixed** in C++17. In C++14, a class element of a list bound to a reference still keeps the elidable copy's temporary to the end of the block (R69's nested-copy residual). |
| **R83** | **High (false FAILED, default configuration)** — R64's residual, the KNOWNBUG `aggregate_init_temp_double_destroy`, §15 M9 (R83); **FIXED**, same entry | **An aggregate destroyed the temporary that initialised its element as well as the element.** `W a{M(5)}`, `W a{t}`, `W a{make()}` and `M arr[2] = {M(1), M(2)}` lowered each element to a temporary with its own scope-exit destructor, copied it into the aggregate, and destroyed it, then destroyed the element again with the aggregate: one destructor per element too many. `H a{std::make_shared<int>(1)}` released the control block twice and freed the shared object under a live owner. | `remove_sideeffects` and `drop_destructor`, `src/goto-programs/goto_sideeffects.cpp`; `regression/esbmc-cpp/cpp/aggregate_element_temporary{,_fail}`, `aggregate_init_{temp,named}_double_destroy`, `shared_ptr_member_copy` | — | **Fixed**: a temporary that is a struct or array initialiser's element keeps its DEAD and loses its destructor; the aggregate's destructor destroys it once. |
| **R101** | **High (false FAILED and false SUCCESSFUL, default configuration, C++)** — found probing R83's fix, §15 M9 (R101); **FIXED**, same entry | **`delete[]` destroyed the elements in increasing order.** [expr.delete]/6 destroys them in decreasing order of address, the reverse of construction, as a local array's destructors already run. `convert_cpp_delete` counted its loop up from element 0, so a program that observes the order verified the wrong one. | `convert_cpp_delete`, `goto_convert.cpp`; `regression/esbmc-cpp/cpp/delete_array_reverse_order{,_fail}` | H-C2 | **Fixed**: the loop counts down from the element count and destroys element `i - 1`. |
| **R98** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R81's open note, §15 M9 (R98); **FIXED**, same entry | **A user-placement new allocated.** `get_new_storage` routed a program's own `operator new` to goto-conversion only when it took the size alone, so `new (pool) T` and `new (pool) T[n]` with a user-declared `operator new(size_t, Pool &)` became a fresh built-in allocation and the function never ran. A pool that hands out its buffer verified `(unsigned char *)p == pool.buf` as FAILED, and a pool that hands out one slot twice verified as SUCCESSFUL. | `get_new_storage` in `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `adjust_new` in `src/clang-cpp-frontend/clang_cpp_adjust_expr.cpp`; `do_cpp_new` in `src/goto-programs/builtin_functions.cpp`; `migrate_cpp_new` and `back_sideeffect_cpp_new` in `src/util/irep/migrate.cpp`; `regression/esbmc-cpp/cpp/user_placement_new{,_fail}` | — | **Fixed**: an allocation function whose parameters are the size and the placement arguments is called with them. |
| **R102** | **High (false FAILED, default configuration, C++)** — R83's residual, §15 M9 (R102); **renumbered from R83** on merging master, which uses that number for the destructor count; this branch's commit titles predate the renumbering; **FIXED**, same entry | **A braced list built each class element in a temporary and copied it in.** With R83 the destructors balance, but `W a{1, M(5)}` still constructed `M(5)` in a `tmp$` object and copied it bitwise into `a.m`, so the constructor's `this` was not the element: with `built = this` in `M`'s constructors, `assert(built == &a.m)` was FAILED, as it was for `W b{3, t}`, `M arr[2] = {M(6), M(7)}` and a nested list. | `construct_in_place`, `remove_initializer_sideeffects`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/aggregate_init_member_in_place{,_fail}`, `aggregate_init_named_double_destroy_fail`, `shared_ptr_member_copy_fail` | — | **Fixed** for a declaration's initialiser: each class element is constructed in the object itself. |
| **R83** | **Medium–High (no verdict, default configuration)** — found probing R69's residuals, §15 M9 (R83); **FIXED**, same entry | **`delete[]` of a class with a destructor never terminates.** `E *p = new E[3]; delete[] p;` unwinds the destructor loop forever under default flags. `delete[]` does not carry the element count, so `convert_cpp_delete` bounds the loop by `DYNAMIC_SIZE(p) / sizeof(E)` (#6584). Symex lowers a heap object's `DYNAMIC_SIZE` to `__ESBMC_alloc_size[POINTER_OBJECT(p)]`, which it cannot read back, so the bound never becomes constant; #7464's value-set resolution skips heap objects. #6584's own tests run under `--incremental-bmc` for this reason. | `convert_cpp_delete`, `goto_convert.cpp`; `resolve_dynamic_size_by_value_set`, `symex_valid_object.cpp`; `track_new_pointer`, `memory_alloc.cpp`; `regression/esbmc-cpp/cpp/delete_array_dtor_bound{,_fail}` | H-C2 | **Fixed**: `track_new_pointer` records each heap object's renamed size, and `DYNAMIC_SIZE(p)` resolves to it when the value set names that one object. |
| **R100** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R79's open note, §15 M9 (R100); **FIXED**, same entry | **A temporary in a class-type return value was never destroyed.** `C make() { return C(C(4).v + 1); }` left `C(4)` alive, so after `C c = make();` the destructor count was 0 where native has 1, in every `--std` mode. `remove_return_value_sideeffects` dropped every entry pushed while lowering a class-type value, to keep the object the value is copied from, and took the other temporaries with it. | `remove_return_value_sideeffects` and `value_sources`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/return_class_temporary_destroyed{,_fail}` | — | **Fixed**: only the entries of the temporaries the value is copied bitwise from are dropped; the others are unwound with the locals. A value whose lowering branches keeps the old rule. |
| **R99** | **High (false FAILED, default configuration)** — R62's residual, §15 M9 (R99); **FIXED**, same entry | **A dereference through a pointer to a pointer-to-VLA reported an incompatible base type.** Since R63 each declarator binds its own size local, so `int (*p)[m] = a; int (**pp)[m] = &p;` gives `p` the type `int (*)[m$1]` and `*pp` the type `int (*)[m$2]`. `dereference_type_compare` compared the two exactly and failed `(*pp)[1][1] == 7`, which holds natively, with "Object accessed with incompatible base type". The types are compatible: an array of non-constant size is compatible with any array of the same element type (C11 6.7.6.2p6). | `dereference_type_compare`, `src/pointer-analysis/dereference.cpp`; `regression/esbmc/vla_pointer_to_pointer{,_fail}` | H-C2 | **Fixed**: pointer types whose levels differ only where one array size is not constant are accepted, with a cast to the wanted type. |
| **R102** | **High (false SUCCESSFUL and false FAILED, default configuration)** — PR #8128's open note, §15 M9 (R102); **FIXED**, same entry | **A local whose declaration a jump skips named another activation's object.** A new frame copied its caller's L1 renaming, and only `symex_decl` gave a local a fresh instance. After a jump past the declaration (`switch (k) { int y; case 0: ... }`, or `goto` over `int y;`), `y` kept the caller's instance in a recursive call, or the level1-global name when no activation had declared it, so an inner call overwrote the outer `y`. Its lifetime starts on entry to its block (C11 6.2.4p6). | `symex_function_call_code`, `symex_function.cpp`; `symex_decl`, `symex_other.cpp`; `regression/esbmc/switch_skipped_decl_recursion{,_fail}` | H-C2 | **Fixed**: a new frame gives each local and parameter of its function a fresh L1 instance, and the frame's first `DECL` of it keeps that instance. |
| **R82** | **High (false FAILED, default configuration)** — R61's residual, §15 M9 (R82); **FIXED**, same entry | **A pointer to a variable-length array scaled by a free size.** `rename_type` renamed a symbolic array size only on an expression's own array type and its first subtype, and only when the size was a bare symbol. A pointer's subtype was never renamed, so `p = a + 1` with `int (*p)[m]` scaled by `m` as an unconstrained L0 symbol, and `(*p)[2]` of a correct program was an array-bounds violation. Sizes deeper than the second level, or spelt `m + 1`, were missed the same way. | `goto_symex_statet::rename_type`, `rename_array_sizes` and `fixup_renamed_type`, `src/goto-symex/state/goto_symex_state.cpp`; `regression/esbmc/vla_pointer_stride{,_fail}` | — | **Fixed**: every non-constant array size is renamed, through array and pointer subtypes. A VLA size reassigned after its declarator is still read at its current value (#8019). |
| **R81** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R65's open note, §15 M9 (R81); **FIXED**, same entry | **An array placement new allocated.** The frontend routed only the scalar form of `::operator new(size_t, void *)` to `get_placement_new`; `new (buf) T[n]` took the allocating `cpp_new[]` path, so its elements were built in fresh memory and `buf` was left alone. `new (buf) int[2]{1, 2}` made `p == buf` fail and `assert(((int *)buf)[1] != 2)` verify. | `get_new_storage` in `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `cpp_new_at` and `do_cpp_new` in `src/goto-programs/builtin_functions.cpp`; `migrate_cpp_new` and `back_sideeffect_cpp_new` in `src/util/irep/migrate.cpp`; `regression/esbmc-cpp/cpp/array_placement_new{,_fail}` | — | **Fixed**: the placement address is recorded on the `cpp_new[]` side effect, evaluated once, and assigned in place of the allocation; the elements' initialisation runs as before. |
| **R74** | **High (a crash, default configuration)** — R60's residual, §15 M9 (R74); **FIXED**, same entry | **A vector operation with one constant operand broadcast the other vector whole.** `distribute_vector_operation`'s mixed case treats the operand that is not a constant vector as a scalar and pairs it with every lane, so `{1,2,3,4} + b` for a vector `b` built lane by lane became `{1 + b, 2 + b, ...}`, a 32-bit lane added to a 128-bit vector, and the SMT layer aborted in `mk_bvadd`. | `distribute_vector_operation`, `src/irep2/irep2_utils.h`; `unit/util/simplify2t.test.cpp`, `regression/esbmc/vector_op_nonconstant_lane{,_fail}` | — | **Fixed**: a vector operand contributes its matching lane. |
| **R82** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found probing R69's C++14 residual, §15 M9 (R82); **FIXED** for expression statements, same entry | **A temporary in an expression statement outlived it.** `get(C(1));`, `take(C(1));` with a by-value class parameter, `k = get(C(1));` and a `for` increment that builds a temporary ran the destructor at the end of the enclosing block, not at the end of the statement ([class.temporary]/4). `assert(live == 1)` after `get(C(1));` was SUCCESSFUL. Only a declaration's initializer and a discarded `temporary_object` unwound their full-expression's entries. | `convert_block` and `convert_for`, `src/goto-programs/goto_convert.cpp`; the block and `for` arms of `convert_native_rec`, `src/goto-programs/goto_convert_functions.cpp`; `regression/esbmc-cpp/cpp/expression_statement_temporary{,_fail,_legacy}` | — | **Fixed**: an expression statement destroys the temporaries it created when it ends; a declaration, a discarded temporary and an expression statement share `destroy_full_expression_temporaries`. A temporary in an `if`, `while` or `for` condition is still destroyed at block exit. |
| **R79** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R69's residual, §15 M9 (R79); **FIXED**, same entry | **A temporary in a `return` statement's full-expression was never destroyed.** `int k() { return C(1).v; }` left the destructor count at 0, so `k(); assert(dtors == 0);` verified and `assert(dtors == 1)` failed, in every `--std` mode; native destroys the temporary before `k` returns. `convert_return` dropped every scope-exit entry pushed while lowering the return value, to keep the return slot of `return A(n);` alive, and took the other temporaries with it. | `goto_convertt::convert_return`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/return_temporary_destroyed{,_fail}` | — | **Fixed** for a non-class return value: its temporaries are unwound after the value is captured and before the locals. A temporary in a class-type return value, or in one branch of `?:`, `&&` or `||`, is still not destroyed (open, §15); the class-type case is R100. |
| **R61** | **High (false SUCCESSFUL, default configuration; aborts)** — found by the H-C1 slicing census, §15 M9 (R61); **FIXED**, same entry | **A flattened VLA's stride is computed in whatever type its sizes have.** `flatten_array_type` multiplied the level sizes in the second level's type, and a VLA size keeps its own (`int`, `long`), while a constant level over a variably-modified element is an `int`. Where the widths differed (`int a[2][m][3]`, `int a[2][3][m]` with `long m`) the multiplication tripped `assert_arith_2ops_consistency` on a symbolic index, or under `--no-slice` on the declaration alone; where they agreed at 32 bits the stride wrapped silently: `int a[2][3][m]` with `3 * m == 2^32 + 2` makes `a[1][0][0]` alias `a[0][0][2]`, a false SUCCESSFUL. | `flatten_array_type`, `src/solvers/smt/smt_solver.cpp`; `regression/esbmc/vla_{middle_dim,two_dims_flat,middle_dim_decl,stride_wrap_inner,stride_wrap_middle,long_size_truncation}{,_fail}` | — | **Fixed**: the product is taken in `size_t`. |
| **R60** | **Medium–High (no verdict, default configuration; an abort)** — found by the H-C1 slicing census, §15 M9 (R60); **FIXED**, same entry | **An array of GCC vectors aborts the SMT layer.** `__attribute__((vector_size(16))) int a[1]; a[0][0] = c;` trips the `mk_store` width assertion on Bitwuzla and Z3: the array's range was the vector's element while each store wrote a whole vector. Behind it, a subscript into a vector read out of an array was lowered as another array dimension (`mk_eq` abort), and a counterexample over such an array aborted in `smt get` and in `get_index_value`. | `get_flattened_array_subtype`, `convert_array_index`, `get_index_value`, `get_by_ast`, `src/solvers/smt/smt_solver.cpp`; `regression/esbmc/array_of_vector_{store,symbolic,vla}{,_fail}`, `array_of_vector_{ops,trace_fail}` | — | **Fixed**: a vector inside an array is the element, not a dimension, and a vector model is read back as a finite array of its elements. `--array-flattener` and Boolector residuals in §15. |
| **R53** | **High (false SUCCESSFUL, default configuration)** — found by the G14 re-measure of self-verification, §15 M9 (G14, R53); **FIXED**, same entry | **Template specialisations that differ only in a member-pointer argument share one symbol.** Functions, methods, parameters and variables take clang's USR as their id, and the USR spells a member-pointer type argument as nothing: `get<int A::*>` and `get<long B::*>` are both `c:@F@get<# >#S0_#`, so the last body converted wins for both. A trait read through `get` returns the wrong specialisation's value, and `assert(get(&A::b) == 2)` reports **SUCCESSFUL** under Bitwuzla and Z3 where the native binary aborts. Members of `W<int A::*>` and `W<long B::*>` collide the same way, and so do plain overloads `f(int A::*)` and `f(long B::*)` (`c:@F@f# #`). Records are unaffected: their ids are fully qualified names, which spell `int A::*`. | `clang_cpp_convertert::get_decl_name`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/cpp/member_pointer_{,class_}template_arg{,_fail}`, `member_pointer_overload{,_fail}`, `member_pointer_var_template{,_fail}`, `member_pointer_make_tuple`, `nullptr_template_arg{,_fail}` | §13 G14 | **Fixed**: a USR-derived id whose enclosing template arguments or function types print a member pointer gets that text appended; every other id is unchanged. A `nullptr` template argument, spelled as nothing too, is covered by recording its type. |
| **R54** | **High (false SUCCESSFUL, default configuration, C and C++)** — found while chasing G18, §15 M9 (R54); **FIXED**, same entry | **Same-named local classes share one record.** A named record takes its id from `getFullyQualifiedName`, which omits the enclosing function, so `struct S` in `f` and `struct S` in `g` are one `tag-struct S`, and the second definition is read through the first's layout. In C, two local `struct S` with their members in opposite orders make `*(int *)&s = 7; return s.a;` return 7 in both functions, and a program that aborts natively reports **SUCCESSFUL** under Bitwuzla and Z3. Other layouts abort in `assert_type_compat_for_with` (`irep2_expr.cpp:333`) or `member2t`. A class template specialised on such a class, `Box<S>`, collides the same way. | `clang_c_convertert::get_decl_name`, `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc/local_struct_{same_tag,nested_macro}{,_fail}`, `regression/esbmc-cpp/cpp/local_{class,enum,member_pointer}_template_arg{,_fail}` | — | **Fixed**: a local record's name gains its enclosing function's id and the definition's line, column and, inside a macro, the raw encoding of its macro location. A record that is, or is a member of, a class template specialisation gains the ids of the function-local declarations among its arguments: records, enums and declaration arguments, through packs, pointers, references, arrays, function types, member pointers and nested specialisations. The suffix is identifier-shaped for goto2c. **Residuals**: locals of blocks and captured regions; two same-named *variables* in one macro expansion, whose clang USRs share the expansion location. |
| **R55** | **High (false SUCCESSFUL, default configuration, C++)** — the root cause of G18, found by reducing it, §15 M9 (G18, R55); **FIXED**, same entry | **A function-local static's dynamic initializer ran before `main`.** `get_var` hoisted every static initializer into `static_lifetime_init`, which is right for C, where it is a constant expression, and wrong for C++, where it runs on the first pass through the declaration ([stmt.dcl]/3). `int bump() { return ++g; } void n() { static int c = bump(); }` never calls `n`, yet `assert(g == 1)` in `main` reports **SUCCESSFUL**; calling `n` twice made correct programs FAILED, and a class-typed static was constructed before `main` from whatever its arguments held then. | `clang_c_convertert::get_var`, `src/clang-c-frontend/clang_c_convert.cpp`; `goto_convertt::convert_decl`; `regression/esbmc-cpp/cpp/static_local_*` | — | **Fixed**: such a static is zero-initialised, the frontend adds an `<id>$init_guard` symbol, and `convert_decl` lowers the declaration to `atomic { if (!guard) { init; guard = 1; } }`, constructing in place through `convert_decl_initializer`. **Residuals**: arrays keep the hoisted form; `--clang-cpp-irep2-adjust-only` keeps it too; exit-time destructors of statics are not modelled, before or after. |
| **R84** | **High (false SUCCESSFUL, default configuration, C++)** — R55's array residual, §15 M9 (R84); **FIXED**, same entry | **A function-local static array's dynamic initializer still ran before `main`.** `has_dynamic_local_init` excluded every array, so `static int a[2] = {bump(), bump()};` in a function never called left `assert(g == 2)` in `main` **SUCCESSFUL**, and calling the function twice made correct programs FAILED. A second gap hid behind it: `Expr::isConstantInitializer` does not look at an `InitListExpr`'s array filler, so `static T a[2] = {}` over a constructor that is not `constexpr` read as a constant initializer and was hoisted too. | `clang_c_convertert::has_dynamic_local_init`, `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc-cpp/cpp/static_local_array_dynamic_init{,_fail}`, `regression/esbmc-cpp/cpp/static_local_array_filler{,_fail}` | — | **Fixed**: an array takes the guarded path unless one constructor call builds it, and the test is `VarDecl::hasConstantInitialization`, [basic.start.static]/2's constant initialization. **Residual**: `static T a[2];` with a non-trivial constructor keeps the hoisted form, because only `static_lifetime_init` expands that call per element; fixed as R107. |
| **R107** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R84's residual, §15 M9 (R107); **FIXED**, same entry | **A function-local static array of a class was built before `main`.** `static T a[2];` with a constructor that is not `constexpr` is dynamic initialization, run the first time control passes the declaration ([stmt.dcl]/3). `has_dynamic_local_init` excluded an array built by one constructor call, so the elements were constructed in `static_lifetime_init`: in a function never called, `assert(g == 2)` in `main` was **SUCCESSFUL**, and `assert(g == 0)` before the first call FAILED. | `clang_c_convertert::has_dynamic_local_init`, `src/clang-c-frontend/clang_c_convert.cpp`; `goto_convertt::construct_array_elements`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/static_local_class_array{,_fail}` | — | **Fixed**: the array takes the guarded path, and `convert_dynamic_static_init` runs the one constructor call on every element, recursing through nested arrays. |
| **R56** | **High (false SUCCESSFUL, default configuration, C and C++)** — R54's variable residual, §15 M9 (R56); **FIXED**, same entry | **Two same-named locals declared by one macro expansion share one symbol.** A local variable's id is its clang USR, which encodes the expansion offset, so `{ unsigned char s = 200; } { int s = 1000; r2 = s; }` from one macro gives one `c:t.c@113@F@main@s` of type `unsigned char`, the second block stores 1000 into it, and `assert(r2 == 232)` reports **SUCCESSFUL** under Bitwuzla and Z3 where native C reads 1000. | `clang_c_convertert::get_decl_name`; `regression/esbmc/macro_local_same_name{,_fail}` | — | **Fixed**: a local variable declared inside a macro expansion gains its macro location's raw encoding, which is unique per expanded token; a spelling offset, the first version, did not separate an inner macro expanded twice inside one outer expansion. |
| **R57** | **Medium (no verdict, C++20)** — found by review of R53's fix, §15 M9 (R57); **FIXED**, same entry | **A class-type template argument aborts the frontend.** `template <S s> int g() { return s.x; }` used as `g<S{1}>()` exits with `ERROR: Unable to generate the USR`: clang's USR generator gives up on the specialisation, on its constructors and parameters, and on the template parameter object `S{1}` names. The object has no declaration ESBMC converts, so a reference to it had no symbol either. | `clang_c_convertert::get_decl_name`, `clang_cpp_convertert::get_decl_name`, `get_decl_ref`; `regression/esbmc-cpp/cpp/class_nttp_{param_object,class_template}{,_fail}` | — | **Fixed**: when the USR fails, the id falls back to the Itanium mangled name (complete-object variants for constructors and destructors; a parameter is named after its function), and the parameter object gets a static symbol valued by its `APValue` on first reference ([temp.param]/8). |
| **R58** | **High (false SUCCESSFUL, default configuration, multi-file C and C++)** — found by the corpus-wide id census, §15 M9 (R58); **FIXED**, same entry | **Each file's copy of a header's internal-linkage entity shared one symbol.** Several C files are merged into one AST, and the importer rightly keeps each file's copy of a `static` function or variable a header defines, but the USR names the header, so the copies, and the function's static locals, got one id. `static int counter(void) { static int c; return ++c; }` in a header called once from each of two files returns 1 in both natively; ESBMC shared `c`, so `assert(y == 2)` reported **SUCCESSFUL**. A header's `static int g` shared between files did the same. | `clang_c_convertert::get_decl_name`; `regression/esbmc/header_static_per_tu{,_fail}` | — | **Fixed**: `header_internal_suffix` numbers the second and later copies of an internal-linkage function or variable with the same USR (`@tu<k>`), and their locals follow; the first copy keeps its id, so single-file programs and the operational models are unchanged. |
| **R41** | **Medium (spurious counterexample, `--ir-ieee`)** — found by re-measuring §15 M9 (side finding 2), whose enclosure diagnosis it refutes; **FIXED**, §15 M9 (R41) | a float symbol's real value is unconstrained between max_normal and the infinity sentinel, so `|x| > max_normal` and `x == INFINITY` disagree about the same value and `IEEE_MUL`'s invalid-operation arm gives `0*f` a NaN predicate | `smt_solver.cpp` `convert_terminal`, `ir_ieee_conv.cpp` `is_inf_real` | `regression/floats/ir_ieee_symbol_magnitude` | Assert `|x| <= max_normal \| |x| == sentinel` alongside the existing subnormal-gap axiom. |
| **R42** | **Medium–High (no verdict, default configuration)** — found by a trip-count shape census extending R30, §15 M9 (R42); **FIXED**, same entry | **A loop bounded by a constant element of a multi-dimensional array never terminates.** Constant propagation excluded every multi-dimensional array since 2017, so `t[0][0]` stays symbolic, `is_false(new_guard)` never fires and the loop unwinds forever. 1-D folds; 2-D and 3-D do not, whether initialised, `const`, `static`, assigned, or reached through a flat or row pointer | `goto_symex_statet::constant_propagation`, `goto_symex_state.cpp`; census of 20 trip-count shapes, 8 of 15 array shapes hung | R30's census method | Bound the exclusion by element count rather than dropping it: the gate had an unrecorded reason and removing it outright costs 11x on a 64x64 array. |
| **R37** | **Low (spurious counterexample and missed bug, but unreachable below an 8 EiB allocation)** — found by code review of R36's fix, §15 M9 (R36); **FIXED**, §15 M9 (R37) | **An offset at or above `2^63` reads negative in the pointer comparator.** `char *p = malloc(n); char *q = p + n; assert(q >= p);` — defined by C11 6.5.8p5 — reports `FAILED` with `n = 0x8000000000000000`. The signed reading R36 installs is a *convention*: `pointer_struct`'s offset member is `ptraddr_type2()`, full unsigned width, and `memory_alloc.cpp` caps allocations just under `2^64`, so the huge object is representable and reachable. Both error directions exist — a guarded branch on such a pointer is pruned instead. This is the residual R36 knowingly accepts, the two readings being mutually exclusive | `src/solvers/smt/smt_memspace.cpp` `convert_ptr_cmp`; `pointer_struct` in `smt_solver.cpp`; the allocation cap in `memory_alloc.cpp` | `regression/esbmc/ptr_rel_huge_object` (CORE), `regression/esbmc/alloc_ptrdiff_max`, `alloc_above_ptrdiff_max`, `alloc_ptrdiff_max_fail` | **Fixed for `malloc`**, §15 M9 (R37): the cap is `PTRDIFF_MAX`, which puts every *defined* offset of a `malloc`ed object below `2^63` and so makes the signed reading exact there. `alloca` and `realloc` are **not** capped and still reproduce the row's witness verbatim — registered as **R38**. Note the standard argument runs the other way from what this row first claimed — see the entry |
| **R38** | **Low (spurious counterexample and missed bug, but unreachable below an 8 EiB allocation)** — found by code review of R37's fix, §15 M9 (R38); **FIXED**, §15 M9 (R38 fix) | **R37 survives through `alloca` and `realloc`.** The `PTRDIFF_MAX` cap R37 installs is gated on `is_malloc`, and `symex_realloc` never bounds its size at all, so both still lay out an object whose upper offsets alias the below-base encoding. `char *p = alloca(n); char *q = p + n; assert(q >= p);` reports `FAILED` at `n = 0x8000000000000000` — the same witness value R37's row records — and the `realloc` spelling fails at `0xFFFFFFFFFFFFFFDF`. The `malloc` spelling of the same program verifies, so the three allocation paths now disagree about the same property | the `is_malloc` gates on the size guards in `src/goto-symex/builtin_functions/memory_alloc.cpp`; `goto_symext::symex_realloc`, which hands its size straight to `create_dynamic_memory_symbol` | `regression/esbmc/ptr_rel_huge_object_alloca`, `ptr_rel_huge_object_realloc` (both now CORE), `ptr_rel_huge_object_force_success` (KNOWNBUG), `force_malloc_success_negative_indirect` | **FIXED**, §15 M9 (R38 fix): `alloca` bounds by assumption (it has no failure outcome to report), `realloc` joins the cap to its failure condition after the zero-size check. Both recorded obstacles dissolved — `getenv` never needed changing, and the 400 s blow-up belonged to the reverted attempt's shared helper. **Residual, measured and left open**, §15 M9 (R38 residual): under `--force-malloc-success` and `--force-realloc-success` the cap is not applied, since assuming it away would prune a negative-size request vacuously. Exempting that case by inspecting the argument's syntax was built and **refuted** — one intervening assignment (`size_t n = a; malloc(n)`) hides the typecast, the cap is assumed anyway, and a reachable `assert(0)` becomes a false SUCCESSFUL. Every other cut is worse or costs the >400 s M9 (R37) measured. The defect stays confined to allocations at or above 8 EiB |
| **R39** | **High (false SUCCESSFUL, default configuration)** — found by code review of R38's fix, §15 M9 (R39); **FIXED**, same entry | **The cap's *constant* arm is still gated on `is_malloc`, and above the layable bound that is a vacuous proof.** R38 un-gated the symbolic arm; the constant classification at `memory_alloc.cpp:671` — #6660's, which returns NULL for a request `malloc` cannot serve — was left `malloc`-only. `char *p = __builtin_alloca(-1); p[0] = 1; assert(0);` reports **`VERIFICATION SUCCESSFUL`**: the request exceeds `max_layable_size()`, the address-space constraint is unsatisfiable, and every execution is pruned — R25's mechanism, surviving in the path #6660 did not classify. Between `PTRDIFF_MAX` and that bound the same gate reproduces R38's witness verbatim, at a *constant* size. The `malloc` spelling of both programs is correct | the `is_malloc` gate on the constant arm of `goto_symext::symex_mem`, `src/goto-symex/builtin_functions/memory_alloc.cpp`; pre-existing since **#6660** | `regression/esbmc/alloca_const_above_layable`, `ptr_rel_huge_object_alloca_const`, `alloca_ptrdiff_max` (all CORE) | **Fixed**: classify a constant request for either path, and report it for `alloca` (`alloca: size exceeds PTRDIFF_MAX`) rather than bounding it by assumption. The asymmetry with R38's symbolic arm is the principle — an assumption that prunes *some* UB executions is a bound, one that prunes *all* of them is a vacuous proof. NULL is handed back so no unrepresentable object is laid out; it does not model a failure C defines, the claim has already reported the program. **`--multi-property` masks the whole defect** — per-claim slicing drops the allocation, so the same program is `FAILED` under it and `SUCCESSFUL` by default |
| **R114** | **High (false SUCCESSFUL and false FAILED, default configuration)** — listed as open by PR #8170 (R109), found again by a native-differential probe battery, §15 M9 (R114); **FIXED**, same entry | **The `__builtin_` spelling of a `<math.h>` function had no body.** `__builtin_copysign`, `__builtin_fmax`, `__builtin_floor`, `__builtin_sqrt`, `__builtin_frexp` and the rest of the family reached symex as bodiless calls, so each returned a nondet value and wrote nothing through a pointer argument: `int e = 0; __builtin_frexp(8.0, &e); assert(e == 0);` was **SUCCESSFUL** (native: `e == 4`), and `assert(__builtin_copysign(1.0, -2.0) == -1.0)` FAILED. | `clang_c_convertert::rewrite_builtin_ref`, `src/clang-c-frontend/clang_c_convert.cpp` | `regression/esbmc/builtin_libm_call{,_fail}` | Rewrite the call to the plain name, which has an operational model. |
| **R40** | **Low (spurious counterexample, default configuration; the same 8 EiB floor as R37)** — found by R39's probes, §15 M9 (R39); **FIXED**, §15 M9 (R40) | **A VLA declaration is never bounded at `PTRDIFF_MAX`.** `uint64_t n = nondet_uint64(); char a[n]; char *q = a + n; assert(q >= a);` reports `FAILED` — R37's witness through a fourth allocation path. `goto_convertt::generate_dynamic_size_vla` asserts only that the *size computation* does not overflow the address space and that the dimension is positive, so an object between `PTRDIFF_MAX` and `2^64` is declared and its upper offsets read negative in the comparator. Unlike R39 there is no vacuity: a reachable `assert(0)` under a 2^64-16 VLA is still reported, the stack object not being subject to the address-space layout constraint. The bounds check reads the same size signed — `0 < (signed long int)tmp$1` — and invents an out-of-bounds at index 0 | `goto_convertt::generate_dynamic_size_vla`, `src/goto-programs/goto_convert.cpp:612-690` | `regression/esbmc/ptr_rel_huge_object_vla` (now CORE), `vla_above_ptrdiff_max`, `vla_ptrdiff_max`, `vla_bounds_preserved` (all CORE) | **Fixed**, §15 M9 (R40): bound the size at the `DYNAMIC_SIZE` assignment — the only place a VLA's size reaches symex, and renaming has exposed its constness by then. Symbolic sizes are assumed below the cap as `alloca`'s are; a constant one is reported, per R39. The predicted obstacle held: an `ASSUME` emitted in `goto_convert` is stated on a symbol symex may constant-fold to a violating value, which is R39's vacuity through a different door, so the site could not be the lowering. Carries `needs-svcomp-run`: every VLA program passes through it |
| **R104** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found reading `symex_realloc`, §15 M9 (R104); **FIXED**, same entry | **`realloc` copied only the first object its pointer might point to.** `analyze_old_object` took `internal_deref_items.front()` and copied that object into the new allocation on every path, so when the pointer could point to `a` or `b`, the new block held the first object's contents even on the path where it pointed to the other one. | `goto_symext::analyze_old_object`, `memory_alloc.cpp` | — | **Fixed**: each object the pointer may point to is copied under the guard that it is the one pointed to. Objects of another element type than the first are not copied, and the 128-element copy cap still applies to constant counts (see the entry). |
| **R12** | **Info (bounded by design)** | With `--no-unwinding-assertions`, `loop_bound_exceeded` emits an *assumption* that truncates the path; a `VERIFICATION SUCCESSFUL` then covers only the truncated prefix. This is intended BMC behaviour, but the repo has already been bitten by it in *verification harnesses* (`docs/agents/subagents/esbmc-verifier.md` bans pairing it with reachability checks, gate G2). | `goto_symext::loop_bound_exceeded`, `symex_goto.cpp:497-523` | H-A5 | No code change; encode as an acceptance criterion (§11.3) so no harness in this plan ever uses that flag. |
| **R12** | **Info (bounded by design)** | With `--no-unwinding-assertions`, `loop_bound_exceeded` emits an *assumption* that truncates the path; a `VERIFICATION SUCCESSFUL` then covers only the truncated prefix. This is intended BMC behaviour, but the repo has already been bitten by it in *verification harnesses* (`CLAUDE.md` bans pairing it with reachability checks). | `goto_symext::loop_bound_exceeded`, `symex_goto.cpp:497-523` | H-A5 | No code change; encode as an acceptance criterion (§11.3) so no harness in this plan ever uses that flag. |
| **R111** | **High (false SUCCESSFUL, false FAILED and no verdict, default configuration)** — R88's residual, §15 M9 (R111); **FIXED**, same entry | **An integer `op=` a floating operand ran as integer arithmetic.** `remove_assignment` chose `ieee_<op>` from the assignment's type, which is E1's, so `int i; i /= 3.5;` built an integer `div2t` over two doubles and Z3 rejected the sort. `+=`, `-=` and `*=` reached the solver as `add2t`/`sub2t`/`mul2t` on doubles, which Z3's operator overloads turn into round-to-nearest `fp.add`/`fp.sub`/`fp.mul`, ignoring the program's rounding mode: under `FE_UPWARD`, `long long x = 1LL << 53; x += 1.0;` gave `2^53` instead of `2^53 + 2`. | `goto_convertt::remove_assignment`, `src/goto-programs/goto_sideeffects.cpp`; `regression/esbmc/compound_assign_float_rhs{,_fail}` | — | **Fixed**: the operation is floating-point when E1 or E2 is. |
| **R110** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R88's residual, §15 M9 (R110); **FIXED**, same entry | **A `__sync_*` call on an unsigned char or short returned a signed value.** Clang rewrites `__sync_fetch_and_add(&c, 1)` to the sized `__sync_fetch_and_add_1`, declared `char (volatile char *, char, ...)`, and gives the call the type `unsigned char`. The converter typed the call from the callee's declared return type, so the result went through a `char` temporary: with `c = 200`, `int k = __sync_fetch_and_add(&c, 1); assert(k < 128);` was SUCCESSFUL. | `CallExprClass`, `clang_c_convertert::get_expr`, `src/clang-c-frontend/clang_c_convert.cpp`; `regression/esbmc/sync_unsigned_result{,_fail}` | — | **Fixed**: a call to a builtin with custom type checking takes the call's type. |
| **R103** | **High (false FAILED and false SUCCESSFUL, default configuration, C++)** — R83's open note, §15 M9 (R103); **FIXED**, same entry | **A temporary bound to an aggregate's reference member died with the full-expression.** `convert_decl_initializer` destroys every temporary of a non-reference declaration's initializer after the assignment, so `R x{M(1)};` ran `~M` before the next statement, although [class.temporary]/6 extends the temporary to the lifetime of `x`. A C++20 parenthesised `R y(M(1))` is not extended and lowers to the same GOTO. | `goto_convertt::convert_decl_initializer`, `goto_convert.cpp`; `CXXParenListInitExprClass`, `clang_c_convert.cpp` | — | **Fixed**: the entries of a temporary whose address is an operand of the declared aggregate, at any nesting depth, stay on the destructor stack until scope exit; the parenthesised form casts that address so it is not matched. |
| **R116** | **Medium (false SUCCESSFUL, `--overflow-check`)** — R109's open note, §15 M9 (R116); **FIXED**, same entry | **`abs(INT_MIN)` had no overflow claim.** The C frontend lowers `abs`, `labs`, `llabs` and their `__builtin_` forms to an `abs2t` node, and `goto_checkt::check_rec` added overflow claims for `neg`, `add`, `sub`, `mul`, `div` and `mod` but not `abs`. `int x; __ESBMC_assume(x <= -2147483647); return abs(x);` was SUCCESSFUL under `--overflow-check`, although C11 7.22.6.1p2 leaves `abs(INT_MIN)` undefined. | `goto_checkt::overflow_check`, `src/goto-programs/goto_check.cpp`; `regression/esbmc/abs_overflow_check{,_fail}` | — | **Fixed**: a signed `abs` gets the claim of negating its operand. |
| **R116** | **Medium (false FAILED, default configuration, C and C++)** — R109's, R113's and R114's open note, §15 M9 (R116); **FIXED**, same entry | **The bit-reverse builtins had no model.** `__builtin_bitreverse{8,16,32,64}` reached symex as bodyless calls, so each returned a nondet value and `assert(__builtin_bitreverse16(0x1234) == 0x2c48)` was FAILED; the program passes natively. Only the CBMC `--binary` path lowered them (`cbmc_adapter.cpp`). | `goto_symext::run_builtin`, `src/goto-symex/engine/builtin_functions/run_builtin.cpp`; `regression/esbmc/builtin_bitreverse{,_fail}` | — | **Fixed**: `run_builtin` lowers each call to the shift-and-mask reversal, swapping groups of 1, 2, 4, ... bits. |
| **R118** | **Medium (false FAILED, default configuration, C and C++)** — R113's open note, §15 M9 (R118); **FIXED**, same entry | **`ilogb` and `logb` had no model.** `ilogb`, `logb` and their `f` and `l` forms (and their `__builtin_` spellings, which R114 rewrites to the plain name) reached symex as bodyless calls, so each returned a nondet value and `assert(ilogb(8.0) == 3)` was FAILED; the program passes natively. | `src/c2goto/library/libm/logb.c`; `regression/esbmc/ilogb_logb{,_fail}` | — | **Fixed** for `float` and `double`: both take frexp's exponent minus one. `ilogbl` and `logbl` inherit `frexpl`, which gives the wrong exponent on x86-64 (open). |
| **R119** | **High (false FAILED, default configuration)** — R113's open note on `cbrt`, §15 M9 (R119); **FIXED** for `double` and `float`, same entry | **`cbrt` and `cbrtf` had no model.** Neither had a body under `src/c2goto/library/libm`, so each call returned a nondet value: `assert(cbrt(27.0) == 3.0);` was FAILED. | `src/c2goto/library/libm/musl/cbrt.c`, `cbrtf.c`; `regression/esbmc/cbrt_model{,_fail}` | — | **Fixed** with musl's implementations. `cbrtl` still returns a nondet value. |
| **R128** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R123's open note, §15 M9 (R128); **FIXED**, same entry | **A `va_list` parameter read at its frame's cursor, which every `va_arg` advanced.** A read through a `va_copy` advanced the frame's cursor as well as its own, so a callee that copied its `va_list` parameter, read the copy and then read the parameter skipped an argument: `f(2, 1, 2)` gave `b == 2` where native execution gives 1, so `assert(f(2, 1, 2) == 12)` was SUCCESSFUL. A read through a `va_copy` in the caller before the call did the same. | `goto_symext::va_list_cursor`, `src/goto-symex/engine/builtin_functions/va_arg.cpp`; `regression/esbmc/va_list_parameter_cursor{,_fail}` | — | **Fixed**: a `va_list` parameter that points to one local `va_list` reads and advances that one's cursor. |
| **R127** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R121's open note on the `+`, ` ` and `#` flags, §15 M9 (R127); **FIXED**, same entry | **`printf` ignored the `-`, `+`, ` ` and `#` flags, an integer's precision and a string's width and precision.** `printf_formattert` consumed the flags without applying them, so the modelled return value was the length without them: `printf("%+d", 5)` returned 1 where C11 7.21.6.1p6 gives `+5`, so `assert(printf("%+d", 5) == 1)` was SUCCESSFUL. `%.3d`, `%#x`, `%#o`, `%5s` and `%.1s` were wrong the same way. | `printf_formattert::process_format`, `src/goto-symex/trace/printf_formatter.cpp`; `regression/esbmc/printf_flags_length{,_fail}` | — | **Fixed**: the flags, precision and width are laid out as C11 7.21.6.1p4-8 gives them, for a constant argument and in the bounds for a non-constant one. A `#` with a floating conversion is still not modelled. |
| **R124** | **High (false SUCCESSFUL, default configuration)** — R113's open note on `sscanf`, §15 M9 (R124); **FIXED**, same entry | **`scanf`, `sscanf` and `fscanf` always matched every conversion.** `symex_input` set the return value to the number of conversions in the format, so the matching-failure and `EOF` paths (C11 7.21.6.2p16) were never explored: `int r = sscanf("abc", "%d", &x); assert(r == 1);` was SUCCESSFUL. A `%n` was counted as well, so `sscanf(s, "%d%n", &x, &n)` could return 2. | `src/goto-symex/engine/builtin_functions/io.cpp`; `regression/esbmc/scanf_return_count{,_fail}` | — | **Fixed**: the call returns a nondet count in `[EOF, items]`, `%n` excluded, and stores item `k` only when the count exceeds `k`. Inputs are still nondet even when the source string is a constant. |
| **R131** | **Medium (false FAILED, default configuration)** — R124's open note on `%n`, §15 M9 (R131); **FIXED**, same entry | **A `%n` target was written even when the scan stopped before it.** `symex_input` havocked a `%n` target unconditionally, so after `int n = -1; int r = sscanf("abc", "%d%n", &x, &n);`, `if (r < 1) assert(n == -1);` failed, although C11 7.21.6.2p12 writes it only when the directive is reached. | `src/goto-symex/engine/builtin_functions/io.cpp`; `regression/esbmc/scanf_percent_n_reached{,_fail}` | — | **Fixed**: a `%n` target after `k` input items is written only when the count is at least `k`. |
| **R129** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R121's open note, §15 M9 (R129); **FIXED** for text and `%d`, `%i`, `%u` conversions, same entry | **`sprintf` and `snprintf` of a nondet integer never wrote their destination.** `symex_sprintf_store` stored only an output known byte for byte, so `char d[2]; sprintf(d, "%d", x);` with `x` in `[10, 99]` raised no bounds violation, and the return value, a nondet in the formatter's type-wide range, was unrelated to the buffer. | `src/goto-symex/engine/builtin_functions/io.cpp`; `regression/esbmc/sprintf_nondet_int_output{,_fail}` | — | **Fixed**: the output's length is a symbolic expression in the arguments, the return value equals it, and the characters before the NUL are nonzero nondet values. A `%s` of an array, a float, a flag, width or precision, and `vsprintf` and `vsnprintf` still leave the destination unchanged. |
| **R123** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R112's open note, §15 M9 (R123); **FIXED**, same entry | **A `va_copy` made in the function a `va_list` was passed to read that function's arguments.** R112 made `va_arg` find the frame that declared the `va_list`, but a copy is a local of the callee, so its reads resolved to the callee's frame. In a non-variadic helper each read gave 0; in `int mid(int n, va_list outer, ...)` called as `mid(0, ap, 9)` from `g(1, 3)`, `va_copy(cp, outer); va_arg(cp, int)` gave 9, so `assert(g(1, 3) == 9)` was SUCCESSFUL. A copy of a parameter also kept no position of its own, so reading the parameter after the copy moved the copy. | `goto_symext::va_list_copy`, `va_list_frame`, `src/goto-symex/engine/builtin_functions/va_arg.cpp`; `regression/esbmc/va_copy_callee_va_list{,_fail}` | — | **Fixed**: a `va_copy` destination records the `va_list` it was copied from and reads that one's frame, from the position the source had. |
| **R122** | **High (false SUCCESSFUL and false FAILED, default configuration, x86-64)** — R118's open note on `frexpl`, §15 M9 (R122); **FIXED**, same entry | **The `long double` forms of `frexp` and `ldexp` read the wrong bits.** The model took the mantissa width from `LDBL_MANT_DIG`, which is 64 on x86-64 (the x87 format), but ESBMC encodes a 128-bit `long double` as IEEE binary128 with 112 fraction bits. `frexpl(1024.0L, &e)` did not give `e == 11`, and `assert(ldexpl(1.0L, 3) != 8.0L)` was SUCCESSFUL; `scalbnl`, `scalblnl`, `ilogbl` and `logbl` call them. | `src/c2goto/library/libm/frexp.c`; `regression/esbmc/frexpl_binary128{,_fail}` | — | **Fixed** by giving the binary128 mantissa width directly. `cbrtl` still has no model. |
| **R142** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R55's and R107's open note on exit-time destructors, §15 M9 (R142); **FIXED**, same entry | **Nothing ran after `main` returned.** `execution_statet::symex_step` ended the path at `main`'s `END_FUNCTION` unless `--memory-leak-check` or `--termination` was set, so the `atexit` handlers that `__ESBMC_main` calls next were never checked: `void h(void) { assert(0); }` registered with `atexit` was SUCCESSFUL in C and C++. The C++ frontend also never destroyed objects with static storage duration, so a failing assertion in a global's destructor was SUCCESSFUL, and a global that frees its memory in its destructor was a `forgotten memory` FAILED under `--memory-leak-check`. | `execution_statet::symex_step`, `src/goto-symex/scheduler/execution_state.cpp`; `clang_cpp_maint::static_lifetime_destroy`, `src/clang-cpp-frontend/clang_cpp_main.cpp`; `rw_sett`, `src/goto-programs/rw_set.cpp`; `regression/esbmc/atexit_after_main_return{,_fail}`, `regression/esbmc-cpp/cpp/static_storage_exit_destructors{,_fail}` | — | **Fixed**: when there is exit-time code, `main`'s return runs the atexit handlers (called only if the program mentions `atexit`) and the static destructors atomically and ends the path when `__ESBMC_pthread_end_main_hook` returns. Destructors run in reverse definition order, function-local statics first and only if constructed. Arrays of class type and `exit()` still skip them. |
| **R130** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R113's list of assertions violated after `longjmp`, §15 M9 (R130); **FIXED**, same entry | **`longjmp` did not transfer control.** The `longjmp` model was an empty body, so execution continued after the call, and `setjmp` returned a nondet value with the state it had when it was first called. With `if (setjmp(b) == 0) f(); else assert(g == 0);` and `f` setting `g = 1` before `longjmp(b, 2)`, the assertion fails natively and was SUCCESSFUL; code after a `longjmp`, which never runs, was checked as reachable. | `src/c2goto/library/setjmp.c`; `lower_longjmp`, `src/goto-programs/lower_longjmp.cpp`; `regression/esbmc/longjmp_frames{,_fail}`, `regression/cstd/jump_bug` | — | **Fixed**: `setjmp` stores a token in the `jmp_buf` and returns 0, and a GOTO pass resumes after the `setjmp` call whose frame recorded that token, returning through the frames in between. Off under `--enable-unreachability-intrinsic`. Non-volatile locals keep their values rather than becoming indeterminate (C11 7.13.2.1p3). |
| **R139** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found by a native-differential probe battery, §15 M9 (R139); **renumbered from R125** on merging master, which uses that number for the aligned allocation functions; **FIXED**, same entry | **`strnlen` had no model.** It reached symex as a bodyless call, so each call returned a nondet value and read nothing: `assert(strnlen("hello", 3) == 3)` was FAILED, and `char b[4] = {'a','b','c','d'}; strnlen(b, 5);`, which reads past `b` (ASan reports a stack-buffer-overflow), was SUCCESSFUL. | `src/c2goto/library/string.c`; `regression/esbmc/strnlen_model{,_fail}` | — | **Fixed**: `strnlen` reads at most `maxlen` bytes and stops at the first null, as POSIX.1-2008 specifies. |
| **R140** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R89's open note, §15 M9 (R140); **FIXED**, same entry | **A temporary in an operand of `&&`, `||` or `?:` in a condition outlived the condition.** `if`, `while`, `for` and `do`/`while` conditions with a side-effecting `&&` or `||` were split into one branch per operand, and each operand kept its temporaries to the end of the enclosing block. `while (n < 3 && C().ok()) ++n;` built three objects and destroyed none before the loop ended, so `assert(dtors == 0)` after it was SUCCESSFUL and aborts natively. A `?:` condition and an `if` with an `else` were not split but kept block scope too. | `generate_conditional_branch` and `convert_ifthenelse`, `src/goto-programs/goto_convert.cpp`; `remove_condition_sideeffects`, `src/goto-programs/goto_sideeffects.cpp`; `regression/esbmc-cpp/cpp/condition_short_circuit_temporary{,_fail}` | — | **Fixed**: a condition whose side effects create a temporary with a destructor is not split; it is lowered whole, and R86's guarded destructors run before the branch. |
| **R133** | **High (false SUCCESSFUL and false FAILED, default configuration)** — PR #8320's open note on `log10`, §15 M9 (R133); **FIXED**, same entry | **`log10` was wrong at exact powers of ten.** The model returned `log(x) / M_LN10`, and `log` is a truncated Taylor series, so `log10(1000.0)` was not `3.0`: `assert(log10(1000.0) == 3.0);` was FAILED and `assert(log10(1000.0) != 3.0);` was SUCCESSFUL. | `src/c2goto/library/libm/musl/log10.c`; `regression/esbmc/log10_model{,_fail}` | — | **Fixed** with musl's `log10`. `log`, `log2` and `log1p` keep the series. |
| **R131** | **High (false FAILED and false SUCCESSFUL, default configuration, C++)** — R117's open note, §15 M9 (R131); **FIXED**, same entry | **A temporary in a comma's left operand was destroyed at the comma.** A discarded `temporary_object` emits its destructor where it is lowered, so in `int a = (T(), seen());` `~T` ran before `seen()`, where [class.temporary]/4 runs it at the end of the full-expression. `assert(a == 0)`, which holds natively, was a false FAILED, and `assert(a == 1)`, which aborts natively, a false SUCCESSFUL. Declarations, assignments, conditions, call arguments and `return` were all affected. | `remove_comma_operand`, `destroy_comma_operand_temporaries`, `src/goto-programs/goto_convert.cpp`; `regression/esbmc-cpp/cpp/comma_operand_temporaries{,_fail}` | — | **Fixed**: a temporary object in a comma operand is lowered as a used value, so the enclosing full-expression destroys it; a reference declaration, which keeps its other temporaries to the end of the scope, destroys these after the declaration. |
| **R134** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R131's open note (PR #8320), §15 M9 (R134); **FIXED**, same entry | **`strcasecmp` and `strncasecmp` had no model.** Neither had a body under `src/c2goto/library`, so each call returned a nondet value and read nothing: `assert(strcasecmp("Hello", "hELLO") == 0)` was FAILED, and `strncasecmp(a, "ABC", 3)` with `char a[2]` was SUCCESSFUL although it reads past `a`. | `strncasecmp`, `strcasecmp`, `src/c2goto/library/strings.c`; `regression/esbmc/strcasecmp_model{,_fail}` | — | **Fixed**: both compare bytes as `unsigned char` after `tolower`, the POSIX locale's mapping. |
| **R136** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R93's open note, §15 M9 (R136); **FIXED**, same entry | **A delegating constructor whose body threw left its object alive.** [except.ctor]/4 runs the object's destructor when the body of a delegating constructor exits by an exception, since the target constructor has completed the object. R93's unwinding skipped delegating constructors, so the destructor never ran: with `C(int b) : C(false) { if (b) throw 2; }`, `assert(dtors == 0)` after catching from `C c(1);` was SUCCESSFUL, and `assert(dtors == 1)` was FAILED. | `clang_cpp_convertert::unwind_constructed_subobjects`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `regression/esbmc-cpp/try_catch/ctor_delegating_body_unwind{,_fail}` | — | **Fixed**: the body after the delegation runs in a try block whose catch-all handler calls the class destructor on `this` and rethrows. |
| **R126** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R89's open note, §15 M9 (R126); **FIXED**, same entry | **A temporary in an operand of `&&`, `||` or `?:` in a condition outlived the condition.** `if`, `while`, `for` and `do`/`while` conditions with a side-effecting `&&` or `||` were split into one branch per operand, and each operand kept its temporaries to the end of the enclosing block. `while (n < 3 && C().ok()) ++n;` built three objects and destroyed none before the loop ended, so `assert(dtors == 0)` after it was SUCCESSFUL and aborts natively. A `?:` condition and an `if` with an `else` were not split but kept block scope too. | `generate_conditional_branch` and `convert_ifthenelse`, `src/goto-programs/goto_convert.cpp`; `remove_condition_sideeffects`, `src/goto-programs/goto_sideeffects.cpp`; `regression/esbmc-cpp/cpp/condition_short_circuit_temporary{,_fail}` | — | **Fixed**: a condition whose side effects create a temporary with a destructor is not split; it is lowered whole, and R86's guarded destructors run before the branch. |
| **R125** | **High (false SUCCESSFUL and false FAILED, default configuration, C++17)** — R98's open note on the aligned forms, §15 M9 (R125); **FIXED**, same entry | **A program's aligned `operator new` and `operator delete` were never called.** For a type with new-extended alignment, `new A` calls `operator new(size_t, std::align_val_t)` ([expr.new]/16). `get_new_storage` refused every aligned form and `resolve_deallocation_function` every aligned `delete`, so both used the built-in allocation: two `new A` from a replacement that returns one pool were distinct objects (`assert(a != b)` SUCCESSFUL, aborts natively), and a counter in the replacement stayed 0 (FAILED, passes natively). | `get_new_storage`, `get_dealloc_function`, `get_align_val`, `src/clang-cpp-frontend/clang_cpp_convert.cpp`; `convert_cpp_delete`, `src/goto-programs/goto_convert.cpp`; `remove_cpp_delete`, `src/goto-programs/goto_sideeffects.cpp`; `migrate_cpp_delete`, `src/util/irep/migrate.cpp`; `regression/esbmc-cpp/cpp/aligned_operator_new{,_fail}` | — | **Fixed**: the frontend passes `alignof(T)` as the `std::align_val_t` argument to a defined aligned `operator new` and `operator delete`, sized or not. |
| **R126** | **Medium (false FAILED, default configuration)** — R119's open note, §15 M9 (R126); **FIXED**, same entry | **`cbrtl` had no model.** A call returned a nondet value, so `assert(cbrtl(27.0L) == 3.0L);` was FAILED; `__builtin_cbrtl`, which R114 rewrites to `cbrtl`, was the same. | `src/c2goto/library/libm/cbrtl.c`; `regression/esbmc/cbrtl_model{,_fail}` | — | **Fixed** by a model that refines `cbrt`'s result with two Newton steps in `long double`. |
| **R132** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R114's open note, §15 M9 (R132); **FIXED**, same entry | **A `va_arg` on one branch moved the `va_list` on both.** The cursor R114 gave each local `va_list` was an `unsigned` in symex, outside the SSA, so a branch that ran `va_arg` advanced it for the path that skipped the branch too. In `if (c) a = va_arg(ap, int); b = va_arg(ap, int);` called with `(0, 1, 2)`, `b` read 2, where C reads 1; `c ? va_arg(ap, int) : 0` did the same. | `goto_symext::symex_va_arg`, `va_list_cursor_symbol`, `src/goto-symex/engine/builtin_functions/va_arg.cpp`; `run_builtin.cpp`; `regression/esbmc/va_arg_branch_cursor{,_fail}` | **H-A7** | **Fixed**: each local `va_list` with its own cursor keeps it in a hidden SSA variable, assigned under the path guard, so a merge gives it a phi. A cursor that is not constant selects the argument it denotes. A `va_list` parameter still reads at its frame's cursor, which is still symex state. |
| **R135** | **High (false SUCCESSFUL and false FAILED, default configuration, C++)** — R104's note on local classes, §15 M9 (R135); **FIXED**, same entry | **Same-named local classes shared one `type_info`.** `typeid` identity is the address of the type's printed name, and a local class prints without its enclosing function, so `S` in `f()` and `S` in `g()`, or in two instantiations of one function template, compared equal, and equal to a namespace-scope `S`. `assert(f() == g())` was SUCCESSFUL. | `rtti_type_name`, `src/clang-cpp-frontend/clang_cpp_convert_vft.cpp`; `regression/esbmc-cpp/cpp/local_class_typeid{,_fail}` | — | **Fixed**: a local class's name carries its record id. |
| **R131** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found by a native-differential probe of string functions, §15 M9 (R131); **FIXED**, same entry | **`strndup` had no model.** The call reached symex without a body and returned a pointer to no object, so any read of the copy was `dereference failure: invalid pointer` and `strndup("hello", 2)` could not be checked. It read no memory and allocated none, so an over-read of an unterminated source and a leaked copy (ASan reports both natively) were SUCCESSFUL. | `src/c2goto/library/string.c`; `regression/esbmc/strndup_model{,_fail}` | — | **Fixed**: `strndup` reads at most `n` bytes, stopping at the first null, and returns a `malloc`ed, null-terminated copy. |
| **R138** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R129's open note, §15 M9 (R138); **FIXED** for a bounded output, same entry | **`sprintf` and `snprintf` of a nondet value through anything but `%d`, `%i` or `%u` left the destination unchanged.** R129 stores text and those three conversions only, so `char b[4]; sprintf(b, "%x", x);` with a nondet `x` raised no bounds violation, and after `char b[12] = "abcdefghijk"; int r = sprintf(b, "%x", x);` `b[r]` still read the old text, so `assert(b[r] == '\0')` was FAILED. | `sprintf_output` and `format_printf_output`, `src/goto-symex/engine/builtin_functions/io.cpp`; `regression/esbmc/sprintf_symbolic_output{,_fail}` | — | **Fixed** when the formatter bounds the output at 1024 characters or fewer: the call writes nondet characters up to a length within those bounds and a NUL after them, each write bounds-checked. |
| **R141** | **High (false SUCCESSFUL and false FAILED, default configuration)** — found reading `nextafter.c` while checking the open notes of PR #8296, §15 M9 (R141); **FIXED**, same entry | **`nextafter` from an infinity returned the infinity.** The model's `FP_INFINITE` case left the value unchanged, so `nextafter(INFINITY, 0.0)` was `INFINITY` rather than `DBL_MAX`, and `nextafterf` was the same: `assert(isinf(nextafter(INFINITY, 0.0)))` was SUCCESSFUL. The `nextafter-spec` and `nextafterf-spec` tests asserted the wrong result. | `src/c2goto/library/libm/nextafter.c`; `regression/esbmc/nextafter_from_infinity{,_fail}`; `regression/floats-regression/nextafter{,f}-spec` | — | **Fixed** by stepping an infinity's bits like a finite value's. `nextafterl` and `nexttoward` still have no model. |
| **R137** | **High (false SUCCESSFUL and false FAILED, default configuration)** — R121's open note on `vsprintf` and `vsnprintf`, §15 M9 (R137); **FIXED** for a format that takes no argument, same entry | **`vsprintf` and `vsnprintf` never wrote their destination.** `symex_sprintf_store` stored only `sprintf` and `snprintf` output, so after `vsprintf(b, "xy", ap)` the buffer kept its old text and `char b[4]; vsprintf(b, "hello", ap);` raised no bounds violation. | `symex_sprintf_store` and `format_printf_output`, `src/goto-symex/engine/builtin_functions/io.cpp`; `regression/esbmc/vsprintf_stores_output{,_fail}` | — | **Fixed** when the format is constant and needs no argument: the output is stored as for `sprintf`. A conversion that reads the `va_list` still leaves the destination unchanged. |

---

## 10. Incremental verification roadmap

Ordered by (risk × tractability). Each milestone yields check-in-able artefacts;
no milestone depends on a later one. The ESBMC extension work items (WI-1…WI-6,
§13.6) run **in parallel** with this track: no property claimed in §8 is blocked
on them.

**M0 — Infrastructure (0.5 wk). — DONE, see §15.**
Re-enable `unit/goto-symex/CMakeLists.txt` (fix the `symex;solvers;
gotoalgorithms;pointeranalysis;util_esbmc;langapi` link set). Stand up the
`regression/esbmc/symex_*` harness skeleton + `test.desc` template. Land the
drift-check script. In parallel, start **WI-1** (`<shared_mutex>` operational
model) and **WI-2** (`<type_traits>` completion), and file G1–G8 as issues (D12).
*Artefact:* one green + one deliberately-red smoke harness proving the pipeline
detects an injected bug; a building `unit/goto-symex` target; WI-1 merged.
*Delivered:* the harness triple, the drift guard + its PR gate, and the
`unit/goto-symex` target. WI-1/WI-2 and D12 remain open and move to M1.

**M1 — Low-level kernels: SSA algebra (1 wk).** H-A1, H-A9, H-A7.
Retires I1/I2/I16; produces the R3 and R7 verdicts. In parallel: **WI-3**
(`initializer_list` / `iterator_traits` / `this_thread` / `aligned_storage`),
which completes the parse path to `renaming.h`. *Artefact:* three Tier-A harness
pairs + the R3 restructure PR if H-A9 confirms the hazard; WI-2/WI-3 merged.
**Revised, §15 M1.** H-A1's Tier-A form was built and **rejected on
tractability** — see §15 and the rule it produced in §6.4. I1/I10/P11 are
instead discharged against the *real* `goto_symext` by H-B1
(`unit/goto-symex/ssa_wellformed.test.cpp`), and I1/I2 against the real
`renaming::level2t` by `unit/goto-symex/renaming.test.cpp`, which also produces
the **R3 verdict** (re-characterised: soundness, not memory safety). H-A7's
I16/R7 obligation is discharged by `unit/goto-symex/frame_lifecycle.test.cpp`
plus a call-site argument. **M1 closed.**

**M2 — Isolated core algorithms: merging and bounding (1.5 wk).**
H-A2 (the highest-value harness), H-A3, H-A5. Dual-solver mandatory.
*Artefact:* merge-soundness proof at arity 2 **and** 3; R2 `SYMEX_INVARIANT` PR.
**Revised, §15 M2.** H-A2's and H-A3's obligations (I8, I6) are observable in the
produced equation, so both are discharged at Tier B by
`unit/goto-symex/merge.test.cpp` per §6.4 — no transcription, no dual-solver gate
needed because no SMT query is involved. H-A5 is likewise Tier B
(`unit/goto-symex/unwind.test.cpp`) and found R13. **M2 closed**; R2's
`SYMEX_INVARIANT` remains M3.

**M3 — Release-mode enforcement (0.5 wk).** R1: introduce `SYMEX_INVARIANT`,
promote the ~10 load-bearing asserts, measure the runtime cost on
`regression/esbmc` (accept if < 2 %). *Artefact:* invariant macro + benchmark
note. This is a prerequisite for M1/M2's proofs to mean anything in the shipped
binary. **Done, §15 M3** — 7 promotions covering I1, I2, I6 and R7, with
`unit/goto-symex/invariant.test.cpp` as the evidence that each fires under
`NDEBUG`; cost below measurement resolution. **M3 closed.**

**M4 — Individual symex operations on the real engine (1.5 wk).**
H-B1 (SSA validator — build it first, reuse everywhere), H-B4, H-B5, H-B2.
Run the **WI-4** Tier-B′ pilot here (include the real `renaming.h`, drive the
real `level1t`) — gated on parse **and** < 60 s verification; a negative result
is recorded in §13.3 and Tier A is kept.
*Artefact:* `unit/goto-symex/{ssa_wellformed,renaming,phi,determinism}.test.cpp`;
R5 promoted to a real validator; WI-4 verdict.
**Revised, §15. M4 closed.** H-B1 (#6487), H-B4 (#6491), H-B5 and H-B2 all
discharged; H-B5's cases live in `merge.test.cpp`, which already owned I8, so
there is no `phi.test.cpp`. H-B2 found R15 and refuted objective 7's
"byte-identical" wording. **WI-4 was not run** and carries to M5 with D14.

**M5 — Constraint generation: the slicer (1 wk).** H-A4, H-B3, then the
**H-C1** sweep over all 1430 `regression/esbmc` CORE tests. *Artefact:* slicer
equisatisfiability suite + the first whole-corpus parity report.
**Closed, §15 M5.** H-C1 (1328 agreed, 0 diverged) and H-C2 (1174 agreed, **11
diverged** → R16, R17) via `oracle_flag_parity.py`, which also covers H-C3/H-C5
by argument; H-A4's A4.2 at Tier B in `unit/goto-symex/slice.test.cpp`; H-B3's
equisatisfiability via H-C1, with the per-claim residue passed to H-C7. H-A4 and H-B3 remain;
per §6.4, H-A4's obligations should be discharged at Tier B rather than
transcribed. The scheduled CI job (§11.2) is not yet wired.

**M6 — Subsystem interaction: concurrency (1.5 wk).** H-A6, H-C4, and the R11
investigation (pointer-mediated writes in `get_expr_globals`). Highest
uncertainty — budget for the answer being "there is a real gap". *Artefact:* MPOR
relation proof + POR/state-hashing parity report + an R11 verdict.
**Closed, §15 M6.** H-C4 run (258/0 and 255/0). R11 answered and **superseded by
R18**: a confirmed default-configuration false SUCCESSFUL where POR prunes a race
reached through a nested dereference. A6.2 is refuted by that counterexample at
Tier B — the specced Tier-A model would have passed it. A6.1 and A6.3 discharged
by inspection. Both rows M6 carried forward are now closed: **R6** got its
witness and its fix (#6785, §15 M9), and **A6.4** — the active-row reset in
`calculate_mpor_constraints` — is discharged by the run-order invariant the
engine now checks in release (§15 M6 (A6.4)).

**M7 — End-to-end scenarios and regression pinning (1 wk).** H-C2, H-C3, H-C5,
H-C6, H-C7 wired as a scheduled CI job; H-B8. *Artefact:* the oracle job + a
per-oracle baseline of known divergences (each triaged to a filed issue or a
justified waiver — **an untriaged divergence is a blocker, not a baseline**).
**Closed, §15 M7.** H-C3 (1269/0), H-C5 (1360/0), H-C6 (0 violations, 44 of 163
tests exercising the relation), H-B8 (1358/3 → **R19**) and H-C7 (326 compared,
1 diverged) are run; `.github/workflows/aux-symex-oracles.yml` wires all of them with
per-leg baselines, all of which are now triaged and cited.

**M8 — Previously-reported bugs and regression cases (0.5 wk, continuous).**
Convert every historical goto-symex issue with a reproducer into a Tier-A or
Tier-B case; start from the tree's own `KNOWNBUG` inventory. *Artefact:* a
`regression/esbmc/symex_regressions/` index mapping issue → harness.
**Closed, §15 M8.** All 27 goto-symex `KNOWNBUG`s surveyed and indexed; **9 of
27 never reach a verdict on this toolchain**, so their KNOWNBUG status is
uninformative. The index lives in §15 M8 rather than a new directory of copied
tests. R20 (#6544) and R21 (#6545) attribute five of the twelve unattributed
wrong-verdict entries. The Linux re-run (§15 M8 cont. 3) discharges the
"re-measure the masked ones" half: masking drops to 5/28, six tests rejoin the
inventory, and two of them produce **R22**. Triage of the resulting ten
(§15 M8 cont. 7-10) closes the inventory: **R23** (found through `github_162_fail`)
and **R24** (bitfield padding under type punning), both since fixed, with seven of
the eleven entries turning out to be wrong tests rather than defects — six of
those fixed and retired.

**M9 — The Tier-B remainder (0.5 wk).** H-B6 and H-B7, the two rows §7.2 never
scheduled under a milestone. **Closed, §15 M9.** I9 discharged on the real engine
with no defect found; the entry records why the obvious mutant (deleting the
union) is undetectable and the meaningful one (intersecting it) is caught. H-B7
then closed three of §7.3's seven rows and sharpened the rest, and H-A8 — the
row it left live — is closed by a third entry on a real `runtime_encoded_equationt`.
What remains is not backed by a live harness: H-A2's guard algebra is a
cross-document dependency, and H-A6 is refuted-and-fixed (R18, then R29, R31,
R32 and R33) rather than discharged — its census re-runs 22/22 from the tree,
but an enumeration is not the completeness the row claims, and this sentence
previously cited a 21/21 that a later round showed to be over-stated.

Total ≈ 9 engineer-weeks for the verification track, plus ≈ 2 weeks for the
ESBMC extension critical path (WI-1…WI-3, §13.6) running alongside it.
**M1–M3 alone** retire the systemic finding (R1) and the two memory-safety
hypotheses (R3, R7); **M5's H-C1** is the single cheapest high-yield artefact in
the plan and can be run opportunistically from M0.

---

## 11. Automation, regression, and acceptance

### 11.1 Organisation and naming

```
docs/roadmap/goto-symex-verification-plan.md  this document (+ verdict log, §15)
regression/esbmc/symex_<area>_<nn>/           Tier A, passing — owns the kernel
    ├── symex_<area>_<nn>.c
    └── test.desc
regression/esbmc/symex_<area>_<nn>_fail/      Tier A, anti-vacuity twin (§6.1 r5)
regression/esbmc/symex_<area>_<nn>_probe/     Tier A, reachability probe (§6.1 r6)
unit/goto-symex/<area>.test.cpp               Tier B — prefer this, see §6.4
scripts/verification/symex/
    ├── oracle_flag_parity.py                 H-C1, H-C2, H-C3, H-C4, H-C5, H-B8
    ├── oracle_unwind_monotonic.py            H-C6
    ├── oracle_claim_parity.py                H-C7
    ├── oracle_common.py                      shared: args, run, verdict, baseline
    ├── baselines/<leg>.txt                   triaged divergences, one per leg
    └── drift_check.py                        transcription-drift guard
.github/workflows/aux-symex-oracles.yml       scheduled Tier-C job
```

`<area>` ∈ `{ssa, merge, mergequeue, slice, unwind, mpor, frame, eqctx,
lookup, refalias}` — one area per harness family, matching §7. `<nn> = 00` is
the M0 template.

H-C1, H-C2, H-C3, H-C5 and H-B8 are the *same* relation — verdict(A) ==
verdict(B) over a corpus — so §15 M5 replaced the planned shell scripts with one
parameterised `oracle_flag_parity.py`, invoked as `--b=--no-slice`,
`--b=--no-simplify`, `--a=--bitwuzla --b=--z3`,
`--b=--no-interval-symex-guard` and `--b=--smt-during-symex`. It builds each
argument list through `regression/testing_tool.py`'s `TestCase` rather than
re-parsing `test.desc`, so a sweep invokes each input exactly as `ctest` does.
H-C4 is two invocations of the same script (`--b=--no-por`,
`--b=--state-hashing`) over `regression/esbmc-unix`. H-C6 and H-C7 need their own
drivers: the first is monotonicity across bounds rather than a two-configuration
comparison and has to classify a FAILED by the violated property; the second
compares *per-claim* verdicts, where the two interfaces do not enumerate the same
property set (§15 M7).

`--baseline <file>` takes a list of already-triaged divergences: the script exits
non-zero only on a divergence *not* in the file, and prints `STALE-BASELINE` for
a listed test that starts agreeing again, so a fixed defect cannot keep its
exemption silently. Baseline entries must cite a finding id or issue — §11.3's
rule that an untriaged divergence is a blocker, not a baseline, is enforced by
review, not by the script.

The `_fail` and `_probe` directories hold a one-line
`#include "../symex_<area>_<nn>/symex_<area>_<nn>.c"` and select their variant
with `-DSYMEX_HARNESS_PERTURB` / `-DSYMEX_HARNESS_PROBE` on `test.desc` line 3.
The kernel therefore has exactly one copy: a twin cannot silently stop
perturbing the code it is meant to perturb.

Every harness citing `src/goto-symex` carries, in its header comment, one
`SYMEX-HARNESS-TARGET: <path>::<symbol>` line per transcribed symbol and a
`SYMEX-HARNESS-SHA256:` line holding the checksum of that symbol's definition.
`drift_check.py` re-extracts and re-hashes each; `--update` refreshes them after
a reviewed re-transcription.

### 11.2 CI integration

| Artefact | Trigger | Budget |
|---|---|---|
| Tier A (`regression/esbmc/symex_*`) | every PR, via the existing `ctest -L esbmc` path | each harness < 30 s; the suite's 120 s per-test harness cap is hard |
| Tier B (`unit/goto-symex`) | every PR, `ctest -LE regression` | < 60 s total |
| Tier C oracles | **scheduled**, `.github/workflows/aux-symex-oracles.yml` (`workflow_call` only), called by `ci-weekly.yml` on `41 3 * * 0`, every leg. `ci-nightly.yml` does not call it, and `ci-weekly.yml`'s `workflow_dispatch` runs only the equivalence job | 120 min per leg, mirroring the sanitizer job; `continue-on-error` during bring-up |
| Drift check | weekly, the `symex-harness-drift` job in `ci-weekly.yml` (`17 4 * * 1`), since #7686; not per PR | seconds |
| Sanitizers (Tier D) | the sanitizer job in `ci-weekly.yml` (asan/ubsan/tsan) — add an **msan** leg for R10 | existing budget |

Per repo convention (`AGENTS.md`) the local regression cap is **10 minutes**; a
full-corpus Tier-C sweep is a CI-only activity and must never be run inside a PR
loop. C and C++ runs no longer extract headers to `/tmp`.

### 11.3 Acceptance / rejection criteria

A Tier-A result is **ACCEPTED** only if *all* hold:

1. `VERIFICATION SUCCESSFUL` (or the expected `FAILED` for a `_fail` twin);
2. the log line `Generated N VCC(s), M remaining after simplification` shows
   **M ≥ 1** — `M == 0` is a vacuity smell and is rejected;
3. the anti-vacuity twin reports the *opposite* verdict;
4. the reachability probe fires (`FAILED` where expected);
5. **no** unwinding-assertion failure in the log, and `--no-unwinding-assertions`
   is **absent** from the invocation;
6. **dual-solver agreement** (Bitwuzla and Z3) for any P0 property;
7. the ESBMC commit hash and solver versions are recorded in the verdict log.

Otherwise the result is **INCONCLUSIVE — do not claim**, with a per-criterion
breakdown. "Timed out" is never "SUCCESSFUL".

A Tier-C divergence is **never** auto-waived: it is triaged to (a) a filed
issue, (b) a documented and reviewed semantic difference between the two flag
settings, or (c) a fix. Adding it to a baseline without one of those is
prohibited.

### 11.4 Review checklist for new/changed harnesses

- [ ] Every `__ESBMC_assume` cites the `file:symbol` establishing it.
- [ ] No assumption from the §6.3 forbidden list.
- [ ] Assumptions not discharged by Tier B are listed in §7.3.
- [ ] `_fail` twin exists and produces the opposite verdict.
- [ ] Reachability probe present.
- [ ] The cited source region's checksum is recorded (drift guard).
- [ ] `test.desc` has **no comments** — line 1 mode, line 2 source, line 3 flags,
      line 4+ are expected-output regexes consumed verbatim (Appendix B).
- [ ] Runtime < 30 s; the harness does not depend on `-DNDEBUG` being absent.
- [ ] For a harness that motivates a *code* fix adding or removing a branch:
      Mode C (C-Live / C-Dead) discharged per
      `docs/agents/subagents/esbmc-verifier.md`.

### 11.5 Maintenance

Each harness file header carries: target `file:symbol`, the property IDs it
discharges, its assumption list, and the cited-region checksum. When
`src/goto-symex` changes, the weekly drift guard fails and forces one of:
re-transcribe, widen the harness, or explicitly retire it (with the property
matrix updated in the same PR). The property matrix (§8) is the source of truth
for what is claimed; a claim may not outlive its harness.

---

## 12. Deliverables

| # | Deliverable | Location | Milestone |
|---|---|---|---|
| **D1** | This plan (architecture, scope, properties, risks, roadmap) | `docs/roadmap/goto-symex-verification-plan.md` | — |
| **D2** | Prioritised verification backlog | §9.2 (R1–R12 at M0; the register now runs to R75) × §10 milestones | M0 |
| **D3** | Component-to-harness mapping | §8 property matrix + §7 harness list | M0 |
| **D4** | Property matrix | §8 | M0 |
| **D5** | Risk assessment (harness-design + code-level) | §9.1 / §9.2 | M0 |
| **D6** | Tier-A harnesses: 10 kernels × {ok, fail} — **superseded by §6.4**: only `symex_ssa_00{,_fail,_probe}` exist, the rest moved to Tier B | `regression/esbmc/symex_*/` | M1–M6 |
| **D7** | Tier-B suites (8 files) + working `unit/goto-symex` CMake wiring + drift guard | `unit/goto-symex/`, `scripts/verification/symex/drift_check.py` | M0, M4 |
| **D8** | Tier-C oracle scripts + scheduled workflow | `scripts/verification/symex/`, `.github/workflows/aux-symex-oracles.yml` | M5, M7 — **delivered**, including H-C7 (`oracle_claim_parity.py`), §15 M7 |
| **D9** | `SYMEX_INVARIANT` release-checked macro + promoted invariants + cost benchmark | `src/goto-symex/` | M3 |
| **D10** | Fix PRs for confirmed findings (R2–R5, R7, R10 are tractable; R6/R8/R11 are investigations first) | code PRs, each with Mode-C proof where a branch changes | M1–M6 |
| **D11** | Verdict log — per-harness result, ESBMC commit, solver versions, date — appended to this document | §15 | continuous |
| **D12** | Issues against ESBMC's C++ operational model, one per gap G1–G8 (§13.2), each with a reproducer and two regression tests | GitHub, label `clang-cpp-frontend` | M0 |
| **D13** | ESBMC extension work items WI-1…WI-3 (`<shared_mutex>`, `<type_traits>` completion, `<compare>`/`std::unreachable`, `initializer_list`/`iterator_traits`/`this_thread`) | `src/cpp/library/`, `regression/esbmc-cpp*` | M0–M1 |
| **D14** | Tier B′ pilot result (WI-4) — a harness including the real `renaming.h`, **or** a recorded negative result keeping Tier A | `unit/goto-symex/` or §13.3 | M4 |

---

## 13. Extending ESBMC to verify goto-symex

Tier A is *transcription* only because ESBMC cannot ingest the real headers, and
transcription carries a permanent drift risk (§9.1). This section turns that
caveat into a scheduled work programme: what exactly blocks ESBMC today
(measured, §13.2), what closing it does and does **not** buy (§13.3), which
verification capabilities are genuinely missing versus already present
(§13.4), the bridge to use meanwhile and its hazard (§13.5), and the sequenced
work items (§13.6).

Every work item below is an **independent, upstreamable ESBMC improvement with
its own regression tests** — each benefits any user verifying modern C++, not
only this plan.

### 13.1 Method

```sh
esbmc probe.cpp -Wc,-include,shim.h -I<esbmc includes> --std c++20 --parse-tree-only
```

`-Wc,OPT,...` forwards options to the clang frontend (`--help`: "options
directly to the C/C++ frontends"), so a shim header can stage facilities the
operational model lacks. Starting from `#include <goto-symex/renaming.h>`, each
missing declaration was added to the shim and the probe re-run, until the error
set stopped naming new facilities. A separate 26-case sweep isolated
language-level from library-level support.

### 13.2 Measured gap

**Language support is not the problem.** The 26-case sweep passed on: concepts
and constrained templates, fold expressions, `if constexpr`, `consteval`,
structured bindings, virtual dispatch with `override`/virtual destructor,
exceptions (`throw`/`catch` through `std::exception`), `std::variant`,
`std::optional`, `std::function` with lambdas, `std::tuple` + `std::apply`,
`std::unordered_map`, `std::list`, `std::atomic` with explicit memory orders,
`std::void_t`, `std::alignment_of`. Every failure was a *library* facility.

| ID | Missing facility | Where it blocks | Evidence |
|---|---|---|---|
| **G1** | `<type_traits>`: `is_standard_layout`, `is_trivial`, `is_aggregate`, `is_assignable`, `is_copy_assignable`, `is_copy_constructible`, `is_destructible`, `is_nothrow_move_constructible`, `is_nothrow_move_assignable`, `conjunction`/`disjunction`/`negation`, `aligned_storage`/`aligned_storage_t` | `immer/detail/combine_standard_layout.hpp`, `immer/detail/type_traits.hpp:144-145`, `immer/detail/hamts/champ.hpp:145` | `src/cpp/library/type_traits` (811 lines) defines 34 `is_*` traits; these are absent |
| **G2** | **`<shared_mutex>` — header absent entirely** | `src/util/base/string_pool.h:9` ← `irep_idt.h` ← `irep.h` ← … — reached by **every** ESBMC header | `fatal error: 'shared_mutex' file not found`; no `shared_mutex` in `src/cpp/library/` |
| **G3** | `std::initializer_list` not usable as a template in namespace `std` | `immer/detail/hamts/champ.hpp:290`, `immer/map.hpp:178` | `no template named 'initializer_list' in namespace 'std'` |
| **G4** | `std::iterator_traits<T>::difference_type` | `immer/detail/type_traits.hpp:148` | `expected unqualified-id` at the `difference_type` member |
| **G5** | `std::this_thread::yield` | `immer/lock/spinlock_policy.hpp:44` | `no member named 'this_thread' in namespace 'std'` |
| **G6** | `<compare>`: `std::strong_ordering` for a defaulted `operator<=>` | any C++20 defaulted three-way comparison | probe: `cannot default 'operator<=>' because type 'std::strong_ordering' was not found` |
| **G7** | `std::unreachable` (C++23) | `irep2`'s exhaustive-dispatch tails (`std::unreachable()`) | probe: `no member named 'unreachable' in namespace 'std'` |
| **G8** | C++23 library surface generally | the subsystem builds at `-std=gnu++23`; frontend regression stops at `regression/esbmc-cpp20` | `build/compile_commands.json` |

**G2 is the first-order blocker** and is independent of `immer`: it stops
*any* file that reaches `irep_idt`, which is essentially every ESBMC header.
It is also the cheapest to close.

> **Re-measured 2026-08-05 — the table above is stale; see §15 M9 (G-remeasure).**
> **All seven probes now pass: G1–G7 are closed**, so §13.6's WI-1, WI-2 and
> WI-3 are all done. The blocker for including an ESBMC header is no longer a
> missing STL facility but **G9** below. Probe G7 at `--std c++23`, not c++20 —
> `std::unreachable` is a C++23 name and the OM gates it correctly.
>
> **Re-measured again 2026-08-17 — G9 is closed too; see §15 M9 (G9).** It took
> #7046 *and* a `const` on `map`'s copy constructor. Two blockers behind it were
> only visible once it lifted: **G10**, `<stddef.h>`'s one-shot guard defeating
> clang's `__need_*` re-include protocol, and **G11**, `offsetof` not being an
> integer constant expression — which is what stopped `immer`, and through it
> all of `src/irep2`. `renaming.h` now reaches boost alone.
>
> | ID | Facility | 2026-07-27 | 2026-08-05 |
> |---|---|---|---|
> | G1 | `<type_traits>` (4 probes) | absent | **closed** |
> | G2 | `<shared_mutex>` | header absent | **closed** — `src/cpp/library/shared_mutex` exists |
> | G3 | `std::initializer_list` as a template | absent | **closed** |
> | G4 | `iterator_traits::difference_type` | absent | **closed** |
> | G5 | `std::this_thread::yield` | absent | **closed** |
> | G6 | `<compare>` `strong_ordering` | absent | **closed** |
> | G7 | `std::unreachable` | absent | **closed** — #6631; needs `--std c++23` |
>
> **G9 — `std::map` with an incomplete `mapped_type`.** `irept` declares
> `typedef std::map<irep_idt, irept> named_subt` (`src/util/irep/irep.h:41`),
> naming `irept` as the `mapped_type` from inside its own definition. The OM's
> `<map>` instantiates the node eagerly and rejects it: `field has incomplete
> type 'mapped_type' (aka 'irept')`. This is the **sole** remaining error on
> `#include <goto-symex/renaming.h>`. The asymmetry with line 38's
> `std::vector<irept> subt`, which parses, is the standard's:
> [container.requirements.general] grants incomplete-type support to `vector`,
> `list` and `forward_list` **only** (N4510, adopted for C++17), so libstdc++
> accepting `named_subt` is a QoI extension the OM is not obliged to match.
> Closing G9 means either matching that extension in the OM's `map`, or changing
> `named_subt` — and the second is an ESBMC-wide change, not an OM one.
>
> **Re-measured 2026-09-06 — parsing is no longer the blocker at all; see §15
> M9 (self-verification re-measure).** `--parse-tree-only` over
> `#include <goto-symex/renaming.h>` emits **zero** errors. The three-item boost
> residue the M9 (G9) entry named — `std::basic_string_view` and
> `std::basic_streambuf` absent as templates, `swprintf`/`vswprintf` undeclared
> — is gone. G1–G11 are all closed and this table is closed with them.
>
> **The blocker moved one stage downstream, to conversion.** The same include
> with an empty `main` now aborts in `clang_c_convert.cpp:2875` on
> `assert(init_stmt.getNumInits() == 1)`. Two new items, both in the frontend
> rather than the operational model, and neither in ESBMC's own headers:
>
> | ID | Blocker | Smallest failing include | Symptom |
> |---|---|---|---|
> | **G12** | An `InitListExpr` shape the converter's fallback arm does not accept, somewhere in `irep2_type.h`'s own body | `irep2/irep2_type.h` | `assert(init_stmt.getNumInits() == 1)` aborts the binary |
> | **G13** | `__atomic_test_and_set` and `__atomic_clear` are unhandled `AtomicExpr` kinds | `util/symtab/symbol.h`, via boost's spinlock | `ERROR: Unknown Atomic expression` → `CONVERSION ERROR` |
>
> **G12 and G13 are fixed (G12 by #7702, #7801 and #7938; G13 by #7658), and the blocker moved into
> symex as G14, 2026-09-24.** `irep2/irep2_type.h` and `goto-symex/state/renaming.h`
> (the header moved in the `goto-symex/` split) then converted and aborted in
> `symex_assign_member` on `assert_type_compat_for_with` (`irep2_expr.cpp:333`).
> The cause was a frontend naming collision, **R53**; with it fixed both headers
> reach `VERIFICATION SUCCESSFUL`. See §15 M9 (G14, R53).
>
> **G13 is not C++-specific and has nothing to do with the union it was first
> attributed to.** `clang_c_convert.cpp:4620-4700` handles 21 `AO__atomic_*`
> cases; a seven-builtin census found `__atomic_load_n`, `store_n`,
> `fetch_add`, `exchange_n` and `compare_exchange_n` all verify, and only
> `test_and_set` and `clear` fail. Three lines of C reproduce it:
> `unsigned char c; int main(){ return __atomic_test_and_set(&c, __ATOMIC_ACQUIRE); }`
>
> **G12 is reduced but not fully isolated** (#7643). C-Reduce 2.10.0 takes
> `irep2_type.h` from 586 lines to five, still aborting on the same assertion:
>
> ```cpp
> #include <irep2/irep2.h>
> class a : type2t {
>   std::vector<irep_idt> b;
>   static constexpr auto c = make_tuple(&a::b);
> };
> ```
>
> The predicate required `Converting` to be reached, no `PARSING ERROR`, and
> the assertion text *with* its file and line, so the reduction cannot have
> drifted onto a different abort. Which ingredient is load-bearing is still
> open: `std::make_tuple()` with no arguments, with `int` member pointers,
> with a `std::vector<int>` member pointer, and with a `std::vector<irep_idt>`
> member pointer over the real `irep_idt` all verify, so `type2t` — or
> something else reached through `irep2.h` — is required and `irep_idt` alone
> is not sufficient.
>
> **A one-line input hits the same assertion**, and is worth keeping separate
> because it is *not* a reduction of this header and shares no established
> trigger with it beyond the line it lands on: `__complex__ int c = {1, 2};`
> aborts, while `__complex__ int c = {1};` verifies. `_Complex` is a scalar
> builtin taking a two-element brace-init, so it is neither
> struct/array/vector nor union and has more than zero initialisers — the one
> combination the arm does not cover.

### 13.3 Tractability — parsing is necessary, not sufficient

Closing G1–G8 makes the code *parse*. Whether ESBMC can then *verify* it is a
separate axis, and the STL operational model's cost scales steeply:

| Probe | Flags | Result |
|---|---|---|
| 1-key `unordered_map<string,POD>` + `make_shared` | `--unwind 4` | `SUCCESSFUL`, **4.6 s**, 2132 VCCs |
| 4-key `unordered_map` insert+read loop | `--unwind 5` | `SUCCESSFUL`, **85.9 s** |
| same | `--unwind 8` | **> 280 s — timeout** |

> **Re-measured 2026-09-06 — the cliff is gone; see §15 M9 (self-verification
> re-measure).** The same 4-key probe, ESBMC 8.5.0:
>
> | `--unwind` | 2026-07-27 (8.4.0, Linux x86_64) | 2026-09-06 (8.5.0, macOS arm64) |
> |---|---|---|
> | 5 | 85.9 s | **54.9 s**, `SUCCESSFUL` |
> | 8 | > 280 s — timeout | **97.4 s**, `SUCCESSFUL` |
> | 12 | — | **181 s** |
> | 16 | — | **305 s** |
>
> Cost is now roughly linear in the bound rather than falling off a cliff
> between 5 and 8. **Machine and architecture differ from the original row, so
> this is not a clean A/B and must be re-run on Linux before the figures are
> cited elsewhere** — but "times out at `--unwind 8`" is no longer true on any
> host. The conclusion below is *unchanged in direction*: driving the real
> `irep_idt` with `string_pool::get`'s body in scope still times out at 500 s
> (§15 M9 (self-verification re-measure)), so whole-TU verification of
> `src/goto-symex` remains out of reach. What moved is the size of the
> harness Tier B′ can afford, not the verdict on whole-TU work.

**Conclusion, stated plainly: even with G1–G8 closed, whole-translation-unit
verification of `src/goto-symex` will not be tractable.** The `immer` HAMT alone
is far beyond the measured envelope. What the operational-model work actually
buys is narrower and still worthwhile:

- **Tier B′** — reduced harnesses that `#include` the *real* header and drive
  the *real* class at small bounds, removing transcription drift for the
  smallest components. Realistic candidates: `renaming::level1t` / `level2t`
  operations. Not realistic: anything whose control flow runs through the immer
  HAMT or `irep2`'s dispatch layer.
- Independent value to ESBMC's users (G2, G6, G7 are plain defects).

Tier A transcription therefore remains the workhorse, and the drift guard
(§9.1, D7) remains mandatory. **No milestone in §10 is blocked on §13.6.**

### 13.4 Verification capabilities: genuinely missing vs already present

| ID | Capability | Status | Impact on this plan |
|---|---|---|---|
| **E1** | **Container reference / iterator invalidation semantics.** R3 and H-A9 need "a reference into an `unordered_map` is invalidated by a rehash". `src/cpp/library/unordered_map` (562 lines) contains **zero** mentions of rehash or invalidation. | **Missing** | The property is unstatable on the real class; Tier A must model invalidation by hand (a generation counter in the `map_t` stub, §6.2). Proposed model: per-container generation counter bumped by every mutator; dereference of a reference captured at an older generation is a deref failure. |
| **E2** | **Relational (2-safety) verification.** H-A4 (sliced vs unsliced equisatisfiability), H-B2 (determinism) and every Tier-C parity oracle are two-run properties. No equivalence / product-program mode exists (`src/esbmc/options.cpp` has no such option). | **Missing** | Worked around by self-composition inside a single Tier-A harness and by scripted verdict comparison in Tier C. A native mode would promote H-C1/H-C2 from *sweep* to *proof*. Stretch goal, valuable well beyond this plan. |
| **E3** | **Quantifiers** — `__ESBMC_forall`, `__ESBMC_exists` | **Present** (`src/clang-c-frontend/clang_c_language.cpp:612-613`) | I10 ("no duplicate SSA name in the equation") is expressible today. **Do not re-request.** |
| **E4** | **Function contracts** — `__ESBMC_requires`, `__ESBMC_ensures`, `__ESBMC_old` | **Present** (`clang_c_language.cpp:659-663`; `regression/function_contract`) | The §4.2 invariants can be written as contracts directly; the Phase-2 contract regressions required by the `esbmc-verifier` agent's Mode C have first-class support. |
| **E5** | **k-induction with convergence** | **Present** (`--k-induction`) | Required by §6.1 rule 4 and the acceptance criteria (§11.3). |

E3–E5 are recorded explicitly so that no work item re-requests a feature ESBMC
already has.

### 13.5 The shim bridge — and its hazard

Until G1–G8 land, `-Wc,-include,<shim>.h` can stage the missing declarations for
an individual harness. This is how §13.2 was measured, and it is a legitimate
bring-up tool.

**It is also a soundness hazard, and is governed accordingly.** A shim that
defines `is_standard_layout<T>::value = true` unconditionally forces every
branch on that trait to take one arm — precisely the over-constraining /
defect-masking failure mode of §9.1. Rules:

1. A shim may only supply facilities the harness under test **does not branch
   on**. If the code selects behaviour by the trait, the shim is invalid.
2. Every shimmed name is recorded in the §7.3 undischarged-assumption register.
3. **A shimmed harness may never be cited as a P0 proof** — it is bring-up
   evidence only, until the corresponding G-item lands.

### 13.6 Work items

| WI | Work | Effort | Milestone | Unblocks |
|---|---|---|---|---|
| ~~**WI-1**~~ | ~~`<shared_mutex>` operational model (G2)~~ | — | M0 | **Done** — closed in-tree; re-measured §15 M9 (G-remeasure) |
| ~~**WI-2**~~ | ~~`<type_traits>` completion (G1) + `<compare>` `strong_ordering` (G6) + `std::unreachable` (G7)~~ | — | M0–M1 | **Done** — G1 and G7 by #6631, G6 in-tree |
| ~~**WI-3**~~ | ~~`std::initializer_list` (G3), `iterator_traits::difference_type` (G4), `this_thread::yield` (G5), `aligned_storage[_t]`~~ | — | M1 | **Done** — `renaming.h` parses clean as of 2026-09-06 |
| **WI-4** | **Tier B′ pilot**: a reduced harness that `#include`s `renaming.h` and drives the real `level1t`. **Gate:** must parse *and* verify in < 60 s. If it does not, record the negative result in §13.3 and keep Tier A — do not force it. **Half met as of 2026-09-06:** it parses with zero errors; it does not convert, blocked on **G12**, not on G9 (closed) and not on a missing header. A weaker Tier B′ already runs today — `util/irep/irep.h` converts and drives the real `irep_idt` in 10 s. | ~1 wk | M4 | Removes transcription drift for C1 |
| **WI-5** | E1 container reference/iterator invalidation modelling | ~2–3 wk | M6 | Stating R3/H-A9 on the real class; benefits all STL verification |
| **WI-6** | E2 native 2-safety / equivalence mode | unscoped | post-M7 | Promotes H-C1/H-C2 from sweep to proof |

**Critical path:** ~~WI-1 → WI-2 → WI-3~~ — retired; all three are done
(§15 M9 (G-remeasure)). ~~What stands between here and WI-4 is **G9**~~ —
also retired: G9 closed on 2026-08-17 and parsing closed entirely on
2026-09-06. ~~What stands between here and WI-4 is **G12**, a frontend
conversion abort rather than an operational-model gap.~~ G12 is fixed too
(#7702, #7801, #7938); what stands there now is symex cost in immer's HAMT
(§15 M9, WI-4 re-measured 2026-09-25). WI-4 is a gated
experiment with an explicit accept-the-negative-result branch. WI-5/WI-6 are
stretch goals; neither is a precondition for any property claimed in §8.

Each WI ships with the repo-mandated two regression tests (one passing, one
failing) under the appropriate `regression/esbmc-cpp*` suite, and is filed as a
separate issue labelled `clang-cpp-frontend` so the work is reviewable
independently of this plan.

---
## 14. Undischargeable today — and why

Stated plainly, to avoid over-claiming:

1. **Real goto-symex translation units.** Two independent obstacles, and only
   the first is being removed. *(a) Parsing* — **re-measured 2026-08-05/06 and
   now down to one cause.** G1–G7 are closed (§15 M9 (G-remeasure)), so the
   operational model is no longer the obstacle; what remains is **G9**, `irept`'s
   `std::map<irep_idt, irept> named_subt` naming an incomplete `mapped_type`.
   Measured on the real target rather than projected: `--parse-tree-only` over
   `src/goto-symex/execution_state.cpp` emits exactly one distinct error,
   `field has incomplete type 'mapped_type' (aka 'irept')`. A backlog of eight
   has become a single decision (§13.2). **Re-measured 2026-08-17: G9 is closed,
   and closing it exposed G10 and G11 behind it (§15 M9 (G9)).** `irept`,
   `immer` and `src/irep2` all parse; what a goto-symex header still stops at is
   boost — `std::basic_string_view` and `std::basic_streambuf` absent as
   templates, and `swprintf`/`vswprintf` undeclared. Still the operational
   model, still not ESBMC's own headers, and one item shorter than it looks:
   the wide-`printf` pair needs models, not declarations.
   **Re-measured 2026-09-06: parsing is closed — `renaming.h` emits zero
   errors, and `execution_state.cpp` is down to seven library-model errors
   (`<regex>`, `u16string`/`u32string`, `basic_string::rbegin`, the `istream`
   manipulator overload, ambiguous `abs`), none of them in ESBMC's own
   headers.** What blocks (a) now is *conversion*, not parsing: **G12**, an
   `InitListExpr` shape inside `irep2_type.h` that trips
   `assert(init_stmt.getNumInits() == 1)` in `clang_c_convert.cpp:2875`, and
   **G13**, the unhandled `__atomic_test_and_set` / `__atomic_clear`
   `AtomicExpr` kinds (§13.2).
   *(b) Tractability* — the measurements
   in §13.3 (a 4-key `unordered_map` loop takes 86 s at `--unwind 5` and times
   out at `--unwind 8`) put whole-TU verification out of reach **even after (a)
   is fixed**. **Re-measured 2026-09-06: those two figures are 54.9 s and
   97.4 s, and the wall is now at `--unwind 16` (305 s) rather than 8 — but
   (b) still stands**, because driving the real `irep_idt` with
   `string_pool::get`'s body in scope times out at 500 s. ESBMC's C++ frontend
   is also single-TU: passing two `.cpp` files processes only the last, so a
   harness must `#include` the implementation it needs. Tier A is therefore
   *transcription*, and its fidelity rests on the
   drift guard (§11.1), not on the compiler. **This remains the single largest
   soundness caveat of the whole plan and must be stated in every report** —
   closing §13.6 narrows it (Tier B′, §13.3) but does not eliminate it.
2. **The pointer analysis / value-set fixpoint** (`src/pointer-analysis`).
   goto-symex *consumes* `value_sett`; its correctness (that the points-to set is
   a genuine over-approximation) is a separate obligation. H-B6 checks only that
   goto-symex's *merge* of value sets is monotone.
3. **The SMT backends** (`src/solvers`) and the solvers themselves. Modelled as
   a sound oracle; a wrong `tvt` from `ask_solver_question` is out of scope.
4. **irep2 internals** — refcounting, CRC, ordering, guard set-algebra.
   Delegated to `docs/irep2-verification-plan.md`; §7.3 records the one
   load-bearing cross-document dependency (H-A2 on irep2 H-A9/H-B4).
5. **Symmetry reduction** (`symex_symmetry.cpp`). Its soundness is an algebraic
   argument about thread-symmetric formulas; no faithful reduced model was
   identified. Covered only end-to-end by H-C4-style parity.
6. **Data-race freedom of ESBMC's own parallelism.** `--parallel-solving` solves
   an already-built equation; the plan *assumes* symex itself is single-threaded
   (the assumption `level1_map.h` and `guard_seq.h` explicitly rely on). TSan
   (existing CI) is the tripwire; **if symex is ever parallelised, this plan and
   the irep2 plan must both be re-audited.**
7. **Absolute (unbounded) correctness of the engine.** Every Tier-A result is a
   proof at a bound, or a k-induction proof with convergence. Where convergence
   is not achieved, the result is reported as *bounded*, never as *proved*.
8. **Mode C (dead-code) proofs on ESBMC's own C++ sources.** The
   `esbmc-verifier` agent (`docs/agents/subagents/esbmc-verifier.md`) requires
   a C-Live proof for any patch to `src/**` that adds a
   branch, discharged by instrumenting the branch with `__ESBMC_unreachable()`
   and verifying the file. That is a corollary of item 1 and inherits its
   blocker: the file cannot be parsed, so the instrumentation cannot be
   verified. Confirmed on the R29 fix — the patched
   `src/goto-symex/execution_state.cpp` stops at G9 alone. **Re-measured
   2026-09-06: still blocked, but no longer for that reason.** G9 is closed and
   `renaming.h` parses clean; what stops a goto-symex file now is the
   conversion abort G12. The obligation is unchanged, its cause is not — a
   report citing G9 for Mode C is quoting a closed item. **What stands in for
   it**, and what a report must say instead of claiming Mode C: an *empirical*
   reachability witness — an input that demonstrably drives the new branch and
   changes an observable. For R29's `dereference2t` arm that is three regression
   tests whose verdict flips (§15 M9 (R29 fix)). This is weaker than C-Live:
   it shows the branch is reachable on the inputs tried, not that it is
   reachable in general, and it offers nothing for **C-Dead**, where the
   obligation is to show a *removed* branch was unreachable — a negative no
   finite set of inputs can establish. C-Dead on `src/**` therefore rests
   entirely on the implicit discharge route (a cited issue or failing test
   proving the branch was live).

---

## 15. Verdict log (D11)

Append-only. One row per discharged (or attempted) harness run, with the exact
artefact it was run against. A row here is the *only* place this document claims
a result; §7's harness descriptions remain proposals until they appear below.

**Environment.** ESBMC 8.4.0, tree at `ecf26b5312`, `RelWithDebInfo` (`-DNDEBUG`
present — see R1), Bitwuzla 0.9.0, Z3 4.13.3, Linux x86_64.

### M0 — 2026-07-27

| Artefact | Invocation | Verdict | Acceptance (§11.3) |
|---|---|---|---|
| `regression/esbmc/symex_ssa_00` | `--overflow-check --unsigned-overflow-check --memory-leak-check` | `VERIFICATION SUCCESSFUL` | 1 ✓ · 2 ✓ (45 of 163 VCCs remain) · 3 ✓ · 4 ✓ · 5 ✓ · 6 ✓ (Bitwuzla and Z3 agree) · 7 ✓ |
| `regression/esbmc/symex_ssa_00_fail` | same + `-DSYMEX_HARNESS_PERTURB` | `VERIFICATION FAILED` at the `I1: L2 index advances by exactly one` claim | anti-vacuity twin for the row above |
| `regression/esbmc/symex_ssa_00_probe` | same + `-DSYMEX_HARNESS_PROBE` | `VERIFICATION FAILED` at `reachability probe` | the harness body is reached |

**Scope of the claim.** `symex_ssa_00` is the M0 *template*, not H-A1. It proves
I1 for the counter algebra alone, over a 4-key map and a 4-assignment sequence,
with the map modelled as a direct-indexed array. It does **not** yet model the
`name_record` key, the `rename`-beneath-our-feet reference hazard (I2/R3), or
node ids. H-A1 (M1) subsumes it.

**Infrastructure delivered.**

- `unit/goto-symex` builds and runs again (`intrinsic-utils-test`, 4 assertions).
  The link failure was cvc5's exported target naming `cadical`/`picpoly`/
  `picpolyxx` as bare `-l` flags with no search path: `src/esbmc/CMakeLists.txt`
  carried a private `target_link_directories` workaround, so `esbmc` linked and
  every other consumer of `solvers` did not. Moved onto `solvercvc5` as a
  `PUBLIC` link directory, which fixes all consumers at once.
- `scripts/verification/symex/drift_check.py` + a `pull_request.yml` gate.
  Verified end-to-end: inserting one comment into `level2t::make_assignment`
  turns the check red.

**Carried into M1.** WI-1 (`<shared_mutex>`), WI-2 (`<type_traits>` completion)
and D12 (issues G1–G8) were scheduled for M0 and are not started.

### M1 — 2026-07-27

**Result: I1, I10 and P11 discharged against the real engine.** Not by a
transcription — by running the real `goto_symext` and validating the
`symex_target_equationt` it produced.

| Artefact | What it drives | Result |
|---|---|---|
| `unit/goto-symex/ssa_wellformed.test.cpp` (H-B1) | real `goto_factory` → real `reachability_treet` → real `goto_symext`, over straight-line, branching, nested-branch, unwound-loop, and call/recursion programs | 6 cases, 37 assertions, **pass**, 1.6 s |

Properties checked on every produced equation:

- **I1 / P8** — per `(base_name, l1_num, thread_num)`, the L2 index of each
  definition strictly increases in equation order.
- **I10 / P11** — no two assignment steps define the same SSA name. This is the
  invariant `check_for_duplicate_assigns` exists for and never enforces (R5);
  the validator is the enforcing version R5 asks for.
- **P11** — no step reads an SSA name before the step defining it. A name never
  defined in the equation is a free symbol and is correctly not a violation.

Anti-vacuity: the last case takes an equation the engine produced, appends a
copy of one of its own assignment steps, and requires the validator to report
exactly one duplicate definition and one non-monotonic index. Without it the
five passing cases would be indistinguishable from a validator that checks
nothing.

**One harness-side defect found and fixed, no engine defect.** The first run
reported use-before-def on every first definition. Cause: for an assignment
step, `symex_target_equationt::assignment` sets
`SSA_step.cond = equality2tc(lhs, rhs)`, so reading `cond` on an assignment
reports the definition as a use of itself. The reads of an assignment are in
its `rhs`; `cond` is for assume/assert steps. Recorded because it is the exact
failure mode a Tier-A transcription would have hidden — a stub has no `cond`
field to get wrong.

**Rejected: H-A1 as a Tier-A harness.** Built as specified in §7.1 — the full
`name_record` key `(base_name, lev, l1_num, t_num)`, `hash` modelled as an
arbitrary function of those fields so collisions stay possible, and a
linear-probed map, at 3 assignments over a 16-key space. Measured:

| Harness | VCCs | Wall | Verdict |
|---|---|---|---|
| `symex_ssa_00` (M0 template, array-indexed key) | 163 | 4 s | `SUCCESSFUL` |
| H-A1 Tier-A (real `name_record` key, hash-probed map) | 4371 | **> 200 s** | none |
| H-A1 `_fail` twin | 4368 | 108 s | `FAILED` |

Rejected under §11.3 criterion 1 (no verdict) and the §11.2 budget (< 30 s per
harness; the regression harness cap is a hard 120 s). Not committed. The green
harness never returned, so it proves nothing — while the `_fail` twin returning
`FAILED` in half the time is the shape you would expect: finding one violating
trace is easy, proving none exists is not.

The general lesson is written up as §6.4: raising a Tier-A stub's fidelity
toward the real data structure raises its cost superlinearly, so the tier that
verifies the shipped C++ is also the tier that scales. §6.4 reorders the
remaining harness work accordingly.

### M1 (cont.) — R3 verdict

**Result: I1 and I2 discharged on the real `renaming::level2t`; R3
re-characterised from memory safety to soundness.**

| Artefact | What it drives | Result |
|---|---|---|
| `unit/goto-symex/renaming.test.cpp` | the `renaming::level2t` owned by a real `execution_statet`, its real `current_names`, and the real `make_assignment` → `rename` → `coveredinbees` chain | 4 cases, 28 assertions, **pass** |

Only the input symbols are constructed; the class under test is the shipped one.

- **I1** — five successive `make_assignment` calls on one key publish 1…5, and
  `current_names.at(key).count` equals each published index.
- **I2** — a first assignment to a fresh key grows `current_names` by exactly
  one entry, and later assignments to it by none. A callee that recomputed a
  *different* key would default-insert a second entry through the nested
  `current_names[...]`, so this is I2's direct observable.
- **non-aliasing** — keys differing in exactly one of `l1_num`, `t_num` or
  `lev` keep independent counters.
- **R3's memory-safety claim** — a `valuet *` taken into `current_names` is held
  across 256 further insertions that provably rehash the table
  (`bucket_count()` grows), then dereferenced.

**R3 as written was wrong about the failure mode.** It hypothesised
"insert ⇒ possible rehash ⇒ dangling `entry`, then `entry.count = …` is a
use-after-free". `current_names` is a `std::unordered_map`, and
[unord.req.general]/9 says rehashing "invalidates iterators, changes ordering
between elements, and changes which buckets elements appear in, **but does not
invalidate pointers or references to elements**"; only erasing an element
invalidates references to it, and `coveredinbees` never erases. The test above
confirms this empirically for the real container. There is no use-after-free
here and no restructure to do.

What survives is a **soundness** hazard, and it is the one worth asserting: if
the key recomputed inside `coveredinbees` ever differed from the caller's, the
callee would bump a *different* entry, `make_assignment` would then publish the
caller's stale `entry.count`, and two distinct program values would share an SSA
name — an I1/I10 violation with no diagnostic. Today the key is stable only
because `make_assignment` sets `symbol.rlevel` *after* the `rename` call.
Nothing enforces that ordering. §9.2's R3 row is updated; the action moves from
"restructure to avoid the held reference" to "promote I2 to `SYMEX_INVARIANT`"
alongside R1 in M3.

**A note on the Tier-A form of H-A9.** §7.1 specifies its stub as "the `map_t`
stub with an explicit rehash-on-insert that invalidates outstanding references
(modelled as a generation counter)". That stub models a container `std::
unordered_map` is not: it would have "proved" a hazard the standard rules out,
and its `_fail` twin would have passed the §11.3 gate while demonstrating
nothing real. A second, sharper instance of §6.4 — a stub encodes the author's
belief about the real type, and that belief is exactly what needed checking.

### M1 (cont.) — R7 verdict, M1 closed

**Result: I16 discharged by construction plus a Tier-B frame-balance pin; R7
survives as a latent hazard with a corrected severity basis.**

| Artefact | What it drives | Result |
|---|---|---|
| `unit/goto-symex/frame_lifecycle.test.cpp` | real symex over nested calls, recursion, calls through a function pointer, and calls inside an unwound loop | 5 cases, 17 assertions, **pass** |

**The precondition holds, by construction, at the only call site.**
`previous_frame()` has exactly one caller —
`goto_symext::symex_function_call_code` (`symex_function.cpp`) — and it reads:

```cpp
assert(!cur_state->call_stack.empty());
goto_symex_statet::framet &frame = cur_state->new_frame(...);
frame.level1 = cur_state->previous_frame().level1;
```

`new_frame` pushes unconditionally on the line before, so `size() >= 2` at the
call. The engine starts at depth 1 (`goto_symex_statet::initialize` →
`new_frame`), which the first test pins.

**The severity basis in R7 was understated.** `call_stackt` is
`std::vector<framet>`, so `*(--(--call_stack.end()))` at size 1 evaluates
`--begin()` — forming a pointer before the start of the array, which is
undefined by [expr.add]/4 regardless of whether it is dereferenced. The
"returns a reference a subsequent `pop_frame` invalidates" clause does **not**
apply: `pop_back` invalidates only the reference to the erased last element,
and `previous_frame` returns the second-to-last.

**What the tests pin.** The engine's residual call-stack depth after symex is a
constant of the entry sequence (`__ESBMC_main`'s frame plus `main`'s, whose
`END_FUNCTION` is the last instruction) and **not** a function of call nesting.
The discriminating case runs the same recursive program at depth 1 and depth 3
and requires equal residual depth: if `pop_frame` did not match `new_frame`, the
deeper program would end with more frames standing, and the size-1 precondition
would stop being a structural property. Recursion is additionally required to
produce more than one L1 activation of the callee's local — which is what
`previous_frame().level1` exists to seed.

**A held-`framet&` audit, since `call_stack` is a vector.** `emplace_back` can
reallocate and invalidate every outstanding reference into it, so every
`framet &` in `src/goto-symex` was checked against the one push site
(`symex_function_call_code`). Six sites hold one: `symex_function.cpp:599, 908,
955, 1008`, `symex_other.cpp:79`, `symex_goto.cpp:328`. None is used after a
call that can push a frame. The closest is `run_next_function_ptr_target`, where
`cur_frame` is live across `symex_function_call_code(state_call)` but has no use
after it. **No live defect; the pattern is fragile rather than broken**, and is
the kind of thing a `SYMEX_INVARIANT` on frame identity would pin in M3.

**Action for R7 unchanged in substance, sharpened in wording:** the fix belongs
with R1/M3 — a release-checked precondition. It is deliberately not applied here
so that `SYMEX_INVARIANT` lands once, in one place, with its cost measured.

**M1 is closed.** Its three harnesses are discharged at Tier B — H-A1's property
by `ssa_wellformed.test.cpp`, H-A9/R3 by `renaming.test.cpp`, H-A7/R7 by
`frame_lifecycle.test.cpp` — with the Tier-A forms of H-A1 and H-A9 rejected on
tractability and on modelling fidelity respectively (§6.4). Still open from M0:
WI-1, WI-2, D12. Next is **M2** (H-A2 merge-guard soundness, H-A3 merge-queue
conservation, H-A5), which §6.4 requires be scoped Tier-B-first: `phi_function`
and `merge_state_guards` are observable in the produced equation through phi
assignment counts and step guards.
### M2 (partial) — 2026-07-27

**Result: I8 and I6 pinned against the real engine; R2's failure mode confirmed
as unobserved on every shape tried.**

| Artefact | What it drives | Result |
|---|---|---|
| `unit/goto-symex/merge.test.cpp` (H-A2 + H-A3) | real symex over two-armed, one-armed, nested, in-callee, early-return and in-loop branches | 7 cases, 31 assertions, **pass** |

§4.3 ranks the merge machinery P0 — a lost path is a missed bug with no
diagnostic — and both of its unenforced invariants turned out to be visible in
the produced equation, so neither needed a transcription (§6.4).

- **I8, emission** — a two-armed branch over nondet values produces exactly one
  `ite` definition for the merged variable; a variable untouched in both arms
  produces none; nested branches produce one per join; a branch in a 3×-unwound
  loop produces at least one per iteration.
- **I8, freshness** — the phi's L2 index is strictly greater than every index
  previously defined for that key. A phi that reused one of its own inputs would
  alias two distinct values under one SSA name, which is the I1/I10 violation
  R3's stale-count scenario also produces.
- **I8, one-armed merge** — for `if (c) x = …;` with no `else`, the emitted ite's
  arms are distinct. This is the lost-behaviour direction: if the *pre-branch*
  value were not one of the arms, the not-taken path would simply vanish from
  the formula.
- **I6 / R2** — after symex, every live frame's `merge_state_map` is empty. The
  cases are chosen for where a snapshot could be orphaned: a branch inside a
  callee (so the join and the `pop_frame` belong to the same frame), an early
  `return` that jumps past a join, and a branch inside an unwound loop.

Non-vacuity: the pending-merge count `REQUIRE`s a non-empty call stack before
summing, so a zero cannot come from having examined nothing. Arm values are
`nondet_int()` throughout — with constant arms, `simplify` folds the ite and the
phi disappears, which would have made every emission assertion vacuous.

**R2 is not retired by this.** These tests show the invariant holding on the
shapes tried; R2 is that *nothing enforces it in the shipped binary*, since
`pop_frame`'s `assert(merge_state_map.size() == 0)` is a no-op under NDEBUG.
That remains true and remains M3's `SYMEX_INVARIANT` work. What the tests add is
a durable regression: if a future change starts orphaning snapshots on any of
these six shapes, this fails rather than silently dropping paths.

**Still open in M2.** H-A5 (unwind bounding, `get_unwind` /
`loop_bound_exceeded`). Also still open from M0: WI-1, WI-2, D12.

### M2 (cont.) — 2026-07-28, M2 closed

**Result: H-A5 discharged at Tier B — and it found a live bug (R13).**

| Artefact | What it drives | Result |
|---|---|---|
| `unit/goto-symex/unwind.test.cpp` (H-A5) | real symex under `--unwind`, `--unwindsetname`, `--unwindset`, `--no-unwinding-assertions`, `--partial-loops` | 8 cases, 39 assertions, **pass** |

Both targets are observable from outside the engine, so §6.4 puts them at Tier B:
`get_unwind`'s decision is the *number of loop-body assignments* in the equation,
and `loop_bound_exceeded`'s three arms are which step it appends. No case makes a
reachability claim, so R12 and §11.3 are respected by construction.

- **A5.1, precedence** — the three bounds are given distinct values (global 5,
  function-specific 3, loop-specific 2) so that a precedence swap lands on a
  different iteration count rather than an equal one. The loop id passed to
  `--unwindset` is read out of the built GOTO program, not assumed.
- **A5.2, `0` means unbounded** — a loop-specific `0` exempts one loop from a
  global `--unwind 2`, and the loop then runs to its natural exhaustion. Its
  non-vacuity twin drops only the exemption and gets truncation back.
- **A5.3, exactly one arm** — `--no-unwinding-assertions` must trade the claim
  for an assumption *together*: the unwinding-assertion count goes 1 → 0 while
  the assume count goes n → n+1, at an unchanged iteration count.
  `--partial-loops` moves neither.
- **A5.4, guard strengthening** — with a condition still true at the bound, the
  `¬cond` that `loop_bound_exceeded` adds is `false`, so the code after the loop
  becomes unreachable and is not emitted. Under `--partial-loops` — the one arm
  that skips the `guard.add` — the same post-loop assignment *is* emitted. That
  difference is the guard strengthening, observed rather than modelled.

**R13, found by writing A5.1.** The function-specific arm of `get_unwind`'s
precedence chain was dead: `unwind_func_set` was keyed by
`user_name_to_usr(name)`, which appends clang's C++ USR `#` terminator, and
`loop_id_to_func_index` by the goto function-map id, which for a C function has
none. Every `--unwindsetname` lookup missed and the global `--unwind` silently
won. The five existing `unwindsetname` regression tests all passed vacuously:
none set a global `--unwind`, so all of them verify identically whether the
option works or is ignored. Both sides now key on the name `--show-loops`
prints, and the `name:index:bound` split scans from the right so a USR name's
own `c:` prefix no longer splits the field.

This is the plan's premise landing for the first time on a shipped-binary
defect: the harness was written to state A5.1, not to hunt for a bug, and the
bug fell out of stating it.

**M2 is closed.** H-A2/H-A3 (§15 M2) and H-A5 are discharged at Tier B, all
three without a transcription. Still open from M0: WI-1, WI-2, D12. Next is
**M3** (R1: `SYMEX_INVARIANT`), which R2 and R7 both wait on.

### M3 — 2026-07-28, M3 closed

**Result: R1 discharged. goto-symex's load-bearing invariants are now checked in
the shipped binary, at no measurable cost.**

| Artefact | What it drives | Result |
|---|---|---|
| `src/goto-symex/symex_invariant.{h,cpp}` | `SYMEX_INVARIANT(cond, reason)`: located diagnostic + `abort()` | 7 call sites |
| `unit/goto-symex/invariant.test.cpp` | each promoted invariant violated on the real engine state | 5 cases, 33 assertions, **pass** |

M1 and M2 proved things about invariants the shipped binary did not check — R1
is what makes those proofs mean anything at runtime. Promoted:

| Invariant | Site | Was |
|---|---|---|
| I1 (L2) | `coveredinbees`, counter monotonicity + the L1-key precondition | `assert`, the precondition additionally behind `#ifndef NDEBUG` |
| I1 (L1) | `level1t::rename`, activation-index monotonicity | `assert` on a `[[maybe_unused]]` read |
| I2 | `make_assignment`, the key held across the virtual `rename` | **unchecked** |
| I6 / R2 | `pop_frame`, no unmerged snapshots | `assert` |
| R7 | `previous_frame`, a caller frame exists | **unchecked**, and the body formed `begin() - 1` |
| — | `top()` ×2, non-empty call stack | `assert` |

**I2 had no check at all.** R3 (§15 M1) established that the hazard is not a
dangling reference but a *stale count*: if the callee re-keyed, `make_assignment`
would publish this entry's old index and two program values would share an SSA
name. The cheapest witness that the key held is the count itself — the caller
now records `expected_count` before the call and requires the entry to carry it
after, an integer compare that catches exactly the failure R3 describes.

**R7's UB is gone, not just diagnosed.** `previous_frame` now indexes
`call_stack[size() - 2]` behind a size precondition, so the size-1 case is a
located abort rather than a pointer formed before the start of a vector
([expr.add]/4).

**Evidence the promotion is real.** A death test that merely observes `SIGABRT`
cannot distinguish a live `SYMEX_INVARIANT` from a libc `assert` in a build that
forgot `-DNDEBUG`. Each case therefore captures the child's stderr and requires
*our* wording, so the test proves release-mode enforcement rather than assuming
it. A fifth case runs a well-formed symex and requires that none of the seven
fires — without it, an invariant that aborted unconditionally would pass all
four death tests.

**Cost: below measurement resolution.** Benchmark: 8 000 calls and ~40 k L2
assignments (400 × 20 nested calls, `--unwind 512 --show-vcc`), which excludes
solver time so the symex fraction — and hence the invariant fraction — is at its
maximum. Six interleaved A/B pairs on the same machine: baseline mean 12.55 s
(min 12.34), promoted mean 12.45 s (min 12.34). The promoted binary measures
*faster* on the mean, i.e. the difference is inside run-to-run noise (±2 %).
Well under §10's 2 % bar, and that bar is measured here against an upper bound.

**Not promoted.** The other ~111 `assert`s in `src/goto-symex` stay as they are:
§10 asks for the load-bearing ones, and the macro's contract (see its header) is
that a check costs a comparison or less. Anything walking a container or
rebuilding a key belongs behind `assert` or a debug flag.

**M3 is closed.** R1 is discharged, and R2, R7 and I2 — all three deferred here
from M1/M2 — are now enforced. Still open from M0: WI-1, WI-2, D12. Next is
**M4** (H-B1 the SSA validator first, then H-B4, H-B5, H-B2).

### M4 (partial) — 2026-07-28

**Result: R5 discharged — and the repaired detector immediately found an I10
violation on a real input (R14).**

| Artefact | What it drives | Result |
|---|---|---|
| `symex_target_equationt::check_for_duplicate_assigns` | I10 over the produced equation, opt-in via `--double-assign-check` | now returns a verdict; fails the run |
| `regression/esbmc/double_assign_check_clean` | the check on a well-formed equation | **CORE, passes** |
| `regression/esbmc/double_assign_check_local_array` | the equation that violates I10 | **KNOWNBUG** |

R5 recorded that the only in-tree checker for I10 "merely `log_status`es
duplicates and then reports Checked N insns. It never fails." That is now a
`bool`, each offender is an error rather than a status line, and the
`--double-assign-check` call site turns a false into a `SYMEX_INVARIANT` stop —
the M3 macro doing what it was introduced for. The body also reads `step.lhs`
rather than destructuring `to_equality2t(step.cond).side_1`, which assumed a
shape the step already exposes directly.

**A detector that cannot fail teaches you nothing about the corpus.** Sweeping
~900 `regression/esbmc` inputs with the check enabled — each with its own
`test.desc` flags, 10 s cap — produced exactly one violation: `github_286_3`,
recorded as R14. The remaining ~899 are the first evidence in this plan that
I10 holds broadly rather than merely on the shapes M1's `ssa_wellformed` tests
construct.

**R14 is pinned, not fixed.** `double_assign_check_local_array` is `KNOWNBUG`:
it states the verdict the input should produce and does not today. Diagnosing
which two steps emit the duplicate is H-B1 work and is deliberately not
attempted here — the value of this entry is that the violation is now visible
and cannot regress unnoticed.

### M4 (H-B1) — 2026-07-28
### M4 (closed) — 2026-07-28

**Result: H-B1 closed. The validator is shared, and the corpus sweep was made
to answer a question rather than only to collect verdicts.**

| Artefact | What it drives | Result |
|---|---|---|
| `unit/goto-symex/ssa_validator.h` | I1 / I10 / P11 over any equation | shared header, `symex_ssa::require_well_formed` |
| `merge.test.cpp`, `frame_lifecycle.test.cpp` | the same checks on the equations they already build | asserted in `engine::run()` |
| `ssa_wellformed.test.cpp` "the shipped I10 detector reports a duplicate" | `check_for_duplicate_assigns` itself | pins the positive path |

The last row matters because the detector was otherwise pinned only by
`double_assign_check_local_array`, which is KNOWNBUG — it passes when the
output fails to match *for any reason* — over an input R14 is slated to fix.
Duplicating a definition in an equation the real engine produced and requiring
`check_for_duplicate_assigns()` to return false keeps that coverage after R14
is closed.

§7.2 wanted H-B1 reusable as an assertion inside every other Tier-B test rather
than private to the test that introduced it. It now is: the checks moved to
`ssa_validator.h`, and the two other tests that drive the real engine call
`require_well_formed` from their `run()`, so every equation they build is an
additional I1/I10/P11 sample for free. Assertion counts: `merge` 31 → 59,
`frame_lifecycle` → 41, `ssa_wellformed` 37 → 42. `merge.test.cpp`'s private
copy of `is_ssa_symbol` is gone.

**The `is_symbol2t` guard was dead, and the sweep is what proved it.** The
repaired `check_for_duplicate_assigns` initially *skipped* an assignment step
whose lhs was not a symbol. Instrumenting that arm and re-running all **1547**
`regression/esbmc` inputs produced **zero** hits: no ASSIGNMENT step in the
corpus carries a non-symbol lhs — which is what `assignment()` documents
("lhs must be a symbol") and only partly checks (`assert(!is_nil_expr(lhs))`).
Per the Mode C C-Live obligation an unreachable new branch is dead
instrumentation and must be removed, so the arm is now a `SYMEX_INVARIANT`
stating the precondition. A *silent skip inside a validator* is R5's defect one
level down: it quietly narrows the check the function exists to perform.

Both checks ran in the same pass, so the same 1547 inputs re-confirm R14 as the
sole I10 violation in the corpus (`github_286_3`, 1 of 1547). The "~900" figure
in the M4 (partial) entry above counted only inputs that reached a verdict
inside the 10 s cap; 1547 is the number actually swept, and is the figure to
quote.

**Still open in M4.** H-B4, H-B5, H-B2. R14 remains pinned, not diagnosed.
Also still open from M0: WI-1, WI-2, D12.

*(This entry was originally headed "M4 (closed)". It was not — only H-B1 was.
The heading is corrected above; M4 closes when H-B4, H-B5 and H-B2 land.)*

### M4 (H-B4) — 2026-07-28

**Result: I3 and I4 discharged on the real `renaming::level2t`. No defect
found — and the mutation testing is the reason that statement is worth
anything.**

I4 was listed **unenforced** in §4.2 and C1 (renaming/SSA) is P0 in §4.3
("silent aliasing of distinct values"), so this is the highest-ranked component
in the plan whose round-trip property had no test at all. Five cases added to
`unit/goto-symex/renaming.test.cpp` (which already owned I1/I2/R3, so the
subject keeps one file): 4 → 9 cases, 28 → 520 assertions.

| Case | Property |
|---|---|
| `rename is idempotent on an L2 symbol` | I3, early-return path |
| `rename of an L1 symbol reaches a fixed point` | I3, through the real `current_names` lookup |
| `get_original_name inverts rename` | I4, for `level1` **and** `level1_global` |
| `stripping to L0 keeps name and type` | I4, fields zeroed / name and type preserved |
| `every equation definition strips cleanly to L0` | I4 + level monotonicity over a real equation |

**Two of these were vacuous when first written, and only mutation testing said
so.** Deliberately breaking `get_original_name` (dropping the `level1_num`
reset) left the whole-equation sweep **green**, for two independent reasons:

1. The test program had no callee local with a non-zero L1 activation, so
   `level1_num == 0` held for every definition regardless of the bug. Fixed by
   giving the program repeated and recursive calls, plus an explicit
   `REQUIRE(with_activation > 0)` so the weaker vacuity cannot return.
2. The sweep asserted `rlevel`, `thename`, `type` and idempotence but never
   asserted the *zeroed fields* — the very thing the mutation changed.

Both are now fixed and the mutation is caught by both cases (39 failing
assertions). A second mutation — removing `level2t::rename`'s early return for
already-L2 symbols — is caught by both I3 cases.

**Generalising: a Tier-B sweep over "every step in a real equation" feels
strong and is easy to make vacuous.** Its coverage is the product of what the
loop asserts and what shapes the input program actually produces, and neither
is visible from reading the test. The M2 note already recorded the input half
(constant phi arms get folded away); this is the assertion half. Recommend
every whole-equation sweep in this plan carry (a) a counter proving the shape
it targets was present, and (b) a recorded mutation that it catches.

**Still open in M4.** H-B5, H-B2. R14 remains pinned, not diagnosed. Also
still open from M0: WI-1, WI-2, D12.

### M4 (H-B5) — 2026-07-30

**Result: I8's counting law discharged on the real `phi_function`. No defect
found; §7.2's statement of the law was wrong and is corrected there.**

Five cases added to `unit/goto-symex/merge.test.cpp`, which already owned I8's
freshness direction (H-A2), so per the M4 (H-B4) precedent the subject keeps one
file — no `phi.test.cpp`, contrary to §10's artefact list. 7 → 12 cases,
59 → 97 assertions.

| Case | Property |
|---|---|
| `the phi set is exactly the variables an arm wrote` | set equality over `{both, then_only, else_only}` with `untouched` absent |
| `the same value in both arms still gets a phi` | the index-keyed filter, *not* value-keyed |
| `a straight-line program gets no phi at all` | no join ⇒ no phi |
| `a variable declared inside an arm gets no phi` | the `merge_variables.find(...) == end()` arm |
| `an unwound loop merges only what it writes` | untouched stays 0 across 4 unwindings and a callee |

The set-equality form is what makes this stronger than the per-variable cases
above it: over-generation and under-generation are caught by one assertion, and
a phi for a variable the test never named cannot slip through.

**§7.2's law did not match the code.** It required a phi for variables "written
*differently* in both" arms. `phi_function` compares
`merge_state.level2.current_number(variable)` against the current state's — an
L2 *index* comparison — so `if (c) same = v; else same = v;` still emits an
ite-shaped phi over two distinct SSA names that happen to hold equal values,
which `simplify` cannot see through. Benign (a redundant ite the solver
discharges), but a test written to the original wording would have asserted the
absence of a phi that is really there, and failed for the wrong reason.

**Two discarded discriminators, both of which produced green-but-wrong tests
before being caught.** Identifying a phi step is the whole difficulty here:

1. *rhs is an ite* — what the pre-existing `phis_for` helper used. A phi is
   ite-shaped only when neither incoming guard is false, so the first of an
   if/else's **two** joins yields a symbol-shaped phi that this misses. The
   helper is now defined in terms of the phi predicate and keeps the ite filter
   only where the test wants the two-live-values case.
2. *hidden + unguarded* — correct for phis, but symex's own bookkeeping
   (`__ESBMC_alloc`, `$tmp::return_value$_*`) is written the same way, so a
   straight-line program appeared to have eleven "phis". `original_rhs` looked
   like the fix and is nil on every step in this configuration, discriminating
   nothing. The predicate now also requires the `@F@<func>@<var>` program-
   variable shape, and the law is stated over program variables only.

An if/else lowers to two joins, so a variable written in the then-arm receives
two phis; the loop case shows 12 for one variable at `--unwind 4`. Those counts
are properties of GOTO lowering rather than of the merge, so the cases assert
the phi *set* and a `> 1` lower bound, never an exact per-variable count.

**Mutation testing.** Deleting the `continue` on the "not changed" index test
fails 6 cases (5 of the 6 are these new ones); deleting the "deleted in this
branch" `continue` fails exactly 1 — `a variable declared inside an arm gets no
phi`, the only coverage in the suite for that filter.

Artefact: ESBMC 8.4.0 at master `31aee3387a`; 589/589 `ctest -LE regression`
pass. Test-only change, no `src/` line touched, so no Mode C obligation arises.
The 5 `regression/esbmc-unix` failures in the sampled subset reproduce on the
unmodified tree (pre-existing, macOS).

**Still open in M4.** H-B2. R14 remains pinned, not diagnosed. Also still open
from M0: WI-1, WI-2, D12.

### M4 (H-B2) — 2026-07-30, M4 closed

**Result: P10 discharged in the form the code actually supports, and objective
7's wording refuted. Two process-global counters leak across runs — R15.**

New file `unit/goto-symex/determinism.test.cpp`, 6 cases, 26 assertions. It does
not reuse the `engine` the other Tier-B tests carry: comparing two runs means
holding two equations alive at once, and each equation's
`symex_target_equationt` holds its `namespacet` **by reference**, so each run
must own its whole context bundle for the equation's lifetime.

| Case | Property |
|---|---|
| `the comparators distinguish two programs` | control — both comparators separate two different programs |
| `two runs of a branching program agree` | strict step-for-step equality |
| `two runs of a loop with calls agree` | strict, across 4 unwindings and a callee |
| `two runs over addressed locals agree once object ids are normalised` | equality modulo R15, value-set path |
| `two runs of a heap program agree once object ids are normalised` | equality modulo R15, allocation path |
| `object numbering leaks across runs (R15)` | pins the leak, so it cannot widen unnoticed |

**Objective 7 asks for byte-identical equations and that is not achievable.**
The first written form of this harness compared crcs of
`(type, ignore, hidden, guard, lhs, rhs, cond)` and **failed on 2 of 4
programs** — every failing one involving a pointer or the heap, at the first
`malloc`. The cause was not the container-iteration-order hazard §7.2
anticipated: the symbol *names* differ between runs, `symex_dynamic::dynamic_1_
array` versus `dynamic_2_array`, because `execution_statet::dynamic_counter` and
`dereferencet::invalid_counter` are `static thread_local` and reset nowhere.
Recorded as R15 with the fix location (`setup_for_new_explore`, not the
`execution_statet` constructor — the reachability tree copies that per
interleaving, so resetting there would mint *colliding* names). Not fixed here:
the fix renames objects in counterexample output and needs a full-corpus
`test.desc` sweep, so it is pinned exactly as R14 was.

The property therefore splits: strict equality where the program creates no such
object, and equality after canonicalising `dynamic_<n>`/`symex::invalid_object
<n>` where it does. Canonicalisation works on the pretty-printed step rather
than a crc, because the numbering sits *inside* symbol names, which a structural
hash cannot reach without rewriting the expressions.

**What this harness can and cannot catch, stated because a determinism test
invites over-reading.** It catches only divergence *between two runs*. A
consistent reordering — iterating `current_names` backwards, say — reorders both
runs identically and is invisible here; that is correct behaviour for a
determinism oracle, not a gap in the cases, but it means P10 passing says nothing
about step order being *right*. It is also same-process only: cross-process
variation (ASLR changing an address-ordered iteration) is out of reach and
belongs to a Tier-C oracle.

**Mutation testing.** A process-global skip injected into `phi_function`'s filter
chain (`static int mut; if (++mut % 9 == 0) continue;`) — a faithful model of the
leak R15 documents — is caught by both strict-equality cases. The two
canonicalising cases do not catch it, which is the expected sensitivity ordering:
canonicalisation trades precision for tolerating R15.

Artefact: ESBMC 8.4.0 at master `31aee3387a`; 595/595 `ctest -LE regression`
pass. Test-only change plus one CMake line; no `src/` line touched, so no Mode C
obligation arises.

**M4 closed** — H-B1, H-B4, H-B5, H-B2 all discharged. WI-4 (the Tier-B′ pilot)
was **not** run and is carried to M5 with D14. R14 and R15 are pinned, not fixed.
Also still open from M0: WI-1, WI-2, D12.

**Cleanup owed (not done here).** Five Tier-B files now carry a near-identical
`engine` fixture, and `determinism.test.cpp` adds a sixth variant. Extracting
one shared fixture is blocked on a real semantic conflict, recorded so the next
attempt does not rediscover it: `invariant`, `renaming` and `frame_lifecycle`
read the live state *before* `run()` and so need `setup_for_new_explore()` in the
constructor, while `unwind` defers it precisely so its `with()` options are set
first. Reconciling those is a five-file refactor with no property gain, so it
should land on its own.

### M5 (H-C1) — 2026-07-30

**Result: slicer verdict-parity holds over the corpus — 1328 inputs agree, 0
diverge. The first whole-corpus parity report in this plan, and the first
artefact of D8.**

| | |
|---|---|
| Corpus | `regression/esbmc`, 1430 `CORE` of 1574 dirs |
| Relation | verdict(default flags) == verdict(default flags + `--no-slice`) |
| **agreed** | **1328** |
| **diverged** | **0** |
| inconclusive | 67 — no verdict in one or both legs |
| skipped | 35 — `test.desc` already names `--no-slice` |
| Cap | 15 s per leg, 12 concurrent; ESBMC 8.4.0 at master `31aee3387a` |

**The denominators matter more than the headline.** 1328/1430 is the coverage
this run actually achieved, not 1430. Of the 67 inconclusive, 66 produce **no
verdict in either leg on this build** — an uncaught `irep2_cast_error` on the
`memcpy`/bitfield inputs, and `_BitInt` widths this target rejects — so they are
CORE tests already failing locally, unrelated to slicing, and correctly excluded
from a parity comparison rather than counted as agreement. The 67th,
`github_1600`, is `A=FAILED, B=timeout`: it exceeds 15 s only with `--no-slice`,
which is the slicer working as the performance optimisation it also is. A Linux
CI build should convert most of the 66 into real comparisons, so the sweep should
be re-run there before this row is quoted as corpus-wide.

**Four planned scripts collapsed into one.** H-C1, H-C2, H-C3 and H-C5 are the
same relation over different flags, so `oracle_flag_parity.py` takes both
flag-sets as arguments instead of §11.1's four near-identical shell scripts
(§11.1 updated). It builds each argument list through
`regression/testing_tool.py`'s `TestCase` rather than re-parsing `test.desc` —
which also inherits the `--timeout`/`--memlimit` stripping and the
path-resolution rule. Two bugs found while getting that right, both of which
would have produced a *falsely clean* or *falsely alarming* sweep:

1. Running each pair in a scratch cwd (needed so the two legs cannot collide on
   output files) broke the repo-relative input paths `TestCase` generates, so
   **every** test returned "no verdict" — a run that reports 0 divergences
   because it never verified anything. Fixed by resolving the suite to an
   absolute path. The lesson is that "0 diverged" is only meaningful next to a
   non-trivial `agreed` count, which is why the summary prints both.
2. A test whose own flags already name the compared flag would compare a
   configuration against itself; 35 such tests exist and are reported as
   skipped, not silently folded into agreement.

Per the no-silent-caps rule, every skipped, inconclusive and diverging test is
printed by name, and the script exits non-zero only on a real divergence.

**Still open in M5.** H-A4 and H-B3. Per §6.4 and the M2 precedent, H-A4 should
not be built as a Tier-A transcription: its A4.1 obligation *is* H-B3, and A4.2
(no retained step reads a symbol defined only by an ignored step) and A4.3 are
observable on the real sliced equation, so both belong at Tier B. The scheduled
CI job of §11.2 is not yet wired, so D8 remains partial.

### M5 (H-C2) — 2026-07-30

**Result: 11 divergences, the fault in the `--no-simplify` leg in every one. One
is a false SUCCESSFUL (R17); the other ten are spurious or absent verdicts
(R16). The first real defects this plan's Tier C has produced.**

| | |
|---|---|
| Relation | verdict(default) == verdict(default + `--no-simplify`) |
| **agreed** | **1174** |
| **diverged** | **11** |
| inconclusive | 197 — 156 of them a timeout in the `--no-simplify` leg |
| skipped | 48 |

**Triage came almost free, and it is what makes the result actionable.** Each
divergence was checked against the verdict its own `test.desc` expects, and in
all 11 the *default* leg matches it. `--no-simplify` is therefore the faulty
configuration in every case, and no default-configuration soundness bug is
implied. Ten are R16 (nine spurious counterexamples, one UNKNOWN under
`--k-induction`); one is R17.

**R17 is the one that matters**, and no single flag exhibits it:

| Configuration | Verdict on `void *b = malloc(-4); assert(0);` |
|---|---|
| default | FAILED ✓ |
| `--no-slice` | FAILED ✓ |
| `--no-simplify` | FAILED ✓ |
| `--no-simplify --no-slice` | **SUCCESSFUL ✗** |

A reachable `assert(0)` is missed: one VCC is generated and the solver returns
UNSAT, so the path became vacuously infeasible. Minimised from
`github_1631_compact` by dropping `--force-malloc-success` and the second
allocation.

**Root-caused and fixed on 2026-08-02, and the flag-pair framing above is a
symptom rather than the defect.** Three corrections to what M5 recorded. First,
the trigger is not the negative sign: `malloc(0xFFFFFFFFFFFFFFFCUL)` — a
positive literal — reproduces it, and under `--no-slice` *alone*. What M5 read
as a composition defect was `--no-simplify` disabling the pre-existing
negative-size guard (`do_simplify` is a no-op under that flag, so the guard
never saw a constant) while `--no-slice` kept the otherwise-dead allocation in
the equation. Second, the boundary is exact, and it is a layout limit rather
than a magnitude one: `1UL<<63` is fine, every size `>= 2^64 - 16` is vacuous.
`smt_memspace.cpp` (`init_pointer_obj`) lays each object out as
`[start, start + size]`, asserting `end == start + size` *and* `end >= start`,
while `start` is constrained past the NULL object at address 0 and aligned to
`max_alignment()` (16). For `size >= 2^64 - 16` that set has no model, so the
*whole formula* is UNSAT and every assertion in the program is discharged
vacuously. Those constraints are asserted unconditionally, so the nondet
malloc-failure branch does not rescue it.

Third, and the reason this outranks the rest of the M5 haul, **no flag is
needed**. The corpus pointed this out: verifying the fix flipped `github_1091`,
a KNOWNBUG since 2023 that §16 listed as unattributed in the missed-bug
direction. It runs on plain `--unwind 1` and allocates
`malloc(strlen(filename) - 4)`, which underflows to a huge `size_t` whenever
`strlen(filename) < 4`; the result is *used*, so the slicer has no reason to
drop it and the default configuration goes vacuous exactly as `--no-slice` did.

**That test is no longer the evidence, though it is how the evidence was
found.** #6592 landed on master in the meantime, promoted `github_1091` to CORE
at `--unwind 5`, and required an array-bounds violation — which the
compound-assignment fix produces on its own, so the test now passes with or
without the allocation fix and no longer discriminates. Re-measured on merged
master: at `--unwind 5` it FAILS either way, but at `--unwind 1` it is *still*
SUCCESSFUL without the allocation fix. The default-configuration claim therefore
stands, and `default_underflow_malloc` pins it directly instead of relying on a
corpus test whose flags move. R17 should be read as a default-configuration
false SUCCESSFUL that Tier C found
through a flag oracle, which is a stronger result for §7.4 than the composition
reading it was first given.

The fix (`symex_mem`) classifies the request on an unconditionally simplified
copy, so `--no-simplify` no longer blinds it, and fails any allocation the
address space cannot lay out — returning NULL, which is what real allocators do
for such a request. `no_simplify_no_slice_huge_malloc` flips KNOWNBUG → CORE,
and `no_slice_unrepresentable_malloc` pins the positive-literal form that the
entry above claimed did not reproduce.

**A residual survived as R25**, since fixed — see the next entry. The same
vacuity was reachable through a *symbolic* size
(`__ESBMC_assume(n >= 0xFFFFFFFFFFFFFFF0UL)` then `malloc(n)`), which a
constant-only symex check cannot see.

**One inference I made and had to retract**, recorded because it would have
become a wrong bug report. The corpus reproducer needs `--compact-trace`, and I
first read that as a *trace-formatting flag changing a verdict*, which would
contradict §2.3's ranking of trace output as P3 and non-load-bearing for the
verdict. Reading the option handling showed `--compact-trace` sets `no-slice`
implicitly (`command_line_options.cpp:410`). §2.3's ranking stands; what the
episode actually shows is that an output flag quietly enabling a *semantic* one
makes flag-composition defects reachable without the user naming either.

**H-C2's cost is the timeout tail, not the runs.** 156 of the 197 inconclusive
are a timeout in the `--no-simplify` leg alone — unsimplified formulas are much
harder, so the 15 s cap that suffices for H-C1 truncates ~11 % of this sweep.
Those inputs are reported by name rather than folded into agreement, so the
honest coverage figure is 1185 of 1382 compared, and a scheduled run should give
this oracle a longer cap than its siblings.

### M5 (R25) — 2026-08-02, R25 fixed

**Result: the symbolic form of R17 is fixed, it was a default-configuration
false SUCCESSFUL too, and the first fix that worked had to be thrown away for
costing 10x.**

R25 is worse than R17 in scope. R17 needed a constant the size could be folded
to; R25 needs nothing. Adding a use of the pointer is enough to stop the slicer
dropping the allocation, and then plain `esbmc file.c` reports SUCCESSFUL on a
reachable `assert(0)`. And the mechanism is not merely a dead path: because
`init_pointer_obj` asserts `end == start + n` and `end >= start` over the
*symbolic* `n`, **every** symbolic allocation in every program silently excluded
its top 16 sizes. A program whose bug lives only there was unprovable rather
than unproven.

**The fix.** Give the object size zero on the branch where the request does not
fit — a zero-size object always lays out, as `init_pointer_obj`'s own comment
notes — and return NULL on that branch, folding the condition into the existing
allocation guard.

**The measurement that changed the design.** The first version applied that
branch unconditionally, and `github_1352-fail-32bit` / `-success-32bit` went
from 22 s to over 200 s — a timeout. Both run `--force-malloc-success`, and that
flag's whole purpose is to delete the malloc-returns-NULL case split;
reintroducing it under a different name reinstated the cost across every
allocation in a loop nest. Under that flag the bound is now stated as an
assumption instead. The same executions are excluded as before the fix, so
`force_malloc_success_unrepresentable` stays KNOWNBUG — but they are excluded
*visibly*, in the equation, rather than as an emergent property of an
unsatisfiable layout constraint. Post-fix the pair runs in 23.8 s and 29.2 s.

**Superseded by §15 M9 (R37).** The assumption was removed once the bound was
tightened to `PTRDIFF_MAX`: an assume that excluded only unlayable requests
excludes every `malloc((size_t)negative)` at the tighter bound, which prunes the
path and proves the program vacuously. The flag now returns NULL like every
other arm, and the cost predicted here did not materialise — 284 allocation
tests in 2m55s. `force_malloc_success_unrepresentable` is CORE.

**Anti-vacuity.** `symbolic_malloc_bounds_preserved` pins the direction the fix
could most plausibly have broken: with `10 <= n <= 100`, `b[n]` must still be
caught out of bounds. Clamping a size that *does* fit would silently weaken
every heap bounds check, and no other test in the sweep would have noticed.

Verified with Bitwuzla and Z3 on both directions, and against the 476-test
allocation subset (every regression source mentioning `malloc`/`calloc`/
`realloc`/`alloca`); the two residual failures there,
`esbmc-unix/03_boundedBuffer` and `esbmc-unix/github_5565_getopt_long_optarg`,
reproduce on master.

### M5 (H-A4 / H-B3) — 2026-07-30, M5 closed

**Result: the slicer's closure obligation is discharged against the real
`symex_slicet`. No defect found — and the first version of the harness could not
have found one, which mutation testing is the only reason I know.**

New file `unit/goto-symex/slice.test.cpp`, 5 cases, 141 assertions. Per §6.4,
H-A4 was **not** built as the Tier-A transcription §7.1 specified: A4.2 is
entirely observable on the equation the real slicer rewrites, so transcribing
`symex_slicet` would add drift risk (§9.1) to verify a copy. This is the third
harness to take that route after H-A1 (M1) and H-A2/H-A3 (M2); §7.1's Tier-A
entries should now be read as obligations, not as prescribed implementations.

| Case | Property |
|---|---|
| `the slicer keeps every definition it still reads` | A4.2 on straight-line code |
| `closure survives a branch and a join` | A4.2 across phi nodes |
| `closure survives a call and an unwound loop` | A4.2 across frames and 4 unwindings |
| `closure survives constant array indices` | A4.2, and the dead-store elision fires |
| `a symbolic array index disqualifies the array` | no store elided when the read index is unknown |

**The harness was blind in its first version, and passed anyway.** The slicer
discards information *two* ways: setting `step.ignore`, and rewriting an
assignment's `cond` to `lhs == src` so a dead array store encodes the identity.
Version one audited only `ignore` flags, so deleting the `array_disqualified`
consultation in `slice.cpp` — §7.1's prescribed twin for this very harness —
left every `ignore` flag unchanged and **all five cases still passed**. A
`store_elided` predicate comparing each assignment's `cond` against
`equality2tc(lhs, rhs)` closed the hole, and the twin now fails the
symbolic-index case. Generalising: where a component has more than one mechanism
for discarding information, a harness keyed on one of them looks like coverage
and is not.

**Input vacuity, caught the same way.** The assertions were first written
`x == x`, which folds to `true` before the slicer runs, so the assert read
nothing, the read set was empty, and closure held for free. Rewritten as
`x != 424242`. This is the trap the M4 (H-B4) entry recorded for phi arms, now
hit in a second harness, so it is worth a standing rule: an assertion written to
be trivially true is usually also trivially *unread*.

**Mutation testing.** Removing the `array_disqualified` consultation fails the
symbolic-index case and only it. Over-slicing every fifth assignment
(`|| ++mut % 5 == 0` on the tracked-lhs test) fails 3 cases via
`dangling_reads`. Every case also requires `ignored > 0`, `retained > 0` and
`live_reads > 0`, so neither an inert slicer nor an unread equation can pass.

**H-B3's equisatisfiability obligation is discharged by H-C1, not by this file.**
§7.2 asked for per-claim solver verdicts over "≥ 30 small programs"; H-C1
compared whole-run verdicts with and without slicing over **1328** real corpus
inputs at 0 divergences, which is the stronger corpus. What H-C1 does not give is
*per-claim* granularity: a compensating pair of claim-level divergences within
one run would cancel. Closing that is exactly H-C7's `--multi-property`
comparison, so the residue is passed there rather than claimed here.

**M5 closed** — H-C1, H-C2, H-A4 (at Tier B) and H-B3 (via H-C1, per-claim
residue to H-C7). R16 and R17 are pinned, not fixed. D8 stays partial: the §11.2
scheduled job is still unwired, which is the one thing keeping these oracles from
running unasked.

The `symex_run::equation` fixture added for H-B2 is now shared with this file
(`unit/goto-symex/symex_run.h`), so the two harnesses that own an equation rather
than live state share one copy. The five-file `engine` consolidation recorded in
M4 (H-B2) is still owed, still blocked on the same conflict.

### M6 — 2026-07-30

**Result: R11 answered, and in answering it a confirmed soundness bug in the
default configuration — R18. POR drops a real race when the write goes through a
nested dereference. §10 said to budget for "there is a real gap"; there is.**

**H-C4 first, because it was one command.** `oracle_flag_parity.py` already takes
the flag pair, so the POR and state-hashing legs needed no new code:

| Leg | agreed | diverged | inconclusive | skipped |
|---|---|---|---|---|
| verdict(default) == verdict(`--no-por`) | 258 | **0** | 13 | 9 |
| verdict(default) == verdict(`--state-hashing`) | 255 | **0** | 9 | 16 |

Corpus `regression/esbmc-unix` CORE (280 of 355 dirs), 30 s cap. **This is weaker
evidence than it looks and must not be quoted as "POR is sound".** Zero
divergences over a corpus says nothing about mechanisms the corpus does not
exercise — R6 needs two states differing only in the L1 activation of a
*recursive* local, and nothing here establishes that any esbmc-unix input has
that shape. The R18 witness below makes the point concrete: it is a twelve-line
program that the 258-input sweep did not contain.

**R18, and how it was found.** R11 asked whether an `unknown` value-set entry
forces a conservative dependency. Reading `get_expr_globals` answers *no* — the
`dest` loop skips anything that is not an `object_descriptor2t` over a
`symbol2t`, with no fallback — but that is not the reachable defect. Writing
targeted racy programs and diffing default against `--no-por` produced this:

| writer body (main does `g = 2; seen = g;`) | default | `--no-por` |
|---|---|---|
| `g = 1;` | FAILED | FAILED |
| `*gp = 1;` | FAILED | FAILED |
| `int *q = *gpp; *q = 1;` | FAILED | FAILED |
| integer round-trip `(int *)(unsigned long)&g` | FAILED | FAILED |
| **`*(*gpp) = 1;`** | **SUCCESSFUL** | FAILED |
| **`*(*pp) = 1;`** (local double pointer) | **SUCCESSFUL** | FAILED |

`get_expr_globals` resolves **one** pointer level, so `*(*gpp) = 1` is recorded
against the intermediate `gp` rather than its target `g`. `main`'s direct write
records `g`, the keys do not alias, `check_mpor_dependency` reports independent,
and the interleaving is pruned. A decisive pair pins the mechanism as
wrong-key rather than nothing-recorded: with **both** threads using the nested
form the race is found again (the keys match each other), while
writer-nested/main-direct misses it. So the MPOR key depends on the syntactic
nesting depth of an access rather than on the object accessed.

**The harness §7.1 specified for H-A6 would not have found this.** A6.1–A6.4 are
properties of `check_mpor_dependency` — symmetry, completeness, read-read,
transitive closure — and a Tier-A model of that relation over nondet read/write
bitmasks satisfies all four while this bug is live, because the relation is
correct and the *keys handed to it* are wrong. Discharged instead at Tier B
against the real engine, where the defect is reachable. Second time in two
milestones that a specced Tier-A model would have verified the wrong component
(cf. §15 M5's `store_elided` blindness); the pattern is that a harness aimed at a
decision procedure must also police the data feeding it.

Pinned by `regression/esbmc-unix/mpor_nested_deref_race` (KNOWNBUG, observed
`VERIFICATION SUCCESSFUL`) and `..._nopor` (CORE, FAILED under `--no-por`). Not
fixed: resolving pointer chains to a fixed point, or making `mpor_keys_may_alias`
treat a pointer key as aliasing everything its value set reaches, both widen the
dependency relation and cost interleavings — #6480 already tuned this relation
for exactly that reason, so a fix needs the H-C4 sweep re-run as a cost gate.

**Still open in M6.** A6.1/A6.3/A6.4 (the relation's own algebraic properties)
have no harness; only A6.2 was exercised, and by counterexample. R6
(state-hashing on L0 names) remains untested for want of a corpus input with the
recursive-local shape — H-C4's clean state-hashing leg does **not** discharge it.
No `--no-mpor` flag exists, so `--no-por` cannot separate MPOR pruning from the
rest of POR; attributing R18 to MPOR rests on the code path, not on a flag.

### M6 (cont.) — 2026-07-30, M6 closed

**Result: A6.1 and A6.3 discharged by inspection, A6.4 left open with the
suspect operation named, and R6 advanced from a hypothesis about
`make_assignment` to a named unproven claim plus a stated witness requirement —
recorded as a negative result, since no witness was found.**

**A6.1 (symmetry) — discharged by inspection, no harness built.** Every clause of
`mpor_keys_may_alias` is symmetric in its arguments (`a == b`, then
`is_index2t(a) == is_index2t(b)`, then a base-symbol comparison), and
`check_mpor_dependency`'s three clauses map onto each other under j↔l: WW is
self-symmetric, and the "j reads what l wrote" and "j writes what l reads"
clauses exchange. So `dep(j,l) == dep(l,j)` holds structurally. A Tier-A model to
rediscover this would have cost more than reading it.

**A6.3 (read-read never forces a dependency) — discharged by inspection.** There
is no read-read clause; the omission is explicit and is the point of the
optimisation.

**A6.4 (transitive closure) — NOT discharged.** `calculate_mpor_constraints`
copies the previous chain, resets the active thread's row to −1, sets
`[active][active] = 1`, then takes a two-hop step: `new[j][active] = 1` when some
`l` has `dependency_chain[j][l] == 1` and `check_mpor_dependency(active, l)`. Two
observations, short of a proof. The `res == 0` path deliberately does **not**
overwrite, preserving an existing dependency — the conservative direction, so
harmless. The one operation that *removes* relations is the active-row reset, so
that is where an unsound step would live, and settling it needs the MPOR paper's
chain definition rather than inspection. This is the open half of H-A6.

**R6 — mechanism pinned, no witness, and the negative result is worth more than
the hypothesis was.** `generate_hash` combines `generate_l2_state_hash()` — an
ordered map of **L0 base name → `crc(value)`**, since
`state_hashing_level2t::make_assignment` keys on `to_symbol2t(lhs_sym).thename`,
which carries no L1 activation — with each thread's `source.pc->location_number`.
It does **not** include call-stack depth. Two states at the same pc, with the same
L0→value map, at different recursion depths therefore fingerprint identically and
are *not* bisimilar: they resume into different continuations. That makes the
comment at `reachability_tree.cpp:420` — "equal fingerprints are bisimilar and any
collision prunes soundly" — the precise unproven step, and false in the recursion
case. It belongs to the R9 family of unproven-direction claims, now with a
citable location rather than a suspicion.

Four targeted programs (constant-valued recursive local so the L0 entry matches
across depths; depths 2 and 4; the shared write at the recursion bottom) reported
FAILED under `--state-hashing` exactly as under the default, so **no
verdict-changing prune was produced**. The reason is structural, not a missing
trick: for pruning to change a verdict the collision must sit on the path to the
*only* buggy interleaving, and a two-thread race on one global admits many racy
interleavings, an early one of which is found before any duplicate state is
reached. A witness needs the bug reachable *exclusively* behind the colliding
state. R6 stays open with that requirement written down, in place of the original
"H-C4 parity sweep quantifies the current gap" — the clean sweep has already
shown it will not.

**M6 closed.** Delivered: the H-C4 parity report (both legs), an R11 verdict
superseded by R18 with a witness and a regression pin, and A6.1/A6.3 by
inspection. Carried forward: A6.4, R6, and the absent `--no-mpor` flag that would
let a sweep separate MPOR from the rest of POR. **R18 was subsequently fixed —
see M6 (fix).**

### M7 — 2026-07-30, M7 partial

**Result: three more oracle legs run, the scheduled job wired with a baseline
mechanism, and one new confirmed defect — R19, a per-property false `PASSED`.**

| Leg | agreed | diverged | inconclusive | skipped |
|---|---|---|---|---|
| **H-C3** bitwuzla vs z3 | 1269 | **0** | 72 | 90 |
| **H-C5** `--no-interval-symex-guard` | 1360 | **0** | 71 | 0 |
| **H-B8** `--smt-during-symex` | 1358 | **3** | 68 | 2 |
| **H-C6** unwind monotonicity | — | **0 violations** | 16 | — |

**R19 — the per-property report asserts a violable claim holds.** All three H-B8
divergences are `--multi-property` tests whose default leg matches the verdict
their `test.desc` expects, so the fault is in the `--smt-during-symex`
configuration. Minimised to seven lines: two non-trivial properties with the
violable one **first**. ESBMC prints `✓ PASSED` for the violable claim,
`Properties: 2 verified ✓ 2 passed`, then `VERIFICATION SUCCESSFUL`. Swapping the
assertions so the violable one is last restores FAILED, so the defect is
positional; and neither flag alone loses the counterexample, making it a
composition defect like R17. This is I13 as H-B8 hypothesised it — a per-claim
solve reusing a `runtime_encoded_equationt` whose context stack still carries the
previous claim's state — and it is worse than a verdict flip, because the report
actively claims the property was verified. Pinned by
`multi_property_smt_during_symex` (KNOWNBUG) and `..._last` (CORE), the second of
which pins the ordering dependence rather than the flag pair.

**H-B8 moved from Tier B to Tier C, and that is why it found anything.** §7.2
specced it as a unit test over "the same program with and without
`--smt-during-symex`". As one more argument to `oracle_flag_parity.py` it ran over
1363 real inputs instead of a handful of hand-written ones, and the three
divergences are all `--multi-property` inputs — a flag no hand-written Tier-B case
would have thought to combine. Fifth harness to be discharged somewhere other
than its specced tier.

**H-C6 needed its own driver and one non-obvious distinction.** Monotonicity —
FAILED at bound k must persist at every k' > k — is not a two-configuration
comparison, so `oracle_unwind_monotonic.py` runs a ladder of bounds. The
distinction that carries it: with unwinding assertions on (the default) a FAILED
at a small bound is usually the *unwinding assertion itself*, which correctly
disappears once the bound covers the loop. Classifying verdicts by the violated
property rather than by the FAILED line is what keeps the oracle from reporting a
divergence on every loop-bearing test in the corpus.

**Its headline number is 0 violations; its honest number is 44.** Of 163
loop-bearing tests only **44 produced a real counterexample at any bound**, so
the other 119 satisfy monotonicity vacuously. The script prints `exercised`
alongside `violations` for exactly this reason — a monotonicity oracle over
programs that never fail is a very fast way to prove nothing.

**The scheduled job exists.** `.github/workflows/aux-symex-oracles.yml` wires seven
parity legs plus the unwind ladder, nightly for the cheap ones and weekly for the
rest, `actionlint`-clean. Two implementation notes worth keeping: the default
`scripts/build.sh` solver set has **no Z3**, so the solver-parity leg needs `-C`
(the competition set) or it would silently compare bitwuzla against itself; and
job-level `if` cannot see `matrix`, while job-level `env` can, so the
nightly/weekly gate is computed once into `RUN_LEG` rather than repeated per step.

**Baselines make the job runnable without being ignorable.** `--baseline <file>`
exits non-zero only on a divergence *not* already triaged, and prints
`STALE-BASELINE` when a listed test starts agreeing — so a fixed defect cannot
keep its exemption unnoticed. Populated for the two legs that diverge: eleven
entries for H-C2 (R16, R17) and three for H-B8 (R19), each annotated with its
finding. Verified end to end: the H-B8 leg reports `3 diverged, baselined 3 of 3`
and exits 0.

**Still open in M7.** **H-C7** (per-claim `--multi-property` versus individual
`--claim N` runs) is not written, and it is now the most interesting one left: R19
is an H-C7-shaped defect found accidentally by H-B8, which suggests the per-claim
comparison has more to say *without* `--smt-during-symex`. It also carries H-B3's
per-claim residue from M5. The workflow keeps `continue-on-error` until a full
Linux run confirms the baselines, since they were populated on macOS where 68-72
inputs reach no verdict.

### M7 (cont.) — 2026-07-30, M7 closed

**Result: H-C7 built and run. After five rounds of correcting the oracle it finds
exactly one real per-claim disagreement — R19 (#6540), which H-B8 had already
found. The other four it first reported were artefacts of the oracle, not defects
in ESBMC.**

| | |
|---|---|
| Relation | per-claim verdict under `--multi-property` == verdict of the matching `--claim k` run |
| **compared** | **326** (≥ 2 claims, within the 12-claim cap) |
| **diverged** | **1** — `github_1655`, i.e. R19 |
| skipped | 984 — 528 with fewer than 2 claims, 433 over the claim cap, 23 with no per-claim report |

**The first run reported 5, and 4 of those were mine.** They are recorded here
because the mistake is the interesting part: `--claim N` does **not** verify claim
N in isolation. The memory-safety checks stay in the formula, so a `--claim N` run
that reports FAILED may have violated something else entirely — on `github_192`,
claims 1, 3 and 5 all report FAILED on one unrelated `dereference failure` at
line 4, while the divergence was reported against line 18. Taking the run verdict
as the claim's verdict manufactured four disagreements. A FAILED now counts for a
claim only when the violated property sits at that claim's own location.

**Fixing that exposed a second flaw in the same oracle.** With inconclusive claims
discarded, the individual side reads "all PASSED" when it in fact knows nothing,
so the aggregate check fired on 24 tests in the opposite direction. It now
requires that every claim reached a conclusive verdict *and* that
`--multi-property`'s failures lie at enumerated claim locations — it also reports
memory-safety and unwinding-assertion properties that `--show-claims` never
lists, which the individual side can never match.

**What survives is one divergence, and it is not new.** `github_1655` carries
`--smt-during-symex` in its own flags, so H-C7 independently rediscovers R19 at
the claim level, naming the claim and the location. Baselined against #6540 in
`baselines/claim-parity.txt`; the leg is therefore green rather than permanently
red, without any untriaged exemption.

**The honest reading of H-C7 so far is that it has found nothing the flag-parity
legs did not.** Its argued advantage — catching a mis-reported claim that a
compensating failure hides from the run verdict — remains real but unexercised on
this corpus, and 433 of 1310 candidates are skipped by the claim cap, so the
argument is not yet tested where it would most likely pay off.

**Three oracle bugs of my own, each of which produced confident nonsense first.**
Worth recording because all three are the same failure mode — an oracle that
cannot tell "no disagreement" from "no comparison":

1. **Keying on the printed comment.** `--show-claims` puts the comment and the
   claim expression on separate lines; `--multi-property` concatenates them
   (`assertion` vs `assertion (_Bool)0`). Every generic-comment claim looked
   ABSENT. Fixed by keying on source location.
2. **Assuming the two interfaces enumerate the same properties.** They do not:
   `--multi-property` reports properties `--show-claims` never lists (unwinding
   assertions among them), and one location can carry three reported properties
   against one listed claim. So the comparison is now per-location *and* only
   where each side has exactly one entry, with the rest counted as not
   comparable; the aggregate check covers what that drops.
3. **Treating an empty per-claim report as "all passed".** Passing
   `--multi-property` to a test whose flags already contain it makes ESBMC emit
   no report at all, which scored as agreement and produced a false mismatch on
   the R19 companion test. Now `--multi-property` is stripped from the inherited
   flags and an empty report is a skip, not a pass.

Validated against a known answer rather than only on the corpus: the oracle flags
`multi_property_smt_during_symex` (R19's KNOWNBUG) at both the per-location level
— naming line 8, `FAILED vs PASSED` — and the aggregate level, and does **not**
flag its `_last` companion.

**M7 closed.** D8 is delivered: `oracle_flag_parity.py`, `oracle_unwind_monotonic.py`
and `oracle_claim_parity.py`, all wired in `.github/workflows/aux-symex-oracles.yml`,
with every baseline entry citing a finding. Carried forward: the 433 tests over
the claim cap, which is a real coverage gap rather than a tuning choice — a test
with 38 claims costs 40 runs — and H-C7's unexercised advantage over the
run-verdict legs.

### M8 — 2026-07-30, M8 partial

**Result: the goto-symex `KNOWNBUG` inventory surveyed and indexed. A third of it
is uninformative on this toolchain — those tests pass without the documented bug
being exercised at all, which is the mechanism, not an accident.**

27 `KNOWNBUG` tests live in `regression/esbmc` (21) and `regression/esbmc-unix`
(6). Running each with its own flags and classifying what actually happened:

| Outcome | Count | What the KNOWNBUG status means |
|---|---|---|
| Wrong verdict | 16 | the documented defect, exercised — the useful inventory |
| **`ERROR: PARSING ERROR`** | **7** | never reaches symex |
| Crash (uncaught exception / SIGSEGV) | 2 | never reaches a verdict |
| No verdict / timeout | 2 | one is R14's `SYMEX_INVARIANT` stop, by design |

**`KNOWNBUG` passes when the output fails to match for *any* reason**, so a test
that no longer parses stays green and says nothing about whether its defect
survives. Nine of 27 (33 %) are in that state here. `fam_false_2` and
`fam_true_4` are the clearest case: both fail on `main() {` — implicit `int`,
which this Clang rejects — so neither reaches the flexible-array-member modelling
they were written for. The M4 (H-B1) entry identified this hazard for R14's own
pin; this measures it across the inventory. Caveat: the parse failures are
toolchain-dependent (macOS/Clang here), so on CI some may parse and rejoin the
useful 16 — the *masking* is what generalises, not the count.

**Index.** Four of the 16 are this plan's own pins, each carrying the finding it
documents; the rest are pre-existing and unattributed:

| Test | Observed | Finding |
|---|---|---|
| `double_assign_check_local_array` | invariant stop | **R14** (I10 violated on a real input) |
| `no_simplify_no_slice_huge_malloc` | SUCCESSFUL | **R17** (vacuous path, flag pair) |
| `mpor_nested_deref_race` | SUCCESSFUL | **R18** (POR drops a race) |
| `multi_property_smt_during_symex` | SUCCESSFUL | **R19** (per-property false PASSED) |
| `03_inf2`, `github_1091`, `github_1175_9`, `github_1175_11`, `github_159_postdecrement_fail`, `github_162_fail`, `github_1626-no-free`, `03_circular_reduce` | SUCCESSFUL, expected FAILED | unattributed — the missed-bug direction |
| `40_stack_64_inner_scope_true`, `github_2572_2`, `github_426_2`, `github_426_3`, `github_426_4` | FAILED, expected SUCCESSFUL | unattributed — spurious counterexample |
| `github_248` | UNKNOWN, expected SUCCESSFUL | unattributed |

**Delta since the snapshot (2026-08-02).** Two rows above are now stale, both
from the R17 fix. `no_simplify_no_slice_huge_malloc` is CORE, and `github_1091`
was promoted independently by #6592 — it was in the unattributed missed-bug row
and R17 does affect it (still SUCCESSFUL at `--unwind 1` without the fix), but
its current `--unwind 5` configuration no longer discriminates, so R17's own
claim is pinned by `default_underflow_malloc` instead. One pin replaces them:
`force_malloc_success_unrepresentable` (SUCCESSFUL), the residual R25's fix
leaves under `--force-malloc-success` — itself closed later, in §15 M9 (R37),
where the test becomes CORE and FAILED. The inventory's point survives the churn
— the masking is what generalises, not the count.

**One hypothesis tested and rejected.** `03_circular_reduce` is a concurrency test
expecting FAILED that reports SUCCESSFUL, so R18 (POR pruning a racy
interleaving) was the obvious suspect. It reports SUCCESSFUL under
`--context-bound 2`, under `--no-por`, with both, and with neither — POR is not
the cause and this does not extend R18. Recorded so the next reader does not
re-run it.

**Artefact deviation.** §10 asked for a `regression/esbmc/symex_regressions/`
directory mapping issue → harness. Building it would mean copying 27 tests that
already exist, creating two copies to keep in step; and the four pins this plan
added already sit beside their subjects, which is the repo's own convention. The
index above is the artefact instead.

**Still open in M8.** The 12 unattributed wrong-verdict KNOWNBUGs are not yet
root-caused, and the 9 masked ones need re-running on Linux before their status
means anything. Neither is a Tier-A/Tier-B conversion in the §10 sense — the
inventory turned out to need triage first.

### M8 (cont.) — 2026-07-30

**Result: two of the twelve unattributed KNOWNBUGs root-caused to one new finding,
R20, with a one-line reproducer. A control run stopped the triage reaching the
opposite conclusion.**

**The control mattered more than the result.** `--show-claims` reports 0 claims for
`github_1175_9`, which reads as "the dereference check was never generated" — a
goto-conversion gap, out of §2.3's scope, case closed. It is wrong: a plain
`int *p = 0; return *p;` *also* reports 0 claims and still FAILS, because
dereference checks are raised during symex, not listed in the GOTO program. The
claim count says nothing here. Any triage of the remaining ten should run that
control first.

**R20.** Probing the boundary turned a 7-line test into one line:

| pointer | verdict |
|---|---|
| `(int *)0` | FAILED ✓ |
| `(int *)nondet_ulong()` | FAILED ✓ |
| `(int *)(unsigned long)&x` | SUCCESSFUL ✓ (a valid round-trip) |
| **`(int *)65`**, read | **SUCCESSFUL ✗** |
| **`(int *)65`**, write | **SUCCESSFUL ✗** |

Only a constant non-null integer address escapes the invalid-pointer obligation
that null and nondet addresses both receive. That single cause covers
`github_1175_9` (casts `'A'`) and `github_1175_11` (casts a constant-folded
`strlen("Hello")`), so two entries leave the unattributed list.

**And the obvious mechanism is refuted.** Constant propagation folding the cast
was the natural suspect; `--no-propagation` and `--no-simplify`, separately and
together, all still report SUCCESSFUL. Recorded as refuted rather than left as a
plausible-sounding guess — the real mechanism is not yet known.

Pinned by `regression/esbmc/deref_constant_int_address` (KNOWNBUG) and
`deref_nondet_int_address` (CORE), the second pinning the boundary so a fix that
merely stops checking nondet addresses cannot pass. Filed as #6544.

**Still open in M8.** Ten unattributed wrong-verdict KNOWNBUGs. Two carry a
caveat worth recording before someone spends time on them: `github_159_postdecrement_fail`
expects FAILED for a post-decrement that forms an out-of-bounds pointer without
dereferencing it, and `github_162_fail` expects an overflow report for a 3-bit
bitfield where the generated claim is `arithmetic overflow on add` over `int`
operands that genuinely cannot overflow. Both may be wrong tests rather than
defects, which is a distinct outcome from either "fixed" or "still broken".

### M8 (cont. 2) — 2026-07-30

**Result: three more KNOWNBUGs attributed to one cause, R21 — the exact
complement of R20. Seven of the original twelve remain unattributed.**

`github_426_2`, `github_426_3` and `github_426_4` all round-trip an address
through `uintptr_t` arithmetic and expect SUCCESSFUL; all three report FAILED.
Probing found the boundary is a single operation:

| address-derived integer expression | verdict |
|---|---|
| `u = (uintptr_t)&s` | SUCCESSFUL ✓ |
| `u += 4; u -= 4` | SUCCESSFUL ✓ (additive round-trip tracked) |
| `u = u * 1` | SUCCESSFUL ✓ (folds) |
| `o = 4; o *= 2; p = (int *)(o + v)` | SUCCESSFUL ✓ (pure-integer multiply) |
| **`u *= 2; u -= (uintptr_t)&s`** | **FAILED ✗** |

**`offsetof` is address-derived, which is why `github_426_2` fails despite
multiplying only an offset.** It expands to `(size_t)&((S *)0)->m`, so
`u = offsetof(struct S, y); u *= 2;` takes the same path as multiplying an
address; substituting a literal `4` for the `offsetof` makes the identical
program verify. That resolved the one case that looked like a counterexample to
the rule, rather than leaving it as an exception.

R21 is a *spurious counterexample*, the noisy direction, so it is P1 — and it sits
opposite R20, which accepts a computed address it should reject. Both live in
integer↔pointer conversion, from the two different directions.

Pinned by `ptr_int_multiply_roundtrip` (KNOWNBUG) and `ptr_int_additive_roundtrip`
(CORE), the second so a change that stops tracking additive round-trips cannot
make the pair pass. Filed as #6545, framed so that "document the limitation" is an
acceptable resolution.

**Attribution scoreboard for M8.** Of the twelve wrong-verdict KNOWNBUGs that were
unattributed after the survey: two are R20 (#6544), three are R21, and
`03_circular_reduce` was tested against R18 and rejected. Seven remain, two of
which (`github_159_postdecrement_fail`, `github_162_fail`) still look like wrong
tests rather than defects.

### M8 (cont. 3) — 2026-07-31, the Linux re-run

**Result: the masked third of the KNOWNBUG inventory re-measured on Linux, as M8
asked. Masking drops from 9/27 to 5/28, six tests rejoin the useful inventory,
five of them are wrong verdicts, and two of those five are one new finding —
R22.**

The M8 survey ran on macOS/Clang and flagged its own caveat: seven tests never
parsed, so their `KNOWNBUG` status said nothing about whether their defect
survived. Re-running all 28 with each test's own flags here:

| Outcome | Linux (28) | macOS (27) |
|---|---|---|
| Wrong verdict | 21 | 16 |
| `ERROR: PARSING ERROR` | 4 | 7 |
| Crash / no verdict | 1 (R14's `SYMEX_INVARIANT` stop, by design) | 2 crashes + 2 no-verdict |

The four still-unparsed are `fam_false_2`, `fam_true_4` (both `main() {` —
implicit `int`), `github_197` and `05_pfscan-1.0_01`. **The masking is
toolchain-dependent exactly as predicted**, which is the point worth keeping: a
`KNOWNBUG` verdict is only meaningful on a toolchain that parses the test, and no
single platform's survey settles the inventory.

**The six that were uninformative on macOS and reach a verdict here**, classified
against their own `test.desc`:

| Test | Expected | Linux | Direction |
|---|---|---|---|
| `03_wait_notify` | FAILED | SUCCESSFUL | missed bug — **attributed below** |
| `03_wait_notify2` | FAILED | SUCCESSFUL | missed bug — **attributed below** |
| `github_732-1-1` | SUCCESSFUL | FAILED | spurious counterexample |
| `github_1091` | FAILED | SUCCESSFUL | missed bug |
| `github_2513_6` | SUCCESSFUL | FAILED | spurious counterexample |
| `linking-7` | `ERROR` | FAILED | out of §2.3 scope (symbol linking, not symex) |

**Both `wait_notify` tests are attributed, and not to the obvious suspect.** They
share an `ecsc.h` whose `notify_event()` is
`{ __ESBMC_atomic_begin(); return 1; __ESBMC_atomic_end(); }` — the
`__ESBMC_atomic_end()` sits after a `return` and is unreachable, so the atomic
section is entered and never left and no further context switch is offered.
Balancing that one function makes both tests report FAILED, as their `test.desc`
expects. This is a defect in the tests' own header rather than in symex, but the
ESBMC-side observation transfers: **an unterminated atomic section silently
disables all remaining interleaving, with no diagnostic** — the same
false-SUCCESSFUL shape as R17, reached through a modelling error the tool does
not report. Worth a check at thread end; not filed as a finding here because the
input is at fault.

**R22 came out of the control, not the hypothesis.** The first guess was that the
leaked atomic explained a minimal probe too. It did not: the *no-atomic* control
`x = notify(); x = 2;` is equally SUCCESSFUL, while the inline `x = 1; x = 2;`
FAILS. That flipped the investigation onto the call, and the boundary is sharp —
splitting the call off the shared write, or putting any other shared write
between the two, restores the bug. So the return value lands in the equation and
only the scheduling point is missing. Full characterisation and the refuted
mechanisms in §9.2's R22 row.

**A partial mechanism, recorded as partial.** `analyze_assign` is called at
`RETURN` *after* `symex_return` falsifies the path guard, and `analyze_assign`
early-returns on a false guard — textually the same mistake #6558 fixed at
`symex_goto`. Reordering the two calls and rebuilding leaves the reproducer
SUCCESSFUL, so that is not the whole story and the fix is not landed. Recorded
as an unfinished trail rather than a plausible-sounding cause, per the standard
M8 (cont.) set for R20.

Pinned by `regression/esbmc-unix/symex_return_value_cswitch` (KNOWNBUG) and
`..._split` (CORE, dual-solver agreed), the second so a change that stops
generating interleaving points for ordinary shared writes cannot make the pair
pass.

**Still open in M8.** The seven unattributed wrong-verdict KNOWNBUGs from the
macOS survey, plus the three newly-revealed ones above (`github_732-1-1`,
`github_1091`, `github_2513_6`).

### M8 (cont. 4) — 2026-07-31, R22 mechanism split in two

**Result: R22 is two independent defects stacked, not one. The first is
confirmed and its fix is verified to work at its own level. The second is
*not* in the DFS — an intermediate reading that said so was refuted by measuring
frame identity instead of inferring it from frame counts — and is now pinned to
the state carried across a switch taken at a function-return boundary. Nothing
is committed as a fix, because half a mechanism is not a fix.**

M8 (cont. 3) left R22 with a plausible cause — `analyze_assign` running after
`symex_return` falsifies the guard — and the honest note that reordering the two
calls did not flip the reproducer. Instrumenting both halves settles which part
of that was right.

**Part 1 — confirmed, and the fix works at its own level.** Logging the `RETURN`
case directly:

| RETURN of `notify()` in `x = notify(); x = 2;` | `thread_last_writes` | `has_cswitch_point_occured()` |
|---|---|---|
| as shipped (`analyze_assign` after `symex_return`) | 0 | **false** |
| `analyze_assign` moved before `symex_return` | 1 | **true** |

So the guard-falsification argument is exactly right, and the one-line reorder
does create the interleaving point that is missing today. The verdict is
nevertheless still SUCCESSFUL — with `--no-por` and with `--context-bound 10`
too. A fix that is provably necessary and demonstrably insufficient is worth
recording as such rather than landing.

**Part 2 — where it is not.** With the point present, `--symex-trace` shows 8
interleavings and **none** places the observer between the two writes; the inline
control reaches exactly that schedule as its interleaving 4. One scheduler
observation holds up: `decide_ileave_direction` scans forward from
`active_thread + 1` and then *backward from `active_thread` itself*, so when no
higher-numbered thread is schedulable it re-selects the running thread — logged
as `decided=1 (active=1)` at the return boundary. Staying is legitimate; it
defers the alternative to a backtrack.

**The deferred alternative is taken, so the DFS is not where the schedule is
lost.** Logging each schedulability decision with the active thread's program
point identifies the frames directly, rather than inferring them from frame
counts:

```
DBG SCHED: tid=1 viable=true dfs=true active=1 activePC=248 tidPC=248   (choose to stay)
DBG SCHED: tid=1 viable=false ...        active=1 activePC=248          (backtrack: t1 explored)
DBG SCHED: tid=0 viable=true  dfs=true   active=1 activePC=248 tidPC=395 (switch to main)
```

`activePC=248` is `notify`'s `END_FUNCTION` — after the return-value write and
before `x = 2`. The DFS backtracks to exactly that frame and schedules the
observer from it. So the interleaving that should expose the write **is
generated**, and the violation is still not found.

That relocates the remaining defect from the scheduler to the **state carried
across the switch**. The distinguishing feature of that frame is that the
returning thread's guard is already false (`symex_return`) and its return state
is parked in `merge_state_map` awaiting `END_FUNCTION`; the inline control has no
such parked state at the corresponding point. Whether the observer resumed from
that frame reads the pre- or post-`x = 2` value of `x` is the next measurement.

**Refuted this round, each by a run rather than by argument.** Thread creation
order (`obs_first.c`); the observer being a spawned thread rather than `main`
(`main_obs.c` reproduces with two threads total, and its inline twin FAILS);
the observer thread not existing yet at the return (3 of the 4 `writes=1`
returns in the original probe occur with all 3 threads live); POR; and the
context bound. Constant propagation was already refuted in M8 (cont. 3) by the
split control.

**A methodological note worth keeping.** The DFS reading came from correlating
`exploration_frames.size()` with thread ids across a backtrack, which looked
conclusive and was not: frame counts do not identify frames. Logging the active
thread's `location_number` alongside each decision cost one rebuild and inverted
the conclusion. Any further triage in this area should identify frames by
program point, never by depth.

The pins from M8 (cont. 3) are unchanged and still red/green in the right
directions. The next step is to measure which value of `x` the observer reads
when resumed from the `activePC=248` frame, and — if it reads the post-`x = 2`
value — why the parked return state in `merge_state_map` lets a later write
overtake the switch.

### M8 (cont. 5) — 2026-07-31, R22 mechanism complete

**Result: R22 is fully explained, and its second half is #6558's defect at the
function-return boundary — the same `parent_guard` chaining fix, applied to
branches and not to returns. The fix shape follows from the mechanism.**

Picking up the measurement M8 (cont. 4) asked for: what the observer reads when
resumed from the `activePC=248` frame.

**It reads the right value.** Logging every claim after renaming and
simplification, the call form and the inline control each produce **exactly one**
`assertion x != 1` that folds to *false* — the observer does see `x == 1`. The
call form also produces three claims that fold to *true* against the inline
form's two, which is the extra schedule, not a lost one. So symex reaches the
violating state in both.

**Two hypotheses died on the way.** The claim is not lost to constant folding —
`claim()` drops a claim entirely when it simplifies to true, which would have
been a clean story, but the violating claim survives folding in both forms. Nor
is the *thread* guard contradictory: at the false claim `cur_state->guard` prints
as `constant_bool true`. Both were worth checking and neither is the answer.

**The vacuity is in the global guard.** `goto_symext::assertion` applies
`cur_state->global_guard` on top of `cur_state->guard`, and the fully-guarded
claim is byte-identical in the two forms — `not(execution_statet::\guard_exec)`.
What differs is the equation feeding it: 4 surviving assignments in the call
form against 6 inline. Same claim, same guard expression, different constraints
on `guard_exec`, and the call form's copy solves UNSAT.

**`execute_guard` is where it happens** (`execution_state.cpp:712-755`). When a
switch is taken *away from* a thread whose path guard is false, it emits an
assumption of that false guard into the equation and falsifies the incoming
thread's guard:

```cpp
parent_guard = threads_state[last_active_thread].guard.as_expr();
if (is_false(parent_guard) || is_cur_state_guard_false(parent_guard))
{
  if (active_thread != last_active_thread)
    target->assumption(guard2tc().as_expr(), parent_guard, ...);  // assume(false)
  cur_state->guard.make_false();
  return;
}
```

The in-code comment calls this "the only way to bail out of evaluating a
particular interleaving early right now". `symex_return` ends in
`cur_state->guard.make_false()`, so a switch at a return boundary hits this arm
every time: the interleaving that would expose the write is generated, entered,
and then assumed away.

**This is #6558 at a second boundary.** The `last_transition.branch` arm
immediately above exists because a constant-true goto killed the fall-through
guard and "poison[ed] the suffix with assume(false)" — the identical failure, at
the branch boundary, fixed by chaining the *pre-branch* guard instead of the
falsified one. Returns never got the same treatment. That makes R22's two halves
one story: `analyze_assign` at `RETURN` runs after the guard dies (so no switch
point is offered), and `execute_guard` treats a switch at that boundary as a
dead interleaving (so offering one is not enough).

**Fix shape, for the next iteration.** Record the pre-return guard on
`last_transition` at `RETURN` — the state `symex_return` parks in
`merge_state_map` already holds it — and chain it in `execute_guard` exactly as
the branch arm chains `last_transition.parent_guard`. Both halves must land
together: neither alone moves the verdict, which is why the two earlier
single-change attempts each looked like a failed fix.

### M8 (cont. 6) — 2026-07-31, R22 fixed

**Result: R22 is fixed, and the fix is smaller than the two-half diagnosis
suggested. A return parks its continuation exactly as a branch parks its
sibling arm, so the machinery #6558 built for branches generalises to returns
verbatim — once the return actually records what it parked.**

(cont. 5) prescribed recording a pre-return guard on `last_transition` and
chaining it in `execute_guard` "exactly as the branch arm chains
`last_transition.parent_guard`". Implementing that literally works, but writing
it exposed the redundancy: `execute_guard`'s branch arm keys off
`last_transition.branch`, which exists only because `symex_goto` calls
`record_branch_sibling` after pushing its snapshot. `symex_return` pushes a
snapshot the same way — `merge_state_map[end_of_function]` — and simply never
told anyone. So the fix is for `symex_return` to call the same hook, and both
existing branch arms then cover returns with no new conditions:

- `goto_symext::symex_return` calls the hook after `merge_state_list.emplace_back`.
- The `RETURN` case runs `analyze_assign` *before* `symex_return` and records
  `parent_guard` (the two changes (cont. 3) and (cont. 5) identified).
- Nothing else changes. The hook and its payload are renamed
  `record_branch_sibling` → `record_parked_path` and `branch_resultt` →
  `parked_patht`, since returns now set the field too and `branch` would lie.

**A third defect surfaced while fixing the first two, and the same change kills
it.** With only the (cont. 3) + (cont. 5) changes applied, the verdict is
correct but `preserve_last_paths` marks the *returning* thread `thread_ended`
at every return boundary it switches away from. The reason is structural: it
preserves the current path only when the guard is live (false at a return) and
otherwise only a recorded branch sibling (absent for a return), so `pp` comes
out empty and it takes its assume(0) branch. That silently truncates the
writer. Recording the parked path fills `pp`, so the thread survives *and* its
continuation is re-parked by `restore_last_paths` against post-switch level2
values — which is what #6571 established as necessary at branches, and is
equally necessary here.

**Measurements.** Verdicts A/B against a stashed master build:

| test | master | patched |
|---|---|---|
| `symex_return_value_cswitch` | SUCCESSFUL (the bug) | FAILED |
| `symex_return_value_cswitch_split` (control) | FAILED | FAILED |
| `symex_return_value_cswitch_resume` (new) | SUCCESSFUL (the bug) | FAILED |

The first flips KNOWNBUG → CORE and fires on the intended claim (`assertion
x != 1`, `observer`, thread 2). The debug counter for the truncation above goes
2 → 0.

`..._resume` is added here because the first two cannot see the third defect:
both detect the violation *at* the boundary, so a truncated writer still
reports FAILED. It closes that gap by requiring the writer to come back —
`x = notify(); x = 2; assert(z != 7);` against an observer that sets `z = 7`
only under `x == 1`. The observer can only take that branch at the return
boundary, and the writer only reads `z` after resuming from it, so the
assertion fires only if a switch is offered there *and* the returning thread
survives it.

**A probe that was vacuous, recorded because it nearly stuck.** The first
measurement of that counter used `--verbosity debug` and returned 0, which
looked like "the defect does not occur". `--verbosity` takes `N` or `module:N`;
a bare word silently enables nothing, and the whole run emitted 2 lines. Under
`--verbosity symex:9` the same run emits 63 lines and the counter reads 2. Any
`grep -c` over ESBMC log output is worthless until the channel is shown to emit
at all.

**Regression.** The full `esbmc-unix` label (557 tests) is clean apart from
`03_boundedBuffer` and `01_pthread60`, both of which are **pre-existing**
near-timeout THOROUGH tests rather than verdict changes: each produces the
expected `VERIFICATION FAILED` but exceeds the harness's hard 120 s cap on this
machine with or without the patch. Timed A/B against a stashed master build:

| test | master | patched |
|---|---|---|
| `03_boundedBuffer` | 1m56.9s | 1m53.1s |
| `01_pthread60` | 1m40.2s | 1m43.3s |

Adding interleaving points at returns was the obvious perf risk and it did not
materialise at a measurable scale.

### M8 (cont. 7) — 2026-07-31, the unattributed ten

**Result: five of the ten unattributed KNOWNBUGs resolved. One is a new
finding, R23, that is larger than the entry it came from; three are wrong
tests, two of which are now fixed and retired; one is narrowed to a specific
subsystem. All ten were first re-measured — none moved under R22's fix.**

**Re-measurement first.** R22's fix had just landed and two entries
(`03_inf2`, `03_circular_reduce`) are concurrency tests, so every entry was
re-run before triage. All ten still produce the same wrong verdict; none is a
stale record and none was fixed as a side effect.

**R23 — `github_162_fail`, and the plan's own note about it was wrong.** The
entry was carried as "may be a wrong test: the claim is `arithmetic overflow on
add` over `int` operands that genuinely cannot overflow". The operands cannot
overflow, but that is the *defect*, not an exoneration. The claim is

```
!overflow("+", (signed int)b.a, (signed int)((signed _ExtInt(3))a))
```

— the right operand is truncated to the bitfield width *before* the addition,
so an unbounded `int` becomes a value in −4…3 and the claim is unfalsifiable.
C11 6.5.16.2p3 makes `E1 op= E2` equivalent to `E1 = E1 op (E2)`, and ESBMC
disagrees with itself on the two forms. See §9.2's R23 row for the full
characterisation; it is a frontend defect, reaches `char`/`short`/struct
members as well as bitfields, and produces a **missed overflow** in one
direction and a **spurious division by zero** in the other (`char b = 100; int
a = 256; b /= a;`, which gcc + UBSan confirm is well defined and equals 0).

**Three wrong tests.** Each was settled by a control, not by reading:

| test | why it is wrong | disposition |
|---|---|---|
| `github_159_postdecrement_fail` | `(b--)->d.c` dereferences the *old*, in-bounds `&Q[0]`; the only UB is *forming* `Q-1`. `b--;` alone is SUCCESSFUL, `b--; *b` is FAILED, and `*(b--)` is SUCCESSFUL — ESBMC checks dereferences, not pointer formation, and no sibling in the 8-test family requires otherwise. | left KNOWNBUG: its intent needs a pointer-formation checker that does not exist, which is a maintainer's call, not a test edit |
| `github_1626-no-free` | the sibling `github_1626` catches a use-after-free; this variant comments the `free` out, leaving only the `printf("%s", *ptr)` defect, which needs the opt-in `--printf-check`. The test never passes it. | **fixed** — flag added, KNOWNBUG → CORE |
| `40_stack_64_inner_scope_true` | the family's own model (`40_stack_64_primitives_true`) counts an `int` as `4 * 8 = 32` units and a `char` as `8`; this test's comments say `int a; // 8` and it asks for `--stack-limit 16`. Two `int`s need 64, and the measured threshold is exactly 64 (63 FAILED / 64 SUCCESSFUL, and a `char` rewrite brackets 15/16). | **fixed** — limits corrected to 64/63 and the misleading comments with them, KNOWNBUG → CORE |

`40_stack_64_inner_scope_false` shared the bug in the opposite direction: it
asserts FAILED at limit 15 against a program that needs 64, so it passed
**vacuously** and would have kept passing however wrong the accounting became.
Its bound is now 63, one below the real threshold, which is what an anti-vacuity
twin is for (§6.1 r5).

**`github_732-1-1` narrowed, not closed.** Of its three assertions, `sizeof(s)
== 4` and `s.y == -1` both hold; only `*(int *)&s == 0x000fffff` fails. The
field *values* are right and the *memory image* is wrong, so this is bitfield
layout under type punning — unrelated to R23, which is about the type an
operation is performed in.

**Still open in M8.** Five unattributed: `03_inf2`, `03_circular_reduce`,
`github_2572_2`, `github_1091`, `github_2513_6`, plus `github_732-1-1` narrowed
as above and `github_248` (UNKNOWN under `--k-induction` on mutual infinite
recursion, which may be plain incompleteness rather than a defect).

### M8 (cont. 10) — 2026-07-31, the inventory closes: flags first, defect last

**Result: the remaining five checked flags-against-property before assuming a
defect, as (cont. 9) recommended. Four were the test asking for the wrong
thing; exactly one is a real defect, R24. All ten are now resolved.**

The lens has two halves, and both earned their keep:

- an **under-approximation** (a bound) can hide a bug but cannot invent one, so
  it is only a candidate for entries that expect FAILED and get SUCCESSFUL;
- an **over-approximation** can invent a counterexample but cannot hide one, so
  it is the candidate for the opposite direction.

That split immediately sorted the five, and each was then confirmed by
measurement rather than by the argument alone:

| test | flags asked | property needs | outcome |
|---|---|---|---|
| `github_1091` | `--unwind 1`, expects FAILED | **`--unwind 5`** — 4 is still SUCCESSFUL; the bug is a heap overflow in `strcpy` from `malloc(strlen(f) - 4)` (CWE-122), and the bound truncates the OM's `strlen`/`strcpy` loops | fixed, CORE, message pinned |
| `github_2513_6` | `--unwind 3`, expects SUCCESSFUL | **`--unwind 5`** — at 3 and 4 it fails its *own* unwinding assertions (loops 13 and 8), so it was asked to prove safety while bounded too tightly to discharge | fixed, CORE |
| `github_248` | `--k-induction --function b`, expects SUCCESSFUL | **UNKNOWN** — issue #248 was a *segfault*, not a verdict. It no longer crashes: it warns "k-induction does not support recursion yet" and returns UNKNOWN, which is the honest answer for unbounded mutual recursion. The test pinned the wrong property. | fixed, CORE, now pins the warning + UNKNOWN |
| `github_2572_2` | `--z3 --ir`, expects SUCCESSFUL | **`--ir-ieee`** — `--ir` is documented as *overapproximating*, so it cannot soundly prove IEEE-754 properties and produces a spurious counterexample on `0+f==f`, a true assertion (the source assumes `f` is neither NaN nor Inf). Its sibling `github_2572` proves the same property under `--ir-ieee`. | fixed, CORE |
| `github_732-1-1` | no flags | nothing a flag can supply | **R24**, below |

A trap avoided in that table: `github_2572_1` also runs `--z3 --ir` and expects
FAILED, which reads like "the family already pins `--ir` as failing". It does
not — that test's assertion is `0+f==-f`, which is simply **false**, so FAILED
is correct there under any solver mode. The family splits by *property truth*,
not by solver mode, and reading it the other way would have justified the wrong
correction to `github_2572_2`.

**R24 — the one real defect.** `github_732-1-1` has no flags, so neither
approximation direction can explain it, and it survives to be a defect. After
`memset(&s, 0, sizeof(s))` on a `struct { int x : 12, y : 8; }`, writing both
fields and reading the object back through `*(int *)&s` gives a value whose
**low 20 bits are correct** (`(v & 0xFFFFF) == 0xFFFFF` verifies) but whose
**12 padding bits are unconstrained** (`(v >> 20) == 0` fails). gcc gives
`0x000fffff` exactly. So the bitfield *layout* is right and the `memset`'s
zeroing of the bits above the declared fields is not visible to a type-punned
read. Pinned by `regression/esbmc/bitfield_padding_memset` (KNOWNBUG) and
`..._fields` (CORE control, so a fix cannot regress the low bits).

**M8's inventory is closed.** Of the ten unattributed wrong-verdict entries:
one produced **R23** (fixed), one is **R24** (fixed, see below), seven were wrong
tests — six fixed and retired, one (`github_159_postdecrement_fail`) left
KNOWNBUG because its intent needs a pointer-formation checker that does not
exist — and `github_248`, carried separately as the UNKNOWN entry, was also a
wrong test. **Seven of eleven entries were the test asking for the wrong
thing, not ESBMC answering wrongly**, which is the single most useful number
this milestone produced.

### M8 (R24) — 2026-08-03, R24 fixed

**Result: R24 is a byte-accounting error, not the modelling gap the entry
assumed, and the counterexample said so all along.**

The entry proposed teaching `memset` to constrain padding bits. That was the
wrong target. `memset`'s optimised path already writes every member; it just
runs out of bytes before reaching the last one. The counterexample names the
culprit directly — `s = { .x=0, .y=0, .anon_bit_field_pad#2=0, .anon_pad#3=255 }`
— three members zeroed and the fourth untouched, which is not what "padding is
unconstrained" would look like.

`struct { int x : 12, y : 8; }` lowers to four members; `gen_value_by_byte`'s
struct walk charges each one `type_byte_size()`, which rounds a sub-byte member
up to a whole byte:

| member | width | `type_byte_size` | bytes written | `bytes_left` after |
|---|---|---|---|---|
| `x` | 12 bits | 2 | 2 | 2 |
| `y` | 8 bits | 1 | 1 | 1 |
| `anon_bit_field_pad#2` | 4 bits | 1 | 1 | **0** |
| `anon_pad#3` | 8 bits | 1 | **0** | 0 |

The three bitfield members occupy 3 bytes but are charged 4, so the whole
4-byte budget is spent before `anon_pad#3`, and `gen_value_by_byte` returns it
unchanged — i.e. nondet. Nothing about padding *semantics* is wrong; the walk
simply cannot decompose a sub-byte layout into bytes.

**The fix** declines the struct rather than repairing the arithmetic: a struct
with any sub-byte member returns `expr2tc()`, which the caller already treats
as "bump to `__memset_impl`", whose byte-wise dereference model gets the
padding right. The existing guard at that spot was reaching for the same thing
and was dead — it tested `has_prefix(name, "bit_field_pad$")` while the
frontend mints `anon_bit_field_pad#`, so it never fired on any struct.

**Cost is not a concern, and the first measurement of it was wrong.** Forcing
the fallback with `--no-simplify` did not terminate in 10 minutes, which looked
like the fallback being unaffordable. That was the `--no-simplify` leg's own
timeout tail (R16), not `__memset_impl`: with the patch in and simplification
on, both pins verify in 0.46 s.

**Anti-vacuity.** `..._fail` asserts the object is `0x000FFFFE` and must stay
FAILED — the object really is `0x000FFFFF`, so a fix that made the read
unconstrained in the *other* direction would pass it. `..._fill` pins a
non-zero fill (`memset(&s, 0xFF, …)` giving `0xFFFFFFFF`), since a fix that
only special-cased zeroing would satisfy the other three pins. Both values are
what gcc produces. Verified pre-patch as FAILED and post-patch as SUCCESSFUL,
under Bitwuzla and Z3, with `github_732-1-1` flipping KNOWNBUG → CORE.

### M8 (cont. 9) — 2026-07-31, two more wrong tests, both under-approximations

**Result: `03_inf2` and `03_circular_reduce` are wrong tests, both fixed and
retired. Neither is a defect: each asks ESBMC for less than the property needs
and then expects the property to be found anyway. Seven of the ten are now
resolved.**

A correction to (cont. 7) first: it grouped `03_inf2` with `03_circular_reduce`
as "the two concurrency entries". `03_inf2` lives in `regression/esbmc/` and has
no threads at all — it is a `malloc` test. Only `03_circular_reduce` is
concurrent.

**`03_inf2` — the `github_1626-no-free` shape again.** Its two assertions are
*unreachable*: `st1 = st_alloc(a, b)` with `a > 0 && b > 0` takes the arm that
sets `t->z = NULL`, so `if (st1->z > 0)` is never taken. An
`__ESBMC_assert(0, …)` probe in each of the two bodies reports SUCCESSFUL, and
the same probe on the following `return` reports FAILED — so the probe fires
when it should and the bodies really are dead. What the program *does* have is
three unfreed `malloc`s, and `--memory-leak-check` reports
`forgotten memory: dynamic_1_array` (CWE-401), which is the FAILED the test
wants. Flag added, KNOWNBUG → CORE, with the leak message pinned so the test
cannot pass on some unrelated failure.

**`03_circular_reduce` — the context bound truncated the search by one switch.**
The loop variable shadows the global `i`, so `assert(i < 1)` fails exactly when
`receive` first becomes true on the second iteration, which needs
main → t1 → main → t1: **three** context switches. The test asked for
`--context-bound 2`:

| configuration | verdict |
|---|---|
| sequential simulation of that schedule | FAILED — the property is violable |
| `--context-bound 2` (as the test had it) | SUCCESSFUL |
| `--context-bound 3` | FAILED |
| `--no-por`, or no flags at all | FAILED |

So the bug is found by default and the entry never was a symex defect. Bound
corrected to 3 — the tight value, so the test still fails if a change loses a
switch — and KNOWNBUG → CORE. Worth noting for R12's file: this is
`--context-bound` behaving as designed (an under-approximation reported as
`VERIFICATION SUCCESSFUL`) biting a test inside this repo's own suite, which is
the same trap R12 records for `--no-unwinding-assertions`.

**Still open in M8.** Three unattributed — `github_2572_2`, `github_1091`,
`github_2513_6` — plus `github_732-1-1` (narrowed to bitfield layout under type
punning) and `github_248` (UNKNOWN under `--k-induction` on mutual infinite
recursion, likely incompleteness rather than a defect).

### M8 (cont. 8) — 2026-07-31, R23 fixed, and its attribution corrected

**Result: R23 is fixed. Fixing it also disproves half of what (cont. 7) said
about it — `github_162_fail` is a wrong test, not an entry R23 attributes.**

**The fix needs both ends.** (cont. 7) named the frontend's
`gen_typecast(ns, rhs, lhs.type())`, but that is only where the right operand
is narrowed. `goto_convertt::remove_assignment`, which turns the side effect
into `E1 = E1 op E2`, independently sets the operation's type from
`expr.op0().type()` — so fixing the frontend alone would still compute in E1's
type. The frontend now records clang's `getComputationResultType()` on the side
effect and casts the right operand to it; `remove_assignment` promotes E1 into
that type, builds the operation there, and converts the result back on
assignment. The `_Bool` arm is left first and the new arm made mutually
exclusive with it: `rhs.make_typecast` rewraps `rhs`, so a later
`rhs.op0()` would no longer be the operand the bool arm expects.

| probe | before | after |
|---|---|---|
| `char b = 3; int a = INT_MAX; b += a` (`--overflow-check`) | SUCCESSFUL | **FAILED** |
| same on a 3-bit bitfield | SUCCESSFUL | **FAILED** |
| `char b = 100; int a = 256; b /= a` | FAILED, "division by zero" | **SUCCESSFUL** |
| `b %= a` | FAILED | **SUCCESSFUL** |
| `b = b + a` (control) | FAILED | FAILED |
| `b = b / a` (control) | SUCCESSFUL | SUCCESSFUL |
| `int c; c += a` (control) | FAILED | FAILED |

The emitted claim for `char b; b += a` is now
`!overflow("+", (signed int)b, a)` — byte-identical to the explicit form's,
which is the property C11 6.5.16.2p3 actually asks for.

**And the correction.** (cont. 7) recorded R23 as attributing
`github_162_fail`. With the fix in, that test's claim becomes sound —
`!overflow("+", (signed int)b.a, a)` — and it *still* reports SUCCESSFUL,
correctly: its bitfield is a zero-initialised global, so the addition is
`0 + a` and cannot overflow whatever the operand types are. Initialising it
(`b.a = 3;`) makes the same program report FAILED. So the entry is a **wrong
test** — the fourth of the ten — and R23 is a genuine defect that was *found
through* it rather than one that explains it. Its expectation is corrected to
SUCCESSFUL rather than its program rewritten: the program is the historical
artefact, and `compound_assign_narrow_overflow` already pins the property the
test was reaching for. The tally in (cont. 7) is unchanged at five resolved;
only the reason for one of them moves.

### M7 (CI) — 2026-07-30, R19 pins withdrawn

**Result: the two R19 regression tests are not portable and are removed. The
reason is itself a finding — the per-claim solving order under
`--multi-property` is not stable across platforms.**

Windows CI failed on both, in opposite directions:

| test | macOS / local | Windows |
|---|---|---|
| violable claim **first** (KNOWNBUG, expects FAILED) | SUCCESSFUL — the bug | FAILED — no bug, so the KNOWNBUG "passes" its regex and the harness errors |
| violable claim **last** (CORE, expects FAILED) | FAILED — correct | SUCCESSFUL — the bug |

**R19's positional dependence inverts between platforms.** The cause is not the
solver: locally Bitwuzla and Z3 agree with each other. It is the order the claims
are *solved* in. Local Z3 4.16.0 solves the line-9 claim before the line-8 one;
Windows Z3 4.13.3 solves them in source order. The false `PASSED` follows the
order, so which of the two programs exhibits it flips with the platform.

That is a second-order observation worth keeping: **`--multi-property`'s per-claim
solving order is unstable across platforms and solver versions**, which belongs to
the R15 family of ordering instabilities and compounds R19 — a user comparing
per-claim output across machines can see different properties reported as passing.

**No portable pin exists.** An order-independent shape was attempted and does not
work: with *two* violable claims the defect does not appear at all (FAILED under
both solvers), so the trigger needs exactly one violable and one holding claim in
a particular solved order. `test.desc` matches output regexes and cannot express
"either verdict", so any pin encodes one platform's ordering. Keeping the tests
means permanently red Windows CI for a behaviour the suite cannot express.

The reproducer and the full characterisation stay in #6540 and in §9.2's R19 row;
only the two `regression/esbmc` directories are withdrawn.
### M6 (fix) — 2026-07-30, R18 fixed

**Result: the first defect this plan found *and* fixed. `get_expr_globals` now
follows the pointer chain, and the H-C4 oracle that motivated the fix validates
it.**

The one-level resolution recorded `*(*gpp) = 1` against the intermediate pointer
`gp` instead of its target `g`. Neither obvious repair works alone, which is the
part worth recording:

- **Stop at the first shared object** — does not fix it. `gp` is itself global,
  so the walk stops there and never reaches `g`.
- **Skip to the ultimate target** — loses a shared *intermediate*, so a thread
  writing the pointer itself stops being seen.

So the fix records **every** shared object along the chain: strictly additive,
which is the sound direction for a dependency relation. Objects deeper in the
chain are recorded on their own merit rather than behind the first symbol's
gate, because `int *lp = &g; int **lpp = &lp;` has no shared symbol until `g`.

| validation | result |
|---|---|
| R18 witnesses (nested-deref, local and global double pointer) | SUCCESSFUL → **FAILED** |
| controls (direct, single-deref, split-into-two-statements, integer round-trip) | unchanged |
| `unit/` | 600/600 |
| `regression/esbmc`, 1582 tests | **identical failure set**, 38 before and after |
| `regression/esbmc-unix`, 543 tests | 9 failures, all confirmed pre-existing |
| **H-C4 `--no-por`** | 258 → **259 agreed**, 0 diverged |
| **H-C4 `--state-hashing`** | 255 → **257 agreed**, 0 diverged |
| cost | 24.10 s vs 24.12 s on the concurrency suite |

**The cost gate mattered and did not bite.** §9.2's entry warned that widening the
dependency relation costs interleavings — #6480 tuned this same relation in the
opposite direction for exactly that reason — so the fix was gated on re-running
H-C4. Agreement *rose* with no new divergences, which is what repairing
over-pruning should look like, and the suite timing was unchanged.

**Mode C.** The patch adds branches, so C-Live applies. Each added branch is
exercised by the regression suite — the chain loop, the shared-object arm and the
deeper-targets loop all execute, or the witness would not flip. One guard added
defensively (`!is_pointer_type` on entry to the resolver) was **unreachable dead
instrumentation**; per the M4 (H-B1) precedent it is now a `SYMEX_INVARIANT`
stating the precondition instead of a dead arm. A formal Mode C run was **not**
performed — recorded as an outstanding gate rather than claimed.

`regression/esbmc-unix/mpor_nested_deref_race` moves KNOWNBUG → CORE.

### M8 (cont. 3) — 2026-07-30

**Result: both "probably wrong test" hypotheses tested. One was right, one was
wrong and hid a real defect — R22.**

I twice reported `github_162_fail` and `github_159_postdecrement_fail` as likely
*wrong tests*. Testing them split the pair.

**`github_162_fail` is a real defect, and my reasoning for dismissing it was
wrong.** I had argued the add could not overflow because the bitfield starts at
zero. It does not survive contact:

| program (`--overflow-check`) | verdict |
|---|---|
| `int x = 3; x += nondet_int();` | FAILED ✓ |
| `int x = 3; int a; x += a;` (uninitialised local) | FAILED ✓ — uninitialised locals *are* nondet |
| `struct { int a; } b = {3}; b.a += nondet_int();` | FAILED ✓ |
| `union { int a; } b = {3}; b.a += nondet_int();` | FAILED ✓ |
| **`struct { int a : 3; } b = {3}; b.a += nondet_int();`** | **SUCCESSFUL ✗** |
| **`union { int a : 3; }`**, and **`unsigned a : 3`** | **SUCCESSFUL ✗** |

The operand is explicitly nondet and the member starts at 3, so the addition
genuinely overflows. Only the *bitfield* loses the check — not the union, not the
sign, not the operand. Recorded as R22.

**`github_159_postdecrement_fail` is a wrong test.** ESBMC checks pointer
*dereferences*, not pointer *formation*: forming an out-of-bounds pointer
(`struct a *b = &Q[0]; b--;`) reports SUCCESSFUL, and dereferencing it reports
FAILED. The test's `(b--)->d.c` dereferences at the *old*, valid `b` and then
decrements without dereferencing, so nothing invalid is ever dereferenced.
Its expectation asks for a check outside ESBMC's model (C11 6.5.6p8 makes the
formation UB, but that is not what the tool checks). The useful action is to
re-scope or retire the test, not to "fix" anything.

**Method note.** Two dismissals in a row on the same pair, one of them wrong, is
the argument against triaging by reading. Both took three runs to settle. The
generalisable form is the one used throughout M8: build the neighbouring cases
and let the boundary say which component is at fault.

**Still open in M8.** Six unattributed wrong-verdict KNOWNBUGs, after R20 (2),
R21 (3), R22 (1), one rejected against R18 and one identified as a wrong test.

### M8 (cont. 4) — 2026-07-30

**Result: three more KNOWNBUGs classified, none of them a symex defect. Two fall
outside §2.3's scope and one rests on a premise the tool does not share. Three
remain.**

**`40_stack_64_inner_scope_true` — the premise, not the nested scope.** The test
declares two `int`s in nested scopes, comments them as 8 bytes each, and expects
`--stack-limit 16` to pass. Measuring what ESBMC actually charges:

| program (`--64`) | smallest passing `--stack-limit` |
|---|---|
| empty `main` | 8 (nothing charged) |
| `char a;` | ≤ 28 |
| `int a;` | **32** |
| `int a;` + nested `int a;` (the test) | **64** |
| three `int`s | > 80 |

So a 4-byte `int` costs 32, and the cost is linear in the number of locals.
Object size *is* tracked — a `char` is cheaper, an 80-byte array needs more than
128 — but the scale is inflated roughly eightfold. The test cannot pass at 16
whatever the nested-scope handling does, so it is not evidence of a scoping bug;
resolving it means deciding whether the per-object charge is intended. Left
unattributed rather than filed, since I did not read the accounting to find out.

**`github_1626-no-free` — C library model, not symex.** It expects
`printf("%s", *ptr)` on an empty struct to fail as `%s` scans for a terminator.
That requires modelling `printf`'s format-string semantics, which lives in the
operational model under `src/c2goto/library`, not in goto-symex. Out of §2.3's
scope.

**`github_248` — k-induction convergence, not symex.** Mutually recursive
`a()`/`b()` with an infinite loop and no assertions, under
`--k-induction --function b`; it returns UNKNOWN where the test wants
SUCCESSFUL. UNKNOWN is the honest answer from a non-converging inductive step,
and k-induction sits above the engine this plan verifies.

**Three remain unattributed:** `03_inf2`, `03_circular_reduce` (already tested
against R18 and rejected) and `github_2572_2` (`--z3 --ir`).

**Worth saying plainly about M8 as a whole.** Twelve wrong-verdict KNOWNBUGs went
in; four turned out to be real defects with reproducers (R20 ×2, R22 ×1, plus
R21 ×3 as an incompleteness), one was a wrong test, two are other subsystems, one
rests on an unshared premise, and one was tested against a candidate cause and
rejected. That distribution — a third genuine defects, a third mis-scoped or
mis-specified — is the useful output of the survey, and it is not visible from
the `KNOWNBUG` label alone.

### M8 (cont. 5) — 2026-07-30, M8 closed

**Result: the last KNOWNBUGs classified. Every wrong-verdict entry in the
goto-symex inventory now has a cause or a reason it is not one. Also a
correction: the population was 13, not the 12 quoted in earlier entries.**

**Count correction.** The survey found 16 wrong-verdict KNOWNBUGs, of which
**three** are this plan's own pins (`no_simplify_no_slice_huge_malloc`,
`mpor_nested_deref_race`, `multi_property_smt_during_symex`) — not four.
`double_assign_check_local_array` is a no-verdict entry, the `SYMEX_INVARIANT`
stop, and was miscounted with the pins. So 13 pre-existing entries needed
attribution, and the "12" in the M8 (cont.) through (cont. 4) entries is wrong.

**`03_inf2` — a wrong test.** Its two assertions sit inside
`if (st1 -> z > 0)`, and `st1` comes from `st_alloc(a, b)` with `a, b > 0`
assumed, which takes the branch setting `t -> z = NULL`. The guard is therefore
false and both assertions are unreachable, so SUCCESSFUL is right. Swapping the
call to `st_compact(st2, st1)` — `st2` is the allocation whose `z` is non-null —
makes it FAILED, confirming the assertions are live only in the other argument
order.

**`github_2572_2` — solver encoding, Tier D.** Under `--z3 --ir` it violates
`0 + f == f` (`IEEE_ADD((double)0, f) == f`, line 14) with NaN and infinity both
assumed away. The identity holds in IEEE-754 for every remaining value including
negative zero, so the counterexample is spurious — but it comes from the
integer/real encoding in `src/solvers`, which §14.3 places outside this plan.

**M8 closed.** Final disposition of the 13:

| outcome | count | entries |
|---|---|---|
| real defect, reproducer filed | 2 | R20 (#6544) ×2 |
| real defect, reproducer filed | 3 | R21 (#6545) ×3 |
| real defect, pinned unfiled | 1 | R22 |
| wrong test | 2 | `github_159_postdecrement_fail`, `03_inf2` |
| another subsystem | 3 | library model, k-induction, solver `--ir` |
| unshared premise | 1 | `40_stack_64_inner_scope_true` |
| real defect, pinned unfiled | 1 | R23 — `03_circular_reduce`, see M8 (cont. 6) |

Seven of 13 are genuine defects; five are mis-scoped, mis-specified or belong to
another subsystem. That ratio is the survey's real output: acting on "fix the
KNOWNBUGs" without triage would have spent roughly half the effort on tests that
should be rewritten or retired, or on subsystems this plan does not cover.

`03_circular_reduce` was the one loose end and is now R23, §15 M8 (cont. 6).

### M8 (cont. 6) — 2026-07-30

**Result: the last loose end is a new defect, R23 — and the more interesting one
of the pair, because no flag recovers it.**

`03_circular_reduce` was left unexplained after R18 was tested and rejected.
Reducing it produced a nine-line witness and a discriminator that names the
trigger exactly:

| branch body inside `if (receive)` | verdict |
|---|---|
| *(empty)* | FAILED ✓ |
| `other = 0;` — a different variable | FAILED ✓ |
| `receive = 1;` — same variable, guard-preserving value | FAILED ✓ |
| **`receive = 0;`** — same variable, guard-falsifying value | **SUCCESSFUL ✗** |

**The added write is not even executed on the failing schedule.** That schedule is
`i=0` reads 0 and skips the body, `main` writes 1, `i=1` reads 1 and the
assertion fires — reaching the assertion but not the write after it. So a
statement that provably does not run before the violation removes the
counterexample. The first row proves the schedule itself is explored.

**Every pruning suspect is ruled out.** `--no-por`, `--context-bound 8`,
`--state-hashing`, `--no-slice` and `--no-interval-symex-guard` all still report
SUCCESSFUL. The last was the natural suspect — the shape is exactly the
guard-variable pruning §7.4 aims H-C5 at, and `symex_goto.cpp:57-79` documents
that hazard — and it is refuted. Recorded with the mechanism unknown rather than
guessed, which is the third time in M8 that the obvious explanation did not
survive (constant propagation for R20, POR for this one, interval guards here).

**H-C5's relation would catch this; H-C5's corpus does not contain it.** The leg
swept 1360 inputs at 0 divergences. This nine-line program is not among them —
the same lesson M6 recorded for H-C4 and R18, now repeated: a clean corpus sweep
bounds nothing about programs the corpus lacks.

Pinned by `race_guard_self_clear` (KNOWNBUG) and `race_guard_other_write` (CORE),
the second so a change that stops detecting the ordinary case cannot make the
pair pass.

### M8 (cont. 7) — 2026-07-30

**Result: R23 narrowed from "some write kills it" to a three-condition signature,
and located in the interleaving set rather than the formula. Still not
root-caused.**

Splitting the guard variable from the written variable isolates the trigger:

| `t1` guards on | `t1` body writes | `main` writes | verdict |
|---|---|---|---|
| `receive` | `receive` | `receive = 1;` | **SUCCESSFUL ✗** |
| `flag` | `receive` | `flag = 1;` | FAILED ✓ |
| `receive` | `flag` | `receive = 1;` | FAILED ✓ |
| `receive` | `receive` | **`receive = 1; receive = 1;`** | **FAILED ✓** |

All three conditions are required: the guarded variable, the write to it inside
the branch, and a *single* write in `main`.

**The fourth row is the useful one.** Duplicating `main`'s write changes nothing
about what the program can do — the second assignment is idempotent — but it does
add a scheduling point, and it restores the counterexample. A defect that a
semantically-null edit repairs is a defect in *which interleavings are generated*,
not in how one is encoded. That also rules out the remaining encoding-side
explanations, on top of the flags already eliminated.

**And nothing upstream of symex differs.** Dumping `--goto-functions-only` for the
detected and missed variants gives instruction-for-instruction identical bodies
apart from the assignment target:

```
        IF !receive THEN GOTO 2
        ASSERT ... // assertion t1
        ASSIGN other=0;      <-- detected
        ASSIGN receive=0;    <-- missed
```

Same control flow, same claim (both programs generate 38 claims and report 4
properties), and in the missed variant the assertion claim is present and
reported `✓ PASSED`. So the claim is built and discharged against an interleaving
set that lacks the witness.

Root-causing this means reading how context-switch points are placed around a
write to a variable the same thread guards on. That is where the next attempt
should start, and it is left open rather than guessed at.

### M8 (cont. 8) — 2026-07-30

**Result: R23's gate identified. The assertion is provably violable, and the
interleaving cutoff that hides it is named — though the cutoff alone does not
explain the whole discriminator.**

`reachability_treet::get_next_formula` runs a thread until a context-switch point
and then calls `decide_ileave_direction`. Neither is gated by `--no-por`, which
is why disabling POR changed nothing. The blocking test is
`execution_statet::check_if_ileaves_blocked`:

```cpp
if (art1->main_thread_ended && !options.get_bool_option("deadlock-check") &&
    !options.get_bool_option("data-races-check"))
  // Don't generate further interleavings since __ESBMC_main thread has ended.
  return true;
```

`main` returns immediately after `receive = 1`, so every schedule that needs `t1`
to continue past main's exit stops being generated.

**Confirmed by bypassing the gate.** `--data-races-check` is one of the two flags
that disable it, and under it the program reports **FAILED on the assertion at
line 7** — the `assert(i < 1)` itself, not a race report. So the schedule is
reachable and the claim is violable; the default configuration simply does not
explore it. `--deadlock-check`, the other flag in the disjunction, does *not*
recover it, because it acquired its own post-main cutoff in `bb8366b002`.

**Stated honestly, this is not yet the complete story.** The `other = 0` variant
is detected under exactly the same gate and the same immediately-returning
`main`, so the cutoff cannot be the only factor — something about writing the
guarded variable inside its own branch decides whether the violation is found
before the cutoff bites. Both halves are needed for a fix, and only the first is
established.

**What this does settle** is that the counterexample is real rather than a
modelling artefact, and that the search for the second half belongs in the
interaction between cswitch-point placement and the main-ended cutoff — not in
POR, the interval domain, the slicer, state hashing or the encoding, all of which
earlier rounds eliminated.

### M8 (cont. 9) — 2026-07-30, correction

**The gate hypothesis recorded in (cont. 8) is wrong. Retracted here rather than
left in the log.**

(cont. 8) proposed `check_if_ileaves_blocked`'s `main_thread_ended` cutoff as
R23's mechanism, on the strength of `--data-races-check` recovering the
counterexample — that flag being one of the two that disable the cutoff.

**The prediction it implies fails.** If the cutoff were the cause, keeping `main`
alive past its write should recover the counterexample. It does not:

| `main` tail after `receive = 1;` | verdict |
|---|---|
| *(returns immediately)* | SUCCESSFUL |
| `dummy = 1;` | SUCCESSFUL |
| `dummy = 1; dummy = 2; dummy = 3;` | SUCCESSFUL |
| `for (int k = 0; k < 4; k++) dummy = k;` | SUCCESSFUL |

Three extra global writes, and a loop of them, give `main` both a longer lifetime
and more context-switch points, and change nothing.

**Why the earlier evidence was not conclusive.** `--data-races-check` does two
things at once: it disables the cutoff *and* instruments shared accesses, which
adds context-switch points inside `t1` around the very variable at issue. The run
could not distinguish them, and I attributed the recovery to the gate. The
control that would have caught this — vary the gate without varying the
instrumentation — is exactly the tail experiment above, and it belonged in
(cont. 8).

**What survives.** The counterexample is real: under `--data-races-check` the
violated property is the `assert(i < 1)` at line 7, not a race report. So R23 is
a genuine incompleteness in the default configuration and not a modelling
artefact. Everything else about the mechanism is open, with POR, the interval
domain, the slicer, state hashing, the encoding *and now* the main-ended cutoff
all eliminated.

**Method note.** Fourth mechanism proposed and refuted for M8's findings —
constant propagation for R20, POR and interval guards for R23, now this one. The
recurring error is accepting a flag that recovers a counterexample as evidence for
*why*, when the flag changes more than one thing. A flag is a valid probe only
when its effects are separable, and confirming that separation is the step to add.

### M8 (cont. 10) — 2026-07-30

**Result: R23's divergence point located by instrumenting the scheduler. The
detected and missed variants take identical scheduling decisions until one
point, where the missed variant switches away from `t1` after a single loop
iteration.**

There is no debug channel for the reachability tree — `src/goto-symex` logs only
`goto-trace`, `rename`, `slice` and `ssa` — so this needed temporary
instrumentation in `reachability_treet::get_next_formula`, logging every
`decide_ileave_direction` result as `from → to` with the source line. The patch
was local only and is reverted; it is described here so the measurement can be
repeated.

| decision | `other = 0` (detected) | `receive = 0` (missed) |
|---|---|---|
| 1–3 | identical | identical |
| 4 | `1→1` at line 7 | `1→1` at line 7 |
| 5 | `1→1` at line 6 | `1→1` at line 6 |
| **6** | `1→1` at line 7 — **second iteration** | **`1→0` at line 6 — switches away** |
| 7 | `1→1` at line 6 | `0→1` at line 10 |
| 8 | `1→0` | — |
| total decisions | 8 | 7 |

Line 6 is the `for` header and line 7 the guarded body, so in the detected
variant `t1` is allowed to run through *both* loop iterations, which is exactly
what the racy schedule needs — read 0 at `i=0`, `main` writes, read 1 at `i=1`.
In the missed variant the scheduler leaves `t1` after the first iteration and
never returns to it in a state where the second read can see the write.

**What this does and does not establish.** It locates *where* the exploration
diverges — the decision at the loop header after the first iteration — and
confirms the cause is the set of generated interleavings rather than the
encoding, which the duplicate-write result in (cont. 7) already implied. It does
**not** yet say why that decision differs, and the honest candidates are
`dfs_explore_thread`'s per-frame `mark_explored` bookkeeping and the extra
context-switch point the guarded write introduces. Distinguishing them means
logging scheduler-frame state alongside the decision, which is the next step.

Recorded rather than pushed further because the remaining question is a
scheduler-internals investigation, not a property this plan's harnesses can
settle.

### M8 (cont. 11) — 2026-07-30

**Result: R23 narrowed to context-switch-point generation, and the DFS
bookkeeping candidate eliminated. `t1`'s second loop iteration produces no
scheduling decision at all in the missed variant.**

(cont. 10) left two candidates: `dfs_explore_thread`'s per-frame
`mark_explored`, or the extra context-switch point the guarded write introduces.
Logging each candidate thread's viability *and* its frame-explored bit inside
`decide_ileave_direction` separates them. Both runs are identical for ten
decisions, then:

| | `other = 0` (detected) | `receive = 0` (missed) |
|---|---|---|
| decision 11 | `tid=1 viable=true already_explored=false → schedulable` at **line 7** | `tid=1 viable=false already_explored=false` at **line 245** |

**`already_explored` is `false` on both sides, so the DFS bookkeeping is not the
cause.** What differs is where the active thread *is*: in the detected variant
the scheduler is offered a decision at line 7, the guarded body on the second
iteration; in the missed variant `t1` has already run to completion and sits in
the pthread trampoline (`pthread_lib.c:245`).

Scheduling decisions are only taken at context-switch points, so `t1` ran its
**entire second loop iteration without registering one**. That is precisely why
`main`'s write cannot be interleaved between the two guard reads, and it explains
every earlier observation: the empty body and the different-variable body both
keep the second read's switch point, and duplicating `main`'s write supplies an
extra point from the other side instead.

**Where this leaves R23.** The remaining question is narrow and well-posed: why
does the second read of `receive` register a context-switch point when the branch
body writes `other`, but not when it writes `receive`? That is a question about
`analyze_read`/`analyze_assign` and the `vars_map` / `is_global` bookkeeping in
`get_expr_globals` — the same function R18 was fixed in — rather than about POR,
the DFS, the encoding or the solver, all now eliminated.

Instrumentation was local only and is reverted; both measurements are described
here so they can be repeated without rediscovering the approach.

### M8 (cont. 12) — 2026-07-30, R23 investigation halted

**Result: the divergence is visible at the level of individual accesses, but the
fifth mechanism hypothesis is also refuted. Halting the investigation here.**

Instrumenting `analyze_read` to log every access and its resolved globals gives
traces that are identical for fourteen accesses and then split exactly once:

| | `other = 0` (detected) | `receive = 0` (missed) |
|---|---|---|
| access 15 | `RD line=7 n=1 [c:@receive]` | `RD-SKIP line=7 guard_false=true` |

So in the missed variant the second guard read is not analysed at all, because
`analyze_read` returns early when the active state's guard is false
(`execution_state.cpp:811`). No global is recorded, no context-switch point is
registered, and `t1` runs to completion — which matches the scheduler trace in
(cont. 11) exactly.

**That is a symptom, not the cause.** Deleting the `guard.is_false()` clause from
`analyze_read` and rebuilding leaves the verdict **unchanged** (still
SUCCESSFUL). The read then registers, and the counterexample still does not
appear. So the false path guard at that point is a consequence of how the state
evolved, not the thing suppressing the interleaving.

**Halted.** Five hypotheses have now been proposed and refuted for this finding —
POR, interval-domain guard pruning, the `main_thread_ended` cutoff,
`dfs_explore_thread`'s frame bookkeeping, and now `analyze_read`'s guard-false
early return. Each round cost a build and a measurement, and the returns are
diminishing: what remains is understanding why the state guard is false on the
path that should be live, which is a symbolic-execution question about guard and
path management rather than about scheduling, and is better started fresh with
that framing than continued as a sixth probe from the outside.

**What R23 has, for whoever picks it up.** A nine-line reproducer; a four-row
discriminator isolating the trigger to writing the guard variable inside its own
branch; proof the counterexample is real (`--data-races-check` reports the
assertion itself); the exact divergent access and scheduling decision; and five
eliminated mechanisms. All of it is in #6558 apart from this last round.

### M9 (H-B6) — 2026-08-04, I9 discharged

H-B6 was the last Tier-B row never run. `unit/goto-symex/value_set_merge.test.cpp`
runs it on the real engine: three end-to-end programs whose joins give one global
pointer two targets, plus two cases exercising `value_sett::make_union` directly.
All five pass, and the assertions name the objects (`c:@a`, `c:@b`) rather than
counting them — a global pointer's map already holds its zero-initialiser, so a
cardinality of two is reached without any merge occurring, and an earlier
count-based version of these cases passed without ever inspecting a target.

**The verdict rests on separating two mutants, which is the substance of this
entry.** Deleting the `make_union` call from `merge_value_sets` leaves all five
cases green. Replacing it with an intersection fails three of them. Both mutants
were built and run; the second is I9's actual content, so I9 is discharged and
the surviving deletion mutant is not evidence against the harness.

Why deletion cannot be caught here, from instrumenting the call on the
`early_exit` program (an `if` arm leaving by its own `goto`, so the arms reach
the join by different routes): the union arm runs three times and reports
`changed == false` every time, and the `guard.is_false()` replacement arm above
it — the only arm that can drop entries — is never taken. Guarded assignment
*adds* to a pointer's object map rather than replacing it, and `cur_state`'s
value set is never rewound when a branch is abandoned, so both targets are
present before any join runs. The union is therefore redundant at every join
reachable at this tier, and is load-bearing only against a future change making
value sets path-sensitive. This also answers, negatively, the question the
harness's first draft left open — that a shape whose arms diverge at the join
would make the merge observable. `early_exit` is that shape, and it does not.

**Not covered, and deliberately.** `make_union`'s `keepnew` parameter decides
whether an entry present only in the source survives; `merge_value_sets` passes
`true`, but `value_set_domaint::merge` — the static analysis, outside
goto-symex — passes the caller's choice, and with `false` an entry that is
neither a `value_set::dynamic_object` nor `value_set::return_value` is dropped
(`value_set.cpp:133-149`). That is a documented asymmetry in a different
subsystem, not an I9 violation, and no case here constrains it.

R9's three "sound over-approximation" claims remain open: H-B6 checks that a
merge does not shrink the set, not that a *deliberate* narrowing elsewhere keeps
only `unknown`/`invalid` entries, as §14 already records.

### M9 (H-B7) — 2026-08-04, the assumption register audited

H-B7 is not a harness so much as a pass over §7.3, whose rule is that a row may
not be closed without a Tier-B discharge or a reviewed waiver. Seven rows; the
audit closes three, and the interesting part is that only one of them needed new
code.

**Already discharged, cited rather than rebuilt.** The I2 key-stability row
(H-A1/H-A9) is asserted by `renaming.test.cpp`'s "make_assignment publishes a
fresh increasing L2 index", which checks that the entry `coveredinbees` updates
is the one keyed by the caller's key across five successive publications — the
row was written before that test existed and was never revisited. H-A2's
overlap row was already marked "by construction".

**New: H-A4's shape row**, in `unit/goto-symex/assumption_discharge.test.cpp`.
The assumption reads "every `with2t` store the slicer elides has a `symbol2t`
source and constant index", which the guard at `slice.cpp:249-254` makes true of
whatever it admits — so the check that carries information is over the shapes it
*excludes*, which is what §7.3 asked for. Four cases: the assumption checked on
every elided store of a program where the elision demonstrably fires; a census
showing symbolic-index stores never qualify; a control showing constant-index
stores do; and the one worth keeping —

> **A struct member store must never reach that branch.** `symex_assign` spells
> it `s' == s WITH ["f" := v]` with a `constant_string2t` field
> (`symex_assign.cpp:958-970`), so `is_constant_int2t(update_field)` excludes it
> today. It matters because `index_reads`, the read-set the elision consults, is
> populated *only* from `index2t` reads (`slice.cpp:104-118`): a member read is a
> `member2t` and records nothing. A member store that qualified would find its
> field "never read" and be dropped as dead. The unsoundness would arrive
> through a change to how member updates are spelled — a change no one would
> file under "slicer" — which is exactly the kind of coupling a register row is
> for.

An anti-vacuity guard earned its place while writing this: the first version of
the elision program read the array through its return value, and every store was
removed wholesale by `ignore` without the branch firing at all, so
`REQUIRE(elided > 0)` failed rather than the case passing empty.

**Sharpened, not closed.** H-A6's row cited R11 as an open risk; R11 became
**R18** and was fixed by **#6550**, so the row is refuted-and-fixed rather than
discharged — pointer chains are now followed, but no harness asserts
completeness over every access shape, and the row stays open in that weaker
form. H-A2's guard-algebra row remains a cross-document dependency on the irep2
plan.

**The live residual is H-A8** — closed by the next entry — and the audit gives it
a consequence it did not have. The balance of `push_ctx`/`pop_ctx` rests on one explicit call —
`targ->push_ctx()` at `reachability_tree.cpp:339`, commented "Start with a depth
of 1" — pairing with `~dfs_execution_statet`'s pop, since the initial execution
state is constructed rather than cloned and so has no push of its own. Both are
conditional on `--smt-during-symex`. If that pairing ever breaks, the failure is
not a diagnostic: `runtime_encoded_equationt::pop_ctx` takes
`scoped_end_points.back()` unchecked, on a list its constructor leaves empty
(`symex_target_equation.cpp:527-537, 596-609`). Checking this at Tier B needs a
real `runtime_encoded_equationt` over a real `smt_convt` — §6.1's no-doubles rule
forbids a counting subclass standing in for the equation — which is the next
piece of work rather than a gap in this one.

### M9 (H-A8) — 2026-08-04, the last register row closes

`unit/goto-symex/context_stack.test.cpp` drives a real `runtime_encoded_equationt`
over a real `smt_convt` from `create_solver`, per §6.1: a counting subclass would
be a double, and would not exercise the stack at issue. Three cases, and the
first exists because the obvious way to write this test measures nothing.

**The template is not the equation.** `setup_for_new_explore` *clones* the target
it was given and pushes on the clone (`reachability_tree.cpp:330-339`,
`symex_target_equation.cpp:633-645`), so the object the caller constructed —
the one `bmc.cpp:143-152` builds and the one a test naturally holds — stays at
depth 0 for the whole run. The balance has to be read off the equation the
exploration returns in its `symex_resultt`. The first draft of this file
asserted on the template and reported an imbalance that was purely its own.

**The balance holds, and its shape is not what the row implied.** One push at
setup, one per clone, one pop per destruction; the initial state is destroyed
like any other, so an *exhausted* exploration lands on **0**, not on the setup
push. That push is exactly the partner for the initial state's own pop — the
state is constructed rather than cloned, so it has no push of its own. On
`TWO_WRITERS` the exploration runs 49 interleavings (the same count
`mpor.test.cpp` reports) and reaches depth 9 before returning to 0. A second
draft asserted the exploration ends at depth 1 and failed at 7, which is not an
imbalance either: it stopped at a 32-interleaving cap, so the remaining depth
was the live DFS stack. Only an exhausted exploration says anything, and the
case now requires exhaustion before it reads the depth.

**Mutation.** Deleting `targ->push_ctx()` fails the sequential case (depth 0
where 1 is required) and then **SIGSEGVs** — `pop_ctx` taking
`scoped_end_points.back()` on the empty list, which is the failure mode
§7.3's row was given on inspection in the previous entry and is now observed.
That is also why this file is allowed to fail by crashing: with the pairing
broken there is no diagnostic to produce.

With this row closed, §7.3 has no open assumption backed by a live harness:
H-A2's guard algebra remains a cross-document dependency on the irep2 plan, and
H-A6 stays refuted-and-fixed (R18/#6550) rather than discharged.

### M9 (R9) — 2026-08-04, two of three approximations pinned

R9 names three places where a comment argues an approximation is sound and
nothing checks it. Verifying the *arguments* is not on the table at Tier B; what
is, is stating each as a predicate over the produced equation, so a change that
reverses the direction fails here rather than in a verdict months later.
`unit/goto-symex/overapproximation.test.cpp`, four cases, both mutation-checked.

**Claim 2, the non-scalar uninterpreted-function fallback.** The comment says
the fallback "drops only the functional-congruence constraint … never adding
behaviour, and the body is still discarded". Two of those three are observable:
a pointer argument yields no `uninterpreted_func2t` anywhere in the equation
(the scalar program is the control — it yields two), and the discarded body's
write to a global never appears. The body check needed a correction that is
worth recording, because the first version of it was wrong in a way that reads
as a defect: asserting "no assignment to `side`" *fails*, since every global
carries its zero-initialiser. The check is `assignments_to(eq, "c:@side") == 1`
— the initialiser and nothing else. A count of two would be the discarded body
running.

**Claim 3, the function-pointer target filter.** Two directions, each with its
own case and its own mutant:

- An incompatible-arity candidate is dropped: `one`'s body appears in the
  equation, `two`'s does not. Disabling the filter (`if (false)`) fails exactly
  this case, so it is the filter doing the work and not the value set.
- A filter that would empty the list keeps it: with *every* candidate
  incompatible, the call must still dispatch. Deleting the `!compatible.empty()`
  guard fails exactly this case. The asymmetry is the point — a wrong-arity
  dispatch is a spurious counterexample, a dispatch to nothing at all is a
  missed one, and only the second direction is unsound.

**Programs that do not reach the branch.** The first draft gave both
function-pointer cases an array of function pointers indexed by a nondet, on the
assumption that the value set would list both elements. It does not: `p`'s entry
comes back without candidates, the call is skipped by the open-world path at
`symex_function.cpp:795-804`, and both cases pass or fail for reasons unrelated
to the filter. A direct `if (nondet) p = f; else p = g;` gives the two-candidate
set the claim is about. Worth remembering for any harness that needs a
multi-target function pointer.

**Claim 1 stays open, but scoped.** The value-set filter after a pointer havoc
(`symex_assign.cpp:554-576`) drops `unknown`/`invalid` entries from the restored
set. Its guard requires `inductive_step`, a nondet pointer side-effect,
`--add-symex-value-sets`, *and* `pc->inductive_step_instruction` — a flag only
the k-induction goto transform sets, so no `goto_factory` program reaches it and
Tier B cannot see the branch at all. It needs either a k-induction-aware
fixture or a Tier-C leg over the corpus that already uses the flag pair. Noting
also that this one is a *narrowing*, unlike the other two: it removes candidates
rather than constraints, so "never adding behaviour" is not the direction to
check — the question is whether the dropped `unknown` could have been the real
target, which is why it was the one left unproven.

### M9 (R9 cont.) — 2026-08-05, claim 1 pinned; the reachability claim was wrong

The entry above says Tier B "cannot see the branch at all". That is false, and
the correction is the cheap half of this one: `goto_k_induction` is a **free
function** (`goto_k_induction.h:20`) and `gotoalgorithms` is already linked into
every `unit/goto-symex` target. `symex_run::inductive_step_equation` runs
`remove_no_op` then `goto_k_induction` over a `goto_factory` program before
`setup_for_new_explore()`, with `inductive-step` and `add-symex-value-sets` set.
Instrumenting the site confirms arrival rather than inferring it. No Tier-C leg
was needed; the row was closed on inspection of the *option*, not of the call
graph.

**Getting a set worth filtering is the part that needs care.** The pre-havoc
map must mix a concrete candidate with a sink, which needs an *external*
function to supply the sink: `p = &a` on one arm, `p = ext()` on the other, with
the loop writing `p` so the transform havocs it. A first attempt whose pointer
had a single concrete target reached the branch with `pre map size=1` and
filtered nothing — passing for reasons unrelated to the claim.

**Two directions, two cases, three mutants.** The first case is the claim
itself: the sink is dropped and the concrete candidate is not. It is separated
by *both* one-sided mutants — keeping the sinks (`if (false && …)`) and keeping
only the sinks (inverting the test) each fail it.

The second case is the one the first entry did not anticipate, and it is where
the real asymmetry lives. `filtered` is installed only `if (!filtered.empty())`,
and on a program whose every entry is a sink that guard is the only thing
between `p` and an *empty* target set. Deleting it costs, on a four-iteration
loop, exactly one `dereference failure: invalid pointer` and one
`dereference failure: Incorrect alignment` — four checks become three, while all
40 assignments and every LHS name survive unchanged. A dereference simply stops
being verified, and nothing in the equation says so. That is the same
missed-bug direction as claim 3's function-pointer filter, and it makes the
narrowing's real risk concrete: not that a dropped `unknown` was the true
target, but that dropping *all* candidates removes the properties.

**A harness bug worth recording, because it inverted a verdict.** The sink
detector first scanned `step.rhs` only, and under that version the
keep-only-the-sinks mutant *passed* — the sink reaches the equation through
`lhs` and `guard` as well. A one-sided scan reads exactly like a discharged
claim. Relatedly the assertions name the property text rather than totalling
asserts: a bulk count cannot say *which* check went missing, and here that is
the whole content. A differential pin against a concrete-target twin was tried
first and abandoned — the twin carries 1 assertion to the sink program's 9, so
the two are not comparable.

With this, R9's three claims are all pinned and §7.3 has no row left open
behind a reachability argument.

### M9 (G-remeasure) — 2026-08-05, §13.2 re-run; WI-1, WI-2 and WI-3 are done

Appendix C says to re-run §13.2's figures before citing them. Doing so retires
§13.6's whole critical path: **all seven probes now pass**, so **WI-1, WI-2 and
WI-3 are closed** — carried as "not started" in every milestone entry since M0,
and closed by other people's work in the interim rather than by this plan.
`<shared_mutex>` (G2) is simply present in `src/cpp/library/`; G1 and G7 were
closed by **#6631**; G3, G4, G5 and G6 all parse. Nothing in §13.6's first three
rows remains to do, and no one had re-measured to notice.

**Two probe defects, both of which produced a wrong verdict before being
caught.** They are recorded because each one reads exactly like a finding about
ESBMC, and neither is.

1. *Grepping for `error:`.* The first sweep matched
   `runtime_error::~runtime_error` inside the `--parse-tree-only` AST dump and
   reported G4 and G5 as failing. The reliable criterion is `PARSING ERROR` or
   the exit code. Appendix C's `probe()` helper has this flaw.
2. *Probing a C++23 name at `--std c++20`.* This entry first recorded G7 as the
   one gap still open. It is not: `std::unreachable` is modelled at
   `src/cpp/library/utility:285`, correctly gated on `__cplusplus >= 202302L`,
   and closed together with G1 by **#6631** on 2026-08-02 — five days after M0
   measured them, so both were real gaps when the table was written. At
   `--std c++23` every probe passes. The lesson generalises: **the probe's
   `--std` must be at least the standard that introduced the name**, or the OM
   is blamed for the harness's setting.

**The payoff measurement, and the new blocker.** G2 was called "the first-order
blocker … it stops *any* file that reaches `irep_idt`". That is now testable
rather than projected: `#include <goto-symex/renaming.h>` gets to exactly **one**
error, and it is not a missing STL facility. `irept` declares
`typedef std::map<irep_idt, irept> named_subt` (`irep.h:41`) — a `std::map`
naming `irept` as its `mapped_type` from inside `irept`'s own definition — and
the OM's `map` instantiates the node eagerly: `field has incomplete type
'mapped_type' (aka 'irept')`. Recorded as **G9**.

G9 is worth stating precisely because the obvious reading ("the OM's `map` is
broken") is wrong. `std::vector<irept>` on the *previous line* parses, and the
difference is the standard's: [container.requirements.general] extends
incomplete-type support to `vector`, `list` and `forward_list` only (N4510,
adopted for C++17). `std::map` with an incomplete `mapped_type` is ill-formed,
so libstdc++ accepting `named_subt` is a QoI extension. Closing G9 therefore
means *choosing* to match that extension in the OM, or changing `named_subt`
itself — an ESBMC-wide change, not an operational-model one.

This does not move §13.3's conclusion: parsing one header was never the same as
verifying a translation unit, and the `immer`/`irep2` tractability wall stands
untouched. What it does move is the **Tier-B′ pilot (WI-4)** from "blocked on a
missing header" to "blocked on one identified, characterised incompatibility."

### M9 (R6) — 2026-08-05, the collision is observed; the witness is not

R6 has stood as "mechanism pinned, no witness" since M6: `current_hashes` is
keyed by the **L0** name, so two states differing only in the L1 activation of a
recursive local were *argued* to fingerprint identically. That argument is now
**observed** rather than read off the source.

Instrumenting `check_for_hash_collision` to record a per-thread call-stack-depth
signature alongside each hash, and running a program whose recursive local holds
the same value at every depth, prints exactly one line:

```
R6COLLIDE recorded_depths=3,5, current_depths=3,6,
```

Two states with equal fingerprints and **different call depths**, pruning one
against the other. That is R6's precondition, reproduced on a concrete input.
`generate_hash()` mixes the L2 value hashes with each thread's
`pc->location_number` and nothing else, so depth cannot enter it; the collision
is structural, not a hash accident.

**The verdict does not flip, and that is the honest state of R6.** Two
constructions were tried and both report `VERIFICATION FAILED` under
`--state-hashing` and without it:

- a recursive worker reached at two depths by a nondet branch, with an observer
  asserting on the post-unwind counter;
- the same with the observable narrowed to a one-step window that only the
  deeper unwind opens.

Pruning is real on both — symex drops from 178 assignments to 92 on the first —
but the assertion stays reachable through interleavings the prune does not
touch. That is the gap between *a collision occurs* and *the bug lives only
behind the collided state*, and it is the whole difficulty: the pruned edge
removes a schedule, not a sequential path, so a witness needs a property
violable **only** in a schedule that the collision removes. Narrowing the window
is not sufficient, because the surviving schedules re-open it.

R6 therefore moves from "mechanism pinned by inspection" to "mechanism observed,
soundness consequence still unwitnessed" — a smaller step than a witness, and
the two failed constructions are recorded so the next attempt does not repeat
them. Severity is unchanged and still bounded by `--state-hashing` being opt-in.

**2026-08-06 — the collision's shape, and why the witness resists.**
Re-instrumenting the prune to print the *whole* state signature — per-thread
call depth **and** program counter — rather than depth alone gives the pair
exactly:

```
R6PRUNE kept=[3@454 5@826]  pruned=[3@454 6@826]
```

Both states sit at the **same two program counters**. The only difference is one
extra frame on the worker. That is the collision R6 predicts, and it is now
pinned to the instruction rather than merely to a depth pair.

It also explains the failed constructions structurally, which the earlier
"narrowing the window is not sufficient" note did not. The kept and pruned
states resume into the *same code at the same pc*; they differ only in how many
times that continuation will repeat as the stack unwinds. So any property
distinguishing them can only be evaluated **after** the unwind completes — by
which point the surviving schedules have converged on the same values, and the
assertion is reachable through one of them. A witness therefore needs a property
that is observable *during* the unwind and whose truth depends on the remaining
frame count, which is a much narrower target than "make the bug live behind the
pruned state".

Still not witnessed, and no further speculative programs were tried: the two
recorded failures plus this structural reason are more useful to the next
attempt than a third variant that also does not flip.

### M9 (R10) — 2026-08-05, the low-severity row that was not benign

R10 read "no current default-construction site was found", which invited leaving
it. Writing the site the row hypothesises settles it: with the original
`name_record() = default`, a test that does nothing but default-construct two
records and compare them **traps** — `Trace/BPT trap: 5`, exit 133 — rather than
passing on plausible garbage. The row's "latent" is accurate only in that no
*shipped* path constructs one; the UB itself is immediate and observable.

**The fix is not just four initialisers.** `compare()` short-circuits on `hash`
before it looks at any field, so a default-constructed record needs a hash
*consistent with* its fields, not merely a defined one. Zeroing all five would
satisfy the compiler and still be wrong: a record built from an equivalent L0
symbol hashes to something non-zero, so the two would compare unequal while
being field-for-field identical. The fix therefore factors the computation into
a private `compute_hash()` that both constructors call, which makes "hash is a
pure function of the other four" a property of the class rather than of one
constructor.

That distinction is what the harness checks, and it is what separates the
mutants. Dropping the `compute_hash()` call from the default constructor — the
shape a reviewer would most plausibly accept — leaves `hash` at 0 while the
fields are correct, and fails on
`from_symbol.hash == a.hash` (`706246307815962 == 0`). The equality-only
assertions do not catch it: two default records still compare equal to each
other. Only the cross-check against a symbol-built record does.

Regression scope: 657 unit tests pass. `regression/esbmc-unix` has four
pre-existing macOS failures (`04_valgrind`, `error`, `error2`,
`unsupported_extensions`); the set is byte-identical with the change reverted
and re-applied, so none is attributable here.

### M9 (H-A6) — 2026-08-05, the census that found R29

H-A6's row has read "no harness asserts completeness for every access shape"
since M6, which is the kind of sentence that survives indefinitely because it
describes an absence. Enumerating the shapes takes about an hour and settles it.

**Method.** Twenty-one two-thread programs on the template `#6550` left behind:
a writer reaching a shared object through one access shape, `main` reaching the
same object directly, and an assertion the race violates. Each is run twice —
default (MPOR on) and `--no-por`. `--no-por` is the reference: the race is real
in every program, so any shape reporting SUCCESSFUL by default has had its
interleaving pruned. No oracle beyond the metamorphic pair is needed.

**Sixteen shapes pass and five do not.** Direct writes, single/double/triple
pointer chains, array elements (constant, symbolic, via pointer), struct
members, arrow, nested members, arrays of structs, member arrays, pointer
arithmetic and union members are all recorded correctly. The five that are not
share one property — **the pointer is held in an aggregate**:

| Shape | Write | MPOR | `--no-por` |
|---|---|---|---|
| struct member | `*(s.p) = 1` | SUCCESSFUL | FAILED |
| arrow | `*(sp->p) = 1` | SUCCESSFUL | FAILED |
| array element | `*(pa[0]) = 1` | SUCCESSFUL | FAILED |
| nested struct | `*(o.in.p) = 1` | SUCCESSFUL | FAILED |
| union member | `*(u.p) = 1` | SUCCESSFUL | FAILED |
| **local copy** | `int *lp = s.p; *lp = 1` | **FAILED** | FAILED |

The last row is what makes this precise rather than suggestive. It differs from
the first only by copying the pointer into a local before dereferencing it, and
that copy restores detection — so the gate is **syntactic**. `get_expr_globals`
resolves pointer chains only under `if (is_symbol2t(expr))`, and `s.p` is a
`member2t`. Recorded as **R29**, dual-solver confirmed under Bitwuzla and Z3.

**R29 is R18 with the same shape one level out.** #6550 taught the resolution to
follow a chain of *symbols*; nobody asked what happens when the pointer is not
spelled as a symbol at all. That is the value of enumerating rather than
reasoning: the fix's own regression test (`mpor_nested_deref_race`) passes, and
would have gone on passing.

Pinned as `regression/esbmc-unix/mpor_aggregate_ptr_race` (KNOWNBUG, stating the
verdict the fix must produce) with `..._local` as a CORE control, so the pair
fails if either the defect is fixed or the working shape regresses. Not fixed
here: generalising the resolution to `member2t`/`index2t` widens what MPOR
treats as conflicting, which needs its own soundness argument and a Mode C pass
rather than being appended to a census.

### M9 (R15) — 2026-08-06, determinism becomes literal

R15's remedy was already written down — reset both counters in
`setup_for_new_explore`, never in the `execution_statet` constructor, which the
reachability tree copies per interleaving and where a reset would mint
*colliding* names. Applying it as prescribed is the whole fix:
`execution_statet::reset_dynamic_counter()` and
`dereferencet::reset_object_counter()`, called once per exploration.

**Two counters need two mutants, and the first version of this only had one.**
Dropping the `dynamic_counter` reset fails the heap case immediately. Dropping
the `invalid_counter` reset failed *nothing*: `symex::invalid_object` is minted
only when a dereference cannot be resolved, and no case in the file created one.
The two resets were pinned by a single test that exercised one of them. The file
now carries a case whose pointer comes from an external function, so the
unresolvable dereference mints the object and the second reset is separated too.
This is the same lesson as M9 (R9)'s `rhs`-only scan: a harness that covers half
the mechanism reports a full discharge.

**The old pin is inverted, not deleted.** The case previously asserted
`first != second` — it pinned the leak, and its own comment said to delete it
once the counters reset. Asserting `first == second` instead keeps the coverage
and makes a regression *flip* the case rather than silently weaken the file. The
canonicalising comparator stays, because it localises a failure: a diff that
survives normalisation is a different defect from one that does not.

**A prediction that did not hold.** The row warned to "expect churn in
`test.desc` files whose expected output names a dynamic object; run the full
corpus before landing." No `test.desc` in the corpus matches `dynamic_[0-9]+` or
`invalid_object[0-9]+` — nothing pinned the numbering, so there was nothing to
churn. Worth recording because the warning would otherwise be re-inherited by
the next person to touch object naming.

Objective 7 said equations "must produce byte-identical equations", which M4
recorded as unachievable as stated. It is now achievable and asserted strictly;
the objective's wording is literal rather than aspirational. 658 unit tests
pass. Two interval-analysis cases timed out on the first `-j8` run and pass in
13.6 s isolated — machine load, not this change.

### M9 (R29 fix) — 2026-08-06, three shapes of five, and why the other two differ

The census entry above proposed generalising the resolution to
`member2t`/`index2t`. Instrumenting `analyze_assign` first is what made the fix
small: the missed write arrives as `dereference(member(s, p))` and the working
one as `dereference(symbol(lp))`, so the gate is on the *dereference operand*,
not on the assignment. And `resolve_pointer_target` was already general — its
only precondition is `is_pointer_type`, not `is_symbol2t` — so the fix is one
arm that hands it the operand the `is_symbol2t` path never sees. The operand
walk still runs afterwards: recording the aggregate *and* the target only makes
MPOR more conservative, which is the safe direction.

**Three of the five shapes close.** Array element (`*(pa[0])`), arrow
(`*(sp->p)`) and union member (`*(u.p)`) now report FAILED by default, matching
`--no-por`; pinned CORE as `mpor_aggregate_ptr_race_{array,arrow,union}`.

**The two that remain are a different defect, and the probe says so.** For
`*(s.p)` and `*(o.in.p)`, `resolve_pointer_target` returns **nil**:
`R29FIX ptr=member nil=1 to_global=0`, against
`R29FIX ptr=index nil=0 to_global=1` for the array shape that works.

*Corrected 2026-08-06 — the first version of this paragraph said "the value set
has no entry for a `member2t` over a struct symbol". That is false, and the
correction matters because it moves the defect to another subsystem.*
`--show-symex-value-sets` on the failing program prints
`c:@s.p = { <g, 0, 1, signed int> }`: the entry is there. Instrumenting
`resolve_pointer_target` at the lookup shows where it is lost —

```
STRUCT   R29RES in=member renamed=member dest=0
UNION    R29RES in=member renamed=member dest=1
```

Both stay a `member2t` through renaming, and `get_reference_set` returns **zero**
objects for the struct while returning one for the union spelling of the same
program. The two take different arms of `get_value_set_rec`'s `member2t` case
(`value_set.cpp:246-268`): a struct recurses once on the named field, a union
iterates every member name — and the single-field recursion is the one that
comes back empty. Why is a `src/pointer-analysis` question, which **§14 item 2
places outside this plan**: goto-symex *consumes* `value_sett`, and its
correctness is a separate obligation. Recorded here, not chased, and worth its
own issue against the pointer analysis rather than against MPOR.

*Chased and closed, 2026-08-12 — see §15 M9 (R29 residual). The arm-asymmetry
reading above is the symptom, not the cause: both arms recurse to the same
place, and the object is lost one level further down, in the constant-expression
case.*

Regression scope: 568/572 `esbmc-unix` pass, the four failures being the
pre-existing macOS set (`04_valgrind`, `error`, `error2`,
`unsupported_extensions`) confirmed identical before this change; 658 unit tests
pass. The new arm is reachable — the three flipped shapes exercise it — which
discharges C-Live's obligation informally; a formal Mode C pass has not been run.

### M9 (R4) — 2026-08-06, swept for a miss; none found

R4 says eight `*ns.lookup(...)` dereferences are unchecked and a miss is a
SIGSEGV mid-verification, naming `phi_function`'s site as the most exposed
because it filters only two name prefixes before looking up an arbitrary merged
variable. The row has stood since M0 with no witness either way, so the question
worth answering first is whether a miss is reachable at all.

**Method.** Instrument the three goto-symex sites (`symex_goto.cpp:433`,
`symex_function.cpp:159`, `symex_valid_object.cpp:47`) to *log* a null lookup
rather than dereference it, then run the corpus. Logging rather than asserting
matters: an assert would stop at the first miss and say nothing about how many
there are, and a crash is what the row already predicts.

**Result: 352 CORE inputs, zero misses** — 261 from `regression/esbmc`, 91 from
`regression/esbmc-unix`. The `phi_function` site in particular is reached
constantly and never with a name absent from the namespace.

**What this does and does not establish.** It does not make the dereferences
safe: the sites remain unchecked, `namespacet::lookup` still returns `nullptr`
on a miss, and `renaming.cpp:15-21` checks its own lookup, so the codebase is
inconsistent about it. What it does is move R4 from "a crash waiting to happen"
to "no input in the corpus reaches it", which changes the remedy's cost/benefit:
a guard at each site would be **defensive code with no reachable witness**, and
§14 item 8 has just recorded that C-Live cannot be discharged on `src/**` while
the empirical witness is the only substitute. A guard nobody can show reachable
is exactly the dead-code candidate the coverage rule says to report rather than
add. R4 therefore stays open as a *robustness* item, not a defect with a
reproducer, and any fix should say plainly that its branches are unwitnessed.

### M9 (R8) — 2026-08-06, stack lifetime is checked, just not here

R8 reads that `is_valid_object` returns false for every non-static, non-dynamic
symbol, that stack-object validity is therefore "not modelled", and that the net
effect on stack-lifetime bugs is a **missed-bug** direction. The first two
clauses are accurate. **The third is false**, and three programs settle it:

| program | shape | verdict |
|---|---|---|
| `u1.c` | `return &local`, then dereference | **FAILED** — `accessed expired variable pointer` |
| `u2.c` | local's address stored in a global, read after return | **FAILED** — same |
| `u3.c` | address of a block-scoped local read after the block | **FAILED** — same |

Stack lifetime *is* checked; it is checked somewhere else.
`dereference.cpp:2362` asks `dereference_callback.is_live_variable(symbol)`,
implemented at `symex_dereference.cpp:153` as a per-thread call-stack search over
**L1** names — precisely what the `#if 0` comment says it could not do with
global names. The disabled block is a *superseded* implementation, not a hole,
and the comment inviting someone to "re-enable to be able to check for
stack-var-out-of-scope problems" is an invitation to re-implement a working
check.

**The surviving call site is not reached either.** `is_valid_object` has exactly
one caller (`symex_valid_object.cpp:56`), lowering `valid_object2t` on a
non-dynamic symbol. Instrumented, the three programs above hit it **zero** times,
as do 101 CORE inputs from `regression/esbmc`.

Two consequences. R8's severity should fall: there is no missed-bug direction to
fix. But the `#if 0` block, its comment and `is_valid_object`'s stack arm are now
**dead-code candidates** — an unreachable-on-this-corpus function guarding a
disabled branch. Deleting them is a separate patch needing a **C-Dead** argument,
which §14 item 8 records has no empirical substitute: 101 inputs not reaching a
site is not a proof that nothing reaches it. That deletion should rest on the
implicit-discharge route or on a far wider sweep, and this entry is not licence
for it.

### M9 (side finding) — 2026-08-06, `__assert_rtn`'s argument order

Not a goto-symex defect, and recorded because the plan's own verification found
it and because it was silently costing every macOS run five CORE tests.

Running the full `regression/esbmc` suite for the first time on this branch —
1652 tests — left eight substantive failures. Five shared one symptom: the
`test.desc` expects `^  assertion 0$` and ESBMC printed `assertion main`. The
descs are byte-identical to master, and reverting this branch's six `src/` files
to the base commit reproduced all five, so they were **not** this work.

**The cause is an argument-order conflation.**
`builtin_functions.cpp:1354` handled `__assert_rtn` and `__assert_fail` in one
arm and read `arguments[0]` for both. Their signatures differ:

| libc | call | expression at |
|---|---|---|
| glibc `__assert_fail` | `(#e, file, line, __func__)` | argument **0** |
| Darwin `__assert_rtn` | `(__func__, file, line, #e)` | argument **3** |

Confirmed from the macOS SDK header, which expands `assert(e)` to
`__assert_rtn(__func__, __ASSERT_FILE_NAME, __LINE__, #e)`. The FreeBSD
`__assert` arm *immediately below* already handles this exact order by reading
`arguments[3]` — the Darwin spelling was grouped with the wrong sibling. Every
assertion counterexample on macOS therefore named the enclosing function where
the failing expression belonged, which is a diagnostic defect on every macOS
user's assertion, not only in tests.

One-line fix; the C suite goes from 10 failures to 5. The five that remain are
`cwe_dead_code_concurrent`, `cwe_dead_code_dead_store_sarif` and `github_2572_2`
— unrelated and unexamined — plus `github_4076_complex_deref{,_fail}`, which are
**empty untracked directories** left by another session and registered as tests
by a stale CMake configure, so they fail unconditionally and are not tests at
all.

No new regression test is added: the five tests this fixes already assert
`^  assertion 0$`, which is the fix's contract and is platform-independent —
they exercise the `__assert_fail` path on Linux and the corrected
`__assert_rtn` path on macOS.

### M9 (side finding 2) — 2026-08-06, `--ir-ieee` cannot prove `0*f == 0`

The second of the three substantive C failures left after the `__assert_rtn`
fix. Also not goto-symex; recorded for the same reason.

`regression/esbmc/github_2572_2` is CORE, runs `--z3 --ir-ieee`, and expects
SUCCESSFUL. It reports FAILED on `assert(0*f==0)` with a counterexample naming
`f = 1.797693e+308` — a finite value, so the program's `!isnan`/`!isinf`
assumptions hold and the property is true in IEEE: `0 * finite` is exactly `±0`.

**Isolated to one operation.** Seven single-assertion probes under
`--z3 --ir-ieee`:

| assertion | verdict |
|---|---|
| `0*f == 0` | **FAILED** |
| `1*f == f`, `f*1 == f` | SUCCESSFUL |
| `f+0 == f`, `f-0 == f`, `0.0+0.0+f == f` | SUCCESSFUL |
| `100.0+10 == 110` | SUCCESSFUL |

**Mechanism**, from `ir_ieee_convt::apply_ieee754_rne_enclosure`
(`src/solvers/smt/fp/ir_ieee_conv.cpp:161-215`): the enclosure widens each bound
by `eps_rel * |x| + eps_abs`, where `eps_abs` is the format's minimum subnormal
and is added **unconditionally**. An exact result of zero therefore receives the
enclosure `[-eps_abs, +eps_abs]` rather than `{0}`, and equality with `0` is no
longer implied. The relative term alone would collapse correctly at zero; the
absolute term is what prevents it.

Why the multiplicative identity survives and the annihilator does not is
consistent with this: `1*f` is constant-folded before the encoder sees it,
while `0*f` cannot be folded soundly — `0 * NaN` and `0 * Inf` are NaN, so the
simplifier is right to leave it alone, and the enclosure path then runs.

Direction is **incompleteness** (a spurious counterexample, P1), not
unsoundness: the enclosure is too wide, never too narrow. A fix would special-case
an exactly-zero enclosure, which needs its own argument that no rounding mode
produces a non-zero result from an exactly-zero real, and is not attempted here.

**Caveat.** This is measured on macOS only. The enclosure code is
platform-independent, but the test is CORE and presumably green in CI, so either
CI does not run it or something upstream differs by platform. Not resolved.
**Resolved and the mechanism above corrected — see §15 M9 (R41).** The
enclosure is not the cause; the caveat's "something upstream differs by
platform" was the right instinct, and it is `math.h`.

### M9 (corpus sweep closed) — 2026-08-06, 1652 tests, three failures, all explained

Closing the sweep the consolidated pass opened. The first full run of
`regression/esbmc` on this branch left ten failures with no attribution. Every
one is now accounted for, and the end state is **3 of 1652**:

| Failure class | Count | Resolution |
|---|---|---|
| `__assert_rtn` argument order | 5 | **Fixed** — §15 M9 (side finding) |
| Stale `out.sarif` in the source tree | 2 | **Not defects** — see below |
| `--ir-ieee` on `0*f == 0` | 1 | **Recorded, unfixed** — §15 M9 (side finding 2) |
| Phantom `github_4076_complex_deref{,_fail}` | 2 | **Not tests** — empty untracked directories |

**The two `cwe_dead_code_*` failures were stale artifacts, not defects.** Both
declare `CHECK_FILE`/`CHECK_JSON` on an `out.sarif` the run produces. Deleting
the untracked `out.sarif` files sitting in their source directories makes both
pass. Their origin is not this work — the harness runs ESBMC in a private
`tmp_dir` and resolves the checks against it, and three consecutive runs after
the deletion pass and leave **nothing** behind, so the tests do not poison
themselves. The files predate the sweep, most likely from another session on
this clone or an older binary.

Worth recording only because the failure is silent and misattributable: a
leftover output file in the source tree makes a passing test fail with a
diagnostic (`CHECK_JSON file not found`) that points at the *harness*, not at
the stale file. Anyone seeing it will suspect the CWD handling, as this entry's
author did for two iterations.

**The phantom pair is the same class of hazard.**
`regression/esbmc/github_4076_complex_deref{,_fail}` are empty, untracked
directories that a stale CMake configure registered as tests; they fail
unconditionally and contain no `test.desc`. Neither is in git.

What this leaves is one real, recorded, unfixed defect (`--ir-ieee`) and two
non-tests. The suite is otherwise clean on macOS for the first time in this
plan's history — which matters beyond tidiness, because every prior milestone's
"regression scope" line was measured against a corpus with five silently
mis-attributed failures in it.

### M9 (Mode C) — 2026-08-06, the self-verification obligation cannot be met

The entry above ends owing a Mode C pass: the R29 fix adds a branch to `src/**`,
and the repo rule requires C-Live for exactly that. Attempting it settles the
question for every such patch, so it is recorded here rather than in that entry.

**It cannot be run, and the reason is one line long.** C-Live means instrumenting
the new branch with `__ESBMC_unreachable()` and verifying the file. Verifying the
file means parsing it, and `--parse-tree-only` over the patched
`src/goto-symex/execution_state.cpp` emits exactly one distinct error:
`field has incomplete type 'mapped_type' (aka 'irept')` — **G9**. Measured on the
real target, not inferred from the `renaming.h` probe. Recorded as §14 item 8.

Two things follow that are worth separating.

**The obligation has a substitute for C-Live, and none for C-Dead.** An
*empirical* reachability witness — an input that drives the new branch and moves
an observable — is available and, for R29, is three regression tests whose
verdict flips. That is strictly weaker than C-Live: it shows reachability on the
inputs tried, not in general. **C-Dead has no such substitute**: its obligation
is that a *removed* branch was unreachable, a negative that no finite set of
inputs can establish. C-Dead on `src/**` therefore rests entirely on the
implicit-discharge route the rule already provides — a cited issue or failing
test proving the branch was live — and any report claiming otherwise is
overclaiming.

**The gap is now one decision wide, not a backlog.** §14 item 1(a) has said since
M0 that parsing is blocked by "G1–G8, starting with `<shared_mutex>`". Six of
those closed without this plan noticing (§15 M9 (G-remeasure)) and G7 was never
open at C++23. What is left is G9 alone, and G9 is not a missing facility — it is
a choice between matching libstdc++'s incomplete-`mapped_type` extension in the
OM's `map` and changing `named_subt` across ESBMC. Closing it would make Mode C
on `src/**` reachable for the first time, which is a larger prize than the
Tier-B′ pilot it was filed under.
### M9 (R16) — 2026-08-05, R16 re-measured: most of the list was stale, and the residue splits three ways

R16 was recorded at §15 M5 as ten `--no-simplify` divergences and never re-run.
Re-running it against a current binary is the whole of this entry, and it is
worth doing before triaging any single input, because seven of the ten no longer
diverge at all. Triaging a stale list is how a fixed defect gets a root-cause
essay written about it.

**Seven agree now.** `github_1174_{hex,lmod,oct,pass}`, `github_2341_3`,
`github_785-2` and `realloc13`. #6660, #6675 and #6676 all landed between M5 and
now, and each removed a modelling decision gated on `do_simplify` — which is the
shape the whole R16 list turned out to share, and is why they cleared several
entries at once rather than one each. I did not rebuild at the intervening
commits to attribute per test, so that is the likely account and not a measured
one; what is measured is that they agree.

**Three were never the simplifier's doing.** `github_2357_5` and `github_2566_1`
select `--ir`; `github_562`, which the original list did not contain, selects
`--fixedbv`. Neither encoding decides the C program — `--ir` reasons over
unbounded integers and reals, `--fixedbv` models floats as fixed-point — so
under them the verdict can turn on how much the simplifier folded in exact C
semantics *before* encoding. The same control settles all three: drop the
encoding flag, keep `--no-simplify`, and both legs agree again. That is decisive
in a way the reasoning alone is not, because it isolates the encoding rather
than the flag under test.

The three are instructive read individually. `github_2357_5` asserts
`(unsigned)-1 == UINT_MAX`; unsimplified, the counterexample prints the claim as
`casted_unsigned == (unsigned int)2147483647 * 2 + 1` — the unfolded `UINT_MAX`
macro, which `--ir` has no modular arithmetic to evaluate. `github_2566_1`
asserts a float ULP identity that is *true* under IEEE rounding and false over
the reals, so folding it with real float semantics is exactly what made the
default leg pass. `github_562` fails on `(int)3.75L == 3` under a 128-bit
fixed-point `long double`.

So the oracle now skips tests selecting `--ir`, `--ir-ieee` or `--fixedbv`,
reporting them as `abstract` and naming them, rather than comparing them. This
is a structural waiver rather than three baseline rows on purpose: the premise
fails for the whole class, so a future `--ir` test should be excluded without
anyone re-deriving the argument. It does cost coverage — it withdraws tests that
currently agree, which is why the count is printed.

**`github_252` is the only original entry left**, and it is the sound direction:
the default proves the property by induction at k=2, and without the simplifier
the forward condition no longer closes, so the run is UNKNOWN rather than wrong.
Incompleteness under a non-default flag; baselined.

**Two divergences the original list did not contain**, both on one input, and
they turn out to be one mechanism pointing in opposite directions — recorded as
**R28**. `--no-simplify` leaves `calloc`'s constant `total_size` unfolded, so the
trailing `memset` takes `__memset_impl`'s byte-wise loop instead of the folded
form, and the test's `--unwind 1` truncates it. `github_1257-memcleanup` adds
`--no-unwinding-assertions`, so the truncation becomes an `assume(false)` that
cuts every path and a real CWE-401 leak passes vacuously — FAILED → SUCCESSFUL,
in silence. `github_1257-memsafety` keeps unwinding assertions on and the same
truncation surfaces honestly as `unwinding assertion loop 4`.

**Corrections worth recording**, because both were wrong in ways that read as
results:

- The vacuity hypothesis looked *refuted* when raising the bound to `--unwind
  64` left the verdict SUCCESSFUL. It was not refuted, only under-tested: the
  memset is 800 bytes, so no path completes until the bound clears all of them.
  At `--unwind 801` the leak reappears and names `dynamic_2_array`. A bound that
  is merely larger is not a control; it has to be larger than the loop.
- A run that appeared to show the leak missed in the *default* configuration was
  an artifact of a shared flag list that already contained `--unwind 1
  --no-unwinding-assertions`. With unwinding assertions left on, truncation is
  reported rather than assumed away, so the silent form needs that flag and R28
  is scoped to the combination, not to the default.

The reduction is worth keeping either way: the discriminator is `calloc`, not
symbolic sizes or the leak checker. The same leak spelled `malloc(800)` is
caught under both legs, because nothing memsets it.

**Where H-C2 stands.** 1198 agreed, 3 diverged,
206 inconclusive, 55 skipped,
42 abstract. The inconclusive count is large and is mostly the
20 s per-leg timeout under a loaded machine rather than anything about the flag;
it bounds what this relation currently covers and is the obvious next thing to
reduce. **That attribution is wrong** — see M9 (H-C2 residue) below, which
tested it.

### M9 (H-C2 residue) — 2026-08-06, the residue is the flag, not the machine

The entry above closed by naming H-C2's 206 inconclusive results as the next
thing to reduce, and attributed them to "the 20 s per-leg timeout under a loaded
machine". Testing that attribution is the whole of this entry, and it does not
survive.

**The oracle was reporting two unlike things as one number.** `inconclusive`
counted a leg that reached no verdict together with a leg that ran out of time.
Reaching no verdict is a property of the *input* — a parse failure or an
unsupported construct reproduces on any machine — whereas a timeout is a
property of the *run*. Folded together, a stable exclusion cannot be told from a
load artefact, which is exactly the question this entry needed to answer, so
`classify` now splits them and `report` prints both.

**A budgeted serial second pass tells them apart.** The first pass runs
`--jobs` ESBMC pairs at once, so an input near the bound can lose to load; the
retry re-runs only the timed-out residue, alone and at a larger bound. Serial
because removing self-contention is the point, budgeted because the worst case
is hours, and it prints `settled N of M` so a budget buying nothing is visible
rather than assumed. On a 40-test prefix at `--jobs 8`, 12 timed out — every one
of them in the `--no-simplify` leg — and the four the budget reached at 90 s
serial settled **none**.

**Direct timing says why.** Load average was 20.5 on 14 cores when the sweep was
started, so the confound was real; it is simply not what produced the residue.
Timed one leg at a time, `00_memcpy_01` takes 1 s by default and over 400 s
under `--no-simplify`, `00_endianness_01` 0.6 s and over 240 s, `00_memcpy_02`
0.2 s and over 240 s. Two orders of magnitude is not a test that a loaded
machine nudged over a 20 s bound.

**The control settles it.** `--no-slice` over the same 40-test prefix, at the
same `--jobs 8`, on the same machine in the same session, times out on
**nothing** — against 12 for `--no-simplify`. Load was not re-measured at that
point, so "same load" is an assumption rather than a reading; what is measured
is that a machine supposedly slow enough to strand 12 tests in one leg stranded
zero in the other, minutes apart. The two prefixes are also not identical
inputs, since each leg skips the tests whose own flags name it, but they overlap
almost entirely.

So the residue is a **cost asymmetry in the `--no-simplify` leg**, and giving
the sweep more time does not reduce it — at 400× the default, a bound that
covered these inputs would be hours per test.

**And the asymmetry is not the solver.** `00_memcpy_02` reports
`Symex completed in: 0.000s (31 assignments)` by default; under `--no-simplify`
it never prints that line at all, stalling before a single VCC is generated. Run
it with `--unwind 8` and the reason is named: `__memcpy_impl`'s byte-wise loop
at `src/c2goto/library/string.c:284`, unwinding without end because the folded
`sizeof(int)` that bounded it is gone. **This is R28's mechanism with the bound
removed.** R28 pinned the same loss on `calloc`'s `__memset_impl` at
`string.c:304`, where `--unwind 1 --no-unwinding-assertions` turns the
truncation into a silent vacuous proof; with no `--unwind` at all the same lost
constant simply never terminates, and that is what a "timeout" in this leg is.

It is also more general than the libc models. `00_endianness_01` stalls in a
loop the *test itself* writes (`myMemcpy`, its own `main.c:12`) and
`00_memory_leak_02` in `__ESBMC_atexit_handler` (`stdlib.c:38`), so the rule is
not about `string.c`: **any loop whose trip count `do_simplify` folds to a
constant becomes unbounded once it is switched off.**

**Seven lines reproduce it**, with no libc model and no flag pair:

```c
#include <assert.h>
int main() {
  unsigned n = sizeof(int);
  unsigned s = 0;
  for (unsigned i = 0; i < n; i++) s++;
  assert(s == 4);
  return 0;
}
```

By default this is `Symex completed in: 0.002s (23 assignments)`, SUCCESSFUL,
and the log shows exactly four `Unwinding loop 3` lines — the true trip count.
Under `--no-simplify` it reaches **iteration 5064 in 25 s** and is still
unwinding, so this is divergence rather than slowness: `n` is a constant the
default folds into the exit condition, and without the fold the guard is never
decided. That the reproducer needs neither `calloc` nor `--no-unwinding-assertions`
is the point — R28 was found through a libc model under a flag pair, but neither
is load-bearing.

**The mechanism, in four lines of source.** `symex_goto` renames the branch
guard and calls `do_simplify(new_guard)` (`symex_goto.cpp:20`); `do_simplify` is
`if (!no_simplify) simplify(expr)` (`symex_assign.cpp:221`); and the next
statement decides the branch with `is_false(new_guard)` (`symex_goto.cpp:23`),
which is a **syntactic** test for a constant node. So whether symex can see that
a loop has exited depends on `simplify()` having already folded the renamed
guard to a literal. Turn the fold off and `i < n` stays a comparison node even
though both operands are constant-propagated constants, `is_false` never holds,
and the back-edge is taken forever.

The two escape hatches confirm it rather than mitigate it. `--smt-symex-guard`
asks the solver the same question (`symex_goto.cpp:30`), and
`--no-simplify --smt-symex-guard` on the reproducer stops at
`iteration 4` with `Symex completed in: 0.002s` and SUCCESSFUL — the guard was
always decidable, only the syntactic check failed. It is off by default. The
interval guard cannot help by construction: its comment states it prunes only
when the guard is provably *true* and never sets `new_guard_false`, precisely so
it cannot force entry into a loop.

**Two corrections, both found by writing the fix.** They matter because each
makes this entry's account narrower than the defect.

The first is the blast radius. This entry reaches the mechanism through a
`sizeof`-derived bound and reads as though loops whose bound needs *folding* are
the population. They are not: baselined against an unpatched binary,
`for (unsigned i = 0; i < 4; i++)` — a **literal** bound — also fails to
terminate under `--no-simplify`. Essentially no loop exits under the flag, which
is a much larger claim than the one made above and is the one the evidence
supports.

The second is that there are **two independent gates**, not one, and the entry
above describes only the first. Constant propagation records a value only when
the right-hand side already *is* a constant —
`const_value = constant_propagation(rhs) ? rhs : expr2tc()`
(`goto_symex_state.cpp:367`) — and under `--no-simplify` the rhs is never
folded, so `unsigned n = sizeof(int);` records nothing at all and no later fold
can recover it. That is why the `sizeof` reproducer still diverges once the
guard-fold gate is fixed, while literal and simple-variable bounds terminate.
Reading the guard fold as the whole mechanism is what made a partial fix look
like a complete one, and only the unpatched baseline separated them.

That makes the fix direction narrow, and worth stating even though this entry
does not take it: `--no-simplify` is documented as "Do not simplify any
expression" (`options.cpp:958`), but the fold at `symex_goto.cpp:20` is not an
encoding choice — it is how a control-flow decision is made. Conflating the two
is the defect, and either always folding the guard for the exit decision, or
having `--no-simplify` imply `--smt-symex-guard`, would remove it. That is the
account of the 206 — it subsumes them into R28 rather than leaving them as a
coverage gap, and it is the reason no bound the oracle can afford will reduce
the count. It also sharpens R16's conclusion from the other side: `do_simplify`
is load-bearing not merely for formula size but for *termination*.

### M9 (R30) — 2026-08-06, the same mechanism with no flags at all

The entry above ends on a mechanism, and a mechanism invites the obvious
question. If loop termination rests on `simplify()` having folded the guard, and
nothing else in the default configuration can decide a loop exit, then the
default configuration terminates *exactly* on the loops `simplify()` happens to
fold. That is a property of a fixed rule set, not a guarantee. One loop it does
not fold would move this from a `--no-simplify` story to a default-configuration
one, so that is what this entry goes looking for.

**Five candidates, one hit.** A concrete trip count held in an array element, a
struct field, a `double` narrowed to `unsigned`, and a union member all fold and
verify in under a second. A pointer difference does not:

```c
int a[5]; int *p = &a[0], *q = &a[4];
unsigned n = (unsigned)(q - p);
for (unsigned i = 0; i < n; i++) s++;
```

Plain `esbmc` on that reaches **iteration 867405 in 20 s** and is still
unwinding. Recorded as **R30**.

**Three controls say it is the guard fold and nothing else.** `assert(n == 4)`
with the loop deleted proves SUCCESSFUL, so the value is fully determined; the
same program with the bound written as the literal `4` proves SUCCESSFUL while
still asserting `n == 4`, so the arithmetic is not the obstacle; and
`--smt-symex-guard` on the unmodified reproducer stops at `iteration 4` in
0.004 s, so the guard is decidable and only the syntactic test fails. Together
they isolate the fold rather than the pointer arithmetic, the loop, or the
solver.

**What this does to R28.** R28 was written as a `--no-simplify` defect, and its
unbounded form as a consequence of switching the fold off. R30 reaches the same
non-termination with no flag set, so `--no-simplify` was never the cause — it
only widens the set of guards that fail to fold, from "what `simplify()` misses"
to "everything". The honest reading is one defect with two populations, and the
default-configuration one is the more serious even though it is much rarer.

Worth being exact about severity, because "hangs forever" reads worse than it
is. R30 produces **no verdict**, not a wrong one; nothing is proved that should
not be. What a user meets is a five-line program with a statically known bound
that never returns and never says why — a completeness and usability defect
rather than a soundness one.

**Filed and part-fixed.** R28 is **#6778**, R30 is **#6779**. **#6781** fixes
R28's guard-fold gate by deciding the branch on an unconditionally simplified
copy. Re-measured over 300 CORE tests against an unpatched build under
comparable load: 238 agreed / 49 non-terminating becomes 269 / 18, with no new
divergence and the `no-verdict` count unmoved at 13 either way -- the last of
those is the useful check, since that category is a property of the input and a
patch that shifted it would be doing something other than advertised. It does not touch the constant-propagation gate above, and by
construction cannot help R30, whose guard `simplify()` fails to fold even when it
runs.

**Where R30's fix would go.** The GOTO carries the bound as
`ASSIGN n=(unsigned int)(q - p)` — a bare `sub2t` over two pointers.
`sub2t::do_simplify` (`expr_simplifier.cpp:635`) already handles `x - 0`,
`0 - x`, `x - x` and `(base + X) - X`, but has no case for two `address_of`
expressions into one object. After constant propagation the operands are `&a[4]`
and `&a[0]`, so the missing fold is `&base[i] - &base[j]` → `i - j` for constant
`i`, `j` and a syntactically identical `base`.

That is not an optimisation guess. **C23 6.5.6p9** (N3220): "When two pointers
are subtracted, both shall point to elements of the same array object, or one
past the last element of the array object; the result is the difference of the
subscripts of the two array elements." The fold computes exactly what the
standard defines the result to *be*, and declining to fold when the bases differ
is conservative rather than incomplete, since the program is undefined there
regardless.

### M9 (R16 closed) — 2026-08-06, the last baseline entry was a symptom

Fixing #6778 makes a prediction worth checking rather than assuming: if the
guard fold is what a `--k-induction` forward condition needs in order to close
over a bounded loop, then R16's last surviving entry should stop diverging on
its own. It does. `github_252` reports SUCCESSFUL on both legs with #6781
applied, and diverges (SUCCESSFUL vs UNKNOWN) on a master build rebuilt for the
comparison; the guard fix alone is enough, with the pointer fold not involved.
So R16's residue was never a simplifier gap of its own — it was #6778 seen
through k-induction. Its baseline entry is removed, the plan's own rule being
that a fixed defect may not keep its exemption.

**R28's two entries could not be judged by that check** — and the reason was my
invocation, not the toolchain. Running `github_1257-memcleanup` and
`github_1257-memsafety` by hand gave `ERROR: PARSING ERROR` on a `memset`
builtin redeclaration, which this entry first recorded as "they do not parse on
macOS". They parse fine. Their `test.desc` carries `-D'__builtin_unreachable()'`
and `generate_run_argument_list` strips the quotes to one argv entry, whereas
`$(sed -n 3p test.desc)` in a shell word-splits the quotes into the argument and
produces a malformed `-D`. The full sweep below runs both and gets verdicts from
each.

That is exactly the hazard Appendix B states about reimplementing `test.desc`
parsing — "how a sweep ends up reporting divergences that are really invocation
differences" — reached by hand rather than in a script, which is the one place
the warning does not look like it applies. A first pass had also read the pair's
two empty results as *agreeing*, which the `no-verdict`/`timeout` split exists to
prevent. Two wrong readings of one pair, neither of them about ESBMC.

Taken as its own change rather than a tail-end edit, because the simplifier is
reached from everywhere and a wrong fold is a soundness bug rather than a missed
optimisation: **#6783**. The operands turn out to be bare `address_of` after
constant propagation, so no typecast peeling is involved — which matters here,
because peeling a cast can change the element size the subscripts are measured
in, and that is precisely how such a fold goes wrong. The reproducer completes
in 0.000 s where it previously passed iteration 867405.

Its regression pair asserts `q - p == 4` and `p - q == -4` alongside the loop
count, not merely that the run terminates: a fold that terminates with the wrong
difference is the failure mode worth pinning, and a termination-only test would
pass straight through it. Around 2300 tests were run against the change — unit,
pointer, cbmc, C++, floats, k-induction, and the core/unix/github slice — and
each of the seven failures was reproduced on a rebuilt master binary before
being set aside, since "it fails on master too" is worth nothing unless it is
checked rather than assumed.

---

### M9 (R6) — 2026-08-06, the witness, and why four attempts missed it

R6 sat at "mechanism pinned, no witness" after four targeted programs failed to
produce a verdict-changing prune. The reason they failed is in the finding's own
wording: it describes the collision as *recursive*, "two states that differ only
in the L1 activation of a recursive local", and a witness built to that
description has to arrange equal L0 values at two recursion depths — which is
hard, because the recursion parameter is itself an L0 value that differs.

Reading `generate_hash` rather than the finding gives a weaker condition. The
fingerprint is the L2 value map (keyed by L0 name) combined with each thread's
pc, and nothing else. Recursion is one way to reach one pc with one value map
and two continuations; **one function called from two sites is another**, and it
needs no recursion at all:

```c
void f(void) { int x = shared; (void)x; }
void *worker(void *p) { f(); f(); assert(0); return 0; }
```

With a second (idle) thread and `--unwind 4`, this reports FAILED by default and
**SUCCESSFUL under `--state-hashing`** — a reachable assertion silently pruned —
agreed by Bitwuzla and Z3.

The global read inside `f` is load-bearing and is what the four earlier attempts
lacked: `check_for_hash_collision` runs at a context-switch point
(`reachability_tree.cpp:732`), so the colliding state has to *be* one. Without a
shared access inside the callee the two calls never present the state for
comparison.

**Two controls.** A single call finds the bug (so `--state-hashing` is not
broken across the board), and writing `shared = 1` between the two calls also
finds it (so it is the equality of the visible state that does the damage, not
the repetition). Together they pin the miss to two occurrences of one state at
one pc with different continuations.

**The remedy this finding proposed would not have worked.** R6 suggested mixing
call-stack *depth* into the fingerprint. Implemented first, and the witness still
passed vacuously: both calls come from `worker`, so both states sit at equal
depth. What separates them is the return address, so **#6785** mixes each
frame's `calling_location` instead. Had the recorded remedy been trusted rather
than tested against a witness, the fix would have shipped without fixing
anything — which is the argument for finding the witness before the fix, not
after.

---

### M9 (R15 regression) — 2026-08-06, the fix broke `--incremental-bmc`

R15's fix reset `dynamic_counter` and `dereferencet::object_counter` in
`setup_for_new_explore`, on the reasoning that object names should depend on
(program, options) alone rather than on how many objects earlier explorations
minted. The reasoning holds; the placement does not, and five
`regression/python` tests turned red on the macOS CI leg because of it.

`setup_for_new_explore` is called from `bmct::run`, and `--incremental-bmc`
calls that once per k iteration while the symbol state persists across them. So
iteration k+1 re-mints object names iteration k already bound at a different
type, the two meet as operands in one formula, and Bitwuzla aborts:

```
Assertion failed: (a->sort->get_data_width() == b->sort->get_data_width()),
function mk_eq, file bitwuzla_conv.cpp, line 470
```

**Three builds settle it**, all DebugOpt, which is what the CI leg uses: the
branch aborts, master passes all five, and the branch with only R15 reverted
passes all five. The reset is the cause, not a coincidence of the branch.

**Why it never showed up locally.** A default RelWithDebInfo build carries
`-DNDEBUG`, so the assertion is compiled out and the mismatched `mk_eq` proceeds
in silence; the same tests pass. `--z3` does not complain either. This is R1's
observation arriving from the other direction — an invariant that exists only in
debug builds is not enforced in the shipped binary, and here that was the
difference between a red CI leg and a green local run.

**The methodological lesson is about the ownership check, not the bug.** The
first pass at attributing this compared the branch's `src/python-frontend` and
`regression/python` against master, found them byte-identical, and concluded the
branch could not be responsible. The inputs were Python; the defect was in
symex, which the branch does change. Matching the *language of the failing test*
against the changed files is not an ownership argument — the only thing that
settles it is building both revisions and running them, which took one rebuild
and would have replaced two wrong hypotheses (a 120 s timeout, a Python version
difference) that each looked plausible and cost more than the experiment would
have.

**What the fix has to satisfy is now exact.** The two requirements look like
they conflict at one call site, and they do not, because they differ in what
they share. `is_base_case_violated` and its siblings build a **fresh `bmct` per
k iteration but pass the same `context`** by reference
(`k_induction.cpp:704`), so the objects iteration k bound are still in the
symbol table when iteration k+1 re-mints their names. R15's determinism harness
is the opposite: `symex_run::equation` constructs its own `prog`, and therefore
its own `prog.context`, per instance, so the two runs the test compares share
nothing.

The rule is therefore **reset when the context is fresh, not when an exploration
begins** — the context is fresh exactly when the run is independent, which is
the distinction `setup_for_new_explore` cannot make on its own but the context
can make for it. Two ways to implement it:

- *Seed rather than reset*: start each counter from the number of such objects
  the context already holds. A fresh context gives 0, which is what the
  determinism test needs; a shared one continues monotonically, which is what
  `--incremental-bmc` needs. Self-keying, no extra state.
- *Scope the counters to the context*: move them off `static thread_local` so
  their lifetime is the context's. Cleaner, and larger.

A static pointer to the last-seen context is **not** a third option: a freed
context can be reallocated at the same address, and the reset would then be
skipped exactly when it is needed.

**Fixed** with the first shape: `setup_for_new_explore` resets only when the
context holds no `symex_dynamic::` symbol. All five inputs now match master's
verdicts, R15's two determinism tests still pass — the harness gives each run
its own `prog.context`, so the reset still fires for them — and
`regression/esbmc/incremental_bmc_object_names` pins the k-iteration case
directly rather than leaving the Python suite to notice.

Two wrong attempts preceded it, both cheap and both caught by running rather
than reasoning. Probing for `symex_dynamic::dynamic_1_value` never fired,
because `malloc` mints `dynamic_N_`**`array`** and only the struct path uses
`_value`; the probe therefore has to be the prefix, not any single name.
Keeping just the dynamic-counter reset still aborted, which is what established
that counter as sufficient on its own rather than the pair being jointly
responsible.

---

### M9 (H-C2 re-measured) — 2026-08-06, the residue was hiding nothing

With #6781 and #6783 both applied, H-C2 was re-run over the whole corpus. The
question it answers is not "does the relation still hold" but "what was behind
the timeouts", because a timed-out test is one the oracle **never compared** —
so every input the fixes rescued is an input this relation had never covered.

| | agreed | diverged | inconclusive | skipped | abstract |
|---|---|---|---|---|---|
| §15 M9 (R16), pre-fix | 1198 | 3 | 206 | 55 | 42 |
| this run, post-fix | **1299** | **2** | **120** (37 no-verdict + 83 timeout) | 55 | 42 |

101 tests moved from uncompared to agreeing, and the inconclusive count fell by
86. **No new divergence appeared.** The two that remain are the `github_1257`
pair that R28 already owns and the baseline already carries; `github_252`, R16's
last entry, now agrees and its baseline line is gone with #6781.

That is the useful result, and it is a negative one: the timeout residue was not
concealing a defect. H-C2's coverage claim can now be stated as measured rather
than bounded — the relation holds on 1299 of the 1421 inputs it is entitled to
compare, and the 120 it still cannot reach split into 37 that reach no verdict
(a property of those inputs) and 83 that remain over the bound.

Worth noting what a *whole-corpus* run cost to learn this: a little over an
hour. The 300-test prefix used earlier in M9 predicted the direction correctly
but would not have settled the question, because the interesting population —
tests that only became comparable once the fixes landed — is exactly the one a
prefix under-samples.

---

### M9 (H-C1 re-measured) — 2026-08-06, and what a clean leg does not prove

H-C1 had not been re-run since M5. Re-running it serves two purposes: the
slicer relation has never been checked against the inputs the fixes rescued
from timing out, and #6783's pointer fold is **unconditional** — unlike the
guard fold, it fires in every configuration — so a relation it might disturb is
worth exercising deliberately.

| | agreed | diverged | inconclusive | skipped | abstract |
|---|---|---|---|---|---|
| §15 M5 | 1328 | 0 | 67 | 35 | — |
| this run | **1364** | **0** | **52** (39 no-verdict + 13 timeout) | 39 | 63 |

Still zero divergences, over 36 more agreeing inputs than M5 saw.

**What that establishes, precisely.** It is evidence the pointer fold does not
disturb the slicer relation, and no more. It is *not* a check that the fold
preserves verdicts against master, and it cannot be: both legs of every oracle
here run the same binary, so a fold that changed a verdict identically in both
legs would leave every relation intact and every count unmoved. The oracles
compare configurations, not revisions. What actually pins the fold against
master is the regression suite — roughly 2300 tests, with each of the seven
failures reproduced on a rebuilt master binary before being set aside — plus
the fold's own pair asserting `q - p == 4` and `p - q == -4` rather than only
that the run terminates.

Worth stating because a clean sweep is easy to over-read: 1364 agreeing inputs
is a strong statement about `--no-slice` and says nothing whatever about
whether the default leg is right.

---

### M9 (state-hashing re-measured) — 2026-08-06, #6785 costs nothing measurable

#6785 mixes each frame's calling location into the state fingerprint, which
makes two states *less* likely to collide. The risk it carries is therefore not
unsoundness but over-precision: fewer prunes, more states explored, and in
principle a timeout or a verdict shift somewhere pruning had been load-bearing.
The state-hashing leg is the relation that would show it.

| | agreed | diverged | no-verdict | timeout |
|---|---|---|---|---|
| §15 M6 | 255 | 0 | — | — |
| this run, with #6785 | **1396** | **0** | 40 | **0** |

No divergence over a sample five times larger than M6's, and **zero timeouts** —
so the added precision did not strand a single input. The prune that R6's
witness showed to be unsound is gone without the pruning that remains costing
anything measurable here.

The same caveat as H-C1 applies and is worth repeating rather than assuming
read: both legs run one binary, so this establishes that the relation holds
under the new fingerprint, not that the fingerprint preserves verdicts against
master. What pins that is the regression suite plus
`state_hashing_callsite_sound_fail`, which was shown to fail on master and pass
with the fix — a test that only passes after the change is the one kind that
cannot be satisfied by doing nothing.

---

### M9 (POR re-measured) — 2026-08-06, and why it does not touch A6.4

A6.4 is the last finding in §9.2 with no verdict: `calculate_mpor_constraints`
resets the active thread's row to -1, and that reset is the one operation in the
chain update that *removes* relations, so an unsound prune would live there. The
POR leg is its empirical counterpart — if the reset dropped a dependency that
mattered, POR would prune an interleaving `--no-por` explores, and a bug behind
that interleaving would go missing.

| | agreed | diverged | no-verdict | timeout |
|---|---|---|---|---|
| §15 M6 | 258 | 0 | — | — |
| this run | **1409** | **0** | 39 | 2 |

**This does not discharge A6.4, and M9's own R6 entry is why.** R6 named a real
unsound prune in `--state-hashing`, and the H-C4 state-hashing leg was clean at
the time — 255 agreed, 0 diverged — for a structural reason that applies here
unchanged: a pruning defect only changes a *verdict* when the pruned state is on
the path to the **only** buggy interleaving. A corpus of concurrent tests
mostly admits many racy interleavings, an early one of which is found before any
prune matters. R6's witness had to be built to make the bug reachable
exclusively behind the collision, and no corpus test happened to have that
shape.

So 1409 agreeing inputs bounds how often A6.4 bites in practice and says
nothing about whether the reset is sound. Discharging it still needs either the
MPOR paper's chain definition — the citation is verified (Kahlon, Wang & Gupta,
CAV 2009, pp. 398-413, doi:10.1007/978-3-642-02658-4_31) but the text is
paywalled — or a witness constructed against the reset the way R6's was
constructed against the fingerprint. The second is now a known-workable
technique rather than a hope, which is the one thing this session changed about
A6.4's prospects.

---

### M6 (A6.4) — 2026-08-12, the reset is checked rather than argued

A6.4 has been the one row with no verdict since M6: `calculate_mpor_constraints`
resets the active thread's row to −1, that reset is the only operation in the
chain update which *removes* relations, and a removed relation is the direction
that costs interleavings. M9's POR leg (1409 agreed, 0 diverged) deliberately
did not close it, for the reason R6 had already demonstrated: a pruning defect
only moves a verdict when the pruned state is on the path to the *only* buggy
interleaving.

**The reset is sound, and the argument is one line once the invariant is written
down.** DCij asserts a dependency chain from Ti's last transition to Tj's, and a
chain follows execution order, so DCij = 1 requires Ti's last transition to
precede Tj's. The transition just taken is the newest in the run. Every entry in
the active thread's row bar the diagonal therefore asserts a chain leaving the
newest transition for an older one, which no run contains. The reset is not an
optimisation that might drop something — it is what keeps the matrix's own
meaning true, and it clears **exactly** the set the ordering forbids: all of row
`a` bar the diagonal, no more.

That is also the completeness half, which is what "removes relations" was really
asking. Nothing recoverable is lost, because the row is rebuilt forward: when a
later thread Tm runs, the column update writes DCjm from any DCjl already set,
so chains out of the active thread's *new* transition are recorded as they arise
rather than carried over. With the addition half already settled in M6 — the
two-hop step is MPOR's recurrence, and the `res == 0` non-overwrite only ever
keeps an extra 1, which loses reduction rather than interleavings — A6.4's
"preserves transitive closure" has a verdict in both directions.

**Written down, the invariant is a comparison, so it ships.** The engine now
carries `thread_last_transition`, the run-order ordinal of each thread's last
completed transition, advanced where the chain is advanced. Three checks run on
every transition, inside the loop already walking the threads, under
`SYMEX_INVARIANT` and so in the `-DNDEBUG` binary (R1, M3):

| Check | What it pins |
|---|---|
| `new_dep_chain[j][a] != 1 ∨ ord[j] < ord[a]` | no chain into the newest transition starts after it — covers the `res == 0` path, which keeps a 1 recorded against an *older* transition of the active thread |
| `new_dep_chain[a][j] != 1 ∨ ord[a] < ord[j]` | no chain leaves the newest transition — this is the reset |
| `(DCjj == 1) ⇔ ord[j] ≠ 0` | the diagonal means "has run", the precondition the un-run guard reads |

Only the active thread's row and column change meaning when it takes a
transition; every other entry keeps both its endpoints. So checking those two is
checking the inductive step, at O(T) per transition inside a body already doing
O(T²).

**It discriminates.** Deleting the reset — the one-line mutant A6.4 is about —
trips the row check on the first concurrent program tried,
`regression/esbmc/19_time_var_mutex_true-unreach-call` under its own flags:

```
ERROR: goto-symex invariant violated in calculate_mpor_constraints
  condition: new_dep_chain[active_thread][j] != 1 ||
             thread_last_transition[active_thread] < thread_last_transition[j]
  MPOR dependency chain leaves the newest transition
```

and fails `unit/goto-symex/mpor.test.cpp`, which re-checks the same property
from outside the engine on every interleaving of a two-writer program — `9 < 4`,
a chain recorded backwards. Both legs were green immediately before and after
the mutation, on the same tree.

**Anti-vacuity.** The unit test counts explorations in which some thread took a
second transition, since only there does the reset have anything to clear, and
requires that count to be non-zero: 1471 assertions over 49 interleavings. The
corpus leg is every CORE/THOROUGH test in
`regression/{esbmc,esbmc-unix,esbmc-unix2}` that creates a thread, run under its
own flags — **481 tests, 0 violations** (462 to a verdict, 18 to a 30 s cap, 2
without a source file). The cap does not hide anything: the check runs on every
transition from the first, so a capped run is a run that took thousands of
transitions without tripping it.

**What this does not claim.** The runtime check enforces the direction the reset
*establishes* — no chain pointing backwards. The other direction, that no true
chain is lost, has no runtime witness, because a dropped entry leaves no trace
in the matrix; it rests on the ordering argument above. The two are the same
fact seen twice: the entries cleared are precisely the entries the ordering
forbids.

**A6.4 closed.** With it, the row §15 M9 named as the last one carrying no
verdict has one.

---

### M9 (R29 residual) — 2026-08-12, the last two shapes, and a corrected cause

M9 left `*(s.p)` and `*(o.in.p)` reporting **false SUCCESSFUL by default** and
routed the cause out of this plan: `get_reference_set` returned zero objects for
the struct spelling and one for the union, which read as the `member2t` case
taking different arms. **That reading was wrong, and only instrumenting the path
showed it.** Both spellings recurse to the same place. The lookup the struct
performs even *succeeds*: `c:@s.p` is found, with one object in it —

```
R29KEY lookup='c:@s.p' rlevel=3 found=1 objs=1
R29MEMB single='p' src=symbol      dest=1
R29MEMB single='p' src=constant_struct dest=0   <- the call that feeds MPOR
```

There are two calls, not one. The second reaches the member case with a
`constant_struct2t` source — constant propagation has substituted the struct's
*value* — and recursing into it lands on `is_constant_expr` at
`value_set.cpp:375`, which returns having inserted nothing unless the expression
is a `constant_int2t` or a `constant_union2t` under a dereference. There is no
`constant_struct2t` sub-case, so the value set comes back empty, the write
resolves to no object, and MPOR calls the two transitions independent.

**The union works for a reason that makes the asymmetry exact rather than
coincidental**: `constant_union2t` *is* one of the two sub-cases, added for
unions, so the union spelling descends into its member and finds `g` while the
struct spelling falls off the end. The dedicated `is_constant_struct2t` arm at
`value_set.cpp:470` never runs — `is_constant_expr` shadows it — which is why
reading the code suggests the case is handled when it is not. A C-Dead
candidate, recorded here rather than deleted in the same patch.

**Fix:** the constant case descends into the member the suffix names, consuming
one component per level, so nesting works by the same rule as the flat case.
Both shapes now report FAILED, matching `--no-por`;
`mpor_aggregate_ptr_race` flips **KNOWNBUG → CORE**, and
`mpor_aggregate_ptr_race_nested` pins the two-level form that a single-level
descent would still lose.

Each test was mutation-checked rather than assumed, and one earned its place
only on the second attempt. A binary built from the unpatched value set reports
SUCCESSFUL on the flat test, which kills the whole-fix mutant by measurement.
`_nested` is driven through two descents (`consumed=2 remain='.p'`, then
`consumed=1 remain=''`), so a single-level descent loses it. `_prefix` exists
because `p` is a declared sibling of `p2`: the naive "first declared name that
is a prefix" reading resolves the write to the wrong global and the race
vanishes, and **that mutant is invisible to every other test in the set** — the
anonymous-member test cannot see it, because its struct declares one member.
Two candidate tests were written, mutation-checked, and deleted for asserting
nothing: a punned-dereference case that reports FAILED on the unpatched binary
too, and the SUCCESSFUL-expecting case discussed below.

**Two defects review found in that fix, both confirmed against `--no-por` and
both now closed.** They are recorded because each is a *false SUCCESSFUL* of
exactly the class this entry exists to remove, and the first was introduced by
the fix itself.

*Selecting the component by scanning for the next `.` or `[` is wrong.* Member
names are not C identifiers: clang names a C11 anonymous member
`struct Outer::(anonymous at main.c:8:3)`, whose text contains `.`, so the scan
cut the name apart, matched nothing, and the race was pruned again. The
discriminating evidence is two programs differing only in a `#line`-controlled
filename — a dotted name verifies SUCCESSFUL, a dot-free one FAILED. The
leading component is now the longest *declared* name the suffix continues on a
component boundary, which is delimiter-independent by construction; a tie
resolves to no match rather than to a guess.

*The constant-union arm never consumed its suffix.* `get_value_set_rec` pushes
`"." + init_field` for a `constant_union2t`, and the arm passed that straight
into the member's own type, where it named nothing — so `*(u.in.p)` was pruned
whether or not an outer struct wrapped it. Pre-existing, and reachable before
this entry, but the struct descent now feeds it suffixes it never saw. It
consumes the initialised member's component; a component naming a *different*
member is punning this analysis cannot follow and passes through unchanged, so
no precision is lost.

A third review finding is taken but closes nothing on its own: a lookup failure
now contributes `unknown` rather than nothing, per the contract at
`value_set.h:603-605`. That is the correct value-set semantics — empty asserts
"points at nothing" to every consumer — but `resolve_pointer_target`
(`execution_state.cpp:945-947`) discards any entry that is not an
`object_descriptor2t`, so MPOR still sees nil. **The invariant worth stating at
that boundary is that empty means unanalysable, not harmless**; defending it on
the consumer side would make the next R29-class residual cost precision instead
of soundness. Recorded, not done here.

**Every test here expects FAILED, and that is forced rather than lazy.** The
coverage gate asked for the missing half of the two-test rule — a program whose
race is *correctly* pruned, pinning that the descent does not over-approximate.
No such test can exist for MPOR. Two mutations were built to kill one: selecting
the shortest matching component instead of the longest, and selecting component
0 unconditionally. **Both left the verdict SUCCESSFUL.** The reason is
structural: the value set steers only which interleavings MPOR explores, while
the data the program moves comes from constant propagation, so a wrong or
over-wide set costs *interleavings* and never the verdict of a correct program.
Under-approximation hides a real race and shows up as SUCCESSFUL; over-
approximation shows up as run time. **Only the FAILED direction carries signal
here**, and a SUCCESSFUL-expecting test would have asserted nothing — it was
written, mutation-checked, and deleted. Worth remembering the next time this
plan is asked for a negative regression test on a pruning decision.

Regression scope: 598/603 `esbmc-unix` + `esbmc-unix2` pass at `-j8`. All five
failures are the 120 s cap, not verdict changes: each passes standalone —
`03_boundedBuffer` 93.0 s, `github_2513_1` 84.6 s, `github_595` 90.1 s,
`github_6480_deepening` 82.7 s, `01_pthread60` 107.7 s. Unit tests 643/643.
The widening this entry introduces was checked for cost rather than assumed
free: `01_pthread60` runs 104.95 s unpatched against 106.14 s patched, +1.1%,
and none of the five declares a constant aggregate holding a pointer, so none
reaches the new arms at all.

**What this does not close.** R29's row stays open as H-A6's completeness
obligation: this fixes the seven shapes now enumerated, and says nothing about
shapes it did not. That the census's own five missed both defects above is the
point — the enumeration is the weak step, not the fix. One further shape is
known and unexplained: struct-to-struct punning (`((struct B *)&a)->q`) never
reaches the constant-struct arm at all and reports SUCCESSFUL. It is strict-
aliasing UB, so no soundness claim is made, but it is the next probe R29's
completeness row needs.

---

### M9 (H-A6 re-census) — 2026-08-13, 21/21, and what that is not

The census of §15 M9 (H-A6) is the artefact that pinned R29, so it is also the
one that says whether R29 is gone. Re-run against the patched binary on the same
method — writer reaches `g` through one access shape, `main` reaches it
directly, `--no-por` is the reference — **all 21 shapes now agree**, against 16
of 21 when the census was written. The ten aggregate shapes were re-run under
**both Bitwuzla and Z3**, matching the dual-solver standard the original used;
no disagreement.

The census grew by the shapes this round's defects taught it to ask about:
anonymous member, struct-in-union, union-in-struct, three-level nesting, and
prefix-named siblings. Four of the five are shapes the original enumeration
would have had no reason to include, which is the honest reading of what the
first census was worth — it found five real defects and was blind to four more
that the *fix* for those five had to discover.

**H-A6 does not close, and the reason is not modesty.** The row claims
completeness over every access shape; 21 passing shapes is an enumeration over
the shapes someone thought of, and this round had already demonstrated twice
that the thinking-of is the weak step.

**Then extending the census by two shapes demonstrated it a third time, within
the hour.** The paragraph above originally ended "no known counterexample". It
was wrong when written:

| Shape | Write | MPOR | `--no-por` |
|---|---|---|---|
| address-of member | `int **pp = &s.p; **pp = 1` | SUCCESSFUL | FAILED |
| struct-to-struct pun | `*(((struct B *)&a)->q) = 1` | SUCCESSFUL | FAILED |
| **control** | `int *lp = *pp; *lp = 1` | **FAILED** | FAILED |

Both dual-solver confirmed. The second is strict-aliasing UB and carries no
soundness claim. **The first is not**: `&s.p` is a well-defined `int **`, and
this is a false SUCCESSFUL on ordinary C in the default configuration. It is
R29's mechanism one level further out — R18 followed chains of symbols, R29
followed the aggregate step, and this puts an `address_of` in front of the
aggregate step — and the boundary is syntactic in the same way, since the local
copy restores detection. Recorded as **R31** and pinned KNOWNBUG as
`mpor_aggregate_ptr_race_addrof`, with `..._addrof_local` as the CORE control,
the same pairing R29 was filed under. Not fixed here, for the reason the
original census gave for not fixing R29: widening what MPOR treats as
conflicting needs its own soundness argument, not an append to a census.

So the row is **refuted again** rather than "no known counterexample", and the
23-shape census is worth exactly what the 21-shape one was — the defects it
happened to enumerate. What is now empirically established is not that the
resolution is complete, but that **every extension of this census so far has
found something**, which is the strongest available argument that the row should
not be discharged by enumeration at all.

The next section extends it to 28 and finds, among other things, that the 21/21
claimed above was itself over-stated.

---

### M9 (R31 fix) — 2026-08-13, the offset spelled back out

**R31's row pinned the mechanism exactly and then named the wrong component.**
It read the local-copy boundary — `int *lp = *pp; *lp = 1;` detects the race
that `**pp = 1` does not — as placing the gate "in the resolution, not the value
set", and pointed at `mpor_lock_array_key` as the precedent a fix would follow.
The boundary is real; the inference from it was not. By the time
`value_sett::assign` records `lp`, symex's dereference pass has already rewritten
the right-hand side `*pp` into the `member2t` `s.p`, and the member arm keys
`c:@s.p` directly. `resolve_pointer_target` builds a `dereference2t` of its own
and hands it to `get_reference_set` raw, so it lands in the dereference arm,
where the member survives only as a byte offset. The local copy therefore never
separated MPOR from the value set — it separated *rewritten by symex* from
*raw*, and the fault was in the value set on both sides. Worth keeping as a
method note: "shape A works, shape A′ does not, so the fault is in the consumer"
holds only when the two shapes reach the consumer by the same route.

The first version of this section blamed the boundary on simplification instead
— `get_value_set` simplifies before descending (`value_set.cpp:193`) and
`*(&s.p)` folds to a member — which is true of the code and false of this
program. Two measurements refute it. Making the pointer unfoldable
(`pp = c ? &s.p : &t.p`, then the same local copy) still detects the race on an
unpatched binary, and `lp`'s value set is still the precise `{<g, 0, 1, int>}`
though `c:@pp` now holds two descriptors with the member erased in both — a
precision no fold could supply. Const propagation is beside the point as well:
`pp` is a global written before a thread starts. The rewrite, not the fold, is
what puts a `member2t` in front of the value set.

**The gap itself is one piece of bookkeeping.** An object descriptor names an
aggregate and a byte offset (`<s, 0, 8, struct S>`); value-set entries are keyed
one field path at a time (`c:@s.p`). The dereference arm of `get_value_set_rec`
looked the base object up under the caller's suffix and dropped the offset, so
the entry holding the answer was unaddressable — and empty, to every consumer,
asserts "points at nothing". `collect_offset_paths` walks the offset back into a
path and the arm asks again under each one. It accumulates in bits as
`member_offset_bits` does, so it is the exact inverse of the walk that built the
descriptor, and it yields a path only when the descent lands on the type being
dereferenced. The unrefined lookup stays, which makes the change monotone: it
can add objects to a value set, never remove one.

**Fixing it in MPOR would have fixed nothing, and that was measured rather than
argued.** The cheap alternative the first diagnosis suggests is a `simplify()` in
`resolve_pointer_target`, folding `*(&s.p)` as `get_value_set` would. It was
built on top of a reverted `value_set.cpp` and run, in both placements the
sentence admits — on the renamed pointer and on the dereference built from it —
and every one of the six race shapes stayed **SUCCESSFUL**, the pinned
reproducer included. The reason is the paragraph above: there is no `&s.p` in
the expression to fold, because the member was erased when `pp`'s value set was
written, not when it was read. A narrow fix aimed at the symptom the first
diagnosis described would have shipped as a no-op that the census then blamed on
the shapes.

The merged-pointer shape still earns a test of its own, for the weaker claim
that survives: `pp = c ? &s.p : &t.p; **pp = 1;` reaches the descent with two
descriptors and no constant anywhere, so it is the one shape that could not be
rescued by *any* folding, wherever placed. It detects the race under MPOR and
`--no-por` alike after the fix.

**The census grows to 28, and 21/21 was over-stated.** Re-run against a binary
carrying R29's fix but not this one, the shapes give **22/28**, not 26/28:
besides the two the section above recorded, `int **ap = a; **ap = 1;` — an array
element reached through a pointer *into* the array — was also a false
SUCCESSFUL, and the re-census had listed "array elements (constant, symbolic,
via pointer)" among its passing sixteen. Whatever spelling "via pointer" had
there, it was not this one. The 21/21 was true of the twenty-one programs run
and false of the claim they were taken to support.

| Shape | Write | pre-fix MPOR | post-fix MPOR |
|---|---|---|---|
| address-of member | `int **pp = &s.p; **pp = 1` | SUCCESSFUL | **FAILED** |
| … at a nonzero offset | `struct S { int *q, *p; }` | SUCCESSFUL | **FAILED** |
| … two levels down | `int **pp = &o.in.p` | SUCCESSFUL | **FAILED** |
| … union member | `int **pp = &u.p` | SUCCESSFUL | **FAILED** |
| array element via pointer | `int **ap = a + 1; **ap = 1` | SUCCESSFUL | **FAILED** |
| merged pointer † | `pp = c ? &s.p : &t.p` | SUCCESSFUL | **FAILED** |
| struct-to-struct pun | `*(((struct B *)&a)->q) = 1` | SUCCESSFUL | SUCCESSFUL |

† not one of the 28: it was written afterwards, to test the fix's *site* rather
than another arm of its descent, so the six pre-fix disagreements the counts
above give are the other six rows.

`--no-por` reports FAILED on every row of both columns. **27 of 28 shapes agree**
after the fix; the survivor is the strict-aliasing pun, which carries no
soundness claim and never reaches the descent at all.

**Each arm is pinned by exactly one test, and that was measured rather than
argued.** Four mutants were built and run — the array arm removed, a union laid
out end to end, a struct treated as overlaid, and the struct arm matching only
direct members instead of recursing:

| Mutant | Test that dies | Tests that survive |
|---|---|---|
| array arm removed | `_array_decay` | the other four |
| union laid out end to end | `_addrof_union` | the other four |
| struct treated as overlaid | `_addrof_offset` | the other four |
| direct members only, no recursion | `_addrof_nested` | the other four |
| whole patch removed | all six race tests | `_addrof_local`, `_addrof_locked` |
| `simplify()` in `resolve_pointer_target` instead | all six race tests | `_addrof_local`, `_addrof_locked` |
| `esize > 0` guard removed | `_zero_size_element` (aborts, no verdict) | the rest |

The four arm mutants ran against the five tests that existed then;
`_addrof_merged` was added afterwards and pins no arm of its own — it walks the
same struct arm `_addrof` does. What it pins is the *site*: it is the only shape
that survives every mutant of the narrow fix, because it carries no constant for
any fold to reach. The union case earns its row only because the pointer is
declared *second*: a union whose pointer comes first is reached by a
struct-shaped walk too, so the obvious spelling of that test would have covered
the arm without pinning it. `mpor_aggregate_ptr_race_addrof` flips KNOWNBUG →
CORE, and `..._addrof_local` stays the control that fails if the working shape
regresses.

**The coverage gate blocked this change twice, and both were fair.** Running it
on the diff returned BLOCK on two counts. First, all seven tests asserted
`VERIFICATION FAILED`: nothing pinned the *passing* direction, which for a patch
that only ever **adds** points-to targets is the direction most at risk —
nothing asserted that a correct program stays correct. `..._addrof_locked` fills
that in, the same aggregate-held pointer under a mutex, and it is the only test
here that walks the new descent and expects SUCCESSFUL. Second, the `esize > 0`
guard in `collect_offset_paths` had no test and a process abort behind it:
`type_byte_size` returns 0 for a zero-length array's element type, and without
the guard `offset % esize` reaches `error("Division by zero.")` in
`big-int/bigint.cpp`, which is `fprintf` + `abort()`.
`mpor_aggregate_ptr_zero_size_element` pins it, and the shape is fussier than it
looks: `BigInt` short-circuits equal operands before the divide, so `0 % 0`
returns 0 and only a **nonzero** byte offset into the zero-size element reaches
the abort. The test dies under the mutant by producing no verdict at all rather
than a wrong one.

Three sites remain uncovered and are triaged rather than tested. The
`array_size_excp` handler is defensive: three candidate witnesses were built and
measured, and none puts `collect_offset_paths` on the stack when the throw
happens, because a symbolic offset clears `offset_is_set` and skips the descent
before it starts — the throwing shapes and the entered shapes do not intersect.
The `offset == 0 && type == target` fast path in `offset_paths` does fire in
ordinary nested-deref code, but no mutant of it is observable: delete it and
`collect_offset_paths` hits the identical test one frame down, pushes `""`, and
the caller re-issues a call byte-identical to the unrefined one. It is a
de-duplication guard that saves a vector and a try block on the hottest path in
symex, kept for that and not for correctness. A test written to green it would
be theatre. One further note worth carrying: `..._addrof_local` executes *none*
of the new code, so it is a behavioural control and not a coverage one — it
should not be deleted as redundant with `..._addrof` on coverage grounds.

**Code review changed the code as well as the record.** Beyond **R33**, which it
found outright, the review closed three divergences between the new walk and the
one it claims to invert. `size_bits` resolves symbol types through `ns.follow`
before measuring and the inverse did not, so a typedef'd aggregate lost its path;
it now follows too. The exception handler cleared every path already collected,
which reverts that object to the pruning behaviour this change exists to remove
— it now stops the descent and keeps what it found, which is sound because a
path is only ever appended on an exact type match, and members after an unsized
one are unreachable by a constant offset regardless. And `struct_union_members`
and `struct_union_member_names` both return **by value**, so the walk was
heap-allocating two vectors and bumping N refcounts at every level of every
dereference in symex; it now binds const references off the concrete type. The
outer `try` and the duplicated base case in `offset_paths` went with them.

**Cost was measured, not assumed.** `01_pthread60`, the heaviest pthread case in
the corpus, runs 108.7 s / 114.7 s unpatched against 111.3 s / 112.8 s / 120.8 s
patched — each side landing inside the other's range, so no effect separable
from ±6 s of run-to-run variance. The fast path is why: `offset == 0 && type ==
target` returns before any walk, which is every dereference of a scalar through
a plain pointer.

**What this does not close.** The pun shape, as before. And a descriptor whose
offset is *not* constant (`offset_is_set` false) is skipped rather than
enumerated over every type-matching path. This paragraph first called that "a
conservative gap with no known witness", on the strength of one shape built to
try it — `pp = &arr[i].p` with symbolic `i`, recorded as detecting its race by
another route. **Both halves of that were wrong**, see §15 M9 (R32) and (R32
fix). A second shape witnessed the gap within the hour, and the shape offered as
evidence *against* it turns out to have been a false SUCCESSFUL itself, measured
against this very commit — so the round did not lack a witness, it held one and
misread it. It is a residual, tracked as **R32**, not a gap.
And H-A6 stays refuted on the same grounds as before, with two further data
points: the round that closed the census at 21/21 had itself missed a shape, and
the round that fixed R31 declared a witnessless gap that a single further probe
witnessed. The enumeration keeps being wrong about its own results, not merely
incomplete.

---

### M9 (R33) — 2026-08-13, the offset that never survived to be walked

R31's fix went to code review, and the review found a false `SUCCESSFUL` the
census had not: `struct S { long pad; int *v[2]; }; int **pp = &s.v[1];`. Both
halves of that address work in isolation — a member at a nonzero offset is
`..._addrof_offset`, an array element via a pointer is `..._array_decay`, and
both detect their race — and only the composition failed. A 2×2 over base and
index offsets isolates it to one branch:

| base offset | index offset | verdict |
|---|---|---|
| 0 | 8 | FAILED (correct) |
| 8 | 0 | FAILED (correct) |
| **8** | **8** | **SUCCESSFUL (false)** |
| byte offset 16 reached by two members | — | FAILED (correct) |

The last row is the control: same struct, same byte offset, same `int *` target,
different route. So the discriminator is how the offset was built, not what it
is.

The cause is one branch in the index arm of `get_reference_set_rec`, and it
predates R31 by a long way. It added a constant element offset only when the
base offset was **zero**, and otherwise fell through to the unknown-offset
branch, which clears `offset_is_set`. R31's walk requires a constant offset, so
it skipped, and the unrefined lookup missed as before. The member arm one screen
below had been composing correctly the whole time (`o.offset += offset_in_bytes`).

The fix is to compose whenever the base offset is set. It is identical to the
old code on the old domain — `offset_is_zero()` is defined as `offset_is_set &&
offset.is_zero()`, and `+=` onto a zero offset is assignment — so the only
behaviour that changes is the case that was abandoned. Note the direction: this
makes a descriptor *more* precise, replacing "offset unknown" with a definite
offset, which is the one change in this area that could be unsound if the
arithmetic were wrong. It is the same arithmetic the member arm already
performs, and `mpor_aggregate_ptr_race_member_index` pins the result.

Worth recording as a method point, since the plan keeps asking what the census
is worth: this defect sat in a two-line branch, on a shape more common than
several the census does cover, and twenty-eight enumerated shapes walked past
it. A reviewer reading the *code around* the fix found it in one pass. The
census generates shapes from a model of what could go wrong; reading the
neighbouring branch does not need that model to be right.

---

### M9 (R32) — 2026-08-13, the witnessless gap, witnessed

The section above closed by naming one thing R31's fix does not cover — a
descriptor whose offset is not constant — and judging it witnessless because the
one shape tried for it detected its race by another route. The next shape tried
witnessed it:

```c
int g = 0;
int *a[2] = {&g, &g};
int **ap;
int i = nondet_int();
__ESBMC_assume(i >= 0 && i < 2);
ap = &a[i];          /* symbolic index -> descriptor offset unset */
/* thread: **ap = 1;   main: g = 2; */
```

**`VERIFICATION SUCCESSFUL` by default under both Bitwuzla and Z3, `FAILED`
under `--no-por`.** The same program with `a[1]` in place of `a[i]` reports
FAILED, so the discriminator is the symbolic index and nothing else. This is
well-defined C — the index is assumed in bounds — so the false SUCCESSFUL is not
excused by UB the way the punning shape is.

`--show-symex-value-sets` shows the erasure in one line: `c:@ap = { <a, *, 8,
signed int * [2]> }`, where `*` is the unset offset, while the entry holding the
answer is `c:@a[] = { <g, 0, 1, signed int> }`. R31's walk needs a constant to
spell back out, finds none, and skips — leaving the unrefined lookup of `c:@a`
to miss `c:@a[]` and report an empty value set, which every consumer reads as
"points at nothing".

The fix is the branch R31's section already named and declined to build: when
the offset is unset, enumerate *every* type-matching path instead of the one
path an offset selects. For an array that is just `[]` regardless of index,
which is exactly how the value set keys it; for a struct or union it is every
member whose type matches. It stays monotone for the same reason R31's walk
does — paths are only ever added. Deliberately not built in the same change as
R31, so that R31's mutation evidence keeps referring to the code it was measured
against.

Recorded as **R32**, pinned by
`regression/esbmc-unix/mpor_aggregate_ptr_race_symbolic_offset`, with
`..._array_decay` as the constant-index control that must keep passing.

**The assertion leg is the one thing local runs cannot check, and the risk it
covers was measured another way.** CI builds `Debug`; a local `RelWithDebInfo`
tree defines `NDEBUG`, so no `assert` in `value_set.cpp` is exercised by any run
recorded in this document. That matters here for one specific reason: the new
code calls `get_value_set_rec` with the *same object* as the unrefined lookup
beside it but a **non-empty suffix**, and two arms of that function assert
`suffix == ""` — the `malloc`/`alloca`/`realloc` and `cpp_new` side-effect
cases. If an object could reach those arms, this change would turn a passing
assertion into a firing one, invisibly to every build used here.

A Debug rebuild was not available (18 GB build tree, and the disk had reached
100%), so the condition was instrumented instead: a `fprintf` at the entry of
`get_value_set_rec` on exactly `is_sideeffect2t(expr) && !suffix.empty()`. It
fires **zero times** across the 26 `mpor_aggregate` shapes, 500 core `esbmc/`
tests and 250 `esbmc-unix` tests. The zero is not vacuous — widening the same
probe to `is_symbol2t` fires 57 times on a single test, so the instrumentation
is live. A side effect never reaches the value set with a suffix, which is what
the arm's own comment says: SSA assignments have their side effects removed
before this code sees them. The obligation is discharged as **T1 for that
assertion**.

That left the other twenty-two assertions in the file, and the argument for
ignoring them was weaker than it looked: an assertion depending only on the
expression was already reachable with the same expression before this change,
but a new suffix does not stop at the symbol arm — it flows into
`get_constant_value_set`, which recurses into members with what remains of it.
So the whole file was re-armed rather than reasoned about. With `NDEBUG` on,
`assert` expands to nothing; redefining it *after all includes* as a
non-aborting `fprintf` re-arms every one of the 23 without touching a header,
which is what makes this safe where a `-UNDEBUG` rebuild is not — that one
changes inline bodies shared across translation units and corrupts the heap by
ODR. **No assertion in `value_set.cpp` is violated** across the 26
`mpor_aggregate` shapes, 500 core `esbmc/`, 300 `esbmc-unix` and 300
`esbmc-cpp/cpp` tests. The binary was checked to contain the probe's format
string and the stringified conditions first, so the zero is a measurement rather
than a macro that failed to expand.

**A residual neither R31 nor R32 closes: the inverse lives away from its
forward.** Both reviews raised this independently, and it is the most useful
thing either said about the shape of the code rather than its content.
`collect_offset_paths` inverts `member_offset_bits`
(`src/util/expr/type_byte_size.cpp`) for struct members and the index arm of
`get_reference_set_rec` for array elements, but sits in neither file. Every rule
the two directions must agree on — padding as explicit members, unions overlaid
at zero, bits for members and bytes for elements, `ns.follow` before measuring —
is therefore held in step by a comment. Two of the defects fixed here are that
disagreement made concrete: R31 is the inverse not existing at all, and the
`ns.follow` omission review caught was the forward walk resolving symbol types
where the inverse did not.

The suggested repair is to move the inverse next to its forward counterpart —
`member_paths_at_offset(type, offset, target, ns)` in `type_byte_size.{h,cpp}` —
which co-locates the conventions, makes the pair directly unit-testable in
`unit/` without standing up a `value_sett`, and offers the same inverse to
`dereferencet`, which faces the identical descriptor-to-field-path problem. That
last point is the one with teeth: both walks are file-`static` today, which is
why every piece of evidence for them in this document is an end-to-end MPOR race
rather than a Tier-B unit test, against this plan's own stated preference.

**Not done here, and the trigger for doing it has not cleanly fired.** The R32
review set the condition as "a third defect of this family". R33 is adjacent
rather than a third instance: it is a *forward*-direction bug, an offset that
was never composed, in the very `get_reference_set_rec` arm the inverse mirrors.
Counting it would be convenient rather than accurate. The honest position is
that the family stands at two, the coupling is real and now recorded, and the
move is a separate change that should not enlarge a patch already spanning four
defects. **Done as that separate change**, §15 M9 (R31/R32 residual) — not
because a third defect fired the trigger, but because the missing Tier-B
evidence did.

---

### M9 (R32 fix) — 2026-08-13, and the witness that was there all along

Fixed as the section above specified: `collect_offset_paths` gains an
`offset_known` flag, and on the unknown route it takes every path of the
dereferenced type instead of the one an offset selects. Sizes are not consulted
on that route at all — there is no offset to place, so nothing to measure — which
also keeps the `array_size_excp` and `esize == 0` handling on the constant route
where the tests for them live. The reproducer reports FAILED under Bitwuzla and
Z3 alike.

**The array arm alone did not pin it, and the mutant said so.** The first cut
shipped one test, `..._symbolic_offset`, whose descent is array → element with no
struct in it. Crippling the *struct* arm of the new route — descend into member
0 only — left all 21 tests passing. `..._symbolic_struct_member` (`&arr[i].p`,
pointer declared second) kills that mutant, and it has to be declared second for
the same reason `..._addrof_union` does: with the pointer first, member 0 is the
answer and a crippled walk finds it anyway.

| Mutant | Test that dies |
|---|---|
| unknown route removed entirely | `_symbolic_offset`, `_symbolic_struct_member` |
| unknown route descends into member 0 only | `_symbolic_struct_member` |

**The witness was in hand a round earlier and was misread.** R31's closing
paragraph justified "no known witness" with `pp = &arr[i].p`, recorded as
detecting its race by another route. Measured against the commit that paragraph
describes, that program reports **`VERIFICATION SUCCESSFUL`** — as does the
single-member spelling of it, and as does the `int *a[2]` shape that later became
R32. The round had a witness, ran it, and wrote down the opposite of the verdict.
That is a different failure from the census's usual one: not a shape nobody
thought of, but a shape that was tried and whose result was recorded wrong. It is
the fourth claim in this document's R31 material to be falsified by re-measuring
it, after the narrow-fix claim, the simplification story and the 21/21.

`..._symbolic_offset_locked` is the passing direction, and it matters more here
than elsewhere: the unknown route is the widest thing this walk does, so it is
the most likely to turn a correct program into a false alarm. It does not.

Cost is unchanged on the corpus. `01_pthread60` 102.8 s against 103.4 s before
this change, `ch13_10` 106.6 s against 106.6 s, `github_5868_string_conversions`
83.9 s against 82.9 s. The sweep was later widened to the core C suite as well:
**1737 `esbmc/`, 620 `esbmc-unix`, 775 `esbmc-cpp/cpp`, 307 `cbmc`, 164
`floats`** and a 550-test sample of `python/` (that suite does not fit the
five-minute cap, so it was sampled in two disjoint slices rather than claimed
whole). Every failure in those runs passes when re-run serially — they are `-j`
over-parallelisation timeouts — with one exception worth recording, because it
looks like the regression this change could plausibly have caused and is not
one. `regression/esbmc/github_4634` exceeds the harness's hard 120 s cap even
standalone. Measured against the pre-session binary it takes **134.3 s / 131.4
s**, and against the patched one **133.1 s / 133.7 s**: the same range, and over
the cap on both. It is a pre-existing failure, not a cost regression — and it is
the shape most at risk, being pointer-heavy and near the cap, so it was worth
the two builds to settle rather than assume.

**Review turned the flag into two functions, and refuted the cost worry
properly.** The `offset_known` flag threaded a *type-directed enumeration* —
which consults no size, catches no `array_size_excp` and ignores the offset —
through the offset walk, forking all three arms and leaving `offset_bits`,
`start_bits` and an `esize` initialiser live but unread on the unknown route.
Worse, `offset % esize` was a division by zero on that route, prevented only by
a ternary's short-circuit: the one line in the change a future reader could
break by hoisting it. Splitting `collect_typed_paths` out is shorter than the
flag was and deletes all of that. It also fixes a measured defect the flag
introduced: the two functions' empty-path conditions had drifted apart, so on
the unknown route `offset_paths` returned `""` and the caller repeated its own
unrefined lookup verbatim — instrumentation counted this **20 times per run** in
three C++ container tests, which is also the first evidence that this route's
blast radius reaches well past the MPOR suite. The dispatcher now drops the
empty path for both walks, on the *followed* type, which closes a second
instance of the same drift that predates R32.

The blow-up question was settled by measurement rather than by the corpus being
quiet. A naive pre/post comparison makes the patch look **2× faster**, purely
because the pre-patch binary misses the race and explores to exhaustion; matched
on verdict with mutex-protected variants, the widening costs **+1.0 %** at 800
same-typed members and **+1.1 %** at 1024 leaves of a nine-deep doubling struct.
The array arm collapses `T[1000000]` to a single `[]`, so extents never multiply
the walk, and any type large enough to make the walk costly has already made
symex and solving costlier still.

Two findings worth carrying. The unknown route is a small *soundness gain*
beyond R32: the offset walk drops paths when `type_byte_size` throws on a
variable-length element, and the size-free route does not, so a target held
inside a VLA is now reachable where it previously was not. And the widening
nudges the `--no-reachable-memory-leak` defect recorded as **#5400**, which uses
MAY-points-to to *exclude* objects from the leak set: a larger value set can
suppress a leak report there. That is the unsound direction, it is pre-existing
and out of scope here, but it is the one place where widening this analysis is
not free.

Review also produced seven further witnesses of R32 at shapes the tests do not
cover, all flipping SUCCESSFUL → FAILED across the patch, and one of them earned
a test: a struct whose matching member is reached only past members of
non-matching type. A walk that stopped at the first non-contributing member
would have survived every test above it. It does not survive
`..._symbolic_skip_mismatch` — and, measured, it does not survive
`..._symbolic_union` either, whose leading `long pad` is the same trap by
accident.

The size-free route's *reason for existing* went untested until the gate pointed
at it. Every test above reaches the typed walk through its member loop; none
reached the case the doc comment claims, a target inside an element of no
constant size. `..._vla_element` does: `int *arr[2][n]` with symbolic `n` yields
the path `[][]` and a FAILED verdict, where the offset walk throws out of
`type_byte_size` and returns nothing. It is pinned by its own mutant — giving
the typed walk a `type_byte_size` call that bails on the throw kills that test
**and no other** of the twenty-six.

---

### M9 (census re-run) — 2026-08-13, 22/22, and the two that are left

With R31, R32 and R33 all fixed, every `mpor_aggregate_ptr_*` shape in the
repository was re-run under the default configuration and under `--no-por`, and
the two verdicts compared directly rather than against a `test.desc`:
**22 of 22 agree**, the two SUCCESSFUL-expecting controls included. This is the
first round whose claim is reproducible from the tree — earlier rounds counted
programs that lived only in a scratch directory, which is how the 21/21 came to
be over-stated and how R32's witness came to be recorded with the wrong verdict.

Two shapes outside the repository still diverge, and both are undefined
behaviour, so neither carries a soundness claim:

| Shape | MPOR | `--no-por` |
|---|---|---|
| struct-to-struct pun, `*(((struct B *)&a)->q) = 1` | SUCCESSFUL | FAILED |
| `void **pp = (void **)&s.p; *(int *)*pp = 1` | SUCCESSFUL | FAILED |

Both read an object through an lvalue of a type C11 **6.5p7** does not permit —
`void *` is not compatible with `int *`, nor a qualified or sign variant of it,
nor a character type — so a conforming program reaches neither. The second is
worth recording anyway, because the cast is not the barrier on its own: the
*same* cast over a bare pointer (`int *p; void **pp = (void **)&p;`) detects its
race correctly. It is the combination of a cast with an aggregate descriptor
that misses, since the walk matches the dereferenced type exactly and a cast puts
the member out of its reach. Relaxing the match to same-width pointer types
would close it; nothing in scope requires that, and doing it on UB alone would
widen the analysis to serve a program the standard does not define.

So the honest statement of where H-A6 stands is: every shape this census
contains, and every shape in the repository, now agrees — and that is a
statement about 22 programs, not about pointer resolution. The row stays
refuted. Four claims in this material have now been falsified by re-measuring
them, one of them a recorded verdict that was simply wrong, which says more
about the method than any of the individual defects do.

---

### M9 (post-refactor sweep) — 2026-08-13, 621/621, and five failures that were not

The sweep recorded above predates the commit that split `collect_typed_paths`
and the aggregate literals out of their callers, so it could not speak for the
tree that shipped. Re-run on the full concurrency suite, **`esbmc-unix` is
621/621** with no wrong verdict anywhere.

It did not read that way at first. The suite reported **five** failures at
`-j4`, all at the 120 s harness cap, and two of them — `github_2513_1`
(`--add-symex-value-sets`, `--unlimited-k-steps`) and `03_boundedBuffer`
(`--context-bound 2 --no-slice`) — sit squarely in the code this branch widens,
which is the shape a cost regression would take. Re-run serially, every one
passes well inside the cap:

| Test | `-j4` | serial |
|---|---|---|
| `github_2513_1` | timeout | 81.9 s |
| `github_6480_deepening` | timeout | 83.1 s |
| `03_boundedBuffer` | timeout | 94.0 s |
| `01_pthread60` | timeout | 103.1 s |
| `github_595` | timeout | 107.2 s |

`01_pthread60`'s 103.1 s lands on the 102.8 s this document recorded for the
patched binary and the 103.4 s for the pre-patch one, which is the check that
turns "passes serially" into "unchanged by the patch" — a serial pass alone only
rules out contention, not cost.

**An earlier run of the same suite reported 305 of 621 failing, and none of them
were real.** `src/esbmc/esbmc` was relinked mid-run; during the link the file is
`-rw-rw-r--` and short of its final size, so `testing_tool.py` reports
`PermissionError` as a *test* error indistinguishable from a failure. The
signature separates cleanly — a sub-second failure is a relink, a 120 s failure
is the cap — and `.ninja_log` dates the relink. The trigger is worth recording
because it is self-inflicted by the suite: the build globs `regression/` with
`CONFIGURE_DEPENDS`, so artefacts a test run leaves behind make the *next*
`ninja` re-run CMake and relink, and even `ninja -n` runs the regeneration step
for real. Settle the build to completion before measuring anything.

---

### M9 (R31/R32 residual) — 2026-08-15, the inverse moves next to its forward

The residual both the R31 and the R32 review raised — *the inverse lives away
from its forward* — is closed. `collect_offset_paths` and `collect_typed_paths`
were file-`static` in `value_set.cpp` while the walks they invert are
`member_offset_bits` (`src/util/expr/type_byte_size.cpp`) and the index arm of
`get_reference_set_rec`. Every convention the two directions must agree on was
therefore held in step by a comment. Both now sit in `type_byte_size.cpp` as
`member_paths_at_offset` and `member_paths_of_type`, beside the forward walk;
`value_sett::offset_paths` keeps only the dispatch and the empty-path rule,
which is value-set-specific.

**The move is behaviour-preserving, and that is checked rather than asserted.**
Each moved body diffs identically against the version at `fd6f75d923` once the
`overlaid`/`members`/`names` triple is rewritten to the `aggregate_memberst`
helper that replaces it — the offset walk exactly, the typed walk modulo one
blank line. `esbmc-unix` is **621/621** and the 26 `mpor_aggregate_ptr_*` shapes
all pass. Three tests failed at `-j8` on the 120 s cap and pass serially, the
signature §15 M9 (post-refactor sweep) already records; `01_pthread60` at
**103.05 s** lands on the 103.1 s recorded there, which is what separates
"passes serially" from "unchanged by the patch".

**What the move buys is the evidence, not the tidiness.** Both walks being
file-`static` is why every piece of evidence for them in this document is an
end-to-end MPOR race, against this plan's own stated preference for Tier B.
`unit/util/type_byte_size.test.cpp` is that Tier-B test: 9 cases, 40 assertions,
no `value_sett` and no solver. It pins the forward/inverse round trip over every
member of a padded struct, nested descent, R33's member-plus-element
composition, the union overlay, `ns.follow` on a typedef'd member, the
offset-vs-typed discriminator that is R32, the variable-length element only the
typed walk reaches, and the empty path the dispatcher keys on.

**Nine mutants, all killed — but only four of them by the suite as first
written.** Review mutated the moved code independently and found five survivors,
each with a measured witness, and each a behaviour the walk is entitled to claim
only if it is checked:

| Mutant | Witness | Killed by |
|---|---|---|
| `ns.follow` dropped, offset walk | typedef'd member invisible | symbol-type case |
| union members accumulate like struct members | second member unreachable at 0 | union case |
| `offset % esize` dropped | element 1 loses its path | composition case |
| `[]` suffix dropped, typed walk | variable-length member unreachable | variable-length case |
| `ns.follow` dropped, **typed** walk | `.in.p` → `{}` | *added* — the original claim that one case killed both walks' `follow` was wrong; it killed the offset walk's |
| `offset == 0 &&` dropped | byte 12, mid-pointer, yields `.v[]` | *added* — this guard is the whole difference between an inverse and a "holds a target somewhere below" query |
| member bound `<` → `<=` | one-past-end of `v` wraps to `.v[]` | *added* — invisible until the array is moved off the end of the struct |
| unmeasurable member `return` → `continue` | offset 8 attributed to `.q` | *added* — invisible until the variable-length member is moved off the end |
| `esize > 0` guard dropped | **SIGABRT**, `BigInt` modulo by zero | *added* — a zero-sized element array; the guard was the only thing between the walk and an abort |
| array-arm `array_size_excp` catch swallowed | unmeasurable *element* yields a path | *added* by the coverage gate — the arm has its own catch, and a struct-wrapped VLA never reaches it |

Two of those five survived for the same reason: the shape that exposes them puts
the array, or the unmeasurable member, somewhere **other than last**, and every
case as first written put it last. That is the enumeration failure §15 M9
(census re-run) argues about, reproduced in miniature inside a unit test — the
cases were generated from the defects already known, so they inherited those
defects' shape. A third, the array-arm catch, hid behind the same reflex in a
different guise: a VLA was always reached *through a struct member*, where the
member loop's catch fires first, so the arm's own catch was never entered. The
coverage gate found that one by asking which lines the tests execute, which is a
question neither reading nor mutation-by-hypothesis had put.

The `return`-on-unmeasurable-member rule is now justified rather than asserted:
C11 **6.7.2.1p18** puts a flexible array member last and **6.7.2.1p9** bars a
variably modified member outright, so no later member is reachable by a constant
offset. It matters which way the rule errs — dropping paths under-approximates a
may-points-to set, which is the unsound direction, so the argument for it has to
be a standard citation and not a plausibility.

**One recorded claim was wrong, in the direction that matters.** The first cut
of the round-trip case built `struct { char c1; int *p; char c2; }` unpadded and
asserted `member_offset(s, "p") == 8`. It is **1**: `member_offset_bits` sums the
widths of the preceding members and makes no alignment adjustment, because the
frontend hands padding over as explicit members. The inverse agreed with the
forward on that struct too — only the hard-coded offsets were wrong — but the
case would have documented a layout ESBMC does not use. It now builds the struct
the way `add_padding` does and pins `type_byte_size(s) == 24` alongside the two
offsets, so the forward walk is pinned rather than trusted.

The offer this makes to `dereferencet`, which faces the same
descriptor-to-field-path problem, is left unexercised: nothing in scope needs it,
and a second caller should arrive with its own test rather than be anticipated.

---

### M9 (byte_extract census) — 2026-08-15, the probe that found no defect because it found no code

R31, R32 and R33 were each an arm of the value set failing to compose an offset,
so the next probe went to the arm that composes least.
`get_reference_set_rec`'s **`byte_extract2t` arm** (`value_set.cpp:1338-1353` at
`fd6f75d923`) neither recurses into `source_value` nor composes an offset — it
calls `insert(dest, extract.source_value, o)` directly with the extract's own
offset, where the member arm does `get_reference_set(memb.source_value, …)` and
then `o.offset += offset_in_bytes`, and the index arm has done the same since
R33. On shape alone it is R33 before its fix.

**It is never entered.** Counters compiled into four arms of the function and
swept over **1,197** sources from `regression/esbmc-unix`, `regression/esbmc`
and `regression/esbmc-cpp/cpp`:

| Arm | Calls | Files |
|---|---|---|
| `get_reference_set_rec` entry | 152,478 | 790 of 1,197 |
| index | 15,538 | 598 |
| member | 470 | 37 |
| **`byte_extract`** | **0** | **0** |
| `assign_rec`'s `byte_extract` lhs arm (`:1721`) | **0** | **0** |

Twelve hand-written shapes aimed at the arm — `char *` arithmetic into a struct,
misaligned punned writes, union punning, an array element read as `short`, a
`struct` overlaid on `long buf[]`, `memcpy` into a local buffer, and the C++
`reinterpret_cast` spelling of the first — add **0** more.

The entry and index counters are the control that makes the zero a measurement
rather than dead instrumentation, and the first attempt at this sweep was
exactly that mistake: run under `--goto-functions-only`, which exits before
symex ever starts, it reported 0 for *every* arm across 427 files — a clean,
confident, entirely vacuous result. The control is not a formality.

**The one route that looked like it would feed the arm provably does not.** An
assignment whose lhs is a `byte_extract` is handled at `value_set.cpp:1721` by
`assign_rec(to_byte_extract2t(lhs).source_value, …)`, recursing on
`source_value` directly and bypassing `get_reference_set_rec` altogether. That
is the *same* non-composing shortcut the dead arm takes, which is the part worth
keeping: both places that handle a byte-extract lvalue decline to compose, and
the live one gets away with it by reaching its base through recursion instead.

**Verdict: no defect, and the hypothesis is unwitnessable rather than refuted.**
If the arm does mis-compose, nothing measured here can show it, because nothing
reaches it. It is the strongest dead-code candidate in the function — and it
**stays**. §14 item 8 is explicit that C-Dead cannot be discharged on `src/**`:
the file does not parse (G9), and a corpus sweep is evidence of non-coverage,
never a proof of unreachability. Deleting a branch on the strength of 1,197
files of silence is precisely the "deletion drops live behaviour" regression the
rule exists to prevent. Recorded so the next reader does not spend the same
afternoon rediscovering it.

---

### M9 (dereferencet agreement) — 2026-08-15, the other half of the coupling, checked

R31's material argued that the descriptor-to-field-path problem is solved twice
in ESBMC — once by the value set, once by `dereferencet` — and that the pair
agreeing is held by nothing but convention. The value set's half is now pinned
by `unit/util/type_byte_size.test.cpp`. This entry checks the other half against
the *same shapes that broke it*, at verdict level: write through a punned
pointer, read the sub-object back by its declared path, assert they agree.

**Ten shapes, all correct**, each with both an inverted-assertion twin and an
`assert(0)` reachability twin:

| Shape | Byte | Result |
|---|---|---|
| `struct S { long pad; int *v[2]; }`, `&s.v[1]` — R33's composition | 16 | correct |
| the same, read direction | 16 | correct |
| member offset alone, `&s.v[0]` | 8 | correct |
| element offset alone, no pad, `&s.v[1]` | 8 | correct |
| symbolic index, `&s.v[i]`, `i` nondet and assumed in range — R32's shape | — | correct |
| symbolic offset by `char *` arithmetic, `(char *)&s + 8 + i * 8` | — | correct |
| `struct Outer { long pad; struct Inner in[2]; }`, `&o.in[1].q[1]` | 48 | correct |
| the same at `&o.in[0].q[1]` | 24 | correct |
| union member through a pun | 8 | correct |

Every one reads an `int *` object through an `int **`, which is the object's own
type, so C11 **6.5p7** is satisfied and none of this is a strict-aliasing test —
unlike the two shapes §15 M9 (census re-run) had to set aside.

**So the coupling is real but not currently broken.** That is worth stating
precisely: it is not evidence that `dereferencet` cannot drift from the value
set, only that on the shapes that actually broke one, the other is right. The
pair is pinned going forward by
`regression/esbmc/deref_punned_member_index{,_fail}`.

**A false finding, and the harness bug behind it.** The first run of this probe
reported `assert(0)` proving `SUCCESSFUL` on two straight-line programs — a
false-SUCCESSFUL of the most serious kind, and it was reproduced on master
before being believed, which is the right instinct applied to a wrong result.
It was neither. The variants were generated with `sed 's/== &g)/!= \&g)/'`, and
those two inputs had been written compactly as `s.v[0]==&g`, with no spaces. The
pattern never matched, `sed` reported nothing, and the "mutant" was a byte-copy
of the original — so the *same passing program* was run three times and read as
three results. The rewritten harness selects its variant with `-D` at compile
time (`PROBE_NEG`, `PROBE_REACH`), which cannot silently fail to apply: a
misspelt macro changes no behaviour and the twin visibly stops failing.

The lesson generalises past `sed`. §15 M8's rule was that a detector which
cannot fail teaches nothing; this adds that **a mutation which cannot be
observed to have applied is not a mutation**. Both anti-vacuity twins here exist
to catch the ordinary vacuity — an unreachable assertion — and neither would
have caught this, because the fault was upstream of the tool entirely.

### M9 (G9) — 2026-08-17, G9 closed, and the residue is boost

G9 — `std::map` with an incomplete `mapped_type` — is closed. Two changes, both
in the operational model, and only the first is the one §13.2 predicted:

1. **#7046** moved `map`'s element storage behind pointers, so instantiating
   `map<K, Node>` no longer requires `Node` to be complete.
2. **`map(map &x)` → `map(const map &x)`.** [map.overview] gives the copy
   constructor a `const map&` parameter; the model took a non-const reference,
   so copying a const map was ill-formed. `irept::dt`'s copy constructor
   initialises `named_sub` and `comments` from a `const dt &`, so `irep.h` still
   did not parse after #7046 — the error had merely changed from `field has
   incomplete type 'mapped_type'` to `no matching constructor for
   initialization of 'named_subt'`. Nothing in §13.2's table anticipated this:
   it is not a missing facility but a wrong signature on a present one, which a
   distance-to-parse probe finds and a feature sweep does not.

**Two further blockers, found by re-running the probe rather than by
prediction.**

- **G10 — `<stddef.h>`'s one-shot include guard.** clang's `<stddef.h>` is
  documented as re-includable: a caller defines a `__need_*` macro to pull in
  one type, which is how `<wchar.h>` obtains `wint_t`. ESBMC's shadowing header
  wrapped the whole file, `__clang__` branch included, in
  `__ESBMC_HEADERS_STDDEF_H_`, so every include after the first was a no-op and
  the requested type never arrived. The reproducer is two lines —
  `#include <stddef.h>` then `#include <cwchar>` fails on `using ::wint_t;`
  while `<cwchar>` alone passes, which is why it survived so long. The guard now
  covers only the non-clang fallback.
- **G11 — `offsetof` is not an integer constant expression.**
  `clang_c_language.cpp` redefined `__builtin_offsetof` as
  `((size_t)__ESBMC_POINTER_OFFSET(&((type*)0)->member))` (#2772), which no
  constant evaluator can fold, while C23 7.21p3 and [support.types.layout]/1
  both require an ICE. Every `constexpr`, `static_assert` and non-type template
  argument spelt with `offsetof` was therefore rejected. This is what actually
  stopped `immer`: `node.hpp:131`'s `max_sizeof_inner` is a `constexpr` built
  from `immer_offsetof` and feeds a non-type template argument, and `immer` is
  `guard_seq`'s `vector_t` — so one macro accounted for the whole `src/irep2`
  error cluster. `clang::Stmt::OffsetOfExprClass` has been lowered in
  `clang_c_convert.cpp` since 2016, so the macro was shadowing a working path.

**Why C keeps the macro, and the defect that discovery turned up.** Removing it
outright turns four `regression/esbmc/github_2512_*` tests red, and the cause is
not `offsetof`. Those tests are `container_of` idioms — `(void *)p - K` — and
the failure reproduces with a literal `8` and no `offsetof` anywhere:
`*(int *)((void *)&cc->link - 8) = 42` does **not** write `cc->val`, while the
same expression through `char *` does. `__ESBMC_POINTER_OFFSET` of the result is
0 and `__ESBMC_same_object` holds, so the pointer model and the dereference
disagree with each other. That is a wrong-address store, not a false positive —
unsound in the missed-bug direction — and the macro was masking it by keeping
the offset opaque. Filed as **#7127**: the offset is applied with the wrong
sign, so `p - k` writes at `p + k`, and the trigger is backwards arithmetic on
a `void *` whose base is a member address. Removing the macro for C is blocked on fixing that; the C++
half, which is what this plan needs, is not.

**Measured on this tree, `--std c++23`.** `#include <goto-symex/renaming.h>` now
reaches boost and nothing else: `immer`, `src/irep2/guard_seq.h` and `irep.h`
all parse. The residue is three items, all reached through `boost/lexical_cast`
via `src/util/symtab/context.h`'s multi-index container:
`std::basic_string_view` and `std::basic_streambuf` are absent as templates (the
model has only the non-template `string_view` and `streambuf`), and
`swprintf`/`vswprintf` are undeclared. The last is not a cheap add:
`src/c2goto/headers/wchar.h` declares only routines that have a model, on the
stated grounds that a mutating routine without one returns nondet and writes
nothing, which is worse than absence.

**What this moves and what it does not.** §14 item 1(a) is now three named
operational-model items rather than one, and none of them is in ESBMC's own
headers. §14 item 1(b) — tractability — is untouched, and so is item 8: Mode C
on `src/**` still cannot be run, because the file still does not parse. These
figures were measured on macOS/arm64 against homebrew's `immer` and boost, where
§13.2's used the vendored `immer` on Linux; the two residues are not directly
comparable and this one must be re-measured on Linux before being cited there.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc-cpp/map/map_copy_from_const{,_fail}` | `--unwind 2 --no-unwinding-assertions` | `SUCCESSFUL` / `FAILED`; both `PARSING ERROR` on the pre-patch control |
| `regression/esbmc/stddef_reinclude_wint_t{,_fail}` | default | `SUCCESSFUL` / `FAILED`; both `PARSING ERROR` on the control |
| `regression/esbmc-cpp/cpp/offsetof_constant_expression{,_fail}` | default | `SUCCESSFUL` / `FAILED`; both `PARSING ERROR` on the control |
| `regression/esbmc-cpp/cpp/offsetof_layout_parity{,_fail}` | default | `SUCCESSFUL` / `FAILED` on **both** binaries — a parity guard, not a discriminating test. It pins that switching C++ to clang's lowering changed no offset, over packed, over-aligned, nested, union and array-indexed members |


### M9 (R34) — 2026-08-21, the sign that was applied on one arm only

#7127 — the wrong-address store that blocked removing `offsetof`'s C expansion —
is fixed, and it is one line in the place the issue said it could not be.

**The defect.** `get_value_set_rec`'s add/sub arm computes a byte offset for
pointer arithmetic and folds it into each object descriptor. It applies the
direction inside its `try` block, immediately after multiplying by the element
size. A `void *` never reaches that line: `is_empty_type(subtype)` throws
`symbolic_type_excp` at the element-size step, and the handler that recovers the
byte offset — "treat the multiplier of the addition as being one" — assigns the
magnitude and stops. So `p - 8` on a `void *` accumulated `+8`.

**Why the issue's localisation pointed downstream.** The GOTO is byte-identical
between the failing and working spellings, and the pointer model proves
`__ESBMC_POINTER_OFFSET(p - 8) == 0` on the same expression — so the divergence
looked like a dereference of a `void`-subtyped pointer. It is neither the GOTO
nor `dereferencet`: the value set is a third participant, computed before the
dereference and consumed by it, and it was the one carrying the wrong number.
This is the same shape as R31/R32/R33 — two components agreeing on a convention
that no shared code enforces — one level further out.

**The fix is a hoist, not a second negation.** Duplicating
`if (is_sub2t(expr)) total_offs.negate();` into the handler would work and would
leave the next arm free to forget it again. The sign now runs once, after the
handlers; every arm produces a magnitude and none decides direction. On the
pre-existing domain this is behaviour-identical — the zero case negates zero,
and the arms that produce no constant do not reach it. The offset computation
and the per-object fold moved out of `get_value_set_rec` into
`constant_pointer_arith_offset` and `offset_pointer_arith_objects`, which is
what makes "once" a property of the code rather than of a comment: the
direction is now applied at the single exit of a function returning
`std::optional<BigInt>`, where no arm can bypass it.

**Two corrections to #7127's characterisation, both measured.**

- **"The trigger is backwards arithmetic on a `void *` whose base is a member
  address" — the member clause is withdrawn.** `void *p = (char *)&s + 8;` then
  `*(int *)(p - 8) = 42` fails identically. A member base is not part of the
  trigger; it only keeps the flipped address inside the object, where a
  misdirected store is silent rather than an out-of-bounds report.
- **The issue's table row calling that variant "correct" was wrong**, which is
  what a control run catches and reading does not.

**R35, found by the controls.** Writing *below* an object's base is neither
performed nor flagged:

```c
struct c { int f0, f1, f2, f3; };
struct c s = {0,0,0,0}; int guard = 7;
char *base = (char *)&s;
*(int *)(base - 4) = 42;         /* SUCCESSFUL: nothing is written, nothing reported */
```

`object-out-of-bounds` **passes**, all four fields stay 0 and `guard` stays 7 —
the store lands nowhere. The symmetric `*(int *)(base + 16) = 42` **is** caught,
so the bound is enforced on one side only. It reproduces through `char *`, which
never had R34's sign defect, so the two are independent; and as in R34 the
pointer model disagrees with the check, proving offset `-4` and same-object.
Registered as R35 and pinned by
`regression/esbmc/deref_negative_offset_fail`; **fixed in §15 M9 (R35)**, where
the design question resolves to "out-of-bounds access" and the wrap that hid it
is spelt out. Note that `github_7127_fail` does **not** witness R35:
`member - 8` resolves to offset **0**, so its passing out-of-bounds claim is
correct.

**R35 was host-ABI-dependent, which is why the pin was scoped before the fix.**
`to_expr` materialises the offset as `gen_ulong(offset.to_int64())`, which
binds the `unsigned long` overload — 64 bits on LP64, **32 on LLP64**. So the
same descriptor reached `check_data_obj_access` as `2^64-4` on Linux/macOS and
as `2^32-4` on Windows. Only the first carried `offset + access_sz` back around
to `0`; `2^32-4 + 4` stays far above a 16-byte `data_sz`, so **Windows reported
the out-of-bounds and every other leg missed it**, and the KNOWNBUG pin carried
`REQUIRES lp64_host`. The fix retires the scoping: the rearranged check never
adds, so both widths are compared against the same bound and every host reports
the access.

**Where the sign goes, and what that still does not explain.**
`value_sett::to_expr` materialises a descriptor offset as
`gen_ulong(it->second.offset.to_int64())`, so on an LP64 host `-4` reaches
`object_descriptor2t` as `2^64 - 4`. `check_data_obj_access` argues that not
checking the lower bound is safe because "we just treat everything as unsigned,
which has the same effect", and its type really is unsigned
(`bitsize_type2()` = `get_uint_type(address_width + 3)`) — so on that reading
`offset + access_sz > data_sz` should hold and the claim should fail. It does
not. Writing the wrapped constant out by hand,
`*(int *)((char *)&s + 0xFFFFFFFFFFFFFFFCUL) = 42`, passes the same claim, which
confirms the two spellings collapse to one descriptor and moves the question
downstream of `to_expr`: a constant offset this far out of range is neither
performed nor flagged. A symbolic offset constrained to `-4` behaves
identically. §15 M9 (R35) answers it — the sum wraps back into range, and
constant folding then discharges the claim.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/github_7127` | default | `SUCCESSFUL`; `FAILED` on the pre-patch control |
| `regression/esbmc/github_7127_fail` | default | `FAILED` on `s.f0 == 0`; `SUCCESSFUL` on the pre-patch control — the missed-bug direction |
| `regression/esbmc/github_2512_*` and the 246-test pointer/dereference subset | as recorded | unchanged, 246/246 |


### M9 (R35) — 2026-08-21, the bound that the wrap carried back into range

R35 is fixed, and the mechanism is narrower and worse than "the lower bound is
not checked": it *is* checked, by an argument that holds everywhere except the
one window that matters.

**What the code said.** `dereferencet::check_data_obj_access` encodes
`offset + access_sz > data_sz` and explains that "lower bound [is] not checked,
instead we just treat everything as unsigned, which has the same effect". Every
premise of that is true. `bitsize_type2()` really is unsigned
(`get_uint_type(address_width + 3)`), and an offset below the object really does
arrive as a huge value — the unsimplified VCC for `*(int *)((char *)&s - 4)` is

```
(unsigned _ExtInt(67))0xFFFFFFFFFFFFFFFC * 8 + 32 > 128
```

**What it does.** That left operand is `2^67 - 32`, and adding the 32-bit access
size carries it to exactly `2^67`, which is `0` in the type. `0 > 128` is false,
so the claim is discharged — by constant folding, before the solver ever sees
it (`Generated 5 VCC(s), 0 remaining after simplification`). The rule
generalises: for an offset of `-k` bits the sum is `access_sz - k (mod 2^67)`,
so the check is defeated **iff `0 < k <= access_sz`** (given
`access_sz <= data_sz`; an over-sized access narrows the window to
`k < access_sz - data_sz`) — the window is exactly one access wide, and it is
the `p[-1]` window.

**Confirmed as a prediction, not a post-hoc story.** The rule says the hole
scales with the access, so the same program with a different access type must
move the boundary. Measured, all four as predicted:

| Access | `base - 1` | `base - 2` | `base - 4` | `base - 8` | `base - 16` |
|---|---|---|---|---|---|
| `char` | **SUCCESSFUL** | FAILED | — | — | — |
| `int` | — | — | **SUCCESSFUL** | FAILED | FAILED |
| `long` | — | — | — | **SUCCESSFUL** | FAILED |

**The fix keeps the unsigned reading and drops the addition.**
`offset + access_sz > data_sz` becomes `offset > data_sz - access_sz`, which is
the same predicate over the integers, evaluates its right-hand side in `BigInt`
where both operands are compile-time constants, and has nothing left to
overflow. The `access_sz > data_sz` case — an over-sized access, where the
subtraction would go negative — is the constant `true`, which is what the old
form computed for it *outside* the wrap window; inside it the new arm is
strictly stronger, as everywhere else. Arrays are unaffected: they never
reached this function, which is why `int a[4]; *(int *)((char *)a - 4)` was
already caught and the struct spelling was not.

**Two things the fix deliberately does not change.** The store below the base is
still not *performed* — R35's title says "neither performed nor flagged", and
only the flagging is a defect. The access is UB, so leaving its effect
unconstrained is the defensible reading, and under the default configuration the
violation fires before anything observes it; but with `--no-bounds-check` or
`--no-pointer-check` the dereference still drops the store silently. And the
sibling `bounds_check` on the array path keeps the wrapping form: its
`offset > arrsize` disjunct already covers the window, so it is correct, and the
rearrangement **must not** be copied there — `arrsize` can be a symbolic
`dynamic_size2tc`, where `arrsize - access_sz` underflows in the type and would
produce the mirror-image missed bug. What makes it safe here is that `data_sz`
and `access_sz` are compile-time `BigInt`s.

**Why this sat behind R34.** Reaching the window at all requires a *correct*
negative offset. Before #7127, `void *` subtraction moved forwards, so the
`void *` spellings of these programs corrupted a neighbour instead of arriving
below the base. Fixing the value set is what routed them here.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/deref_negative_offset_fail` | default | `FAILED` on `Access to object out of bounds`; `SUCCESSFUL` on the pre-patch control — the missed-bug direction |
| `regression/esbmc/deref_negative_offset` | default | `SUCCESSFUL` on **both** binaries — an over-fire guard, not a discriminating test: every in-bounds byte offset still verifies, and it hits the tight boundary `offset == data_sz - access_sz` twice, so a `>=` mutant dies |
| `regression/esbmc/deref_oversized_access_fail` | default | `FAILED`; the only test in the corpus that reaches the over-sized arm, which is otherwise a surviving mutant |
| `-L esbmc/` | as recorded | 1842/1842; unit suite 682/682 |


### M9 (R36) — 2026-08-21, the third component that had to agree about a sign

R35's reviewer, probing the fix, found that `for (p = end; p >= begin; p--)`
never terminates. That is R36, it is older than either of the two fixes above,
and it completes a set.

**Three components read the same offset and one of them read it differently.**
`__ESBMC_POINTER_OFFSET(b - 1)` proves `-1`. `check_data_obj_access` reads the
same offset as a huge unsigned and — after R35 — reports out of bounds.
`convert_ptr_cmp` read it as a huge unsigned too, but then *ordered* by it, so
`b - 1` sorted **above** `b`:

```c
char *b = a, *below = b - 1;
assert(__ESBMC_POINTER_OFFSET(below) == -1);   /* PASSES */
assert(!(below >= b));                          /* FAILS  */
```

The two claims are about the same pointer, in the same run, and disagree.

**What it costs.** The guard of a reverse iteration never goes false, so the
loop runs to its unwinding bound and fails the unwinding assertion — no verdict
on the program's actual properties — and then dereferences below the base,
which since R35 is a *spurious out-of-bounds report* on a program gcc and ASan
run clean. Before R35 the same loop still failed to terminate; only the second
symptom is new, which is why the reviewer found it there.

**Why the code did it — and the first version of this entry got that wrong.**
The cast is deliberate and commented: "objects could be larger than half the
address space, in which case offsets could flip sign". I wrote that such an
object is already unrepresentable in the signed `pointer_offset2tc(stype, …)`
being cast, and that the cast therefore protected nothing. **That is false**,
and code review produced the counterexample. `pointer_offset2t`'s converter
discards its own type annotation and projects field 1 of `pointer_struct`
(`smt_solver.cpp`), whose offset member is `ptraddr_type2()` — full *unsigned*
width. The signed annotation is a reading convention, not a bound, which is
exactly why the old typecast was free: it changed the reading, not the bits.
And `memory_alloc.cpp` caps allocations just under `2^64`, not `2^63`, so the
huge object is reachable. Measured on this branch, default configuration:

```c
unsigned long n = nondet_ulong();
char *p = malloc(n); if (!p) return 0;
char *q = p + n;     /* one-past-the-end: defined, C11 6.5.6p8 */
assert(q >= p);      /* defined and true, C11 6.5.8p5 */
```

→ `FAILED`, counterexample `n = 0x8000000000000000`. Pre-patch the same program
is `SUCCESSFUL`, because `bvuge(2^63, 0)` is a tautology. So this fix is a
**trade, not a strict improvement**, and the honest statement of it is: the
unsigned reading mis-ordered every below-base pointer — a common idiom — while
the signed reading mis-orders only offsets at or above 8 EiB. Registered as
**R37** — and closed the same day by capping allocation, §15 M9 (R37).

The cast itself arrived in `79c621ff20` (#1537), whose subject was the
*cross-object* arm; the sign reading came along unremarked.

**The fix drops the two casts.** The lexicographic step still orders by object
id first, so cross-object comparison — the whole of #1537 — is untouched, and
signed comparison is as total an order as unsigned, so the antisymmetry
argument in the surrounding comment still holds.

**A note on UB.** Forming `b - 1` is undefined (C11 6.5.6p8), and ESBMC does not
check pointer *formation* — only dereferences. So the choice here is not
"correct vs incorrect" but "which unchecked reading": one where the idiom
terminates as every implementation runs it, or one where it silently diverges
and then reports a violation the program does not have. The first is the useful
answer, and it is the one the rest of the model already gives.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/ptr_rel_below_base` | `--unwind 10` | `SUCCESSFUL`; on the pre-patch control **all four** relational assertions fail independently (`!(below >= b)`, `below < b`, `!(below > b)`, `below <= b`), alongside the unwinding assertion and a bounds violation — so each operator is pinned on its own, not just `>=`. 21 of its 47 VCCs survive simplification, so the comparisons reach the solver rather than being folded |
| `regression/esbmc/ptr_rel_below_base_fail` | default | `FAILED` on `below >= b` — the pre-fix reading, asserted directly |
| `regression/esbmc/ptr_rel_huge_object` | default | `KNOWNBUG` — pins R37, the residual this fix accepts. Weak by construction: `testing_tool.py` counts a timeout as satisfying a `KNOWNBUG`, and the expectation is only that `VERIFICATION SUCCESSFUL` is absent, so a future crash or timeout on the 8 EiB `malloc` would keep it green while R37 stopped being what is measured. It is exact today; it will not stay exact under drift |
| `-L esbmc/`, `-L esbmc-unix` | as recorded | 1846/1846 and 624/624 (`01_pthread60` passes alone at 95.4 s; its parallel failure is the documented load artefact) |

### M9 (R46) — 2026-08-29, the guard that only ever fired on the shape that needed it

R45 left `offsetof(struct P, b)` as a loop bound hanging and called it a third
mechanism. It is, and it is one line.

**Where it was lost.** `offsetof` does not survive to symex as a member access
at all. The frontend lowers it to `(char *)(struct P *)NULL + 4`, so what
reaches `pointer_offset2t::do_simplify` is an `add2t`, not the
`address_of(member(...))` its member arm was written for. The add arm rewrites
that to `pointer_offset((struct P *)NULL) + 4 * 1` and recurses; the typecast
arm strips the cast and recurses again; and the NULL arm then declined:

```
if (is_symbol2t(ptr_obj) && to_symbol2t(ptr_obj).thename == "NULL")
  if (is_pointer_type(ptr_obj->type))
  {
    const pointer_type2t &ptr_type = to_pointer_type(ptr_obj->type);
    // Allow NULL simplification for pointer types to primitives
    if (!is_symbol_type(ptr_type.subtype))
      return gen_zero(type);
  }
```

`offsetof` is only ever written on a struct or union, so the pointee is always a
symbol type and the guard always held. The one shape the fold existed to serve
was the one shape it refused.

**The guard has no recorded reason.** It arrived with the arm itself in #2803,
whose commit body is empty; the comment states the restriction rather than a
rationale. NULL is object 0 at offset 0 whatever it points to — the arm returns
a literal zero and computes no size — so the pointee cannot bear on the answer.
Removed rather than special-cased.

**The census.** `offsetof` as a loop bound, no flags, 15 s cap; base is R45's
build, since this sits on top of it.

| # | bound | base | patched |
|---|---|---|---|
| o01 | `offsetof(struct P, b)` | **hangs** | `SUCCESSFUL` |
| o02 | `offsetof(struct P, in.y)`, nested struct | **hangs** | `SUCCESSFUL` |
| o03 | `offsetof(struct P, v[2])`, array member after padding | **hangs** | `SUCCESSFUL` |
| o04 | `offsetof(union U, b)` | **hangs** | `SUCCESSFUL` |
| o05 | `offsetof(struct P, a)`, offset 0 | **hangs** | `SUCCESSFUL` |
| o06 | `assert(offsetof(struct P, b) == 4)` | `SUCCESSFUL` | `SUCCESSFUL` |
| o07 | `assert(offsetof(struct P, b) == 8)` | `FAILED` | `FAILED` |
| o08 | `container_of` round trip | `SUCCESSFUL` | `SUCCESSFUL` |

o05 is the row worth reading twice: the bound is *zero*, so the loop body never
executes, and it still hung — the guard has to fold for the exit to be decided
at all, whatever the trip count turns out to be. o06 and o07 are the same pair
R30 and R45 produced on their own bounds: the value was always available to the
solver, and only the syntactic guard was not.

**On removing a branch.** This deletes a live condition rather than a dead one,
so *C-Dead* is not the obligation and cannot be discharged — the guard was
reachable, and that it fired is the defect. What replaces that proof is the
census above naming exactly which behaviour changes, plus the whole-suite sweep
below showing nothing else does, and a Phase-2 contract pair that fails if the
guard returns.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/offsetof_loop_bound` | `--unwind 6` | `SUCCESSFUL`, pinned on `Generated 1 VCC(s), 0 remaining after simplification`; the base reports 2/2 and needs an unwinding assertion the folded run does not |
| `regression/esbmc/offsetof_loop_bound_nested` | `--unwind 16` | same pin, on `offsetof(struct P, v[2])` — an array member behind a padding byte, so a fold that only handled a first-level scalar member would not satisfy it |
| `regression/esbmc/offsetof_loop_bound_fail` | `--unwind 6` | `FAILED`, naming its own assertion text, so a fold returning some *other* constant would not satisfy it. It fails on the base too, so it is a guard rather than a mutation pin |
| `regression/esbmc/pointer-offset2` | #2803's own test | passes — the arm this narrows was introduced with that test, and it does not depend on the restriction |
| `regression/esbmc` | `ctest -j8`, 120 s cap | 1954 tests, 1 failure: `bundled_headers_from_vfs`, environmental and identical on the base build. Zero attributable |
| `esbmc-unix`, `esbmc-unix2`, `esbmc-cpp11`, `esbmc-cpp14`, `esbmc-cpp17` | `ctest -j8`, 120 s cap | the NULL fold is not C-specific, so the pointer-heavy siblings were swept too: 862 tests, 5 failures, each re-run against the base build and failing there identically — `04_valgrind`, `error`, `error2`, and the `builtin-template` pair |


### M9 (R45) — 2026-08-29, the distance the cast made unmeasurable

R28's unbounded form asks which trip counts `do_simplify` cannot fold. R30, R42,
R43 and R44 each answered it for one address spelling; this census asks the
question of the *bound expression* instead, and finds the gap is not in the
addresses at all.

**The census.** Sixteen ways to write the same four-iteration bound, no flags,
15 s cap. Fifteen fold. One does not:

| # | bound | control | patched |
|---|---|---|---|
| g01 | `sizeof(a)/sizeof(a[0])` | `SUCCESSFUL` | `SUCCESSFUL` |
| g02–g11 | enum, `static const`, struct member, union member, bit-field, pure call, `static` local, `const` array element, ternary, `(unsigned)4.0` | `SUCCESSFUL` | `SUCCESSFUL` |
| g12 | `(char *)&p.b - (char *)&p.a` | **hangs** | `SUCCESSFUL` |
| g13–g16 | shift, global, 2-D `sizeof` quotient, `strlen`-by-hand | `SUCCESSFUL` | `SUCCESSFUL` |

Probing g12 splits it into two independent gaps in `fold_index_difference`,
R30's own fold (#6783), which matched only a bare `address_of` of an `index2t`:

| # | bound | control | patched |
|---|---|---|---|
| k01 | `&a[4] - &a[0]` | `SUCCESSFUL` | `SUCCESSFUL` |
| k02 | `(char *)&a[4] - (char *)&a[0]` | **hangs** | `SUCCESSFUL` |
| k03 | `&s[1] - &s[0]`, array of structs | `SUCCESSFUL` | `SUCCESSFUL` |
| h06 | `(char *)&s[1] - (char *)&s[0]` | **hangs** | `SUCCESSFUL` |
| h03 | `&p.b - &p.a` | **hangs** | `SUCCESSFUL` |
| h05 | `&p.in.y - &p.in.x`, nested | **hangs** | `SUCCESSFUL` |
| h08 | `&p.a - &p.a` | `SUCCESSFUL` | `SUCCESSFUL` |
| h02 | `offsetof(struct P, b)` | **hangs** | **hangs** |

**A typecast hides the base.** k01 folds and k02 does not, and they differ only
by the `(char *)` that makes the difference a *byte* distance — the idiomatic
spelling. `is_address_of2t` sees a `typecast2t` and declines.

**A member is not an index.** h03 needs no cast at all: `&p.b` is
`address_of(member(...))`, and the fold required `index2t`.

**Both are one generalisation.** Decompose each operand into the object it is
rooted at and its constant byte offset within it — walking constant subscripts
*and* members, and looking through pointer casts — then, when the roots are
structurally identical, fold to the byte distance divided by the operands' own
pointee type. The unit has to come from the operands rather than from the
sub-objects, which is exactly what k01 against k02 measures: 4 and 16 for the
same two addresses.

**The value was never in doubt.** `assert(n == 4)` on g12's bound proves
`SUCCESSFUL` on the *control* — the solver knows the distance; only the
syntactic guard fold did not, so `symex_goto`'s `is_false(new_guard)` never
fired. This is R30's diagnostic shape reproduced on a different node, and the
same conclusion follows: the exit decision should not rest on whether an
optimisation folded the guard.

**Side observation, not this patch's doing.** `struct P p, q;` with
`(char *)&q.a - (char *)&p.a == 0` proves `SUCCESSFUL`, and its negation proves
`FAILED`, on the control and the patched build alike — ESBMC's model answers a
cross-object difference with 0 rather than reporting the C23 6.5.6p9 undefined
behaviour. The fold declines that case (different roots), so it is strictly
safer than the model it sits on, but the model's own answer deserves a row of
its own.

**The residual.** h02 still hangs, and it is a third mechanism rather than a
missed operand shape: `offsetof(struct P, b)` lowers to
`POINTER_OFFSET((void *)&0->b)`, and `pointer_offset2t` over a constant-offset
address has no fold. `assert(offsetof(struct P, b) == 4)` proves, so the value
is again available and only the guard is not. That is the next entry's shape.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/member_address_difference` | `--unwind 4` | `SUCCESSFUL`, pinned on `Generated 1 VCC(s), 0 remaining after simplification`; the control reports 2/2 and needs an unwinding assertion the folded run does not |
| `regression/esbmc/byte_address_difference` | `--unwind 20` | `SUCCESSFUL`, same pin, same control counts. This is the `(char *)` half — k01 already folded, so without this test the cast is unpinned |
| `regression/esbmc/member_address_difference_fail` | `--unwind 6` | `FAILED`, naming its own assertion text rather than the verdict alone, so a fold returning some *other* constant would not satisfy it. It fails on the control too, so it is a guard rather than a mutation pin |
| `regression/esbmc` | `ctest -j8`, 120 s cap | 1954 tests, 1 failure: `bundled_headers_from_vfs`, which fails identically on the control — this build links Homebrew LLVM, so `-resource-dir` is not the VFS path. Zero attributable |


### M9 (R43) — 2026-08-26, one spelling of the idiom worked and the other hung

R28's unbounded form is a loop whose trip count `do_simplify` cannot fold. R42
found the multi-dimensional-array shape; this one is the pointer idiom every C
program uses to walk an array.

**The census.** Eight spellings of the same four-iteration loop, no flags, 15 s
cap:

| # | bound | before | after |
|---|---|---|---|
| c01 | `p != &a[4]` | hangs | `SUCCESSFUL` |
| c02 | `p != a + 4` | `SUCCESSFUL` | `SUCCESSFUL` |
| c03 | `p != &a[N]`, `N` a macro | hangs | `SUCCESSFUL` |
| c04 | `int *e = &a[4]; p != e` | hangs | `SUCCESSFUL` |
| c05 | `int n = 4; p != &a[n]` | hangs | `SUCCESSFUL` |
| c06 | 2-D flat walk, `&a[0][0]`..`&a[1][2]` | hangs | hangs |
| c07 | array of struct, `p != &a[4]` | hangs | `SUCCESSFUL` |
| c08 | `p < &a[4]` | hangs | `SUCCESSFUL` |

One row folded before: `a + 4`. Every `&a[...]` spelling hung, including the
hoisted end pointer and the `<` comparison. That is the whole finding — the two
spellings of one bound were incomparable, so the guard never went false.

**Where it was lost.** `expr2t::simplify` returns nil for `address_of_id`
before doing anything, under a comment from 2006:

```
    // Corner case! Don't even try to simplify address of's operands, might end up
    // taking the address of some /completely/ arbitary pice of data, by
    // simplifiying an index to its data, discarding the symbol.
```

The hazard is real and is about *operands*. The early return also skipped the
node's own `address_of2t::do_simplify`, which rewrites `&base[c]` to
`&base[0] + c` and never touches `source_value` — the symbol the comment is
protecting.

**Why the fold is not hoisted into `expr2t::simplify`.** Running `do_simplify`
there for every `address_of` — the first shape of this fix — regresses
`regression/incremental-smt/incremental-24` from `SUCCESSFUL` to `UNKNOWN`:
`int *r1 = &x[1]` becomes `&x[0] + 1`, the value-set analysis no longer carries
a concrete offset for `r1`, and k-induction runs to its bound without proving
`*r1 == 2 || *r1 == 4`. The test is `THOROUGH`, so it does not run on macOS and
the corpus sweep below did not see it; both Linux legs of CI did.

The two spellings only ever need to meet where a comparison decides them, so the
normalisation is applied to the operands of `equality2t` and `notequal2t` and
nowhere else. Every other use of the address keeps its `&base[c]` form.

**What it costs.** Unbounded, `int a[4]` with `p != &a[4]` reaches 443,649
unwindings in 25 s and is still going; patched it returns `SUCCESSFUL`
immediately. At `--unwind 6` the same program goes from 14 VCCs with 4
surviving simplification to 9 with 1, and the unwinding assertion the truncated
run needed disappears.

**The residual.** c06 still hangs, and it is *not* R42's propagation gate:
applying R42's patch on top of this one leaves it unchanged. A 2-D array walked
as flat memory is a separate open shape.

**Corpus.** All 14,119 regression tests, in suite-sized chunks. Every failure
reproduces identically on a control binary built from the same tree without the
patch — the macOS `PARSING ERROR` set, the `esbmc-solidity` 321 (empty `sol64`
models on darwin), 40 Python string-split and humaneval cases, two `termination`
`UNKNOWN`s and two `ir-ra` timeouts. Zero attributable to the fold.

This sweep ran on macOS, where `THOROUGH` tests are skipped silently, so it did
not cover `incremental-smt/incremental-24` — the one case the first shape of the
fix broke. The `incremental-smt` suite is re-run for the narrowed fix with
`THOROUGH` forced on: 0 verdict differences against master across all of it.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/addressof_index_bound` | `--unwind 6` | `SUCCESSFUL`, pinned on `Generated 9 VCC(s), 1 remaining after simplification`. The verdict alone is vacuous here — the control also verifies, having discharged the extra VCCs through the solver instead. `assert(sum == 4)` keeps the four iterations load-bearing |
| `regression/esbmc/addressof_index_bound_fail` | `--unwind 6` | `FAILED` on `array bounds violated`, the bound spelled `&a[5]`. Anti-vacuity for the fold itself: a rewrite that discarded the symbol — the 2006 comment's hazard — would lose this check. It fails on the control too, so it is a guard, not a mutation pin |
### M9 (R47) — 2026-08-29, the direction that never folded, and four wrong answers

R44's census asked how a bound is *spelled*. This one asks how the loop *moves*:
eighteen guards over the same array — `!=`, `<`, `<=`, `>`, a `do`/`while`, a
`goto`, a bare `break`, stride 2, an integer counter — no flags, 15 s cap.

Fourteen fold. The four that do not are every **descending** walk, and their
ascending twins all fold:

| # | loop | base | patched |
|---|---|---|---|
| q01/q02 | `while` / `do while`, `p++` | `SUCCESSFUL` | `SUCCESSFUL` |
| q03 | `for (p = &a[4]; p != &a[0]; p--)` | **hangs** | `SUCCESSFUL` |
| q04 | same with `p > &a[0]` | **hangs** | `SUCCESSFUL` |
| q05–q12, q14 | `<=`, reversed operands, stride 2, `goto`, `break`, `while (n--)` | `SUCCESSFUL` | `SUCCESSFUL` |
| q13 | 2-D flat, `p != &a[0][0]`, `p--` | **hangs** | `SUCCESSFUL` |
| r01 | descending to a *non-zero* bound `&a[1]` | **hangs** | `SUCCESSFUL` |
| r03 | `p = p - 1` spelled out | **hangs** | `SUCCESSFUL` |
| r04 | descending pointer, loop driven by an int counter | `SUCCESSFUL` | `SUCCESSFUL` |

r04 is the control that matters: the decrement itself is fine. It is the
comparison *against* a decremented pointer that never decides.

**Four hypotheses were refuted before the fifth was measured**, and the entry
records them because each cost a build and each was plausible:

1. *"The bound is the bare base `&a[0]`."* Half true — it is what q03 and q13
   hit — but r01 compares against `&a[1]`, shows `add != add`, and hangs anyway.
2. *"`p--` yields a `sub2t` the cancellations miss, so propagation drops it."*
   `constant_propagation` does lack a `sub2t` arm beside its `add2t` one, and
   adding it flips the probe from `CP NO` to `CP YES` on 23007 assignments —
   and changes no verdict. It was ablated back out.
3. *"The offsets nest as `add(add(base, c1), c2)`."* They do not:
   `simplify_pointer_add_const` fires 37767 times and the sums stay flat.
4. *"`(B + c) ~ B` needs its own cancellation rule."* Written, measured, no
   verdict change; ablated back out.

**What it actually was.** The guard is `add(&a[4], k) != address_of(&a[0])` —
the add's base still carries its *own* subscript 4, unnormalised, so it never
matches the bare `&a[0]` beside it. R44's `flatten_addressof_under_add` is what
rebases an address under pointer arithmetic, and on top of it the missing piece
is one rule: `p - c` -> `p + (-c)` for a signed constant, so a descending walk
arrives in the same `base + offset` shape an ascending one already had. An
unsigned `c` is left alone; negating it is a wrap the fold has no reason to
commit to.

**Ablation, because three plausible changes is two too many.** All three were
applied together first and q13 flipped. Removing the propagation arm: still
flips. Removing the bare-base rule: still flips. Removing the `p - c` rewrite:
stops flipping. The shipped change is that one rule; the other two are recorded
above as measured-but-inert rather than carried along.

**The 1-D half, closed the same day.** This entry first shipped only the 2-D
walk and left q03, q04, r01 and r03 open, reasoning that a single subscript is
`address_of2t::do_simplify`'s case rather than the flattening's. That is true of
the *top-level* operand, which `normalize_addressof_index` already falls back to
`do_simplify` for — but not of an address reached *under* pointer arithmetic:
`flatten_addressof_under_add` tried only the ≥2-subscript flattening and
returned nil for anything else, so the `&a[4]` inside `&a[4] + k` was never
rebased and its bare `&a[0]` bound could never meet it. Giving that arm the same
fallback the top level has closes all four. **18/18 of the census now folds.**

The fallback is still confined to comparison operands, so R44's reason for
keeping `do_simplify` out of `expr2t::simplify` — it costs the value-set
analysis its concrete offset and k-induction stops converging — does not apply.
Checked rather than argued: all 29 `incremental-smt` tests agree with the base
build with `THOROUGH` forced on, `incremental-24` included.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/descending_pointer_walk` | `--unwind 8` | `SUCCESSFUL`, pinned on `Generated 1 VCC(s), 1 remaining after simplification`; the base reports 2/2, the second VCC being the unwinding assertion the unfolded guard needs |
| `regression/esbmc/descending_pointer_walk_fail` | `--unwind 8` | `FAILED`, naming its own assertion text, so a fold that miscounted the walk by one step would not satisfy it |
| `regression/esbmc/descending_pointer_walk_1d` | `--unwind 8` | `SUCCESSFUL`, pinned on `Generated 9 VCC(s), 1 remaining after simplification`; the base reports 18/6 |
| `regression/esbmc/descending_pointer_walk_1d_fail` | `--unwind 8` | `FAILED`, naming its own assertion text |
| `incremental-smt`, `THOROUGH` forced | per-test A/B | 29/29 agree with the base, `incremental-24` included |
| the R44, R45 and R46 censuses | per-file A/B | 0 differences; the only verdicts that move are this entry's own four |
| `regression/esbmc` | `ctest -j8`, 120 s cap | 1959 tests, 1 failure: `bundled_headers_from_vfs`, environmental and identical on the base build |

A `github_1175_13` failure in an earlier sweep was **not** a fallout: the log
records `FileNotFoundError` on the esbmc path, because a rebuild relinked the
binary while that ctest run was in flight. Do not rebuild during a background
sweep; the run is void, not informative.


### M9 (R44) — 2026-08-29, the row boundary the flattening never crossed

R43 closed the `&a[c]` spelling of a loop bound and left one row of its census
open: c06, a 2-D array walked as flat memory, still hung. It is a distinct
mechanism, not a residue of R42's propagation gate.

**Where it was lost.** `address_of2t::do_simplify` rewrites `&base[c]` to
`&base[0] + c` for the *innermost* subscript only, and bails outright on a zero
subscript. `&a[1][2]` therefore becomes `&(a[1])[0] + 2` and stops there, while
the induction variable started at `&a[0][0]` carries base `&(a[0])[0]`. The two
bases are different symbols, so `cancel_common_addend_operand` has nothing to
cancel and the guard never goes false. Two addresses in the *same* row already
worked, which is why the shape read as a 2-D problem rather than a row-boundary
one.

**The census.** Sixteen spellings, no flags, 15 s cap. `control` is master at
`43bed6a659`; `eq-only` flattens the whole subscript chain in
`normalize_addressof_index`; `+relations` also gives the ordered relations the
normalisation equality and inequality already had.

| # | bound | control | eq-only | +relations |
|---|---|---|---|---|
| e01 | `int a[2][3]`, `&a[0][0]`..`&a[1][2]` | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e02 | `&a[0][0]`..`&a[1][0]` | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e03 | `&a[1][0]`..`&a[1][2]`, one row | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| e04 | `&a[0][0]`..`&a[0][3]`, one row | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| e05 | 3-D `int a[2][2][3]` flat walk | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e06 | `p < &a[1][2]` | hangs | hangs | `SUCCESSFUL` |
| e07 | `struct S { int v[3]; } s[2]`, `&s[0].v[0]`..`&s[1].v[2]` | hangs | hangs | `SUCCESSFUL` |
| e08 | `&a[1][N]`, `N` a macro | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e09 | hoisted end pointer | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e10 | `int r = 1; &a[r][2]` | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e11 | 1-D `&a[0]`..`&a[4]` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| e12 | 1-D `a`..`a + 4` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| e13 | `&a[0][0]`..`&a[2][0]`, one past the end | hangs | `SUCCESSFUL` | `SUCCESSFUL` |
| e14 | 1-D `&a[0]`, `p < &a[4]` | hangs | hangs | `SUCCESSFUL` |
| e15 | 1-D `p = a`, `p < &a[4]` | hangs | hangs | `SUCCESSFUL` |
| e16 | 1-D `p = a`, `p != &a[4]` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |

**R43's c08 row was wrong, and e14 is that row re-run.** It records
`p < &a[4]` going from hangs to `SUCCESSFUL` under #7346. It does not: `<` never
had the normalisation at all, because R43 wired it into `equality2t` and
`notequal2t` only, and `simplify_relations` — which already carried the
shared-base cancellation for every relation — was never given the operands in a
form it could cancel. The row was not measured on the merged fix. Both 1-D and
2-D ordered comparisons are closed here, by the same three lines.

**Why the flattening has to reach under an add.** Flattening only a bare
`address_of` operand *regresses* e03/e04 — the shapes that already worked: once
the bound is rebased on `&a[0][0]`, an induction variable still carrying
`&a[1][0] + k` no longer shares it. The eq-only column above is that variant;
d04 was measured hanging under it before the recursion was added. Rebasing one
side of a comparison is not optional once the other side moves.

**Soundness.** The offset is exact under row-major layout and the rewrite is
confined to comparison operands, so no dereference is ever built from the
flattened form — `nested_index_bound_fail` walks past the end of the array and
still reports `array bounds violated` on both binaries. Every level's row length
must be a constant-sized array or the fold declines, which is what keeps
`int **pp; &pp[1][2]` out of it.

**e07, and why it was not a separate shape after all.** This entry first left
e07 open, reasoning that a padding-dependent offset could not be the same
rewrite. It is: count the offset in units of the *pointer's own pointee type*
rather than in array lengths, walk member steps as well as subscripts, and the
array case falls out as the special case where every step is a subscript. 16/16
of the census now folds.

**The trap that census caught.** Keeping the member path in the rebuilt base
*and* adding its `member_offset` to the accumulated offset counts it twice.
`struct S { int v[3]; }` hides it — `v` is at offset 0 — so e07 passed while
the rewrite was wrong. `struct S { char c; int v[3]; }` is what exposes it, and
only because the census asked for a padded struct on purpose. Members
contribute nothing to the offset; the base already carries them.

**The residual.** A walk whose two ends reach *different* members
(`&s[0].in[0].x` to `&s[1].in[1].y`) still hangs: the zeroed bases are
`&s[0].in[0].x` and `&s[0].in[0].y`, which do not match. Sharing a base there
means dropping the member path from it entirely and making every step numeric,
which changes the base's type — a different rewrite, not a wider one.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/nested_index_bound` | `--unwind 8` | `SUCCESSFUL`, pinned on `Generated 11 VCC(s), 1 remaining after simplification`. The verdict alone is vacuous under a bound — the control verifies too, through the solver — so the VCC line is what bites: control reports 18/4 |
| `regression/esbmc/nested_index_bound_lt` | `--unwind 8` | `SUCCESSFUL`, pinned on `Generated 17 VCC(s), 6 remaining after simplification`; control reports 26/11. This is the half R43's c08 row claimed and never had |
| `regression/esbmc/nested_index_bound_fail` | `--unwind 8` | `FAILED` on `array bounds violated`, bound spelled `&a[2][1]`. Anti-vacuity for the fold: a rewrite that discarded the symbol would lose the check. It fails on the control too, so it is a guard, not a mutation pin |
| `regression/esbmc/nested_member_index_bound` | `--unwind 8` | `SUCCESSFUL`, pinned on `Generated 35 VCC(s), 1 remaining after simplification`; the control reports 42/4. This is e07, the row this entry first left open |
| `regression/esbmc/nested_member_index_bound_fail` | `--unwind 8` | `FAILED`, naming its own assertion text, so a fold that miscounted the stride by one element would not satisfy it |
| `regression/esbmc` | `ctest -j8`, 120 s cap | 1957 tests, 1 failure: `bundled_headers_from_vfs`, which fails identically on the control (this build links Homebrew LLVM, so `-resource-dir` is not the VFS path) |
| `incremental-smt`, `THOROUGH` forced | per-test A/B | 29/29 agree with the control, `incremental-24` included — the test R43's first, unnarrowed shape broke |
| 45 `regression/esbmc` tests spelling `&x[...]` | per-test A/B | 0 verdict differences |

### M9 (R41) — 2026-08-26, the value the model reported was the value it denied

M9 left `--ir-ieee` unable to prove `0*f == 0` and blamed the RNE enclosure's
unconditional `eps_abs`. **That diagnosis is wrong**, and one line of the
counterexample says so: it reports `r = 0.000000` and violates `r == 0` in the
same breath. A model whose printed witness satisfies the property is not a
value problem — the comparison is not reading the value.

**The pattern names the term.** Seven probes under `--z3 --ir-ieee` with
`!isnan(f)` and `!isinf(f)` assumed:

| assertion | verdict |
|---|---|
| `0*f == 0`, `f*0 == 0`, `f-f == 0`, `!isnan(0*f)` | **FAILED** |
| `f*1 == f`, `f+0 == f`, `f*2` finite, `isfinite(f)` | SUCCESSFUL |

The failures are exactly the operations whose `invalid_op_nan` term reduces to
`is_inf_real(f)` — `encode_ieee_mul`'s `0 × ±∞` arm when one side is the
constant zero, and `encode_ieee_sub`'s `∞ − ∞` arm when both sides are `f`.
Where that term is identically false (`f+0`, `f*1`, `f*2`) the identity holds.
So the product carries a spurious NaN predicate and `apply_nan_cmp` returns
`false` for any comparison, whatever the real value is.

**Why `!isinf(f)` does not stop it.** `assert(isfinite(f))` proves SUCCESSFUL
while `assert(f <= DBL_MAX)` **fails** — in one model, `f` is finite and above
`DBL_MAX`. Infinity is encoded as a *single* real sentinel
(`get_double_inf_sentinel`, one above max_normal), so an equality-based
finiteness test excludes one point, while every consumer inside the encoder
tests `|x| > max_normal`. Everything strictly between is simultaneously not
infinite (by `==`) and infinite (by `>`).

**That is why the test is green on Linux and red here, and it is not the
solver.** Z3 differs too — 4.8.12 in CI against 4.16.0 locally — but the
operative difference is `math.h`. Apple's expands `isinf(f)` to a
`sizeof`-dispatched `__inline_isinfd`, whose body is `abs(__x) == +INFINITY`;
glibc's reaches ESBMC's `isinf2t`, which `convert_is_inf` lowers to
`|f| > max_normal` and which therefore does bound `f`. Both spellings are
ordinary C, and a user writing `x != INFINITY` gets the macOS behaviour on
either platform.

**Fix: assert the missing half of representability.** `convert_terminal`
already constrains a nondet float out of the sub-subnormal gap; the same
branch now also asserts `|x| <= max_normal ∨ |x| == sentinel`. That the
sentinel is the only representable magnitude above max_normal is not an
assumption — arithmetic saturates there, measured: `DBL_MAX*2` and `DBL_MAX +
DBL_MAX` both prove `== INFINITY`.

**Direction is incompleteness (P1).** The enclosure over-approximates and the
spurious NaN produces a counterexample, never a proof. Probed for the unsound
direction — an assume made false by the spurious NaN, verifying the program
vacuously — and did not find one: an assumption constrains the model rather
than having to hold for every `f`, so the solver picks an in-range witness and
`assert(0)` still fails, patched and unpatched alike.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/floats/ir_ieee_symbol_magnitude` | `--ir-ieee --z3` | `CORE`, `SUCCESSFUL`; **FAILED** on an unpatched control binary. Uses `f == f` and `f != ±INF` rather than `isinf`, so it pins the defect on glibc as well — the `isinf` spelling would already pass there and pin nothing |
| `regression/floats/ir_ieee_symbol_magnitude_fail` | `--ir-ieee --z3` | `CORE`, `FAILED` both patched and unpatched — the preconditions leave `f` free, so the test above is not vacuous |
| `regression/esbmc/github_2572_2` | `--z3 --ir-ieee` | `SUCCESSFUL`, was FAILED here; green on Linux throughout |
| `-L floats`, `-L esbmc/` | `-j6` | 171/171 and 1914/1915; `bundled_headers_from_vfs` fails identically on an unpatched control |

Registered as **R41**.
### M9 (R42) — 2026-08-26, the gate that was right for a reason nobody wrote down

R28's unbounded form is "a loop whose trip count `do_simplify` cannot fold", and
R30 found one shape of it. A census asks how many there are: 20 trip-count
spellings, each bounding a loop that runs exactly four times, run with no flags
and a 15 s cap.

**One hit, then a clean boundary.** Nineteen fold. `t[0][0]` on a
two-dimensional array hangs, and narrowing it gives an exact split: every 1-D
shape folds (index 0, index 2, through a pointer, assigned rather than
initialised), and **every** multi-dimensional shape hangs — 2-D, 3-D, `const`,
`static`, assigned, reached through a flat `int *` or a row `int (*)[2]`.
Structs, arrays of structs and structs containing arrays all fold, so it is
dimensionality and nothing else.

**It is not the simplifier.** `index2t::do_simplify` handles nested
`constant_array2t` correctly and would fold the pair. `--program-only` shows
why it never gets the chance: on the 1-D program the equation is empty, while
the 2-D program keeps `t == { { 4, 0 }, { 0, 0 } }` and
`n == (unsigned int)(t[0][0])` as constraints. The array was never propagated.
`goto_symex_statet::constant_propagation` says so in three lines whose comment
restates them:

```cpp
    // Don't propagate multi dimensional arrays
    if (is_array_type(arr.subtype))
      return false;
```

Added in `e401c5ed8d` (2017-06-10) as "Fix #186" against the pre-migration
tracker, so the rationale is gone.

**Deleting it fixes all 15 shapes and is still the wrong patch.** The census
goes green, the anti-vacuity twin still fails, and a bounds violation through a
2-D element is still caught. Then an N x N array filled by a nested loop:

| elements | with the gate | gate deleted |
|---|---|---|
| 64 | 0.16 s | 0.13 s |
| 256 | 0.10 s | 0.11 s |
| 576 | 0.11 s | 0.17 s |
| 1024 | 0.12 s | 0.33 s |
| 2304 | 0.17 s | 1.19 s |
| 4096 | 0.31 s | 3.49 s |

Every write rewrites the whole nested constant, so the cost is superlinear.
The 2017 gate was protecting something real; the census is what recovered the
reason.

**So bound it rather than drop it.** Propagate a multi-dimensional array only
below 256 elements — parity in the table, and four orders of magnitude above
every shape that hangs. Above the bound the timings are the pre-patch ones
exactly (0.22 s vs 0.22 s at 4096). The number is a measurement, not a
principle, and it is stated as one where it is used.

**The bound is not enough: the writes have to stay out.** CI on the bounded
patch reported four `regression/numpy` tasks turning `SUCCESSFUL` into
`FAILED`, and `overflow_11_matmul_new` and
`function_contract/github_7056_assigns_global_2d` aborting inside Bitwuzla's
`mk_store`/`mk_eq` on a width mismatch. Nine lines reproduce the first:

```c
int r[2][2];
_Bool c = nondet_bool();
__ESBMC_assume(c);
if (c) { r[0][0] = 1; r[0][1] = 2; }
assert(r[0][0] == 1);   /* FAILED with the array propagated */
```

Propagating `r` merges what symex would have kept as two SSA steps into one
expression, `r#1 WITH [0 := r#1[0] WITH [0:=1] WITH [1:=2]]`.
`decompose_store_chain` walks only the update-value spine of such a chain and
takes `src` from the *outer* store's source, so the inner `WITH [0:=1]` — a
sibling of the update it follows, not a dimension below it — never reaches the
formula. The first write is silently dropped. Where the dropped operand is
array-typed instead, the same walk hands `mk_store`/`mk_eq` a row on one side
and an element on the other and the solver aborts.

Without the gate this shape was unreachable, which is the rest of what the 2017
gate was protecting. So the restriction is not only the element count: a
multi-dimensional array propagates only while its value is a whole constant
array, never a `with` chain over one. That is exactly what the census needs —
it folds *reads* of `t[i][j]` — and it leaves every write on the pre-patch
path. Folding multi-dimensional writes needs `decompose_store_chain` fixed
first, and that is its own finding.

**A second gap the propagation made visible.** With the array constant, the
frame checker's element-wise form compares `m[k]` against its snapshot for a
2-D global — an array-typed rvalue on one side and a folded row constant on the
other. `frame_enforcer.cpp` already records that reading an array-typed rvalue
fails on every solver (#7057) and refuses the shape on its whole-array path;
the element-wise path did not, and on master the two sides degraded to the same
wrong scalar select so the mismatch stayed silent. `emit_array_elem_frame` now
descends to the scalar leaves, with the element-wise budget measured over the
leaves rather than the outer extent. The check is strictly stronger: it
compares all of row `k` where it previously compared one flattened element.

**One test changed, and it is the interesting part of the review.**
`github_1520_witness_no_aggregate` pins that no brace initialiser reaches a
GraphML witness assumption (#1520, #1471), and guards against vacuity by also
requiring `key="assumption">x == 0;`. Propagating its 2x3 `status` array folds
`x` to a constant, the assignment step stops being symbolic, and that
assumption disappears — the negative check would then pass on a witness with no
assumptions at all. The fix is not to relax the expectation but to make it
load-bearing: the element is now nondeterministic, which is the case #1520 is
actually about, and both binaries then emit `status[1][2] == 0;` and
`x == 0;` with no braces. On a deterministic element the assumption carried
nothing a validator could not compute for itself; its sibling
`github_1520_witness_scalar_kept` already used a nondet input for the same
reason.

**Mode C is not run and the reason is the finding.** The patch narrows a
branch that the census demonstrates is reachable and wrong, so a C-Dead
obligation would fail by construction and correctly so; the census is the
cited reproducer that discharges it implicitly.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/multidim_const_array_bound` | `--unwind 6` | `CORE`, `SUCCESSFUL` and `0 remaining after simplification` — identical to the 1-D program. On an unpatched control the same run leaves **2 VCCs, 2 remaining**, so the pin is the residual count rather than a timeout: the unbounded form hangs, and a `KNOWNBUG` on a hang is satisfied by any timeout. The generated count itself is not pinned: MSVC's `assert` lowering folds the user assertion away too, so Windows reports 0 generated where the other targets report 1 |
| `regression/esbmc/multidim_const_array_bound_fail` | `--unwind 6` | `CORE`, `FAILED` — the folded bound is the real one |
| `regression/esbmc/github_1520_witness_no_aggregate` | as recorded | `CORE`, unchanged verdict; identical witness on both binaries |
| `regression/esbmc/multidim_const_array_write_kept` | default | `CORE`, `SUCCESSFUL`; **FAILED** on a control carrying the size-bounded-only patch, and `SUCCESSFUL` on master, so it pins the dropped write and nothing else |
| `regression/esbmc/multidim_const_array_write_kept_fail` | default | `CORE`, `FAILED` — the surviving write carries the value it wrote |
| `regression/function_contract/github_7056_assigns_global_2d_fail` | `--enforce-contract f --function f` | `CORE`, `FAILED` naming `c:@m[0][3]`. On master the same program verifies `SUCCESSFUL` with all five properties passed: the row comparison it emitted read one flattened element, so a write to another column of an unnamed row was invisible |
| `-L esbmc/`, `-L numpy/`, `-L floats/`, `-L python-contracts/`, `function_contract` | `-j6` | 1946/1947, then 100% on each of the rest (108, 68 and 415/415). The one is `bundled_headers_from_vfs`, failing identically on a control |
| corpus wall-clock | `-L esbmc/ -j6` | 75.3 / 80.0 s patched against 70.9 / 76.7 s control — the within-arm spread exceeds the between-arm gap, so no difference is resolvable here and the microbenchmark above is the measurement that counts |

### M9 (R28 unbounded) — 2026-08-29, sizeof was the constant nobody propagated

R28's diagnostic half shipped as #7338; this closes most of the unbounded half —
"a loop whose trip count `do_simplify` cannot fold does not truncate, it fails
to terminate."

**The census.** Six ordinary bounded loops, default flags against
`--no-simplify`, 15 s cap. Two hang, and one of them is the commonest
array-length idiom in C:

| # | bound | default | `--no-simplify`, before | after |
|---|---|---|---|---|
| s01 | `i < 10` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| s02 | `p != a + 4` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| s03 | `n = 4` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| s04 | `calloc(4, sizeof(int))` then `i < 4` | `SUCCESSFUL` | **hangs** | `SUCCESSFUL` |
| s05 | `memset` then `i < 8` | `SUCCESSFUL` | `SUCCESSFUL` | `SUCCESSFUL` |
| s06 | `n = sizeof(a) / sizeof(a[0])` | `SUCCESSFUL` | **hangs** | `SUCCESSFUL` |

Widening it adds five more that all hung under the flag and now decide: s07 an
array of structs, s08 a nested division, s09 a modulus, s11 a **VLA**, and s12
the wrong-value control, which now reports `FAILED` instead of hanging.

**The guard was not the gap, and that had to be established first.**
`branch_decision_guard` already simplifies the guard for the branch decision
under `--no-simplify` — that is #6781, and `symex_goto.cpp:23` says so. The
value the guard is compared against is what never arrived.

**Where it was lost.** `constant_propagation` decides whether an assignment's
value is worth remembering, and its list of kinds is small: constants,
`address_of`, `typecast`, `with`, the `constant_*` aggregates, and `add`. A
`sizeof` survives to symex as its own `sizeof2t` node, and
`sizeof(a) / sizeof(a[0])` is a `div2t` over two of them — neither is on the
list, so `n` was never propagated and the guard `i < n` compared against a bare
symbol. Under default flags `do_simplify` folds the whole expression to a
literal before propagation ever sees it, which is exactly what hid this.

Two arms close it. A `sizeof2t` propagates when its own `value` does — that
field already holds clang's computed byte size, and for a VLA it holds a
symbolic expression, so s11 works and a genuinely dynamic size still declines.
And arithmetic propagates when its operands do, which `add` alone already
assumed. **The stored value stays unfolded**, so `--no-simplify` still decides
the encoding; `branch_decision_guard` is what folds it to decide the exit.

**Ablation.** Each arm was removed in turn: with only the `sizeof` arm, s04 and
s06 both hang; with only the arithmetic arms, both hang. Both are load-bearing.

**What still hangs, and correctly.** s10 bounds the loop by
`sizeof(a)/sizeof(a[0]) - k` for a nondeterministic `k`. It hangs on *default*
flags too — the trip count is genuinely symbolic, and deciding it is
`--smt-symex-guard`'s job, not propagation's.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/no_simplify_sizeof_bound` | `--no-simplify` | `SUCCESSFUL`. The verdict alone is the pin here: on master the same run does not terminate, so the test fails outright rather than fails a regex |
| `regression/esbmc/no_simplify_sizeof_bound_fail` | `--no-simplify` | `FAILED`, naming its own assertion text — master hangs on it too, so both halves bite |
| `regression/esbmc` | `ctest -j8`, 120 s cap | 1954 tests, 1 failure: `bundled_headers_from_vfs`, environmental and identical on master |


### M9 (R28 diagnostic) — 2026-08-26, the proof that says nothing and looks the same

R28's row proposed a diagnostic and nobody wrote it, so the silent case was
still silent. It is worse than the row implies. Four lines:

```c
int s = 0;
for (int i = 0; i < 10; i++) s++;
assert(s == 999);      /* false */
```

`--unwind 3 --no-unwinding-assertions` prints `Generated 0 VCC(s), 0 remaining`
and `VERIFICATION SUCCESSFUL`. Not one property was checked, the claim it
"proved" is false, and the output carries no warning — the VCC line is the only
trace and it reads as a simplification win. The same run with the assertions on
reports FAILED.

**The engine already knew.** `symex_goto.cpp:517` carries the comment "Nothing
will flag this truncation to the user" and calls `note_bounded_loop_truncation()`
beside it; `symex_resultt::bounded_loop_truncations` carries the count out. It
was read in exactly one place — `multi_property_check`, gated on
`--coverage-measurement` (#6387) — so an ordinary run threw it away. The fix is
to keep the flag on `bmct` and let `report_success()` spend it, which is the one
place a user learns the run proved anything.

**Wording is an interface decision.** `parse_result()` in `esbmc-wrapper.py`
classifies by substring over ESBMC's whole output, so the text avoids
`unwinding assertion loop`, `Timed out`, `Out of memory` and both verdict
strings; `test_esbmc_wrapper.py` passes 6/6. SV-COMP never sets
`--no-unwinding-assertions`, so the line cannot fire there, but the PR carries
`needs-svcomp-run` because the output changed at all.

**Scope, stated rather than implied.** The warning hangs off `report_success()`,
so `--k-induction` and `--incremental-bmc` — which print their verdicts on their
own paths and keep unwinding assertions on to decide when to deepen — do not
reach it. Measured: neither emits it on the reproducer. `--partial-loops`
returns before the counter, so it does not either, which is right: there the
truncation is what the user asked for.

| Artefact | Invocation | Verdict | Mutation it kills |
|---|---|---|---|
| `regression/esbmc/unwind_truncation_warning` | `--unwind 3 --no-unwinding-assertions` | `CORE`, `SUCCESSFUL` **and** the warning | the warning dropped — a control binary from before the patch emits nothing |
| `regression/esbmc/unwind_truncation_warning_absent` | `--unwind 11 --no-unwinding-assertions` | `CORE`, `SUCCESSFUL`, warning absent by negative lookahead | the guard dropped — rebuilt with `if (true)` the twin fails while the first still passes, so the pair is what pins the condition, not either test alone |
| `-L esbmc/`, `-L esbmc-unix` | `-j6` | 1916/1917 and 3 failures | all four pre-existing: `bundled_headers_from_vfs`, and `error`/`error2`/`unsupported_extensions`, which a control binary answers `PARSING ERROR` on this host |
| `scripts/competitions/svcomp/test_esbmc_wrapper.py` | — | 6/6 | — |

What is *not* fixed is R28's unbounded form: with no `--unwind` at all the same
lost trip count makes the loop fail to terminate rather than truncate, and no
warning helps that. R28 stays open on that half.


### M9 (R37) — 2026-08-21, the residual closed by removing the ambiguity

R37 — the offset at or above `2^63` that R36 knowingly mis-orders — is fixed,
and the fix is not in the comparator.

**The encoding is genuinely ambiguous, so no comparator can be right.** An
object's offset lives in `pointer_struct`'s `ptraddr_type2()` member: `W` bits,
unsigned. A pointer below its base is stored as the two's-complement wrap, and a
pointer at offset `2^63` is stored as *the same bit pattern*. Reading signed
gets below-base right and huge-positive wrong; reading unsigned does the
reverse. R36 chose the first because below-base pointers are common and 8 EiB
objects are not — but choosing better is not available while both live in one
`W`-bit field.

**So constrain the domain instead.** `max_object_size()` is now
`PTRDIFF_MAX` (`power2m1(W - 1)`), down from `2^W - 1 - max_alignment()`. Every
*defined* offset — `[0, size]` for a live object — is then below `2^63`, the two
readings can no longer collide, and the signed reading is exact rather than
merely preferable.

**The standard argument runs the opposite way from the one R36's row first
gave, and it is worth stating correctly.** I wrote that C "already requires
`ptrdiff_t` to represent any in-object difference". It does not. C23 6.5.6p9
(N3220) says the result of pointer subtraction "is the difference of the
subscripts… If the result is not representable in an object of that type, the
behavior is undefined" — the standard *permits* an implementation to have
objects whose internal differences it cannot represent, and simply declines to
define subtraction on them. Relational comparison, meanwhile, is defined for
pointers into the same object with no size proviso at all (6.5.9). So nothing in
the standard forces this cap.

**What justifies it is fidelity, which is the rationale the surrounding code
already used.** glibc has failed `malloc` above `PTRDIFF_MAX` since 2.30, for
this exact reason — a larger object makes later pointer subtraction overflow.
The existing cap's own comment says "real allocators return NULL for it too";
this tightens the same cap to where real allocators actually put it. Returning
NULL is a legitimate allocator outcome, so nothing sound is lost: the model
declines an allocation that glibc also declines.

**Tightening the bound alone was a false SUCCESSFUL, and the corpus caught
it.** The symbolic-size arm handled `--force-malloc-success` by *assuming* the
bound rather than failing the allocation, on the stated grounds that the case
split costs minutes and that "the same executions are excluded as before, but
visibly". That reasoning held only while the bound sat at the very top of the
address space. At `PTRDIFF_MAX` it stops holding: `malloc((size_t)negative)`
always exceeds the bound, so the assumption is unsatisfiable, the path is
pruned, and a reachable `assert(0)` after it is proved vacuously.
`regression/esbmc/github_1631_nondet_compact` — a CORE test since #1631 — flipped
from `FAILED` to `SUCCESSFUL` and is what exposed this.

So the flag now takes the same treatment as everything else: an oversize request
yields NULL and execution continues. The constant-size arm already did exactly
this, commented "Return NULL even under `--force-malloc-success`, matching real
OS behaviour"; the two arms had simply disagreed.

**RETRACTED — the predicted cost is real, and this entry originally denied it.**
The claim was "284 allocation-related tests run in 2m55s wall at `-j4`, with no
test regressing into minutes". That sweep did not discriminate: the affected
test is `THOROUGH`, and the measurement never compared against a pre-patch
control. Timed properly, with the flags its own `test.desc` uses:

| test | pre-R37 | branching to NULL | assuming (final) |
|---|---|---|---|
| `github_1352-success-32bit` | **21.0 s** `SUCCESSFUL` | **>400 s**, times out | **19.8 s** `SUCCESSFUL` |
| `github_1352-fail-32bit` | ~29 s | **88 s** | passes |
| `github_1352-32bit` | ~22 s | **36 s** | passes |

So the comment this commit deleted — "branching to NULL reintroduces exactly the
case split this flag exists to remove, at a cost measured in minutes on
allocation-heavy inputs" — was right, and deleting it on the strength of a
non-discriminating sweep was the error.

**Where the cost actually is, by ablation.** Six variants were built and timed
on that one test. The result is not the one the retraction first guessed:

| variant | time |
|---|---|
| loose bound, ITE structure kept | >150 s |
| no conditional *size* (`if2tc` dropped) | >150 s |
| no conditional *pointer* | >150 s |
| no `alloc_guard.add(fits)` | >150 s |
| bound restated on the *clamped* size (implied, prunes nothing) | >150 s |
| `assume` + no ITEs at all (pre-R37 shape, tight cap) | **20.7 s** |

Two things follow. **The bound's tightness is irrelevant** — the loose bound with
the same structure is just as slow, so the "32-bit halves the range" story an
earlier draft of this entry told is *wrong*. And **no single construct is
responsible**: dropping any one of the three still times out, while dropping all
three is fast. The `fits` machinery is only cheap when it is absent altogether.
Encoding time is flat at 1.4 s throughout; the blow-up is entirely in the solver.

**So the trade is irreducible, and the resolution is to assume the *layability*
bound under this flag rather than the cap.** Under `--force-malloc-success` a
symbolic size is now bounded by `assume(size <= max_layable_size())` — the
`2^W - 1 - max_alignment()` limit `smt_memspace.cpp` actually needs — instead of
branching to NULL at `PTRDIFF_MAX`. That restores the performance (19.8 s, a
shade faster than pre-R37) and keeps `github_1631_nondet_compact` `FAILED`,
because the looser bound does not exclude `malloc((size_t)negative)` the way the
cap did. The cap is unchanged for constant sizes and on the default path, so R37
stays fixed where the register records it.

**The price, stated plainly: R25's residual does not close after all.**
`force_malloc_success_unrepresentable` returns to `KNOWNBUG` — a size the address
space cannot lay out is still excluded by assumption rather than failed. That is
exactly where it stood before this branch, so nothing regresses against master;
the "bonus" this commit claimed is simply withdrawn. Together with the `alloca`
and `realloc` gaps it is folded into **R38**.

**A 32-bit test the cap genuinely invalidates, and a sibling it quietly made
vacuous.** `github_785-1` allocated two 2 GiB objects on a 32-bit target to pin
that exhausting the address space proves the program vacuously. At `--32` the
cap is `PTRDIFF_MAX` = 2 GiB − 1, so the *first* request now returns NULL and the
test never reached the exhaustion it was written for: it asserts
`__ESBMC_get_object_size(a) == n` without checking `a`, so it failed. Updated to
two `PTRDIFF_MAX`-sized objects, which still exhaust the space, and it verifies
again for the original reason. A single cap-sized object remains allocatable
(checked: `assert(0)` after one is reachable), so the cap is not over-tight.

Its sibling `github_785-2` — `if (malloc(2*GiB)) assert(!malloc(2*GiB));` — still
passes, but **its guarded assertion is now unreachable**, so it passes without
evaluating anything. Rewriting it at `PTRDIFF_MAX` does not help and makes it
worse: the second allocation's layout constraints are asserted *unconditionally*,
so two cap-sized objects render the whole formula UNSAT even on the path where
the first returned NULL. That is the S3 shape — the per-object bound says nothing
about `finalize_pointer_chain`'s pairwise disjointness — and it was true of the
2 GiB spelling before this branch too. Left as it is, and recorded here rather
than papered over; it belongs to **R38**, not to a test edit.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/ptr_rel_huge_object` | default | `SUCCESSFUL`, promoted from the `KNOWNBUG` R36 left it at — `malloc(n); q = p + n; assert(q >= p)` now holds for every `n` |
| `regression/esbmc/alloc_ptrdiff_max` | `--force-malloc-success` | `SUCCESSFUL` — the at-cap half: `malloc(PTRDIFF_MAX)` still succeeds, so the cap is the largest request that works rather than the first that fails. The flag matters: without it `malloc` may fail for the ordinary reason and this proves nothing |
| `regression/esbmc/alloc_above_ptrdiff_max` | `--force-malloc-success` | `SUCCESSFUL` — the above-cap half: `malloc(PTRDIFF_MAX + 1)` returns NULL |
| `regression/esbmc/alloc_ptrdiff_max_fail` | `--force-malloc-success` | `FAILED` — the pre-cap reading asserted directly |
| `regression/esbmc/github_1631_nondet_compact` | `--force-malloc-success --compact-trace` | `FAILED` — pre-existing CORE test; it is what caught the vacuous proof the first cut of this fix introduced |
| `regression/esbmc/force_malloc_success_unrepresentable` | `--force-malloc-success` | `KNOWNBUG`, unchanged — the promotion to CORE was retracted with the cost measurement above |
| `regression/esbmc/github_1352-{,success-,fail-}32bit` | as recorded | pass; 19.8 s on the `-success-` case, vs >400 s for the branch-to-NULL cut |
| `regression/esbmc/github_785-1` | `--32 --force-malloc-success` | `SUCCESSFUL` — updated to cap-sized objects; the 2 GiB spelling the cap invalidated |
| `-L esbmc/` | as recorded | **1852/1852** |
| `-L esbmc-unix/` | as recorded | 438/438 (`github_595` exceeds the 120 s cap only under `-j4`; 96.5 s alone) |
| `cbmc/`, `goto-transcoder/` | as recorded | 477/477 |
| `bitwuzla/`, `csmith/`, `incremental-smt/`, `nonz3/`, `llvm/`, `cstd/` | as recorded | 290/290 |

### M9 (R38) — 2026-08-21, the two allocation paths the cap does not reach

R37's fix is narrower than R37's row first claimed, and code review of that fix
found it. The `PTRDIFF_MAX` cap is gated on `is_malloc`, and `symex_realloc`
hands its size straight to `create_dynamic_memory_symbol` without bounding it at
all. So the witness R37 records still reproduces, verbatim:

| spelling | verdict | witness |
|---|---|---|
| `char *p = malloc(n); char *q = p + n; assert(q >= p);` | `SUCCESSFUL` | fixed by R37 |
| the same with `alloca(n)` | `FAILED` | `n = 0x8000000000000000` |
| the same with `realloc(p, n)` | `FAILED` | `n = 0xFFFFFFFFFFFFFFDF` |

Three allocation paths now disagree about one property. Registered as **R38** and
pinned by `ptr_rel_huge_object_alloca` and `ptr_rel_huge_object_realloc`, both
`KNOWNBUG`. Both pins were checked to fail on the *assertion* rather than by
timing out — `KNOWNBUG` is satisfied by a timeout, so a pin of this shape is
worth nothing until that is confirmed.

**A first attempt at the extension was made and reverted; these are its two
obstacles, recorded so the next attempt does not rediscover them.** Dropping the
`is_malloc` gates and bounding `realloc_size` does fix all three spellings — all
three verify, and the fixed shapes are non-vacuous under an `assert(0)` probe.
It is what that costs elsewhere that stopped it:

1. **`getenv`'s operational model breaks.** `src/c2goto/library/stdlib.c:405-409`
   allocates a nondeterministic, *unbounded* `buf_size` with `__ESBMC_alloca`
   and immediately writes `buffer[buf_size - 1]`. Once `alloca` can fail, that
   write is a NULL dereference, and `getenv`, `getenv3` and `getenv_success`
   turn `FAILED`. The model has to either bound the length or check the result;
   both are modelling decisions, not mechanical fixes.
2. **A pure-`malloc` test blows up in the solver.**
   `github_1352-success-32bit` goes from ~22 s to **over 400 s** — and it
   contains no `alloca` and no `realloc`, so the cause is not the new gate but
   something in the refactor that shares one bounding helper between the paths.
   That is unexplained and must be understood before the change lands; the
   cost the original `--force-malloc-success` comment predicted may be real
   after all, just not where it claimed.

`realloc` additionally needs more than a size bound. Its result is built by
`model_allocation_failure`, whose `alloc_fail` nondet drives
`update_pointer_validity`; nulling the result *after* that call leaves the old
object invalidated on a branch where the allocation failed, so
`realloc17`'s `test_realloc_failure` — which does `if (!q) free(p);` — reports
`invalidated dynamic object freed`. The cap has to join the failure *condition*,
not post-process its result. C17 7.22.3.5 is the governing sentence: on failure
the old object is unchanged.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/ptr_rel_huge_object_alloca` | default | `KNOWNBUG` — `FAILED` on `assertion q >= p`, confirmed not a timeout |
| `regression/esbmc/ptr_rel_huge_object_realloc` | default | `KNOWNBUG` — same, at `n = 0xFFFFFFFFFFFFFFDF` |
| `regression/esbmc/symbolic_malloc_cap` | `--force-malloc-success` | `SUCCESSFUL` — pins the cap on the *symbolic-size* arm, which no constant-size test reaches |
| `-L esbmc/` | as recorded | 1852/1852 |


### M9 (R38 fix) — 2026-08-25, both obstacles dissolved by not sharing a helper

R38 is fixed, and neither obstacle the reverted attempt recorded survived
contact with a change that treats the three allocation paths as three
different things rather than routing them through one bounding helper.

**Obstacle 1 dissolves because `alloca` must not fail.** C gives `alloca` no
failure outcome — an over-large request is undefined, not `NULL` — so the bound
belongs in an assumption, not a branch. `getenv`'s model writes
`buffer[buf_size - 1]` without checking the result precisely because a real
`alloca` cannot hand it one to check. Bounding by assumption leaves all six
`getenv` tests green; the modelling decision the obstacle called for turns out
to be *not* making `alloca` fail.

**Obstacle 2 does not reproduce.** `github_1352-success-32bit` measures
**8.7 s** with the cap extended, against a **9.6 s** baseline on the same
binary and machine. The blow-up therefore belonged to the reverted attempt's
shared helper — which necessarily changed the `malloc` path, the only path that
test exercises — and not to capping `alloca` or `realloc`. Nothing about the
cap costs anything here.

**`realloc` needed exactly what the previous entry prescribed, and one thing it
did not.** Joining the cap to `alloc_fail` rather than post-processing the
result works first time: `update_pointer_validity` keys the old object's
validity on that same condition, so failure leaves the old object untouched and
`realloc17`'s `test_realloc_failure` stays green. The unrecorded hazard is
*ordering*. The size rewrite `if (fits) size else 0` must follow
`handle_realloc_zero_size`; ahead of it an over-cap request folds to `0`, is
mistaken for `realloc(p, 0)`, and frees the old object — so the caller's
`if (!q) free(p);` double-frees. That is what `invalidated dynamic object
freed` reports, and it is a *different* defect from the one the previous entry
predicted at the same test: it arrives through the zero-size path, not through
`update_pointer_validity`.

**Under `--force-realloc-success` the cap is not applied at all**, for the
reason the symbolic `malloc` arm already gives: assuming it away would prune
`realloc(p, (size_t)negative)` vacuously. That residual, and the matching
`--force-malloc-success` one, are what is left of R38's row.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/ptr_rel_huge_object_alloca` | default | `CORE`, was `KNOWNBUG` — `SUCCESSFUL`; `FAILED` on the pre-patch control |
| `regression/esbmc/ptr_rel_huge_object_realloc` | default | `CORE`, was `KNOWNBUG` — same |
| `regression/esbmc/realloc_above_ptrdiff_max` | default | `SUCCESSFUL` — pins the C17 7.22.3.5 contract directly: `q == NULL` *and* `p[0] == 7` after the failed request. Kills both mutants — dropping the `alloc_fail` join (`q != NULL`) and moving the rewrite ahead of `handle_realloc_zero_size` (`p[0]` reads freed memory) |
| `regression/esbmc/getenv{,1,2,3,4,_success}` | default | 6/6, unchanged — obstacle 1 |
| `github_1352-success-32bit` | as recorded | 8.7 s vs 9.6 s baseline — obstacle 2 |
| `-L esbmc/` | as recorded | 1909/1909; unit suite 716/716 |

---

### M9 (R38 residual) — 2026-08-25, the exemption a single assignment defeats

R38's residual is measured, pinned, and **deliberately left open**: the obvious
fix was built and it trades a Low-severity spurious counterexample for a
**false SUCCESSFUL**.

The residual reproduces exactly as the row predicts. `ptr_rel_huge_object`'s
program — `p = malloc(n); q = p + n; assert(q >= p)` — verifies on the default
path, where the cap applies, and reports `VERIFICATION FAILED` under
`--force-malloc-success`, where a symbolic size is bounded only at
`max_layable_size()`. Pinned by `regression/esbmc/ptr_rel_huge_object_force_success`
(`KNOWNBUG`), which is `ptr_rel_huge_object` with the flag and nothing else
changed.

**The candidate fix.** Assume the cap under the flag as well, exempting the one
case the previous entry names — a size that is huge only because a negative
signed value was widened — by testing whether the argument is syntactically a
typecast from a signed type. Built and measured against a control binary of the
same tree:

| shape | control | candidate |
|---|---|---|
| `ptr_rel_huge_object` + `--force-malloc-success` | `FAILED` | `SUCCESSFUL` — residual closed |
| `github_1631_nondet_compact` (`malloc(a)`, `a < 0`) | `FAILED` | `FAILED` — exemption holds |
| the same laundered: `size_t n = a; malloc(n)` | `FAILED` | **`SUCCESSFUL`** |
| `force_malloc_success_unrepresentable` | `SUCCESSFUL` | `SUCCESSFUL` — unchanged |

Row 3 is the refutation. **One intervening assignment defeats the exemption.**
`cur_state->rename(size)` hands `symex_mem` the L2 expression, which for
`malloc(n)` is the plain symbol `n` — the `(unsigned long)a` typecast is on the
*assignment to* `n`, not on the argument — so the exemption does not fire, the
cap is assumed, `a < 0` contradicts it, and a reachable `assert(0)` is proved
vacuously. The verdict moves in the false-SUCCESSFUL direction, and
`github_1631_nondet_compact` does not catch it: it uses the direct spelling,
which is exactly the one the exemption covers.

The exemption cannot be repaired by looking harder. It is a syntactic test on an
expression the SSA is free to re-shape, and `n = a + 0`, a helper's return value
or a struct field would each defeat a deeper version of it. Every hole is a false
SUCCESSFUL, so the fix is only as sound as the completeness of a heuristic that
cannot be complete. **Pinned by `regression/esbmc/force_malloc_success_negative_indirect`**
(`CORE`, expects `FAILED`), which is `github_1631_nondet_compact` with the size
laundered through a `size_t` variable and nothing else changed; it is
mutation-killing — it passes on the tree and fails on the candidate.

**The three other cuts are worse, and none is available cheaply.** Branching to
NULL under the flag is correct and costs 21 s → >400 s on
`github_1352-success-32bit`, measured in M9 (R37); every one of the six variants
that ablation timed carried a `fits` ITE and every one was slow, so clamping the
size to the cap is unlikely to be cheap either — though that exact variant was
not among the six. Clamping would also invent out-of-bounds reports on a program
that asked for `n` bytes and got fewer. Asserting the bound instead of assuming
it prunes nothing, but would report a failed property on `malloc(nondet_size_t())`
under a flag whose whole purpose is to make that program verify (reasoned, not
measured). Leaving the loose bound keeps the defect confined to allocations at or
above 8 EiB.

**The principled fix is out of scope and unbuilt.** Every cut above is forced by
one W-bit `pointer_struct` offset field, in which a below-base pointer and an
offset at or above `2^63` are the same bit pattern — the ambiguity M9 (R37)
identifies. A field one bit wider would separate them and make the whole R34–R38
family disappear without any cap. That is a hypothesis, not a result: it touches
every pointer encoding and its cost is unmeasured, and R31/R33's lesson is that a
causal story is refuted by *building* the alternative, not by describing it.

**A measurement trap that invalidated a full round of results, worth more than
the finding.** The first pass concluded the residual did *not* reproduce — the
witness verified under the flag, and the satisfiable/unsatisfiable boundary sat
at exactly `PTRDIFF_MAX`, which read convincingly as a property of the
address-space layout. All of it was wrong. `build/src/esbmc/esbmc` had been built
from the working tree *with* the candidate patch applied; `git stash` then
reverted the source but not the binary, so the "control" was the patch. It
surfaced only when a `--show-vcc` dump showed an assumption
(`addr2 < 0 || (unsigned long)addr2 <= 9223372036854775807`) that exists nowhere
in the checked-out source. This is the mirror image of the stale-binary trap: the
binary was *ahead* of the source, not behind, so checking that the fix commit is
an ancestor of the built tree would not have caught it. **Verify a control binary
against the source it is supposed to embody — a VCC dump or a `--verbosity` probe
naming the constraint — not against the commit it was built at.**

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/ptr_rel_huge_object_force_success` | `--force-malloc-success` | `KNOWNBUG` — pins the residual; XPASSes if it is ever closed. Weak by construction, as M9 (R36)'s note records: a timeout also satisfies `KNOWNBUG` |
| `regression/esbmc/force_malloc_success_negative_indirect` | `--force-malloc-success` | `CORE`, `FAILED` — pins the trap; `SUCCESSFUL` on the candidate |
| `-L esbmc/` | as recorded | 1912/1912 |

### M9 (R39) — 2026-08-25, the arm the un-gating missed, and what it was proving

R38's fix removed the `is_malloc` gate from the *symbolic* size arm of
`symex_mem`. Code review of it found the **constant** arm twenty lines above,
still `malloc`-only — and there the gate is not a spurious counterexample but a
**false SUCCESSFUL on default flags**:

```c
char *p = __builtin_alloca(-1);
p[0] = 1;
assert(0);            /* VERIFICATION SUCCESSFUL */
```

The request exceeds `max_layable_size()`, `smt_memspace.cpp` asserts the object's
`start + size` does not wrap, the constraint is unsatisfiable, and every
execution of the program — including the one that reaches `assert(0)` — is
pruned. This is R25's mechanism exactly. **#6660 fixed it for `malloc` only**,
by classifying a constant request and returning NULL; `alloca` was never part of
that classification, so the vacuity has been reachable through this spelling
since. Between `PTRDIFF_MAX` and the layable bound the same gate reproduces
R38's witness verbatim at a *constant* size, where `alloca(0x8000000000000000)`
fails `assert(q >= p)`. The `malloc` spelling of both programs is correct today.

**A constant cannot be bounded the way R38 bounds a symbolic size.** R38's
argument — `alloca` has no failure outcome, so state the bound as an assumption
— produces `assume(false)` here, which prunes not *some* executions but all of
them. That is the whole difference between a bound and a vacuous proof, and it
is the principle the fix encodes: classify the constant request for either path,
and for `alloca` **report** it (`alloca: size exceeds PTRDIFF_MAX`). NULL is
handed back afterwards so that no unrepresentable object is laid out — it is not
modelling a failure C defines, the claim has already reported the program, and
NULL is the only continuation that neither prunes the path nor lays out an object
whose upper offsets alias a below-base pointer. A request *at* `PTRDIFF_MAX` is
allocated, not reported.

**`--multi-property` hides this defect completely.** The same program is
`SUCCESSFUL` by default and `FAILED` under `--multi-property`, because per-claim
slicing drops the allocation from the `assertion 0` claim's formula and the
layout contradiction never enters it. Any sweep run under `--multi-property`
would walk past a whole class of vacuity, which is worth remembering next to the
counts the earlier M9 sweeps report.

**A fourth allocation path, found by the same probes and left open as R40.** A
VLA is bounded nowhere: `uint64_t n = nondet_uint64(); char a[n]; assert(a + n
>= a);` fails, constant or symbolic. `generate_dynamic_size_vla` checks that the
size *computation* does not overflow and that the dimension is positive, neither
of which is `PTRDIFF_MAX`. It is not vacuous — a stack object escapes the
address-space constraint, so a reachable `assert(0)` under a 2^64-16 VLA is still
reported — so it is R37's severity, not R39's. R38's treatment does not port:
an `ASSUME` emitted in `goto_convert` is stated on a symbol symex may
constant-fold to a violating value, which is R39's vacuity through a different
door. Pinned `KNOWNBUG`, failing on the assertion rather than by timing out.

| Artefact | Invocation | Verdict |
|---|---|---|
| `regression/esbmc/alloca_const_above_layable` | default | `CORE` — `FAILED`, reported at the `alloca`. **`SUCCESSFUL` on the pre-patch tree**: the soundness pin |
| `regression/esbmc/ptr_rel_huge_object_alloca_const` | default | `CORE` — the request is reported; pre-patch it was a spurious `assertion q >= p` |
| `regression/esbmc/alloca_ptrdiff_max` | default | `CORE`, `SUCCESSFUL` — the boundary: exactly `PTRDIFF_MAX` is allocated, not reported |
| `regression/esbmc/ptr_rel_huge_object_vla` | default | `KNOWNBUG` — R40's pin |
| `regression/esbmc/getenv{,1,2,3,4,_success}` | default | 6/6 — R38's obstacle 1 stays dissolved; the size there is symbolic |
| `github_1352-success-32bit` | as recorded | 8.5 s, against R38's 8.7 s and the 9.6 s baseline |
| `-L esbmc/` | as recorded | 1925/1925; unit suite 716/716 |

Reachability of the added branch is discharged by the two pins whose expected
output is the claim's own message, which is a stronger witness than a Mode C
run over a model of the same code.
### M9 (R40) — 2026-08-25, the bound that could not go where the branch is

R40 is fixed, and the obstacle its row predicted is the whole reason the fix
looks the way it does. `generate_dynamic_size_vla` is where a VLA acquires its
size, and it already emits two guards there — a positive dimension and a size
computation that does not overflow the address space. Adding `PTRDIFF_MAX` as a
third looks obvious and is wrong twice over. As an `ASSERT` it reports every
`char a[n]` whose `n` is unbounded, on a check the existing overflow guard
already makes for every element type wider than a byte, so it would be new noise
on programs nothing else objects to. As an `ASSUME` it is stated on `tmp$2`, a
symbol symex may later constant-fold to a violating value — and an assumption
that folds to false proves the program. That is R39, one week old, arriving
through a different door.

**The site has to be where constness is visible, which is symex.** A VLA never
reaches `symex_mem`: it is a `DECL`ed local plus one `ASSIGN DYNAMIC_SIZE(&a) =
size`, and `generate_dynamic_size_vla` is that assignment's only producer for
VLAs. Bounding at that assignment gets renaming for free — the same
`cur_state->rename(size)` that lets `symex_mem` tell a constant request from a
symbolic one. Symbolic sizes are assumed below the cap, exactly as `alloca`'s
are and for the same reason (a declaration has no failure outcome to report);
a constant one is reported.

**What the fix does not do.** The report leaves the oversized object in place —
unlike R39, where returning NULL kept an unrepresentable object from being laid
out, the `DECL` has already happened by the time the size is seen. A
constant-size violation therefore reports its own claim *and* whatever the
oversized object then makes fail. That is noise on a run already reported as
failing, and it is preferable to the alternatives: nulling nothing and assuming
false is the vacuity, and clamping the size would invent out-of-bounds reports.

**Measured, with a control for the one failure that appeared.**
`github_2335_1` timed out at `-j8` in the first post-patch sweep. It contains
**zero** `DYNAMIC_SIZE` instructions, so the new code cannot execute for it, and
a control binary of the same tree without the patch runs it in **164.7 s**
against the patched binary's **157.8 s** — the test is simply slower than its
50 s historical mean on this tree, and 240 s is not enough for it at 8-way load.
Re-run alone it passes at 169 s, and the whole label passes at `-j6`.

| Artefact | Invocation | Verdict | Mutation it kills |
|---|---|---|---|
| `regression/esbmc/ptr_rel_huge_object_vla` | default | `CORE`, was `KNOWNBUG` — `SUCCESSFUL` | cap loosened to `max_layable_size()` |
| `regression/esbmc/vla_above_ptrdiff_max` | default | `CORE`, `FAILED` — reports the declaration | the constant report dropped |
| `regression/esbmc/vla_ptrdiff_max` | default | `CORE`, `SUCCESSFUL` — the boundary is allocated, not reported | `>` widened to `>=` |
| `regression/esbmc/vla_bounds_preserved` | default | `CORE`, `FAILED` — anti-vacuity twin: a reachable `assert(0)` under a symbolic VLA | the assumption strengthened past the cap (also caught by `mpor_aggregate_ptr_race_vla_element`) |
| `-L esbmc/` | `-j6` | 1931/1931 | — |
| `github_2335_1` | standalone | 157.8 s patched vs 164.7 s control | — |

**The bound has to honour `--no-vla-size-check`, and the benchexec run is what
said so.** The first SV-COMP run of this patch turned 17 correct verdicts into
**wrong** ones, every one of them
`sv-benchmarks/c/array-multidimensional/*-3-*` — the three-dimensional members of
that family and nothing else. The reason is the arch, not the size: those tasks
run `--32`, where `max_object_size()` is 2 GiB, and `int A[1000][1000][1000]` is
4 GB. Two dimensions is 4 MB and stays under; three does not, which is exactly
why the 2-D siblings kept timing out while the 3-D ones flipped. The report is
right on its own terms — that object cannot exist in a 32-bit address space —
but the wrapper passes `--no-vla-size-check`, *"do not check whether the size of
VLAs overflows the available address space"*, which is this check one pass later.
The flag now reaches `bound_dynamic_object_size`, both arms: under it the
declaration is neither reported nor assumed below the cap, which is master's
behaviour exactly. Pinned by `regression/esbmc/vla_no_size_check` (the flag
suppresses the report) and `vla_no_size_check_fail` (without it the report
stands, so the pair cannot both pass if the bound is simply deleted); all nine
tasks return to `TIMEOUT` under the competition command line.

The general lesson is the row's own `needs-svcomp-run` label: a check whose
threshold is derived from the target's pointer width is a different check on
`--32`, and the regression suite runs almost nothing there.

With R40 closed, every path that can size an object — `malloc`, `alloca`,
`realloc` and a VLA declaration — is bounded at `PTRDIFF_MAX`, and the R34–R38
family has no remaining spelling except R38's `--force-*-success` residual, which
is open by decision rather than by omission.
---


### M9 (R48) — 2026-09-01, the write that had nowhere constant to land

R43, R44 and R47 asked how a loop bound is *spelled*; R42, R45 and R46 asked how
its trip count is *computed*. This census asks where the bound's value is
*stored*: twenty programs, one loop each, `for (i = 0; i < B; i++)` over a bound
of 4, with `B` reached through a `const` local, a file-scope `static const`, a
global, an enum constant, a plain member, a bitfield member, a `char` member, a
union member, an array element, a 2-D array element, a member of an array
element, a member through a pointer, a dereference, a function return,
`sizeof(a)/sizeof(a[0])`, a copy of a struct, a copy of a scalar, and a
`memcpy`-shaped element copy. No flags, 15 s cap.

**Nineteen decide. The one that does not is a member of a member.**
`struct S { struct I in; }; struct S x; x.in.n = 4;` then looping to `x.in.n`
never terminates, while the same program with one less level of nesting
(`x.n = 4`, `i < x.n`) proves `SUCCESSFUL` in 0.4 s.

**Four controls separate nesting from initialisation**, because the flat row
that works is also the row that was written with an initialiser:

| Control | Shape | Base |
|---|---|---|
| c1 | flat member, assigned into an uninitialised struct | `SUCCESSFUL` |
| c2 | nested member, written by an initialiser `{{4}}` | `SUCCESSFUL` |
| c3 | nested, the whole inner struct assigned | `SUCCESSFUL` |
| c4 | nested, zero-initialised first, then the member assigned | `SUCCESSFUL` |
| c6 | nested, uninitialised, read by a bare `assert(x.in.n == 4)` | `SUCCESSFUL` |
| c5 | nested, uninitialised, read as a **loop bound** | **hangs** |

So it is neither the nesting nor the assignment on its own: it is a nested
member write into a struct that has **no propagated value yet**, read back
somewhere that needs the value at symex time rather than at solve time. c6 is
the row that says the equation is right — the solver proves the member is 4.
Only the exit decision, which `symex_goto` takes syntactically on the folded
guard (R30), cannot see it.

**Where the value is dropped.** The VCC dump names the shape exactly:

```
{-2} x#2 == (x#1 WITH [in := x#1.in WITH [n := 4]])
{-3} m#1  == x#2.in.n
```

`m` is a symbol rather than `4`, so `i < m` never folds and the loop unwinds
forever. `constant_propagation`'s struct arm walks the `with` chain checking
every update is itself propagatable, and then requires the chain's base to not
be a `member2t` (`goto_symex_state.cpp:322`). A nested member write spells its
base as exactly that — `x#1.in`, the old value of the field being updated —
so the inner `with` is refused, which makes the outer update non-constant,
which drops the whole struct. Nothing about the expression is unsafe to keep:
`x#1` is already renamed, so the value is self-contained in the same way
`with(x#1, n, 4)` — which the flat case propagates, and which c1 relies on —
already is.

The condition is not an old guard that predates the chain walk. #2845 *relaxed*
`is_symbol2t(current)` to `!is_member2t(current)` when it introduced the walk;
the member exclusion is the one shape the relaxation kept out, and it is the
shape a nested write always produces. The array arm added by the same commit
carries no such restriction, which is why `a[1] = 4` under an uninitialised
array folds and `x.in.n = 4` does not.

**The fix is the removal of that clause**, and the extended census is the
control for it — eight nested-member shapes, every one of which hangs on the
base build and decides on the patched one:

| # | shape | base | patched |
|---|---|---|---|
| d01 | three levels, `x.b.a.n` | **hangs** | `SUCCESSFUL` |
| d02 | member of an array element, `a[1].in.n` | **hangs** | `SUCCESSFUL` |
| d03 | nested member through a pointer, `p->in.n` | **hangs** | `SUCCESSFUL` |
| d04 | nested bound plus two sibling members asserted | **hangs** | `SUCCESSFUL` |
| d05 | the member written twice, 4 then 6 | **hangs** | `SUCCESSFUL` |
| d06 | an array inside the inner struct, `x.in.a[1]` | **hangs** | `SUCCESSFUL` |
| d07 | anti-vacuity twin: the same loop asserted as 5 | **hangs** | `FAILED` |
| d08 | an unrelated nondet symbol in scope | **hangs** | `SUCCESSFUL` |

d04 and d05 are the rows that matter beyond termination, and both ship. d04
asserts the two members the loop does not read, so a fold that over-wrote the
struct rather than one field would fail it; d05 asserts the *second* write, so a
fold that took the first `with` in the chain would fail it — that is the
ordering property the composition pair does not reach, since it writes three
*different* members. d07 is the twin that shows the folded trip count is the
right one and not merely a number.

**Measured.**

| Artefact | Invocation | Verdict | Mutation it kills |
|---|---|---|---|
| `regression/esbmc/nested_member_loop_bound` | default | `CORE`, `SUCCESSFUL`, pinned on `Generated 2 VCC(s), 0 remaining after simplification` — the bound folds, so both claims discharge without the solver | the clause restored: the base build does not terminate on this file |
| `regression/esbmc/nested_member_loop_bound_fail` | default | `CORE`, `FAILED`, naming its own assertion text | a fold that invented a trip count rather than reading one |
| `regression/esbmc/nested_member_loop_bound_overwrite` | default | `CORE`, `SUCCESSFUL` on `s == 6` — the member is written 4 then 6, so the fold takes the chain's *last* update | a fold that read the first `with` in the chain |
| `regression/esbmc/nested_member_loop_bound_overwrite_fail` | default | `CORE`, `FAILED` on `s == 4`, the same program asserted against the first write | the pair passing vacuously in both directions |
| the 20-shape storage census + 6 controls | per-file, 15 s cap | 19/20 on the base build, 20/20 patched | — |
| the 8-shape nested census | per-file, 20 s cap | 0/8 on the base build, 8/8 patched | — |
| `-L esbmc/` | `ctest -j6`, 120 s cap | **2019/2019, 0 failures**, 413 s | — |
| unit tests | `ctest -LE regression -j6` | 771/771 | — |
| `-L esbmc-cpp/cpp` | `ctest -j6`, 120 s cap | 955/957; both residues controlled below | — |

**The two C++ residues are the harness cap, not the patch.** `ch13_10` passes
when re-run outside an 8-way load, so it is the familiar slow-test flake.
`ch9_7` is the interesting one: it takes **118.4 s** on the patched build and
**118.5 s** on a control binary of the same tree without the patch, against
`testing_tool.py`'s own 120 s ceiling — which `ctest --timeout` cannot raise, so
the test sits half a second from failing on this machine whatever is committed.
Its own `test.desc` asks for `--timeout 900`, which is the clearest statement
that 120 s was never its budget.

**A union in the nested path is the other residual, and the census does not
reach it.** All twenty storage shapes carry a struct or an array between the
symbol and the bound, never a union, so 20/20 is a claim about that census and
not about nesting in general: `union U { struct P a; int b; }` read as
`x.u.a.p` still hangs under default flags, and decides under `--unwind 8`. The
union arm gates its updates on `is_constant_expr` where the struct arm gates on
`constant_propagation`, so a struct-typed update into a union declines and takes
the enclosing struct down with it — the same asymmetry this entry just closed
between the struct and array arms, one level further in. Left open here rather
than fixed blind.

The probe the fix does *not* move is worth naming. The same nesting with a
**nondet** member — `x.in.n = nondet_int()` under `assume(0 <= x.in.n <= 4)` —
hangs on both builds, because there is no constant to propagate in the first
place. That is R28's stated residual: a genuinely symbolic bound is
`--smt-symex-guard`'s question, not constant propagation's, and this entry does
not narrow it.

---


### M9 (R49, R50) — 2026-09-01, the same shape in the two sibling arms, and only one of them is a defect

R48 closed the struct arm of `constant_propagation`. The obvious follow-up is
whether the array and union arms beside it refuse the same shape, and both do —
but for opposite reasons, and only one of them should be changed. Recording both
together is the point of the entry: the two look identical from the outside, and
the cheap read of "R48 again, twice" is wrong.

| Probe | Shape | Base |
|---|---|---|
| u02 | `union U{int a; short b;}; u.b=1; u.a=4;` looped to `u.a` | **hangs** |
| a02 | `int a[2][2]; a[1][1]=4;` looped to `a[1][1]` | **hangs** |

**R49 — the union arm's same-field rule is redundant, and it is the defect.**
The arm refuses any chain touching two different fields, reasoning in-code that
"union members alias each other in memory: writing to one field affects what you
read from another field." That is true, and it is already enforced one layer
down: `member2t::do_simplify` returns nil rather than stepping past a `with`
whose source is a union, for exactly that reason. So the chain
`with(with(u#1, b, 1), a, 4)` is safe to carry — a read of `a` folds to 4
because the outermost update names `a` and is therefore the last write, and a
read of anything else stops at the `with` and stays symbolic. The propagation
gate was denying itself a value the simplifier would have handled correctly.

Five probes hold the direction, measured before and after:

| Probe | Program | Base | Patched |
|---|---|---|---|
| s1 | `u.a=4; u.b=1;` then `assert(u.a==4)` | `FAILED` | `FAILED` |
| s2 | same, `b` a `short` — a partial-width clobber | `FAILED` | `FAILED` |
| s3 | `u.a=0; u.c[0]=1;` through a `char[4]` member | `FAILED` | `FAILED` |
| s4 | `u.b=1; u.a=4;` then `assert(u.a==4)` | `SUCCESSFUL` | `SUCCESSFUL` |
| s5 | same width both ways, `assert(u.b==4)` | `SUCCESSFUL` | `SUCCESSFUL` |
| s6 | the R49 bound | **hangs** | `SUCCESSFUL` |
| s7 | the same bound asserted as 5 | **hangs** | `FAILED` |

s1–s3 are the rows that matter: every read aliased by a *later* sibling write
still refuses to fold, in all three widths, so the relaxation buys termination
without buying a wrong answer. s3 is the one that would catch a fold reasoning
about field names rather than bytes.

**R50 — the array arm's refusal is load-bearing, and removing it crashes the
solver.** `array_may_propagate` declines a multi-dimensional array unless the
whole value is a constant, citing an encoding gap. That citation was checked
rather than trusted: with the clause ablated and the binary rebuilt, a02 decides
— and three probes that read the updated row at a **nondet** index abort with

```
bitwuzla: error: invalid call to ... expected array term at index 0
```

The mechanism is visible in the VCC: the guard is
`(a#1[1] WITH [0:=5] WITH [1:=4])[i]`, a `with` chain whose base is `a#1[1]` —
a *partial* index into a 2-D array. ESBMC flattens `int[2][2]` to a flat
`int[4]` in the SMT encoding, so `convert_array_index` lowers `a#1[1]` to a
`select` and hands back an **element** where the enclosing `with` needs a
**row**. The flattening assumes every index chain runs all the way down to an
element; a row-valued expression has no encoding. R42's `is_constant_array_value`
gate is what keeps symex from ever building one, and it is correct.

**R50 is latent, not live.** Five routes to a row-valued expression on the
shipped build — a pointer to a row (`int (*r)[2] = &a[1]`), a decayed row
pointer (`int *r = a[1]`), a row passed to a function, the direct
`a[1][0]=5; a[1][1]=4`, and the same inside a struct — all return the correct
verdict, because none of them produces a `with` over a partial index. The gate
is the only producer, so the gap is reachable only by removing it. It is
therefore recorded as an open **encoder** defect, not a propagation one, and the
fix belongs in `decompose_store_chain` / `convert_array_index`: either give a
partial index an encoding, or normalise `with(index(A, i), j, v)` into a flat
store on `A` before it reaches the solver. Not attempted here.

**Measured.**

| Artefact | Invocation | Verdict | Mutation it kills |
|---|---|---|---|
| `regression/esbmc/union_mixed_field_bound` | default | `CORE`, `SUCCESSFUL`, pinned on `Generated 1 VCC(s), 0 remaining after simplification` | the same-field requirement restored: the base build does not terminate on this file |
| `regression/esbmc/union_mixed_field_bound_fail` | default | `CORE`, `FAILED`, naming its own assertion text | a fold that invented a trip count |
| `regression/esbmc/union_mixed_field_aliased_fail` | default | `CORE`, `FAILED` — `u.a=4; u.b=1;` then `assert(u.a==4)` | **the unsound direction**: a relaxation that let an aliased read fold would turn this `SUCCESSFUL` |
| the 7 union probes | per-file, 20 s cap | 5/7 base (2 hang), 7/7 patched, **s1–s5 unchanged** | — |
| the R50 ablation | rebuilt binary, nondet-index reads | 3 solver aborts | — |
| `-L esbmc/` | `ctest -j6`, 120 s cap | **2024/2024, 0 failures**, 414 s | — |
| unit tests | `ctest -LE regression -j6` | 771/771 | — |

The third artefact is the one to keep. The passing pair only shows the bound
now folds; `union_mixed_field_aliased_fail` is what shows the fold stops where
the aliasing starts, and it is the test that would break first if someone later
relaxed `member2t::do_simplify`'s union arm to match this one.

**The trap this entry nearly fell into.** The first pass read `x.a[1][0]=5;
x.a[1][1]=4;` proving `SUCCESSFUL` as evidence the ablation was safe. It is not
evidence of anything: both probes report `0 remaining after simplification`, so
the claim was folded at symex time and the encoder never saw the chain. Only a
read at a nondet index keeps the store chain alive to the solver, and that is
what turned a clean-looking ablation into three aborts.

---

### M9 (R50) — 2026-09-01, the guard was right, and the thing it was guarding was worse than advertised

R50 closed as *latent*: the propagation gate was the only producer of a
row-valued `with`, so the encoding gap behind it could not be reached on a
shipped build. This entry fixes the encoder and then removes the gate. The
sequence matters — the row's own recommendation was "do **not** relax the
propagation gate ... fix `decompose_store_chain` / `convert_array_index`
first" — and following it turned up a second failure the ablation had hidden.

**The ablation understated the defect.** R50 recorded three solver aborts, and
concluded the gap was an abort. Re-run with the gate relaxed and the encoder
untouched, two of the shapes do something worse than abort:

| Probe | gate relaxed, encoder unfixed |
|---|---|
| `a[1][0]=5; a[1][1]=4;` read at nondet `i` | **abort** — `expected array term at index 0` |
| the same read through a row pointer `p[1][i]` | **`VERIFICATION FAILED` on a correct program** |
| the same under a branch merge (`ite` over rows) | **`VERIFICATION FAILED` on a correct program** |

The wrong answer is the more serious of the two, and it has a different cause
than the abort. It was not a surprise to the gate's author — the comment being
deleted here names it, "the earlier sibling store is dropped from the formula
(silent wrong answers)". It was a surprise to R50, whose ablation only ever
produced aborts, and which therefore recorded the gap as an abort. The lesson is
narrow and worth keeping: an ablation measures the shapes it happens to reach,
and here the code's own comment was the better inventory.

The mechanism is separate from the abort's. `decompose_store_chain` walks
`update_value` — the *newest* update's spine — and never visits `source_value`.
A row carrying two stores is exactly what `a[1][0]=5; a[1][1]=4;` composes, so
the older store is dropped from the formula and the solver is free to invent a
counterexample. An abort is loud; this is not.

**Two encoder changes, each answering one of the row's two suggestions.**

- `lower_flattened_row_select` gives a read out of a row an encoding instead of a
  term: `(R WITH [j:=v])[i]` becomes `i == j ? v : R[i]`, and a read out of an
  `ite` distributes over its arms. Repeated, this drives the read down to an
  index chain `decompose_select_chain` already flattens. The two subscripts are
  compared one bit wider than either operand, so a signed and an unsigned
  spelling of the same subscript still meet and no two distinct values collide.
- `decompose_stores` normalises a chain into flat element stores, walking the
  chain *and* each row it updates. A row whose own chain is rooted at exactly the
  row being replaced is updated in place — which keeps the ordinary `a[i][j] = v`
  a single store — and any other row is written out element by element, which is
  correct whatever the row denotes because every element is named from the row
  expression itself.

**The gate still needs its dimension bound, and finding that out cost two
false starts.** With the encoder fixed it looked as though the bound could go
entirely: three 3-D probes decided correctly without it. They were weak probes.
Each wrote two elements and read the *innermost* subscript at a nondet index —
the one 3-D shape the encoder already handled. Write all eight elements and read
the **outer** subscript and the same build aborts:

```
int a[2][2][2]; /* all 8 written */  assert(a[i][0][0] > 0);
   merge base: VERIFICATION SUCCESSFUL      gate unbounded: SIGABRT
```

Bitwuzla `expected array term at index 0`, Z3 `argument must be a tuple`, on
default flags with no pointer involved. The mechanism is one level deeper than
R50's: `expand_row_stores` names a nested row's leaves as `index(index(row,k),k2)`,
`lower_flattened_row_select` declines because the *outer* read is already scalar,
and `decompose_select_chain` then strips **both** index nodes and hands back the
row-valued `with` itself. Two dimensions escape only because their leaves are a
single index node, so the lowering fires before the select-chain flattener can
reach past the `with`.

So the bound stays at two dimensions, now for a reason that has been measured
rather than assumed, and the 3-D bound remains unfolded — R50's residual, not its
fix. The lesson is the same one this entry already records about ablations: a
probe that decides correctly proves only that *that shape* works, and the shapes
that work are exactly the ones least likely to expose the gap.

**Measured.** Every new test is either a mutation-killer or the anti-vacuity twin
of one. The two halves of the patch are killed by different tests, which is why
the matrix has three columns and not two:

| Test | master | gate only, encoder unfixed | full fix | what it kills |
|---|---|---|---|---|
| `nested_array_loop_bound{,_fail}` | **hangs** | `SUCCESSFUL`/`FAILED` | `SUCCESSFUL`/`FAILED` | the gate half |
| `nested_array_row_alias` | `SUCCESSFUL` | **abort** | `SUCCESSFUL` | the row-read encoding |
| `nested_array_row_alias_fail` | `FAILED` | **abort** | `FAILED` | same, anti-vacuity |
| `nested_array_row_via_pointer` | `SUCCESSFUL` | **`FAILED`** | `SUCCESSFUL` | the dropped-store wrong answer |
| `nested_array_row_phi_merge` | `SUCCESSFUL` | **`FAILED`** | `SUCCESSFUL` | the same, under a phi merge |
| `nested_array_row_memcpy` | **`FAILED`** | **`FAILED`** | `SUCCESSFUL` | a row grafted whole by `memcpy` — a false alarm on master |
| `nested_array_plane_memcpy` | **`FAILED`** | **`FAILED`** | `SUCCESSFUL` | the same at 3-D, through the nested recursion |
| `nested_array_vla_row{,_fail}` | `SUCCESSFUL`/`FAILED` | same | same | the symbolic-extent fallback stays reachable |
| `nested_array_row_{via_pointer,phi_merge}_fail` | `FAILED` | `FAILED` | `FAILED` | anti-vacuity twins |

| Artefact | Invocation | Result |
|---|---|---|
| the 10 new tests | default, and again `--z3` | identical verdicts under both solvers |
| `-L esbmc/` | `ctest -j6`, 120 s cap | **2038/2038, 0 failures** (master baseline 403 s, same tree minus the patch) |
| unit tests | `ctest -LE regression -j6` | 771/771 |
| `-L esbmc-solidity` | `ctest -j6` | 2 failures, **both pre-existing** — see below |
| execution census | address-level breakpoints on every added line, shipped binary | every added line executes under the 12 tests except `is_flattened_row`'s second `||` operand, which `nested_array_3d_row_memcpy` was written to reach |
| `git clang-format --diff HEAD` | changed lines only | clean |

**The two Solidity failures are not this patch.** `nested_array_deep_1` and
`delegate_shadow_3` are `KNOWNBUG` tests that now return `SUCCESSFUL`, so ctest
reports them as failures. The obvious reading — a nested-array patch broke a
nested-array test — is wrong: rebuilt with this patch stashed, both XPASS on the
baseline too. They are master drift and want a separate flip to `CORE`.

**The cost of being right, measured.** `expand_row_stores` names every element
of a row it writes whole, so a `memcpy` between two rows of `int a[2][N]` emits N
flat stores where the old path emitted one. Read back at a nondet index:

| N | merge base | this branch |
|---|---|---|
| 128 | 0.28 s, **`FAILED`** | 0.26 s, `SUCCESSFUL` |
| 256 | 0.26 s, **`FAILED`** | 7.4 s, `SUCCESSFUL` |
| 512 | 0.25 s, **`FAILED`** | 54 s, `SUCCESSFUL` |

The base column is a **false alarm** on a correct program — the row copy is
dropped from the formula — so the branch is not trading correctness for time; it
is paying time to stop being wrong. But the growth is quadratic and, unlike the
propagation path, nothing bounds it: `array_may_propagate`'s 256-element cap
gates constant propagation only, and a chain built by the `memcpy` layer never
passes through it. Recorded as an open residual. Bailing out above a threshold is
not the fix — the fallback is `decompose_store_chain`, which is the wrong-answer
path this entry exists to remove. The fix is to stop naming a row's elements as
selects out of the row.

**The trap this entry nearly fell into.** Two of the fourteen tests report
`0 remaining after simplification`: their claims fold at symex time and the
encoder never sees them. Those two pin the *propagation* half and nothing else —
had the set stopped there, the encoder could have been reverted wholesale with
every test still green. The row tests carry 5–7 live VCCs precisely because they
read at a **nondet** index, and that is the only reason the wrong-answer column
above is observable at all. This is R49's lesson recurring one entry later: check
the VCC count before believing a test gates the solver.


### M9 (R51) — 2026-09-01, the residual that was one arm short

R50 stopped at two dimensions and said why: with the propagation gate lifted,
`int a[2][2][2]` with all eight elements written and a nondet *outer* subscript
aborts on both solvers. This entry closes that residual. It is the shorter half
of R50 — one function grows two arms — and the interesting part is how nearly it
was closed with the wrong change.

**The defect is a hang, not the abort.** The abort needs the gate removed, so it
was never reachable on a shipped build. The hang is:

```
int a[2][2][2]; a[1][1][1] = 4;
for (i = 0; i < a[1][1][1]; i++) s++;      /* never terminates */
```

The 2-D spelling of the same program proves in 0.4 s on R50's branch. This is
R48/R49/R50's shape once more — the equation is right and only `symex_goto`'s
exit decision cannot see the value — and it costs a verdict on default flags.

**Two producers of a row-valued `convert_ast`, not one.** R50 named the
mechanism as `expand_row_stores` writing a nested row's leaves as
`index(index(row,k),k2)`, which `decompose_select_chain` flattens straight past
the enclosing `with`. That is a producer, and resolving those leaves through the
row's own structure does fix the outer-subscript probe. It does not fix

```
assert(a[1][i][1] > 0);                    /* the *middle* subscript */
```

which still aborts, `expected array term at index 0`, with the leaves resolved.
Instrumenting the decline shows why: `simplify` folds the constant outer
subscript into the chain, so the read is already `PLANE[i][1]` with `PLANE` a
plane-valued `with`. No store is involved. `lower_flattened_row_select` declined
because its source was an `index` rather than a `with`, `decompose_select_chain`
then rooted the chain at `PLANE`, and `convert_ast` was handed a row.

So the row's *reads* were the general case all along, and the store-side change
was the special one. Pushing the subscript through a row at **every** level —
not only the outermost — makes the leaf resolution unnecessary: the leaves are
reads, and reads now lower. `lower_flattened_row_select` becomes `push_row_read`
with three arms (a `with`, an `ite`, and a row read out of a deeper row), R50's
`expand_row_stores` is untouched, and the patch is 58 lines added against 50
removed, most of the removal being a helper the gate no longer needs.

**The third arm is guarded, and the guard is what keeps 2-D off it.**
Pushing unconditionally is correct but reroutes every 2-D read that R50 already
handled through new terms. The precise condition is whether the select chain's
*root* is itself a row: for `V[i][1]` over a whole array the root is `V`, which
has a term and needs no pushing; for `PLANE[i][1]` the root is `PLANE`, which
does not. With `select_chain_root()` deciding it, `loop2d` takes the `with` arm
alone and the nested arm never fires — measured, not assumed. The claim is
about that arm only: widening `is_flattened_row` to recognise an `ite` widens
the *entry* gate too, so a 2-D `index(ite_row, i)` arriving from elsewhere now
distributes where it used to reach `fix_array_idx`. That is a strict
improvement — such an `ite` has no term, so the old path could only abort on
it — but it is reasoned, not measured, and the suite showing no movement is
the evidence for it.

**Measured.** Three configurations, because two cannot separate the halves —
every read probe already decides on the merge base, since the gate stops it
reaching the encoder at all:

| Test | base (PR #7474) | gate lifted, encoder unfixed | full fix |
|---|---|---|---|
| `nested_array_3d_loop_bound{,_fail}` | **hangs** | `SUCCESSFUL`/`FAILED` | `SUCCESSFUL`/`FAILED` |
| `nested_array_3d_outer_read{,_fail}` | `SUCCESSFUL`/`FAILED` | **abort** | `SUCCESSFUL`/`FAILED` |
| `nested_array_3d_middle_read{,_fail}` | `SUCCESSFUL`/`FAILED` | **abort** | `SUCCESSFUL`/`FAILED` |
| `nested_array_3d_row_pointer{,_fail}` | `SUCCESSFUL`/`FAILED` | **abort** | `SUCCESSFUL`/`FAILED` |
| `nested_array_3d_phi_merge{,_fail}` | `SUCCESSFUL`/`FAILED` | **abort** | `SUCCESSFUL`/`FAILED` |
| `nested_array_3d_row_memcpy{,_fail}` | `SUCCESSFUL`/`FAILED` | **abort** | `SUCCESSFUL`/`FAILED` |
| `nested_array_4d_outer_read{,_fail}` | `SUCCESSFUL`/`FAILED` | **abort** | `SUCCESSFUL`/`FAILED` |

The bound pair kills the gate half, the twelve read tests kill the encoder
half, and each read test carries live VCCs -- 3, or 5 for the memcpy pair --
so none of them folds at symex time.

Every `_fail` half pins the property id, line and message of the assertion it
means, not just the verdict. Each of these programs raises array-bounds claims
on the assertion's own line, and `nested_array_3d_row_pointer_fail` raises a
dereference-alignment claim ahead of it, so `^VERIFICATION FAILED$` alone would
be satisfied by a claim the row is not about. The pins agree under Bitwuzla and
Z3, and mutating one of them to a property id the run does not produce fails
the test.

**The last pair was added by the coverage gate, and it is the only one that
reaches its line.** `is_flattened_row`'s `ite` arm is a two-operand `||`, and
every `ite` the other eleven tests build comes from `push_row_read`'s own
`with` arm, whose `true_value` is always a row -- so the `||` short-circuits
and the second operand is never evaluated. A `memcpy` into the *innermost* row
of a 3-D array, read back at **two** nondet subscripts, evaluates it 4 times.
One nondet subscript does not, and neither does the existing 2-D
`nested_array_row_memcpy` nor the 3-D `nested_array_plane_memcpy`. The gate
found this by an address-level execution census, which is a sharper instrument
than the arm census below and worth reaching for first next time.

| Artefact | Invocation | Result |
|---|---|---|
| the 12 new tests | default, and again `--z3` | identical verdicts under both solvers |
| `-L esbmc` | `ctest -j8`, 120 s cap, 6229 tests | 19 failures, and the **same 19** on a separately linked pre-patch binary — zero regressions. A first `-j8` run failed 8 more that pass at `-j2`; they are parallelism flakes |
| unit tests | `ctest -LE regression -j6` | 771/771 |
| arm census | 2034 `regression/esbmc` inputs, per-arm `fprintf` | ran against an intermediate binary carrying the abandoned store-side draft, so it settles only that draft's two arms, which fired **nowhere** and were deleted. It does **not** attest the shipped shape: re-measured there, the 2034 inputs fire no arm this entry adds, and the pre-existing 2-D tests fire the `with` arm only. That re-measurement is the coverage gate's, at address level, not this row's |
| subscript signedness | a signed write index against an unsigned read at 3-D, both aliasing directions | correct both ways, 5 live VCCs, under both solvers — not added as a test, since the assumed range makes it pass with the widening removed |
| `memcpy` row copy, `int a[2][N]` | N = 128 / 256 / 512, wall clock | 3.3 / 2.0 / 23 s, within noise of the merge base — the residual below is neither helped nor worsened |
| `git clang-format --diff HEAD` | changed lines only | clean |

**The gate's dimension clause goes entirely, and 4-D is the check on that.**
R50 bounded it at two after three weak probes said the bound was unnecessary;
this entry does not repeat that mistake by measuring only three dimensions.
`nested_array_4d_outer_read` writes sixteen elements through four nested loops
and reads the outermost subscript at a nondet index — the shape that broke 3-D,
one dimension deeper. It aborts with the gate lifted and the encoder unfixed,
and decides with the fix, so the depth is not a special case that happens to
work. R42's 256-element cap is the only bound the gate still carries.

**Still open, unchanged from R50.** `expand_row_stores` names every element of
a row a `memcpy` grafts whole, and nothing bounds that enumeration — the cap
above gates constant propagation, and a chain built by the `memcpy` layer never
passes through it. This entry does not touch that path.

---

### M9 (R52) — 2026-09-02, the propagated chain is a DAG, and three walks read it as a tree

R50 taught symex to propagate a bound stored in a 2-D array. The expression it
now builds is a `with` chain, and each store references the chain **twice** —
once as the store's source, once inside the `index` naming the row it updates.
That is a DAG. Three separate walks traverse it without memoisation, so each
visits a number of paths exponential in the store count, and the non-const
`Foreach_operand` calls `irep_container::detach()` on every node it reaches,
materialising each shared subtree into a private copy.

**The wall is the store count, not the nesting.** Measured on the pre-fix
binary under `--no-simplify`, with an 8 GB cap:

| shape | fast | slow | exhausts memory |
|---|---|---|---|
| 2-D `a[16][16]` | 16 stores, 0.45 s | 20 stores, 7.5 s | 24 stores |
| 3-D `a[4][4][4]` | 8 stores, 0.03 s | 12 stores, 2.6 s | 16 stores |
| 4-D `a[2][2][2][2]` | 8 stores, 0.39 s | — | 12 stores |

Roughly ×2 per store at two dimensions. Depth raises the branching factor, so
the knee arrives earlier; it does not create the problem. A depth cap — the
obvious first fix — therefore does **not** work: 2-D at 64 stores and 3-D at
256 stores both exhaust memory.

**Attribution, by three binaries built from one tree.** The merge base is fast
at every store count, because the gate declines the shape and the expression
never forms. This branch reproduces the knee exactly at 2-D. R51 leaves the 2-D
numbers unchanged and brings ≥3-D to the same wall. So **R50's fix owns the
defect**, and R51 only widens which programs meet it.

**Three walks, not one**, all over the same DAG:

| site | cost | fix |
|---|---|---|
| `renaming::renaming_levelt::get_original_name`, `renaming.cpp:347` | 12 GB → 84 MB | memoise, **shared nodes only** |
| `pre_register_addresses`, `symex_target_equation.cpp:30` | time only (const walk) | visited set |
| `value_sett::get_value_set_rec`, `value_set.cpp:603` | time and memory | memoise on (expr, suffix, original_type, under_deref) |

**Caching every node is wrong, and the unit suite says so.** Holding the
original container alive to stop its address being recycled is what makes the
key safe — but that extra reference forces `detach()` to clone even an
*unshared* node, which destroys the in-place rewrite
`goto_symex_statet::assignment` (`goto_symex_state.cpp:432`) relies on when it
renames `l1_rhs` before handing it to `value_set.assign`.
The symptom is the overapproximation unit test *the post-havoc value-set filter
drops the sink, not the candidate* going 0 → 3 on `mentions_invalid_object`.
Gating on `refcount > 1` avoids it and costs nothing: an unshared node is
visited once anyway, so caching it could never pay.

**Default configuration is not affected**, and that is why nothing caught this:
the simplifier folds the chain before any of the three walks sees it, so the
blowup needs `--no-simplify`. The regression tree has 143 tests using that
flag and **none** of them combines it with an array of two or more dimensions.

**The regression test pins time, because it cannot pin memory.**
`--memlimit` is the natural discriminator — 84 MB against 18.4 GB — but
`regression/testing_tool.py:526` lists it in `UNSUPPORTED_OPTIONS` and strips
it. With all three sites fixed the separation is wide enough not to need it:
`a[8][8]` with 32 stores runs 0.27 s post-fix and does not terminate pre-fix
(131 s and 18.4 GB, against the harness's 120 s cap), so
`nested_array_no_simplify_scale{,_fail}` change verdict on the fix. With only
*two* of the three sites fixed the same program took 52 s at 25 stores, which
is why the third site had to be closed before a test could be written at all.

**A fourth walk survives, in the debug printers.** `migrate_expr_back`
(`src/util/irep/migrate.cpp:3152`) expands the DAG into an `irept` **tree** with
no memoisation, and `SSA_stept::output` reaches it from `--ssa-trace`
(`symex_target_equation.cpp:98`) and `--show-vcc` (`bmc.cpp:2234`). Measured on
the **fixed** binary, same shape: 14 stores 1.56 s / 412 MB, 20 stores 11.1 s /
3.4 GB under `--show-vcc`, and the 32-store test killed at 222 s / **59.5 GB**
under `--ssa-trace`. So this row's own reproducer cannot be inspected with the
standard tools. The counterexample printer is unaffected — `build_goto_trace`
prints solver-materialised values, not the chain — so the `_fail` test still
completes in 0.33 s. Left open: the fix belongs in `migrate_expr_back` or a
printer-level memo, not in the three walks this entry closes.

**A fourth walk arrived from master while this branch was open.** #7449's
`note_division_operands` recurses through `foreach_operand` with no visited
set, so merging master hung this row's own reproducer indefinitely against
0.86 s before it. Memoised the same way on the merge. Any future walk over an
SSA step's expressions has to do the same; the shape is not going away.

---

### M9 (R21 re-measured) — 2026-09-05, the limitation that stopped being one

R21's row read **Closed as a stated limitation** — `ptr_int_multiply_roundtrip`
kept as a KNOWNBUG marker, "Still reproduces by design." It does not. On
master the row's own reproducer proves:

```
uintptr_t u = (uintptr_t)&s; u *= 2; u -= (uintptr_t)&s;
*(int *)u = 3; assert(s.x == 3);   →  SUCCESSFUL, 5 VCCs live
```

Not vacuously: mutating the assertion to `s.x == 4` reports FAILED over the
same 5 claims, so the store lands and the recovered pointer names `s`.

**#6905 closed it on 2026-08-11, and the reason the limitation reading was
wrong is worth keeping.** `docs/design/pointer-integer-provenance.md` argued
the obvious fix is unsound, and it is — but the unsoundness belongs to
*dropping* the `unknown`, which deletes the `invalid pointer` property.
Unioning it into the result recovers the object while keeping that property,
which is what `get_value_set_rec` now does for `add2t`/`sub2t` when one
operand's set holds nothing but `unknown`. The design doc was updated with the
fix; this row and the test's own comment were not, and the comment still told
a reader the test reports FAILED.

**What the row should have said, and the lesson.** A row closed as a
limitation is a row nobody re-measures, and this one stayed wrong for three
weeks while the design doc beside it was right. §9.2's status column is the
prioritised backlog: "closed as a limitation" needs the same re-measurement
discipline as "open", because the argument that made something a limitation
can be refuted by a later fix without anyone revisiting the row. R20 and R26
were re-checked at the same time and both are accurately recorded as fixed.
### M9 (R50 residual) — 2026-09-05, the enumeration is quadratic, and the cap does bound it

R50 left `expand_row_stores`' element enumeration open on the reading that
"the growth is quadratic and, unlike the propagation path, nothing bounds it:
`array_may_propagate`'s 256-element cap gates constant propagation only, and a
chain built by the `memcpy` layer never passes through it." The first half is
right and the second is **wrong**, which inverts the row's priority.

**Counted, not timed.** A counter on `expand_row_stores` (calls, and stores
pushed) over `int a[2][N]`, all elements written, then one `memcpy` between
rows, read back at a nondet index:

| N | flattened | calls | stores | time |
|---|---|---|---|---|
| 120 | 240 | 479 | 57,480 | 0.58 s |
| 127 | 254 | 507 | 64,389 | 0.66 s |
| 128 | **256** | 511 | **65,408** | 0.65 s |
| 129 | 258 | **1** | **129** | 0.18 s |

One element past the cap the function fires **once**. It is not bypassed by
the `memcpy` layer at all: above the cap the array does not propagate, so no
`with` chain is composed and there is nothing to enumerate. Below it the count
is `(2E - 1) · N` for `E` elements and row length `N`, and since `N <= E/2`
with `E <= 256` the ceiling is `511 · 128 = 65,408` stores — the measured
worst case, reached exactly at the cap. **The residual is bounded, at 0.67 s.**

**What actually triggers it is the write order, which the row does not say.**
Writing the array row by row costs 3 calls and 384 stores at `a[2][128]`;
interleaving the rows — `a[0][k]`, `a[1][k]`, `a[0][k+1]`, … — costs 511 calls
and 65,408. `decompose_stores` updates a row in place only when that row's own
chain is rooted at the row being replaced, and alternating between rows breaks
that rooting at every step, so each store falls through to the whole-row
enumeration. Shape is not the variable: at a fixed element count the store
count tracks the row length alone (`a[4][64]` 32,704, `a[8][32]` 16,352,
`a[16][16]` 8,176, all at 511 calls), so `a[2][128]` is the worst shape.

**The recommended fix would have bought nothing.** The row proposed to "stop
naming a row's elements as selects out of the row". A control that writes the
same N elements into the row directly, never reaching `expand_row_stores`,
costs the same or more at every size measured — 0.45 s against 0.52 s at
N=256, 3.15 s against 2.55 s at 512, 39.9 s against 33.2 s at 1024. The
naming is not where the time is.

Those above-cap numbers are also a reminder that a slow nested-array program
is not evidence for this row: at N=1024 `expand_row_stores` contributes one
call and 1024 stores, and the 33 s is ordinary encoding of a 2048-element
array. R52's memoisation moved the whole ladder about 2x faster than the
figures R50 recorded, so those are stale as well.

**Closed as bounded, not fixed.** The remaining R50 residual is the 3-D bound,
which is in flight separately.

---

### M9 (R52 residual) — 2026-09-05, the fourth walk, and the wall behind it

R52 closed three unmemoised walks over the propagated store DAG and left a
fourth: `migrate_expr_back` (`src/util/irep/migrate.cpp`) expands the same DAG
into a legacy `irept` **tree**, and `SSA_stept::output` reaches it from
`--ssa-trace` and `--show-vcc`. Memoising it on node identity, measured on
`a[8][8]` under `--no-simplify --show-vcc`:

| stores | before | after |
|---|---|---|
| 16 | 1.26 GB, 1.28 s | 0.13 GB, 0.99 s |
| 18 | 4.78 GB, 5.72 s | 0.27 GB, 1.60 s |

**The R52 detach trap does not arise here, and that is a property of the walk,
not a precaution.** `get_original_name` had to gate its cache on `refcount > 1`
because it *rewrites* the tree, so holding the original alive forced
`detach()` to clone an otherwise-unshared node. This walk is const: the
outermost caller's `expr2tc` already holds every node it reaches, so the cache
needs no reference of its own and no node's refcount moves. What that buys is
paid for by scope — an address is a valid key only while that caller is on the
stack, so the map is dropped when the outermost call returns rather than
persisting between calls.

**The `refcount > 1` gate does not transfer either, and the reason is worth
recording.** It was carried over from `get_original_name` on the argument that
an unshared node is reached once anyway. That argument is false here, and
measurably so: `migrate_type_back` is *not* memoised, so an array type's size
expression -- owned by one `array_type2t`, hence `refcount == 1` -- is
re-migrated once per occurrence of that type, 243 times in the worst walk over
`regression/csmith/csmith02`. The gate was also worth nothing: 0.94 s with it
and 0.95 s without, best-of-five on that input. It is dropped, which deletes a
branch and a false comment at no measured cost. The same sentence in
`renaming.cpp` *is* true, because that walk is a `Foreach_operand` and never
descends into a type.

**The reproducer still cannot be inspected, and the migration is no longer
why.** The output *text* is exponential in the store count on its own, because
the format prints a DAG as a tree: 91 MB at 20 stores, 365 MB at 22, 1.46 GB
at 24, ×4 per store pair, on the fixed binary. R52's own 32-store test is
therefore still out of reach under either flag. Closing it means changing what
those two flags *print* — emitting the sharing rather than expanding it — which
is a decision about a diagnostic format and not about migration, so it is left
separate. Neither flag is passed by
`scripts/competitions/svcomp/esbmc-wrapper.py`, so no competition verdict
depends on it.

**Pinned by unit tests, not a regression pair.** `--show-vcc` exits before
printing a verdict, so there is no verdict for a pair to change, and a store
count small enough for the harness is small enough to pass either way. Three
cases in `unit/util/migrate.test.cpp` build the DAG directly, and two
mutations discharge them. Bypassing the cache takes *expands a shared subtree
once* from under a millisecond to 1538 ms against its 300 ms bound -- the
store count is 18 rather than the 30 first written, because 30 exhausts memory
instead of failing, and a test that OOM-kills its binary takes the rest of the
suite with it. Removing the depth-0 clear aborts the run outright, which is
what pins the one failure mode address keying actually has: nothing else stops
a second call reading a freed node's entry at an address the allocator
reissued. *round-trips a shared subtree* pins that the memoised expansion is
correct rather than merely fast.

### M9 (self-verification re-measure) — 2026-09-06, parsing closed, and the blocker moved to conversion

§13.2's last two re-measurements and §14 items 1(a) and 8 were all stale, in
the same direction: each named a blocker that had since closed. Re-run on
ESBMC 8.5.0, tree `072b6f82dc`, macOS arm64, homebrew `immer` and boost.

**Parsing is closed.** `--parse-tree-only` over
`#include <goto-symex/renaming.h>` emits **zero** errors. The three-item boost
residue M9 (G9) recorded — `std::basic_string_view` and `std::basic_streambuf`
absent as templates, `swprintf`/`vswprintf` undeclared — is gone. A real
translation unit, `src/goto-symex/execution_state.cpp`, is down to seven
distinct errors, all library-model and none in ESBMC's own headers: `<regex>`
not found, `std::u16string`/`u32string` absent, `basic_string::rbegin` absent,
the `istream &(istream &)` manipulator overload missing (5 occurrences), and
`abs` ambiguous.

**The blocker moved one stage downstream, which is why nothing noticed it
closing.** Every distance-to-parse probe in this document, from §13.1 onward,
used `--parse-tree-only`, and that flag stops before conversion. The same
include with an empty `main` aborts the binary at
`src/clang-c-frontend/clang_c_convert.cpp:2875`,
`assert(init_stmt.getNumInits() == 1)`. Bisecting `renaming.h`'s include graph
one header at a time:

| Header | Verdict |
|---|---|
| `immer/map.hpp`, `immer/vector.hpp` | converts, `VERIFICATION SUCCESSFUL` |
| `goto-symex/level1_map.h`, `goto-symex/symex_invariant.h` | converts, `VERIFICATION SUCCESSFUL` |
| `irep2/irep2.h`, `util/irep/irep.h`, `util/irep/std_expr.h`, `util/base/i2string.h` | converts, `VERIFICATION SUCCESSFUL` |
| `irep2/irep2_expr.h` → `irep2/guard_seq.h` → `renaming.h` | **G12** — `assert(init_stmt.getNumInits() == 1)` aborts |
| `util/symtab/symbol.h` | **G13** — `ERROR: CONVERSION ERROR` |

**G12** is a dependent `InitListExpr` of type `'void'` inside an
*uninstantiated* template body: `boost::detail::function::basic_vtable`'s
`stored_vtable`, whose two initialisers are `DependentScopeDeclRefExpr`s. The
`InitListExpr` arm handles struct/array/vector, union, and the empty-scalar
case, then asserts a single initialiser; a dependent list matches none of
them. It is a *combination*, not a header — `boost/function.hpp` on its own
converts and verifies — so the first step on it is a reduction, which is what
`creduce-reducer` is for. **G13** is an `__atomic_*` builtin applied to an
anonymous-union member, `boost/smart_ptr/detail/spinlock_gcc_atomic.hpp:38`.

**A weaker Tier B′ than WI-4 asks for already runs, and it is not vacuous.**
The empty-`main` rows above prove only that a header's *declarations* convert;
that trap is worth naming, because "`#include <X>` verified SUCCESSFUL" reads
like far more than it is. Driving the real class is the real test:

```cpp
#include <util/irep/irep.h>
int main() {
  irep_idt a("alpha"), b("beta"), a2("alpha");
  assert(a == a2);
  assert(!(a == b));
}
```

reports `VERIFICATION FAILED` in 10 s with a counterexample giving all three
`.no = 4294967295`. **That is a harness artefact, not a defect**, and the
distinction cost the run its value until it was chased: `string_pool::get` is
declared in `string_pool.h` but defined in `string_pool.cpp`, so ESBMC treats
it as unbodied and returns nondet, and nothing then distinguishes the three
indices. Pulling the body in with `#include <util/base/string_pool.cpp>`
**times out at 500 s** — the interning `unordered_map` is exactly §13.3's
cost. Passing the two `.cpp` files on one command line does not work either:
ESBMC's C++ frontend is single-TU and processes only the last, reporting
`main symbol 'main' not found`.

**Tractability moved, and the direction of §14 item 1(b) did not.** §13.3's
4-key probe, re-run unchanged:

| `--unwind` | 2026-07-27 (8.4.0, Linux x86_64) | 2026-09-06 (8.5.0, macOS arm64) |
|---|---|---|
| 5 | 85.9 s | 54.9 s, `SUCCESSFUL` |
| 8 | > 280 s — timeout | 97.4 s, `SUCCESSFUL` |
| 12 | — | 181 s |
| 16 | — | 305 s |

The cliff between 5 and 8 is gone and cost is roughly linear in the bound.
**Host and architecture differ from the original row, so this is not a clean
A/B and must be re-run on Linux before the figures are cited** — the same
caveat M9 (G9) attached to its own residue, for the same reason. What the
change buys is a larger affordable Tier B′ harness, not whole-TU verification:
the `irep_idt` probe above still times out.

**The lesson is M9 (R21)'s, applied to a different column.** R21 stayed
recorded as a limitation for three weeks after a fix closed it, because a row
closed as a limitation is a row nobody re-measures. §13.2 and §14 item 1(a)
have the same shape — a *blocker* nobody re-measures — and did the same
thing three times over: G1–G7 closed without notice, then G9, then the boost
residue. All three were found by re-running the probe, never by prediction.
The probe is eight lines and in Appendix C; it should be run at the top of
every milestone, not when something else prompts it.

| Artefact | Invocation | Verdict |
|---|---|---|
| `#include <goto-symex/renaming.h>` | `--std c++23 --parse-tree-only` | 0 errors |
| same | `--std c++23 --unwind 2` | abort, `clang_c_convert.cpp:2875` (G12) |
| `#include <util/symtab/symbol.h>` | `--std c++23 --unwind 1` | `CONVERSION ERROR` (G13) |
| `src/goto-symex/execution_state.cpp` | `--std c++23 --parse-tree-only` | 7 distinct errors, all library-model |
| `irep_idt` probe, header only | `--std c++23 --unwind 6` | `FAILED` in 10 s — unbodied `get`, not a defect |
| same, `#include`ing `string_pool.cpp` | `--std c++23 --unwind 6` | timeout at 500 s |

**No §9.2 row moves and no property in §8 is claimed.** This entry re-measures
§13 and §14 only.

> **Correction, 2026-09-06 (same day) — both G12 and G13 were mis-attributed
> above; see M9 (G12/G13 attribution corrected).** The G12 row named
> `boost::detail::function::basic_vtable` and the G13 row named an
> anonymous-union member. Neither is the cause. The tables in §13.2 and §14
> item 1(a) carry the corrected text; this entry's own body is left as written
> because §15 is append-only.

### M9 (G12/G13 attribution corrected) — 2026-09-06, two causes asserted instead of bisected

The entry above named a cause for each of G12 and G13. Both were wrong, and
they were wrong in the same way: a plausible candidate was read off a large
dump and asserted, rather than bisected to.

**G13 is `__atomic_test_and_set` and `__atomic_clear`, not a union.** The row
said "`__atomic_*` builtin applied to an anonymous-union member", taken from
the source line `boost/smart_ptr/detail/spinlock_gcc_atomic.hpp:38` that the
error pointed at — where an anonymous union does appear. Deleting the union
from a hand-written copy changes nothing; both versions fail identically. A
census of the seven builtins settles it:

| Builtin | Verdict |
|---|---|
| `__atomic_load_n`, `__atomic_store_n`, `__atomic_fetch_add`, `__atomic_exchange_n`, `__atomic_compare_exchange_n` | `VERIFICATION SUCCESSFUL` |
| `__atomic_test_and_set`, `__atomic_clear` | `ERROR: Unknown Atomic expression` → `CONVERSION ERROR` |

`clang_c_convert.cpp:4620-4700` switches on 21 `AO__atomic_*` cases and those
two are absent; `log_error("Unknown Atomic expression")` at 4701 is the default
arm. It reproduces in three lines of **C**, so it is a `clang-c-frontend`
defect and not a C++ or boost one at all:

```c
unsigned char c;
int main(){ return __atomic_test_and_set(&c, __ATOMIC_ACQUIRE); }
```

**G12's cause is not established, and the boost attribution was a guess.** It
came from picking one `InitListExpr` out of the 124 in a 328k-line AST dump
because its shape — a dependent list of type `'void'` with two
initialisers — matched the assertion. Bisecting the include graph one header at a time
instead puts the trigger somewhere else entirely: `irep2/irep2.h` converts and
verifies, **every** one of `irep2_type.h`'s own includes converts and verifies
(`optional`, `irep2/irep2.h`), and `irep2/irep2_type.h` aborts. The trigger is
in that header's own 586 lines, and boost is not on the path. Four
hand-reductions failed to reproduce it — a dependent typedef chain, a nested
initialiser list behind a parameter pack, `std::make_tuple` of member pointers
as a `constexpr` static, and a `constexpr` static of dependent type — so the
next step is C-Reduce, not another guess.

**The lesson is M9 (R21)'s again, one level down.** R21 was a row nobody
re-measured; this was a cause nobody bisected. Both cost the same thing: a
plausible statement in a document that a later reader has no reason to doubt.
The bisect that found the real answer took nine `esbmc` invocations and less
time than writing the wrong sentence did. **A cause read off a dump is a
hypothesis; only the bisect that isolates it makes it a finding**, and §9.2's
own preamble already says as much for code-level findings — it applies to
tooling blockers too.

| Artefact | Invocation | Verdict |
|---|---|---|
| `__atomic_test_and_set` on a plain `unsigned char` | default, C | `Unknown Atomic expression` |
| same, with the anonymous union restored | `--std c++23` | identical — the union is not load-bearing |
| five other `__atomic_*` builtins | `--std c++23` | `VERIFICATION SUCCESSFUL` |
| `#include <irep2/irep2.h>` | `--std c++23 --unwind 1` | `VERIFICATION SUCCESSFUL` |
| `#include <irep2/irep2_type.h>` | `--std c++23 --unwind 1` | abort at `clang_c_convert.cpp:2875` |

### M9 (G12 reduced) — 2026-09-06, 586 lines to five, and a subagent's answer that was not a reduction

G12's row said "C-Reduce is the next step". It was run, and the result is
#7643's reproducer: `src/irep2/irep2_type.h` reduces from 586 lines to five,
121 bytes, still aborting at `clang_c_convert.cpp:2875`.

```cpp
#include <irep2/irep2.h>
class a : type2t {
  std::vector<irep_idt> b;
  static constexpr auto c = make_tuple(&a::b);
};
```

**The predicate is the part worth copying.** It required four things at once:
no `PARSING ERROR`, `Converting` reached, the substring
`init_stmt.getNumInits() == 1`, and `clang_c_convert.cpp, line 2875`. The
first two are what stop C-Reduce from producing ill-formed C++ that dies
earlier in the parser — the standard failure mode, and one that looks exactly
like success. It returns 0 on the reduced file in a clean temporary directory
and non-zero on `int main(){return 0;}`.

**Two setup traps cost a run each.** C-Reduce copies *only* the file under
reduction into its temporary directory, so a predicate that reads a driver
`t.cpp` or a sibling `type_kinds.inc` from the invocation directory fails on
the original input and C-Reduce refuses to start. The script has to synthesise
its own driver and copy its own auxiliary files from an absolute path. Second,
`irep2_type.h` includes `<irep2/type_kinds.inc>` by angle-bracket path, which
has to be rewritten to a quoted relative include before the header can be
reduced in isolation.

**What is isolated and what is not.** The construct is a `static constexpr
auto` initialised from `std::make_tuple` of a pointer-to-member, in a class
deriving from `type2t`, with a `std::vector<irep_idt>` member. Which
ingredient is load-bearing is still open — four standalone variants all reach
`VERIFICATION SUCCESSFUL`:

| Variant | Verdict |
|---|---|
| `std::make_tuple()`, no arguments | `SUCCESSFUL` |
| `std::make_tuple(&S::a, &S::b)`, `int` members | `SUCCESSFUL` |
| `std::make_tuple(&S::v)`, `std::vector<int>` member | `SUCCESSFUL` |
| same over the **real** `irep_idt` (`#include <util/irep/irep_idt.h>`) | `SUCCESSFUL` |

So `irep_idt` is not sufficient on its own and something else reached through
`irep2.h` — most plausibly the `type2t` base — is required. Re-reducing with
`irep2.h` inlined would settle it; the predicate is reusable unchanged.

**A one-line input hits the same assertion, and is not a reduction of this
header.** `__complex__ int c = {1, 2};` aborts identically;
`__complex__ int c = {1};` verifies. `_Complex` is a scalar builtin that takes
a two-element brace-init, so it is neither struct/array/vector nor union and
has more than zero initialisers — the one combination the arm does not cover.
It is a clean self-contained case for the missing arm and is recorded as such,
**separately** from the header case, because nothing establishes the two share
a trigger beyond the `assert` they both land on.

**That separation is the entry's real content.** The one-liner arrived from a
`creduce-reducer` subagent reporting "586 lines to 1 line, no C-Reduce run
needed", having reasoned from a *comment* in `irep2_type.h` mentioning
`_Complex` and a class named `complex_type2t` to the conclusion that
`__complex__` was the trigger. `complex_type2t` is an irep2 IR class; the
header contains no `__complex__` declaration, as `grep` shows in one command.
The reproducer is real and the bug is real; the attribution was word
association. Taking it at face value would have put a confident wrong root
cause into #7643 — the same defect M9 (G12/G13 attribution corrected) had just
been written to fix, one working day earlier. **A subagent's root cause is a
hypothesis with the same status as one's own**, and the check that settled it
cost one `grep`.

| Artefact | Invocation | Verdict |
|---|---|---|
| reduced `irep2_type.h`, 5 lines | `--std c++23 --unwind 1` | abort at `clang_c_convert.cpp:2875` |
| predicate in a clean `mktemp -d` | `test.sh` | 0 on reduced, 1 on `int main(){return 0;}` |
| `__complex__ int c = {1, 2};` | default | abort, same line |
| `__complex__ int c = {1};` | default | `VERIFICATION SUCCESSFUL` |
| four `make_tuple` variants above | `--std c++23` | `VERIFICATION SUCCESSFUL` |

### M9 (G14, R53) — 2026-09-24, the self-verification blocker was a false SUCCESSFUL

G12 and G13 are closed on master (G12 by #7702, #7801 and #7938; G13 by #7658): `util/symtab/symbol.h`
verifies, and `irep2/irep2_type.h` and `goto-symex/state/renaming.h` convert.
Both then aborted during symex, which is new: `symex_assign_member` built a
`with2t` whose value type did not match the member, and
`assert_type_compat_for_with` (`irep2_expr.cpp:333`) fired. Recorded as **G14**.

**Reduction.** The ten local headers `irep2_type.h` reaches were inlined into
one 144,899-byte TU, leaving the library includes alone so ESBMC's own C++
models still resolve them. C-Reduce took that to 210 bytes. The predicate
required no `PARSING ERROR`, `Starting Bounded Model Checking`, and the exact
assertion text. It returned non-zero on `int main(){return 0;}`. Two classes,
each with `static constexpr auto c = std::make_tuple(&X::m)`, one member `int`
and one `std::vector<int>`: one class alone, two `int` members, or two vector
members all verify.

**Cause.** The GOTO dump has a single `make_tuple`
(`c:@N@std@F@make_tuple<#p1 >#&&S0_#`) typed for the vector instantiation, and
both calls reach it. Clang's USR spells a member-pointer template argument as
nothing, so the two specialisations share an id. The abort is where the
collision happens to surface. The same collision gives wrong verdicts without
an abort:

| Program | Before | After | Native |
|---|---|---|---|
| `get<T>` returns `traits<T>::v`; assert `get(&A::b) == 1`, `get(&B::e) == 2` | `FAILED` | `SUCCESSFUL` | passes |
| same, first assertion `== 2` | **`SUCCESSFUL`** (Bitwuzla, Z3) | `FAILED` | aborts |
| `W<T>::get()` over the same traits, `W<int A::*>`, `W<long B::*>` | `FAILED` | `SUCCESSFUL` | passes |
| same, first assertion `== 2` | **`SUCCESSFUL`** | `FAILED` | aborts |
| the 210-byte G14 reproducer, `--std c++23` | abort | `SUCCESSFUL` | — |

**R53, fixed.** `usr_gap_suffix` walks the declaration's contexts,
printing the template arguments of every function, class and variable
specialisation on the way and the canonical type of every function, and
appends that text to a USR-derived id when it contains `::*`. The function
type is needed because review found the same collision on plain overloads,
`int f(int A::*)` and `int f(long B::*)`, both `c:@F@f# #`, and on function
templates overloaded only by such a parameter. Ids with no member pointer are
byte-identical, so the change reaches only programs the collision already
broke. Records needed nothing: their ids come from `getFullyQualifiedName`,
which spells the type. Redeclarations spelled through an alias, an out-of-line
member of a specialisation, and an `extern template` followed by an explicit
instantiation each still produce one symbol, because the stored arguments are
canonical. Nine tests pin it, each mutation-checked against the unfixed
binary: `regression/esbmc-cpp/cpp/member_pointer_template_arg{,_fail}`,
`member_pointer_class_template_arg{,_fail}`, `member_pointer_overload{,_fail}`,
`member_pointer_var_template{,_fail}` and `member_pointer_make_tuple` (the G14
reproducer).

**The nullptr residual, fixed the same day.** A `nullptr` non-type template
argument is also spelled as nothing by the USR, and it prints as a bare
`nullptr`: `template<auto P>` at `(int *)nullptr` and `(long *)nullptr` was
`c:@F@g<#>#` for both and reported a false SUCCESSFUL, and so did the
member-pointer form. `usr_gap_suffix` now also records each nullptr
argument's type, through packs, and appends the suffix when there is one:
`regression/esbmc-cpp/cpp/nullptr_template_arg{,_fail}`. A C++20 class-type
non-type argument makes ESBMC exit with `Unable to generate the USR`; that is
separate and pre-existing.

**Self-verification after the fix.**

Invocation for every row: `--std c++23 --unwind 1 -Isrc -Ibuild/src
-Isrc/util -Isrc/util/lib` plus the directory holding `immer`, `fmt` and
`nlohmann` (`-I/opt/homebrew/include` on macOS).

| Driver (`#include` + empty `main`) | Invocation | Verdict |
|---|---|---|
| `util/symtab/symbol.h` | as above | `SUCCESSFUL` (G13 closed) |
| `irep2/irep2_type.h` | same | `SUCCESSFUL` (G14 closed) |
| `goto-symex/state/renaming.h` | same | `SUCCESSFUL` (G14 closed) |
| `goto-symex/state/goto_symex_state.h` | same | `PARSING ERROR`, not yet triaged |

An empty `main` exercises only the headers' static initialisers. The next step
is the one §13.6 WI-4 asks for: drive `renaming::level1t` from `main` and
mutation-check an assertion on it.
### M9 (G18, R55) — 2026-09-25, the self-verification violation was a hoisted initializer

G18 was `dereference failure: invalid pointer` in the atomic model's
`fetch_sub`, on an empty `main` that includes `irep2/irep2_utils.h`, with the
sliced and unsliced runs disagreeing. Two id collisions found on the way, R53
and R54, were real but not the cause: removing both left G18 unchanged.

**Reduction.** A divergence predicate kept the reduction honest. The sliced
`--z3` run had to fail on `fetch_sub` with `invalid pointer`, and the
`--no-slice` run had to succeed. A genuine program defect would fail both, so
C-Reduce could not converge on one. The ESBMC-tree headers were inlined with a
guard-aware inliner (13,498 lines), and C-Reduce took that to 35 lines. The
reduced program runs clean under ASan and UBSan. In it, a function-local
`static h c = constant_bool2tc(false);` sits in a function nothing calls, and
its initializer destroys a temporary whose pointer comes from a function with
no body. `--goto-functions-only` shows `c=constant_bool2tc(0)` in
`__ESBMC_main`, before `main`.

**R55.** `get_var` hoists every static initializer into `static_lifetime_init`.
Its own comment gives the reason: in C the initializer is a constant
expression, so running it early "makes no difference". C++ runs a dynamic
initializer the first time control passes the declaration ([stmt.dcl]/3), so
the hoist is wrong in both directions:

| Program | Before | After | Native |
|---|---|---|---|
| `static int c = bump();` in a function never called, `assert(g == 1)` | **`SUCCESSFUL`** | `FAILED` | aborts |
| the same, `n()` called twice, `g` checked before and after | `FAILED` | `SUCCESSFUL` | passes |
| `static T t(x)`, constructor counted, called with 3 then 9 | `FAILED` | `SUCCESSFUL` | passes |
| an initializer that throws on its first call and is retried | `FAILED` | `SUCCESSFUL` | passes |
| `static S s(gs)`, trivially copyable, `gs` changed before the call | `FAILED` | `SUCCESSFUL` | passes |
| G18's 35-line reproducer | `FAILED` | `SUCCESSFUL` | passes |

**Fixed.** A C++ function-local static whose initializer is not a constant
initializer, and which is not an array, is left zero-initialised. The frontend
adds a static `bool` `<id>$init_guard`, copying `is_thread_local`, and
`convert_decl` lowers the declaration to
`atomic { if (!guard) { init; guard = 1; } }`. The guard's presence in the
symbol table is the marker, because a `#` flag on the declaration does not
survive the IREP2 round trip in `goto_convert_functions`. The initializer goes
through `convert_decl_initializer`, so a constructor builds the static in
place.

**Review changed the design.** The first version lowered the guard in the
adjust pass as `x = init`. That builds a temporary, copies it, and destroys it,
which produced a new false SUCCESSFUL (a destructor counter read 1 where native
C++ reads 0). It also aborted on a trivially copyable struct whose declaration
carried no initializer operand. It also missed `thread_local`, and it
initialised twice under concurrent first calls. Moving the lowering to
`convert_decl` and wrapping it in an atomic section fixed all four. Pulling
the static arm out of `get_var` into `get_static_var_init` keeps the
complexity gate passing.

**Residuals.** Static local arrays keep the hoisted form. So does
`--clang-cpp-irep2-adjust-only`, whose adjuster does not carry the guard;
`has_dynamic_local_init` checks the option so that path is unchanged. ESBMC
models no exit-time destructors for statics, before or after this change. The
k-induction step havocs the guard and the static independently, which can turn
a SUCCESSFUL into UNKNOWN; it cannot hide a bug.

### M9 (R84) — 2026-10-02, R55's array residual, and the filler clang does not read

R55 left static local arrays in the hoisted form. That is the same false
SUCCESSFUL R55 fixed for scalars: an array's dynamic initializer ran in
`static_lifetime_init`, before `main`, whether or not the function was ever
called ([stmt.dcl]/3).

| Program | Before | After | Native |
|---|---|---|---|
| `static int a[2] = {bump(), bump()};` in a function never called, `assert(g == 2)` | **`SUCCESSFUL`** | `FAILED` | aborts |
| `static int a[2][2] = {{bump(), 7}, {0, bump()}};`, called twice, `g` checked around the calls | `FAILED` | `SUCCESSFUL` | passes |
| `static int a[3] = {k, k * 2};` with `k` a parameter, called with 3 then 9 | `FAILED` | `SUCCESSFUL` | passes |
| `static int a[2](bump(), 5);` (C++20) | `FAILED` | `SUCCESSFUL` | passes |
| `static T a[2] = {}`, `T()` not `constexpr`, never called, `assert(g == 2)` | **`SUCCESSFUL`** | `FAILED` | aborts |
| `static T a[2];`, `T()` not `constexpr` | `FAILED` | `FAILED` | passes |

**Fixed.** `has_dynamic_local_init` admits an array unless its initializer is
one `CXXConstructExpr`. Dropping the exclusion alone left the `{}` row
hoisted: `Expr::isConstantInitializer` checks an `InitListExpr`'s explicit
elements and not its array filler, so a list with no elements is "constant"
whatever constructor fills it. The test is now
`VarDecl::hasConstantInitialization`, which is [basic.start.static]/2's
constant initialization and what [stmt.dcl]/3 refers to.

**Tests.** `static_local_array_dynamic_init{,_fail}` change verdict with the
array exclusion restored, and `static_local_array_filler{,_fail}` with
`isConstantInitializer` restored. All four flip against master under the
default solver and `--z3`. The 85 regression directories with a
function-local `static`, `esbmc-cpp/cpp` (1273) and the `esbmc-cpp11`,
`esbmc-cpp20`, `bug_fixes`, `gcc-template-tests`, `destructors` and `cbmc`
suites (427) pass.

**Residual.** The last row: an array built by one constructor call keeps the
hoisted form. `static_lifetime_init` (`clang_cpp_maint::adjust_init`) expands
that call per element; `adjust_decl_block` does the same for automatic arrays
and skips statics, and `convert_decl_initializer` would retarget the single
call at the whole array. A braced list of class temporaries,
`static D a[2] = {D(3), D(4)}`, is now initialised on first use, but its
counters are wrong for an automatic array too; #8113 and #8114 address that.

### M9 (R54) — 2026-09-24, a census of colliding ids, and a C false SUCCESSFUL it found

G18's single-state counterexample suggested another naming collision, since
G14 had been one. The census was instrumentation, not inference: a temporary
hook in `clang_cpp_convertert::get_decl_name` recorded each id with the
canonical declaration that produced it and printed every id reached by two
different canonical declarations. On `#include <irep2/irep2_utils.h>`, the
smallest header that reproduces G18, and after R53, it reported field and
parameter names, which are component names and not symbols, and two record
collisions: `tag-struct FMT_COMPILE_STRING`, the local struct fmt's
`FMT_STRING` macro defines at every use, and `fmt::fstring<FMT_COMPILE_STRING,
...>`, a specialisation over it.

**The collision reproduces in six lines of C.** Two functions, each with a local
`struct S`, share `tag-struct S`. With the members in opposite orders, a
program that aborts natively reports `VERIFICATION SUCCESSFUL` under Bitwuzla
and Z3. With different member types, symex aborts in
`assert_type_compat_for_with`, the G14 assertion.

| Program | Before | After | Native |
|---|---|---|---|
| C, `struct S { int a; int b; }` in `f`, `{ int b; int a; }` in `g`, `*(int *)&s = 7; return s.a;` both | **`SUCCESSFUL`** | `FAILED` | aborts |
| C, `struct S { long a; }` in `f`, `{ char a; }` in `g` | abort | `SUCCESSFUL` | passes |
| C++, `Box<S>` over each function's local `S` | abort | `SUCCESSFUL` | passes |
| C++, same, one assertion wrong | abort | `FAILED` | aborts |
| C++, local class in `h<char>` and `h<long>` | `SUCCESSFUL` | `SUCCESSFUL` | passes |

The last row already worked: the specialisation's USR separated the two.
**R54 is fixed** in `clang_c_convertert::get_decl_name`. A named local record
is qualified by its enclosing function's id and its definition's line and
column, plus the raw encoding of its macro location when a macro expanded it. The definition's
location keeps a forward declaration on the same id. The location separates
blocks of one function, the macro location separates blocks from one macro
expansion, nested expansions included, and the function id separates instantiations of a function
template. A record that is, or is a member of, a class template specialisation
is qualified by the ids of the function-local declarations among its
arguments: records, enums and declaration arguments, reached through packs,
pointers, references, arrays, function types and nested specialisations. The
suffix is identifier-shaped, because goto2c prints the name as a C tag and
`reformat_class_name` splits on `:`. Disabling the specialisation arm brings
the `Box<S>` abort back. The first version of that walk looped on reference
types, because `getPointeeOrArrayElementType` does not unwrap them, and the
converter hung in `Converting`.

Code review found four of those shapes collided under the first version of
the fix, and each is now separated: macro-expanded blocks (a false
SUCCESSFUL), local-enum and declaration arguments, members of a specialisation,
and forward declarations.

**Residuals, measured.** Member-pointer template arguments were not walked at
first; they now are, through `getMostRecentCXXRecordDecl`, which every
supported LLVM has: `Box<int S::*>` over two functions' local `S` read `g`'s
object through `f`'s one-field `S` and the solver aborted on the out-of-range
tuple field (`local_member_pointer_template_arg{,_fail}`). Locals of blocks and captured regions have no enclosing
`FunctionDecl`. Two same-named **variables** in one macro expansion still
collide, because clang's USR for a local variable is its expansion offset:
`{ struct S {...} s; } { struct S {...} s; }` from one macro now gets two
records but one `c:p3.c@259@F@main@s`, and still reports a false SUCCESSFUL.
That is a variable-naming defect, not a record one, and is left for its own
change.

**G18 is not caused by either collision.** With both removed, and the census
reporting nothing else, `irep2_utils.h` still fails on the same `fetch_sub`
claim. The slicer and the unsliced formula still disagree: with Z3, the sliced
run reports `FAILED` and `--no-slice` reports `SUCCESSFUL`. With Bitwuzla,
`--no-slice` aborts on a tuple-sort mismatch (`smt_tuple_node_ast.cpp:142`),
or on an array-store width mismatch (`bitwuzla_conv.cpp:475`) under
`--tuple-sym-flattener`. So the unsliced formula is ill-typed, and neither
verdict can be trusted until the type error is found. G18 stays open, now as a
slicer-versus-no-slice divergence on an ill-typed formula (the H-C1 oracle).

### M9 (R56) — 2026-09-25, R54's variable residual, as a C false SUCCESSFUL

R54 recorded that two same-named local variables in one macro expansion still
collide, because clang's USR for a local variable is its expansion offset.
Three lines of C turn that into a wrong verdict. With
`#define TWO { unsigned char s = 200; r1 = s; } { int s = 1000; r2 = s; }`,
both `s` are `c:t.c@113@F@main@s`, typed by the first. The second block's 1000
is truncated to 232, so `assert(r2 == 232)` verifies under Bitwuzla and Z3,
while native C aborts on it. `assert(r2 == 1000)`, which passes natively,
fails.

**Fixed** at the one place every USR-derived id is made: a local variable whose
location is a macro expansion gets `_m<raw encoding>` of that location appended.
Every expanded token has its own macro location, so this separates both the
two `s` above and an inner macro expanded twice inside one outer expansion,
which a spelling offset — the first version, and what #7530 uses for lambdas —
does not: `OUTER` expanding `INNER(unsigned char, ...)` and `INNER(int, ...)`
kept one `v` and a false SUCCESSFUL. A corpus-wide id census found that shape in
bzip2 (`BZ2_decompress`) and in `container_of` (`github_2512_1`). Both halves of
`regression/esbmc/macro_local_same_name{,_fail}` and `macro_local_nested{,_fail}` flip against the unfixed
binary. R54's mixed shape, a record and a variable of the same names in one
expansion, needs both fixes.

### M9 (R57) — 2026-09-25, the abort a class-type template argument causes

R53's review recorded that `template <S s>` instantiated at `S{1}` makes ESBMC
exit with `Unable to generate the USR`. Clang's USR generator has no spelling
for a class-type non-type argument, so it fails on the specialisation `g<S{1}>`,
on members and constructors of `W<P{2}>`, on their parameters, and on the
template parameter object `S{1}` names (a `TemplateParamObjectDecl`, which
also never reaches the converter as a declaration).

**Fixed.** When the USR fails, `get_mangled_id` names the declaration by its
Itanium mangling. That mangling does encode the argument (`_Z1gIXtl1SLi2EEEEiv`).
Constructors and destructors use their complete-object variants, and a
parameter takes its function's mangled id plus its name and index. The
fallback runs only where the USR would have aborted, so every existing id is
unchanged. A reference to a template parameter object now adds its symbol on
first use: a static object whose value is the `APValue` clang holds, converted
by `get_APValue_expr`. The first version of the fix named the object but
created no symbol, so `s.x` read an unconstrained value and a passing program
reported `FAILED`.

| Program (`--std c++20`) | Before | After | Native |
|---|---|---|---|
| `g<S{1}>() == 1` | abort | `SUCCESSFUL` | passes |
| `g<S{1}>() == 2` | abort | `FAILED` | aborts |
| `W<P{2}>`, constructor and `get()` | abort | `SUCCESSFUL` | passes |
| `f<Out{{1}, 2}>()`, nested aggregate | abort | `SUCCESSFUL` | passes |

`TemplateParamObjectDecl` is clang 12 and later, so its two uses are gated on
`CLANG_VERSION_MAJOR`.
### M9 (G15–G18) — 2026-09-24, `goto_symex_state.h` parses, and the first verdict is a violation

With G12–G14 out of the way (§15 M9 (G14, R53), PR #7979), the remaining
self-verification header, `goto-symex/state/goto_symex_state.h`, failed to
parse on three operational-model gaps. Each was measured against native
`clang++` with libc++ in C++11, 17 and 23, where all three compile and run:

| ID | Gap | Model | Smallest failing input |
|---|---|---|---|
| **G15** | no `operator>>(istream &, istream &(*)(istream &))`, and `std::ws` declared but never defined | `src/cpp/library/istream` | `is >> std::ws`, from boost `property_tree` and yaml-cpp |
| **G16** | no `std::u16string` / `std::u32string` | `src/cpp/library/string` | `std::u16string a;`, from boost `core/type_name.hpp` |
| **G17** | `shared_ptr<void>` and `unique_ptr<void, D>` do not instantiate: `operator*` returns `T &` | `src/cpp/library/memory` | `std::shared_ptr<void> p;`, `goto_symex_state.h:110` |

All three are fixed. `operator*` now returns `add_lvalue_reference<T>::type`,
as libc++ declares it and [util.smartptr.shared.obs] requires, and
`add_lvalue_reference` gains its cv-`void` specialisations so
`shared_ptr<const void>` works too. `u16string`/`u32string` are gated at C++11,
where `char16_t` exists; the tests pin `--std c++11`, and `--std c++98` turns
`u16string_typedef` into a `PARSING ERROR`. Six tests:
`regression/esbmc-cpp/cpp/{istream_ws_manip,u16string_typedef,smart_ptr_void}{,_fail}`.

**G18, open.** With these fixes and R53 applied together, the header converts
and symex completes. An empty `main` then reports `VERIFICATION FAILED`:
`dereference failure: invalid pointer` in the atomic model's `fetch_sub`
(`/esbmc-vfs/cpp/atomic:150`). The counterexample has a single state, so no
program step precedes the violation; the neighbouring claims are in
`irep_container` and `irep2.h`'s `release`, which decrements a reference count
through that `fetch_sub`. Whether this is a model artefact or a real defect in
how a static irep2 object is initialised is not yet known.

### M9 (R58) — 2026-09-25, a corpus-wide id census, and the collision it found in multi-file C

R53–R56 were each one way two declarations reached one symbol id, found one at
a time. This round looked for all of them at once. A temporary hook recorded
every id the frontends produce against the canonical declaration that
produced it, and reported ids reached by two. It was run with each test's own
flags and `--goto-functions-only` over 6,518 C and C++ regression
directories, on a build carrying R53–R56. Most raw reports were one entity
named twice for legitimate reasons: an operational-model header parsed into
two units, a forward declaration in `iosfwd` and its definition in `ostream`.
Restricting reports to user code left 61 collisions in 12 tests, in three
groups:

| Group | Tests | Outcome |
|---|---|---|
| Locals and records declared by an inner macro expanded twice inside one outer expansion | bzip2's `BZ2_decompress` (three tests), `github_2512_1` (`container_of`) | a false SUCCESSFUL for both variables and records; R56's and R54's spelling offset does not separate the two expansions. Both now use the macro location's raw encoding, on their own PRs |
| Parameters of two lambdas in one macro | `github_7530{,_fail}` | benign: the function USR encodes parameter types, so only same-typed parameters collide, and symex renames a parameter per activation, so even one lambda calling the other inside its own call verifies correctly |
| A header's `static` function or variable, one copy per file | `github_902{,-extern}`, `01_cbmc_Linking2`, `github_1210-2-*` | **R58**, below |

**R58.** `clang_c_languaget::parse` merges every input file into the first
one's AST. `ASTImporter` correctly keeps a separate copy of each
internal-linkage declaration, so `counter` in two files is two declarations.
But the USR names the header, so both became `c:h.h@F@counter`, and their
static locals became one `c:h.h@27@F@counter@c`. `c_link`'s module-based
rename of clashing file-local symbols never ran, because the files were
converted in one context. Qualifying by the file at the top of the include
chain did not work either: the importer does not preserve the imported
copy's include chain, and every copy resolved to the first file.

**Fixed** by numbering. `header_internal_suffix` records, for each
internal-linkage function or variable, the canonical declarations that share
its USR in the order they are first named. The first keeps its id, and each
later one gets `@tu<k>`. Its locals take the same suffix through their owning
function. The first version qualified every internal-linkage declaration
outside the main file, and that broke the build: the Python library's
`list.c` is included into another unit, and `python2goto` looks up its static
`__ESBMC_float_buf` by id. Keeping the first copy's id is what leaves
single-file programs and the operational models untouched.

| Program (two files, one header) | Before | After | Native |
|---|---|---|---|
| `static int counter(void) { static int c; ... }`, one call from each file, `assert(y == 2)` | **`SUCCESSFUL`** | `FAILED` | aborts |
| the same, `assert(x == 1 && y == 1)` | `FAILED` | `SUCCESSFUL` | passes |
| `static int g` bumped from each file, `assert(g == 3)` | **`SUCCESSFUL`** | `FAILED` | aborts |
| the same program in C++ | — | `FAILED` | aborts |

### M9 (WI-4 re-measured) — 2026-09-25, the driver converts, and immer's release loop is the wall

With R53–R55 and G15–G17 applied together, `goto-symex/state/renaming.h`,
`irep2/irep2_utils.h` and `goto-symex/state/goto_symex_state.h` each reach
`VERIFICATION SUCCESSFUL` with an empty `main`, under the §13 invocation. The
next step, §13.6 WI-4, is a driver that calls into `renaming::level1t`: look up
a `name_record`, `set` it twice, and assert the value read back, with a
mutated twin that must fail. Both halves convert and symex runs, but neither
reaches a verdict in 20 minutes at `--unwind 3`: symex is still in immer's
`hamts/node.hpp:1113` `delete_deep` and `util.hpp:109` `destroy_n`.

Allocating the `level1t` with `new` and never freeing it does not help, so
the loops are not the map's destructor at scope exit. They are inside `set`:
a persistent map replaces its root on every update, and releasing the old
root's reference count walks the HAMT node it frees. The blocker for WI-4 is
therefore the cost of immer's release path, not conversion. §13.3's
`unordered_map` scaling measurement found the same kind of wall in a
different container.
### M9 (R59) — 2026-09-26, R44's residual reaches well-defined C

R44 recorded that a walk whose two ends reach different members does not share
a base, which for an `int *` is undefined behaviour anyway. A `char *` walk over
the object representation is not: it is defined, and its trip count is a
constant. Measured on master, `for (char *p = (char *)&s.a[0]; p !=
(char *)&s.b[1]; ++p)` returned no verdict in 3,072 s, and so did the walk
within one member, `(char *)&s.a[0]` up to `(char *)&s.a[1]` (2,544 s). With
`--unwind 13` or `--smt-symex-guard`, both decide in under a second with the
right verdict, so this is the R30 family: the exit rests on the guard folding.
It never folds because `normalize_addressof_index` looks through `address_of`
and pointer addition, not through a cast.

**Fixed** in `byte_address_on_root`. A pointer to a byte, cast or not, of a
member/index chain over a named struct, union or non-byte array is rewritten
as `(char *)&root + byte offset`, using one canonical anchor for every byte view
of the object. The canonical anchor is what makes both ends compare equal: a
cast the frontend wrote and one the simplifier built printed identically but
did not compare equal, and the first version stopped there. A bare byte base
compares as `base + 0`.

Code review of the first version found four defects; each is fixed, and each
fix is visible in the code:

| Defect in the first version | Evidence | Fix |
|---|---|---|
| The chain was rooted with `get_base_object`, which descends through a dereference, so `(char *)&p->y` became the address of the variable `p`. The same simplifier prunes claims before symex. | a division by zero UBSan reports was missed; a correct one was flagged | walk only member and index steps, and stop at anything else |
| `&c` of a char scalar recursed forever: the anchor was a no-op cast that simplified back. | `github_5872_ptr_order_{pass,fail}` crashed | only a struct, union or non-byte array root, and never an uncast root |
| The bare-base comparison ignored the pointee size. | `struct E {}; p != p + 1` reported SUCCESSFUL | bytes only |
| A cast of `&huge_array` to `char *` tripped `array_type2t::get_width`. | `alloca_ptrdiff_max`, `vla_ptrdiff_max` aborted | anchor an array at its first element |

Twelve CORE tests the first version broke pass again, as do the four new
walk tests, which time out on master. `char_view_through_pointer{,_fail}`
pass on master too; they pin the dereference defect rather than the original
bug.

### M9 (G18, R64, WI-4) — 2026-09-27, G18 does not reproduce, and WI-4's next wall

**G18 does not reproduce on master.** With `goto-symex/state/goto_symex_state.h`
included, an empty `main` verifies SUCCESSFUL in 7 s at `a751d4d186`, with and
without `--no-slice`, and all 2,145 claims simplify away. It is also
SUCCESSFUL at `b10750981a`, where R53 merged, so no later commit fixed it: the
violation was measured on #7980's branch with a pre-merge R53 applied.

**WI-4 still misses its gate.** `renaming::level1t l1;` converts, and symex
never terminates: `level1t`'s destructor reaches immer's `delete_deep` and
`destroy_n` over the empty map's node, whose count is not constant. A bare
`immer::map<int, int> m;` does the same. Probing a copy of immer found the
cause: the static empty node's reference count drops to one before the map is
destroyed, so the map's own `dec()` frees it. The extra `dec()` came from
`map`'s default member initializer `impl_t impl_ = impl_t::empty();`, a
converting constructor from `node_t *` that ESBMC built into a temporary
`champ`, copied into the member, and destroyed (R64).

**R64, fixed.** A class-typed member initialised from a prvalue of its class is
that prvalue's result object ([dcl.init]/17.6.1), and clang marks the
pre-C++17 copy elidable and elides it. `get_member_initializer` converted the
temporary clang binds the prvalue to, so every such member got a second object:
`C impl_ = C::make();` copied a temporary in and destroyed it, `C impl_ =
C{&x};` called the constructor on no object and copied a nondet temporary in,
and `M() : impl_{C::make(&x)}` was read as aggregate initialisation, storing
the temporary's address in `p`. `member_result_object` now peels the default
member initializer, parentheses, the bound temporary, a transparent braced
list ([dcl.init.list]/3.2), prvalue qualification and converting casts, and an
elidable copy, so the constructor or call builds the member itself. Review
found the `const` member, explicit-cast and parenthesised forms missing from
the first version. The seven pairs
`member_init_{prvalue_dtor,prvalue_value,braced_prvalue,const_prvalue,functional_cast,elided_copy,converting_ctor}{,_fail}`
match the native program and are wrong on master, both halves. The C++ suites
pass apart from local pre-existing failures.

Not fixed, and unchanged by R64: a local `C c = C::make();` under
`--std c++14` still destroys a surplus copy, members constructed before an
initializer throws are not destroyed ([except.ctor]/3), mem-initializer
temporaries die at the end of the constructor rather than of their
full-expression, and the aggregate-initialisation surplus destructor pinned by
`aggregate_init_temp_double_destroy` (KNOWNBUG) is a separate path. Fixed as R83.

**WI-4's next wall.** With R64, the empty node is no longer freed on any path
(`--unwind 1` passes a probe asserting it), yet the unbounded run still unwinds
`destroy_n`: the refcount guard `root->dec()` reaches symex through placement
new into static `aligned_storage` and the atomic model, and does not fold, so
the dead `delete_deep` branch is explored with a symbolic count. That is a
completeness cost, not a wrong verdict. `--smt-symex-guard`, which asks the
solver about each guard, prunes it: a bare `immer::map<int, int> m;` then
verifies in 4 s, and master reports a false FAILED on it, because the freed
empty node is really deleted there. The unfolded value is the node's `values`
pointer, stored as `nullptr` through placement new into the static buffer and
read back as bytes; the same shape written in C folds away completely.

WI-4 itself is still over its gate: with R64 and `--smt-symex-guard`,
`renaming::level1t l1;` spent more than 20 minutes in symex without unwinding a
loop, and the only diagnostic is that immer's `uninitialized_copy`
(`immer/detail/util.hpp:161`) is treated as an allocating `new`, since its
placement-new address has side effects. That is the next item for WI-4.
### M9 (R67) — 2026-09-28, an array new-expression's braced list

Probing R65's array placement-new residual found that the list is dropped for
an ordinary array new too: `int *p = new int[2]{1, 2}; assert(p[1] == 2);`
passes natively and is FAILED on master. The frontend attaches the list, which
reaches goto-convert decayed to `&list[0]`, and `cpp_new_initializer` uses a
`cpp_new[]` initializer only to find the element constructor it runs in a
loop. A scalar list has none, so the function returned and every element kept
the nondet value of a fresh allocation. `new T[n]()` and `new T[n]{}` were
already value-initialised (#6588). With a replaced `operator new[]` the
elements keep whatever the storage held, so the dropped list was also a missed
bug: `p[1] != 8` after `new int[2]{7, 8}` into a static pool was SUCCESSFUL.

**Fixed** for a scalar element type in `cpp_new_init_list`: every element is
zeroed first, so the tail past the list is value-initialised
([dcl.init.aggr]/5), and each listed element is then stored in order. Full and
partial lists, a count known only at run time, and pointer, `double` and `bool`
elements, a replaced `operator new[]`, side-effecting list elements (each
evaluated once, in order), and `enum`, `const` and `long double` elements
match the native program. A list longer than a run-time count, which throws
`std::bad_array_new_length` natively, was SUCCESSFUL on master and is now
FAILED, through the out-of-bounds store. The passing halves of
`array_new_init_list{,_partial,_runtime,_replaced}{,_fail}` are FAILED on
master; of the failing halves only `_replaced_fail` can bite, since a fresh
allocation's nondet elements never hid a failure.

Not fixed: a string literal into a `char` array (`new char[4]{"ab"}`) and a
list of class elements (`new C[2]{C(1), C(2)}`), both false FAILED on master
and here, as is a nested list (`new int[2][2]{{1, 2}, {3, 4}}`); and the array placement new R65 excluded, which on master either
aborts in `mk_eq` or keeps the buffer's old bytes.
### M9 (R65) — 2026-09-27, placement new at a computed address

WI-4's run through immer printed "placement-new address with side effects is
not modelled; treating as allocating new" at `uninitialized_copy`, whose
address is `std::addressof(*current)`. The placement-new lowering is
comma(<initialize *(T *)place>, (T *)place), naming `place` twice, so any
address clang considers side-effecting (a call, a volatile read) took the
allocating path instead: the object was constructed in fresh memory, the
buffer was left alone, and the address expression was not evaluated. That is
both a false alarm (`p == buf` fails) and a missed bug (`*(int *)buf != 42` is
SUCCESSFUL after placing 42 there).

**Fixed** in `get_placement_new`, which takes the lowering out of `get_expr`.
A side-effecting address is evaluated once, before the initializer
([expr.new]/19), into a local declared inside a statement expression,
`({ void *p = place; <the comma on p>; })`. The first version declared that
local in the enclosing block, and review found three ways it was shared across
evaluations: a constructor's mem-initializer has no enclosing block, so the
local became static; a local class's constructor put it in the outer function;
and a `case` or `goto` label skipped the declaration. A recursive call or a
second thread then overwrote the address between its assignment and its use,
turning master's correct SUCCESSFUL into FAILED. A local of the statement
expression is renamed per frame. The six pairs
`placement_new_{call_address,address_once,class_call_address,no_initializer,recursive_mem_init,recursive_label}{,_fail}`
match the native program and are wrong on master, both halves; the two
recursive pairs are misses on master too, where the object went to fresh
memory. The 43 existing placement-new tests and the C++ suites pass apart from
local pre-existing failures.

Not fixed: an array placement new (`new (slot()) int[2]{1, 2}`) is wrong on
master and here, and the C frontend's `$vector-cmp$` binding pushes its local
into `current_block` the same way the first version did.
### M9 (R66) — 2026-09-27, R59's anchor on an array of byte arrays

The review of R65 found ESBMC dying with SIGBUS on a placement new into
`alignas(16) unsigned char pool[8][32]`. It reduces to plain C,
`int *e = (int *)&pool[0][0]; assert((char *)e == (char *)pool[0]);`, and
`--no-simplify` avoids it; sampling the process shows `equality2t::do_simplify`
recursing through `normalize_addressof_operands` hundreds of frames deep.
R59's `byte_view_anchor` anchors an array whose element is not a byte at its
first element, `(char *)&pool[0]`. When that element is itself a byte array,
the anchor is a byte view of it, so `byte_address_on_root` rewrote the anchor
to anchor + 0, which simplifies back to the anchor. The byte walk R59 was
written for, over one row of a 2-D byte array, crashed the same way.

**Fixed** by leaving an operand that already is the anchor alone. The fix
only declines a rewrite that would reproduce its operand; R59's `char_walk_*`
and `char_view_through_pointer` pairs, and review probes over byte rows,
struct and union members, nondet rows and VLAs, keep master's verdict wherever
master finished. `byte_view_row_anchor{,_fail}`,
`byte_walk_row{,_fail}` and `byte_view_3d_anchor{,_fail}` crash on master and
match the native program here. The C, k-induction and `cbmc` suites pass apart
from a local pre-existing failure.

### M9 (R62, R63) — 2026-09-27, VLA sizes inside types

R61's review found `m` and `c` of `int a[2][3][u][m][c]` named in the SMT
formula with no SSA suffix. `rename_type` renames an array-typed expression's
size and its immediate array subtypes, and nothing else, so a pointer to a
VLA (`int (*p)[n] = a + 1`) and a size three or more levels deep
(`int b[n1][n2][n3][n4]`) keep a free L0 size: a false FAILED on master (R62).

Extending the renaming through pointer levels and to any depth fixed both, and
its review showed it was unsound. A free size over-approximates; a renamed one
takes the value the variable holds where the type is *used*, while C fixes it
where the type is *declared* (C11 6.7.6.2p5). With `n` changed after the
declaration, pointer arithmetic that master answered FAILED correctly became a
false SUCCESSFUL, and a depth-three access that master answered correctly
aborted. Master was already wrong the same way wherever it did rename:
`int (*p)[n] = a; n = 5; assert(p[1][0] != 7)` is SUCCESSFUL on master and
fails natively (R63). R62 therefore waits on R63.

**R63, fixed** in the frontend. `goto_convert`'s `rewrite_vla_decl` copied a
declared array's size into a temporary for the symbol's type alone; every
expression kept the clang type, which names `n`. Clang shares one
`VariableArrayType` between a declarator and every expression it types, so
`snapshot_vla_sizes` binds each size of a block-scope variable, typedef or C++
alias to a local, keyed by the size expression, and `get_vla_size` reads that
local wherever the type is converted. The binding goes into the declaration's
own decl-block, just before its declarator. The first version put it ahead of
the whole statement, and review found three ways that was wrong: `int m = 2 - k,
(*p)[m]` in a loop read the previous iteration's `m`, a false SUCCESSFUL; a
label or `case` on the declaration jumped past it, so a backward `goto` kept
the first size, another false SUCCESSFUL; and `int m = 3, a[m]` read `m` before
it was declared. `vla_size_{same_declaration,label_goto,loop_pointer}{,_fail}`
fail with that placement and pass on master.
`vla_size_fixed_{pointer,typedef,loop,array}{,_fail}` and
`esbmc-cpp/cpp/vla_size_type_alias{,_fail}` get the wrong verdict or abort on
master, both halves of every pair; every disputed case matches the native
program under ASan and UBSan. `github_2220_vla_bound`
(KNOWNBUG) stopped reproducing because its size no longer stays in a type; the
IREP2-adjust defect it pins is still live on a `sizeof(char[strlen(...) + 2])`
operand, so the test moved there instead of becoming CORE. Not covered, and
read at use as before: a VLA parameter's size (`void f(int n, int x[][n])`)
and a C++ condition variable of variably modified type.

**R62, open.** On top of R63, the renaming patch still raises a false alarm on
every dereference through a pointer to a pointer-to-VLA
(`int (**pp)[n] = &p; (*pp)[1][1]`): `dereference_type_compare` compares
pointer types exactly, and the renamed size in the dereferenced type no
longer matches the object's.
### M9 (R61) — 2026-09-27, the stride of a flattened VLA

The H-C1 census (default slicing against `--no-slice`) left
`addressof_multidim_vla_row{,_fail}` aborting under `--no-slice` only. Reduced,
the declaration `int a[2][m][3]` is enough there, and a symbolic write
`a[i][j][k] = 7` aborts under default flags as well, on both solvers:
`assert_arith_2ops_consistency` on a multiplication of mismatched widths.
`flatten_array_type` took the flattened size in the second level's type, cast
the outer size to it, and multiplied every deeper size in uncast. The
frontend keeps a VLA size in its own type and gives a constant level over a
variably-modified element an `int` (`size_t` otherwise), so any shape whose
levels disagree reached the mismatch, not only a VLA in the middle.

The first fix cast each deeper size to the product's type. Code review showed
that the product's type was itself the defect: `int[2][2][m][3]` with
`6 * m == 2^32 + 2` then made `b[1][0][0][0]` alias `b[0][0][0][2]`, and a
`long` size of `2^32 + 1` was truncated to 1. Both were false SUCCESSFUL where
the native program's assertion fails. Master had the same wrap already
wherever the levels agreed at 32 bits: `int a[2][3][m]` with
`3 * m == 2^32 + 2` is a false SUCCESSFUL there, and its passing twin a false
FAILED.

**Fixed** by taking the whole product in `size_t`. The formula changes for any
array with a size narrower than 64 bits; all-constant arrays already use
`size_t` and are unchanged. `vla_middle_dim{,_fail}`, `vla_two_dims_flat{,_fail}`,
`vla_long_size_truncation{,_fail}`, `vla_stride_wrap_middle{,_fail}` and
`vla_middle_dim_decl{,_fail}` (`--no-slice`) abort on master;
`vla_stride_wrap_inner{,_fail}` gets both verdicts wrong there. The C,
k-induction and `cbmc` suites pass, as do all 214 tests with a
multi-dimensional array in their source.

**Residual, not fixed.** A VLA size deep in an array's type can reach the
SMT layer unrenamed, as a free L0 symbol. `int a[2][3][u][m][c]` (all `long`),
read back through a flat pointer, aborts on master and is a false FAILED on
this branch, with `m` and `c` named in the formula without SSA suffixes; a
2-D `(*p)[j]` through `p = a + i` is a false FAILED on master already. A
free size can only add counterexamples, not hide one. Normalising VLA sizes to
`size_t` in the frontend would also retire the width class of this bug at its
source. The census's remaining `--no-slice` aborts are
`irep2_only_union_value_set_fail` (irep2 plan) and `github_562{,_fail}`
(`--fixedbv`, R16), besides the `github_7907` group that R60 (#8015) fixes.
### M9 (R60) — 2026-09-27, the H-C1 census reaches arrays of vectors

The H-C1 census compared default slicing with `--no-slice` over 2,492 CORE
tests in `regression/esbmc`. No verdict flipped. Eight runs aborted under
`--no-slice` only: `irep2_only_union_value_set_fail` (only under
`--clang-c-irep2-adjust-only`, left to the irep2 plan), `github_562{,_fail}`
(`--fixedbv`, excluded by R16), `addressof_multidim_vla_row{,_fail}` (open),
and `github_7907_pun`/`github_7907_simd{,_fail}`. C-Reduce took the last group
to four lines that abort under default flags too:

```c
__attribute__((__vector_size__(16))) int a[1] = {};
int c = nondet_int();
if (c) a[0][0] = c;
assert(a[0][0] == 0);
```

`flatten_array_type` and the index lowering treat only array levels as
dimensions, but `get_flattened_array_subtype` descended into the vector, so
the SMT array's range was an `int` and every store wrote 128 bits. Keeping the
vector as the range exposed the next two defects in turn: a subscript into
`a[i]` went through `decompose_select_chain` as if it were a third dimension
(`mk_eq` width abort), and building a counterexample hit two readers that
still assumed the old range: `get_by_ast` had no vector case (`Unimplemented
type'd expression (7)`), and `get_index_value` read one vector of the array as
a lane (a solver error, then no verdict).

**Fixed** at all four sites. Seven of the eight new `array_of_vector_*` tests
abort on master. `array_of_vector_ops` passes on master and aborted with only
the range fix, so it pins the subscript lowering; `array_of_vector_vla_fail`
fails with the `get_index_value` line reverted. Code review found no change to
the SMT formula of arrays without vectors (`--smt-formula-only` byte-identical
on both solvers).

**Residuals, all aborting on master too.** An array of vectors is now a nested
SMT array, which `--array-flattener` rejects (`Can't create array of arrays`)
and Boolector presumably also rejects. Aborts that persist on the same
constructs: `flatten_to_bitvector` has no vector case (a union holding
`v4i a[2]`), the simplifier drops the lane index pushing a subscript through a
vector `+` with a non-constant operand (`mk_bvadd` width), and an array of
structs holding a vector trips `mk_fresh` on Bitwuzla.

### M9 (R68) — 2026-09-28, the C++ H-C1 census, and a pointer difference's width

H-C1 (default slicing against `--no-slice`) had been measured on
`regression/esbmc` only. Over the C++ suites it found no verdict that flips.
Thirteen tests are SUCCESSFUL by default and exceed 60 s under `--no-slice`
(`assoc_contains`, `assoc_emplace`, `container_cbegin_cend2`, four `map_*`,
`vector_emplace_back`, `github_4758`, `github_4477`, `github_6318_*`,
`distribution_01`, `future_promise`, `github_4377_filesystem`): a cost of not
slicing, not a wrong answer. `map_char_key_ir{,_big_endian,_fail}` abort in
`convert_typecast_to_ints_intmode` under `--ir --no-slice`, left open. And
`heap_cxx03_fail` aborted `mk_eq` under `--no-slice`.

That one reduces to C: `ptrdiff_t n = (a + 1) - a;` with `n` unused.
`sub2t::do_simplify` folds `(base + X) - X` to `base` under an `is_bv_type`
guard, and a pointer difference is bv-typed, so it returned the offset in the
add's own type, 32 bits, for a 64-bit `ptrdiff_t`. Unsliced, the assignment
reached the solver with mismatched widths. It is not a slicing artefact:
`ptrdiff_t n = k; if (c) n = (a + 3) - a;` aborts both solvers at the merge
under default flags, and `n = end - begin` in a branch is ordinary C.

**Fixed** by casting the folded operand to the difference's type; the fold
still applies, and both sides count elements. Review found the same defect in
the two neighbouring rules, `x - (x + y) -> -y` and `x - (x - y) -> y`:
`a - (a + j)` and `p - (p - j)` aborted both solvers under default flags with
no branch at all. They get the same cast, taken before the negation, since an
unsigned offset negated in its own width and then widened reads as
2^32 - j. Constant, negative, `unsigned`, `unsigned char`, `signed char` and
`size_t` offsets match the native program.
`pointer_diff_{branch,unused,neg_add,sub_sub,unsigned}{,_fail}` abort on
master, both halves; `pointer_diff_unused` pins `--no-slice`, the rest default
flags.


### M9 (R74) — 2026-09-29, the lane the distribution forgot, and an `--ir` wall

R60 recorded that the simplifier drops the lane index when it pushes a
subscript through a vector `+` with a non-constant operand. It needs no array:
`v4i b; b[0] = k; ...; v4i c = a + b;` with a constant `a` aborts both solvers
in `mk_bvadd`. The per-lane writes leave `b` a symbol while `a` is a
`constant_vector2t`, and `Addtor` hands the pair to
`distribute_vector_operation`, whose mixed case assumes the other operand is a
scalar to broadcast. It built `add(a[i], b)` with the whole vector. When `b` is
itself a constant vector (`{0, 0, 0, 0}` with a lane overwritten afterwards
still folds to one), the both-constant case runs and the bug stays hidden,
which is why most vector tests pass.

**Fixed** by indexing a vector operand at the lane being built. `+`, `-`, `*`,
`&`, `|`, `^`, shifts and division match the native program; a scalar operand
(`a + k`) still broadcasts. A unit test in `simplify2t.test.cpp` requires every
lane and its operands to have the element type and fails with the fix
reverted; `vector_op_nonconstant_lane{,_fail}` abort on master, both halves,
under Bitwuzla and Z3.

Examined and left open: R68's `map_char_key_ir` under `--ir --no-slice`.
Unsliced, `cin`'s constructor writes the `std::ios` vtable pointer into its
`ios_base` subobject byte by byte, and under `--ir` both byte operations lower
a struct by casting it to an integer, which the integer encoding cannot
express (`convert_typecast_to_ints_intmode`). Fixing it needs either a struct
representation for byte operations under `--ir` or the multiple-inheritance
layout that open PR #5552 reworks.

### M9 (R69) — 2026-09-29, a list of class elements, and the filler nobody read

R67 left a list of class elements dropped. It was worse than that:
`new C[2]{C(1), C(2)}` ran `C(1)` on both elements, because the element loop
takes the first constructor call it finds in the initializer. `p[1].v == 1`
was SUCCESSFUL on master and fails natively. Probing the tail of a partial list
found a second defect, in the frontend and not specific to `new`: the
`InitListExpr` conversion zero-filled every element past the explicit
initialisers and never read clang's array filler. `C c[3]{C(1), 2}` left
`c[2].v` zero instead of calling `C()`, and `S s[2]{S{1, 2}}` ignored `S`'s
default member initializer, so `s[1].a == 0` was SUCCESSFUL. Nested lists and
lists of aggregates were dropped as R67 described.

**Fixed** at both sites. `get_array_filler` converts the filler unless it is
plain zero (an `ImplicitValueInitExpr`, or a trivial default constructor), and
the list conversion puts it in every trailing slot. When the count is not a
constant expression clang sizes the list to its explicit initialisers, so
`cpp_new[]` carries the filler too, in `arguments[3]` across the irep2 round
trip, which drops named subs. `cpp_new_init_list` now stores each listed
element through its own initializer: a constructor temporary is built in
place, with `this` pointed at the element, and any other value is assigned. A
nested list is stored leaf by leaf through a pointer to the leaf type. The
tail, from the end of the list to the count, gets the filler in a loop. The
first version zeroed every element before constructing it, and a class with a
vtable pointer then aborted `symex_assign_typecast`; only the tail is filled
now. Code review found that the filler did not survive migration, so the
run-time tail was zeroed: `unsigned n = 3; new S[n]{S{1, 2}}` with `int a =
5;` in `S` gave a false SUCCESSFUL for `p[2].a == 0`, where master left the
tail nondet. `github_6588_multidim_fail` pinned `new int[2][3]()` as
indeterminate; it is now value-initialised, so `github_6588_multidim` asserts
the zeros and the failing half asserts a real failure. The passing halves of
`array_new_init_list_{class,virtual,aggregate,nested,filler,filler_runtime}`,
`array_init_list_filler` and `github_6588_multidim` are FAILED on master;
`array_new_init_list_{class,virtual}_fail` and `array_init_list_filler_fail`
are SUCCESSFUL there, and `array_new_init_list_filler_runtime_fail` is
SUCCESSFUL with the migration slot reverted.

Not fixed. A string-literal row (`new char[4]{"ab"}`) is converted by the
frontend as a pointer cast to `char`, so it is still a false FAILED. A count
that is genuinely nondet with struct elements is a false FAILED on master for
plain `new S[n]()` and `new C[n]` ("incompatible base type" on the store at a
symbolic index), and still is; with a class filler over such a tail, Bitwuzla
aborts in `execute_array_joining_ite` and Z3 gives master's false FAILED.
Pre-existing, found by review: `new C[2][2]{...}` aborts ("Symbolic type id in
size_typet::size_bits"), `new D[2]{}` for a class with a vtable aborts in
`symex_assign_typecast`, a throw from the second listed constructor does not
destroy the first, and a declaration's filler is unrolled per element, so
`C a[5000]{}` builds 5000 constructor calls.
### M9 (R70) — 2026-09-29, a braced string literal

R69 left `new char[4]{"ab"}` open, as a frontend conversion of the literal to a
pointer cast to `char`. The same conversion runs for any braced literal, in C
too: `char a[4] = {"ab"}` stored the literal's address, truncated, in `a[0]`
and zeroed the rest, so `a[1] == 0` was SUCCESSFUL and `a[1] == 'b'` FAILED.
Clang marks the form with `InitListExpr::isStringLiteralInit` and has already
typed the literal as the whole array (`char[4]`), but the list conversion
treated it as a one-element list and cast the element to `char`. Nested rows
(`char b[2][3] = {{"ab"}, "cd"}`) and struct members were already right,
because there the literal meets an array element type.

**Fixed** by converting such a list as its literal. `char a[] = {"ab"}`,
`char a[2] = {"ab"}` (no terminator), `unsigned char`, a static array and the
C++ `char a[4]{"ab"}` match the native program.
`string_literal_brace_init{,_fail}` in `regression/esbmc` and
`regression/esbmc-cpp/cpp` are wrong on master, both halves.

Not fixed: `new char[4]{"ab"}` now reaches `cpp_new_init_list` as a string
constant, which it does not expand, so the elements stay nondet (a false
FAILED, as on master). The lowering is being rewritten by R69, so the fix
follows it.

---

### M9 (R80) — 2026-10-01, R70's literal behind `new`

R70 left `new char[4]{"ab"}` open. The frontend now hands the literal to
`cpp_new_init_list` as one `string-constant` typed as the whole array
(`char[4]`). It accepted only a list spelled element by element, so it gave
up, the constructor loop found no constructor either, and nothing was stored:
every element stayed nondet, and `assert(p[0] == 'a')` FAILED where the native
program passes ([dcl.init.string]/3). The same held for `wchar_t` and for a
count known only at run time (`new char[n]{"cd"}`). A literal row inside a list (`new char[2][4]{"ab", "xyz"}`) was already right.

**Fixed** by treating a string literal as a list of its characters and the
zeros padding it to its array type, read by index; elements past the literal
are filled as for any other list.

`new_array_string_literal` in `regression/esbmc-cpp/cpp` is FAILED on master
and SUCCESSFUL now. A false SUCCESSFUL cannot be built here, because master's
nondet elements fail every assertion the correct values would fail, so
`new_array_string_literal_fail` uses `--multi-property`: master reports two
failed properties, the fix only the one that is really false. Both change
result against master under Z3.

Left open: R69's nondet count with struct elements is unchanged.

---

### M9 (R72) — 2026-09-29, the base subobject that won the tie

R69's review found `new D[2]{}` and `new D[2]()` aborting in
`symex_assign_typecast` for a class with a vtable. The abort needs only the
value-initialising zero fill, which stores a whole `D` through `*(p + i)` at a
symbolic `i`; plain `new D[2]` and copy assignment through `p[i]` verify.
Dereferencing that lvalue walks the array at a dynamic offset, and
`construct_struct_ref_from_dyn_offs_rec` records the element as a match at
offset zero, then keeps searching the element's members. `dereference_type_compare`
also accepts the `@base` member, of type `B`, as a `D`: the type2tc
`is_subclass_of` it calls is inverted by design (`base_type.cpp` warns not to
change it without auditing its callers). Both candidates carried the guard
`offs == 0`, the later one wrapped the earlier in the result's `if` chain, and
symex received `(struct D)element.@base` as the lvalue, which its prefix
assertion rejects.

**Fixed** in the walk rather than in `is_subclass_of`: when the struct itself
matches without a cast, it is the whole object, and no member of it can be the
same object again, so the members are not searched. A cast match (a derived
element read as its base) still searches them. Reads through the base pointer,
a copy of an element, and member reads after `new D[2]()` match the native
program; `new_value_init_polymorphic{,_fail}` abort on master, both halves.

### M9 (R73) — 2026-09-29, an array new whose element is an array of classes

R69's review found `new C[2][2]{...}` aborting. The list is irrelevant: plain
`new S[2][2]` aborts for any struct, while `new int[2][2]` and C's
`struct S (*p)[2]` verify. C++ keeps a class as a `symbol` type below the top
level of a type, so `S[2]` reaches `do_cpp_new`'s element-size computation with
an unresolved element, and `symex_cpp_new` followed only the outermost level
of the object's type, which dereference then took for a multi-dimensional
array of scalars. Resolving both exposed two more defects on the same shape:
the constructor loop stepped `new_ptr + i` over rows of type `C[2]`, so only
`p[i][0]` was constructed, and `delete[]` destroyed nothing, because the
frontend attached a destructor only when clang's destroyed type was a record,
and for `delete[]` of a `C (*)[2]` it is the row ([expr.delete]/6 destroys the
elements).

**Fixed** at all four sites. The size is taken with the namespace, the object
type is resolved at every level with `base_type`, the constructor and
destructor loops walk a pointer to the class over n * m elements, and the
frontend takes the destroyed type's base element. `const` elements and
three dimensions match the native program. `new_multidim_class{,_fail}` abort
on master, both halves; with the frontend change reverted the passing half is
FAILED on the destructor count.

Not fixed: value-initialising such an array (`new S[2][3]()`) still skips the
zero fill for an array element type, so members no constructor writes stay
nondet, as on master; R69 (#8069) rewrites that lowering. Fixed as R86.

### M9 (R69) — 2026-09-28, R64's residual: elided copies before C++17

R64 left a local `C c = C::make();` under `--std c++14` destroying a surplus
copy. Before C++17 clang marks that copy, and the one in `return C(x);`,
elidable and elides it, and C++17 requires it ([dcl.init]/17.6.1); ESBMC
converted it, so the copy constructor ran and a second object was destroyed.
Apple clang defaults to `gnu++14`. On master `{ C c = C::make(3); }
assert(dtors == 2);` is SUCCESSFUL while the program aborts natively, and its
passing twin is a false FAILED.

**Fixed** by `elided_copy_source`, identity in C and in C++ R64's
`peel_elided_copy` under an `ExprWithCleanups`, applied to a variable's
initializer, a static one's, and a returned value. What remains is the C++17
form, which was already right. A copy that is not elidable, from a named
object or a function returning a reference, still runs; `return local;`
(NRVO) has no materialised temporary and is unchanged. Locals, temporaries,
globals, static locals and a class with a virtual destructor match the native
program in C++11, 14 and 17, and the three `cxx14_elided_copy_*` pairs, pinned
to `--std c++14`, are wrong on master, both halves.

Residuals, all on master before this change: the peel is one level at the
root, so an elidable copy in a ternary operand, a nested functional cast, an
init-list element or a catch-by-value parameter is still converted; NRVO
`return local;` still moves and destroys once more than native; and a
temporary in a `return` statement's full-expression is never destroyed
(`int k() { return C(1).v; }` leaves `dtors == 0`, SUCCESSFUL in C++14 and
C++17, native aborts), which this change now also lets through for
`return C(C(1).v + 1);` in C++14, as master already did in C++17.
### M9 (R85) — 2026-10-02, the thrown copy R69 did not peel

R69 elided the pre-C++17 copy of a variable's initializer and of a returned
value. A throw operand has the same shape: clang wraps `throw C(5);` in an
elidable copy of the temporary, and ESBMC converted it. The copy became the
exception object, and both temporaries were destroyed at the end of the throw's
full-expression, before control reached the handler. With a class that owns
`int *p` and deletes it in `~C`,
`try { throw C(5); } catch (const C &c) { assert(*c.p == 5); }` reported
`dereference failure: invalidated dynamic object` under `--std c++14`; g++ and
clang++ with and without `-fno-elide-constructors`, under ASan, run it cleanly.
`catch (C c)` gave two constructions and three destructions.

**Fixed** by converting the throw operand through `elided_copy_source`, so
C++11 and C++14 get the C++17 lowering. `cxx14_elided_copy_throw{,_fail}`,
pinned to `--std c++14`, are wrong on master under Z3: the passing half reports
the use after free, and the failing half pins its own assertion, which master
never reaches. Bitwuzla was not available in the build used. The 200 regression
tests whose sources use `throw` keep their verdicts.

Not fixed, in every standard mode: a `catch (C c)` parameter is assigned from
the exception object without running the copy constructor, and the exception
object is never destroyed. The two cancel in a `ctors == dtors` count, but a
program that counts constructions sees one fewer than native.

### M9 (R71) — 2026-09-29, a C++ local's renaming, read from the wrong `#`

R69 left `new S[n]()` and `new C[n]` with a nondet `n` as a false FAILED on
master. The VCC was right; the SMT formula was not. Under the tuple-node
flattener (Bitwuzla's default) the assertion read an array valuation nothing
constrained, and `--tuple-sym-flattener` or Z3's native tuples gave SUCCESSFUL.
`symex_cpp_new` built the object's expression with its own array type and
stored a back-migrated copy in the context; references rebuilt from the context
carried a different type, so the smt layer, which caches by expression, created
a second array. The two types differed because the round trip misread the size:
`sym_name_to_symbol` located the renaming suffix with the first `#` and `&` in
the name, and a C++ local's clang USR has a `#` in its base name
(`c:t.cpp@73@F@main#@n`). An L1 `n?1!0` came back as L2, and an L2 `n?1!0&0#1`
came back with `level2_num` 0. C names have no `#`, which is why the C `malloc`
and VLA shapes verified.

**Fixed** in both places: the suffix is searched for after the `?`, and
`symex_cpp_new` takes the object's type from the context, as `symex_mem`
already did. Each patch alone left the reproducers FAILED: the parser fix alone
changes nothing that references the object, and the context type alone names
`n#0`, which made the zero-fill store an illegal dynamic offset. A unit test in
`migrate.test.cpp` pins an L1 and an L2 round trip of a `#`-bearing local and
fails with the parser reverted; `new_array_runtime_count` is FAILED on master
under Bitwuzla. `new_array_runtime_count_fail` cannot bite: an unconstrained read
only adds counterexamples.
### M9 (R75) — 2026-09-29, the vector cases R60 left behind

R60 listed two aborts that persisted on arrays of vectors. Both are sites
that know arrays but not vectors, which the SMT layer encodes the same way.
`flatten_to_bitvector` concatenates an array's elements but aborted on a vector
member of a union read through its bytes (`union { v4i a[2]; char c[32]; }`).
In the tuple-node flattener (Bitwuzla's default), `make_free` gives an array
member its element sort and a vector member none, so `mk_fresh` aborted when an
`ite` over `struct { v4i v; int k; }` elements needed fresh members: an array
of such structs written at a symbolic index. Z3's native tuples verified it.
Past that, `tuple_get_rec` had no vector case, so a violated property aborted
while building the counterexample.

**Fixed** by taking the array arm for a vector at all three sites, through
`array_or_vector_size`/`array_or_vector_subtype`. Byte reads of `int` and
`float` vector lanes, whole-struct copies and conditionals over such elements
match the native program. `vector_union_bytes{,_fail}` and
`vector_struct_array{,_fail}` abort on master, both halves; the failing half
of the second also pins the counterexample path.

Not fixed, and not vector-specific: under `--big-endian`, reading a `float`
lane of a union back as `int` is FAILED on master for a plain `float[4]` too. Fixed as R76.

---

### M9 (R84) — 2026-10-02, the closure that was built twice

R83 left a lambda's by-copy capture unbalanced. `{ M m(1); auto f = [m] {
return m.v; }; }` runs four destructors of `M` on master, two natively. Two
are R83's: the capture is copy-constructed into a temporary that is destroyed
after being copied into the closure. The other is separate: clang binds the
closure, a class prvalue, with `CXXBindTemporaryExpr`, the frontend turns that
into a `temporary_object` holding the closure, and `convert_decl_initializer`
assigned `f` from it and destroyed it. The same happens to a braced aggregate
of the variable's own class: with `struct A { int *p; ~A() { free(p); } };`,
`A a = A{(int *)malloc(4)}; *a.p = 1;` frees `p` before the dereference, a
false FAILED, and frees it again at scope exit. `{ A a = A{1};
assert(dtors == 1); }` aborts natively and is SUCCESSFUL on master. All three
standard modes from C++14 to C++20 behave the same.

**Fixed** in `convert_decl_initializer`: a `temporary_object` without a
constructor whose operand is not a side effect is replaced by that operand, so
the aggregate initialises the variable itself ([dcl.init]/17.6.1). A function
call result keeps its own path (#2306), which a frontend peel of
`CXXBindTemporaryExpr` would have broken (`M c = make(3);` turned FAILED).

`aggregate_prvalue_variable{,_fail}` change verdict against master under Z3,
the default in this build (Bitwuzla could not be fetched). Not fixed: the
capture copy, so the lambda shape stays a false FAILED until R83 lands.

### M9 (R76) — 2026-09-30, big-endian aggregates laid out little-endian

R75's note is wider than floats and than a false FAILED. On a big-endian target
the SMT layer disagreed with itself about where an object's lowest address
sits. `flatten_to_bitvector` put element and member 0 in the low bits;
`byte_extract` and `byte_update` with `big_endian` read address 0 from the most
significant bits. Every path that went from one to the other misplaced bytes:

- `union { short a[4]; short b[4]; } u = {0}; u.a[1] = 5;` stores `5` at
  `u.b[2]`. `assert(u.b[1] != 5)` is **SUCCESSFUL** on master.
- A member shorter than its union was read from the low bits:
  `u.i = 0x01020304; u.s` gave `0x0304`.
- `((unsigned char *)&p)[k]` for a symbolic `k` over `struct { unsigned short
  x, y; }` returned each member's low byte first; a constant `k` did not.

#4108 had compensated at one site: `dereferencet` mirrored the byte offset of
a struct byte access, which holds only when every member is a byte. #4112's
`convert_member` rebuilds a union's array member from big-endian byte reads,
correct once the union's bits are laid out big-endian, and is kept.

**Fixed** by giving the big-endian layout one rule, lowest address in the most
significant bits, at every site that builds or takes apart an object's bits:
the flattener, the struct and array rebuilds, the pointer-tracking walk
`flattened_in_struct`, union construction and member writes, and scalar union
members in `convert_member` and in the counterexample (`get_by_ast`, which
still decoded the low bits and printed `.s=772` beside a violated `s == 258`).
#4108's mirror is removed. Little-endian encodes as before.

`github_571_{1,2,3}` expected the old layout. Their sources choose the
declaration order by `__BYTE_ORDER__`, which `--big-endian` does not change,
so under `--big-endian` they compiled the little-endian bit-field order and
passed only because the layout was little-endian too. They now declare #571's
big-endian layout and check #571's big-endian values; master fails all three.
`big_endian_{union_array_lane,union_short_member,struct_byte_access}{,_fail}`,
`big_endian_union_trace_fail` and `github_571_1_fail` change verdict against
master, under Bitwuzla and Z3; reverting the trace decoder or the
union-initialiser placement alone fails the trace test or
`big_endian_union_short_member`. 476 `--big-endian`, union, vector and endian
tests keep their verdicts otherwise. `regression/cheri-128` is all
`--big-endian` and needs a CHERI build; it was not run. The capability union's
address, read from its low bits, is now `cursor` rather than `pesbt`.

Not fixed here: clang still predefined the host's `__BYTE_ORDER__` under
`--big-endian`, so a program that selects its layout by that macro verified the
little-endian variant. Fixed as R78.

---

### M9 (R78) — 2026-10-01, the byte order the preprocessor sees

R76 recorded that `--big-endian` leaves clang's `__BYTE_ORDER__` at the host's
value. The option sets `config.ansi_c.endianess`, and every later stage reads
that, but the clang invocation is built from the target triple alone. On a
little-endian triple clang predefines `__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__`
and `__LITTLE_ENDIAN__`, so under `--big-endian` an `#if` on either picked the
little-endian code, and ESBMC verified a program other than the one asked for.
`--little-endian` on a big-endian triple has the mirror problem.

**Fixed** by redefining `__BYTE_ORDER__` and the `__LITTLE_ENDIAN__`/
`__BIG_ENDIAN__` pair whenever the option contradicts the target; a matching
option changes nothing. Arch-specific macros (`__AARCH64EB__`, `_BIG_ENDIAN` on
PowerPC) are left alone. `big_endian_byte_order_macros{,_fail}` read a byte
through a pointer, which master already lays out correctly, and choose the
expected value by the macros; both change verdict against master.

Fixing the macros alone breaks `github_571_{1,2,3}` as they stood on master:
they passed because the macro picked the little-endian bit-field order *and*
R76's layout bug laid it out little-endian. R78 therefore needs R76, whose
rewrite of those tests no longer depends on the macro. On top of R76,
every non-CHERI `--big-endian`/`--little-endian` test passes (59, one skipped).

---

### M9 (R77) — 2026-09-30, symex's memory builtins on arrays of wider elements

Found by code review of R76's fix (PR #8084). The symex-level `memcmp`,
`memchr`, and the symbolic-length path of `memcpy`/`memmove` resolve each
operand to one object and a constant offset, then read and write it a byte at
a time with `byte_extract` and `byte_update`. `memcmp_resolve_operand` treats
every fixed-size array as byte-extractable, but `convert_byte_extract` asserts
that its source is not an array. Arrays of single bytes worked only because
`byte_extract2t::do_simplify` rewrites a byte read of such an array into an
element read. Any other element type aborted ESBMC in the default
configuration: `memcmp(b, &words[1], 4)` for `unsigned words[4]`, `memchr` over
the same, and `memcpy(d, &pairs[1], n)` with a symbolic `n` over an array of
structs, in either direction. A constant-length `memcpy` takes another path and
was unaffected.

**Fixed** by indexing an array of multi-byte elements down to the element
holding the byte, with constant indices since the offsets are constant: reads
go through `index2t`, writes through `with2t`. Arrays of byte-wide integers
keep the simplifier's path; one of `_Bool` or of one-byte structs, which the
simplifier does not rewrite, is indexed down too. A struct element is then read
with `byte_extract` on the struct, which is right under `--big-endian` only
with R76's layout: without it a symbolic-length copy out of an array of structs
read the bytes little-endian, a false SUCCESSFUL where master aborted.
`mem_intrinsics_multibyte_array{,_fail}` exercise all six call sites (both
`memcmp` operands); `mem_intrinsics_struct_array_be{,_fail}` pin the struct
and one-byte-struct cases under `--big-endian`. Master aborts on all four, and
each half agrees under Bitwuzla and Z3. The 114 other regression tests that call
these functions keep their verdicts.

### M9 (R83) — 2026-10-02, the temporary an aggregate destroyed twice

R64 left the KNOWNBUG `aggregate_init_temp_double_destroy` open as a separate
path. An aggregate's element initialised from a temporary was destroyed twice.
`remove_temporary_object` gives every temporary a scope-exit destructor;
inside a braced or parenthesised aggregate initialiser the temporary is copied
bitwise into the element and destroyed at the end of the full-expression, and
the aggregate's destructor then destroys the element. C++ makes the temporary
the element ([dcl.init.aggr]/4), so g++ runs one destructor per element.
`{ W a{M(5)}; } assert(ctors == dtors);` is a false FAILED on master, as are
the named form `W a{t}`, a call result `W a{make()}`, an array
`M arr[2] = {M(1), M(2)}`, nested aggregates and C++20's `W a(M(5))`; an
assertion that the temporary is already destroyed inside the scope, which
aborts natively, is a false SUCCESSFUL. With a `shared_ptr` member the surplus
destructor is a second `__release`, so `H a{std::make_shared<int>(1)}; H b = a;`
reported an invalidated dynamic object (the KNOWNBUG `shared_ptr_member_copy`).

**Fixed** in `remove_sideeffects`: when a `temporary_object` is a direct
operand of a struct or constant array, the destructor call on the symbol it
lowers to is removed from the entries pushed while lowering that operand. The
DEAD stays. Temporaries in the element's constructor arguments are still
destroyed at the end of the full-expression. A `#` marker set by the frontend
does not work here: function bodies reach `goto_convert` through irep2, which
drops comment fields.

`aggregate_init_temp_double_destroy`, `aggregate_init_named_double_destroy` and
`shared_ptr_member_copy` flip from KNOWNBUG to CORE.
`aggregate_element_temporary{,_fail}` are wrong on master, both halves; the
failing half runs `--multi-property` and pins one assertion per shape: a
member, an array element and a call result. All five fail with the fix
reverted.
Z3 only: this build could not fetch Bitwuzla. The C++ suites keep their
verdicts against master where they completed within the cap.

Not fixed, and separate paths: a lambda's by-copy capture (`[m]{}`) is
unbalanced the same way, and a temporary bound to an aggregate's reference
member (`R x{M(1)}`, lifetime-extended by [class.temporary]/6) is destroyed at
the end of the full-expression. Both are false FAILED on master and here.

---

### M9 (R86) — 2026-10-02, the zero fill R73 left out

R73 noted that value-initialising an array new whose element type is itself an
array skipped the zero fill. `cpp_new_initializer` called `cpp_new_zero_fill`
only for a non-array element, since the fill dereferenced `lhs + i` at the
element type and symex rejects a dereference that yields an array. So
`new S[2][3]()` for `struct S { int a = 1; int b; int *q; }` ran the
default member initialisers and left `b` and `q` nondet:
`assert(p[1][2].b == 0)` was FAILED, and the native program passes
([dcl.init]/9: such an `S` is zero-initialised before its constructor runs). A
polymorphic element, `new D[2][2]()` with `D : B` and a member no initialiser
writes, read that member back nondet through a virtual call the same way.
`new int[2][3]()` was already right.

**Fixed** by filling n * m leaves through a pointer to the leaf type, as the
constructor loop already does, with `array_leaves` giving the leaf and the
stride. `new_multidim_value_init` is FAILED on master and SUCCESSFUL with the
change, under Bitwuzla and Z3. `new_multidim_value_init_fail`, whose assertion
fails natively, is FAILED on both: master's nondet member covers every value
the fill could store, so no failing half can change verdict here. It pins that
the fill does not overwrite the default member initialiser. The 1275 tests in
`esbmc-cpp/cpp` keep their verdicts; six fail on this host with master's binary
too.

---

### M9 (R81) — 2026-10-01, an array placement new that allocated

R65 left an array placement new open. It is wider than a side-effecting
address: the frontend sent only the scalar form of the reserved
`::operator new(size_t, void *)` to `get_placement_new`, so every
`new (buf) T[n]` became an ordinary `cpp_new[]`. The elements were constructed
in fresh memory and `buf` was never written. With
`alignas(int) unsigned char buf[8];` and `int *p = new (buf) int[2]{1, 2};`,
`p == (int *)buf` is FAILED on master and `((int *)buf)[1] != 2` is
SUCCESSFUL. Both are wrong: natively the first holds and the second aborts.
CWG2382 fixes the array overhead of the reserved placement form at zero, so
the result is the placement address.

**Fixed.** `get_new_storage` records the placement address on the `cpp_new[]`
side effect, beside the replaced `operator new` it already recorded, and
`do_cpp_new` evaluates the address once and assigns it to the result instead
of allocating. The initializer runs as for any array new; without one, the
storage is left as the program wrote it, as for a replaced `operator new`. The
address rides in `arguments[4]` of `sideeffect2t` for the same reason the
other named subs do: without it the round trip through irep2 drops it and the
allocation comes back.

`regression/esbmc-cpp/cpp/array_placement_new` (an `int` list, and a class
array at a call's address with a runtime count, checking the call runs once)
and `array_placement_new_fail` change verdict against master; dropping the
migration slot alone restores master's verdicts on both. The 119 C++ tests
whose sources use `new (` or `new T[` pass, and `esbmc-cpp/cpp` otherwise
keeps master's verdicts (local failures and 60 s timeouts identical on both
binaries). Bitwuzla could not be built in this run's container, so only Z3
was measured.

Not fixed: a non-reserved placement form (`new (pool) T[n]` with a
user-declared `operator new[](size_t, Pool &)`) still allocates, as its scalar
counterpart does.

---

### M9 (R79) — 2026-10-01, the temporary a `return` forgot

R69's entry left open that a temporary in a `return` statement's
full-expression is never destroyed. `int k() { return C(1).v; }` returns 1 and,
natively, runs `~C` once before `k` returns (C++ [class.temporary]/4). On
master the destructor never runs, in C++11, 14, 17 and 20: after `k();`,
`assert(dtors == 0)` is SUCCESSFUL and `assert(dtors == 1)` FAILED.

`convert_return` lowered the return value's side effects and then cut the
destructor stack back to its size before them. That was meant for the return
slot: `return A(n);` materializes a temporary that is the returned object and
must outlive the return (#6075/#6076). Every other temporary of the expression
went with it, as the old comment said.

**Fixed** for a return value that is not a class: the entries now stay on the
stack, so the existing unwind captures the value first and destroys the
temporaries before the locals, and the stack is cut back once the unwind is
emitted. A temporary read through a member, one bound to a reference
parameter, and one read before a local's destructor runs now match the native
program.

Two shapes keep master's behaviour. A class-type value may be the temporary
itself (`return A(n);`) or be copied bitwise from one: `return H{q};` builds
the member `p` as a temporary and assigns it into the aggregate, so
destroying it releases the returned object's `shared_ptr`. An earlier version
that dropped only the return slot's entries turned
`shared_ptr_copy_controls` into a false FAILED for exactly this reason. And a
side effect under `?:`, `&&` or `||`: each branch's code goes on its own path,
but its temporaries are pushed on the one destructor stack, so unwinding them
destroys an object that path never built. `return c ? *P(6).p : 0;` with `c`
false then frees an uninitialised pointer; that case is in the passing test,
which fails with the conditional check removed.

`return_temporary_destroyed{,_fail}` in `regression/esbmc-cpp/cpp`
(`--std c++17`) are wrong on master, both halves, under Z3; both give the same
verdicts under `--std c++11`, `c++14` and `c++20`. Of the 3372 tests under
`regression/esbmc-cpp*`, 111 get a different `--goto-functions-only` output
(most through the operational models' `return` statements), and all 111 keep
their verdict.

Left open: a temporary in a class-type return value that is not part of the
result (`C(4)` in `return C(C(4).v + 1);`) is still never destroyed, and
neither is one created in one branch of a conditional in a `return`. A
declaration's initialiser has the opposite defect on master:
`int x = c ? *P(6).p : 0;` with `c` false destroys the temporary anyway and
reports `invalid pointer freed`. The conditional cases need the branch
lowering to unwind its own temporaries. R69's other residuals (an elidable copy below the
root, NRVO's extra move) are unchanged.

---

### M9 (R82) — 2026-10-02, a pointer to a VLA scaled by a free size

R61 left two shapes open: a VLA size deep in an array's type reaching the
solver unrenamed, and a 2-D `(*p)[j]` through `p = a + i`, a false FAILED on
master. Both have one cause. `rename_type` renamed an expression's array size
and its first subtype's, and only when the size was a bare symbol; it never
looked inside a pointer's subtype. Pointer arithmetic scales by the pointee's
size, so with `int (*p)[m] = a + 1` the offset was `1 * m * 4` with `m` a
free L0 symbol, and the VCC named `m` without an SSA suffix:

```c
int m = 3;
int a[2][m];
a[1][2] = 7;
int (*p)[m] = a + 1;
assert((*p)[2] == 7); /* master: array bounds violated */
```

A pointer difference `p - q` over the same type, a size spelt `m + 1`, and
`int a[2][3][u][m][c]` read through a flat pointer were false FAILED as well.

**Fixed** by renaming every non-constant array size, recursing through array
and pointer subtypes. Renaming pointer subtypes means a symbol and its value
can now carry pointer types whose subtypes differ only in a VLA size;
`fixup_renamed_type` threw on those (`github_2440` aborted), and now casts as
it already did for a symbolic subtype. `vla_pointer_stride{,_fail}` change
verdict against master; the failing half runs `--multi-property` and pins the
bounds check as passing, since master's spurious violation otherwise shadows
the real assertion. The `esbmc` suite and 1,019 `esbmc-cpp/cpp` tests keep
their verdicts against master, as do the 371 tests whose sources declare a
variable-size array or a pointer to an array. Bitwuzla could not be built for
this run; all of it ran on Z3.

Not fixed, and unchanged: a size read after it is reassigned is taken at its
current value, not the one at its declarator (`int (*p)[m] = a; m = 1;
p[1][0]` is a false SUCCESSFUL on master and here). Open PR #8019 binds the
size where the declarator is reached.

---

### M9 (R82) — 2026-10-02, the statement that kept its temporaries

R69's C++14 residual named elidable copies that are still converted. Probing
them natively against ESBMC found a defect under the default C++17 mode first:
`take(C(1));`, where `take` has a by-value class parameter, left the
temporary alive past the statement. The destructor call was there, but at the
end of the block. Any expression statement did the same: `get(C(1));` for a
`const C &` parameter, `k = get(C(1));`, `k += get(C(1));`, a comma operand,
and a `for` increment. In the loop the temporary was built once per iteration
and destroyed once. `assert(live == 1)` after `get(C(1));` was SUCCESSFUL on
master; natively it aborts. A bare `C(1);` and `int k = get(C(1));` were
already right: a discarded `temporary_object` and a declaration's initializer
were the only places that emitted the entries pushed while lowering their
expression ([class.temporary]/4, #6075, #6076).

**Fixed** by doing the same after each expression statement of a block and
after a `for` increment, in `convert_block` and `convert_for` and in the block
and `for` arms of the irep2-native `convert_native_rec`, the default path. It
is not done in `convert_expression` itself: `cpp_new_initializer` converts the
initializer of `new B()` as an internal expression statement, and its
temporary is copied bitwise into the new object, so its entry is dropped on
purpose. The first version unwound there, destroyed that temporary, and broke
eleven `delete` and destructor tests. The three sites share
`destroy_full_expression_temporaries`, which keeps the old rule that entries
with no destructor call (the DEADs of C temporaries) stay at block scope, so C
is unchanged. `expression_statement_temporary{,_fail}` change verdict against
master under Bitwuzla and Z3, and fail with the native arms reverted;
`expression_statement_temporary_legacy` runs under `--no-irep2-native-body`
and fails with the `convert_block` and `convert_for` calls reverted.

Not fixed: a temporary in an `if`, `while` or `for` condition is still
destroyed at block exit (`if (get(C(1))) ...` followed by `assert(live == 0)`
is a false FAILED). Each successor of the condition's branch needs the
destructor, which is a change to `convert_ifthenelse` and the loop lowerings.
Also measured, and wrong in C++17 too, so not elision: `C a[2] = {C(1), C(2)}`
runs four destructors, likely the helper-copy mechanism
`aggregate_init_temp_double_destroy` pins as a KNOWNBUG; `catch (C c)` after
`throw C(1)` runs one constructor and one destructor where the native program
runs two of each. In C++14, `C c = b ? C(1) : C(2);` and `C c = C(C(1));` run
a surplus copy and destructor each, as R69 left them.

---

### M9 (R83) — 2026-10-02, a `delete[]` bound symex could not read

Probing R69's residuals, `new D[2]{}` for a class with a vtable no longer
aborts, but never finishes either. Neither does
`E *p = new E[3]; delete[] p;` for any `E` with a destructor. `delete[]` does
not carry the element count, so `convert_cpp_delete` runs the destructors
while `i < DYNAMIC_SIZE(p) / sizeof(E)` (#6584). Symex lowers a heap object's
`DYNAMIC_SIZE` to `__ESBMC_alloc_size[POINTER_OBJECT(p)]`, an array it writes
at allocation and cannot read back, so the bound is never constant and the
loop unwinds until the timeout. #7464 resolves `DYNAMIC_SIZE` through the value
set, but only for objects with automatic or static storage. #6584's own tests
run under `--incremental-bmc`, which hides it.

**Fixed.** `track_new_pointer` records the renamed size each heap object was
allocated with, and `DYNAMIC_SIZE(p)` resolves to it when the value set names
that one object. A heap object's size is written only there, so the recorded
value is the one `__ESBMC_alloc_size` holds. A pointer the value set does not
pin to a single object keeps the array read.

`delete_array_dtor_bound{,_fail}` in `regression/esbmc-cpp/cpp` give no verdict
on master within 60 s and are SUCCESSFUL and FAILED with the fix, under Z3;
Bitwuzla was not built for this run. `github_6584{,_fail,_dtor}` without
`--incremental-bmc` also hang on master and decide now. `esbmc-cpp/cpp` keeps
master's verdicts otherwise (the same 15 local timeouts and Z3 errors on both
binaries), as do the 382 tests in `regression/esbmc` whose sources allocate on
the heap.

Not fixed: a count known only at run time (`new E[n]` with `n` nondet) leaves
the bound symbolic, as it leaves the construction loop.

---

### M9 (R97) — 2026-10-03, two KNOWNBUG tests that never reached symex

Looking for a live KNOWNBUG that expects `VERIFICATION FAILED`, the smallest
candidate, `fam_false_2`, did not run at all: its `main()` has an implicit
`int`, clang rejects that without `-Wno-error=implicit-int`, and ESBMC printed
`PARSING ERROR`. A KNOWNBUG passes whenever its expected output is missing, so
the test reported `Passed` without reaching symex. `fam_true_4` fails the same
way. Its siblings `fam_false_1`, `_3`, `_4` and `fam_true_2` already carry the
flags.

With the flags, `fam_false_2`'s out-of-bounds write through
`malloc(sizeof(FAM))` is reported as `Access to object out of bounds: heap
object`, as AddressSanitizer reports it natively, so the bug it was waiting on
is gone. `fam_true_4` expected SUCCESSFUL for `FAM deref = *ptr;
deref.arr[2] = 42;`. Copying a structure copies none of its flexible array
elements (C17 6.7.2.1p18), so the write is past the end of `deref`. ESBMC's
FAILED is right and the expectation was wrong; `fam_false_4` already pins
that write at index 3.

**Fixed** by making both tests CORE with the siblings' flags. `fam_false_2`
also pins the property. `fam_true_4` keeps the copy and reads `arr[2]` through
the heap object, which holds three elements. Each bites: allocating one more
`int` in `fam_false_2`, or restoring the write through the copy in
`fam_true_4`, flips its verdict, under Bitwuzla and Z3.

Left open. Six more C/C++ KNOWNBUG tests stop at a parse error under clang 20
(`--parse-tree-only` on every KNOWNBUG test with a C or C++ source):
`k-induction/z_sum_array` and `k-induction-parallel/z_sum_array` (implicit
`int`; with the flags the VLA size check fails on the uninitialised `M`, which
is right, so the program needs rewriting rather than flipping),
`loop-invariants/cpp_priority_queue_size_bug` and `cpp_stack_top_bug` (an
invariant naming the loop variable outside its scope),
`esbmc-unix2/11_scull` and `csmith/csmith04` (header conflicts). A
`PARSING ERROR` line in a KNOWNBUG run deserves the same suspicion as
`accepted under KNOWNBUG`.

---

### M9 (R86) — 2026-10-02, the elided copies in a conditional's branches

R69 left an elidable copy in a ternary operand converted. Before C++17,
`C c = b ? C(1) : C(2);` is an elidable copy of the conditional, which R69
elides, around a conditional whose branches are each an elidable copy of a
bound `C(1)` or `C(2)`. `get_conditional_class_prvalue`, which builds a class
conditional's result in place, converted those copies, so the copy constructor
ran and the branch's source was destroyed too. Under `--std c++14` the program
above ends with two constructions and two destructions where the native one has
one of each: an assertion of the native counts is FAILED on master, and
`assert(dtors == 2)` is SUCCESSFUL while the program aborts natively. C++17 was
already right.

**Fixed** by converting each branch from the copy's source, peeled as R69's
`peel_elided_copy` does under the branch's `CXXBindTemporaryExpr`. A local, a
member read of the conditional, a `return` of it, a nested conditional, a
`const C &` bound to it and an lvalue branch match the native program in C++11,
14 and 17. `cxx14_elided_copy_conditional{,_fail}`, pinned to `--std c++14`,
are wrong on master, both halves, under Z3 (the default when Bitwuzla is not
built).

Residuals, wrong on master too. A conditional passed by value
(`get(b ? C(1) : C(2))`) keeps a surplus copy before C++17, as `get(C(1))` does:
the elidable copy into a parameter is not peeled. A branch that calls a
function returning the class (`b ? make(1) : C(2)`) reports an invalid free in
every mode, C++17 included; before this change C++14 reported a wrong count
instead.

### M9 (R93) — 2026-10-03, the members a throwing constructor left behind

R69 recorded that a throw from the second listed constructor does not destroy
the first. Probing it found the general rule missing: when an exception leaves
a constructor, [except.ctor]/3 destroys each base and member whose
initialization has completed, in reverse order of construction, and ESBMC
destroyed none of them. With `P() : a(1), b(0)` and a `C(0)` that throws,
`~C` never ran for `a`. A program that counts destructors was a false FAILED,
and `assert(dtors == 0)` after the handler, which aborts natively, was
SUCCESSFUL. A throw from the constructor's body, or from a member after a base
with a destructor, went the same way. The same note's array shapes
(`C a[2] = {C(1), C(2)}`, `P p = {C(1), C(2)}`) and a callee's throw past a
local are open PR #8121's; with it they verify, while `new C[2]{C(1), C(2)}`
does not.

**Fixed** in the C++ frontend. A constructor that may throw, of a class with a
base or member whose destructor is non-trivial, keeps a local counter of the
subobjects built so far, set before each initializer and before the body, and
runs both in a try block. Its catch-all handler destroys each subobject the
counter has passed, newest first, and rethrows. `build_destructor_chain` and
the handler take the destructor calls from one place, `subobject_destructors`.
The vptr assignments still follow the base constructor calls, now inside the
try block. A constructor declared `noexcept` is left as it was, and so is
every constructor of a translation unit whose own code, outside the system
headers that hold the operational models, has no `throw`, no `try` and no
`dynamic_cast` to a reference. Such a program is converted exactly as on
master: the handler's catch and rethrow would otherwise send it through
exception lowering, which declines a thread start routine that is also called
directly, and would slow every program that includes `<map>` or `<string>`
(`map_upper_lower_bound_bug` grew from 5688 to 6020 assignments). Each
translation unit that converts the constructor shares one counter symbol, as
`ifstream_get_line_1` requires.

`ctor_subobject_unwind` (members, a body throw over a base and a member, and a
constructor that completes) is FAILED on master and SUCCESSFUL now;
`ctor_subobject_unwind_fail` is SUCCESSFUL on master and FAILED on the
property it pins. `ctor_subobject_unwind_thread`, a concurrent program with
no throw, verifies on master and stays SUCCESSFUL only because of that
gate. All three were checked with Z3.

Left open: a delegating constructor whose body throws does not run the
object's destructor; virtual bases are not destroyed; an array member whose
third element's constructor throws is not destroyed element by element. A
constructor in a translation unit whose own code neither throws nor catches is
left as on master, even when an exception from an operational model or from
another translation unit passes through it.
### M9 (R105) — 2026-10-02, a compound literal initialised before its statement

Probing R65's note that the C frontend's `$vector-cmp$` binding declares its
temporary in `current_block` found the same placement, with its initialiser,
in compound literals. The declaration is pushed into the enclosing block
before the statement that contains the literal, so the literal is initialised
there and not where it is evaluated (C17 6.5.2.5p5). Three shapes go wrong:

- In an unbraced loop body the literal is built once, before the loop.
  `int i = 5, hit = 0; for (i = 0; i < 3; i++) hit += (int[]){i}[0] == 2;
  assert(hit == 0);` is **SUCCESSFUL** on master and fails natively. C17
  6.5.2.5p16's own example, a literal under a `goto` label, never terminates.
- In an unbraced `if` body the initialiser runs whether or not the branch is
  taken, side effects included.
- Before a `case` label the declaration is unreachable and goto-convert drops
  it, so `case 0: return (struct P){5}.x;` returns a nondet value.

**Fixed** by keeping only the declaration in the enclosing block, which is the
literal's lifetime, and lowering the literal to `(cl = init, cl)`, an lvalue
once side effects are removed, so `&(struct s){...}` and array decay are
unchanged. `compound_literal_per_evaluation` (the loop, `if` and `case`
shapes) is FAILED on master and `compound_literal_per_evaluation_fail` is
SUCCESSFUL on master; both match native execution with the fix. This build had
Z3 only, so both were run under Z3. `github_4715_irep2_native_body_decl_nil_loc_01`
pinned the initialiser's empty location; the assignment now carries the
literal's location and the pattern is updated. The 201 other regression tests
whose C source contains a compound literal pass.

Not fixed: a local whose declaration a jump skips keeps the caller frame's L1
name, because a new frame copies its caller's `level1` and only `symex_decl`
assigns a fresh instance. `switch (k) { int y; case 0: ... }` in a recursive
function is a false FAILED on master and here: the inner call overwrites the
outer `y`. A compound literal under a `case` label now has the right value but
shares its object the same way, as does the `$vector-cmp$` temporary.

---

### M9 (R88) — 2026-10-02, the struct write a union would not carry

R49 left one shape of a union loop bound open: a struct-typed update into a
union. `u.a.n = 4` for `union U { struct P a; int b; } u` is

```
u#2 == (u#1 WITH [a := u#1.a WITH [n := 4]])
```

and the union arm of `constant_propagation` accepted an update only if it was a
literal or an immutable value. The inner `with` is neither, so `u#2` was not
propagated, `i < u.a.n` never folded, and `for (i = 0; i < u.a.n; i++)` unwound
forever under default flags. The same write reached through a struct
(`x.u.a.n = 4`) failed the same way, since the struct arm asks the union arm.
Both decide under `--unwind 8`.

**Fixed** by gating each union update with `update_may_propagate`, which the
struct arm already uses, so the nested `with` is accepted on the same terms.
Nothing new folds across members: `member2t::do_simplify` still refuses to step
past a union `with` for a sibling read, so `u.q.n = 4` read back as `u.b`, a
later `u.b = 4` read as `u.q.n`, and two `short` halves read as an `int` still
do not terminate, as on master; only a read of the written member decides.
`union_struct_member_bound{,_fail}` cover the plain and nested shapes and do not
terminate on master, both halves, under Z3.

Not fixed: the sibling reads above, and a nondet bound in any of these shapes,
which is R28's symbolic-bound question.

### M9 (R106) — 2026-10-04, packed structs in an array, and an aligned odd offset

The KNOWNBUG `github_7707-array` was live: `uint64_t *p = (uint64_t *)&arr[1].b;
*p` over `struct __attribute__((packed)) S arr[4]` was SUCCESSFUL, where the
same load from a single `struct S` is FAILED (`github_7707`). #7707 made
`check_alignment` add the object's base for an object that declines alignment,
but only `check_data_obj_access` passes it the object. An array goes to
`bounds_check`, which claims no alignment, and `construct_from_array` walks
into a struct element without one. The only claim left was
`check_pointer_alignment`'s, made before the object is known and on the offset
alone. Offset 24 is a multiple of 8, so it passed.

That pre-check is also wrong the other way. With `b` at offset 1 and the
program assuming `((uintptr_t)p & 7) == 0`, the load is aligned and C11
6.3.2.3p7 is met, but offset 1 failed the claim, for a single packed struct
and for an array of them.

**Fixed** at both sites. `construct_from_array` claims a scalar access into
an array of structs on the whole address when the array's base alignment is
below the access width, so a normal array gets no second claim.
`check_pointer_alignment` now takes the points-to target and skips such an
object, leaving the claim to `check_data_obj_access` or `construct_from_array`.
`github_7707-array` is CORE and FAILED, and is SUCCESSFUL with the array claim
reverted. `github_7707-array-aligned` and `github_7707-offset-aligned` are
FAILED on master. Both are SUCCESSFUL with the fix and pin the `PASSED`
alignment claim, so the first fails with either half reverted and the second
with the pre-check change reverted. All three agree under Z3. `regression/esbmc`,
`cbmc` and `esbmc-cpp/cpp` keep master's verdicts otherwise.

Not fixed: a vector access into a packed object keeps the offset-only claim,
since `check_data_obj_access` checks scalars only.

---

### M9 (R87) — 2026-10-02, the frames an exception passed through

R64's note lists members constructed before a throwing initializer as never
destroyed. Probing that found a wider gap. `convert_throw` runs the
destructors of the throwing function's locals before its `THROW`, but a call
to a callee that may throw was lowered by `remove_exceptions` to a bare
`if (thrown) goto dispatch` after the call. The caller's own locals were
skipped on that edge, in every frame between the throw and its handler. A
program that counts destructors was a false FAILED; one whose destructor frees
a buffer that the handler frees again, a double free natively, verified.

**Fixed** by attaching to each call, at conversion time, the destructor-stack
slice down to the nearest enclosing try (the same slice `convert_throw`
unwinds), and emitting it in `wire_call` on the exceptional edge: `thrown` is
cleared while the destructors run, so their own propagation guards and
noexcept checks do not fire, and set again before the branch. The object a
constructor call builds is left out, since it was never constructed: a
temporary's scope-exit entries are pushed before its constructor runs.
Programs without exceptions are unaffected; the slice is a location comment
until `remove_exceptions` reads it.

`throw_dtor_unwind_callee` checks the order across two frames and that a
throwing temporary is not destroyed; `throw_dtor_unwind_callee_fail` is the
double free. Master is wrong on both halves; with the constructor exclusion
removed, the first fails on its second assertion. The `try_catch`,
`destructors`, `bug_fixes` and `esbmc-cpp/cpp` suites keep their verdicts.

Not fixed, unchanged from R64: members and bases constructed before a
constructor throws are not destroyed ([except.ctor]/3); they are not on the
constructor's destructor stack. Also unchanged, for a throw and a call alike:
an exception a try does not catch skips the locals between that try and the
next enclosing one, or the function's start.

### M9 (R95) — 2026-10-03, the elided copy of a by-value argument

R69's residuals include an elidable copy of a by-value argument. Before C++17,
`take(C::make(3))` for `int take(C)` binds the call's result, copies it into
the parameter elidably, and binds the copy; clang elides the copy. ESBMC
converted it: the copy constructor ran and two objects were destroyed, so
`int r = take(C::make(3)); assert(dtors == 2);` was SUCCESSFUL under
`--std c++14`, and the program aborts natively. C++17 was already right.

**Fixed** by converting each argument of a call, a member call, an overloaded
operator and a constructor call through `elided_copy_source`, which now looks
through the bound temporary in front of the copy. `cxx14_elided_copy_argument`
covers all four sites and is FAILED on master under `--std c++11` and
`c++14`; `cxx14_elided_copy_argument_fail` is SUCCESSFUL on master. Reverting
any one site fails the first, as does dropping the bound-temporary peel. Both
were run under Z3 only. The other tests that pass `--std` before C++17, and
`esbmc-cpp/destructors` and `esbmc-cpp/try_catch`, keep their verdicts.

Not fixed, and not tied to C++ version: an argument temporary is never
destroyed when the call is an expression statement (`take(C(3));`, PR
#8110's case) or the initializer of a direct-initialised variable
(`D d(C(6));`, `D d = C::make(6);` for `D(C)`), so `dtors` stays 0 in C++17 too.

---

### M9 (R88) — 2026-10-02, the atomics that return the new value

A probe battery of 60 deterministic C programs, each run natively and through
ESBMC with every assertion negated in turn, found `__atomic_add_fetch` wrong.
`clang_c_adjust` gives each polymorphic `__atomic`/`__sync` builtin a body
per type. The fetch-then-op names (`__atomic_fetch_add`, `__sync_fetch_and_add`,
...) had one; the op-then-fetch names, all six `__atomic_<op>_fetch` and all six
`__sync_<op>_and_fetch`, fell into two arms that read `// TODO`. Their body
was the atomic begin and a nondet return: the object kept its value, so
`x = 1; __atomic_add_fetch(&x, 1, 5); assert(x == 1);` was SUCCESSFUL, and
`assert(__atomic_add_fetch(&x, 3, 5) == 8)` FAILED. The atomic section they
opened was never closed. Separately, `fetch_op_expr` mapped nand to `bitand`,
so `__atomic_fetch_nand` and `__sync_fetch_and_nand` stored `old & val`;
GCC defines nand as `~(old & val)`.

**Fixed** by building both orders in one helper, `instantiate_read_modify_write`,
which stores `old <op> val` and returns the old value or the stored one, and by
negating nand's result. `atomic_op_fetch{,_fail}` cover all twelve names and
are FAILED and SUCCESSFUL on master; `atomic_fetch_nand{,_fail}` are too.
Reverting the dispatch flips the first pair, and reverting the negation flips
the second. The other 47 regression tests that call these builtins or include
`<stdatomic.h>`/`<atomic>` keep their verdicts (Z3; Bitwuzla was not built).

Not fixed, all wrong on master and outside this change:
`__sync_bool_compare_and_swap`, `__sync_val_compare_and_swap`,
`__sync_lock_test_and_set`, `__sync_lock_release` and the generic
`__atomic_exchange` still have empty bodies, so each leaves the object
unchanged. Fixed as R89. A `__sync_*` call on `unsigned char` or `unsigned short` returns
through a temporary typed from the sized builtin's signed declaration
(`__sync_fetch_and_add_1` returns `char`):
`unsigned char c = 200; int k = __sync_fetch_and_add(&c, 0);` gives `k == -56`.
The same battery found four more programs that pass natively and fail on
master, not yet reduced: `__builtin_rotateleft32(0x80000001u, 1) == 3`,
`__builtin_clrsb(-1) == 31`, a Z3 sort error on `int i = 10; i /= 3.5;`, and a
struct passed by value and read back with `va_arg`.

### M9 (R89) — 2026-10-02, the temporaries of a condition

R82 (PR #8110) left a temporary in an `if`, `while` or `for` condition living
until the enclosing block ends. The condition of a selection or iteration
statement is a full-expression, so its temporaries die before the branch
([class.temporary]/4). On master the lowering pushed their destructors on the
block's destructor stack like a declaration's locals: `if (C(true).ok())
assert(dtors == 1);` was FAILED, and `while (C(n < 2).ok()) ++n;` constructed
three objects and destroyed one, after the loop, so `assert(dtors < 3)` was
SUCCESSFUL. The native program passes the first and fails the second. `for`
and `do`/`while` conditions behaved the same way.

**Fixed** by lowering each statement condition through
`remove_condition_sideeffects`: when the lowering pushed a destructor call, the
condition's value is copied into a temporary, which keeps block scope, and the
entries pushed above it are unwound before the branch. A loop condition does
this on every iteration. Conditions that push no destructor, which includes all
of C, convert as before. `condition_temporary{,_fail}` change verdict against
master under Z3. Reverting the native `for` and `do`/`while` arms fails
`condition_temporary`; reverting the legacy ones fails
`condition_temporary_legacy`, which runs `--no-irep2-native-body`. `if` and `while` share
`generate_conditional_branch` and `convert_ifthenelse` on both paths.

Not fixed: the operands of `&&`, `||` and `?:` in a condition. Destroying each
operand's temporaries before the next operand runs would end their lifetime too
early, and the right operand's temporary is built on only one path, which
R86 (PR #8118) guards for expressions. Those conditions keep block scope, as on
master.

### M9 (R117, renumbered from R105) — 2026-10-04, the comma that copied its result

Probing class prvalues in declarations against the native program,
`T x = (T(1), T(2));` ran three destructors of `T` where native runs two.
A comma's right operand is its result ([expr.comma]/1), and in C++17 that
prvalue initialises `x` itself. `convert_decl_initializer` constructs a class
prvalue in place only when the initializer is the `temporary_object` or the
call itself; a `comma` around it fell to the generic path, which built
`T(2)` in a `tmp$` object, assigned `x` from it and destroyed it at the end
of the declaration. With `struct A { int *p; ~A() { delete p; } }`,
`A a = (++k, A(3)); *a.p` was a false FAILED (invalidated dynamic object),
and `assert(dtors == 1)` right after the declaration, which aborts natively,
was a false SUCCESSFUL. C++14 and C++20 behave the same.

**Fixed** in `discard_comma_operands`: before the initializer is classified,
each left operand of a comma is converted as an expression statement, as the
generic path already did, and the right operand replaces the initializer, so
the existing in-place paths see the `temporary_object` or the call.

`comma_initializer_in_place` is FAILED on master and covers a constructor, a
call returning by value and a nested comma; `comma_initializer_in_place_fail`
is SUCCESSFUL on master. Both pin `--std c++17`: the class has a deleted copy
constructor, which C++14 rejects. Both flip under Z3, the only solver in this
build. The `esbmc-cpp/cpp` suite keeps master's verdicts (the same local
timeouts and Z3 sort errors on both binaries), as do the 41 tests whose
sources initialise a variable from a parenthesised comma.

Not fixed, on master and here: a left operand's temporaries are destroyed at
the comma, not at the end of the full-expression ([class.temporary]/4), so in
`T x = (T(1), U(), T(2));` `U`'s constructor already sees `~T` for `T(1)`.

---
### M9 (R104) — 2026-10-03, `realloc` of a pointer to one of several objects

`symex_realloc` dereferences the old pointer in internal mode, which yields one
item per object the pointer may point to, each with the guard under which it
does. `analyze_old_object` used only the first item and copied it into the new
allocation unconditionally. With `int *p = pick_b ? b : a;` and `a[0] = 1`,
`b[0] = 2`, `realloc(p, 16)` returned a block whose first element was `b[0]`
on both paths: `assert(q[0] == (pick_b ? 2 : 1))` is a false FAILED on master
and `assert(pick_b || q[0] != 1)` a false SUCCESSFUL. C17 7.22.3.5p2 requires
the contents of the object `p` points to; natively the first passes and the
second aborts for `pick_b == 0`.

**Fixed** by copying every pointed-to object, each under its item's guard. The
new allocation keeps the first object's element type; an object of another
element type is skipped, so the new contents stay nondet on that path, which
can only add behaviours. `realloc_pointed_objects{,_fail}` change verdict
against master and pass with the fix, under Z3; Bitwuzla could not be built
in this run's container. The 67 other regression tests that call `realloc`
and finish within 60 s keep their verdicts; the THOROUGH `realloc14`, `15`,
`16` and `20` exceed 400 s under Z3 on both builds here.

Not fixed: `copy_memory_content` copies at most `--max-symbolic-realloc-copy`
(default 128) elements even when the count is a constant, so
`realloc(a, 300 * sizeof(int))` of a 200-element block leaves `q[150]`
nondet, a false FAILED for `assert(q[150] == a_150)`.

### M9 (R96) — 2026-10-03, the elements a throwing array new left behind

R93 (open PR #8139) records that `new C[2]{C(1), C(2)}` does not destroy its
first element when the second constructor throws. Neither does any array new:
when the initialization of an element exits by an exception, [except.ctor]/3
destroys every element whose initialization completed, newest first. ESBMC
destroyed none. For `new C[3]` whose third default constructor throws,
`assert(dtors == 0)` after the handler was SUCCESSFUL, where the native program
aborts; `assert(dtors == 2)` was a false FAILED. A listed element, a filler
after a nondet count, and `new C[2][2]` went the same way.

**Fixed** in goto-convert. When a program's own code, outside the bundled
operational models, has a `throw` or a `try`, the elements of an array new of
a class with a destructor are built inside a try block. A counter is set to
each leaf's index before its initializer runs, and the catch-all handler
destroys the leaves below it, newest first, then rethrows. Other programs are
converted as before, so a concurrent program that never throws is not sent
through exception lowering for the handler's sake, and the handler costs
nothing where no exception can reach it.

`array_new_unwind` (the default constructor, a listed element, the filler
after a nondet count, two dimensions, and an array new that completes) is
FAILED on master and SUCCESSFUL now; `array_new_unwind_fail` is SUCCESSFUL on
master and FAILED on the property it pins. Both agree with the native program
under the default solver and `--z3`.

Left open: the storage is not freed after the elements are destroyed
([expr.new]/26), which only `--memory-leak-check` would see; a throw from an
operational model with no `throw` or `try` in user code is not covered; and
`delete[]` destroys elements in increasing index order where [expr.delete]/6
requires decreasing, so `new C[2]{C(1), C(2)}` then `delete[]` leaving the
last destroyed value 1 is a false FAILED.

### M9 (R115) — 2026-10-04, the rotate builtins

Open PR #8122's entry lists programs that pass natively and fail on master,
among them `__builtin_rotateleft32(0x80000001u, 1) == 3`. clang's eight rotate
builtins, `__builtin_rotateleft{8,16,32,64}` and `__builtin_rotateright*`, had
no model on the native path: the call stayed bodyless (`no body for function
__builtin_rotateleft32`), its result was nondet, and every assertion about it
was FAILED. Only the CBMC `--binary` adapter lowered them, as `rol`/`ror`.

**Fixed** in `run_builtin`, beside the `clz`/`ctz`/`ffs` lowering: the call is
`(x << d) | (x >> ((W - d) & (W - 1)))` with `d = n & (W - 1)`, mirrored for a
right rotation, so a distance of `W` or more wraps and a zero distance gives
`x`. A C++ call takes the same path.

`builtin_rotate` checks constants in all four widths, a distance above the
width, and that a symbolic rotate right undoes a rotate left; it is FAILED on
master and SUCCESSFUL here. `builtin_rotate_fail` runs under
`--multi-property` and pins that the left rotation holds and the right one,
asserted to the left's value, fails; master fails both. Z3 only, the default
in this build.

Not fixed: `__builtin_clrsb(-1) == 31`, `int i = 10; i /= 3.5;` and a struct
read back with `va_arg`, the other programs in #8122's list.
### M9 (R104) — 2026-10-03, the arguments a declaration kept alive

Open PR #8141 recorded that the argument temporary of a direct-initialised
variable is never destroyed: `{ D d(C(6)); assert(live == 0); }` for
`D(C)` is FAILED on master, and passes natively under g++ in every mode. The
temporary was destroyed, but at the end of the block. `convert_decl_initializer`
has three paths. The generic one assigns the lowered initializer and then
destroys the full-expression's temporaries (#6075). The other two, a
constructor run in place on the variable (`D d(C(6))`, `D e{C(1), C(2)}`,
`D h = D(C(7))`) and a by-value call returning into it
(`D m = make(C(4))` for a `D` with a destructor), returned without doing so.
The same holds for a nested call (`E g(get(C(5)))`). The other direction is a
false SUCCESSFUL: with `struct Q { int *q; Q(const P &x) : q(x.p) {} };` and
`~P` deleting `p`, `Q q(P(3)); return *q.q;` is a heap use after free under
ASan and verified on master.

**Fixed** in `convert_decl_initializer`: the destructor-stack level is taken
before any of the three paths, and the drain follows all of them, still
skipped for a reference declaration ([class.temporary]/6).

The fix turned the CORE `typeindex_model` FAILED: `std::type_index
i1(typeid(int));` keeps a pointer to the `type_info`, and the frontend built
that object as a temporary of the full-expression, which now died at the end
of the declaration. The temporary was the defect: `typeid` refers to an object
of static storage duration ([expr.typeid]/1), and on master
`const std::type_info *p = &typeid(int); assert(*p == typeid(int));` already
reported `accessed expired variable pointer`. A `typeid` whose operand is not a
polymorphic glvalue now refers to a static `c:@__ESBMC_typeid@<type name>`
object, one per type name, the identity `typeid` already compares by. A
polymorphic operand's dynamic type is read from the vtable when `typeid` is
evaluated, so each such site gets its own static object, assigned there; left
a temporary, `std::type_index k(typeid(*b));` read a dead object once the
declaration drained it, which code review found.

`decl_argument_temporary` (five shapes, each assertion FAILED on master) and
`decl_argument_temporary_fail` (pins `invalidated dynamic object`) change
verdict against master and back with the `goto_convert.cpp` change reverted.
`typeid_static_storage` (FAILED on master) and `typeid_static_storage_fail`
(pins the assertion; master reports the expired pointer instead) do the same
with the `typeid_object` change reverted. Z3 only: this build
could not fetch Bitwuzla; `--z3` agrees. The `esbmc-cpp/cpp`, `destructors`,
`try_catch`, `bug_fixes`, `cbmc`, `inheritance`, `template` and
`polymorphism_bringup` suites keep master's verdicts apart from these four,
under a 60 s per-test cap, as do the 52 tests matching
`typeid|rtti|type_info|typeindex|bad_cast|dynamic_cast`.

Not fixed: `return D(c);` in `make(C c)` still keeps its copy of `c` past the
return (open PR #8151). A `catch (C c)` parameter is bound by a bitwise copy
instead of `C`'s copy constructor, and the exception object is never
destroyed, so `try { throw C(1); } catch (const C &) {} assert(ctors ==
dtors);` is a false FAILED on master; that needs both changes together.
Pre-existing, found in review: two local classes `S` in different functions
print the same name and so share one `type_info` (`*f() != *g()` is a false
FAILED, as it was when the names were compared); two evaluations of one
polymorphic `typeid` site share its object, so a pointer kept from the first
sees the second's type; and `&typeid(*p) == &typeid(D)` is false.
`std::initializer_list<C> il = {C(1)};` and a reference member of a braced
aggregate still lose their temporaries at the end of the declaration (the
second is open PR #8158).

### M9 (R107) — 2026-10-04, R84's array built by one constructor call

R84 left one shape of a function-local static array hoisted: `static T a[2];`
where `T()` is not `constexpr`. That is dynamic initialization
([basic.start.static]/2), so it runs on the first pass through the declaration
([stmt.dcl]/3), but `has_dynamic_local_init` excluded an array whose
initializer is one `CXXConstructExpr`, because only `static_lifetime_init`
(`clang_cpp_maint::adjust_init`) expanded that call per element.

| Program | Before | After | Native |
|---|---|---|---|
| `static T a[2];` in a function never called, `assert(g == 2)` | **`SUCCESSFUL`** | `FAILED` | aborts |
| `assert(g == 0)`, call twice, `assert(g == 2)`; same for `static T b[2][2]` | `FAILED` | `SUCCESSFUL` | passes |

**Fixed.** The exclusion is gone, so the array gets an `$init_guard` and
`convert_dynamic_static_init` lowers it. With only that change the guarded
path ran the constructor on `a[0]` and nothing else, through a stray
temporary. `construct_array_elements` now finds the constructor call in an
array's `temporary_object` initializer and calls it once per element, in index
order, recursing through nested arrays. A braced list
(`static D a[2] = {D(3), D(4)}`) is not a side effect and keeps
`convert_decl_initializer`.

**Tests.** `static_local_class_array{,_fail}` in `regression/esbmc-cpp/cpp`
change verdict against master under the default solver and `--z3` (Z3 is the
default in this build). With the frontend change reverted both return to
master's verdicts; with only the `goto_convert` change reverted
`static_local_class_array` fails on `p[1]`.

Not fixed: exit-time destructors of function-local statics are still not
modelled (R55).
### M9 (R105) — 2026-10-04, a callee's write the loop invariant did not havoc

R97 left `cpp_stack_top_bug` and `cpp_priority_queue_size_bug` open, and the
branch that continues them (`fix/loop-invariant-cpp-knownbug-scope`) points at
the loop summary in `goto_loops.cpp`. Reading it: when a loop calls a function
that writes through a pointer, `record_callee_pointer_writes` havocs what the
call's pointer arguments point to (#7478, #7502). That covers `*q = ...` with
`q` a parameter, and nothing else. A callee that writes through a global
pointer, or calls through a function pointer, is summarised as writing through
a pointer, but nothing marks the write unresolvable, so the invariant's havoc
misses it. With `int *gp = &x; void inc(void) { *gp = 1; }` called ten times
in a loop, `assert(x == 0)` after the loop was SUCCESSFUL under
`--loop-invariant-check`; it fails natively and with `--unwind 11`.

**Fixed.** The callee summary records each pointer the callee writes through,
including the pointer arguments of a nested call that writes through a
pointer, and marks the write unresolvable unless every one is a parameter the
callee never assigns. A call through a function pointer inside the callee is
marked unresolvable as well. An unresolvable write already makes
`goto_loop_invariantt` check the invariant at its base case only and leave the
loop to the unwinder.

`callee_global_pointer{,_fail}` and `callee_function_pointer{,_fail}` in
`regression/loop-invariants` flip verdict against master, under Z3 (Bitwuzla
was not built for this run). Each pair flips back only when its own half of
the fix is reverted. `loop-invariants`, `k-induction` and
`k-induction-parallel` otherwise keep master's verdicts in this build
(`for_bounded_loop1`, `github_7585_pass`,
`loop_assigns_large_array_no_false_proof` and `k-induction/math` fail on both
binaries here, with Z3 4.8.12).

Not fixed: a callee that hands a nested call the address of its own local is
now declined too, though that write is invisible to the caller. The R97
residual itself is unchanged: the C++ container methods write an array element
through `this`, which already declines (#5230).
### M9 (R101) — 2026-10-03, `delete[]` in the wrong order

With R83 the destructor loop of `delete[]` terminates, so its order became
observable. [expr.delete]/6 destroys the elements in decreasing order of
address, the reverse of the order they were constructed in. ESBMC ran them from
element 0 up. With `E *p = new E[3]` whose destructor logs its index,
`delete[] p` logs 2, 1, 0 natively; ESBMC logged 0, 1, 2, so asserting the
native order was FAILED on master and asserting the reverse SUCCESSFUL. A local
`E a[3]` was already destroyed in the right order.

**Fixed.** `convert_cpp_delete` counts its loop down from the element count to
zero and destroys element `i - 1`. `new E[n][m]` steps through its leaves the
same way, last row first.

`regression/esbmc-cpp/cpp/delete_array_reverse_order{,_fail}` check a 1-D and a
2-D array; the first is FAILED on master and the second SUCCESSFUL, under Z3
both by default and with `--z3` (Bitwuzla was not built for this run). The 277
tests whose sources contain an array `new` or `delete[]`, `unique_ptr` of an
array or `valarray`, together with `esbmc-cpp11/new-delete`,
`esbmc-cpp/destructors` and `esbmc-cpp/try_catch`, pass.
### M9 (R100) — 2026-10-03, R79's class-type return value

R79 left a temporary in a class-type return value undestroyed. With
`C make() { return C(C(4).v + 1); }`, `C c = make();` built two objects and
destroyed none until `c` died; native destroys `C(4)` before `make` returns
([class.temporary]/4). `assert(dtors == 1)` there was FAILED on master and
`assert(dtors == 0)` SUCCESSFUL. `remove_return_value_sideeffects` dropped
every destructor entry pushed while lowering a class-type value: the value
is copied bitwise into the return slot, so the temporary it names must not be
destroyed, and the others went with it.

**Fixed** by dropping only the entries of the value's sources: the symbols it
names and, following the lowered assignments back, the temporaries copied
into them. `return H{C(C(2).v), 3};` lowers to `tmp$3 = { .c=tmp$1, .k=3 }`,
so `tmp$1` is a source and `tmp$2`, the `C(2)`, is destroyed. The remaining
entries are unwound with the locals, as R79 does for a non-class value. A
conditional inside a temporary's initializer (`return C(b ? C(1).v : 6);`)
escapes `has_conditional_sideeffect`, so a class-type value whose lowering
contains a branch drops every entry, as before.

`return_class_temporary_destroyed{,_fail}` in `regression/esbmc-cpp/cpp`
(`--std c++17`) are wrong on master and right with the fix, under Z3;
Bitwuzla was not built for this run. The passing half fails with the branch check removed and with
the walk over assignments removed. Of the 3410 tests under
`regression/esbmc-cpp*`, 139 get a different `--goto-functions-only` output;
only the two new tests change verdict, and four time out within 150 s on both
binaries.

Not fixed: `return H{C(8), 1}.c;` destroys `C(8)` twice, once as the `H`
temporary's member and once as itself. Master already does the same for a
non-class return (`int f() { return H{C(8), 1}.c.v; }`): it is the aggregate
element's double destruction, not this change. The conditional
cases R79 named are unchanged.

A temporary the value read only through a member or an element was counted as
a source: `return H{C(7), C(8).v};` never destroyed `C(8)`. Sources are now the
symbols read as whole objects; `return_class_temporary_member_read{,_fail}`
pin it (PR #8152).
### M9 (R114) — 2026-10-04, the cursor every va_list shared

A probe battery of ten deterministic C programs, run natively and through
ESBMC, found `va_copy` reading the wrong argument. `symex_va_arg` takes the
next argument from the frame's `va_cursor`, whichever va_list it is given;
`va_start` and `va_copy` only recorded that a list was started. So every
va_list in a frame advanced one shared cursor. Native execution and ESBMC
disagree on three shapes, all with `int` arguments `3, 4` (or `5, 6`):
`va_copy(aq, ap)` before the first `va_arg`, then one `va_arg` from each,
gives `3` and `3` natively and `3` and `4` here; `va_start`, `va_arg`,
`va_end`, `va_start`, `va_arg` gives `3` twice natively and `3` then `4` here;
two lists started in one frame give `5` and `5` natively and `5` and `6` here.
An assertion of the native value is a false FAILED, and an assertion of
ESBMC's is a false SUCCESSFUL.

**Fixed** by keeping, beside each started local va_list in `va_started`, the
index it reads next. `va_start` sets it to the frame's `va_index`, `va_copy`
copies it from the source, and `va_arg` reads and advances it. The frame's
`va_cursor` still advances on every `va_arg`, since `symex_printf`'s va_list
recovery treats any movement as consumption. A list with no known cursor (a
`va_list` parameter, or one copied from a parameter) reads the frame's cursor
as before; `github_5873_va_start_present_pass` caught a first version that gave
such a copy the helper frame's cursor. `va_list_own_cursor` (SUCCESSFUL) and
`va_list_own_cursor_fail` (FAILED on all three shapes) are FAILED and
SUCCESSFUL on master. The 60 other regression tests that use `<stdarg.h>` or a
`v*printf` keep their verdicts (Z3; Bitwuzla was not built).

Not fixed: the cursors are symex-time state, not SSA, so a `va_arg` under a
nondet branch advances them on both paths. With `c` nondet,
`if (c) a = va_arg(ap, int); b = va_arg(ap, int);` reads the second argument
into `b` when `c` is 0, as it did on master. Open PR #8174 changes the same
function so a `va_list` passed to a callee reads the caller's arguments.
### M9 (R91) — 2026-10-02, the byte order of `memset` and `memcpy`, and a memset that spans two elements

R76 gave the big-endian layout one rule at every site that builds or takes
apart an object's bits through `byte_extract`, `byte_update` or the flattener.
Symex's constant-length `memset` and `memcpy` do neither for a scalar: they
build the result with shifts and masks in `gen_byte_expression` and
`gen_byte_memcpy`, which put byte `k` of the range at bit `8k`. That is the
little-endian layout. Under `--big-endian`:

- `unsigned x = 0; memset(&x, 0xff, 1);` gave `x == 0xff`, so
  `assert(x == 0xff)` was **SUCCESSFUL** and `assert(x == 0xff000000)` FAILED.
  Arrays and structs reach the same code once per scalar element, so
  `memset(a, 0x11, 3)` over `unsigned short a[2]` set `a[1]`'s low byte.
- `memcpy(&x, &y, 1)` between two `unsigned` copied `y`'s low byte into `x`'s.
- A partial `memset` of a pointer wrote through a `byte_update` built with
  `big_endian` false.

A store through `unsigned char *` and a symbolic-length call, which runs the C
model byte by byte, were already right.

Code review of the first version found a second defect, in the walk above
these functions and on every target. `gen_value_by_byte` gave an array element
or struct member entered at byte `k` up to its whole size, not the size less
`k`, and charged the next element only for what was left after that. With
`unsigned a[2]`, `memset((char *)a + 3, 0x11, 2)` wrote one byte into `a[0]`
and none into `a[1]`, so `assert(a[1] == 0)` was **SUCCESSFUL** in the default
configuration while the native program aborts. Little-endian shifts dropped the
excess bytes off the top; the big-endian shift underflowed and symex never
finished.

**Fixed** by shifting a range of `n` bytes at byte `k` of a `w`-byte scalar by
`w - k - n` bytes on a big-endian target, in both functions, and passing the
target's byte order to the pointer arm's `byte_update`; and by giving an
element or member at most the bytes after the offset, charging the next one
for exactly what was written. `big_endian_memset{,_fail}`,
`big_endian_memcpy{,_fail}` and `memset_offset_span{,_fail}` (default flags)
change verdict against master, each half under Bitwuzla and Z3. Reverting the
memset shift, the memcpy shift, the pointer flag or the span bookkeeping alone
fails the matching tests. The 213 other non-CHERI regression tests that
call `memset`, `memcpy` or `memmove` or set a byte order keep their verdicts
otherwise.
### M9 (R98) — 2026-10-03, a user-placement new that allocated

R81 left open that a non-reserved placement form still allocates. With
`void *operator new(size_t, Pool &)` and `void *operator new[](size_t, Pool &)`
defined by the program, `new (pool) int(7)` and `new (pool) int[3]{1, 2, 3}`
are built in fresh memory and the program's function never runs. A pool that
returns its buffer makes `(unsigned char *)a == pool.buf` FAILED on master; a
pool that forgets to advance, so that `new (pool) int(2)` overwrites
`new (pool) int(1)`, verifies `assert(*a == 1)` as SUCCESSFUL. Natively the
first holds and the second aborts ([expr.new]/16: the placement arguments are
passed to the allocation function after the size).

`get_new_storage` recorded a program's `operator new` only when it took the
size alone (#6494), and a class's static `operator new(size_t, Pool &, int)`
was skipped the same way.

**Fixed.** `get_new_storage` now records any defined allocation function whose
parameter count is one plus the placement argument count, unless clang passes
an alignment, together with the placement arguments. `adjust_new` binds each
to its parameter type, so a reference parameter takes the argument's address,
and `do_cpp_new` evaluates them once and passes them after the byte count. The
arguments ride in `arguments[5]` onwards of `sideeffect2t`; dropping that slot
alone restores master's false FAILED.

`regression/esbmc-cpp/cpp/user_placement_new` (a scalar and an array from a
global pool, and a class `operator new` with a side-effecting `int` argument
evaluated once) and `user_placement_new_fail` change verdict against master.
The `esbmc-cpp/cpp` suite keeps master's verdicts apart from these two (21
local failures, timeouts under a 60 s cap and LLVM 18 differences, identical
on both binaries). Only Z3 was built in this run's container.

Not fixed: the aligned forms (`operator new(size_t, std::align_val_t)`) still
allocate, and an allocation function declared without a body in the
translation unit is still replaced by the built-in allocation.
### M9 (R108) — 2026-10-04, the redundant sign bits `clrsb` counted

Open PRs #8122 and #8166 list `__builtin_clrsb(-1) == 31` among programs that
pass natively and fail on master. GCC's `__builtin_clrsb`, `clrsbl` and
`clrsbll` return the number of bits after the sign bit that equal it, so -1 and
0 give 31 and 1 and -2 give 30. None had a model: the call stayed bodyless
(`no body for function __builtin_clrsb`), its result was nondet, and every
assertion about it was FAILED.

**Fixed** in the `clz`/`ctz`/`ffs` lowering: `bit_scan_builtin` recognises the
three spellings, and `build_bit_scan` smears `x ^ (x >> (W - 1))` down, which
clears every leading copy of the sign bit, and subtracts one from the leading
zero count. A zero xor gives `W - 1`, so the operand needs no special case.
`--clz-zero-check` claims the operand non-zero only for `clz` and `ctz`, since
`clrsb` is defined at 0.

`builtin_clrsb` checks a symbolic operand against a loop reference, constants
at both ends of the range, and the `long` and `long long` widths, under
`--clz-zero-check`; it is FAILED on master and SUCCESSFUL here, and with the
`clz_zero_check` change reverted it fails on the zero claim.
`builtin_clrsb_fail` runs under `--multi-property` and pins that
`clrsb(-2) == 30` holds and `clrsb(-2) == 31` fails; master fails both. Z3
only, the default in this build.

Not fixed: `int i = 10; i /= 3.5;` and a struct read back with `va_arg`, the
rest of #8122's list. `__builtin_elementwise_add_sat` reaches symex bodyless
too, and a call crashes it (SIGSEGV) on an `int` operand as on a vector.
### M9 (R101) — 2026-10-03, the invalid target the memory builtins dropped

R90's entry left open whether INTERNAL mode drops an invalid non-NULL target
the way it drops NULL. It does, in all five symex memory builtins.
`deref_invalid_ptr` returns without a claim in INTERNAL mode, so a pointer
whose value set is `{a, invalid}` resolves to `a` alone, and the fast paths
modelled only `a`:

```c
char *p = (char *)0x1000;
if (nondet_int())
  p = a;
memset(p, 0, 4); /* master: VERIFICATION SUCCESSFUL */
```

`p[0]` in the same program fails with "invalid pointer", and so does
`memset` when `p` can only be `0x1000`: nothing resolves and the call falls
back to `__memset_impl`. `memcmp`, `memchr`, a constant-length `memcpy` and a
symbolic-length one behave the same. A freed heap object is not affected,
because `valid_check` claims it whatever the mode. A NULL-or-object pointer
fails only through the separate NULL claims (and R90's for `memcmp`), which is
why an uninitialised pointer did not show this.

`memchr` had a second symptom on the same paths: it assigns its result per
resolved target, so on the dropped one the result was unconstrained, and
`memchr(p, 3, 0) == NULL` was a false FAILED.

**Fixed** by claiming, for each operand whose value set holds an unknown or
invalid entry, `n == 0 || !INVALID_POINTER(p)`, the claim a READ dereference
makes, gated on `n` as the C models' loops read nothing for `n == 0`.
`memchr` assigns NULL under the path guard before the per-target results.
`mem_intrinsics_invalid_pointer_fail` pins all five claims and is SUCCESSFUL
on master; `mem_intrinsics_invalid_pointer` is FAILED on master through the
`memchr` result, and fails again if the `n == 0` exemption is dropped. Both
agree under Z3, the only solver this run built. The 243 other regression
tests whose sources call these functions keep their verdicts.
### M9 (R102) — 2026-10-03, the declaration a jump skipped

PR #8128 noted that a local whose declaration a jump skips keeps the caller
frame's L1 name. A new frame copies its caller's `level1`, and only
`symex_decl` gave a local its own instance. In
`void f(int k) { switch (k) { int y; case 0: case 1: y = k; ... } }`, every
call jumps past `int y;`, and clang's `DECL` is removed as unreachable, so `y`
was never renamed: every activation read and wrote the level1-global `y`, and
`f(1)` called from `f(0)` overwrote the caller's. `assert(y == k)` after the
inner call was FAILED, and `assert(y == 1)` SUCCESSFUL, the opposite of the
native program. With a `goto` over `int y;` in the inner call alone, `y` named
the caller's instance instead, with the same result. A local's lifetime starts on entry to its block
(C11 6.2.4p6), not at its declaration.

**Fixed.** `symex_function_call_code` gives each local of the callee a fresh
L1 instance when it pushes the frame: the parameters and `DECL`s
(`get_local_identifiers`), and the targets of `DEAD`, which survive when the
`DECL` does not. `symex_decl` keeps that instance on the frame's first
declaration of the local and takes a new one only when the frame has declared
it already, as on a loop's next iteration, so existing L1 names do not move
(`github_666-id` pins one through `--no-slice-id`). A skipped local's address
taken and returned is now reported as an expired variable at the dereference;
master gave SUCCESSFUL.

`switch_skipped_decl_recursion` is FAILED on master and
`switch_skipped_decl_recursion_fail` SUCCESSFUL; both take the native verdict
with the fix, under the default solver and `--z3` (Z3 only in this build;
master was built with #8143's clang 18 guard). `regression/esbmc`,
`esbmc-cpp/cpp`, `esbmc-cpp11`, `k-induction`, `cbmc` and `esbmc-unix`, under
`ESBMC_REGRESS_TIMEOUT_MAX=30`, fail the same tests on both binaries (33, 21
and 14 local timeouts and environment failures).
### M9 (R103) — 2026-10-03, the temporary a reference member kept alive

R83 left open a temporary bound to an aggregate's reference member. With
`struct R { const M &m; };`, `{ R x{M(1)}; assert(dtors == 0); }` holds
natively and is a false FAILED on master: `convert_decl_initializer` emits
the destructor of every temporary in a non-reference declaration's
initializer right after the assignment, so `~M` ran before the assertion. A
temporary bound to a reference member of a braced aggregate lives as long as
the aggregate ([class.temporary]/6), so `assert(dtors == 1)` there aborts
natively and was SUCCESSFUL on master. When `M` owns heap memory, a read
through `x.m` after the declaration is a false use-after-free. Nested
aggregates and arrays of aggregates behave the same.

**Fixed** in `keep_reference_member_temporaries`: after lowering, a temporary
whose address is an operand of the declared struct or array, at any depth,
keeps its destructor and DEAD on the stack below the full-expression's other
temporaries, so they run at scope exit after the variable's own. C++20's
parenthesised `R y(M(1))` does not extend the temporary
([class.temporary]/6) but lowers to the same GOTO, so the frontend's
`CXXParenListInitExpr` case casts a reference member's address, which keeps
it out of the match.

`reference_member_temporary{,_fail}` in `regression/esbmc-cpp/cpp` are wrong
on master, both halves; the failing half runs `--multi-property` and pins the
braced and the parenthesised assertion. Reverting either half of the fix
flips a test: without the goto_convert change both behave as on master,
without the cast the parenthesised assertions flip. Z3 only: this build
could not fetch Bitwuzla.
### M9 (R107) — 2026-10-04, the pointee too wide to havoc

`havoc_pointees` havocs what a loop writes through a pointer, but skipped a
pointee wider than `kMaxHavocPointeeBits` (1024) or with no static width, and
`convert_loop_with_invariant` went on to the inductive step regardless. The
skipped object kept its pre-loop value after the loop. With `struct big { int
a[64]; } b; struct big *p = &b;`, a loop of ten `p->a[0] = 5` under a
counter-only invariant is followed by `assert(b.a[0] == 0)`, which aborts
natively and was SUCCESSFUL on master; `assert(b.a[0] == 5)` was FAILED. The
same program at `int a[16]` is havoc'd and reports UNKNOWN, as it should. A
pointer to a VLA (`int (*p)[n] = &a; (*p)[0] = 5;`) has no static width and
was skipped the same way, with the same two wrong verdicts.

**Fixed**: `havoc_pointee_type` decides whether a pointee is in reach, and a
loop with a pointee out of reach is left to the unwinder after its base case,
as an unresolvable pointer already was. `wide_pointee_write{,_fail}` and
`vla_pointee_write{,_fail}` are wrong on master, all four, and right with the
fix, under Z3, the default in this
build (Bitwuzla could not be fetched).

`quantified_array_invariant{,_fail}` passed only because of the skip: their
1024-element `poly` was never havoc'd, and its pre-loop contents were nondet
anyway. Havocing it takes 294 s under Z3, so the tests now use 64 elements,
which the havoc covers, and keep their verdicts in a few seconds.

Not fixed: a cheap havoc for a wide pointee (#7502). `github_7585_pass` times
out in this Z3-only build on master too.
### M9 (R97) — 2026-10-03, the byte behind a void pointer

Master did not compile against LLVM 18, the minimum `CMakeLists.txt` and
`scripts/build.sh` declare: `get_atomic_expr` and `atomic_has_value_operand`
name `AtomicExpr::AO__atomic_test_and_set` and `AO__atomic_clear`, which clang
added in version 20. Guarding them by `CLANG_VERSION_MAJOR` let it build, and
then `regression/esbmc/github_7642{,_fail}` and their C++ twins crashed with
SIGSEGV in `convert_native_rec`. Before clang 20 the two builtins are calls,
with the pointer converted to `volatile void *`, and `clang_c_adjust` generates
their body from that type: it dereferenced a `void *` and stored
`gen_zero(void)`, a nil expression. Clang 20 and later keep the operand's
type, so there the same crash needs a `void *` variable as the operand, which
GCC's signature (`bool __atomic_test_and_set (void *ptr, int memorder)`)
allows.

**Fixed**: when the pointee is `void`, the generated body reads and writes the
pointer as `unsigned char *`, the byte both builtins act on. The two
enumerators are compiled only for clang 20 and later.

`atomic_flag_void_pointer` and `atomic_flag_void_pointer_fail` pass a `void *`;
both crash with the fix reverted and match the native gcc program with it,
under Z3 (Bitwuzla was not available in this build). On LLVM 18 the four
`github_7642` tests crash without the fix and pass with it. The new pair was
run against LLVM 18 only; with clang 20 the operand reaches the same body
through the `AtomicExpr` path with its `void *` type.
### M9 (R92) — 2026-10-02, the copy inside the elided copy

R69's residuals include an elidable copy below the root of an initializer. In
`C c = C(C(1));` under `--std c++14` clang wraps the inner `C(1)` in an
elidable copy, binds the result, casts it to `C`, and copies that again, also
elidably; it elides both. `elided_copy_source` peeled only the outer copy, so
ESBMC ran the copy constructor once and destroyed two objects.
`{ C c = C(C(1)); } assert(dtors == 2);` was SUCCESSFUL, and the program aborts
natively; `return C(C(x));` and three levels behaved the same.

**Fixed** by peeling repeatedly: from a copy's source, `peel_initializer_wrapper`
looks through the bound temporary, parentheses and the functional cast, and a
further elidable copy is peeled too. What is converted is the innermost copy's
source, the form `C c = C(1);` already had. A copy from a named object is not
elidable and still runs. `cxx14_elided_copy_nested{,_fail}`, pinned to
`--std c++14`, are wrong on master, both halves, under Z3, and each fails with
the fix reverted; they were not run under Bitwuzla. The other 281 tests ctest
runs with `--std` before C++17 pass, and `esbmc-cpp/cpp` keeps its verdicts.

Still open from R69's list: an elidable copy of an init-list element or a
by-value argument, a catch-by-value parameter, and NRVO `return local;`.
### M9 (R89) — 2026-10-02, the atomic builtins with empty bodies

PR #8122's entry lists five builtins with empty bodies.
`clang_c_adjust` instantiates each polymorphic `__sync`/`__atomic` builtin per
type, and the arms for `__sync_bool_compare_and_swap`,
`__sync_val_compare_and_swap`, `__sync_lock_test_and_set`,
`__sync_lock_release` and the generic `__atomic_exchange` read `// TODO`. Their
body was the atomic begin alone. The object kept its value and the result was
nondet, so `x = 0; __sync_bool_compare_and_swap(&x, 0, 5); assert(x == 0);`
was SUCCESSFUL, and asserting what GCC and clang compute was FAILED. The atomic
section was never closed, which hid interleavings: two threads that call
`__sync_lock_release` and then increment a shared counter without a lock
verified `n == 2`. The declaration also gave the bool variant the object's type
and the val variant `bool`.

**Fixed** with GCC's semantics, each inside the atomic section and closing it:
the compare-and-swap pair stores the new value when `*ptr` equals the old one
and returns the comparison or the previous value; `__sync_lock_test_and_set`
shares `__atomic_exchange_n`'s arm; `__sync_lock_release` stores 0; and
`__atomic_exchange` reads `*ptr` before storing `*val`, then writes the old
value to `*ret`, which may alias either. The return types are swapped back.
`sync_swap_builtins{,_fail}` are FAILED and SUCCESSFUL on master. Reverting any
one of the five bodies or the return-type swap flips the first, and reverting
any one of the bodies flips the second. `sync_lock_release_race_fail` is SUCCESSFUL on master and
with the release body reverted. The 45 other regression tests that call these
builtins or include `<stdatomic.h>`/`<atomic>` keep their verdicts (Z3;
Bitwuzla was not built).

Not fixed, and noted by #8122: a `__sync_*` call on `unsigned char` returns
through a `signed char` temporary, so `__sync_val_compare_and_swap(&c, 200, 7)
== 200` is still FAILED for `unsigned char c = 200`.
### M9 (R102, renumbered from R83) — 2026-10-02, a list element built twice

R83 (#8113) balanced the destructors of a declaration's braced list by
dropping the destructor of each element's temporary. The temporary itself
remained: a class element reached `convert_decl_initializer` as a
`temporary_object` side effect, `remove_sideeffects` gave it a `tmp$` symbol,
constructed it there and copied the literal into the object. The element is
the result object ([dcl.init.aggr]/4, [dcl.init]/17.6.1) and the temporary
never exists, so a constructor that records `this` saw the wrong address:
`assert(built == &a.m)` after `W a{1, M(5)}` was FAILED, as were the same
checks for a copy (`W b{3, t}`), an array element and a nested list.

**Fixed** by walking the literal and constructing each class element in the
object itself: a constructor call is retargeted at the element, and a call
returning by value takes the element as its lhs. That is what
`convert_decl_initializer` already did for a whole-object initialiser, so the
two arms move into `construct_in_place` and both sites share it. Other
operands keep `remove_sideeffects`, one at a time and in order.
`aggregate_init_member_in_place` is FAILED on master; its `_fail` twin,
`aggregate_init_named_double_destroy_fail` and `shared_ptr_member_copy_fail`
pin the constructor and destructor counts and `use_count()` alongside R83's
tests. A list assigned to an existing object (`a = W{M(5)};`) and one in a
mem-initializer (`V() : w{M(5)} {}`) still go through R83's path; both
balance their destructors.

### M9 (R99) — 2026-10-03, R62's residual: a pointer to a pointer-to-VLA

R62 recorded that renaming VLA sizes inside pointer types still left a false
alarm on every dereference through a pointer to a pointer-to-VLA. With R63 and
R82 on master it reproduces as recorded:

```c
int m = nondet_int();
__ESBMC_assume(m >= 2 && m <= 4);
int a[3][m];
a[1][1] = 7;
int (*p)[m] = a;
int (**pp)[m] = &p;
assert((*pp)[1][1] == 7); /* master: incompatible base type */
```

R63 binds each declarator's size to its own local, so `p` has the type
`int (*)[m$1]` while `*pp` wants `int (*)[m$2]`. `dereference_type_compare`
compared the two exactly and rejected the object, so every read through `*pp`
failed with "Object accessed with incompatible base type", an invalid
pointer, an alignment violation and the assertion itself. The two types are
compatible: an array of non-constant size is compatible with any array of the
same element type (C11 6.7.6.2p6), and a mismatch at run time is undefined.

**Fixed** in `dereference_type_compare`: two pointer types that are equal
except where one side's array size is not constant are accepted, and the
object is cast to the wanted type. Constant sizes must still match, so
`int (**)[3]` read through `int (*)[4]` is rejected as before. To keep the
function at the complexity gate's threshold, its struct-prefix loop moved to
`is_struct_prefix`. `vla_pointer_to_pointer{,_fail}` fail on master, both
halves, under the default solver and Z3; the failing half runs
`--multi-property` and pins exactly one failed property. Tests whose sources
declare a variable-size array or a pointer to an array, in `esbmc`, `cbmc`,
`k-induction` and `esbmc-cpp/cpp`, keep master's verdicts. Bitwuzla was not
built for this run.

Not checked: two such sizes that differ at run time are undefined behaviour
(6.7.6.2p6), and the read now takes the wanted type's size without flagging
it, as the struct-prefix cast already does for its types. This closes R62:
its renaming half was fixed by R82 (#8109).
### M9 (R92) — 2026-10-02, the copy inside the elided copy

R69's residuals include an elidable copy below the root of an initializer. In
`C c = C(C(1));` under `--std c++14` clang wraps the inner `C(1)` in an
elidable copy, binds the result, casts it to `C`, and copies that again, also
elidably; it elides both. `elided_copy_source` peeled only the outer copy, so
ESBMC ran the copy constructor once and destroyed two objects.
`{ C c = C(C(1)); } assert(dtors == 2);` was SUCCESSFUL, and the program aborts
natively; `return C(C(x));` and three levels behaved the same.

**Fixed** by peeling repeatedly: from a copy's source, `peel_initializer_wrapper`
looks through the bound temporary, parentheses and the functional cast, and a
further elidable copy is peeled too. What is converted is the innermost copy's
source, the form `C c = C(1);` already had. A copy from a named object is not
elidable and still runs. `cxx14_elided_copy_nested{,_fail}`, pinned to
`--std c++14`, are wrong on master, both halves, under Z3; they were not run
under Bitwuzla. The 296 tests pinned to a standard before C++17 keep their
verdicts otherwise.

Still open from R69's list: an elidable copy of an init-list element or a
by-value argument, a catch-by-value parameter, and NRVO `return local;`.
### M9 (R90) — 2026-10-02, the NULL operand memcmp never checked

The symex `memcmp` resolves each operand with `memcmp_resolve_operand`, which
dereferences in INTERNAL mode. That mode returns a NULL target silently and
leaves the check to the caller. `memset`, `memcpy`, `memmove` and `memchr`
claim the pointer non-NULL after resolving; `memcmp` did not. An operand whose
value set is `{a, NULL}` resolved to `a` alone, the comparison read `a`, and

```c
char *p = a;
if (nondet_int())
  p = 0;
return memcmp(p, b, 4); /* master: VERIFICATION SUCCESSFUL */
```

verified, where the native program segfaults on the NULL path. A call whose
operand is NULL on every path resolves to nothing, falls back to
`__memcmp_impl`, and was already caught.

**Fixed** by claiming each operand non-NULL unless `n` is zero. The exemption
follows `__memcmp_impl`, whose loop reads nothing for `n == 0`, and
`memchr`'s fast path; C2y (N3322) makes a NULL operand with zero length well
defined. `memcmp_null_operand_fail` changes verdict against master;
`memcmp_null_operand` passes a NULL operand only when `n` is zero and fails if
the exemption is dropped, so it pins the boundary rather than a master
verdict. Both agree under Z3, the only solver this run could build: Bitwuzla's
CaDiCaL download was refused by the network policy. The 37 other regression
tests whose sources call `memcmp` keep their verdicts; `github_1009_success`
needs eight minutes and runs `--no-pointer-check`, under which the new claims
are not generated.

Not examined: INTERNAL mode drops an invalid non-NULL target the same way, and
whether one reaches these builtins without a check is open.

---

### M9 (R86) — 2026-10-02, the temporary of the arm that did not run

R79's entry (PR #8108) noted that a declaration's initialiser destroys a
temporary from a conditional arm that never ran: `int x = c ? *P(6).p : 0;`
with `c` false calls `~P` on an object no constructor touched. Lowering
`c ? a : b` turns each arm's temporaries into a declaration inside that arm's
branch, but their destructors go on the destructor stack, which is unwound
at the end of the full-expression or the block outside the branch. Natively
a temporary is destroyed only if its arm was evaluated ([expr.cond]/1,
[class.temporary]/4). The right operand of `&&` and `||` is lowered through
the same arm, so `bool b = c && P(5).v == 5;` had the same defect. With a
destructor that counts, `assert(dtors == 1)` after `c ? P(1).v : 0` with a
nondet `c` is SUCCESSFUL on master; with one that deletes a member pointer,
master reports `invalid pointer freed` on a program that frees nothing.

**Fixed** by saving the condition in a fresh `bool` before either arm runs and
wrapping each destructor an arm pushed in `if (flag)` or `if (!flag)`. The
flag is needed because an arm can change what the condition reads
(`d ? (d = false, P(4).v) : 0`); its `DEAD` is placed below the arm's entries
so it outlives them. Nested conditionals nest the guards. The two sites that
destroy a full-expression's temporaries early test for a destructor entry;
they now accept a guarded one too, so the guarded destructors still run right
after the declaration rather than at block exit. Nothing changes when no arm
pushes a destructor, so C programs are untouched.

`conditional_arm_temporary` covers one arm, both arms, an arm that writes the
condition, and `&&`, with a nondet `c`; it matches the native program
(`g++ -fsanitize=address,undefined`) for `c` true and false and is FAILED on
master. `conditional_arm_temporary_fail` asserts the count the false arm does
not produce and is SUCCESSFUL on master. Reading the live condition instead of
the flag makes the first FAILED again. Both were run under Z3 only: Bitwuzla
could not be fetched for this build. Of the 5,698 tests under
`regression/esbmc` and `regression/esbmc-cpp`, `--goto-functions-only` differs
from master on nine besides the new pair, all C++ through `&&` over library
temporaries (`map_find_end_neq`, `github_7797_flat_*`, ...); each keeps its
verdict.

Left open: R79's other notes (a temporary in a class-type return value, a
temporary in one arm of a conditional in a `return`) are unchanged here.
### M9 (R99) — 2026-10-03, the list R102 left in two places

R102 constructed a declaration's braced list in place and left two shapes that
still destroyed a class element twice: a list in a mem-initializer
(`V() : w{M(5)} {}`) and a class temporary built from a list
(`a = W{M(5)};`, `f(W{M(6)})`). After `{ V v; }` or the assignment,
`assert(live == 1)` was FAILED, where the native program (`g++ -std=c++17`)
passes, and `assert(live == 0)` was SUCCESSFUL, where it aborts.

Both reached `remove_sideeffects`, which removes an expression's operands
first. A mem-initializer is an `assign` side effect with a `#member_init` lhs,
and a temporary is a `temporary_object` with the list as its operand; by the
time either was lowered, each element was already a `tmp$` with its own
destructor. **Fixed** by lowering both before their operands: the
mem-initializer goes to `convert_assign`, which hands a `#member_init` rhs to
R102's `remove_initializer_sideeffects` with the member as the object, and
`remove_temporary_object` does the same for its list with the temporary as
the object. Arrays and nested lists come through the same walk.

`braced_list_member_init` (a struct member, an array member and a nested
list) and `braced_list_temporary` (two assignments and a by-reference
argument) are FAILED on master; `braced_list_member_init_fail` and
`braced_list_temporary_fail` are SUCCESSFUL there. Each pair changes verdict
when its half of the change is reverted, under Z3 (the default solver of this
build). All four pin `--std c++17`: before C++17 the element may be copied from
the temporary, and with the `_fail` tests' implicit copy constructor the count
is then 0 natively too.

Not fixed: in C++14, `const W &r = W{M(8)};` still destroys the copied-from
`M(8)` at block exit rather than at the end of the declaration, so
`assert(live == 1)` there is FAILED. That is R69's nested elidable copy.

R64's note that mem-initializer temporaries die at the end of the constructor
no longer reproduces on master: since #8110, `P() : a(get(C(1))) {}` destroys
`C(1)` before the next initializer, for a member, a base and a default member
initializer.
### M9 (R94) — 2026-10-03, the temporaries of a switch condition

R89 destroys the temporaries of an `if`, `while`, `for` or `do`/`while`
condition before the branch, but not those of a `switch`, whose condition is a
full-expression too ([class.temporary]/4). Both lowerings of `switch` took the
value through `remove_sideeffects`, which left the destructor on the block's
stack: `switch (T(1).v) { case 1: k = dtors; }` stored 0, and a case that
returned ran `~T` only on the way out. `assert(k == 0)` was SUCCESSFUL and
`assert(k == 1)` FAILED; natively the first aborts and the second holds.

**Fixed** by lowering the switch value through `remove_condition_sideeffects`
on the native and legacy paths. A value that pushes no destructor, which
includes all of C, converts as before. `switch_condition_temporary{,_fail}`
change verdict against master and against R89 alone, under Bitwuzla and Z3;
reverting the native arm fails them, and reverting the legacy one fails
`switch_condition_temporary_legacy` (`--no-irep2-native-body`).

Not fixed: R89's carve-out for `&&`, `||` and `?:` operands applies to a switch
value too.

---

### M9 (R110) — 2026-10-04, the signed temporary behind an unsigned `__sync`

R88 left a `__sync_*` call on `unsigned char` or `unsigned short` returning
through a temporary typed from the sized builtin's signed declaration. Clang's
Sema rewrites `__sync_fetch_and_add(&c, 1)` to call `__sync_fetch_and_add_1`,
declared `char (volatile char *, char, ...)`, and gives the `CallExpr` the type
`unsigned char`. The converter typed every call with `getCallReturnType`, which
reads the callee's declaration, so the side effect was `char` while the
instantiated builtin returned `unsigned char`. With `c = 200`,
`int k = __sync_fetch_and_add(&c, 1);` gave `k == -56`: `assert(k < 128)` was
SUCCESSFUL and `assert(k == 200)` FAILED; natively the first aborts and the
second holds. `__sync_add_and_fetch` on `unsigned short` did the same.

The `CallExpr` arm now takes `getType()` for a builtin with custom type
checking, the set whose call type Sema computes rather than declares.
`getCallReturnType` stays for everything else, where it keeps a reference
return.

`regression/esbmc/sync_unsigned_result` (fetch-then-add on `unsigned char`,
add-then-fetch on `unsigned short`) is FAILED on master and SUCCESSFUL here;
`sync_unsigned_result_fail` (`assert(k < 128)`) is SUCCESSFUL on master and
FAILED here. The 272 other regression tests whose sources call a `__sync`,
`__atomic`, `__c11_atomic` or `__builtin_` name or include `<stdatomic.h>` or
`<atomic>` keep their verdicts (Z3; Bitwuzla was not built).

---

### M9 (R114) — 2026-10-04, the libm builtins that returned anything

PR #8170 (R109) lists `__builtin_copysign` and `__builtin_fmax` as returning a
nondet value. A battery of 134 deterministic C programs, each run natively and
through ESBMC with its assertion negated, found `__builtin_copysign` again, and
a follow-up probe of 30 `__builtin_` math calls found the whole family: every
`__builtin_` spelling of a `<math.h>` function that `clang_c_adjust` does not
lower by name (`fabs`, `isnan`, `nan`, ...) reached symex as a call with no
body. `__builtin_floor`, `__builtin_sqrt`, `__builtin_fmod`,
`__builtin_nearbyint`, `__builtin_fma` and the others returned a nondet value,
so an assertion on the result FAILED, and `__builtin_frexp` and `__builtin_modf`
never wrote their pointer argument: `int e = 0; __builtin_frexp(8.0, &e);
assert(e == 0);` was SUCCESSFUL, while the native program aborts with `e == 4`.

**Fixed** in `rewrite_builtin_ref`, which already maps `__builtin_memcpy` and
nine other string and memory builtins to their plain name. A `__builtin_` name
is now rewritten too when clang lists its plain name as a library builtin from
`math.h` and the name is not one `clang_c_adjust` lowers itself; the plain name
has an operational model under `src/c2goto/library/libm`. The C library goto
binaries are byte-identical with and without the change, since no model calls
such a builtin.

`builtin_libm_call` (copysign, fmax and frexp) is FAILED on master and
`builtin_libm_call_fail` (frexp's exponent) is SUCCESSFUL on master; each
changes verdict when the change is reverted, under Z3 (Bitwuzla was not built).
`floats`, `cstd` and the 422 other live tests whose sources include
`<math.h>` or call a `__builtin_` keep master's verdicts under a 60 s cap.

Not fixed: `__builtin_bitreverse{8,16,32,64}` still return a nondet value; they
have no plain-named model to rewrite to. `__builtin_pow` now behaves as `pow`,
whose model does not finish within 120 s for `pow(a, 3)` with `a` volatile.
### M9 (R109) — 2026-10-04, the integer abs builtins

Probing clang's builtins against native runs, `__builtin_abs(-3) == 3`,
`__builtin_labs(-3l) == 3` and `__builtin_llabs(-3ll) == 3` were FAILED on
master. `is_abs_builtin_name` decides which calls both adjust passes lower to
the `abs` node; it listed `abs`, `labs`, `imaxabs`, `llabs` and every spelling
of `fabs`, but not the `__builtin_` forms of the integer ones. Those calls
stayed bodyless and returned a nondet value.

**Fixed** by adding the three names to `is_abs_builtin_name`, so they take the
same lowering as `abs`. clang has no `__builtin_imaxabs`. `builtin_abs` checks
constants in each width and a symbolic argument, and is FAILED on master and
SUCCESSFUL here. `builtin_abs_fail` runs under `--multi-property` and pins that
the `__builtin_abs` assertion holds and a wrong `__builtin_labs` one fails;
master fails both. Z3 only, the default in this build.

Not fixed, each with a nondet result on master: `__builtin_bitreverse{8,16,32,64}`,
`__builtin_copysign` and `__builtin_fmax`. Also open: `abs(INT_MIN)` under
`--overflow-check` is SUCCESSFUL, although C11 7.22.6.1p2 leaves it undefined;
the `abs` node gets no overflow claim.

---

### M9 (R113) — 2026-10-04, the bytes a NaN forgot

A probe battery of 20 deterministic C programs, run natively and through ESBMC
with every assertion negated in turn, found a `memcpy` type pun wrong.
`uint64_t u = 0x4000000000000000; double d; memcpy(&d, &u, sizeof d);
assert(d == 2.0);` is FAILED on master, and so is the `float`/`uint32_t`
version. With `d` initialised to `1.0` first, it verifies.

`gen_byte_memcpy` returned nothing for operands of different types, so
`intrinsic_memcpy` fell back to `__memcpy_impl`, which writes `d` a byte at a
time. Each step is a `byte_update` of the previous value, which reads that
value's bits. Floating-point theory has one NaN, so the bits of a NaN are
unconstrained: once an intermediate value is a NaN (the nondet initial value
can be one, and stays one while its exponent bytes are untouched), the bytes
already copied can come back as anything. The order of the writes decides it:
writing byte 7 first verifies, last fails.

**Fixed** in `gen_byte_memcpy`: a copy that covers both objects from offset 0
is a bitcast of the source, so no intermediate value is built.
`memcpy_int_to_float` is FAILED on master; `memcpy_int_to_float_fail` checks
`d == 2.0` and then `d < 2.0`, and on master the first assertion fails, so its
pinned property is not reached. Both change verdict when the fix is reverted
(Z3; Bitwuzla was not built). The 421 regression tests named after memcpy,
memmove, floats, unions, bitcasts or bytes keep their master verdicts.

Not fixed: a byte loop the program writes itself (`((char *)&d)[i] =
((char *)&u)[i]` for each byte) still builds intermediate values and is still
FAILED, and a partial copy into a floating-point object takes the same loop.
The same battery found assertions that hold natively reported violated after
`qsort`, `bsearch`, `snprintf`, `sprintf`, `sscanf`, `cbrt`, `ilogb` and
`longjmp`, not yet reduced or checked against existing notes.

---

### M9 (R111) — 2026-10-04, the integer division of two doubles

R88 listed a Z3 sort error on `int i = 10; i /= 3.5;`. C11 6.5.16.2p3 runs
`E1 op= E2` in the type of `E1 op (E2)`, here `double`, and the C frontend
records that computation type and casts E2 to it. `remove_assignment` then
chose between `/` and `ieee_div` from the side effect's own type, which is
E1's `int`, so it built an integer division over two doubles. The same choice
made `+=`, `-=` and `*=` plain `add2t`, `sub2t` and `mul2t` on doubles. Z3's
C++ operators turn those into `fp.add`, `fp.sub` and `fp.mul` with
round-to-nearest, so they gave a value, but not under the program's rounding
mode: with `fesetround(FE_UPWARD)`, `long long x = 1LL << 53; x += 1.0;`
leaves `2^53` on master and `2^53 + 2` natively. `x = x + 1.0` was already
right.

The operation is now floating-point when E1 or E2 is.

`regression/esbmc/compound_assign_float_rhs` (`d /= 2.5` over a bounded
nondet `int`, and the upward-rounded `+=`) stops at the sort error on master
and is SUCCESSFUL here; `compound_assign_float_rhs_fail`
(`assert(x == (1LL << 53))`) is SUCCESSFUL on master and FAILED here, under
the default solver and `--z3`. The 173 regression tests whose sources use a
compound assignment and a floating type or literal, and the `floats` and
`floats-regression` suites, keep their verdicts against master (Z3; Bitwuzla
was not built).

---

### M9 (R121) — 2026-10-09, the buffer `sprintf` never wrote

R113's probe battery listed `sprintf` and `snprintf` among calls after which
an assertion that holds natively was reported violated. Neither call wrote its
destination: `do_printf` lowers it to a `printf` side effect, and
`symex_printf` only works out the return value. The buffer kept whatever it
held before, so `char b[8] = "abcdefg"; sprintf(b, "x"); assert(b[1] == 'b');`
was SUCCESSFUL, and `char b[4]; sprintf(b, "%s", "hello");` raised no bounds
violation. Probing the return value found a second fault: `printf_formattert`
printed a constant `%c` argument as its decimal value, so
`snprintf(c, 3, "%c%u", 'q', 123u)` returned 6 rather than 4.

**Fixed** for an output the formatter knows exactly: a constant format whose
arguments are integer constants or string literals. `symex_sprintf_store`
writes each character and the NUL through a dereference of the destination,
so the write is bounds-checked. For `snprintf` the write at index `i` is
guarded by `i < n`, and the character becomes a NUL when `i + 1 < n` fails
(C11 7.21.6.5p2). The guard also joins the state guard during each write, so
`snprintf(NULL, 0, ...)` raises no NULL dereference. `%c` now emits its
character, padded to the field width. The formatter ignores the `-`, `+`, ` `
and `#` flags and prints a placeholder for `%p`, so it now marks an output
that used one of them, or an unknown conversion, as inexact and nothing is
stored.

`sprintf_stores_output` checks a `sprintf`, a truncating `snprintf` with its
return value, and a `%-2d` that must not be stored as `" 7"`. It is FAILED on
master. `sprintf_stores_output_fail` pins the bounds violation of the
overflowing `sprintf` and is SUCCESSFUL on master. Reverting the store, the
`%c` change, the flag check or the `snprintf` limit each flips
`sprintf_stores_output`. The default solver is Z3 in this build (Bitwuzla was
not built), and `--z3` gives the same verdicts. The other 389 live regression
tests whose sources mention `printf` keep their master verdicts under a 60 s
cap.

Not fixed: an output that is not fully constant (a nondet integer, a `%s` of
an array, a float) still leaves the destination unchanged, as do `vsprintf`
and `vsnprintf`. The `+`, ` ` and `#` flags still give a wrong return value,
for example `printf("%+d", 5)` returns 1.
### M9 (R120) — 2026-10-09, the sort and search functions

R113's entry left open that assertions holding natively failed after `qsort`
and `bsearch`. Neither had a body: `stdlib.h` declared them and nothing defined
them, so symex skipped the call. `qsort` left the array unsorted and `bsearch`
returned a nondet pointer, so sorting `{3, 1, 4, 2}` and asserting
`a[0] == 1` was FAILED, as was any assertion on `bsearch`'s result.

**Fixed** in `stdlib.c`. `qsort` is an insertion sort; C11 7.22.5.2 leaves the
algorithm and the order of equal elements unspecified. It swaps whole elements
through a `memcpy` to a temporary, so a `double` never holds a mix of two
elements' bytes (R113). `bsearch` is a binary search. Its remaining count
becomes symbolic once the comparisons are, so the loop is bounded by a second,
concrete count that halves each step; the remaining count never exceeds it.

The model then called the comparator, and `github_1087` passes
`int compare(Player, Player)` cast to `void *`. Symex aborted on the pointer
argument for a struct parameter (`type mismatch`), as it already did for a
direct call through such a pointer on master. C11 6.3.2.3p8 makes the call
undefined, so `argument_value` (split out of `argument_assignments`) now claims
`function called through an incompatible type` and passes a nondet value.

`qsort_bsearch` sorts constants, three nondet `int`s, `double`s and structs
and searches for present and absent keys; it is FAILED on master.
`qsort_bsearch_fail` runs `--multi-property` and pins that a `bsearch`
assertion holds and `a[0] == 3` after the sort fails; master passes the second
and fails the first. `qsort_compar_incompatible` is SUCCESSFUL on master and
aborts with the model but without the symex change; it pins the new claim.
All three agree under the default solver and `--z3` (Z3; Bitwuzla was not
built). The 19 other tests whose sources call `qsort` or `bsearch` keep their
verdicts; `github_1009_success` times out at 15 minutes on both binaries. Under
`ESBMC_REGRESS_TIMEOUT_MAX=20`, `esbmc` (all 2757) and 1469 of the 1606 `cbmc`
and `esbmc-cpp/cpp` tests fail the same tests on both binaries. A Python call
whose argument does not fit still aborts, as `github_7359_mixed_arity` pins;
the Python suite was not run, as this build left that frontend out.

Not fixed: the `snprintf`, `sprintf`, `sscanf` and `longjmp` rows of R113's
list.
### M9 (R112) — 2026-10-04, a `va_list` read in the function it was passed to

R88's battery listed a struct read back with `va_arg` as failing. Reduced,
the struct is not the problem. Each `va_arg` resolves `<fn>::va_arg<N>`
using the current frame's name and cursor. That is correct only inside the
function that called `va_start`. A `va_list` passed to a helper, the
`vprintf` pattern (C11 7.16p3), was read against the helper's frame. A
non-variadic helper has no variadic arguments, so each read gave 0:
`take(ap)` reading `int, int` from `3, 4` returned 0. A variadic helper read
its own arguments. With `int mid(int n, va_list outer, ...)` called as
`mid(0, ap, 9)` from `g(1, 3)`, `va_arg(outer, int)` gave 9 where native
execution gives 3, so `assert(g(1, 3) == 9)` was SUCCESSFUL.

`va_list_frame` now finds the frame that declared the `va_list`. It matches
the `va_list`'s level-1 record against each frame's locals. When the operand
is a pointer, as a `va_list` parameter on x86-64 is, the records come from
the value set, the same walk `va_list_mark_started` already did; that walk
is now `va_list_pointee_records`, shared by both. `symex_va_arg` reads that
frame's arguments, advances that frame's cursor and renames with its
level 1. A shared cursor matches x86-64, where `va_list` is an array and the
callee's reads advance the caller's position.

Tests: `regression/esbmc/va_arg_callee_va_list` reads a struct and an `int`
in a non-variadic helper and an `int` in a variadic one (FAILED on master).
`va_arg_callee_va_list_fail` is the `mid` program above (SUCCESSFUL on
master). Both change verdict when the fix is reverted, with Z3 as well.

Not fixed: a `va_copy` into a local of the callee resolves to the callee's
frame, so reads through the copy still give 0. When the value set gives
records in more than one frame, the first frame found on the stack is used.
### M9 (R116) — 2026-10-09, the abs that never overflowed

R109's entry left open that `abs(INT_MIN)` under `--overflow-check` is
SUCCESSFUL, although C11 7.22.6.1p2 leaves it undefined. Both adjust passes
lower `abs`, `labs`, `llabs` and their `__builtin_` forms to an `abs2t` node,
and `goto_checkt::check_rec` sends `neg`, `add`, `sub`, `mul`, `div` and `mod`
to `overflow_check`, but not `abs`. The node never got a claim, so
`int x; __ESBMC_assume(x <= -2147483647); return abs(x);` verified.

**Fixed**: `abs` now reaches `overflow_check`, whose claim for it is the one
for negating its operand, `overflow_neg`. The claim is built in a new helper,
`overflow_expr`, to keep `overflow_check` under the complexity threshold. A
floating-point `abs` is unaffected, since `overflow_check` only claims signed
integer types.

`abs_overflow_check_fail` is SUCCESSFUL on master and FAILED here on
`arithmetic overflow on abs`. `abs_overflow_check` bounds the arguments of
`abs`, `labs` and `__builtin_abs` away from their minimum and pins under
`--multi-property` that each gets a claim that holds: master reports 7
properties, this change 10. Both change verdict when the fix is reverted (Z3;
Bitwuzla was not built). The 295 other live C and C++ regression tests that
run with `--overflow-check` or call an `abs` keep their master verdicts under
a 60 s cap.
### M9 (R116) — 2026-10-09, the bit-reverse builtins

R109's, R113's and R114's entries left `__builtin_bitreverse{8,16,32,64}`
returning a nondet value. Like the rotate builtins before R115, they had no
model on the native path: the call stayed bodyless, so
`__builtin_bitreverse16(0x1234) == 0x2c48`, which holds natively, was FAILED.
Only the CBMC `--binary` adapter lowered them.

**Fixed** in `run_builtin`, beside the rotate lowering: the call is the
shift-and-mask reversal `acc = ((acc & m) << k) | ((acc >> k) & m)` for
`k = 1, 2, 4, ...` below the width, where `m` holds the low `k` bits of every
`2k`-bit block. A C++ call takes the same path.

`builtin_bitreverse` checks constants in all four widths, that reversing twice
gives a symbolic `x` back, and that the top bit of the reversal is `x`'s low
bit; it is FAILED on master and SUCCESSFUL here. `builtin_bitreverse_fail`
runs under `--multi-property` and pins that the correct `__builtin_bitreverse16`
assertion holds and a byte-swapped one fails; master fails both. Both change
verdict when the fix is reverted, under the default solver and `--z3` (Z3;
Bitwuzla was not built). The 37 other regression tests that call a rotate,
bit-scan, popcount, parity or byte-swap builtin keep their master verdicts.

Not fixed: `abs(INT_MIN)` under `--overflow-check` is still SUCCESSFUL, and
R113's list (`qsort`, `bsearch`, `snprintf`, `sprintf`, `sscanf`, `cbrt`,
`ilogb`, `longjmp`) is still not reduced.
### M9 (R118) — 2026-10-09, the exponent with no model

R113's battery listed `ilogb` among the calls that broke assertions holding
natively. `ilogb`, `logb` and their `float` and `long double` forms had no
operational model under `src/c2goto/library/libm`, so each call returned a
nondet value: `assert(ilogb(8.0) == 3)` was FAILED on master.

**Fixed** by a model in `libm/logb.c`. C11 7.12.6.5 and 7.12.6.11 define both
as the unbiased exponent of `x`, which is `frexp`'s exponent minus one.
`ilogb` returns `FP_ILOGB0` for zero, `FP_ILOGBNAN` for a NaN and `INT_MAX`
for an infinity; `logb` returns `-HUGE_VAL` for zero and `+inf` for an
infinity. The model matches glibc natively on zeros, subnormals, normals,
infinities and NaN in all three widths.

`ilogb_logb` checks constants in `float` and `double`, the special values and
a symbolic `x` in `[1, 2)`; it is FAILED on master. `ilogb_logb_fail` runs
under `--multi-property` and pins that `ilogb(8.0) == 3` holds and
`logb(0.75) == 0.0` fails; master fails both. Both change verdict without the
model, under the default solver and `--z3`.

Not fixed: `frexpl(1024.0L, &e)` does not give `e == 11` on master, so
`ilogbl` and `logbl` are still wrong on x86-64. `cbrt` still has no model.
### M9 (R119) — 2026-10-09, the cube root

R113's probe battery listed `cbrt` among the calls whose results disagreed with
native runs. `cbrt` and `cbrtf` had no operational model, so a call reached
symex without a body and returned a nondet value: `assert(cbrt(27.0) == 3.0);`
was FAILED on master. `__builtin_cbrt`, which R114 rewrites to `cbrt`, was the
same.

**Fixed** by adding musl's `cbrt.c` and `cbrtf.c` under
`src/c2goto/library/libm/musl`. Its error is below 0.667 ulp, and natively it
returns `i` for `cbrt(i * i * i)` with `-100 <= i <= 100`; glibc's `cbrt` is
one ulp off for 88 of those, which C11 5.2.4.2.2p6 allows: the accuracy
of `<math.h>` results is implementation-defined.

`cbrt_model` checks exact cubes, a subnormal, `-0.0`, an infinity, a NaN,
`cbrtf` and `__builtin_cbrt`; it is FAILED on master. `cbrt_model_fail` runs
under `--multi-property` and pins that `cbrt(2.0)` lies in `(1.2599, 1.26)`
and is not `1.25`; master fails both. Each changes verdict when the two model
files are removed, under the default solver and `--z3`. A symbolic cube over
`[-100, 100]` did not finish within 600 s, so the tests use constants.

Not fixed: `cbrtl` still returns a nondet value.

### M9 (R124) — 2026-10-10, the `scanf` that never failed

R113's battery listed `sscanf` among the calls that broke assertions holding
natively. Reduced, the stored values are not the problem: they are nondet,
which over-approximates. The return value is. `symex_input` assigned it the
number of conversions in the format, so every call matched every conversion.
C11 7.21.6.2p16 returns `EOF` if input fails before the first conversion and
otherwise the number of items assigned, which a matching failure leaves
lower. `int r = sscanf("abc", "%d", &x); assert(r == 1);` fails natively and
was SUCCESSFUL, and so was any `if (scanf("%d", &x) != 1)` error branch. The
count also included `%n`, which assigns but is not counted, so
`sscanf(s, "%d%n", &x, &n)` could return 2.

**Fixed** in `symex_input`: the return value is a nondet count assumed to lie
in `[EOF, items]`, where `items` excludes `%n`, and item `k` is assigned under
the guard `count > k`, so the targets after a failed conversion keep their
values. A `%n` target is still havocked unconditionally. The format parser is
now `scanf_conversions`, which also counts a `%[` scanset.

`scanf_return_count_fail` is the program above, SUCCESSFUL on master.
`scanf_return_count` reads `"%d %d%n"` from a nondet three-character string
and checks the count's range and that unassigned targets keep their values;
master fails the range check. Both change verdict when the fix is reverted,
under the default solver and `--z3`.

Not fixed: when the source string and format are constants, the result is
still nondet rather than the parsed value.
### M9 (R123) — 2026-10-10, the copy of a `va_list` passed down

R112's entry left open that a `va_copy` into a local of the callee resolves
to the callee's frame. `va_list_frame` looks for the frame whose locals hold
the `va_list`; for the copy that is the callee, whose variadic arguments are
not the ones the copy holds. A non-variadic helper read 0 through the copy,
and a variadic one read its own arguments: with
`int mid(int n, va_list outer, ...)` doing `va_copy(cp, outer)` and
`va_arg(cp, int)`, `mid(0, ap, 9)` called from `g(1, 3)` gave 9, where
native execution gives 3, so `assert(g(1, 3) == 9)` was SUCCESSFUL. The copy
also had no cursor of its own when its source was a parameter, so it shared
the frame's: after `va_copy(cp, ap); va_arg(ap, int);` the copy read the
second argument, not the first.

**Fixed**: `va_list_copy` records in `va_copied_from` the local `va_list` the
source resolves to (following an earlier copy), and `va_list_frame` looks for
that record's frame. A source with no cursor of its own gives the copy its
frame's cursor at the time of the copy. A `va_start` on the destination
drops the record.

`regression/esbmc/va_copy_callee_va_list` reads two `int`s through a copy in
a non-variadic helper, and reads the parameter before the copy (FAILED on
master). `va_copy_callee_va_list_fail` is the `mid` program above
(SUCCESSFUL on master). Without the recorded source both keep their master
verdicts; without the cursor the first fails on its second assertion. The 66
other regression tests that use `<stdarg.h>` or a `printf`-family call keep
their master verdicts (Z3; Bitwuzla was not built).

Not fixed: reading a copy still advances the declaring frame's cursor, which a
`va_list` parameter reads from, so reading the copy and then the parameter
skips an argument. When the value set gives records in more than one frame,
the first frame found on the stack is still used.
### M9 (R122) — 2026-10-09, the long double exponent

R118's entry left `frexpl(1024.0L, &e)` not giving `e == 11` on x86-64, so
`ilogbl` and `logbl` were wrong. The `FREXP` and `LDEXP` macros in
`libm/frexp.c` take the mantissa width as `LDBL_MANT_DIG - 1`. On x86-64 that
is 63, the x87 layout, but `build_float_type` encodes every 128-bit
`long double` as IEEE binary128, with 112 fraction bits and the exponent at
bit 112. The models masked bits 63 to 77 as the exponent. Every
`frexpl`, `ldexpl`, `scalbnl` and `scalblnl` result was wrong, and so was
anything that read them: `assert(ldexpl(1.0L, 3) == 8.0L)` was FAILED and
`assert(ldexpl(1.0L, 3) != 8.0L)` was SUCCESSFUL.

**Fixed** by giving each format its mantissa width directly, and 112 for a
128-bit `long double`. The AArch64 and RISC-V `long double` is binary128
already, and 32-bit x86 and PowerPC still have no `frexpl`.

`frexpl_binary128` checks `frexpl` on a power of two, a negative value and a
subnormal, `ldexpl`, `scalbnl`, `ilogbl` and `logbl` against glibc's results;
master fails all eight assertions. `frexpl_binary128_fail` runs under
`--multi-property` and pins that `frexpl(1024.0L, &e)` holds and
`ldexpl(1.0L, 3) != 8.0L` fails; master fails the first and passes the
second. Both change verdict with the fix reverted, under the default solver
and `--z3`.

Not fixed: `cbrtl` still returns a nondet value.
### M9 (R136) — 2026-10-10, the delegating constructor that threw

### M9 (R139) — 2026-10-10, the strnlen that read nothing

A native-differential probe of string functions found that `strnlen` had no
operational model: `string.c` defines `strlen` but not `strnlen`, so a call
reached symex without a body and returned a nondet value.
`assert(strnlen("hello", 3) == 3)` was FAILED on master. Since the call read
no memory, a `strnlen` over an unterminated buffer with a `maxlen` past its
end was SUCCESSFUL, although POSIX.1-2008 has it read until the null or
`maxlen` bytes and ASan reports the read natively.

**Fixed** by a model beside `strlen` that counts while `len < maxlen` and
`s[len]` is not null.

`strnlen_model` checks constant strings, `maxlen` of 0, an unterminated buffer
read to exactly its size, and a null placed at a symbolic index; it is FAILED
on master. `strnlen_model_fail` reads one byte past a four-byte buffer and pins
`dereference failure: array bounds violated`; it is SUCCESSFUL on master. Both
change verdict without the model, under the default solver and `--z3`.

The Solidity operational models call `strnlen` in `solidity_bytes.c` and
`solidity_string.c`, so four `esbmc-solidity` KNOWNBUG tests (`bytes_string_1`,
`github_2564`, `struct_5`, `type_name_1`) now give their expected verdict and
are CORE.

Open: with the `strnlen` loop in place, `esbmc-solidity/struct_5_fail` and
`struct_7_fail` (THOROUGH, `--k-induction`) reported a false SUCCESSFUL from
the inductive step at k = 4, before the base case reached the assertion. The
bug is in k-induction and reproduces on master without `strnlen`: a loop in a
function called from a nondet loop, followed by a `memset` through a pointer,
lets the inductive step prove `1 + 2 >= 3 + 4`. Open PR #8221 targets loops
that write through a pointer. `bytes_static_from_string` no longer has that
shape: its `memset` cleared bytes the `{0}` initialiser had already cleared,
so it is removed and both tests are FAILED again. The k-induction bug itself
is not fixed.

Not fixed: the same probe found `tgamma`, `lgamma`, `erf`, `erfc`,
`nexttoward` and the `long double` forms `powl`, `expl`, `logl`, `sinl` and
`cosl` returning nondet values.
R93's entry left open that a delegating constructor whose body throws does not
run the object's destructor. [except.ctor]/4 requires it: once the target
constructor returns, the object is complete, so an exception leaving the
delegating constructor's body destroys it. `unwind_constructed_subobjects`
returned early for every delegating constructor. With
`C(int b) : C(false) { if (b) throw 2; }` and a destructor that counts,
`try { C c(1); } catch (int) {}` left the count at 0: `assert(dtors == 1)`,
which holds natively, was FAILED, and `assert(dtors == 0)` was SUCCESSFUL.
Members, bases, a virtual base, a class template and a `new` expression went
the same way.

**Fixed** in the C++ frontend, under R93's gates: a constructor that may throw
in a translation unit whose own code throws or catches. The statements after
the delegating call run in a try block whose catch-all handler calls the
class's destructor on `this` and rethrows. A throw from the target
constructor is not caught there, as that constructor already unwinds its own
subobjects. The destructor is often declared after the constructor and not
yet converted, so the call takes its reference the way a constructor call
does, through `get_ctor_dtor_ref`. A class with a trivial destructor, or a
delegating constructor with an empty body, is converted as on master; the
operational models' `basic_string`, `bitset` and `fstream` delegating
constructors have empty bodies, and a program using `bitset` with a `throw`
gives the same GOTO program as on master.

`ctor_delegating_body_unwind` throws from a delegating body, from a target
reached through a delegating constructor with an empty body, and completes
one object; master fails its first assertion.
`ctor_delegating_body_unwind_fail` is the program above, SUCCESSFUL on master
and FAILED on `dtors == 0` now. Both change verdict with the fix reverted,
under the default solver and `--z3` (Bitwuzla was not built). The
`esbmc-cpp/try_catch`, `destructors`, `bitset`, `stream`,
`esbmc-cpp11/constructors`, `esbmc-cpp11/cpp`, `esbmc-cpp20/cpp` and
`esbmc-cpp23/cpp` suites pass. No other regression test has both a
delegating constructor and a `throw` or `try`.

Not fixed: R93's other notes (virtual bases left undestroyed by a throwing
non-delegating constructor, an array member destroyed element by element, and
exceptions passing through a translation unit that neither throws nor
catches).

### M9 (R140) — 2026-10-10, the temporaries of a short-circuit condition

R89 destroys a condition's temporaries before the branch but left the operands
of `&&`, `||` and `?:` at block scope. `generate_conditional_branch` and
`convert_ifthenelse` split a side-effecting `a && b` or `a || b` into one
branch per operand, and `remove_condition_sideeffects` returned early whenever
the condition held a short-circuit operator, so the destructors stayed on the
enclosing block's stack. `while (n < 3 && C().ok()) ++n;` constructed three
objects and destroyed them only when `main` returned: `assert(dtors == 0)`
after the loop was SUCCESSFUL, and `assert(dtors == 3)` FAILED. Natively the
first aborts and the second holds ([class.temporary]/4).

**Fixed** by not splitting a condition whose side effects have a class type
with a destructor (`has_destructible_sideeffect`, which replaces
`has_short_circuit_sideeffect`). `remove_sideeffects` then lowers the whole
condition, guarding the right operand's destructors by R86's flag, and
`remove_condition_sideeffects` destroys them before the branch. It now counts
a guarded destructor entry as a destructor. Conditions without such a side
effect, which includes all of C, are split as before.

`condition_short_circuit_temporary` covers `while`, `for` and `do`/`while`,
`if` with and without `else`, `||`, a `?:` condition, a right operand that does
not run, and the live count while the condition is evaluated; it matches
`g++ -fsanitize=address,undefined` with `b` true and false.
`condition_short_circuit_temporary_fail` pins `assertion dtors == 0` after the
loop. Both change verdict against master under the default solver, `--z3`
and `--no-irep2-native-body` (Z3; Bitwuzla was not built). Each part of the fix is needed: splitting in
`generate_conditional_branch` again, splitting the no-`else` `if` again, or
counting only unguarded destructors each fails `condition_short_circuit_temporary`.
Of the 3,475 tests under `regression/esbmc-cpp*`, 49 others lower to a
different GOTO program; all keep their master verdicts at about master's run
time.
### M9 (R127) — 2026-10-10, the flags `printf` dropped

R121's entry left open that the `+`, ` ` and `#` flags gave a wrong return
value. `process_format` read the flags and dropped all but `0`, marking the
output inexact; `symex_printf` ignores that mark and uses the length as the
return value. `printf("%+d", 5)` returned 1, not 2, so
`assert(printf("%+d", 5) == 1)` was SUCCESSFUL and the native `== 2` was
FAILED. The precision of an integer (`%.3d` gives `005`, `%.0d` of 0 gives
nothing) and the width and precision of a `%s` were ignored the same way.

**Fixed**: the flags, width and precision now follow C11 7.21.6.1p4-8. An
integer gets its sign or `+`/space prefix, `0x` or a leading `0` under `#`,
its precision's minimum digits, and padding on the left, the right (`-`) or
after the prefix (`0` without a precision). A `%s` literal is cut to its
precision and padded to its width; a non-literal `%s` is bounded by its
width and its precision, so `%.3s` of any pointer has a bounded length. A
float gets the sign flags and padding. A non-constant integer's bounds take
the same rules into account. Only `#` with a floating conversion still marks
the output inexact. `sprintf` now also stores the text of an output that
uses these flags.

`printf_flags_length` checks each flag, an integer and a string precision,
a `%5s`, a stored `sprintf` output, and the bounds of `%+d` of a nondet
`int` and of `%6.3s`; master fails all ten of its assertions.
`printf_flags_length_fail` is `assert(printf("%+d", 5) == 1)`, SUCCESSFUL on
master. Both change verdict with the fix reverted, under the default solver
and `--z3` (Z3; Bitwuzla was not built).

Not fixed: `%g` still prints in the style ESBMC's `AUTOMATIC` format picks,
which does not match C's `%g`, and `#` with `%e`, `%f` or `%g` is not
modelled.
### M9 (R129) — 2026-10-10, the integer `sprintf` never wrote

R121's entry left open that an output that is not fully constant leaves the
destination unchanged. The common case is an integer: `char d[2];
sprintf(d, "%d", x);` with `x` in `[10, 99]` writes three bytes into two, and
was SUCCESSFUL. The return value was a nondet in the formatter's range for
the type, 1 to 11 characters for an `int`, unrelated to the buffer, so
`n = sprintf(b, "x%d!", x)` with `x` in `[-99, 999]` failed `n <= 6`.

**Fixed** for a constant format made of text, `%%` and `%d`, `%i` or `%u`
conversions with no flag, width or precision (length modifiers `l`, `ll`, `j`,
`z`, `t` are accepted). `printf_output_length` builds the output's length as
an expression: per conversion, one digit plus one for each power of ten the
value reaches, and a sign for a negative signed value (C11 7.21.6.1p8). The
characters before the NUL are fresh nondet values assumed nonzero, which none
of these conversions prints. `symex_sprintf_store` writes position `i` under
the guard `i <= len`, and `i < n` for `snprintf`, so a bounds violation is
claimed only on the paths that reach it. `symex_printf` assumes the return
value equals the length. The exact path R121 added now goes through the same
loop with a constant length.

`sprintf_nondet_int_output` checks the length range and the NUL position of a
`sprintf`, a truncating `snprintf` with `%u%%%lu`, and a `%i` into a
three-byte buffer; it holds natively over the whole input range and is FAILED
on master. `sprintf_nondet_int_output_fail` is the overflow above, SUCCESSFUL
on master. Dropping the symbolic length flips both; dropping the return-value
assumption or the nonzero assumption flips the first. Both agree under the
default solver and `--z3` (Z3; Bitwuzla was not built). The 55 other
registered tests whose sources call `sprintf` or `snprintf`, and 319 more
that call another `printf` form, give the same results on both binaries under
a 15-30 s cap; three time out on both.

Not fixed: a `%s` of an array, `%c` or `%x` of a nondet value, a float, any
flag, width or precision, and `vsprintf` and `vsnprintf` still leave the
destination unchanged. The characters are not the value's digits, so
`atoi(d) == x` does not follow.
### M9 (R126) — 2026-10-10, the long double cube root

R119 left `cbrtl` without a model, so a call returned a nondet value:
`assert(cbrtl(27.0L) == 3.0L);` was FAILED on master, and so was any assertion
on `__builtin_cbrtl`, which R114 rewrites to `cbrtl`. musl has no portable
`cbrtl` to take: its versions read the x87 or binary128 layout, and ESBMC's
x86-64 `long double` is binary128 while the native one is x87.

**Fixed** by `libm/cbrtl.c`, written against the arithmetic only. It scales
`x` by powers of `2^3k` into `double`'s normal range, takes R119's `cbrt` of
the converted value, refines it with two Newton steps and scales the result
back by `2^k`. Natively, with `long double` as x87, it is within one ulp of
glibc's `cbrtl` over 2,000,000 random inputs across the whole exponent range
and returns `i` for `cbrtl(i * i * i)` with `-100 <= i <= 100`; the same code
over `__float128` returns those cubes exactly and agrees with libquadmath's
`cbrtq(2)`. One Newton step was not enough for binary128.

`cbrtl_model` checks exact cubes, powers of two far outside `double`'s range,
`-0.0`, an infinity, a NaN and `__builtin_cbrtl`; it is FAILED on master.
`cbrtl_model_fail` runs under `--multi-property` and pins that `cbrtl(2.0L)`
lies in `(1.2599, 1.26)` and is not `1.25`; master fails both. Each changes
verdict when the model file is removed, under the default solver and `--z3`.
The other tests that call `cbrt` or `cbrtl` keep their master verdicts.
### M9 (R132) — 2026-10-10, the `va_arg` on a branch not taken

R114's entry left open that a `va_arg` under a nondet branch advanced the
`va_list` on both paths. The cursor R114 added for each started local
`va_list` lived in `va_started` as an `unsigned`, symex state that no merge
touches. With `c` nondet, `if (c) a = va_arg(ap, int); b = va_arg(ap, int);`
read the second argument into `b` on the path where `c` is 0, and so did
`int a = c ? va_arg(ap, int) : 0;`: called with `(c, 1, 2)`, both gave `b == 2`
where native code gives 1.

**Fixed** by moving that cursor into a hidden variable `<va_list>$va_cursor`,
l1-renamed with its `va_list`. `va_start` and `va_copy` assign it, and
`va_arg` assigns it the cursor plus one under the same guard as the read, so
the merge after a branch gives it a phi. While it is a constant the read is
the one argument it names, as before; after a phi it is a chain of `if` over
the frame's arguments. The frame's `va_cursor`, which `symex_printf`'s
`va_list` recovery reads, still moves on every `va_arg`.

`va_arg_branch_cursor` asserts both shapes against their native results and
`va_arg_branch_cursor_fail` runs under `--multi-property` and pins both as
FAILED against the wrong results master gave; master gives each the opposite
verdict. The 69 other regression tests that use `<stdarg.h>` or a `v*printf`
keep their master verdicts (Z3, the only solver built).

Not fixed: a `va_list` parameter, and a copy of one, still read at the frame's
cursor, which a branch moves on both paths.
### M9 (R135) — 2026-10-10, the local classes that shared a `type_info`

R104's entry noted that two local classes `S` in different functions print the
same name and so share one `type_info`. `typeid` identity is the `__name`
pointer, which points at an interned string constant of the type's printed
name, and `rtti_type_name` prints a local class without its enclosing
function. Each local class is a distinct type ([class.local]), so their
`type_info` objects must differ.

| Program | Before | After | Native |
|---|---|---|---|
| `struct S` local to `f()` and to `g()`, `assert(f() == g())` | **`SUCCESSFUL`** | `FAILED` | aborts |
| local `S` against a namespace-scope `S`, against the `S` of an overload `f(int)` or of a sibling block, polymorphic local classes read through a base pointer, one local class in `t<int>` and `t<char>`, all `!=` | `FAILED` | `SUCCESSFUL` | passes |

**Fixed** in `rtti_type_name`: a record declared inside a function appends its
record id, which `get_decl_name` already makes unique per function, block,
and template instantiation. The vtable's `@rtti_name` entry goes through the
same function, so a dynamic `typeid` agrees with a static one.
`type_info::name()` for a local class now carries the id; the standard leaves
that string implementation-defined ([type.info]).

`local_class_typeid` checks the shapes in the table's second row and that one
local class still equals itself; it is FAILED on master. `local_class_typeid_fail`
pins `assertion f() == g()`; master reports SUCCESSFUL. Both change verdict
with the fix reverted, under the default solver and `--z3`. The 73 test
directories whose sources use `typeid`, `type_info`, `typeindex`,
`dynamic_cast` or `bad_cast` keep master's verdicts: `github_6310_typeid_dynamic{,_fail}`
hit the same Z3 sort mismatch on both binaries in this container, and
`github_3387_containers_c++03` times out at 400 s on both. Only Z3 was built.

Not fixed: two evaluations of one polymorphic `typeid` site still share its
object, and `&typeid(*p) == &typeid(D)` is still false.
### M9 (R131) — 2026-10-10, the strndup with no body

A native-differential probe of string functions found that `strndup` had no
operational model: `string.c` defines `strdup` but not `strndup`, so a call
reached symex without a body and returned a pointer to no object. Every read
of the copy was `dereference failure: invalid pointer`, so
`char *s = strndup("hello", 2); if (s) assert(s[0] == 'h');` was FAILED.
The call also read and allocated nothing. `strndup(b, 5)` on an unterminated
`char b[3]` reads past `b` natively (ASan reports a stack-buffer-overflow), and
a copy never freed is a leak, but both were SUCCESSFUL, the leak under
`--memory-leak-check` as well.

**Fixed** by a model beside `strdup`. POSIX.1-2008 has `strndup` copy at most
`n` bytes, stopping at the first null, into storage from `malloc`, and always
null-terminate the copy. The model counts the bytes, allocates one more, and
copies them with a loop that stops on the same test. A `memcpy` of the counted
length is not bounded in symex when the source has unknown bytes, so it is not
used.

`strndup_model` copies a truncated, a short and an empty prefix, an
unterminated buffer read to exactly `n`, and a constant string with a symbolic
`n`, frees each copy under `--memory-leak-check`; it is FAILED on master.
`strndup_model_fail` is the over-read above, pinned on
`dereference failure: array bounds violated`; it is SUCCESSFUL on master. Both
change verdict without the model, under the default solver and `--z3`.

Not fixed: `strlen` of a heap string does not terminate in symex; on master
`strlen(strdup("hello"))` unwinds past 2500 iterations within 60 s, so the
tests compare characters instead. The same probe found that `strcasecmp`,
`strncasecmp` and `tgamma` have no model, and that `log10(1000.0) == 3.0`,
which holds under glibc, is FAILED.

---

### M9 (R125) — 2026-10-10, the aligned allocation functions

R98's entry left open that the aligned forms of `operator new` still
allocate. For a class with `alignas(64)`, `new A` calls
`operator new(sizeof(A), std::align_val_t(64))` and `delete a` calls
`operator delete(a, std::align_val_t(64))` ([expr.new]/16,
[expr.delete]/10). `get_new_storage` rejected any new-expression that passes
an alignment, and `resolve_deallocation_function` any `delete` whose function
takes one, so both fell back to the built-in allocation. A replacement that
hands out one pool twice gave two distinct objects (`assert(a != b)`
SUCCESSFUL on master, aborts natively), and its counters never moved.
Routing only `new` would be worse: the built-in `free` would then reject the
pool storage.

**Fixed** in the C++ frontend: a defined aligned `operator new` gets
`alignof(T)`, typed as its `std::align_val_t` parameter, ahead of the
placement arguments; a defined aligned `operator delete` gets it after the
byte count when sized. `get_align_val` builds the argument,
`get_dealloc_function` takes the `delete` lookup out of `get_expr`, and
`migrate_cpp_delete` carries the alignment through irep2 in `arguments[2]`;
`remove_cpp_delete` copies it into the statement form.

`aligned_operator_new` checks the arguments each of the four replacements
receives, for `new A`, `delete`, `new A[2]` and `delete[]`; it is FAILED on
master. `aligned_operator_new_fail` is the pool program above
(SUCCESSFUL on master). Reverting the `new` side flips both; reverting the
`delete` side fails `aligned_operator_new` with a free of non-dynamic memory,
and dropping the alignment in `remove_cpp_delete` fails it on the alignment
`operator delete` receives (`sizeof(A)` is 128, `alignof(A)` 64). The existing
`github_6494_aligned_delete`, which accepts either the built-in path or the
right alignment, now takes the replacement and still verifies.
Z3 only, the default in this build, and with `--z3`.

Not fixed: clang 18 does not select the sized `operator delete(void *, size_t,
std::align_val_t)` without `-fsized-deallocation`, so a program that defines
both the sized and unsized aligned forms reaches the unsized one, as it does
for the unaligned forms; g++ calls the sized one. An allocation function
declared without a body in the translation unit is still replaced by the
built-in allocation.

---

### M9 (R128) — 2026-10-10, the parameter that read the copy's position

R123's entry left open that reading a copy still advances the declaring
frame's cursor, which a `va_list` parameter reads from. `symex_va_arg`
advances the frame's cursor on every read, and reads a `va_list` at its own
cursor only when `va_list_cursor` finds one; a parameter is not a local, so it
found none and read at the frame's. With

```c
static int copy_then_parameter(va_list ap)
{
  va_list cp;
  va_copy(cp, ap);
  int a = va_arg(cp, int);
  va_end(cp);
  int b = va_arg(ap, int);
  return 10 * a + b;
}
```

called from `f(int n, ...)` as `copy_then_parameter(ap)`, `f(2, 1, 2)` gave
12 where native execution gives 11. A `va_copy` read in the caller before the
call moved the parameter the same way.

**Fixed**: when a `va_list` is not a local and its value set points to one
local `va_list`, `va_list_cursor` returns that one's cursor, so the parameter
reads and advances the `va_list` it was passed, as on x86-64, where `va_list`
is an array and the parameter a pointer to it. The frame's cursor still
counts every read for `symex_printf`.

`va_list_parameter_cursor` checks `f` and a caller that reads a `va_copy`
before the call; master fails both assertions. `va_list_parameter_cursor_fail`
asserts `f(2, 1, 2) == 12`, SUCCESSFUL on master. Both change verdict with the
fix reverted, under the default solver and `--z3` (Z3; Bitwuzla was not
built). The 214 other live C and C++ regression tests that use `<stdarg.h>`
or a `printf`-family call keep their master verdicts under a 30 s cap.

Not fixed: a parameter whose value set has more than one target still reads
at the frame's cursor, and R114's `va_arg` under a nondet branch is still
counted on both paths.

### M9 (R134) — 2026-10-10, the case-insensitive compare

R131's entry (PR #8320) noted that `strcasecmp` and `strncasecmp` have no
model. `<strings.h>` declared them and nothing defined them, so symex skipped
each call and returned a nondet value. `assert(strcasecmp("Hello", "hELLO") ==
0)` was FAILED, and because the call read nothing, `strncasecmp(a, "ABC", 3)`
with `char a[2] = {'a', 'b'}` was SUCCESSFUL; natively ASan reports a
stack-buffer-overflow.

**Fixed** in `strings.c`. `strncasecmp` compares at most `n` bytes as
`unsigned char` after `tolower`, stopping at the first difference or a
terminating null, and `strcasecmp` calls it with `n = SIZE_MAX`. POSIX
specifies the comparison in the POSIX locale, where `tolower` maps only
`A`-`Z`. The result is the difference of the lowered bytes; POSIX fixes only
its sign.

`strcasecmp_model` checks equality across case, both orderings, a byte
between `Z` and `a` (`"["` sorts before `"a"`, as glibc gives), a prefix,
`n = 0`, and a nondet upper-case letter against its lower case; master fails
all eight assertions. `strcasecmp_model_fail` runs under `--multi-property` and
pins that `strcasecmp("abc", "ABD") > 0` fails and that `strncasecmp` reads
out of bounds; master fails the first and reports no bounds violation. Both
change verdict with the model removed. Only Z3 is built here, so the default
solver and `--z3` are the same run.

Not fixed: like `strcmp`, a call on a string with no terminator in bounds
keeps reading nondet bytes after the bounds failure, so `strcasecmp` on one
does not terminate without `--unwind`. `strcasecmp_l` and `strncasecmp_l` have
no model.

### M9 (R131) — 2026-10-10, the temporaries a comma discarded

R117's entry left open that a comma's left operand had its temporaries
destroyed at the comma. `remove_sideeffects` lowers a discarded
`temporary_object` and emits its destructor on the spot, and a comma's left
operand is discarded. [class.temporary]/4 destroys a temporary as the last step
of the full-expression that contains it, so in `int a = (T(), seen());`, with
`~T` counting into the global `seen()` returns, native execution gives `a == 0`
and ESBMC gave 1. `assert(a == 0)` was a false FAILED and `assert(a == 1)` a
false SUCCESSFUL. Assignments, `if` conditions, call arguments, `return`
values, `(void)T()` operands and a conditional operator of two temporaries
behaved the same.

**Fixed** in `remove_comma_operand`, which both comma paths now use: a
temporary object in the operand, under any casts, is lowered as a used value,
so its scope-exit entries stay on the destructor stack and the enclosing
full-expression emits them. A reference declaration keeps its initializer's
temporaries to the end of the scope, so the first version of the fix moved
`const int &r = (T(), k);`'s `~T` there; the identifiers of a comma operand's
temporaries are now recorded, and `destroy_comma_operand_temporaries` destroys
them after such a declaration.

`comma_operand_temporaries` checks a declaration, an assignment, a cast to
`void`, a nested comma, a condition, a call argument, a `return`, an
expression statement and two reference declarations; it is FAILED on master.
`comma_operand_temporaries_fail` asserts the value master gives and is
SUCCESSFUL on master. Both change verdict when the fix is reverted, under the
default solver and `--z3` (Z3; Bitwuzla was not built), and without the
reference-declaration step the first fails on that declaration. The GOTO
programs of the 3189 `esbmc-cpp` tests and the 2778 `esbmc` tests were
compared between the two binaries. The C programs differ only in addresses,
file names and timings in the output. Beyond the new pair, 11 C++ tests differ:
a postfix `++` on an iterator in a `for` increment now destroys its result
after the increment, and the rest is `--k-induction-parallel` and timing
output. All 11 keep their master verdicts.

### M9 (R133) — 2026-10-10, the logarithm of a power of ten

PR #8320's probe found that `log10(1000.0) == 3.0`, which holds under glibc,
was FAILED. The model in `src/c2goto/library/libm/log10.c` returned
`log(x) / M_LN10`, and `log` is `log2(x) * M_LN2` with `log2` a Taylor series
cut after a few terms, so the result was a few ulps off even at exact powers
of ten. `assert(log10(1000.0) != 3.0);` was SUCCESSFUL, and
`log10(1e22) == 22.0`, `log10(0.001) == -3.0` and
`__builtin_log10(100.0) == 2.0` were FAILED.

**Fixed** by replacing the model with musl's `log10.c` under
`src/c2goto/library/libm/musl`. It reduces `x` to `2^k (1 + f)` and evaluates
the fdlibm polynomial in extra precision, and returns `N` for `10^N`,
`N = 0..22`. Compiled natively, it gave glibc's result within 4e-16 relative
error on 2,000,000 random bit patterns, and exactly glibc's on the test inputs.

`log10_model` checks powers of ten, `1.0`, a subnormal, both zeros, a negative
argument, an infinity and `__builtin_log10`; it is FAILED on master.
`log10_model_fail` runs under `--multi-property` and pins that `log10(2.0)`
lies in `(0.30102, 0.30103)` and that `log10(1000.0) != 3.0` fails; master
passes both. Each changes verdict with the fix reverted, under the default
solver and `--z3`. A bound on `log10(x)` for a nondet `x` in `[1, 1e6]`
did not finish within 600 s on master or with the fix, so the tests use
constants.

Not fixed: `log`, `log2` and `log1p` still use the truncated series, so
`log(M_E) == 1.0` and similar exact cases can still be wrong. The model is
now in the musl set, which the parsed fallback used when a build has no
prebuilt C library does not load, as for `cbrt`.

### M9 (R131) — 2026-10-10, the `%n` a failed scan never reached

R124's entry left a `%n` target havocked whether or not the scan reached it.
C11 7.21.6.2p12 writes the count only when the `%n` directive executes, and a
matching or input failure ends the scan first (p16). So after
`int n = -1; int r = sscanf("abc", "%d%n", &x, &n);`, which returns 0 and
leaves `n` alone natively, `if (r < 1) assert(n == -1);` was FAILED.

**Fixed** in `symex_input`: a `%n` target that follows `k` input items is
written under the guard `count >= k`. That is necessary for the directive to
run, not sufficient, since a literal between the last item and the `%n` can
still fail to match; the value stays nondet, so the write still covers that
case. A `%n` before the first item stays unguarded.

`scanf_percent_n_reached` checks two `%n` targets after one and after two
items; master fails it. `scanf_percent_n_reached_fail` runs under
`--multi-property` on `sscanf("12", "%d%n", &x, &n)` and pins that
`n == -1` holds when `r < 1` and fails when `r == 1`; master fails both.
Both change verdict with the fix reverted (Z3, the only solver in this
build). The other 94 regression tests that call a `scanf`-family function
keep their master verdicts.

Not fixed: the source string is still not read, so even a constant one
gives nondet items and a nondet `%n` count.

### M9 (R142) — 2026-10-11, the code that runs after `main` returns

R55's and R107's entries left exit-time destructors of statics unmodelled.
Probing them found that nothing after `main` was checked at all.
`execution_statet::symex_step` ended the path at `main`'s `END_FUNCTION`
unless `--memory-leak-check` or `--termination` was set, so the
`__ESBMC_atexit_handler` call that `__ESBMC_main` makes next never ran:

```c
int order;
void first(void) { order = order * 10 + 1; assert(order == 12); }
void second(void) { order = order * 10 + 2; }
int main(void) { atexit(first); atexit(second); return 0; }
```

aborts natively (C11 7.22.4.4p4 runs the handlers in reverse order, so
`order == 21`) and was SUCCESSFUL. Separately, the C++ frontend never called
the destructor of an object with static storage duration, so with
`G a(1); G b(2);` and `~G` asserting `order != 21`, the program aborts natively
and was SUCCESSFUL, and a global whose destructor frees what its constructor
allocated was a `forgotten memory` FAILED under `--memory-leak-check`.

**Fixed** in two parts. When `__ESBMC_main` has exit-time code after the call
to `main`, `main`'s return now marks the state, enters an atomic section and
returns normally; the path ends when `__ESBMC_pthread_end_main_hook` returns,
after the handlers and destructors. Otherwise the path ends at `main`'s
return as before, so programs with nothing to run keep master's exploration
and schedule counters. The atomic section keeps the interleavings explored
after `main` as they were. The case moved to `symex_end_function` to keep
`symex_step` under the complexity threshold. `__ESBMC_main` calls the atexit
handler only when some symbol's value mentions `atexit`, or under
`--memory-leak-check` or `--termination`, where symex already ran past `main`
and the 242 tests that use them or pin schedule counts keep their results:
the handler's `while (__ESBMC_atexit_count > 0)` loop does not fold under
`--no-propagation`, and `github_6464_merged_pointer_bounds` unwound it
without bound. `clang_cpp_maint::static_lifetime_destroy` appends the
destructor calls to `__ESBMC_main` after the atexit handler
([basic.start.term]/1, /3): function-local statics with a dynamic initializer
first, each guarded by its `$init_guard`, then the others, each group in
reverse definition order. Objects in namespace `std` are skipped, since
[iostream.objects] never destroys the standard streams.

Under `--data-races-check` the handler's read of `__ESBMC_atexit_count` got a
race claim in every interleaving, which made `race_unlock_then_join` four
times slower before the handler call was made conditional. `rw_set` already meant to skip the atexit bookkeeping, but
under a name, `__ESBMC_atexits`, that the model no longer uses; it now names
`__ESBMC_atexit_count`, `__ESBMC_atexit_registered` and
`__ESBMC_stdlib_atexit_key`.

`regression/esbmc/atexit_after_main_return_fail` is the program above,
SUCCESSFUL on master. `atexit_after_main_return` asserts `order == 21` and
pins its `PASSED` line, which master never reaches.
`regression/esbmc-cpp/cpp/static_storage_exit_destructors_fail` is the `G`
program. `static_storage_exit_destructors` runs under `--memory-leak-check`,
checks the order across two globals and a function-local static, that a
static whose function never ran is not destroyed, and that the owning
global frees its memory; master reports the leak. Reverting the symex change
flips all but the leak test, and reverting the frontend change flips both C++
tests, under the default solver and `--z3` (Z3; Bitwuzla was not built).
The 683 regression tests whose sources call `atexit` or create a thread, and
the 97 C++ tests whose `__ESBMC_main` gains a destructor call, keep master's
verdicts under a 60 s cap, apart from the new tests and three that time out
on master and now finish with their expected verdict (`github_4634` in 38 s,
against more than 150 s on master). So do 400 other C and C++ tests sampled at
random under a 30 s cap, two of which time out on master and finish here.
`map_operator_assign_bug` (THOROUGH) stays FAILED but takes 25 s rather than
10 s in Z3, on an SMT formula that differs from master's only in the order of
its declarations. `schedule_prune_counters` keeps master's counters.

Not fixed: `exit()` runs the atexit handlers but not the destructors, an array
of class type with static storage duration is not destroyed, and local
statics are destroyed in reverse definition order, not in reverse order of
construction.

### M9 (R138) — 2026-10-11, the `sprintf` output that was not a decimal

R129's entry left open that a `%c` or `%x` of a nondet value, and any flag,
width or precision, leave the destination of `sprintf` or `snprintf`
unchanged: `char b[4]; sprintf(b, "%x", x);` was SUCCESSFUL although
`x = 0xffffffff` writes nine bytes, and after
`char b[12] = "abcdefghijk"; int r = sprintf(b, "%x", x);` the old text was
still there, so `assert(b[r] == '\0')` was FAILED.

**Fixed** when the formatter bounds the output's length, the same bound the
return value already gets. `sprintf_output` keeps R121's exact output and
R129's decimal lengths, and for any other bounded format returns a nondet
length within the formatter's bounds and that many nondet characters; the
store R129 added writes them, and `assume_printf_length` ties the length to
the return value. The characters may include a NUL, which over-approximates
a `%c` of 0.

`sprintf_symbolic_output` checks that `b[r]` is the NUL, that `b[2]` keeps
its old value when `r` is 1, and a truncating `snprintf` of a nondet value;
it is FAILED on master. `sprintf_symbolic_output_fail` pins the bounds
violation of a nondet `%x` into `char b[4]` and is SUCCESSFUL on master.

Not fixed: an output the formatter cannot bound (a `%s` of a pointer to an
unknown object, a float, a non-constant format) or bounds above 1024
characters, and `vsprintf` and `vsnprintf` still leave the destination
unchanged. The bound comes from the argument's type, not its value, so
`sprintf(b, "%x", x)` into `char b[8]` is a bounds violation even when `x` is
assumed to be below 16.

### M9 (R130) — 2026-10-10, the `longjmp` that went nowhere

R113's battery listed `longjmp` among the calls that broke assertions holding
natively. The `longjmp` model was an empty body, so execution continued after
the call, and `setjmp` returned a nondet value. A nonzero return carried the
state from the first call to `setjmp`, not the state at the `longjmp`. With
`f` doing `g = 1; longjmp(b, 2);`, the program
`if (setjmp(b) == 0) f(); else assert(g == 0);` fails natively and was
SUCCESSFUL. In the other direction, code after a `longjmp` ran, so an
`assert(0)` there was FAILED, and `cstd/jump_bug` was a KNOWNBUG.

**Fixed** in two parts. The `setjmp` model now returns 0 (C11 7.13.1.1p3) and
stores a fresh token in the `jmp_buf`. The `longjmp` model records that token
and the value (1 if it is 0, 7.13.2.1p4) in thread-local globals and sets a
pending flag. A new pass, `lower_longjmp`, runs before exception lowering when
a program calls `longjmp`. Each `setjmp` call site copies the token into a
local of its frame, zeroed on entry, so recursion and re-armed buffers resolve
to the right frame. After every other call, a pending `longjmp` branches to
the function's dispatch block, which resumes after the matching `setjmp` call
with the value as its result, or returns so the caller dispatches. The pass
is off under `--enable-unreachability-intrinsic`, where `setjmp` is reported
as out of scope.

`longjmp_frames_fail` is the program above, SUCCESSFUL on master.
`longjmp_frames` jumps out of three recursive frames with value 0, which
arrives as 1, and through a recursion where only one frame armed the buffer;
master fails it. Both change verdict with the fix reverted, under the default
solver and `--z3`, and under `--k-induction`. `cstd/jump_bug` is promoted to
CORE. The other regression tests that call `setjmp` or `longjmp` keep their
verdicts.

Not fixed: non-volatile locals changed between `setjmp` and `longjmp` keep
their values instead of becoming indeterminate (7.13.2.1p3). `sigsetjmp`,
`siglongjmp` and `_longjmp` have no model, and a `longjmp` through a function
pointer is not lowered. `<csetjmp>` does not parse in C++ mode.

### M9 (R141) — 2026-10-11, the step off an infinity

C11 7.12.11.3 gives the next representable value after `x` in the direction of
`y`, so `nextafter(INFINITY, 0.0)` is `DBL_MAX`, as glibc returns. The model's
`FP_INFINITE` case broke out of the switch with the value unchanged, so both
`nextafter` and `nextafterf` returned the infinity:
`assert(nextafter(INFINITY, 0.0) == DBL_MAX)` was FAILED and
`assert(isinf(nextafter(INFINITY, 0.0)))` was SUCCESSFUL. The
`floats-regression` tests `nextafter-spec` and `nextafterf-spec` asserted
`isinf(z) == isinf(x)`, the wrong result, and passed.

**Fixed** by giving an infinity the finite case: one step on its bit pattern
towards `y` is the largest finite value of its sign. When `x == y` the step is
0 and the infinity is returned.

`nextafter_from_infinity` checks both signs of both functions and
`nextafter(INFINITY, INFINITY)`; master fails it. `nextafter_from_infinity_fail`
runs under `--multi-property` and pins that `nextafter(INFINITY, 0.0)` equals
`DBL_MAX` and is not infinite; master fails the first and passes the second.
The two spec tests now assert `fabs(z)` is the largest finite value when `x`
is infinite and differs from `y`; master fails both. All four change verdict
with the fix reverted, under the default solver and `--z3`. Only Z3 was built.

Not fixed: `nextafterl`, `nexttoward`, `nexttowardf` and `nexttowardl` have no
model and return nondet values.
### M9 (R137) — 2026-10-10, the buffer `vsprintf` never wrote

R121's entry left open that `vsprintf` and `vsnprintf` leave their
destination unchanged. `symex_sprintf_store` returned early for any kind but
`sprintf` and `snprintf`, and `format_printf_output` took the `va_list` as a
formatted argument, which is never a constant. After `vsprintf(b, "xy", ap)`
the buffer kept its old text, and `char b[4]; vsprintf(b, "hello", ap);`
raised no bounds violation; the program overflows natively.

**Fixed** for a constant format that takes no argument: both calls now reach
the store, and `format_printf_output` leaves the `va_list` out of the
arguments, so a conversion that needs one makes the output unbounded and
nothing is stored. `vsnprintf` writes under the same `i < n` guard as
`snprintf`.

`vsprintf_stores_output` checks the text, NUL and return value of a
`vsprintf`, a truncating `vsnprintf` and `vsnprintf(NULL, 0, ...)`; master
fails it. `vsprintf_stores_output_fail` pins the bounds violation of the
overflowing `vsprintf` and is SUCCESSFUL on master. Both change verdict when
the fix is reverted, and dropping `vsnprintf` from the bounded kinds fails
`vsprintf_stores_output`, under the default solver and `--z3`.

Not fixed: a conversion that reads the `va_list` still leaves the destination
unchanged, as does any output `sprintf` would not store.

### M9 (R147) — 2026-10-31, the static arrays R142 did not destroy

R142's entry left open that an array of class type with static storage
duration is never destroyed. `static_lifetime_destroy` asked `get_destructor`
for the object's type, which matches a class and not an array of one, so after
`main` returned no element's destructor ran: a global `Owner owned[2]` whose
elements free memory was reported as two forgotten-memory leaks under
`--memory-leak-check`, and an assertion in an element's destructor was never
checked.

**Fixed** by destroying each element, the last one first ([class.dtor]/13),
recursing through a multi-dimensional array, with a function-local static
array still guarded by its `$init_guard`. A destructor whose body is empty is
no longer called, since the call has no effect and a static array of 20000
trivially destructible objects would otherwise inline 20000 of them. A
destructor with no symbol is skipped too: the OM's thread-local
`__ESBMC_exception_slots[256]` has a destructor component but no function, and
calling it made GOTO conversion abort.

`static_array_destructors` checks the order across a local static array, a
two-dimensional global array and a global declared before them, that a local
static array whose function never ran is not destroyed, and that arrays of a
class with a user destructor and of a class whose implicit destructor destroys
a member both free their memory; master reports the leaks and fails the order
assertion. `static_array_destructors_fail` pins an assertion in the destructor
of a global array's element and of a local static array's element, and is
SUCCESSFUL on master. Destroying elements in index order fails the passing
test, as does skipping a destructor whose body has one statement. Both under
the default solver (Bitwuzla), `--z3` and `--k-induction`.

Not fixed: `exit()` does not destroy static objects (R145's PR), local
statics are destroyed in reverse definition order rather than in reverse order
of construction, and thread-local objects are destroyed with the static ones
after `main` rather than when their thread exits.
### M9 (R148) — 2026-10-31, the `<csetjmp>` with nothing in `std`

R130's entry left open that `<csetjmp>` does not parse in C++ mode. The header
parses; the operational model's `<csetjmp>` only included `<setjmp.h>`, so
`std::jmp_buf` and `std::longjmp` were undeclared and any program that names
them stopped with a parsing error. Probing the rest of the stale residuals
first: the `__sync_*` return through a signed temporary,
`__builtin_rotateleft32`, `__builtin_clrsb`, `i /= 3.5` under Z3, a struct
read back with `va_arg` and the comma operator's temporaries, all open in
earlier entries, now agree with the native program on master.

**Fixed** by declaring `jmp_buf` and `longjmp` in `std` ([csetjmp.syn]), as
libc++ does; `setjmp` stays a macro.

`csetjmp_std` jumps out of a called function with `std::longjmp` into a
`std::jmp_buf` and checks the value `setjmp` returns and that the callee ran
once; `csetjmp_std_fail` pins the wrong value. Both are parsing errors on
master, agree with the native program, and give the same verdict under the
default solver (Bitwuzla), `--z3` and `--k-induction`, and in C++98, 11, 17
and 20.

Not fixed: `strcasecmp_l` and `strncasecmp_l` still have no model (R134), and
`log(M_E) == 1.0` is still FAILED (R133).
### M9 (R145) — 2026-10-30, the destructors `exit()` skipped

R142's entry left open that `exit()` runs the atexit handlers but not the
destructors of objects with static storage duration ([basic.start.term]/1,
[support.start.term]). With `G a(1), b(2);`, `~G` asserting `order != 21`
and `main` calling `exit(0)`, the program aborts natively and was SUCCESSFUL.

**Fixed** by moving R142's destructor calls into a generated function,
`__ESBMC_static_destructors`, which the `exit` model calls after the atexit
handlers and `__ESBMC_main` calls after `main` returns. The frontend fills in
the body of the declaration the C library brings in, and creates the function
under `--no-library`. `__ESBMC_main` calls it only when it has a body, so
programs without such destructors keep R142's exploration. Objects with
automatic storage duration are still not destroyed by `exit()`.

`exit_static_destructors_fail` is the program above, SUCCESSFUL on master.
`exit_static_destructors` calls `exit` from a nested function under
`--memory-leak-check` and checks the order across two globals, a
function-local static and an atexit handler registered after it, that a
static whose function never ran is not destroyed, that a local of the
exiting function is not destroyed, and that the owning global frees its
memory; master reports the leak.
`static_storage_exit_destructors_no_library_fail` runs R142's fail test under
`--no-library`. Removing the call from the `exit` model flips both
`exit_static_destructors` tests, and not creating the function makes the
`--no-library` test an error, under the default solver (Bitwuzla), `--z3` and
`--k-induction`. R142's tests keep their verdicts.

Not fixed: the R142 residuals other than this one. Under `exit()` the leak
check still runs only when an atexit handler was registered.
### M9 (R143) — 2026-10-30, the jumps R130 did not lower

R130's entry left `sigsetjmp`, `siglongjmp` and `_longjmp` without a model.
Their calls returned nondet values or fell through, so with `f` doing
`g = 1; siglongjmp(b, 2);`, the program
`if (sigsetjmp(b, 0) == 0) f(); else assert(g == 0);` aborts natively and was
SUCCESSFUL, and the same held for `_setjmp` and `_longjmp`.

**Fixed** by modelling `sigsetjmp`, `__sigsetjmp` (glibc's `sigsetjmp` is a
macro for it) and `_longjmp` and `siglongjmp` as calls to `setjmp` and
`longjmp`, and treating their call sites as R130's. The signal mask is not
modelled. `program_calls_longjmp` skips the bodies of the `_longjmp` and
`siglongjmp` models: they are linked whenever `<setjmp.h>` is included, and
their calls to `longjmp` would otherwise lower every such program.

`siglongjmp_frames` repeats `longjmp_frames` with `sigsetjmp` and
`siglongjmp` for the jump out of three frames and `_setjmp` and `_longjmp`
for the recursive one; master fails it. `siglongjmp_frames_fail` runs under
`--multi-property` and pins one jump through `sigsetjmp` and one through
`__sigsetjmp`; `underscore_longjmp_fail` pins `_longjmp`. Both are SUCCESSFUL
on master. Dropping any of the four names from the lowering changes the
verdict of a fail test, under the default solver (Bitwuzla), `--z3` and
`--k-induction`. A passing test cannot pin these: a jump that escapes ends the
path, and the assertions after it are never checked.

Not fixed: the R130 residuals other than these names, and `sigsetjmp`'s
`savemask`.
### M9 (R144) — 2026-10-30, the steps R141 left without a model

R141's entry left `nextafterl`, `nexttoward`, `nexttowardf` and `nexttowardl`
without a model, so each returned a nondet value: `nextafterl(1.0L, 2.0L)`
was not `1.0L + LDBL_EPSILON`, and `nexttoward(1.0, 2.0L)` was not
`1.0 + DBL_EPSILON`. Both hold natively.

**Fixed** by modelling `nextafterl` arithmetically, not on the bit pattern.
ESBMC encodes a 128-bit `long double` as binary128 even where
`LDBL_MANT_DIG` is the x87 format's 64 (see `frexp.c`), so a step on the
encoding would use binary128's spacing. The model takes the exponent from
`frexpl` and adds or subtracts `2^(e - LDBL_MANT_DIG)`, clamped to
`LDBL_TRUE_MIN` below the normal range and halved below a power of two.
Every such step lands on a value both encodings represent, so the sum is
exact. `nexttoward` and `nexttowardf` call `nextafter` towards the infinity
on `y`'s side (C11 7.12.11.4), and `nexttowardl` is `nextafterl`.

`nextafterl_model` checks steps in both directions, below a power of two,
from zero, below `LDBL_MIN`, from the least subnormal and from an infinity,
the overflow to an infinity, NaN, `x == y`, and the three `nexttoward`
functions; master fails it, and it passes natively. `nextafterl_model_fail`
runs under `--multi-property` and pins four wrong results as FAILED. Dropping
the halving, the clamp, the sign of the step from zero, or swapping the
direction of `nexttoward` fails `nextafterl_model`, under the default solver
(Bitwuzla), `--z3` and `--k-induction`. These runs used macOS on AArch64,
where `long double` is binary64; the x87 case is checked only by the Linux
CI run.

Not fixed: `nextafterl` and `frexpl` have no model on 32-bit x86, where
`long double` is 12 bytes. The floating-point exception flags have no model:
`fetestexcept` returns a nondet value after any `feraiseexcept`.

### M9 (R151) — 2026-10-31, the classification functions that take a locale

The POSIX `<ctype.h>` functions that take a `locale_t` (`isalpha_l` through
`isxdigit_l`, `tolower_l` and `toupper_l`) had no model, so each returned a
nondet value: `tolower_l('A', c) == 'a'` was FAILED for `c` from
`newlocale(LC_ALL_MASK, "C", 0)`. ESBMC defines `__NO_CTYPE`, and on macOS
`_DONT_USE_CTYPE_INLINE_`, so both glibc and the macOS SDK declare them as
functions rather than expanding them through the locale's tables.

**Fixed** by modelling each on the POSIX targets as its locale-free
counterpart, with the locale ignored: only the C locale is modelled, as for
the functions without a locale and for R150's `strcasecmp_l`.

`ctype_l_model` checks a value each function accepts and one it rejects, or
one each conversion changes and one it leaves alone; master fails it, and it
passes natively. `ctype_l_model_fail` pins a wrong `tolower_l` and a wrong
`isdigit_l` under `--multi-property`; it is FAILED on master too, where the
results are nondet, so it guards against a model that returns a constant,
not against master. Both under the default solver (Bitwuzla), `--z3` and
`--k-induction`.

Not fixed: `strcoll_l` and `strxfrm_l` have no model, nor do `strcoll` and
`strxfrm` (`cstd/strcoll` and `cstd/strxfrm` are KNOWNBUG).
### M9 (R146) — 2026-10-31, the `va_list` R137 did not read

R137's entry left open that a `vsprintf` or `vsnprintf` conversion that reads
the `va_list` leaves the destination unchanged. The return value already came
from `recover_va_list_args`, but `format_printf_output` and
`printf_output_length` never saw the recovered arguments. After
`fmt("x%dy", 42)`, where `fmt` passes its `va_list` to `vsprintf(b, f, ap)`,
the result was 4 and `b[4]` still held its old character, so
`assert(b[4] == '\0')` was FAILED; and `fmt("%d", 123456)` into `char b[4]`
was SUCCESSFUL, although it writes seven bytes.

**Fixed** by `printf_args`, which gives both functions the arguments a call
formats: its operands after the format, or for `vsprintf` and `vsnprintf` the
arguments `recover_va_list_args` recovers. When they cannot be recovered the
list is empty and a conversion that needs one stays unbounded, as before.

`vsprintf_va_list_args` checks the text, NUL and untouched tail of a
`vsprintf` with an integer argument, a truncating `vsnprintf` with a string
and an integer, and the length of a `%x` of a nondet value below 10; master
fails it. `vsprintf_va_list_args_fail` pins the bounds violation of the
seven-byte write and is SUCCESSFUL on master. Removing the recovery fails
both; removing it from `printf_output_length` alone fails the passing test.
Both under the default solver (Bitwuzla), `--z3` and `--k-induction`.

Not fixed: recovery is limited to targets where `va_list` is a pointer
(AArch64), to a `va_list` that is a local of the variadic function itself,
and to calls before any `va_arg`, so on x86-64 these calls still leave the
destination unchanged.
### M9 (R150) — 2026-10-31, the case-insensitive compare with a locale

R134's entry left `strcasecmp_l` and `strncasecmp_l` without a model, so each
returned a nondet value: `strcasecmp_l("AbC", "abc", c) == 0` was FAILED
for `c` from `newlocale(LC_ALL_MASK, "C", 0)`, as was any assertion on the
result.

**Fixed** by modelling both on the POSIX targets as `strncasecmp` with the
locale ignored. Only the C locale is modelled, as for `tolower`, so the
results are those of the C or POSIX locale; a locale that folds a letter
differently (Turkish dotted I) is not modelled.

`strcasecmp_l_model` checks equality across case, the sign for a smaller and
a longer string, a prefix shorter than the difference, a prefix covering it,
and `n == 0`; master fails it, and it passes natively. `strcasecmp_l_model_fail`
runs under `--multi-property` and pins a wrong sign and a wrong equality.
Making `strncasecmp_l` ignore `n` fails the passing test. Both under the
default solver (Bitwuzla), `--z3` and `--k-induction`.

Not fixed: the other `_l` functions (`tolower_l`, `strcoll_l`, `strxfrm_l`)
still have no model, and `log(M_E) == 1.0` is still FAILED (R133).
### M9 (R149) — 2026-10-31, the warning that stopped R130's armv8 build

Since R130 landed, the Monday `Weekly` run's `static armv8 DebugOpt` job no
longer compiles (on 10-05 it built and failed four regression tests,
`char_walk_arrays` and `github_8048_huge_vla` with their `_fail` twins; from
10-12 a build failure hides its tests). It builds with GCC 14 and `-Werror`,
and GCC reports writing 8 bytes "into a region of size 0"
(`-Wstringop-overflow`) in `lower_longjmp.cpp`. `build_dispatch` read
`slot->type` and `to_symbol2t(slot)` through a non-const `expr2tc`, whose
`operator->` detaches the node and, without `NDEBUG`, calls `mark_writer`; GCC
could not rule out a null node on that path. Every use of `slot` only reads,
so it is now `const`.

The same warning reproduces with Homebrew's GCC 15 at `-O2 -Werror` and goes
away with the change; making `slot` const alone is enough, and the reads of
`count` in `new_slot` do not trigger it. With the change, every C++ object
compiles under GCC 15 DebugOpt with `-Werror` (Homebrew's fmt 12 needs
`-Wno-error=deprecated-declarations`, which CI's bundled fmt does not). No
regression test: the change does not alter the GOTO program, and the
`longjmp` tests give the same verdicts. The Linux GCC 14 build is checked only
by the next Monday run.

Not fixed: those four armv8 tests, unchecked since 10-05, and the other
Monday failures, whose jobs also failed on 10-05: `Simplifier equivalence` (`github_8660_object_size_offset`, `overflow_10_fir`,
`overflow_16_fir_new`), Windows DebugOpt (`k-induction_cpp_stack_empty_bug`
and three `goto-transcoder` tests), and the macOS build's
`github_9081_optional_dict_value_fail`.

---

### M9 (WI-4 re-measured) — 2026-11-29, the probe stops at a Boost header on Ubuntu 24.04

Measured at master `cdc0a3231`, Linux x86-64, Release, Z3, Ubuntu 24.04 with
Boost 1.83 and LLVM 18. The §13 probe (`#include <goto-symex/state/renaming.h>`,
`renaming::level1t l1;`, `--std c++23`) ends in 0.6 s with `PARSING ERROR`
before conversion:

```
/usr/include/boost/program_options/errors.hpp:38:59: error: variable has
incomplete type 'class BOOST_SYMBOL_VISIBLE'
```

The include chain is `renaming.h` to `util/expr/expr_util.h` to the Boost
header. `BOOST_SYMBOL_VISIBLE` expands to nothing in that translation unit
(`boost/config/detail/suffix.hpp:47`), so the class-head parse fails. This is
the host-dependent parse failure the Status block already records for
`goto_symex_state.h` with fmt 10, now with a second cause. WI-4's drivers
(`level1t` set and read back, and its mutated twin) were not run here, so the
immer release-path wall of 2026-09-25 to 09-27 is neither confirmed nor
cleared on this host. Next step: find why the macro is empty under
ESBMC's clang flags, or run WI-4 on the macOS host that parsed.

## 16. Scale: the quadratic costs

The plan so far is about wrong verdicts. This section is about time and
memory. Mikhail Ramalho's LLVM-IR verifier plan (`mikhailramalho/vereda`,
commit `7c1b987b28`, `llvm-verifier-plan.md` §2) lists scale as one reason
for a new tool: "Symex had several quadratic costs (#9169, the guard work,
the per-member store encoding left over from #10541/#9785)." We checked each
of the three against master, looked for others on the same paths, and turned
what we found into work items Q1 to Q7.

Measured on 2026-11-28 at master `2872e315a5`, macOS arm64, a `-g` Debug
build, Bitwuzla 0.9.1 (the default). Absolute times from a Debug build are
not the point. What matters is the ratio when the size doubles: about 2 is
linear, about 4 is quadratic. Assignment counts are deterministic and
solver-independent; they are quoted wherever they settle the question. The
probes and commands are in §16.6.

### 16.1 The claim, item by item

| Claim | On master | Evidence |
|---|---|---|
| #9169: symex and encoding quadratic in `--unwind` (#9150) | **Fixed for #9150's shape.** The residual #9169 named (pointer-typed loop locals get a fresh L1 instance per iteration) measures linear. | #9150's program: symex 0.41 / 0.91 / 2.25 s at N = 250 / 500 / 1000, assignments 10,529 / 21,029 / 42,029. Pointer-typed loop local: 0.071 / 0.146 / 0.281 / 0.587 s at N = 100 to 800; address-taken local: 0.089 / 0.172 / 0.357 / 0.791 s. |
| "The guard work": #5003 made guard algebra linear for loop-back merges; #9169 indexed `path_guard_decides` (#7450) | **Fixed for loop-back merges, still quadratic at loop exits.** A loop with a `break`, `return` or `goto` out of its body is quadratic in symex, in the slicer and in encoding. | §16.2, Q1 to Q4. |
| Per-member store encoding left over from #10541 / #9785 | **Partly fixed.** #9831 made a store one assignment, but each store still costs Θ(M²) in the struct's member count M. #9785 is open. | §16.2, Q5. |
| #10541's encoding of integer-derived pointers | **Partly reverted.** #10768 restored the pairwise flattened-pointer ties, because the function-of-address form cost 61 s / 5.7 GB against 0.6 s / 320 MB on `regression/python/dict23`. #11034 defers the pairwise layout constraints to the first address read, but once one happens they are all asserted. | Q6, Q7. |

So the claim holds, but not in the form it was made. The three cited fixes
did what their PRs said; what is left is a different shape of the same
costs. Its trigger, a loop that can be left from inside its body, is an
ordinary search loop.

### 16.2 What grows, measured

Each row doubles the size parameter. "Symex" is ESBMC's `Symex completed in`
line.

| Probe | Size | Assignments | Symex (s) | Encode (s) | RSS (MB) |
|---|---|---|---|---|---|
| `scalassume`: loop, no exit edge | N = 100 / 200 / 400 / 800 | 716 / 1,416 / 2,816 / 5,616 | 0.034 / 0.067 / 0.134 / 0.276 | n/a | 108 / 109 / 111 / 116 |
| `scalret`: same loop, `if (nondet) return 0;` in the body | N = 100 / 200 / 400 / 800 | 1,416 / 2,816 / 5,616 / 11,216 | 0.182 / 0.624 / 2.302 / 8.813 | 0.026 / 0.084 / 0.302 / 1.100 | 125 / 161 / 278 / 724 |
| `scalbrk`: same loop, `break` instead of `return` | N = 100 / 200 / 400 / 800 | 1,416 / 2,816 / 5,616 / 11,216 | 0.184 / 0.626 / 2.272 / 8.704 | 0.062 / 0.230 / 0.985 / 4.966 | 131 / 175 / 352 / 989 |
| `heap`: `malloc`, store, `free` and an early `return` per iteration | N = 100 / 200 / 400 | 3,318 / 6,618 / 13,218 | 0.428 / 1.398 / 5.164 | 0.058 / 0.143 / 0.554 | 165 / 255 / 521 |
| `heapnobr`: `heap` with a constant bound, no exit edge, `--force-malloc-success` | N = 100 / 200 / 400 | 1,220 / 2,420 / 4,820 | 0.095 / 0.188 / 0.377 | 0.018 / 0.037 / 0.078 | 116 / 120 / 128 |
| `s9785_int`: 8 stores through an integer-derived pointer, M `unsigned int` members | M = 32 / 64 / 128 | 29 / 29 / 29 | 0.374 / 1.347 / 5.086 | 0.044 / 0.118 / 0.396 | 174 / 232 / 305 |
| `s9785_arr`: as above, members `unsigned int[2]` | M = 32 / 64 / 128 | 29 / 29 / 29 | 0.650 / 1.913 / 6.233 | 0.458 / 1.043 / 2.529 | 412 / 671 / 1,260 |

The exit edge is what does it. `scalassume` and `scalbrk` differ by one
`if (nondet_int()) break;`; the first doubles, the second grows ×3.4 to ×3.8
per doubling in symex and ×3.7 to ×5.0 in encoding. `heap` against
`heapnobr` shows the same thing with dynamic memory. In `scalbrk` at
N = 800 the wall time is 20.7 s, of which symex, encoding and solving account
for 13.9 s; the slicer takes most of the rest (Q4).

The SMT-LIB text does not grow quadratically. `scalret` writes 128,831 /
257,525 / 514,925 bytes at N = 100 / 200 / 400. The formula stays linear as a
DAG, so the cost is in passes that walk it as something larger. Q1 says why.

In the `s9785` rows the assignment count is constant; the time per store is
quadratic in M.

### 16.3 Work items

Each item gives the mechanism with its code location, the evidence, the
proposed fix, and what the fix must not break. Profile figures are inclusive
sample counts from macOS `sample`, so they overlap. "Hypothesis" marks a
mechanism the evidence fits but no experiment has isolated.

#### Q1. A loop-exit merge rebuilds the parked path's guard (P1, symex)

At a loop exit, `merge_gotos` folds in one parked state per iteration. After
the first fold, the current guard's top conjunct is a disjunction, so it
shares no conjunct prefix with the next parked guard. `phi_function`
(`engine/symex_goto.cpp:762`) then computes `tmp_guard -= cur_state->guard`
(`:776`); `operator-=` (`src/irep2/irep2_guard.cpp:334`) finds no common
prefix and no cached prefix, and falls through to the hash-set path (`:419`).
That path builds an `unordered_set` over g2, scans all of g1, removes
nothing, and calls `set_guard_list_and_rebuild`, which makes a new
left-leaning `and2t` chain over every conjunct of g1 (`build_guard_expr`,
`:289`). The parked path's whole guard comes back as the phi's condition. At
`--unwind 5`:

```
i?1!0&0#14 == (goto_symex::guard?0!0&0#1 && !goto_symex::guard?0!0&0#2
  && goto_symex::guard?0!0&0#3 && !goto_symex::guard?0!0&0#4
  && goto_symex::guard?0!0&0#5 && goto_symex::guard?0!0&0#6 ? 3 : i?1!0&0#13)
```

The state parked at iteration j has O(j) conjuncts, so a loop exited at
every iteration costs Θ(N²) at its merge. `operator|=` in
`merge_state_guards` (`:538`) pays the same through `cached_prefix_expr` and
`common_pointer_prefix_size`, which walk the |g2| − |g1| conjuncts that #5003
assumed were about one. At `scalbrk` N = 1600, `merge_gotos` held 1,566 of
2,529 symex samples: 955 in `merge_state_guards`, 756 in `phi_function`, and
within the latter 155 in the hash-set constructor and 121 in the rebuild.

*Hypothesis:* the rebuilt chain equals the parked state's cached chain
structurally but shares none of its nodes. That would explain why the SMT
text stays linear (conversion caches by structure) while every pointer-keyed
memo misses (Q3, Q4).

**Fix.**
1. In `operator-=`, when the set difference removes no conjunct, return g1
   with its list and base untouched. This drops the rebuild and keeps the
   parked chain's nodes.
2. Keep a persistent membership index in `guard_seq` (an `immer::set` of
   conjunct pointers, O(1) to copy like the vector). With it, `g1 -= g2` can
   test g2's conjuncts against g1 in O(|g2|), and finding that none occur
   costs O(|g2|) instead of O(|g1|). At an exit merge |g2| is small.
3. Store, for each prefix length k, the `and2t` node that spans the first k
   conjuncts, in a second persistent vector beside the conjunct list.
   `cached_prefix_expr` becomes one O(log₃₂ N) lookup, and
   `common_pointer_prefix_size` a binary search over it. That replaces the
   O(Δ) walks with no assumption about Δ.

**Result of item 1 alone (2026-11-28, Linux x86-64, Release, Z3, master
`de079b0e3`).** Tried and not kept. Returning g1 untouched from the final
hash-set path of `operator-=` when nothing is removed left `scalbrk`
unchanged at N = 100 / 200 / 400 / 800. Symex: 0.033 / 0.109 / 0.430 / 1.785 s
before, 0.031 / 0.104 / 0.411 / 1.814 s after. Encode: 0.017 / 0.091 / 0.487 /
1.809 s before, 0.015 / 0.068 / 0.352 / 1.740 s after. Assignments are 1,416 /
2,816 / 5,616 / 11,216 both times. Symex still grows ×3.8 to ×4.3 per
doubling. The phi condition is the parked state's full guard, O(j) conjuncts,
so it is built and then walked whatever `operator-=` returns. A callgrind run
at N = 200 puts the inclusive cost in `get_original_name_rec`,
`goto_symex_statet::rename_type` and `expr2t::simplify`, the three walks of
Q3, not in guard algebra. Item 1 is not a fix on its own. Q3 is the next step,
and items 2 and 3 remain untested.

**Cost of the guard algebra itself (2026-11-28, Linux x86-64, Release, Z3,
master `e4f9dcd4c`).** Measured before building items 2 and 3, and they are
not worth building yet. `scalbrk` (§16.6), symex alone with `--program-only`:
N = 200 / 400 / 800 / 1600 take 0.120 / 0.436 / 1.681 / 8.644 s (2,816 /
5,616 / 11,216 / 22,416 assignments), ×3.6 to ×5.1 per doubling. A callgrind
run at `--unwind 150` gives 3.12 G instructions in all. `operator|=` is 34 M
inclusive (1.1%); `operator-=` is below the report's 99% cutoff.
`merge_gotos` is 604 M (19.3%) and `phi_function` 560 M (18.0%), so nearly all
of `merge_gotos` is the phi walks of Q3, not the guard set algebra. The
heaviest inclusive entries are `get_original_name_rec`, `expr2t::simplify`
and `goto_symex_statet::rename_type`, as Q3 says. Items 2 and 3 can remove at
most the 1.1%. Take them only after Q3 (#11185, #11189) lands and a new
profile shows the guard algebra as the largest remaining cost.

**Result of a membership index (2026-11-28, same machine, Z3, `scalbrk` and
`scalret` with `--unwind N --no-unwinding-assertions --no-slice
--smt-formula-only`).** Not item 2 or 3 as written. A trace of the exit merge
shows what `|=` and `-=` see: after the first fold the current guard is one
disjunction, and each parked guard has j conjuncts, sharing none with it. Both
operators then walk or hash all j. `guard_seq` now keeps a persistent
`immer::map` from a conjunct's structural hash to its count, and a guard of at
most 8 conjuncts is probed against the other's index. No hit proves there is no
structurally equal conjunct, so `g1 -= g2` returns `g1` untouched and
`g1 |= g2` is `or2tc(g1, g2)` over the existing chains, with no rebuild and no
change to the set semantics the guard tests pin. On master alone the change is
inside noise (symex 7.8 s before, 10.7 s after at N = 1600), because Q3's
walks dominate. On top of #11189 (Q3), symex before / after at N = 400 / 800 /
1600: 0.098 / 0.371 / 1.402 s became 0.040 / 0.084 / 0.181 s, and encoding
0.221 / 0.827 / 4.615 s became 0.033 / 0.095 / 0.236 s. At N = 3200 symex is
0.378 s and encoding 0.567 s. Both double per doubling for `scalbrk` and
`scalret`; assignment counts are unchanged. The slicer was not re-measured
(`--no-slice`). The index costs one map update per `add`.

**Must not break.** `g1 -= g2` and `g1 |= g2` must keep their meaning as
sets of conjuncts, and the base must stay the left-leaning chain over the
list, because `cached_prefix_expr` relies on that invariant. Keep the
debug-only reference scans that `irep2_guard.cpp` already asserts against,
extend `unit/irep2/guard_algebra.test.cpp` (H-B4's harness) with the exit
merge shape, and pin item 1 with `same_pointer(g1_after, g1_before)`. That
test does not depend on timing.

**Accept when** `scalbrk` and `scalret` double in symex time per doubling of
N up to N = 1600, and the regression corpus gives the same verdicts and
claim counts under both solvers.

**Remaining quadratic: the merged guard's simplify (2026-11-29, Linux x86-64,
RelWithDebInfo, Z3, master `ebec72a0c`).** With #11185 and #11206 in, `scalbrk`
symex was still ×2.8 / ×3.8 / ×4.5 per doubling up to N = 1600 / 3200 / 6400 (0.19
/ 0.53 / 2.0 / 9.3 s at N = 800 / 1600 / 3200 / 6400). A callgrind run at
`--unwind 400` put the cost in `phi_function` itself, outside `assignment`:
the `simplify(merged_guard)` that #11185 left once per merge walks the whole
parked guard, O(j) per merge. Removing it makes symex linear. The only
conjunct that needed it is the function-pointer call's SAME-OBJECT test, so it
is now simplified where `symex_function_call_deref` adds it to the parked
state's guard, and the merge no longer walks the guard. `scalbrk` / `scalret`
symex at N = 1600 / 3200 / 6400, `--no-unwinding-assertions
--smt-formula-only`, before: 0.53 / 2.0 / 9.3 s and 0.53 / 2.3 / 9.0 s; after:
0.25 / 0.52 / 1.05 s and 0.27 / 0.54 / 1.18 s. Assignments are unchanged
(22,416 / 44,816 / 89,616 for `scalbrk`). Slicing and encoding at N = 6400 are
0.6 to 0.8 s. `irep2_only_struct_literal_padding{,_fail}` pass, and 906
`regression/esbmc` tests pass in a run cut at 10 minutes; the two failures
(`02_eureka23`, `gcc_popcount_01`) need Boolector, which this build lacks. Not
done: Bitwuzla, the full corpus under both solvers, claim counts, a growth test
that does not depend on wall time, and the Mode C proof.

#### Q2. The guard walks clone every node they pass (P2, symex, constant factor)

`cached_prefix_expr` (`irep2_guard.cpp:131`) and `common_pointer_prefix_size`
(`:64`) copy the guard into a local `expr2tc` and step down it with
`to_and2t(cur)`. The non-const `to_and2t` calls `get()`, which detaches the
shared node, so each step of a read-only walk clones an `and2t`. In the
`scalbrk` profile, 69 of the 118 samples in one `cached_prefix_expr` frame
were `expr2t::clone`. §15 M9 (R149) met the same detach-on-read in
`lower_longjmp.cpp`.

**Fix.** Walk through `const expr2tc &` (or `std::as_const`). This changes
no result. It is a constant factor and does not remove Q1's quadratic, but it
is the smallest change here and makes Q1's before/after numbers easier to
read, so do it first.

**Done (2026-11-28).** The three read-only walks in `irep2_guard.cpp` now go
through `std::as_const`. Measured on Linux x86-64, RelWithDebInfo, Z3, `scalbrk`
(§16.6) with `--unwind N --no-unwinding-assertions --program-only`, three runs
each, symex time before / after: N = 400 0.42 / 0.41 s, N = 800 1.7 to 2.1 /
1.7 to 2.1 s. The difference is inside run-to-run noise, so the clone is not
a visible cost in this build, and Q1's before/after numbers are no easier to
read for it. Assignment counts are unchanged (5,616 and 11,216).

#### Q3. Every phi walks its guard three more times (P1, symex)

For each variable that differs at a merge, `phi_function` builds
`if2tc(tmp_guard.as_expr(), merge_rhs, cur_rhs)` and then:

- `simplify(rhs)` (`symex_goto.cpp:828`) recurses into the guard operand,
  which the guard algebra already simplified;
- `cur_state->rename_type(rhs)` (`:839`, `state/goto_symex_state.cpp:1220`)
  walks every operand through a non-const `Foreach_operand`, unmemoised,
  looking for array types with symbolic sizes; a program without a VLA has
  none;
- `goto_symex_statet::assignment` calls `level2.get_original_name(l1_rhs)`
  (`goto_symex_state.cpp:1174`) for the value set, and
  `renaming_levelt::get_original_name` (`state/renaming.cpp:353`) builds a
  memo map per call (R52's fix) sized by the rhs. In the `scalbrk` profile,
  521 of that function's 586 samples were the map's destructor.

Each walk is O(|tmp_guard|) per changed variable, so with Q1 unfixed each
merge costs O(V·j). After Q1 each is still O(|guard|) per phi wherever a
guard is long.

**Fix.** Simplify the new `if2t` node alone and leave its operands as they
are. Have `rename_type` return at once when no type reachable from the
expression can hold a symbolic array size; a flag set when symex first
renames such a type makes that O(1) for programs without VLAs. Skip the
value-set update for a left-hand side whose type holds no pointer, once a
read of `value_sett::assign` confirms it does nothing for such a type.
Otherwise build the memo once per `assignment`, not once per walk.

**Result of the `rename_type` step alone (2026-11-28, Linux x86-64, Release,
Z3, master `09fa278af`).** Tried and not kept. `phi_function` renamed the two
arms before building the `if2t` and called `rename_own_type` on the result,
so the guard operand was never walked or detached by `rename_type`. `scalbrk`
(§16.6) with `--unwind N --no-unwinding-assertions --program-only`, symex time
before / after, two runs each: N = 200 0.109 / 0.110 and 0.093 s, N = 400
0.41 to 0.46 / 0.36 s, N = 800 1.70 to 1.93 / 1.73 to 1.74 s. Assignments are
2,816 / 5,616 / 11,216 both times. The difference at N = 800 is inside
run-to-run noise, so `rename_type` is not the dominant walk. A callgrind run
at `--unwind 150` (without `--program-only`, which adds a `c2expr` print of
every guard) puts the inclusive cost in `get_original_name_rec`, then
`expr2t::simplify`, then `rename_type`, in that order. The value-set skip
cannot be taken for every non-pointer left-hand side: `value_sett::assign`
tracks integer-typed values (`uintptr_t` holding an address), so only the
pointer-free aggregate case is already skipped (`type_has_pointer`, #7521).
The next step is the `get_original_name` memo in `assignment`.

**Result of the three walks (2026-11-29).** `phi_function` now simplifies the
merged guard once per merge, then runs `do_simplify` and `rename_own_type` on
each new `if2t` node alone and renames the types of its two arms, instead of
simplifying and renaming the whole tree once per variable. The guard still
needs its simplify: the guard algebra does not simplify conjuncts, and without
it `irep2_only_struct_literal_padding` keeps an unfolded `SAME-OBJECT` test from
a function-pointer call and grows from 19 to 43 assignments. It is not
type-renamed again, since `rename` renamed each conjunct's types when the
branch was taken, and a non-const walk would clone the shared chain. For the
value set, `assignment` maps only the arms of an `if2t` rhs back to their
original names, since `value_sett::assign` assigns the two arms and never reads
the condition (`value_set.cpp:1768`). `scalbrk` on macOS arm64, Debug,
Bitwuzla, master `cdc0a3231d`, at N = 400 / 800: symex 2.24 / 8.63 s before,
0.51 / 1.60 s after; slicing 1.35 / 5.58 s before, 0.80 / 3.22 s after;
encoding 1.11 / 5.14 s before, 0.65 / 2.86 s after. `scalret`: symex
2.16 / 8.61 s before, 0.49 / 1.64 s after. Assignments are unchanged on both,
and assignments, VCCs and verdicts are unchanged on 950 `regression/esbmc`
tests. `q3_exit_merge_pointer{,_fail}` pin the value set of a pointer merged at
a loop exit: without the false arm's renaming the passing test fails. The
growth is still super-linear, ×3.2 per doubling in symex and ×4 in slicing and
encoding, because Q1's guard rebuild is untouched; the value-set skip is
settled above.

**Must not break.** R61, R62 and R82 were fixed by making `rename_type`
rename every symbolic size, through pointer subtypes. The flag must be set
before the first expression of such a type is renamed, so their regression
pairs (`vla_pointer_stride{,_fail}` and its siblings) must stay green. The
value-set skip must leave the value sets of structs and unions that hold a
pointer unchanged.

#### Q4. The slicer and the encoder re-walk the rebuilt guards (P1, slicer and SMT)

`symex_slicet::collect_dependencies` (`equation/slice.cpp:10`) and
`scan_array_uses` memoise by node pointer (`collected_cache`, `:47`), which
makes a shared guard prefix cost O(N) overall. Q1's rebuilt chains share
no pointers, so the memo misses on every step. At `scalbrk` N = 1200, 7,736 of
7,739 samples taken after symex were in `symex_slicet::run_on`: 2,723 in
`slice_assignment`, 1,519 in `slice_assume`, and 605 and 587 in the two walks.

*Hypothesis:* both this and the quadratic encoding time in §16.2 follow from
Q1. Conversion caches by structure, but it still has to hash each fresh node
once.

**Fix.** None of its own until Q1 lands. Re-measure the slicer and the
encoding on `scalbrk` afterwards. If either is still quadratic, count the
distinct `expr2t *` each pass visits against N to find what is fresh, and
only then consider a structural-hash memo in the slicer.

**Re-measured (2026-11-29, Linux x86-64, Release, Z3, master `90b4ef61e`,
which has #11185 and #11206 but not #11189).** `scalbrk` and `scalret` with
`--unwind N --no-unwinding-assertions --smt-formula-only`, two runs each, N =
1600 / 3200 / 6400. Slicing: 0.09 / 0.26 / 0.59 s and 0.07 / 0.22 / 0.54 s.
Encoding to solver: 0.11 / 0.30 / 0.75 s and 0.09 / 0.27 / 0.69 s. Growth is
×2.3 to ×3.2 per doubling, so the slicer and the encoder are no longer
quadratic on this shape, and no structural-hash memo is needed here. Symex is
not: 0.5 / 2.4 / 10.6 s and 0.5 / 2.1 / 10.2 s, ×4 per doubling, so the
0.378 s at N = 3200 recorded under Q1 depends on #11189 and does not hold on
master. Assignments are 22,416 at N = 1600 for both. At N = 200 / 400 / 800 /
1600 (solving included) `scalbrk` takes 0.18 / 0.73 / 6.5 / 21.9 s in the
solver and `scalret` 0.02 / 0.07 / 0.16 / 0.67 s; that is §16.4's solver
cost, not slicer or encoder. Not done: a profile (this build has no symbols),
Bitwuzla, and a count of distinct `expr2t *` per pass.

#### Q5. A store through an integer-derived pointer guards each member by every other member (P1, symex)

For an object reached at an unknown offset, `construct_from_dyn_struct_offset`
(`src/pointer-analysis/dereference.cpp:2338`) returns an `if` chain with one
arm per member (`:2480`). Written to, the chain goes through
`symex_assign_if` and `symex_assign_member_arms`
(`engine/symex_assign.cpp:1301`). `symex_assign_if` adds `!cond` for each
enclosing arm to the guard (`:1295`), so the store into member k carries the
negated range test of every arm nested outside it. For a 5-member struct:

```
.m0=(... ((off % 160 < 128 || off % 160 >= 160) && (off % 160 < 96 || off % 160 >= 128)
       && (off % 160 < 64 || off % 160 >= 96) && (off % 160 < 32 || off % 160 >= 64)
       && off % 160 < 32 && off % 160 == 0) ...)
```

That is Θ(M²) guard literals per store. `merge_member_stores` (`:1340`)
already assumes "at most one store's guard holds". The profile of
`s9785_int` at M = 256 puts 2,876 of 3,353 `symex_step` samples in
`do_simplify` under `symex_assign_symbol`, simplifying the merged store. #9831's
single `byte_update` did not apply to the probe's `struct port ports[1]`:
its profile runs through `symex_assign_array`, which is why the `int` row of
§16.2 is quadratic at all.

**Fix.**
1. Guard each arm by its own condition alone, when its offset interval is
   disjoint from every arm that takes precedence over it. The intervals are
   constants, so the dereference can decide this when it builds the chain and
   mark the arm. The final failed-symbol arm still needs the negation of the
   others.
2. Extend #9831's `byte_update` route to an array of flat structs, the shape
   #9785's `altera_jtaguart` task has. Its "Expected" section asks for
   exactly that.
3. For structs with float or array members, where Z3 rejects a `byte_update`
   (`github_123`, `github_1289`), item 1 is the fix.

**Must not break.** The arms are not always disjoint. `add_arms_from` emits
spanning arms for an access that straddles members, and they are "Emplaced
after the field's own arm, so they take precedence (#10045)". Dropping the
negation on an arm that overlaps a higher-precedence arm writes two members
for one store, which is a wrong verdict in either direction. Item 1 must
therefore keep the negation for every overlapping pair. #10045's tests,
`intptr_struct_store{,_fail}`, `github_9785_*` and the bit-field arms of
#10087 pin it. This item adds a branch, so it also needs the Mode C C-Live
proof.

**Accept when** `s9785_int` and `s9785_arr` grow linearly in M, and #9785's
`altera_jtaguart` task finishes its k = 3 base case. #10541 left it timing
out there.

**Item 1 done (2026-11-28, Linux x86-64, Release, Z3, master `cdc0a3231`).**
When an `if` chain is assigned through `symex_assign_member_arms`,
`symex_assign_exclusive_if` leaves out the negation of an outer arm's
condition when both conditions bound the same subject by constants over
disjoint ranges (`==`, `<` and `>=` against a constant, under `&&`). Every
other pair keeps the negation, so the spanning arms of `add_arms_from` are
unchanged. `s9785_int`, eight stores, `--no-slice --unwind 1`, symex time
before / after: M = 32 0.087 / 0.026 s, M = 64 0.317 / 0.060 s, M = 128
1.263 / 0.172 s; 37 assignments both times. Growth per doubling goes from
×3.6 and ×4.0 to ×2.3 and ×2.9. Not done: `s9785_arr`, item 2,
`altera_jtaguart`, the Bitwuzla run, the corpus oracles and the Mode C proof
of the new branches. `struct_arm_guards{,_fail}` pin the verdicts; they pass
without the change too, so the speed-up is measured, not asserted by a test.

#### Q6. Object layouts and integer-to-pointer casts are pairwise (P1, encoder)

Two constructions grow with the number of registered objects N:

- `finalize_pointer_chain` (`src/solvers/smt/smt_memspace.cpp:669`) asserts
  a non-overlap disjunction for every pair (`:683`), N(N−1)/2 in all, once
  the first address is read. #11034 made that lazy; the pairs come back in
  rounds through `assert_overlapping_layouts` (`:725`).
- `convert_typecast_to_ptr` (`smt_casts.cpp:427`) builds a range test and an
  implication for every registered object per cast: O(C·N) for C casts.

`objs` (N globals with their addresses in a table, C casts of a table entry
through `uintptr_t`):

| N, C | Encode (s) | Solve (s) | RSS (MB) |
|---|---|---|---|
| 16, 8 | 0.012 | 2.98 | 673 |
| 32, 8 | 0.023 | 9.79 | 1,524 |
| 64, 8 | 0.057 | 27.5 | 3,357 |
| 128, 8 | 0.162 | 93.1 | 5,880 |
| 32, 16 | 0.032 | 14.2 | 2,237 |
| 32, 32 | 0.048 | 227.9 | 5,768 |

Encoding stays under 0.2 s, so the cost is the solver's search and the
memory it takes, not formula size. We have not yet separated the layout
pairs from the cast chains, or counted the refinement rounds. That
instrumentation comes before any fix: a counter of rounds in
`assert_overlapping_layouts`, and an ablation that keeps the layouts and
drops all but the matching cast arm. The memory note on #10797 points the
same way. There, native address-space arrays lose to the expanded encoding
above about 40 registered objects.

**Instrument (2026-11-29).** `finalize_pointer_chain` and
`assert_overlapping_layouts` now log at debug level the constraints each
asserts (`--verbosity 9`). Linux x86-64, RelWithDebInfo, Z3 only (no
Bitwuzla), `obj_N_C.c` as in §16.6, solve time from "Runtime decision
procedure", one run each. In every run all N(N+1)/2 layout constraints were
asserted eagerly at the first cast and the lazy-round loop ran once with 0
deferred layouts, so the rounds of #11034 do not occur here: only objects
registered through `convert_laid_out_lazily` defer. Ablation (unsound, local
only, not committed): drop the `assert_expr` of each layout constraint.

| N, C | Solve (s), layouts kept | Solve (s), layouts dropped |
|---|---|---|
| 16, 4 | 2.6 | 4.0 |
| 16, 8 (wall) | 41 | 34 |
| 16, 16 | 194 | 153 |
| 32, 8 (wall for layouts kept) | 136 | 82 |

At fixed N the solve time grows about 5x per doubling of C with or without the
layouts, so the cast chains dominate; the layouts add about 20% at N = 16 and
40% at N = 32, C = 8. Q6's order follows: casts first, layouts second. The
times here are 10x or more the table's for the same (N, C) (this host has Z3
only), so compare the ratios, not the seconds.

**Ablation: one cast arm (2026-11-29).** Linux x86-64, RelWithDebInfo, Z3 only,
master `44e635961`, default options, one run each, probe `obj_N_C.c` (N `int`
globals, a `uintptr_t` table of their addresses, C loads of `*(int *)tab[i]` for
a nondet `i < N`). Unsound, local only, not committed:
`convert_typecast_to_ptr` asserts the range implication for the first
registered object only, and the layouts are kept. Solve time ("Runtime
decision procedure"), full chain / one arm:

| N, C | Solve (s), full chain | Solve (s), one arm |
|---|---|---|
| 16, 2 | 65.5 | 0.49 |
| 16, 4 | 138.4 | 0.90 |
| 32, 2 | > 280 (timeout) | 2.06 |
| 32, 4 | not run | 3.04 |

The one-arm runs end `VERIFICATION FAILED` (the cast is no longer tied to its
object), so they search a different formula and the ratio is an upper bound on
what a cheaper cast encoding can save, not a prediction. It still settles the
order: the cast chains, not the layouts, are what the solver spends its time
on, so the first Q6 fix is the round-trip fold under "Fix" below. Not done: a
fold, or any fix; Bitwuzla; the layout network.

**Fix, once the instrument says which construction dominates.**
- Layouts: sort the (start, end) pairs with a Batcher network and require
  each end below the next start. That is O(N log² N) comparators, and it
  keeps every layout, as the pairwise form does. A fixed order of objects is
  smaller but drops layouts a program can observe through `uintptr_t`, so it
  is out. Freed heap objects may overlap (the `__ESBMC_alloc` guard at
  `smt_memspace.cpp:702`), so a freed object needs a sentinel position in the
  sort.
- Casts: when the integer is a pointer converted to an integer with no
  arithmetic in between, symex can fold the round trip and the chain is
  never built. For the rest, the chain is what makes integer-derived pointers
  sound in this memory model (#7855, #10905, cited in `smt_casts.cpp` and
  `smt_memspace.cpp`), and shrinking it needs a provenance argument nobody
  has written down yet.

**Must not break.** `github_9221{,_fail}` and `github_9221_formula` (layouts
after `free`), `github_9785_push_pop` (layouts reopened by push/pop), and
the `--smt-during-symex` path, which never uses `name_object_by_value`.

#### Q7. Flattened-pointer ties are pairwise again (P2, encoder)

#10541 tied each flattened pointer to an uninterpreted function of its
address. #10768 went back to pairwise implications over
`ptr_flatten_history` (`smt_bitcast.cpp:288`), F(F−1)/2 for F flattens,
because the function form was 100 times slower on `dict23`. Pairwise is the
faster encoding at F = 64. #10768 asked for an SV-COMP run on #9785's task
before deciding, and this plan has no newer measurement. Leave Q7 alone
until that run exists, and then find the F where pairwise loses.

### 16.4 Measured, and not symex's to fix

Two probes grew faster than linear outside symex. They are recorded so they
are not reopened as symex work.

- `seqif`, N sequential `if (nondet) x++;` and `assert(x <= N)`: symex and
  encoding are linear (0.026 to 0.221 s, 0.012 to 0.101 s at N = 200 to
  1600), but solving goes 1.05 / 4.20 / 19.3 / 134.6 s. The solver has to
  prove a bound on a sum of N bits.
- `list`, a linked list built in a loop and then walked: symex 0.032 /
  0.083 / 0.272 s at N = 10 / 20 / 40. The walk dereferences a pointer whose
  value set holds all N nodes, so the case split is Θ(N²). That is the
  value-set memory model, not a defect in symex.

### 16.5 Order and gates

Q2 first, since it is the smallest change and makes Q1 easier to measure.
Then Q1, then a re-measurement that decides how much of Q3 and Q4 is left.
Q5 is independent and can run beside Q1. Q6 starts with its instrument. Q7
waits on the SV-COMP run.

Every item carries `needs-svcomp-run`. Each one changes the formula ESBMC
asks, and a symex change that only moves time is still checked for verdicts
before it merges. Every fix also clears these gates:

1. A growth test that does not depend on wall time. Use the assignment or
   node count, or a pointer-identity assertion as in Q1, in a unit test or
   a regression pair, so CI noise cannot turn it green or red.
2. Unchanged verdicts and claim counts on the regression corpus under
   Bitwuzla and Z3. The H-C oracles in §7.4 apply as written.
3. Mode C for every branch added (Q1 item 1, Q3's early returns, Q5 item 1),
   and the coverage gate.

### 16.6 Reproducing §16

Run from a scratch directory with a built `esbmc` on `PATH`.

```c
/* scalbrk.c; scalret.c is the same with `return 0;` for `break;`, and
 * scalassume.c drops the `if` and asserts `s >= 0 || i > 0` in the body. */
int nondet_int();
int main(){ int i = 0, s = 0;
  while (nondet_int()) { s += i; i++; if (nondet_int()) break; }
  __ESBMC_assert(i >= 0, ""); return 0; }
```

```sh
for n in 100 200 400 800; do
  esbmc scalbrk.c --unwind $n --no-unwinding-assertions \
    | grep -E 'Symex completed|Encoding to solver'
done
esbmc scalbrk.c --unwind 5 --no-unwinding-assertions --no-slice --program-only
```

`heap.c` is `while (nondet_int()) { int *p = malloc(sizeof(int)); if (!p)
return 0; *p = 1; s += *p; free(p); }`, run the same way.

`s9785_<kind>_<M>_8.c` declares `struct port` with M members (`unsigned int
m<k>;`, or `unsigned int m<k>[2];`), `static struct port ports[1];`,
`unsigned long base = (unsigned long)ports + i * sizeof(struct port);` for a
nondet `i <= 0`, eight stores `*((unsigned int *)(base + 4*(1 + s % (M-1)))) = s;`
and one read, as in #9785's issue program. Run it with
`--no-pointer-check --no-bounds-check --no-align-check`.

`obj_<N>_<C>.c` declares N `int` globals, a table of their addresses, sets
each global to `nondet_int()`, does C times `{ uintptr_t a =
(uintptr_t)tab[nondet_int() % N]; int *p = (int *)a; s += *p; }`, and asserts
`s != 123456789 || nondet_int()`. It takes the same three flags and
`--no-slice`. N = 128 needs about 6 GB; run it alone.

Profiles: `sample <pid> 12 -file out.sample` on macOS while the run is in the
phase of interest, or `perf record -g` on Linux.

---

## Appendix A — Methodological basis

- **Design by contract.** Every harness is precondition (`__ESBMC_assume`) →
  operation → postcondition (`assert`). §4.2's invariants are the class
  invariants a DbC discipline would attach; several (I1, I6, I16) are *documented
  and asserted only in debug* — the plan promotes them to release-checked
  obligations (R1/D9).
- **Anti-vacuity via mutation.** Each property ships a perturbed twin that must
  fail, giving the check demonstrated discriminating power (mutation testing
  adapted to model checking).
- **Differential / metamorphic verification.** Where an optimisation has a naive
  reference (slicer vs no-slice, simplifier vs `--no-simplify`, POR vs `--no-por`),
  verify *equivalence to the reference* rather than re-deriving correctness.
  H-C6's unwind monotonicity is a metamorphic relation requiring no oracle at all.
- **Bounded proof + inductive step.** Prove at a small bound with full unwinding;
  generalise with `--k-induction` requiring convergence.
- **Dual-solver agreement** for all P0 results, matching the repo's Mode-C gate.
- **Assumption discharge.** Tier-A assumptions are obligations on Tier B, not
  free parameters (§6.1 rule 3, §7.3). This is what keeps a reduced model from
  quietly becoming a different program.

## Appendix B — `test.desc` format and invocation recipes

`test.desc` has **no comment syntax**: line 1 is the mode
(`CORE`/`KNOWNBUG`/`FUTURE`/`THOROUGH`), line 2 the source file, line 3 the ESBMC
flags, and **every line from 4 onward is a verbatim expected-output regex**
consumed by `regression/testing_tool.py`. A stray `#…` becomes a regex that never
matches. There is **no `EXIT=` line** — `testing_tool.py` never emits one.

Passing Tier-A harness (straight-line kernel, e.g. H-A1):

```
CORE
symex_ssa_01.c
--overflow-check --unsigned-overflow-check --memory-leak-check
^VERIFICATION SUCCESSFUL$
```

Loop-bearing kernel needing the inductive step (e.g. H-A4's worklist):

```
CORE
symex_slice_01.c
--overflow-check --unsigned-overflow-check --k-induction
^VERIFICATION SUCCESSFUL$
```

Anti-vacuity twin (identical flags; only the expected verdict differs):

```
CORE
symex_ssa_01_fail.c
--overflow-check --unsigned-overflow-check --memory-leak-check
^VERIFICATION FAILED$
```

A finding recorded before its fix is ready (never land an R-harness as
`CORE`-SUCCESSFUL ahead of its fix; prefer fix-and-prove in one PR):

```
KNOWNBUG
symex_lookup_01.c
--memory-leak-check
^VERIFICATION SUCCESSFUL$
```

Local iteration:

```sh
build/src/esbmc/esbmc regression/esbmc/symex_ssa_01/symex_ssa_01.c \
  --overflow-check --unsigned-overflow-check --memory-leak-check
# then repeat with --z3 for the dual-solver gate
```

Tier-C parity sweep (H-C1 sketch):

```sh
for d in regression/esbmc/*/; do
  head -1 "$d/test.desc" | grep -q '^CORE' || continue
  src=$(sed -n 2p "$d/test.desc"); flags=$(sed -n 3p "$d/test.desc")
  a=$(timeout 120 build/src/esbmc/esbmc "$d/$src" $flags 2>&1 | grep -Eo 'VERIFICATION (SUCCESSFUL|FAILED)')
  b=$(timeout 120 build/src/esbmc/esbmc "$d/$src" $flags --no-slice 2>&1 | grep -Eo 'VERIFICATION (SUCCESSFUL|FAILED)')
  [ "$a" = "$b" ] || echo "DIVERGENCE $d: default=$a no-slice=$b"
done
```

Cross-check a Tier-A kernel against its source before transcription:

```sh
grep -n "make_assignment\|coveredinbees" src/goto-symex/state/renaming.cpp
grep -n "phi_function\|merge_state_guards\|merge_gotos" src/goto-symex/engine/symex_goto.cpp
```

## Appendix C — Reproducing the §13 measurements

All figures in §13.2 and §13.3 come from `build/src/esbmc/esbmc` (ESBMC 8.4.0)
on this tree. Re-run before citing them; they will move as the operational
model improves.

**Language / library support sweep (§13.2).** One probe per feature, verdict is
"does it parse":

```sh
probe() {  # $1 = name, $2 = code
  printf '%s\n' "$2" > "p_$1.cpp"
  out=$(timeout 120 build/src/esbmc/esbmc "p_$1.cpp" --parse-tree-only --std c++20 2>&1)
  echo "$out" | grep -q "PARSING ERROR" && echo "$1 FAIL" || echo "$1 OK"
}
probe is_standard_layout '#include <type_traits>
struct S{int a;}; int main(){ static_assert(std::is_standard_layout<S>::value); }'
probe concepts_cpp20 'template<class T> concept Num = requires(T a){ a+a; };
template<Num T> T f(T x){return x;} int main(){ return f(1); }'
```

**Distance-to-parse for a real header (§13.2 gap table).** `-Wc,...` forwards
options to the clang frontend, so a shim header stages what the operational
model lacks; add each missing name to the shim and re-run to reveal the next
blocker:

```sh
cat > shim.h <<'EOF'
namespace std {
template <class T> struct is_standard_layout { static constexpr bool value = true; };
template <class T> struct is_trivial { static constexpr bool value = true; };
}
EOF
cat > probe.cpp <<'EOF'
#include <goto-symex/state/renaming.h>
int main() { renaming::level1t l1; (void)l1; return 0; }
EOF
build/src/esbmc/esbmc probe.cpp -Wc,-include,shim.h \
  -Ibuild/src -Isrc -Isrc/util -Isrc/util/lib \
  -Ibuild/_deps/fmt-src/include -Ibuild/_deps/immer-src \
  -Ibuild/_deps/json-src/include --std c++20 --parse-tree-only 2>&1 |
  grep "error:" | sed 's/.*error: //' | sort -u
```

Read §13.5 before using a shim for anything other than measurement.

**Three corrections, learned by re-running this in 2026-09 (§15 M9
(self-verification re-measure)).**

1. **Use `--std c++23`, not `c++20`.** `std::unreachable` is a C++23 name and
   the model gates it correctly; at c++20 the probe reports a closed item.
2. **No shim is needed any more**, and `-Ibuild/_deps/immer-src` only exists
   where `immer` was fetched rather than found — point `-I` at the tree the
   build actually used (`/opt/homebrew/include` on macOS). A missing `-I` shows
   up as `'immer/map.hpp' file not found`, which reads like a model gap and is
   not one.
3. **`--parse-tree-only` answers only half the question.** It stops before
   conversion, so it kept reporting progress after the blocker had moved
   downstream. Run the probe *without* it as well, and grep the second run for
   `Assertion failed`/`CONVERSION ERROR` — and grep the parse run's stderr for
   `PARSING ERROR`, not for `error:`, since the AST dump itself contains lines
   matching `error:` (every `logic_error`/`runtime_error` declaration) and a
   naive grep scores a clean parse as a failure.

**Where the blocker is, header by header.** Bisect by compiling
`#include <X>` with an empty `main` for each header on the include path;
that isolates conversion of a header's declarations. It does *not* show the
class can be driven — for that, call it and mutate the assertion.

**Tractability scaling (§13.3).**

```sh
cat > scale.cpp <<'EOF'
#include <unordered_map>
#include <string>
#include <cassert>
struct rec { unsigned count; unsigned node; };
int main() {
  std::unordered_map<std::string, rec> m;
  const char *k[4] = {"a","b","c","d"};
  for (int i = 0; i < 4; i++) { rec r; r.count = i; r.node = 0; m[k[i]] = r; }
  for (int i = 0; i < 4; i++) assert(m[k[i]].count == (unsigned)i);
  return 0;
}
EOF
/usr/bin/time -f "WALL=%es" build/src/esbmc/esbmc scale.cpp --unwind 5   # 85.9 s here
/usr/bin/time -f "WALL=%es" build/src/esbmc/esbmc scale.cpp --unwind 8   # > 280 s, timeout
```

**Release-build assert census (R1).**

```sh
grep -rh --include='*.cpp' '\bassert(' src/goto-symex | wc -l   # 113 at M3; 144 on 2026-10-01
grep -rh --include='*.h'   '\bassert(' src/goto-symex | wc -l   # 5 at M3; 1 on 2026-10-01
python3 -c "import json;d=json.load(open('build/compile_commands.json'));\
print(sum(1 for e in d if '-DNDEBUG' in e['command']),'of',len(d),'TUs with -DNDEBUG')"
```
